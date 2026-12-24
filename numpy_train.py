"""Offline, dependency-light ROC-AUC benchmark and submission generator.

Uses NumPy/Pandas and a from-scratch histogram Newton gradient boosting
classifier. No external learning packages or network access are required.
"""
from __future__ import annotations
import argparse
import gzip
import json
import math
import os
import time
from pathlib import Path

# Avoid oversubscribing BLAS on mini-batches.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SEED = 42
ID, TARGET = "id", "satisfaction"
RATINGS = ["Inflight wifi service", "Departure/Arrival time convenient",
           "Ease of Online booking", "Gate location", "Food and drink",
           "Online boarding", "Seat comfort", "Inflight entertainment",
           "On-board service", "Leg room service", "Baggage handling",
           "Checkin service", "Cleanliness", "Inflight service"]


def target_values(series):
    if series.isna().any():
        raise ValueError("Missing target labels")
    if set(series.unique()).issubset({0, 1, False, True}):
        return series.astype(np.int8).to_numpy()
    mapped = series.astype(str).str.lower().str.strip().map(
        {"satisfied": 1, "neutral or dissatisfied": 0, "dissatisfied": 0,
         "false": 0, "true": 1, "0": 0, "1": 1})
    if mapped.isna().any():
        raise ValueError("Unknown target encoding")
    return mapped.astype(np.int8).to_numpy()


def read_data(folder):
    tr, te, sample = (pd.read_csv(folder / f) for f in
                      ("train.csv", "test.csv", "sample_submission.csv"))
    if TARGET not in tr or TARGET in te or list(sample) != [ID, TARGET]:
        raise ValueError("Not the competition data (unexpected target/sample schema)")
    for df in (tr, te, sample):
        if ID not in df or df[ID].isna().any() or not df[ID].is_unique:
            raise ValueError("Missing or duplicated IDs")
    if len(np.intersect1d(tr[ID], te[ID])) or set(sample[ID]) != set(te[ID]):
        raise ValueError("ID mismatch or overlap")
    cols = [c for c in tr if c not in (ID, TARGET)]
    if set(cols) != set(te) - {ID}:
        raise ValueError("Feature schema mismatch")
    y = target_values(tr[TARGET])
    if np.unique(y).size != 2:
        raise ValueError("Expected binary labels")
    return tr, te, sample, cols, y


def features(df, cols):
    x = df[cols].copy()
    r = [c for c in RATINGS if c in x]
    if r:
        vals = x[r].to_numpy(dtype=np.float32)
        x["rating_mean"] = np.nanmean(vals, axis=1)
        x["rating_std"] = np.nanstd(vals, axis=1)
        x["rating_min"] = np.nanmin(vals, axis=1)
        x["rating_max"] = np.nanmax(vals, axis=1)
        x["low_ratings"] = (vals <= 2).sum(axis=1)
        x["high_ratings"] = (vals >= 4).sum(axis=1)
        groups = {
            "digital_mean": ["Inflight wifi service", "Ease of Online booking", "Online boarding"],
            "cabin_mean": ["Seat comfort", "Inflight entertainment", "Food and drink", "Cleanliness", "Leg room service"],
            "service_mean": ["On-board service", "Baggage handling", "Checkin service", "Inflight service"],
        }
        for name, group in groups.items():
            selected = [c for c in group if c in x]
            if selected:
                x[name] = x[selected].mean(axis=1)
    dep, arr = "Departure Delay in Minutes", "Arrival Delay in Minutes"
    if dep in x and arr in x:
        x["delay_sum"] = x[dep] + x[arr]
        x["delay_difference"] = x[arr] - x[dep]
        x["arrival_is_missing"] = x[arr].isna().astype(np.uint8)
    return x


class Binner:
    """Quantile binning learned only from fit rows; categorical one-hot."""
    def __init__(self, spec=None):
        self.spec = spec or []

    def fit(self, x, fit_idx, max_bins=32):
        self.spec = []
        for name in x:
            col = x[name].iloc[fit_idx]
            if pd.api.types.is_numeric_dtype(col):
                v = col.to_numpy(dtype=float, na_value=np.nan)
                v = v[np.isfinite(v)]
                uniq = np.unique(v)
                if len(uniq) < max_bins:
                    cuts = ((uniq[:-1] + uniq[1:]) / 2).tolist()
                elif len(v):
                    cuts = np.unique(np.quantile(v, np.arange(1, max_bins) / max_bins))
                    cuts = cuts[(cuts > v.min()) & (cuts < v.max())].tolist()
                else:
                    cuts = []
                self.spec.append({"name": name, "kind": "num", "cuts": cuts})
            else:
                cats = sorted(col.fillna("__MISSING__").astype(str).unique().tolist())
                self.spec.append({"name": name, "kind": "cat", "categories": cats})
        return self

    def transform(self, x, idx=None):
        idx = slice(None) if idx is None else idx
        rows, names, n_bins = [], [], []
        for s in self.spec:
            col = x[s["name"]].iloc[idx]
            if s["kind"] == "num":
                v = col.to_numpy(dtype=float, na_value=np.nan)
                b = (np.searchsorted(s["cuts"], v, side="right") + 1).astype(np.uint8)
                b[~np.isfinite(v)] = 0
                rows.append(b); names.append(s["name"]); n_bins.append(len(s["cuts"]) + 2)
            else:
                v = col.fillna("__MISSING__").astype(str).to_numpy()
                for category in s["categories"]:
                    rows.append((v == category).astype(np.uint8))
                    names.append(f"{s['name']}={category}")
                    n_bins.append(2)
        return np.ascontiguousarray(np.stack(rows)), names, np.asarray(n_bins)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def auc(y, p):
    """Mann–Whitney ROC-AUC with average ranks for tied probabilities."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], y[order]
    boundaries = np.r_[0, np.flatnonzero(ps[1:] != ps[:-1]) + 1, len(ps)]
    pos = np.add.reduceat(ys.astype(np.int64), boundaries[:-1])
    total = np.diff(boundaries)
    neg = total - pos
    earlier_neg = np.cumsum(neg) - neg
    denom = int(y.sum()) * int((1-y).sum())
    if not denom:
        raise ValueError("ROC-AUC requires both classes")
    return float(np.sum(pos * (earlier_neg + .5 * neg)) / denom)


def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    groups = [[], []]
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        groups[c] = np.array_split(idx, k)
    return [np.sort(np.concatenate([groups[0][i], groups[1][i]])) for i in range(k)]


def stratified_holdout(y, fraction, seed):
    rng = np.random.default_rng(seed)
    chunks = []
    for c in (0, 1):
        ids = rng.permutation(np.flatnonzero(y == c))
        chunks.append(ids[:round(len(ids)*fraction)])
    h = np.sort(np.concatenate(chunks))
    mask = np.ones(len(y), dtype=bool); mask[h] = False
    return np.flatnonzero(mask), h


def logistic_fit(z, y, bins, seed, steps=240):
    rng = np.random.default_rng(seed)
    scale = np.maximum(bins - 1, 1).astype(np.float32)
    w = np.zeros(z.shape[0] + 1, dtype=np.float32)
    m = np.zeros_like(w); v = np.zeros_like(w)
    for t in range(1, steps+1):
        ids = rng.integers(0, len(y), size=min(8192, len(y)))
        x = z[:, ids].T.astype(np.float32) / scale
        error = sigmoid(x @ w[:-1] + w[-1]) - y[ids]
        grad = np.r_[x.T @ error / len(ids) + .0001*w[:-1], error.mean()].astype(np.float32)
        m = .9*m + .1*grad; v = .999*v + .001*grad**2
        w -= .035 * (m/(1-.9**t)) / (np.sqrt(v/(1-.999**t)) + 1e-8)
    return {"kind": "logistic", "weights": w.tolist(), "scale": scale.tolist()}


def logistic_predict(model, z):
    w = np.asarray(model["weights"], dtype=np.float32)
    scale = np.asarray(model["scale"], dtype=np.float32)
    p = np.empty(z.shape[1], dtype=np.float32)
    for start in range(0, len(p), 50000):
        end = min(len(p), start+50000)
        p[start:end] = sigmoid((z[:, start:end].T.astype(np.float32)/scale) @ w[:-1] + w[-1])
    return p


def build_tree(z, g, h, ids, candidate_features, bins, depth, min_leaf, reg):
    total_g, total_h = float(g[ids].sum()), float(h[ids].sum())
    leaf = float(np.clip(-total_g/(total_h+reg), -4, 4))
    if depth <= 0 or len(ids) < 2*min_leaf:
        return leaf
    best_gain, best_feature, best_cut = 0., -1, -1
    parent = total_g**2/(total_h+reg)
    gi, hi = g[ids], h[ids]
    for f in candidate_features:
        b = z[f, ids]
        n = int(bins[f])
        count = np.bincount(b, minlength=n)
        if np.count_nonzero(count) < 2:
            continue
        cl = np.cumsum(count)[:-1]
        good = (cl >= min_leaf) & ((len(ids)-cl) >= min_leaf)
        if not good.any():
            continue
        gl = np.cumsum(np.bincount(b, weights=gi, minlength=n))[:-1]
        hl = np.cumsum(np.bincount(b, weights=hi, minlength=n))[:-1]
        gr, hr = total_g-gl, total_h-hl
        gain = gl**2/(hl+reg) + gr**2/(hr+reg) - parent
        gain[~good] = -np.inf
        cut = int(np.argmax(gain))
        if gain[cut] > best_gain:
            best_gain, best_feature, best_cut = float(gain[cut]), int(f), cut
    if best_feature < 0 or best_gain < .001:
        return leaf
    left_mask = z[best_feature, ids] <= best_cut
    return [best_feature, best_cut, best_gain,
            build_tree(z, g, h, ids[left_mask], candidate_features, bins, depth-1, min_leaf, reg),
            build_tree(z, g, h, ids[~left_mask], candidate_features, bins, depth-1, min_leaf, reg)]


def tree_predict(tree, z, output, ids):
    if isinstance(tree, (float, int)):
        output[ids] = tree
        return
    f, cut, _, left, right = tree
    m = z[f, ids] <= cut
    tree_predict(left, z, output, ids[m])
    tree_predict(right, z, output, ids[~m])


def boost_fit(z, y, bins, seed, rounds, depth, lr, sample_rows, min_leaf=55, reg=5.0,
              verbose=False):
    rng = np.random.default_rng(seed)
    rate = float(np.clip(y.mean(), .001, .999))
    intercept = float(math.log(rate/(1-rate)))
    raw = np.full(len(y), intercept, dtype=np.float32)
    update = np.empty(len(y), dtype=np.float32)
    all_ids = np.arange(len(y), dtype=np.int32)
    trees = []
    m = min(sample_rows, len(y))
    for i in range(rounds):
        p = sigmoid(raw)
        g = (p-y).astype(np.float32)
        h = (p*(1-p)).astype(np.float32)
        ids = (rng.choice(len(y), m, replace=False).astype(np.int32)
               if m < len(y) else all_ids)
        # Feature subsampling regularly exposes weaker features while preserving diversity.
        cand = rng.choice(z.shape[0], max(2, int(.80*z.shape[0])), replace=False)
        tree = build_tree(z, g, h, ids, cand, bins, depth, min_leaf, reg)
        tree_predict(tree, z, update, all_ids)
        raw += lr * update
        trees.append(tree)
        if verbose and (i+1) % 20 == 0:
            print(f"    {i+1}/{rounds} trees trained", flush=True)
    return {"kind": "boost", "intercept": intercept, "learning_rate": lr, "trees": trees}


def predict(model, z):
    if model["kind"] == "logistic":
        return logistic_predict(model, z)
    raw = np.full(z.shape[1], model["intercept"], dtype=np.float32)
    tmp = np.empty_like(raw)
    ids = np.arange(len(raw), dtype=np.int32)
    for tree in model["trees"]:
        tree_predict(tree, z, tmp, ids)
        raw += model["learning_rate"]*tmp
    return sigmoid(raw)


def metrics(y, p):
    selected = (p >= .5).astype(np.int8)
    tn, fp, fn, tp = [int(np.sum((y == a) & (selected == b))) for a,b in [(0,0),(0,1),(1,0),(1,1)]]
    pp = np.clip(p.astype(float), 1e-12, 1-1e-12)
    return {"roc_auc": auc(y, p),
            "log_loss": float(-np.mean(y*np.log(pp)+(1-y)*np.log(1-pp))),
            "accuracy_at_0_5": float(np.mean(y == selected)),
            "balanced_accuracy_at_0_5": float((tp/(tp+fn)+tn/(tn+fp))/2),
            "confusion_matrix_at_0_5": [[tn,fp],[fn,tp]]}


def font(size):
    for candidate in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def bars(path, title, labels, values, fmt, max_val=None, subtitle=""):
    width,height=1200,max(360,140+len(labels)*60)
    im=Image.new("RGB",(width,height),"#f8fafc"); draw=ImageDraw.Draw(im)
    draw.text((42,27),title,fill="#172b4d",font=font(30))
    if subtitle:
        draw.text((43,67),subtitle,fill="#475569",font=font(20))
    axis=390; area=630
    m=max_val or max(max(values),1e-12)
    for i,(label,val) in enumerate(zip(labels,values)):
        y=112+i*60
        draw.text((42,y+7),str(label)[:33],fill="#334155",font=font(20))
        draw.rounded_rectangle((axis,y,axis+area,y+37),radius=8,fill="#e2e8f0")
        n=int(area*max(val,0)/m)
        if n > 0:
            draw.rounded_rectangle((axis,y,axis+max(n,5),y+37),radius=7,fill="#087c91")
        draw.text((axis+area+15,y+6),fmt(val),fill="#172b4d",font=font(20))
    im.save(path)


def roc_chart(path, y, p):
    order=np.argsort(-p,kind="mergesort"); yy=y[order]; ps=p[order]
    ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1]
    t=np.r_[0,np.cumsum(yy)[ends]/yy.sum()]
    f=np.r_[0,np.cumsum(1-yy)[ends]/(1-yy).sum()]
    indices=np.unique(np.linspace(0,len(t)-1,min(2000,len(t)),dtype=int))
    im=Image.new("RGB",(1040,790),"#f8fafc"); d=ImageDraw.Draw(im)
    d.text((42,25),"ROC curve — independent holdout",fill="#172b4d",font=font(31))
    d.text((42,68),f"ROC-AUC = {auc(y,p):.6f}",fill="#087c91",font=font(25))
    x0,y0,w,h=120,665,820,530
    for a in np.linspace(0,1,6):
        x=x0+w*a; yy0=y0-h*a
        d.line((x,y0,x,y0-h),fill="#e2e8f0",width=2)
        d.line((x0,yy0,x0+w,yy0),fill="#e2e8f0",width=2)
        d.text((x-12,y0+10),f"{a:.1f}",fill="#475569",font=font(18))
        d.text((x0-54,yy0-10),f"{a:.1f}",fill="#475569",font=font(18))
    d.line((x0,y0,x0+w,y0-h),fill="#94a3b8",width=3)
    d.line([(x0+w*f[i],y0-h*t[i]) for i in indices],fill="#087c91",width=5)
    d.text((400,716),"False positive rate",fill="#172b4d",font=font(22))
    d.text((120,104),"True positive rate",fill="#172b4d",font=font(20))
    im.save(path)


def importance(model, names):
    imp=np.zeros(len(names))
    def walk(node):
        if isinstance(node,list):
            f,_,gain,l,r=node
            imp[f]+=gain
            walk(l); walk(r)
    if model["kind"]=="boost":
        for tree in model["trees"]: walk(tree)
    else:
        imp=np.abs(model["weights"][:-1])
    total=imp.sum()
    return imp/(total if total else 1)


def ensure_submission(sample, test, p):
    p=np.asarray(p,dtype=float)
    if len(p)!=len(test) or not np.all(np.isfinite(p)) or not np.all((0<=p)&(p<=1)):
        raise ValueError("Invalid submission predictions")
    out=sample[[ID]].copy()
    out[TARGET]=out[ID].map(pd.Series(p,index=test[ID]))
    if out[TARGET].isna().any() or not out[ID].equals(sample[ID]):
        raise ValueError("Submission ID alignment failed")
    return out


def train(data, out, folds=3, quick=False, sample_rows=55000):
    start=time.time(); out.mkdir(parents=True,exist_ok=True)
    tr,te,sample,cols,y=read_data(data)
    x,xt=features(tr,cols),features(te,cols)
    summary={"train_rows":len(tr),"test_rows":len(te),"raw_features":len(cols),
             "engineered_columns":len(x.columns),"target_counts":{"0":int((y==0).sum()),"1":int(y.sum())},
             "train_missing":{c:int(tr[c].isna().sum()) for c in cols if tr[c].isna().any()},
             "test_missing":{c:int(te[c].isna().sum()) for c in cols if te[c].isna().any()},
             "duplicate_feature_rows_train":int(tr[cols].duplicated().sum()),
             "duplicate_feature_rows_test":int(te[cols].duplicated().sum())}
    (out/"data_summary.json").write_text(json.dumps(summary,indent=2))
    audit=pd.DataFrame({"feature":cols,"data_type":[str(tr[c].dtype) for c in cols],
                        "train_missing":[tr[c].isna().sum() for c in cols],
                        "test_missing":[te[c].isna().sum() for c in cols],
                        "train_unique":[tr[c].nunique() for c in cols]})
    audit.to_csv(out/"data_quality.csv",index=False)
    bars(out/"target_distribution.png","Training class distribution",["Not satisfied","Satisfied"],
         [int((y==0).sum()),int(y.sum())],lambda n:f"{n:,}",subtitle=f"{len(tr):,} labeled observations")
    missing=audit[audit.train_missing+audit.test_missing>0]
    if len(missing):
        labels=[]; nums=[]
        for row in missing.itertuples():
            labels.extend([f"{row.feature} (train)",f"{row.feature} (test)"])
            nums.extend([int(row.train_missing),int(row.test_missing)])
        bars(out/"missing_data.png","Missing values",labels,nums,lambda n:f"{n:,}",subtitle="Missing observations retained; explicit bin for missing numeric values")
    print("Data audit:",json.dumps(summary),flush=True)
    dev,hold=stratified_holdout(y,.15,SEED)
    yd=y[dev]; split=stratified_folds(yd,folds,SEED+1)
    configs={
        "linear_logistic":dict(kind="logistic",steps=180 if quick else 320),
        "hist_boost_depth4":dict(kind="boost",rounds=45 if quick else 95,depth=4,lr=.12,sample_rows=sample_rows),
        "hist_boost_depth6":dict(kind="boost",rounds=60 if quick else 135,depth=6,lr=.10,sample_rows=sample_rows),
    }
    def fit(name,z,yy,bins,seed,verbose=False):
        cfg=configs[name].copy(); kind=cfg.pop("kind")
        return (logistic_fit(z,yy,bins,seed,**cfg) if kind=="logistic" else
                boost_fit(z,yy,bins,seed,**cfg,verbose=verbose))
    oof={k:np.empty(len(dev),dtype=np.float32) for k in configs}; fold_scores={k:[] for k in configs}
    for i,valid in enumerate(split,1):
        mask=np.ones(len(dev),dtype=bool);mask[valid]=False
        idx=dev[mask]; vi=dev[valid]
        binner=Binner().fit(x,idx)
        z,_,bins=binner.transform(x,idx);zv,_,_=binner.transform(x,vi)
        for name in configs:
            t=time.time();print(f"Fold {i}/{folds}: {name}",flush=True)
            model=fit(name,z,y[idx],bins,SEED+i,verbose=True)
            p=predict(model,zv);oof[name][valid]=p
            score=auc(y[vi],p);fold_scores[name].append(score)
            print(f"  ROC-AUC {score:.6f} | {time.time()-t:.1f}s",flush=True)
        del z,zv
    results=[{"model":k,"oof_auc":auc(yd,p),"mean_fold_auc":float(np.mean(fold_scores[k])),
              "std_fold_auc":float(np.std(fold_scores[k])),
              **{f"fold_{i+1}_auc":v for i,v in enumerate(fold_scores[k])}} for k,p in oof.items()]
    results.sort(key=lambda r:r["oof_auc"],reverse=True)
    pd.DataFrame(results).to_csv(out/"model_comparison.csv",index=False)
    pd.DataFrame({ID:tr.iloc[dev][ID].to_numpy(),TARGET:yd,**oof}).to_csv(
        out/"development_oof_predictions.csv",index=False)
    chosen=[results[0]["model"]]; chosen_auc=results[0]["oof_auc"]
    trials=[]
    ranked=[r["model"] for r in results]
    for size in (2,3):
        members=ranked[:size];score=auc(yd,np.mean([oof[m] for m in members],axis=0))
        trials.append({"members":members,"oof_auc":score})
        if score>chosen_auc:
            chosen,chosen_auc=members,score
    bars(out/"model_comparison.png","Development out-of-fold ROC-AUC",
         [r["model"] for r in results],[r["oof_auc"] for r in results],
         lambda n:f"{n:.5f}",1.0,subtitle=f"{folds} stratified folds; higher is better")
    print(f"Selected {chosen}, OOF AUC {chosen_auc:.6f}",flush=True)
    b=Binner().fit(x,dev);z,names,bins=b.transform(x,dev);zh,_,_=b.transform(x,hold)
    ph=[]
    for name in chosen:
        print(f"Holdout fit: {name}",flush=True)
        model=fit(name,z,yd,bins,SEED,verbose=True)
        ph.append(predict(model,zh))
    p=np.mean(ph,axis=0); eval_metrics=metrics(y[hold],p)
    pd.DataFrame({ID:tr.iloc[hold][ID].to_numpy(),TARGET:y[hold],"probability":p}).to_csv(
        out/"holdout_predictions.csv",index=False)
    roc_chart(out/"holdout_roc.png",y[hold],p)
    print("Holdout:",json.dumps(eval_metrics),flush=True)
    del z,zh
    b=Binner().fit(x,np.arange(len(y)));z,names,bins=b.transform(x);zt,_,_=b.transform(xt)
    models=[];pt=[]
    for name in chosen:
        print(f"Full-data fit: {name}",flush=True)
        model=fit(name,z,y,bins,SEED,verbose=True)
        models.append(model);pt.append(predict(model,zt))
    pred=np.mean(pt,axis=0)
    submit=ensure_submission(sample,te,pred)
    submit.to_csv(out/"submission.csv",index=False,float_format="%.9f")
    with gzip.open(out/"trained_model.json.gz","wt",encoding="utf-8") as f:
        json.dump({"raw_features":cols,"binner":b.spec,"models":models,"model_names":chosen,
                   "encoded_feature_names":names,"seed":SEED,"positive_label":1},f,separators=(",",":"))
    imp=np.mean([importance(model,names) for model in models],axis=0)
    ranked_imp=np.argsort(-imp)[:15]
    pd.DataFrame({"feature":names,"relative_importance":imp}).sort_values("relative_importance",ascending=False).to_csv(
        out/"feature_importance.csv",index=False)
    bars(out/"feature_importance.png","Top model feature importances",
         [names[i] for i in ranked_imp],[float(imp[i]) for i in ranked_imp],lambda v:f"{v:.1%}",
         subtitle="Relative split gain or coefficient magnitude; not causal effects")
    report={**summary,"encoded_features":len(names),"seed":SEED,"folds":folds,"quick":quick,
            "model_configurations":configs,"development_rows":len(dev),"holdout_rows":len(hold),
            "model_comparison":results,"ensemble_trials":trials,"selected_models":chosen,
            "selected_development_oof_auc":chosen_auc,"holdout_metrics":eval_metrics,
            "submission_rows":len(submit),"submission_probability_min":float(pred.min()),
            "submission_probability_max":float(pred.max()),"elapsed_seconds":round(time.time()-start,2)}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    lines=["# Airline Satisfaction — Results","","## Dataset and method",
           f"- Labeled training rows: {len(tr):,}",f"- Competition test rows: {len(te):,}",
           f"- Positive rate: {y.mean():.2%}",f"- Raw features: {len(cols)}; engineered/binned encoding: {len(names)} features",
           "- Holdout: 15% stratified and untouched during model selection.",
           f"- Development validation: {folds}-fold stratified cross-validation.",
           "- Missing numeric values assigned a distinct bin. IDs excluded. No test labels used.",
           "- Local algorithms: NumPy logistic regression and two tuned histogram gradient-boosting models.",
           "", "## Development model comparison","",
           "| Model | Mean fold AUC | OOF AUC |","|---|---:|---:|"]
    lines.extend(f"| {r['model']} | {r['mean_fold_auc']:.6f} | {r['oof_auc']:.6f} |" for r in results)
    lines.extend(["","## Final independent holdout",
                  f"- Selected: {', '.join(chosen)}",
                  f"- Development OOF AUC: {chosen_auc:.6f}",
                  f"- Holdout ROC-AUC: **{eval_metrics['roc_auc']:.6f}**",
                  f"- Holdout accuracy at the 0.5 threshold: {eval_metrics['accuracy_at_0_5']:.2%}",
                  f"- Holdout log loss: {eval_metrics['log_loss']:.6f}",
                  f"- Final refit used all {len(tr):,} labeled observations.",
                  f"- Validated submission: {len(submit):,} rows in sample order, probability range {pred.min():.6f}–{pred.max():.6f}.",
                  "", "## Limitations",
                  "- These are local validation scores, not a Kaggle leaderboard submission or score.",
                  "- Synthetic competition records need not represent real airlines or passengers.",
                  "- Feature importance is predictive rather than causal.",
                  "- XGBoost/LightGBM/CatBoost were unavailable locally; the executed pipeline uses custom NumPy models. An optional standard-library benchmark is supplied separately."])
    (out/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("COMPLETE",json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("outputs"))
    p.add_argument("--folds",type=int,default=3)
    p.add_argument("--sample-rows",type=int,default=55000)
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    if a.folds<2 or a.sample_rows<100: p.error("folds >= 2 and sample-rows >= 100 required")
    train(a.data,a.out,a.folds,a.quick,a.sample_rows)
