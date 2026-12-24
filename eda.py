"""Additional descriptive satisfaction rates from the labeled dataset."""
from pathlib import Path
import argparse
import pandas as pd
from numpy_train import target_values, bars


def run(data, out):
    tr = pd.read_csv(data / "train.csv")
    tr["satisfaction_binary"] = target_values(tr["satisfaction"])
    frames = []
    for col in ("Class", "Type of Travel", "Customer Type", "Online boarding",
                "Inflight wifi service", "Age"):
        if col not in tr:
            continue
        v = (pd.cut(tr[col], bins=[0, 18, 30, 45, 60, 100], include_lowest=True)
             if col == "Age" else tr[col])
        rates = tr.groupby(v, observed=True)["satisfaction_binary"].agg(["size", "mean"]).reset_index()
        rates.columns = ["value", "observations", "satisfaction_rate"]
        rates.insert(0, "feature", col)
        frames.append(rates)
    result = pd.concat(frames, ignore_index=True)
    out.mkdir(exist_ok=True, parents=True)
    result.to_csv(out / "satisfaction_segments.csv", index=False)
    for column, name in [("Class", "satisfaction_by_class.png"),
                         ("Online boarding", "satisfaction_by_boarding.png")]:
        r = result[result.feature == column]
        if len(r):
            bars(out / name, f"Satisfaction by {column.lower()}",
                 [str(v) for v in r.value], r.satisfaction_rate.tolist(),
                 lambda n: f"{n:.1%}", max_val=1,
                 subtitle="Descriptive training-set rates; association does not establish causation")
    print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()
    run(a.data, a.out)
