"""Predict using the already-trained offline model; no refitting required."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numpy_train import ID, TARGET, Binner, features, predict, ensure_submission


def run(model_path, test_path, sample_path, out):
    with gzip.open(model_path, "rt", encoding="utf-8") as f:
        saved = json.load(f)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)
    if list(sample) != [ID, TARGET] or not test[ID].is_unique or not sample[ID].is_unique:
        raise ValueError("Invalid test/sample IDs")
    if set(test[ID]) != set(sample[ID]) or TARGET in test:
        raise ValueError("Test/sample schema or IDs do not match")
    raw_features = saved["raw_features"]
    if set(test.columns) != set(raw_features) | {ID}:
        raise ValueError("Unexpected test features")
    xt = features(test, raw_features)
    z, names, _ = Binner(saved["binner"]).transform(xt)
    if names != saved["encoded_feature_names"]:
        raise ValueError("Encoded features do not match trained model")
    p = np.mean([predict(m, z) for m in saved["models"]], axis=0)
    df = ensure_submission(sample, test, p)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.9f")
    print(f"Validated {len(df):,} predictions; saved {out}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("outputs/trained_model.json.gz"))
    p.add_argument("--test", type=Path, default=Path("data/test.csv"))
    p.add_argument("--sample", type=Path, default=Path("data/sample_submission.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/submission_reproduced.csv"))
    a = p.parse_args()
    run(a.model, a.test, a.sample, a.out)
