"""Load PTB-XL 100 Hz records, build labels/metadata, cache to data/cache.

Outputs (data/cache):
  X100.npy          float32 [21799, 1000, 12], rows in ptbxl_database.csv order
  meta.parquet      ecg_id, patient_id, age, age_band, sex, strat_fold, labels, has_label
  features.parquet  hand-crafted features for the LightGBM baseline (unless --no-features)
Also writes results/data_summary.json (label prevalences, split sizes, leakage checks).
"""
import argparse
import ast
import json
import sys
import time

import numpy as np
import pandas as pd
import wfdb
from joblib import Parallel, delayed

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


def age_band(a):
    if a != a:
        return "unknown"
    if a < 40:
        return "<40"
    if a < 60:
        return "40-59"
    if a < 80:
        return "60-79"
    return "80+"  # includes PTB-XL's age>89 -> 300 coding


def build_meta():
    db = pd.read_csv(C.DATA_DIR / "ptbxl_database.csv")
    scp = pd.read_csv(C.DATA_DIR / "scp_statements.csv", index_col=0)
    diag = scp[scp.diagnostic == 1]["diagnostic_class"].to_dict()
    codes = db.scp_codes.apply(ast.literal_eval)
    Y = np.zeros((len(db), len(C.CLASSES)), dtype=np.uint8)
    for i, d in enumerate(codes):
        for key in d:  # standard PTB-XL aggregation: every diagnostic code, regardless of likelihood
            cls = diag.get(key)
            if cls in C.SUPERCLASSES:
                Y[i, C.CLASSES.index(cls)] = 1
        if "AFIB" in d or "AFLT" in d:
            Y[i, C.CLASSES.index("AFIB")] = 1
    meta = pd.DataFrame({
        "ecg_id": db.ecg_id.astype("int64"),
        "patient_id": db.patient_id.astype("int64"),
        "age": db.age.astype("float32"),
        "sex": db.sex.astype("int8"),
        "strat_fold": db.strat_fold.astype("int8"),
        "filename_lr": db.filename_lr,
    })
    meta["age_band"] = meta.age.apply(age_band)
    for j, c in enumerate(C.CLASSES):
        meta[c] = Y[:, j]
    meta["has_label"] = Y.sum(1) > 0
    return meta


def _read(fn):
    sig, fields = wfdb.rdsamp(str(C.DATA_DIR / fn))
    assert fields["sig_name"] == C.LEADS, fields["sig_name"]
    assert sig.shape == (1000, 12)
    return sig.astype(np.float32)


def summarise(meta):
    out = {"n_records": int(len(meta)), "n_patients": int(meta.patient_id.nunique()),
           "n_with_label": int(meta.has_label.sum()),
           "n_without_any_label_excluded": int((~meta.has_label).sum()), "splits": {}}
    use = meta[meta.has_label]
    splits = {"train": use[use.strat_fold.isin(C.TRAIN_FOLDS)], "val": use[use.strat_fold == C.VAL_FOLD],
              "test": use[use.strat_fold == C.TEST_FOLD]}
    for name, d in splits.items():
        out["splits"][name] = {
            "n_ecgs": int(len(d)), "n_patients": int(d.patient_id.nunique()),
            "prevalence": {c: round(float(d[c].mean()), 4) for c in C.CLASSES},
            "n_positive": {c: int(d[c].sum()) for c in C.CLASSES},
            "female_frac": round(float((d.sex == 1).mean()), 4),
            "age_band_counts": {b: int((d.age_band == b).sum()) for b in C.AGE_BANDS},
            "age_unknown": int((d.age_band == "unknown").sum()),
        }
    pt = {k: set(v.patient_id) for k, v in splits.items()}
    out["leakage_check_patient_overlap"] = {
        "train&val": len(pt["train"] & pt["val"]), "train&test": len(pt["train"] & pt["test"]),
        "val&test": len(pt["val"] & pt["test"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = build_meta()
    meta.to_parquet(C.CACHE_DIR / "meta.parquet", index=False)
    xp = C.CACHE_DIR / "X100.npy"
    if a.force or not xp.exists():
        t = time.time()
        sigs = Parallel(n_jobs=a.jobs, batch_size=64)(delayed(_read)(f) for f in meta.filename_lr)
        X = np.stack(sigs).astype(np.float32)
        assert np.isfinite(X).all(), "non-finite samples in signals"
        np.save(xp, X)
        print(f"signals cached {X.shape} in {time.time() - t:.0f}s")
    else:
        print("signals cache exists, skipping (use --force)")
    summ = summarise(meta)
    with open(C.RESULTS_DIR / "data_summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=1))
    if not a.no_features:
        import features
        features.build_all(jobs=a.jobs)


if __name__ == "__main__":
    main()
