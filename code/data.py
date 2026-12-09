"""Data access: cached PTB-XL arrays, official splits, train-only z-scoring, lead set-ups."""
import numpy as np
import pandas as pd

import config as C


def load_meta():
    return pd.read_parquet(C.CACHE_DIR / "meta.parquet")


def split_indices(meta, smoke=False, seed=0):
    """Row indices per split. Records with none of the 6 labels are excluded (as in the
    PTB-XL benchmark). Smoke mode takes a small deterministic random subset."""
    ok = meta.has_label.values
    fold = meta.strat_fold.values
    idx = {
        "train": np.where(ok & np.isin(fold, C.TRAIN_FOLDS))[0],
        "val": np.where(ok & (fold == C.VAL_FOLD))[0],
        "test": np.where(ok & (fold == C.TEST_FOLD))[0],
    }
    if smoke:
        rng = np.random.default_rng(seed)
        n = {"train": 1200, "val": 500, "test": 600}
        idx = {k: np.sort(rng.choice(v, n[k], replace=False)) for k, v in idx.items()}
    return idx


def load_splits(setup, smoke=False):
    """Returns dict split -> dict(X [n, channels, 1000] float32 z-scored, y [n, 6], meta DataFrame)."""
    meta = load_meta()
    X = np.load(C.CACHE_DIR / "X100.npy", mmap_mode="r")
    idx = split_indices(meta, smoke=smoke)
    leads = C.SETUPS[setup]
    # per-lead z-score with training-set statistics only (all 12 leads, then select)
    Xtr = np.asarray(X[idx["train"]])
    mu = Xtr.mean(axis=(0, 1))
    sd = Xtr.std(axis=(0, 1)) + 1e-8
    del Xtr
    out = {}
    for name, ii in idx.items():
        x = (np.asarray(X[ii]) - mu) / sd
        x = np.ascontiguousarray(x[:, :, leads].transpose(0, 2, 1), dtype=np.float32)
        m = meta.iloc[ii].reset_index(drop=True)
        out[name] = dict(X=x, y=m[C.CLASSES].values.astype(np.float32), meta=m, rows=ii)
    out["norm"] = dict(mean=mu.tolist(), std=sd.tolist())
    return out
