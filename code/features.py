"""Hand-crafted per-lead features for the non-deep (LightGBM) baseline.

R-peak detector: a compact Pan-Tompkins-style detector built on scipy only
(band-pass 5-15 Hz -> derivative -> squaring -> 150 ms moving-window integration ->
scipy.signal.find_peaks with a data-driven height and 250 ms refractory distance, then
refinement to the band-passed maximum within +-50 ms). Chosen because it is fast
(about 1 ms per lead at 100 Hz), polarity independent (works for negative-QRS leads such
as aVR), needs no extra dependency, and is a standard, well-understood detector.
Features use the ECG only (no age / sex) so the comparison with the deep models is fair.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

_SOS = butter(2, [5, 15], btype="band", fs=C.FS, output="sos")
_PCTS = [1, 5, 25, 50, 75, 95, 99]
FEATURE_NAMES = (
    ["mean", "std", "min", "max", "ptp"] + [f"p{p}" for p in _PCTS]
    + ["skew", "kurt", "mad", "mean_abs_diff", "mean_cross_rate", "bp_0.5-5", "bp_5-15", "bp_15-40", "bp_tot",
       "n_peaks", "hr_mean", "rr_mean", "rr_median", "rr_sd", "rr_cv", "rr_range", "rmssd", "nrmssd", "pnn50",
       "r_amp_mean", "r_amp_sd", "r_amp_cv"]
)


def detect_rpeaks(x, fs=C.FS):
    """x: 1-D lead signal. Returns sample indices of detected R peaks."""
    f = sosfiltfilt(_SOS, x)
    d = np.gradient(f)
    w = max(1, int(0.15 * fs))
    mwi = np.convolve(d * d, np.ones(w) / w, mode="same")
    p99 = np.percentile(mwi, 99)
    if p99 <= 0:
        return np.array([], dtype=int)
    pk, _ = find_peaks(mwi, height=0.3 * p99, distance=int(0.25 * fs))
    r = int(0.05 * fs)
    out = []
    af = np.abs(f)
    for p in pk:
        lo, hi = max(0, p - 2 * r), min(len(x), p + r)  # integration lags the QRS slightly
        out.append(lo + int(np.argmax(af[lo:hi])))
    return np.unique(np.array(out, dtype=int))


def lead_features(x, fs=C.FS):
    """x: 1-D raw lead (mV). Returns dict of features."""
    o = {}
    o["mean"], o["std"] = x.mean(), x.std()
    o["min"], o["max"] = x.min(), x.max()
    o["ptp"] = o["max"] - o["min"]
    for p, v in zip(_PCTS, np.percentile(x, _PCTS)):
        o[f"p{p}"] = v
    o["skew"], o["kurt"] = skew(x), kurtosis(x)
    o["mad"] = np.median(np.abs(x - np.median(x)))
    o["mean_abs_diff"] = np.abs(np.diff(x)).mean()
    xc = x - x.mean()
    o["mean_cross_rate"] = (np.sum(xc[:-1] * xc[1:] < 0)) / len(x)
    fr, pw = welch(x, fs=fs, nperseg=256)
    tot = pw.sum() + 1e-12
    for nm, (a, b) in {"bp_0.5-5": (0.5, 5), "bp_5-15": (5, 15), "bp_15-40": (15, 40)}.items():
        o[nm] = pw[(fr >= a) & (fr < b)].sum() / tot
    o["bp_tot"] = np.log(tot)
    pk = detect_rpeaks(x, fs)
    o["n_peaks"] = len(pk)
    nan = np.nan
    if len(pk) >= 3:
        rr = np.diff(pk) / fs * 1000.0  # ms
        dr = np.diff(rr)
        o["rr_mean"], o["rr_median"], o["rr_sd"] = rr.mean(), np.median(rr), rr.std()
        o["hr_mean"] = 60000.0 / rr.mean()
        o["rr_cv"] = o["rr_sd"] / o["rr_mean"]
        o["rr_range"] = rr.max() - rr.min()
        o["rmssd"] = np.sqrt(np.mean(dr ** 2))
        o["nrmssd"] = o["rmssd"] / o["rr_mean"]
        o["pnn50"] = np.mean(np.abs(dr) > 50)
        amp = x[pk] - np.median(x)
        o["r_amp_mean"], o["r_amp_sd"] = amp.mean(), amp.std()
        o["r_amp_cv"] = amp.std() / (abs(amp.mean()) + 1e-6)
    else:
        for k in ["rr_mean", "rr_median", "rr_sd", "hr_mean", "rr_cv", "rr_range", "rmssd", "nrmssd", "pnn50",
                  "r_amp_mean", "r_amp_sd", "r_amp_cv"]:
            o[k] = nan
    return o


def record_features(sig):
    """sig: [1000, 12] -> 1-D float32 vector ordered lead-major."""
    row = []
    for j in range(sig.shape[1]):
        f = lead_features(sig[:, j].astype(np.float64))
        row.extend(f[k] for k in FEATURE_NAMES)
    return np.array(row, dtype=np.float32)


def _chunk(X):
    return np.stack([record_features(s) for s in X])


def feature_columns():
    return [f"{l}_{k}" for l in C.LEADS for k in FEATURE_NAMES]


def build_all(jobs=8):
    t = time.time()
    X = np.load(C.CACHE_DIR / "X100.npy", mmap_mode="r")
    meta = pd.read_parquet(C.CACHE_DIR / "meta.parquet")
    chunks = [np.array(X[i:i + 200]) for i in range(0, len(X), 200)]
    res = Parallel(n_jobs=jobs)(delayed(_chunk)(c) for c in chunks)
    F = pd.DataFrame(np.concatenate(res), columns=feature_columns())
    F.insert(0, "ecg_id", meta.ecg_id.values)
    F.to_parquet(C.CACHE_DIR / "features.parquet", index=False)
    print(f"features {F.shape} in {time.time() - t:.0f}s; NaN frac {F.iloc[:, 1:].isna().mean().mean():.4f}")


def columns_for_setup(setup):
    leads = [C.LEADS[i] for i in C.SETUPS[setup]]
    return [f"{l}_{k}" for l in leads for k in FEATURE_NAMES]


if __name__ == "__main__":
    build_all()
