"""Shared helpers for the first-revision analyses (rev1_*.py). Uses only saved model outputs; nothing is retrained.

Conventions copied from the paper's code (evaluate.py, aggregate.py):
  * per run: temperature T_c and the 90%-specificity threshold are recomputed from the saved validation
    predictions with evaluate.fit_temperature / evaluate.val_thresholds (checked against metrics.json);
  * test sets are identical across runs, so one set of 1,000 patient-level resamples (evaluate.patient_resamples,
    seed config.BOOT_SEED) is shared by every run; a resample is stored as a vector of record weights (counts);
  * per seed first, then averaged: estimate = mean over seeds of the per-seed point estimate, 95% CI = 2.5/97.5
    percentiles of the seed-averaged bootstrap values, SD = SD over seeds (ddof = 1);
  * paired difference (lead I minus 12 leads) = difference of the seed-averaged bootstrap values within each
    resample; two-sided bootstrap p as in aggregate.paired_table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate as A
import config as C
import evaluate as E

RES = C.RESULTS_DIR
OUT = RES / "rev1"
OUT.mkdir(parents=True, exist_ok=True)
NC = len(C.CLASSES)
B = C.N_BOOT
NBINS = C.ECE_BINS


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ runs
class Run:
    def __init__(self, model, setup, seed, d):
        self.model, self.setup, self.seed, self.dir = model, setup, seed, Path(d)
        va, te = E.load_preds(d, "val"), E.load_preds(d, "test")
        self.yv, self.zv = va["y"].astype(np.float64), va["logits"].astype(np.float64)
        self.yt, self.zt = te["y"].astype(np.float64), te["logits"].astype(np.float64)
        self.pid, self.ecg = te["patient_id"], te["ecg_id"]
        self.sex, self.band, self.age = te["sex"], te["age_band"], te["age"]
        mj = json.load(open(Path(d) / "metrics.json"))
        self.T = np.array([E.fit_temperature(self.yv[:, j], self.zv[:, j]) for j in range(NC)])
        Tj = np.array([mj["temperature"][c] for c in C.CLASSES])
        assert np.allclose(self.T, Tj, rtol=1e-9), (d, self.T, Tj)
        _, self.thr = E.val_thresholds(self.yv, self.zv)  # logit threshold, 90% validation specificity
        pj = np.array([mj["thresholds_prob"]["v90"][c] for c in C.CLASSES])
        assert np.allclose(sigmoid(self.thr), pj, rtol=1e-6, atol=1e-9), (d,)


_RUNS = None


def all_runs():
    """{(model, setup): [Run sorted by seed]}"""
    global _RUNS
    if _RUNS is None:
        _RUNS = {}
        for (model, setup), dirs in A.discover(RES).items():
            _RUNS[(model, setup)] = [Run(model, setup, s, dirs[s]) for s in sorted(dirs)]
        for k, rs in _RUNS.items():  # same test set in every run
            assert all(np.array_equal(r.ecg, _RUNS[("xresnet1d", "12lead")][0].ecg) for r in rs), k
    return _RUNS


def ref_run():
    return all_runs()[("xresnet1d", "12lead")][0]


_W = None


def weights():
    """[1 + B, n] record weights: row 0 = all ones (point estimate), rows 1.. = patient-level bootstrap counts."""
    global _W
    if _W is None:
        r = ref_run()
        n = len(r.ecg)
        rs = E.patient_resamples(r.pid, B)
        W = np.ones((B + 1, n), dtype=np.float64)
        for b, idx in enumerate(rs):
            W[b + 1] = np.bincount(idx, minlength=n)
        _W = W
    return _W


# ------------------------------------------------------------------ weighted metric primitives
def w_auroc(W, y, s, mask=None):
    """AUROC under record weights W [R, n] (ties get half credit, as scipy rankdata-based E.auroc)."""
    if mask is not None:
        W = W * mask[None, :]
    y = y.astype(np.float64)
    o = np.argsort(s, kind="stable")
    ss, ys, Ws = s[o], y[o], W[:, o]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    Pg = np.add.reduceat(Ws * ys, starts, axis=1)
    Ng = np.add.reduceat(Ws * (1 - ys), starts, axis=1)
    before = np.cumsum(Ng, axis=1) - Ng
    num = (Pg * (before + 0.5 * Ng)).sum(1)
    den = Pg.sum(1) * Ng.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def w_counts(W, y, pred, mask=None):
    """tp, fp, fn, tn per resample (weights W [R, n]); pred boolean array."""
    m = np.ones(len(y), bool) if mask is None else mask
    pos, neg = (y == 1) & m, (y == 0) & m
    tp = W @ (pos & pred).astype(np.float64)
    fn = W @ (pos & ~pred).astype(np.float64)
    fp = W @ (neg & pred).astype(np.float64)
    tn = W @ (neg & ~pred).astype(np.float64)
    return tp, fp, fn, tn


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def op_stats(W, y, z, thr, mask=None):
    """sens, spec, ppv, npv at the frozen threshold (prediction = logit > thr, as in evaluate.block)."""
    tp, fp, fn, tn = w_counts(W, y, z > thr, mask)
    return dict(sens=_div(tp, tp + fn), spec=_div(tn, tn + fp), ppv=_div(tp, tp + fp), npv=_div(tn, tn + fn))


# ------------------------------------------------------------------ calibration primitives
def _bins(p):
    return np.minimum((p * NBINS).astype(int), NBINS - 1)


def cal_metrics(W, y, z, want_logistic=True):
    """ECE (15 equal-width bins on p, as evaluate.ece_score), Brier, Murphy decomposition on the same bins,
    logistic recalibration intercept/slope (joint fit of y ~ a + b*z) and calibration-in-the-large (a with b = 1).
    Returns dict name -> array [R]. z = logit of the evaluated probabilities."""
    p = sigmoid(z)
    N = W.sum(1)
    oh = np.zeros((len(y), NBINS))
    oh[np.arange(len(y)), _bins(p)] = 1.0
    nb = W @ oh
    sp = W @ (oh * p[:, None])
    sy = W @ (oh * y[:, None])
    ece = np.abs(sy - sp).sum(1) / N
    brier = (W @ ((p - y) ** 2)) / N
    obar = (W @ y) / N
    with np.errstate(invalid="ignore", divide="ignore"):
        pm, om = sp / nb, sy / nb
        rel = np.nansum(nb * (pm - om) ** 2, 1) / N
        res = np.nansum(nb * (om - obar[:, None]) ** 2, 1) / N
    unc = obar * (1 - obar)
    out = dict(ece=ece, brier=brier, reliability=rel, resolution=res, uncertainty=unc,
               within_bin_residual=brier - (rel - res + unc))
    if want_logistic:
        a, b = _logistic_fit(W, y, z)
        out["cal_intercept"], out["cal_slope"] = a, b
        out["cal_citl"] = _citl_fit(W, y, z)
    return out


def _loglik(W, y, a, b, u):
    eta = a[:, None] + b[:, None] * u[None, :]
    return (W * (y[None, :] * eta - np.logaddexp(0, eta))).sum(1)


def _logistic_fit(W, y, z, iters=100):
    """Weighted logistic regression y ~ a + b*z by Newton's method with step halving (per resample), run on the
    standardised logit u = (z - m)/s for conditioning and mapped back. Warns if any resample has not converged."""
    m, sd = float(np.mean(z)), float(np.std(z)) + 1e-12
    u = (z - m) / sd
    R = W.shape[0]
    a, b = np.zeros(R), np.ones(R) * 0.0
    ll = _loglik(W, y, a, b, u)
    for _ in range(iters):
        eta = a[:, None] + b[:, None] * u[None, :]
        p = sigmoid(eta)
        r = W * (y[None, :] - p)
        ga, gb = r.sum(1), (r * u).sum(1)
        w2 = W * p * (1 - p)
        haa, hab, hbb = w2.sum(1), (w2 * u).sum(1), (w2 * u * u).sum(1)
        det = haa * hbb - hab ** 2 + 1e-12
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step = np.ones(R)
        for _h in range(30):  # halve the step where the likelihood would fall
            an, bn = a + step * da, b + step * db
            lln = _loglik(W, y, an, bn, u)
            bad = lln < ll - 1e-12
            if not bad.any():
                break
            step = np.where(bad, step * 0.5, step)
        a, b, ll = a + step * da, b + step * db, _loglik(W, y, a + step * da, b + step * db, u)
        if max(np.abs(ga).max(), np.abs(gb).max()) < 1e-8 * max(1.0, W.sum(1).max()):
            break
    else:
        import warnings
        warnings.warn("logistic recalibration: Newton iterations did not reach the gradient tolerance")
    bb = b / sd
    return a - bb * m, bb


def _citl_fit(W, y, z, iters=100):
    """Calibration-in-the-large: intercept with the slope fixed at 1 (offset logit), Newton with step halving."""
    a = np.zeros(W.shape[0])

    def ll(a_):
        eta = a_[:, None] + z[None, :]
        return (W * (y[None, :] * eta - np.logaddexp(0, eta))).sum(1)

    cur = ll(a)
    for _ in range(iters):
        p = sigmoid(a[:, None] + z[None, :])
        g = (W * (y[None, :] - p)).sum(1)
        h = (W * p * (1 - p)).sum(1) + 1e-12
        d = g / h
        step = np.ones_like(a)
        for _h in range(30):
            lln = ll(a + step * d)
            bad = lln < cur - 1e-12
            if not bad.any():
                break
            step = np.where(bad, step * 0.5, step)
        a = a + step * d
        cur = ll(a)
        if np.abs(g).max() < 1e-8 * max(1.0, W.sum(1).max()):
            break
    return a


# ------------------------------------------------------------------ seed combination
def combine(vals):
    """vals: list over seeds of arrays [1 + B] (row 0 = point). -> dict est, sd, lo, hi, draws(mean over seeds)."""
    v = np.array(vals)  # [S, 1+B]
    pts = v[:, 0]
    dm = v[:, 1:].mean(0)
    lo, hi = np.nanpercentile(dm, [2.5, 97.5])
    return dict(est=float(np.mean(pts)), sd=float(np.std(pts, ddof=1)) if len(pts) > 1 else np.nan,
                lo=float(lo), hi=float(hi), draws=dm, n_seeds=len(pts))


def diff(a, b):
    """b - a, paired by resample. a, b outputs of combine()."""
    d = b["draws"] - a["draws"]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    nb = int(np.isfinite(d).sum())
    p = min(1.0, 2 * (min(np.sum(d <= 0), np.sum(d >= 0)) + 1) / (nb + 1))
    return dict(delta=b["est"] - a["est"], lo=float(lo), hi=float(hi), p=float(p))


def save(df, name):
    df.to_csv(OUT / name, index=False, float_format="%.6f")
    print("wrote", OUT / name, len(df), "rows", flush=True)
