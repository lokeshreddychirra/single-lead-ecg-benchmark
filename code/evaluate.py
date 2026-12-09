"""Evaluation: metrics, temperature scaling, patient-level bootstrap, DeLong test.

  python evaluate.py --run results/12lead__xresnet1d__seed0      (re-evaluate one run)

Conventions
  * Scores used for ranking metrics are logits (probabilities saturate to ties in float32).
  * Per-class temperature scaling: T_c = argmin NLL on the validation fold (fold 9);
    calibrated logit = logit / T_c. This is monotone, so AUROC, AUPRC, sensitivity at fixed
    specificity and F1 at (correspondingly rescaled) val-chosen thresholds are unchanged by
    construction; ECE and Brier change. Both versions are stored for completeness.
  * F1 threshold per class = argmax F1 on the validation fold. "sens_v90"/"spec_v90" =
    sensitivity/specificity on the subgroup at the validation-derived 90%-specificity threshold
    (fixed operating point); "sens90" = sensitivity at 90% specificity on the evaluated set itself.
  * Patient-level bootstrap: test patients are resampled with replacement (1000 draws, fixed seed,
    thresholds and T held fixed). All runs share the test set ordering, hence identical draws,
    which makes cross-run differences paired.
"""
import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, rankdata

import config as C

GROUPS = ["all", "sex=male", "sex=female"] + [f"age={b}" for b in C.AGE_BANDS]
METRICS = ["auroc", "auprc", "f1", "ece", "brier", "sens90", "sens_v90", "spec_v90"]
CALIBS = ["uncal", "cal"]
CLS_ALL = C.CLASSES + ["macro"]
NC = len(C.CLASSES)


def vector_names():
    return [f"{g}|{c}|{m}|{k}" for g in GROUPS for c in CALIBS for m in METRICS for k in CLS_ALL]


NAMES = vector_names()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ metric primitives
def auroc(y, s):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, s):
    """Average precision (step-wise, as sklearn). Ties are rare for continuous logits."""
    n1 = int(y.sum())
    if n1 == 0:
        return np.nan
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * ys).sum() / n1)


def sens_at_spec(y, s, spec=0.9):
    """Sensitivity at the most permissive threshold with specificity >= spec (no interpolation)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    thr = _thr_for_spec(neg, spec)
    return float(np.mean(pos > thr))


def _thr_for_spec(neg, spec=0.9):
    n0 = len(neg)
    k = int(np.floor((1 - spec) * n0 + 1e-9))  # number of negatives allowed above threshold
    k = min(k, n0 - 1)
    return np.partition(neg, n0 - 1 - k)[n0 - 1 - k]  # k-th largest negative


def ece_score(y, p, bins=C.ECE_BINS):
    if len(y) == 0:
        return np.nan
    b = np.minimum((p * bins).astype(int), bins - 1)
    cnt = np.bincount(b, minlength=bins)
    sp = np.bincount(b, weights=p, minlength=bins)
    sy = np.bincount(b, weights=y, minlength=bins)
    nz = cnt > 0
    return float(np.sum(np.abs(sy[nz] - sp[nz])) / len(y))  # sum_b n_b/N * |acc_b - conf_b|


def f1_at(y, s, thr):
    pred = s >= thr
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else 0.0


def best_f1_threshold(y, s):
    o = np.argsort(-s, kind="stable")
    ss, ys = s[o], y[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = ys.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    last = np.r_[ss[1:] != ss[:-1], True]  # only distinct-threshold positions
    f1 = np.where(last, f1, -1)
    return float(ss[int(np.argmax(f1))])


def fit_temperature(y, z):
    """argmin_T mean BCE(sigmoid(z/T), y), T in [e^-3, e^3]."""
    def nll(lt):
        zz = z / np.exp(lt)
        return float(np.mean(np.logaddexp(0, zz) - y * zz))
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def val_thresholds(yv, zv):
    f1 = np.array([best_f1_threshold(yv[:, j], zv[:, j]) for j in range(NC)])
    v90 = np.array([_thr_for_spec(zv[yv[:, j] == 0, j], 0.9) for j in range(NC)])
    return f1, v90


# ------------------------------------------------------------------ metric blocks
def block(y, z, thr_f1, thr_v90, ref=None):
    """Per-class metrics for logits z. If ref is given (monotone-transformed scores), only
    ECE and Brier are recomputed and the rest copied from ref."""
    out = {m: np.full(NC, np.nan) for m in METRICS}
    if len(y) == 0:
        return out
    p = sigmoid(z)
    for j in range(NC):
        yj, zj, pj = y[:, j], z[:, j], p[:, j]
        out["brier"][j] = np.mean((pj - yj) ** 2)
        out["ece"][j] = ece_score(yj, pj)
        if ref is not None:
            for m in ("auroc", "auprc", "f1", "sens90", "sens_v90", "spec_v90"):
                out[m][j] = ref[m][j]
            continue
        out["f1"][j] = f1_at(yj, zj, thr_f1[j])
        n1 = int(yj.sum())
        if 0 < n1 < len(yj):
            out["auroc"][j] = auroc(yj, zj)
            out["auprc"][j] = auprc(yj, zj)
            out["sens90"][j] = sens_at_spec(yj, zj)
            out["sens_v90"][j] = np.mean(zj[yj == 1] > thr_v90[j])
            out["spec_v90"][j] = np.mean(zj[yj == 0] <= thr_v90[j])
    return out


def compute_vector(y, zu, zc, T, thr, gmasks, idx=None):
    if idx is not None:
        y, zu, zc = y[idx], zu[idx], zc[idx]
        gmasks = [m[idx] for m in gmasks]
    vec = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mk in gmasks:
            yy, a, b = y[mk], zu[mk], zc[mk]
            bu = block(yy, a, thr["f1"], thr["v90"])
            bc = block(yy, b, thr["f1"] / T, thr["v90"] / T, ref=bu)
            for blk in (bu, bc):
                for m in METRICS:
                    vec.extend(blk[m].tolist() + [float(np.nanmean(blk[m]))])
    return np.array(vec, dtype=np.float64)


def group_masks(sex, age_band):
    m = [np.ones(len(sex), bool), sex == 0, sex == 1]
    m += [age_band == b for b in C.AGE_BANDS]
    return m


def patient_resamples(patient_id, n_boot, seed=C.BOOT_SEED):
    """List of row-index arrays; patients resampled with replacement."""
    pids, inv = np.unique(patient_id, return_inverse=True)
    rows = [np.where(inv == k)[0] for k in range(len(pids))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        dp = rng.integers(0, len(pids), len(pids))
        out.append(np.concatenate([rows[k] for k in dp]))
    return out


# ------------------------------------------------------------------ run-level evaluation
def load_preds(run_dir, split):
    d = np.load(Path(run_dir) / f"preds_{split}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def evaluate_run(run_dir, n_boot=C.N_BOOT):
    run_dir = Path(run_dir)
    va, te = load_preds(run_dir, "val"), load_preds(run_dir, "test")
    yv, zv = va["y"].astype(np.float64), va["logits"].astype(np.float64)
    yt, zt = te["y"].astype(np.float64), te["logits"].astype(np.float64)
    T = np.array([fit_temperature(yv[:, j], zv[:, j]) for j in range(NC)])
    thr_f1, thr_v90 = val_thresholds(yv, zv)
    thr = dict(f1=thr_f1, v90=thr_v90)
    ztc = zt / T
    gm = group_masks(te["sex"], te["age_band"])
    point = compute_vector(yt, zt, ztc, T, thr, gm)
    draws = np.zeros((n_boot, len(NAMES)), dtype=np.float32)
    for b, idx in enumerate(patient_resamples(te["patient_id"], n_boot)):
        draws[b] = compute_vector(yt, zt, ztc, T, thr, gm, idx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    ehash = hashlib.sha1(te["ecg_id"].astype(np.int64).tobytes()).hexdigest()
    np.savez_compressed(run_dir / "boot.npz", draws=draws, point=point, names=np.array(NAMES), ecg_hash=ehash)

    groups = {}
    for i, nm in enumerate(NAMES):
        g, c, m, k = nm.split("|")
        groups.setdefault(g, {}).setdefault(c, {}).setdefault(m, {})[k] = dict(
            est=_f(point[i]), lo=_f(lo[i]), hi=_f(hi[i]))
    sizes = {g: dict(n=int(mk.sum()), n_pos={c: int(yt[mk, j].sum()) for j, c in enumerate(C.CLASSES)})
             for g, mk in zip(GROUPS, gm)}
    val_ece_u = [ece_score(yv[:, j], sigmoid(zv[:, j])) for j in range(NC)]
    val_ece_c = [ece_score(yv[:, j], sigmoid(zv[:, j] / T[j])) for j in range(NC)]
    info = {}
    if (run_dir / "run_info.json").exists():
        info = json.load(open(run_dir / "run_info.json"))
    res = dict(
        run=run_dir.name, info=info, n_boot=n_boot, boot_seed=C.BOOT_SEED,
        temperature=dict(zip(C.CLASSES, T.tolist())),
        thresholds_prob=dict(f1=dict(zip(C.CLASSES, sigmoid(thr_f1).tolist())),
                             v90=dict(zip(C.CLASSES, sigmoid(thr_v90).tolist()))),
        val=dict(macro_auroc=float(np.mean([auroc(yv[:, j], zv[:, j]) for j in range(NC)])),
                 ece_uncal_macro=float(np.mean(val_ece_u)), ece_cal_macro=float(np.mean(val_ece_c))),
        group_sizes=sizes, groups=groups,
        note="est/lo/hi = point estimate and 2.5/97.5 percentiles of the patient-level bootstrap; "
             "'cal' = after per-class temperature scaling fit on fold 9 (rank metrics identical by construction).")
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(res, f, indent=1)
    return res


def _f(x):
    return None if not np.isfinite(x) else round(float(x), 6)


def load_boot(run_dir):
    d = np.load(Path(run_dir) / "boot.npz", allow_pickle=False)
    return d["draws"], d["point"], list(d["names"]), str(d["ecg_hash"])


def calibrated_probs(run_dir, split="test"):
    """(uncalibrated, calibrated) probabilities for a stored run."""
    m = json.load(open(Path(run_dir) / "metrics.json"))
    T = np.array([m["temperature"][c] for c in C.CLASSES])
    z = load_preds(run_dir, split)["logits"].astype(np.float64)
    return sigmoid(z), sigmoid(z / T)


def reliability(y, p, bins=C.ECE_BINS):
    b = np.minimum((p * bins).astype(int), bins - 1)
    cnt = np.bincount(b, minlength=bins)
    sp = np.bincount(b, weights=p, minlength=bins)
    sy = np.bincount(b, weights=y, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sp / cnt, sy / cnt, cnt


# ------------------------------------------------------------------ DeLong
def _structural(y, S):
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    y = np.asarray(y).astype(int)
    pos, neg = S[:, y == 1], S[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([rankdata(r) for r in pos])
    ty = np.array([rankdata(r) for r in neg])
    tz = np.array([rankdata(r) for r in np.concatenate([pos, neg], axis=1)])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_auc_ci(y, s, alpha=0.05):
    a, cov = _structural(y, s)
    se = float(np.sqrt(cov[0, 0]))
    z = norm.ppf(1 - alpha / 2)
    return float(a[0]), float(a[0] - z * se), float(a[0] + z * se)


def delong_test(y, s1, s2):
    """Two-sided DeLong test for correlated AUCs (same subjects). Returns dict."""
    aucs, cov = _structural(y, np.vstack([s1, s2]))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var <= 1e-18:
        z, p, se = 0.0, 1.0, 0.0
    else:
        se = float(np.sqrt(var))
        z = diff / se
        p = float(2 * norm.sf(abs(z)))
    q = norm.ppf(0.975)
    return dict(auc1=float(aucs[0]), auc2=float(aucs[1]), diff=diff, se=se, z=float(z), p=p,
                ci_lo=diff - q * se, ci_hi=diff + q * se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<setup>__<model>__seed<k>")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    r = evaluate_run(a.run, a.n_boot)
    g = r["groups"]["all"]["uncal"]
    print({k: g["auroc"][k]["est"] for k in CLS_ALL})


if __name__ == "__main__":
    main()
