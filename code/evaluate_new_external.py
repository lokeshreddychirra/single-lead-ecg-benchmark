"""First-revision external tests of the frozen P2 models on two further open PhysioNet datasets.

  python -I evaluate_new_external.py prepare  --dataset cinc2017 [--raw-dir DIR]
  python -I evaluate_new_external.py prepare  --dataset ptbdb    [--raw-dir DIR]
  python -I evaluate_new_external.py predict  --dataset cinc2017|ptbdb
  python -I evaluate_new_external.py analyse  --dataset cinc2017|ptbdb
  python -I evaluate_new_external.py flip | dc --dataset <cache set> | offsets    post-hoc sensitivity analyses (polarity flip, DC removal, offset shares)

  cinc2017  PhysioNet/CinC Challenge 2017 training set: AliveCor handheld single lead (lead I equivalent), 300 Hz,
            labels N (normal), A (AF), O (other rhythm), ~ (noisy). Lead I models only; AF output.
  ptbdb     PTB Diagnostic ECG Database v1.0.0: 12 standard leads at 1000 Hz. Subjects admitted with myocardial
            infarction against healthy controls; MI output; every lead set-up.

Nothing is retrained, tuned or refitted: the models, the per-class temperatures and the 90%-specificity thresholds are
read from results/<run>/ as fitted on PTB-XL (fold 9). The signal pipeline is the one of the Georgia / Chapman-Shaoxing
check (external_data.py, evaluate_external.py), imported and not copied: the header gain, baseline and unit are used for
the conversion to mV (external_data.parse_header), a record is cropped to its first 10 s and a record shorter than 10 s
is dropped (never padded), resampled to 100 Hz with scipy.signal.resample_poly (padtype "line"), checked to be finite
with no all-zero lead, and z-scored with the PTB-XL training mean and SD (evaluate_external.ptbxl_norm) inside the
deep-model batches (evaluate_external.DeepRun). LightGBM features are computed by features.lead_features on the raw mV
signal at 100 Hz, as for PTB-XL; the fitted boosters come from results/<run>/lgbm_<class>.txt (save_lgbm_models.py).
A single-lead dataset is placed in channel 0 (lead I) of the 12-channel layout; the other channels are zero and are not
read by a lead I model.

Metrics (analyse): seed-averaged logits give the AUROC with a 1,000-draw percentile bootstrap (seed config.BOOT_SEED;
record level for CinC 2017, subject level for PTB Diagnostic). Sensitivity and specificity use each run's own frozen
PTB-XL 90%-specificity threshold (metrics.json thresholds_prob.v90, logit z > threshold is positive, the rule of
evaluate.py), averaged over the seeds; the CI is the bootstrap of that seed mean and the seed range is the min-max of
the per-seed values. Outputs: results/new_external/<dataset>/ (preds_<run>.npz, metrics.json, summary.csv) and
results/new_external/rev1_new_external_numbers.json.
"""
import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import evaluate as E
import evaluate_external as EX
import external_data as X
import features as FT

OUT = C.RESULTS_DIR / "new_external"
RAW = {"cinc2017": X.EXT_DIR / "cinc2017" / "extracted" / "training2017", "ptbdb": X.EXT_DIR / "ptbdb"}
N_BOOT = C.N_BOOT
MIN_GROUP = 20  # acute / former MI groups are reported only with at least this many subjects
NOT_PRESENT = {"", "no", "n/a", "unknown", "none"}
FAMILIES = C.MODELS  # xresnet1d, inception, hybrid, lgbm


def ds_dir(ds):
    return OUT / ds


# ------------------------------------------------------------------ reading
def to_100hz(mv, fs):
    """mv [leads, T] in mV -> first 10 s at 100 Hz, as external_data.read_record (padtype 'line')."""
    mv = mv[:, : int(round(10 * fs))]
    fr = Fraction(C.FS / fs).limit_denominator(1000)
    return resample_poly(mv, fr.numerator, fr.denominator, axis=1, padtype="line")


def _finish(mv, h, info):
    """Checks shared with external_data.read_record after the unit conversion; returns [1000, n_leads] or None."""
    mv = mv[:, : int(round(10 * h["fs"]))]
    if not np.isfinite(mv).all():
        info["drop"] = "NaN or infinite samples"
        return None
    if (np.abs(mv).max(axis=1) == 0).any():
        info["drop"] = "all-zero lead"
        return None
    x = to_100hz(mv, h["fs"])
    if x.shape[1] != X.N_SAMPLES:
        info["drop"] = f"unexpected length {x.shape[1]} after resampling"
        return None
    if not np.isfinite(x).all():
        info["drop"] = "NaN or infinite samples after resampling"
        return None
    return x.T.astype(np.float32)


def read_cinc(hea_path):
    hea_path = Path(hea_path)
    h = X.parse_header(hea_path)
    info = dict(record=hea_path.stem, fs_orig=h["fs"], n_samples_orig=h["n_samples"], drop=None)
    if h["leads"] != ["ECG"]:
        info["drop"] = "unexpected lead layout"
        return None, info
    val = np.asarray(loadmat(str(hea_path.with_suffix(".mat")))["val"], dtype=np.float64)
    if val.shape != (1, h["n_samples"]):
        info["drop"] = f"header/mat shape mismatch {val.shape}"
        return None, info
    if val.shape[1] < 10 * h["fs"]:
        info["drop"] = "shorter than 10 s"
        return None, info
    mv = (val - h["baseline"][:, None]) / h["gain"][:, None] * h["unit_scale"][:, None]
    return _finish(mv, h, info), info


def parse_summary(path):
    """'# key: value' comment lines of a PTB Diagnostic header -> dict (first occurrence of a key wins)."""
    d = {}
    for ln in Path(path).read_text(errors="replace").splitlines():
        if ln.startswith("#"):
            k, sep, v = ln[1:].partition(":")
            k = k.strip()
            if k and k not in d:
                d[k] = v.strip() if sep else ""
    return d


def read_ptb(hea_path):
    hea_path = Path(hea_path)
    h = X.parse_header(hea_path)
    summ = parse_summary(hea_path)
    info = dict(record=f"{hea_path.parent.name}/{hea_path.stem}", subject=hea_path.parent.name,
                fs_orig=h["fs"], n_samples_orig=h["n_samples"], drop=None, summary=summ)
    nsig = 12  # the 12 standard leads sit in the .dat file, the Frank leads (vx, vy, vz) in the .xyz file
    if sorted(h["leads"][:nsig]) != sorted(C.LEADS):
        info["drop"] = "lead names do not match the 12 standard leads"
        return None, info
    raw = np.fromfile(hea_path.with_suffix(".dat"), dtype="<i2")
    if raw.size != nsig * h["n_samples"]:
        info["drop"] = f"header/dat size mismatch {raw.size} vs {nsig * h['n_samples']}"
        return None, info
    if h["n_samples"] < 10 * h["fs"]:
        info["drop"] = "shorter than 10 s"
        return None, info
    val = raw.reshape(h["n_samples"], nsig).T.astype(np.float64)
    names = h["leads"][:nsig]
    mv = (val - h["baseline"][:nsig, None]) / h["gain"][:nsig, None] * h["unit_scale"][:nsig, None]
    mv = mv[[names.index(l) for l in C.LEADS]]  # PTB-XL lead order
    return _finish(mv, h, info), info


# ------------------------------------------------------------------ polarity
def qrs_polarity(x):
    """Signed dominant QRS deflection of a 1-D 100 Hz lead (median over beats); NaN with fewer than 3 beats.
    Baseline is removed with a 0.6 s median filter; R peaks come from features.detect_rpeaks; at each beat the
    larger of the positive and negative excursions within +-80 ms is taken with its sign."""
    x = np.asarray(x, dtype=np.float64)
    x = x - median_filter(x, size=61, mode="nearest")
    pk = FT.detect_rpeaks(x)
    if len(pk) < 3:
        return np.nan
    w = int(0.08 * C.FS)
    v = []
    for p in pk:
        seg = x[max(0, p - w): p + w + 1]
        hi, lo = seg.max(), seg.min()
        v.append(hi if hi >= -lo else lo)
    return float(np.median(v))


def polarity_all(x_lead):
    return np.array([qrs_polarity(s) for s in x_lead])


def _lead_feat_chunk(chunk):
    return np.stack([np.array([FT.lead_features(s.astype(np.float64))[k] for k in FT.FEATURE_NAMES], np.float32)
                     for s in chunk])


def _read_chunk(ds, paths):
    reader = read_cinc if ds == "cinc2017" else read_ptb
    return [reader(p) for p in paths]


def lead_feature_frame(Xl, jobs=2):
    """Hand-crafted features of lead I only (features.lead_features), columns I_<feature> as features.parquet."""
    ch = [Xl[i:i + 200] for i in range(0, len(Xl), 200)]
    F = np.concatenate(Parallel(n_jobs=jobs)(delayed(_lead_feat_chunk)(c) for c in ch))
    return pd.DataFrame(F, columns=[f"I_{k}" for k in FT.FEATURE_NAMES])


# ------------------------------------------------------------------ prepare
def prepare(ds, raw_dir=None, jobs=2, limit=None):
    raw = Path(raw_dir or RAW[ds])
    cache = X.CACHE_EXT
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if ds == "cinc2017":
        ref = pd.read_csv(raw.parent.parent / "REFERENCE.csv", header=None, names=["record", "label"])
        ref["record"] = ref.record.str.split("/").str[-1]
        lab = dict(zip(ref.record, ref.label))
        heas = sorted(raw.glob("*.hea"))
    else:
        heas = sorted(raw.glob("patient*/*.hea"))
    if limit:
        heas = heas[:limit]
    print(f"{ds}: {len(heas)} headers", flush=True)
    chunks = [heas[i:i + 100] for i in range(0, len(heas), 100)]
    res = Parallel(n_jobs=jobs)(delayed(_read_chunk)(ds, c) for c in chunks)
    sigs, rows, drops = [], [], []
    for r in res:
        for x, info in r:
            if info["drop"] is None:
                sigs.append(x)
                rows.append(info)
            else:
                drops.append(dict(record=info["record"], reason=info["drop"],
                                  label=lab.get(info["record"]) if ds == "cinc2017" else None,
                                  duration_s=info["n_samples_orig"] / info["fs_orig"]))
    Xs = np.stack(sigs).astype(np.float32)
    assert np.isfinite(Xs).all()
    meta = pd.DataFrame({"record": [r["record"] for r in rows], "dataset": ds,
                         "fs_orig": [r["fs_orig"] for r in rows],
                         "n_samples_orig": [r["n_samples_orig"] for r in rows]})
    meta["duration_s"] = meta.n_samples_orig / meta.fs_orig
    if ds == "cinc2017":
        meta["label"] = [lab[r] for r in meta.record]
        Xl = Xs[:, :, :1]
        np.save(cache / "cinc2017_X100.npy", Xl)
        F = lead_feature_frame(Xs[:, :, 0], jobs)
        meta["qrs_polarity"] = polarity_all(Xs[:, :, 0])
    else:
        S = [r["summary"] for r in rows]
        meta["subject"] = [r["subject"] for r in rows]
        meta["ecg_date"] = pd.to_datetime([s.get("ECG date") for s in S], format="%d/%m/%Y", errors="coerce")
        meta["age"] = pd.to_numeric([s.get("age") for s in S], errors="coerce")
        meta["sex"] = [s.get("sex") for s in S]
        meta["reason"] = [s.get("Reason for admission") for s in S]
        meta["acute_loc"] = [s.get("Acute infarction (localization)") for s in S]
        meta["former_loc"] = [s.get("Former infarction (localization)") for s in S]
        meta["additional_dx"] = [s.get("Additional diagnoses") for s in S]
        np.save(cache / "ptbdb_X100.npy", Xs)
        fch = [Xs[i:i + 100] for i in range(0, len(Xs), 100)]
        F = pd.DataFrame(np.concatenate(Parallel(n_jobs=jobs)(delayed(FT._chunk)(c) for c in fch)),
                         columns=FT.feature_columns())
        meta["qrs_polarity"] = polarity_all(Xs[:, :, 0])
        fields = {}
        for r in rows:
            for k in r["summary"]:
                fields[k] = fields.get(k, 0) + 1
        (ds_dir(ds)).mkdir(parents=True, exist_ok=True)
        (ds_dir(ds) / "header_fields.json").write_text(json.dumps(fields, indent=1))
    F.insert(0, "record", meta.record.values)
    F.to_parquet(cache / f"{ds}_features.parquet", index=False)
    meta.to_parquet(cache / f"{ds}_meta.parquet", index=False)
    pd.DataFrame(drops, columns=["record", "reason", "label", "duration_s"]).to_csv(cache / f"{ds}_drop_log.csv",
                                                                                     index=False)
    print(f"{ds}: listed {len(heas)}, kept {len(meta)}, dropped {len(drops)} ({time.time() - t0:.0f}s)", flush=True)


def flip_stage():
    """Sensitivity analysis only: lead I of Challenge 2017 records whose dominant QRS deflection is negative
    (qrs_polarity < 0) is multiplied by -1 before prediction (LightGBM features are recomputed for those records).
    Writes the cache set 'cinc2017flip'; the primary analysis never uses it."""
    cache = X.CACHE_EXT
    meta = pd.read_parquet(cache / "cinc2017_meta.parquet")
    Xl = np.load(cache / "cinc2017_X100.npy")
    neg = (meta.qrs_polarity < 0).values  # NaN (fewer than 3 beats) is not flipped
    Xf = Xl.copy()
    Xf[neg] *= -1
    F = pd.read_parquet(cache / "cinc2017_features.parquet")
    Fn = lead_feature_frame(Xf[neg][:, :, 0])
    F.loc[neg, list(Fn.columns)] = Fn.values
    meta = meta.assign(flipped=neg)
    np.save(cache / "cinc2017flip_X100.npy", Xf)
    F.to_parquet(cache / "cinc2017flip_features.parquet", index=False)
    meta.to_parquet(cache / "cinc2017flip_meta.parquet", index=False)
    pd.read_csv(cache / "cinc2017_drop_log.csv").to_csv(cache / "cinc2017flip_drop_log.csv", index=False)
    print(f"flipped {int(neg.sum())} of {len(meta)} records", flush=True)


def dc_stage(ds):
    """Post-hoc sensitivity analysis only: subtract each lead's median over the 10 s window (after cropping and
    resampling, before the z-score of the models). ds is a cache set (ptbdb, cinc2017 or cinc2017flip); writes the
    cache set <ds>dc with LightGBM features recomputed on the offset-free signals. The primary analysis never uses it."""
    cache = X.CACHE_EXT
    Xs = np.load(cache / f"{ds}_X100.npy")
    Xd = (Xs - np.median(Xs, axis=1, keepdims=True)).astype(np.float32)
    meta = pd.read_parquet(cache / f"{ds}_meta.parquet").assign(dc_removed=True)
    if Xd.shape[2] == 1:
        F = lead_feature_frame(Xd[:, :, 0])
    else:
        fch = [Xd[i:i + 100] for i in range(0, len(Xd), 100)]
        F = pd.DataFrame(np.concatenate(Parallel(n_jobs=2)(delayed(FT._chunk)(c) for c in fch)),
                         columns=FT.feature_columns())
    F.insert(0, "record", meta.record.values)
    np.save(cache / f"{ds}dc_X100.npy", Xd)
    F.to_parquet(cache / f"{ds}dc_features.parquet", index=False)
    meta.to_parquet(cache / f"{ds}dc_meta.parquet", index=False)
    pd.read_csv(cache / f"{ds}_drop_log.csv").to_csv(cache / f"{ds}dc_drop_log.csv", index=False)
    print(f"DC removed from {len(Xd)} records of {ds}", flush=True)


def offset_shares():
    """Share of records whose lead I mean level over the 10 s window is more than 0.5 mV from zero (and, for the
    12-lead sets, whose mean of any of the 12 leads is). PTB-XL: test fold at 100 Hz."""
    sets = {"ptbxl_test": np.load(C.CACHE_DIR / "X100.npy", mmap_mode="r")[D.split_indices(D.load_meta())["test"]]}
    for n in ("cinc2017", "ptbdb", "georgia", "chapman"):
        sets[n] = np.load(X.CACHE_EXT / f"{n}_X100.npy", mmap_mode="r")
    out = {}
    for n, x in sets.items():
        x = np.asarray(x)
        m = x.mean(1)
        out[n] = dict(n=int(len(x)), leadI_abs_mean_gt_0p5mV=float((np.abs(m[:, 0]) > 0.5).mean()),
                      leadI_abs_mean_gt_0p5mV_n=int((np.abs(m[:, 0]) > 0.5).sum()),
                      leadI_abs_mean_p95=float(np.percentile(np.abs(m[:, 0]), 95)),
                      any_of_12_leads_gt_0p5mV=(float((np.abs(m) > 0.5).any(1).mean()) if x.shape[2] == 12 else None))
        print(n, out[n], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offset_shares.json").write_text(json.dumps(out, indent=1))
    numbers_path = OUT / "rev1_new_external_numbers.json"
    K = json.load(open(numbers_path)) if numbers_path.exists() else {}
    for n, v in out.items():
        K[f"rev1.offset.{n}.leadI_gt0p5mV_pct"] = f"{100 * v['leadI_abs_mean_gt_0p5mV']:.1f}"
        K[f"rev1.offset.{n}.n"] = cnt(v["n"])
        if v["any_of_12_leads_gt_0p5mV"] is not None:
            K[f"rev1.offset.{n}.any12_gt0p5mV_pct"] = f"{100 * v['any_of_12_leads_gt_0p5mV']:.1f}"
    numbers_path.write_text(json.dumps(dict(sorted(K.items())), indent=1))


# ------------------------------------------------------------------ predict
class LeadIOnly:
    """[n, 1000, 1] lead I array shown as [n, 1000, 12] (channel 0 real, others 0) to evaluate_external.batches_z."""
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, s):
        a = np.asarray(self.x[s])
        out = np.zeros(a.shape[:2] + (12,), np.float32)
        out[:, :, 0] = a[:, :, 0]
        return out


class LgbmBoosters:
    """The six saved LightGBM boosters of a run (results/<run>/lgbm_<class>.txt)."""
    def __init__(self, run_dir, info):
        import lightgbm as lgb
        self.cols = EX._feat_cols(info["setup"])
        self.models = [lgb.Booster(model_file=str(run_dir / f"lgbm_{c}.txt")) for c in C.CLASSES]

    def predict(self, Xe, meta, mu, sd, feats=None):
        assert (feats.record.values == meta.record.values).all()
        Xf = feats[self.cols].values.astype(np.float32)
        return np.stack([m.predict(Xf, raw_score=True) for m in self.models], 1).astype(np.float32)


def runs_for(ds):
    out = []
    for r in EX.finished_runs():
        info = json.load(open(C.RESULTS_DIR / r / "run_info.json"))
        if info.get("smoke"):
            continue
        if ds.startswith("cinc2017") and info["setup"] != "leadI":
            continue
        out.append(r)
    return out


def predict(ds):
    d = ds_dir(ds)
    d.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(X.CACHE_EXT / f"{ds}_meta.parquet")
    Xe = np.load(X.CACHE_EXT / f"{ds}_X100.npy", mmap_mode="r")
    Xe = LeadIOnly(Xe) if ds.startswith("cinc2017") else Xe
    feats = pd.read_parquet(X.CACHE_EXT / f"{ds}_features.parquet")
    mu, sd = EX.ptbxl_norm()
    for run in runs_for(ds):
        p = d / f"preds_{run}.npz"
        if p.exists():
            continue
        run_dir = C.RESULTS_DIR / run
        info = json.load(open(run_dir / "run_info.json"))
        runner = LgbmBoosters(run_dir, info) if info["model"] == "lgbm" else EX.DeepRun(run_dir, info)
        Z = runner.predict(Xe, meta, mu, sd, feats)
        assert np.isfinite(Z).all()
        np.savez_compressed(p, record=meta.record.values.astype("U32"), logits=Z, classes=np.array(C.CLASSES))
        print("predicted", run, flush=True)


# ------------------------------------------------------------------ statistics
def logit(p):
    p = float(p)
    return float(np.log(p / (1 - p)))


def pct(v):
    v = np.asarray(v, dtype=float)
    if np.isnan(v).all():
        return float("nan"), float("nan")
    return tuple(float(a) for a in np.nanpercentile(v, [2.5, 97.5]))


def boot_stats(y, Zs, thrs, idx):
    """y [n] 0/1; Zs [S, n] logits of one output (one row per seed); thrs [S] frozen logit thresholds;
    idx: list of bootstrap index arrays. Returns point estimates, CIs and the per-draw ensemble AUROC."""
    y = np.asarray(y, dtype=np.int8)
    Zs = np.asarray(Zs, dtype=np.float64)
    zbar = Zs.mean(0)
    pred = Zs > np.asarray(thrs)[:, None]
    pos, neg = y == 1, y == 0
    out = dict(n=int(len(y)), n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_seeds=int(len(Zs)),
               auroc=float(E.auroc(y, zbar)), auroc_seeds=[float(E.auroc(y, z)) for z in Zs],
               sens_seeds=pred[:, pos].mean(1).tolist(), spec_seeds=(~pred[:, neg]).mean(1).tolist())
    out["sens"], out["spec"] = float(np.mean(out["sens_seeds"])), float(np.mean(out["spec_seeds"]))
    B = len(idx)
    a, se, sp = np.full(B, np.nan), np.full(B, np.nan), np.full(B, np.nan)
    for b, i in enumerate(idx):
        yb = y[i]
        a[b] = E.auroc(yb, zbar[i])
        pb = pred[:, i]
        p1, p0 = yb == 1, yb == 0
        if p1.any():
            se[b] = pb[:, p1].mean()
        if p0.any():
            sp[b] = (~pb[:, p0]).mean()
    out["auroc_ci"], out["sens_ci"], out["spec_ci"] = pct(a), pct(se), pct(sp)
    out["auroc_seed_mean"] = float(np.mean(out["auroc_seeds"]))
    out["auroc_seed_range"] = [float(min(out["auroc_seeds"])), float(max(out["auroc_seeds"]))]
    out["sens_seed_range"] = [float(min(out["sens_seeds"])), float(max(out["sens_seeds"]))]
    out["spec_seed_range"] = [float(min(out["spec_seeds"])), float(max(out["spec_seeds"]))]
    out["_draws_auroc"] = a
    return out


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def resamples(n, seed=C.BOOT_SEED, B=N_BOOT):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(B)]


def cluster_resamples(groups, seed=C.BOOT_SEED, B=N_BOOT):
    """Subject-level bootstrap: draw subjects with replacement, take all their rows."""
    g = pd.Series(np.arange(len(groups))).groupby(np.asarray(groups)).apply(lambda s: s.values)
    members = list(g.values)
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(B)]


def load_run_logits(ds, runs, meta):
    """-> dict run -> (info, T, thr_logits[6], Z[n, 6]) with the record order checked against meta."""
    out = {}
    for r in runs:
        z = np.load(ds_dir(ds) / f"preds_{r}.npz")
        assert (z["record"] == meta.record.values.astype("U32")).all()
        info = json.load(open(C.RESULTS_DIR / r / "run_info.json"))
        mj = json.load(open(C.RESULTS_DIR / r / "metrics.json"))
        thr = np.array([logit(mj["thresholds_prob"]["v90"][c]) for c in C.CLASSES])
        out[r] = dict(setup=info["setup"], model=info["model"], seed=info["seed"], thr=thr, T=mj["temperature"],
                      Z=z["logits"].astype(np.float64), ptbxl_auroc=mj["groups"]["all"]["uncal"]["auroc"])
    return out


def group_runs(L):
    g = {}
    for r, v in L.items():
        g.setdefault((v["model"], v["setup"]), []).append(r)
    return {k: sorted(v) for k, v in g.items()}


def stats_for(L, runs, col, mask, y, idx_full):
    """boot_stats of one output on the rows of `mask` (idx_full resamples the masked rows)."""
    j = C.CLASSES.index(col)
    Zs = np.stack([L[r]["Z"][mask, j] for r in runs])
    thrs = np.array([L[r]["thr"][j] for r in runs])
    return boot_stats(y, Zs, thrs, idx_full)


# ------------------------------------------------------------------ analyse: Challenge 2017
def analyse_cinc(meta, ds="cinc2017"):
    L = load_run_logits(ds, runs_for(ds), meta)
    groups = group_runs(L)
    lab = meta.label.values
    res = dict(families={})
    j = C.CLASSES.index("AFIB")
    for (fam, setup), runs in sorted(groups.items()):
        assert setup == "leadI"
        r = dict(runs=runs, ptbxl_test_auroc_afib=float(np.mean([L[x]["ptbxl_auroc"]["AFIB"]["est"] for x in runs])))
        for task, keep, pos in (("A_vs_nonA", np.isin(lab, ["A", "N", "O"]), lambda l: l == "A"),
                                ("A_vs_N", np.isin(lab, ["A", "N"]), lambda l: l == "A"),
                                ("A_vs_O", np.isin(lab, ["A", "O"]), lambda l: l == "A")):
            y = pos(lab[keep]).astype(int)
            st = stats_for(L, runs, "AFIB", keep, y, resamples(len(y)))
            r[task] = strip(st)
        # noisy records: share above each run's frozen AF threshold, mean over seeds
        nz = lab == "~"
        sh = [float((L[x]["Z"][nz, j] > L[x]["thr"][j]).mean()) for x in runs]
        idx = resamples(int(nz.sum()))
        d = [np.mean([(L[x]["Z"][nz, j][i] > L[x]["thr"][j]).mean() for x in runs]) for i in idx]
        r["noisy"] = dict(n=int(nz.sum()), share=float(np.mean(sh)), share_ci=pct(d),
                          share_seed_range=[min(sh), max(sh)])
        res["families"][fam] = r
        print(fam, "A vs non-A AUROC %.3f" % r["A_vs_nonA"]["auroc"], flush=True)
    return res


# ------------------------------------------------------------------ analyse: PTB Diagnostic
def ptb_cohort(meta):
    m = meta.copy()
    reason = m.reason.fillna("").str.strip().str.lower()
    m["is_mi"] = reason.eq("myocardial infarction")
    m["is_ctrl"] = reason.eq("healthy control")
    ac = m.acute_loc.fillna("").str.strip().str.lower()
    fo = m.former_loc.fillna("").str.strip().str.lower()
    m["acute"] = ~ac.isin(NOT_PRESENT)
    m["former"] = ~fo.isin(NOT_PRESENT)
    m["order"] = m.record.str.split("/").str[1]
    return m


def analyse_ptb(meta, ds="ptbdb"):
    m = ptb_cohort(meta)
    runs = runs_for(ds)
    L = load_run_logits(ds, runs, meta)
    groups = group_runs(L)
    sel = m.is_mi | m.is_ctrl
    # first record per subject: earliest ECG date, then the lowest recording number (file name)
    first = m[sel].sort_values(["subject", "ecg_date", "order"]).groupby("subject").head(1).index
    prim = np.zeros(len(m), bool)
    prim[first] = True
    cohort = dict(
        n_records_kept=int(len(m)), n_mi_records=int((m.is_mi).sum()), n_ctrl_records=int(m.is_ctrl.sum()),
        n_mi_subjects=int(m[m.is_mi].subject.nunique()), n_ctrl_subjects=int(m[m.is_ctrl].subject.nunique()),
        n_subjects_both_mi_and_ctrl=int(len(set(m[m.is_mi].subject) & set(m[m.is_ctrl].subject))),
        n_primary_mi=int((prim & m.is_mi).sum()), n_primary_ctrl=int((prim & m.is_ctrl).sum()),
        reason_counts_subjects=m.sort_values(["subject", "ecg_date", "order"]).groupby("subject").head(1)
        .reason.fillna("(missing)").value_counts().to_dict(),
        first_record_matches_filename_order=bool((m[sel].sort_values(["subject", "ecg_date", "order"])
                                                  .groupby("subject").head(1).index
                                                  == m[sel].sort_values(["subject", "order"]).groupby("subject")
                                                  .head(1).index).all()))
    pm = m[prim]
    mi = pm[pm.is_mi]
    cohort["acute_by_subject"] = int(mi.acute.sum())
    cohort["former_by_subject"] = int(mi.former.sum())
    cohort["acute_and_former"] = int((mi.acute & mi.former).sum())
    cohort["acute_only"] = int((mi.acute & ~mi.former).sum())
    cohort["former_only"] = int((~mi.acute & mi.former).sum())
    cohort["neither_field_with_localization"] = int((~mi.acute & ~mi.former).sum())
    cohort["acute_loc_values"] = mi.acute_loc.fillna("(missing)").value_counts().to_dict()
    cohort["former_loc_values"] = mi.former_loc.fillna("(missing)").value_counts().to_dict()
    res = dict(cohort=cohort, tasks={})
    jm = C.CLASSES.index("MI")
    jn = C.CLASSES.index("NORM")

    def run_task(name, rows_mask, pos_mask, cluster):
        rows = np.where(rows_mask)[0]
        y = pos_mask[rows].astype(int)
        idx = (cluster_resamples(m.subject.values[rows]) if cluster else resamples(len(rows)))
        t = dict(n_rows=int(len(rows)), n_subjects=int(len(set(m.subject.values[rows]))),
                 n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), families={})
        keep = {}
        for (fam, setup), rs in sorted(groups.items()):
            st = stats_for(L, rs, "MI", rows, y, idx)
            # NORM output on the same rows: controls are the NORM-positive class here
            Zn = np.stack([L[r]["Z"][rows, jn] for r in rs])
            thn = np.array([L[r]["thr"][jn] for r in rs])
            ctrl = y == 0
            pn = Zn > thn[:, None]
            norm = dict(share_above_norm_thr_in_controls=float(pn[:, ctrl].mean()),
                        share_at_or_below_norm_thr_in_mi=float((~pn[:, ~ctrl]).mean()),
                        auroc_controls_vs_mi=float(E.auroc(ctrl.astype(int), Zn.mean(0))))
            keep[(fam, setup)] = st
            entry = strip(st)
            entry["runs"] = rs
            entry["ptbxl_test_auroc_mi"] = float(np.mean([L[r]["ptbxl_auroc"]["MI"]["est"] for r in rs]))
            entry["norm_output"] = norm
            t["families"].setdefault(fam, {})[setup] = entry
        # paired differences against 12 leads, same resamples
        for fam in t["families"]:
            if "12lead" not in t["families"][fam]:
                continue
            a12 = keep[(fam, "12lead")]
            for setup in t["families"][fam]:
                if setup == "12lead":
                    continue
                dd = a12["_draws_auroc"] - keep[(fam, setup)]["_draws_auroc"]
                lo, hi = pct(dd)
                t["families"][fam][setup]["diff_12lead_minus_this"] = dict(
                    est=float(a12["auroc"] - keep[(fam, setup)]["auroc"]), lo=lo, hi=hi)
        res["tasks"][name] = t
        return t

    ismi, isctrl = m.is_mi.values, m.is_ctrl.values
    P = prim
    run_task("primary_first_record", (P & (ismi | isctrl)), ismi, False)
    run_task("sens_all_records_cluster", (ismi | isctrl), ismi, True)
    for gname, gmask in (("acute", m.acute.values), ("former_only", (m.former & ~m.acute).values),
                         ("former_any", m.former.values)):
        n = int((P & ismi & gmask).sum())
        res["cohort"][f"n_{gname}"] = n
        if n >= MIN_GROUP:
            run_task(f"primary_{gname}_vs_controls", P & ((ismi & gmask) | isctrl), ismi & gmask, False)
        else:
            res["tasks"][f"primary_{gname}_vs_controls"] = dict(skipped=f"fewer than {MIN_GROUP} subjects ({n})")
    return res


# ------------------------------------------------------------------ polarity reference
def polarity_reference():
    meta = D.load_meta()
    idx = D.split_indices(meta)["test"]
    Xall = np.load(C.CACHE_DIR / "X100.npy", mmap_mode="r")
    v = polarity_all(np.asarray(Xall[idx][:, :, 0]))
    return v


def scale_summary(x):
    """Per-record SD (mV) of a lead I array [n, 1000]: median and 5th-95th percentiles; also the share of records
    whose mean level is more than 0.5 mV from zero (a sign of baseline offset or wander)."""
    sd = x.std(1)
    return dict(sd_median=float(np.median(sd)), sd_p5=float(np.percentile(sd, 5)), sd_p95=float(np.percentile(sd, 95)),
                share_abs_mean_gt_0p5mV=float((np.abs(x.mean(1)) > 0.5).mean()))


def polarity_summary(v):
    d = v[~np.isnan(v)]
    return dict(n=int(len(v)), n_defined=int(len(d)), n_negative=int((d < 0).sum()),
                share_negative=float((d < 0).mean()) if len(d) else float("nan"))


# ------------------------------------------------------------------ formatting
def f3(x):
    return f"{x:.3f}"


def sx3(x):
    s = f"{x:.3f}"
    return s.replace("-", "$-$")


def cnt(n):
    return f"{int(n):,}".replace(",", "{,}")


def est(m, ci):
    return f"{f3(m)} ({f3(ci[0])}--{f3(ci[1])})"


def put_est(K, key, m, ci):
    K[key] = f3(m)
    K[key + ".ci"] = f"{f3(ci[0])}--{f3(ci[1])}"
    K[key + ".full"] = f"{f3(m)} (95\\% CI {f3(ci[0])}--{f3(ci[1])})"


def put_diff(K, key, m, lo, hi):
    K[key] = sx3(m)
    K[key + ".ci"] = f"{sx3(lo)} to {sx3(hi)}"
    K[key + ".full"] = f"{sx3(m)} (95\\% CI {sx3(lo)} to {sx3(hi)})"


def rng3(r):
    return f"{f3(r[0])}--{f3(r[1])}"


def pct1(x):
    return f"{100 * x:.1f}"


MODEL_TEX = {"xresnet1d": "ResNet-1D", "inception": "InceptionTime-lite", "hybrid": "CNN-Transformer",
             "lgbm": "LightGBM"}
SETUP_TEX = {"12lead": "12 leads", "limb6": "6 limb leads", "leadII": "Lead~II", "leadI": "Lead~I"}


def write_table(path, rows):
    Path(path).write_bytes(("\r\n".join(rows) + "\r\n").encode("utf-8"))  # CRLF, as the existing table bodies


# ------------------------------------------------------------------ analyse driver
def analyse(ds):
    d = ds_dir(ds)
    meta = pd.read_parquet(X.CACHE_EXT / f"{ds}_meta.parquet")
    drop = pd.read_csv(X.CACHE_EXT / f"{ds}_drop_log.csv")
    numbers_path = OUT / "rev1_new_external_numbers.json"
    K = json.load(open(numbers_path)) if numbers_path.exists() else {}
    t0 = time.time()
    tab = C.ROOT / "manuscript" / "tables"
    tags = [t for t in ("flip", "dc") if t in ds]  # post-hoc sensitivity variants: polarity flip, DC removal
    flip = "flip" in tags
    base = "cinc2017" if ds.startswith("cinc2017") else "ptbdb"
    P = f"rev1.{base}" + "".join("." + t for t in tags)
    sfx = "".join("_" + t for t in tags)
    if ds.startswith("cinc2017"):
        res = analyse_cinc(meta, ds)
        n_listed = len(meta) + len(drop)
        if flip:
            res["flip"] = dict(n_flipped=int(meta.flipped.sum()), n_records=int(len(meta)))
            K[f"{P}.n_flipped"] = cnt(meta.flipped.sum())
        elif not tags:
            lab = meta.label
            pol = polarity_summary(meta.qrs_polarity.values)
            pol_by = {l: polarity_summary(meta.qrs_polarity.values[(lab == l).values]) for l in ["N", "A", "O", "~"]}
            ref = polarity_summary(polarity_reference())
            res["cohort_flow"] = dict(
                n_listed=int(n_listed), n_dropped=int(len(drop)), dropped_by_reason=drop.reason.value_counts().to_dict(),
                dropped_by_label=drop.label.value_counts().to_dict(), n_used=int(len(meta)),
                used_by_label=lab.value_counts().to_dict(), duration_s_used_median=float(meta.duration_s.median()),
                duration_s_dropped_range=[float(drop.duration_s.min()), float(drop.duration_s.max())] if len(drop) else None)
            res["polarity"] = dict(cinc2017=pol, cinc2017_by_label=pol_by, ptbxl_test_lead_I_reference=ref,
                                   method="median over beats of the larger signed QRS excursion within +-80 ms of each "
                                          "R peak, 100 Hz lead I after 0.6 s median-filter baseline removal")
            fl = res["cohort_flow"]
            K["rev1.cinc2017.n_listed"] = cnt(fl["n_listed"])
            K["rev1.cinc2017.n_dropped"] = cnt(fl["n_dropped"])
            K["rev1.cinc2017.n_used"] = cnt(fl["n_used"])
            for l, nm in (("A", "A"), ("N", "N"), ("O", "O"), ("~", "noisy")):
                K[f"rev1.cinc2017.n_{nm}"] = cnt(fl["used_by_label"].get(l, 0))
                K[f"rev1.cinc2017.n_dropped_{nm}"] = cnt(fl["dropped_by_label"].get(l, 0))
            K["rev1.cinc2017.n_nonA"] = cnt(fl["used_by_label"].get("N", 0) + fl["used_by_label"].get("O", 0))
            K["rev1.cinc2017.polarity_neg_pct"] = pct1(pol["share_negative"])
            K["rev1.cinc2017.polarity_n_defined"] = cnt(pol["n_defined"])
            K["rev1.cinc2017.polarity_n_negative"] = cnt(pol["n_negative"])
            K["rev1.cinc2017.polarity_neg_pct_ptbxl"] = pct1(ref["share_negative"])
            for l, nm in (("A", "A"), ("N", "N"), ("O", "O"), ("~", "noisy")):
                K[f"rev1.cinc2017.polarity_neg_pct_{nm}"] = pct1(pol_by[l]["share_negative"])
        rows, rows2 = [], []
        for fam in FAMILIES:
            r = res["families"][fam]
            p, sN = r["A_vs_nonA"], r["A_vs_N"]
            k = f"{P}.{fam}"
            put_est(K, f"{k}.auroc", p["auroc"], p["auroc_ci"])
            K[f"{k}.auroc_seed_mean"] = f3(p["auroc_seed_mean"])
            K[f"{k}.auroc_seed_range"] = rng3(p["auroc_seed_range"])
            put_est(K, f"{k}.sens", p["sens"], p["sens_ci"])
            put_est(K, f"{k}.spec", p["spec"], p["spec_ci"])
            K[f"{k}.sens_seed_range"] = rng3(p["sens_seed_range"])
            K[f"{k}.spec_seed_range"] = rng3(p["spec_seed_range"])
            put_est(K, f"{k}.auroc_AvN", sN["auroc"], sN["auroc_ci"])
            K[f"{k}.auroc_AvN_seed_range"] = rng3(sN["auroc_seed_range"])
            put_est(K, f"{k}.spec_N", sN["spec"], sN["spec_ci"])
            put_est(K, f"{k}.spec_O", r["A_vs_O"]["spec"], r["A_vs_O"]["spec_ci"])
            put_est(K, f"{k}.auroc_AvO", r["A_vs_O"]["auroc"], r["A_vs_O"]["auroc_ci"])
            K[f"{k}.noisy_share_pct"] = pct1(r["noisy"]["share"])
            K[f"{k}.noisy_share_pct.ci"] = f"{pct1(r['noisy']['share_ci'][0])}--{pct1(r['noisy']['share_ci'][1])}"
            K[f"{k}.ptbxl_auroc"] = f3(r["ptbxl_test_auroc_afib"])
            rows.append(f"{MODEL_TEX[fam]} & {len(r['runs'])} & {f3(r['ptbxl_test_auroc_afib'])} & "
                        f"{est(p['auroc'], p['auroc_ci'])} & {rng3(p['auroc_seed_range'])} & "
                        f"{est(p['sens'], p['sens_ci'])} & {est(p['spec'], p['spec_ci'])} \\\\")
            rows2.append(f"{MODEL_TEX[fam]} & {est(sN['auroc'], sN['auroc_ci'])} & "
                         f"{est(sN['spec'], sN['spec_ci'])} & {est(r['A_vs_O']['spec'], r['A_vs_O']['spec_ci'])} & "
                         f"{pct1(r['noisy']['share'])}\\% ({pct1(r['noisy']['share_ci'][0])}--"
                         f"{pct1(r['noisy']['share_ci'][1])}) \\\\")
        write_table(tab / f"tab_rev1_cinc2017{sfx}.tex", rows)
        write_table(tab / f"tab_rev1_cinc2017_secondary{sfx}.tex", rows2)
    else:
        res = analyse_ptb(meta, ds)
        c = res["cohort"]
        dsum = json.load(open(ds_dir(base) / "header_fields.json"))
        res["header_fields"] = dsum
        res["cohort_flow"] = dict(
            n_listed=int(len(meta) + len(drop)), n_dropped=int(len(drop)),
            dropped_by_reason=drop.reason.value_counts().to_dict(), n_records_kept=int(len(meta)),
            n_subjects_kept=int(meta.subject.nunique()))
        res["polarity_lead_I"] = polarity_summary(meta.qrs_polarity.values)
        if not tags:
            K["rev1.ptbdb.n_listed"] = cnt(res["cohort_flow"]["n_listed"])
            K["rev1.ptbdb.n_dropped"] = cnt(res["cohort_flow"]["n_dropped"])
            K["rev1.ptbdb.n_records"] = cnt(len(meta))
            K["rev1.ptbdb.n_subjects"] = cnt(meta.subject.nunique())
            for key in ("n_mi_subjects", "n_ctrl_subjects", "n_mi_records", "n_ctrl_records", "n_primary_mi",
                        "n_primary_ctrl", "n_acute", "n_former_only", "n_former_any", "acute_only", "acute_and_former"):
                if key in c:
                    K[f"{P}.{key}"] = cnt(c[key])
            K["rev1.ptbdb.polarity_neg_pct_leadI"] = pct1(res["polarity_lead_I"]["share_negative"])
        prim = res["tasks"]["primary_first_record"]
        rows, rows_d, rows_s, rows_sp = [], [], [], []
        for fam in FAMILIES:
            if fam not in prim["families"]:
                continue
            for setup in ("12lead", "limb6", "leadII", "leadI"):
                if setup not in prim["families"][fam]:
                    continue
                e = prim["families"][fam][setup]
                k = f"{P}.{fam}.{setup}"
                put_est(K, f"{k}.auroc", e["auroc"], e["auroc_ci"])
                K[f"{k}.auroc_seed_range"] = rng3(e["auroc_seed_range"])
                K[f"{k}.ptbxl_auroc"] = f3(e["ptbxl_test_auroc_mi"])
                put_est(K, f"{k}.sens", e["sens"], e["sens_ci"])
                put_est(K, f"{k}.spec", e["spec"], e["spec_ci"])
                rows.append(f"{MODEL_TEX[fam]} & {SETUP_TEX[setup]} & {f3(e['ptbxl_test_auroc_mi'])} & "
                            f"{est(e['auroc'], e['auroc_ci'])} & "
                            f"{rng3(e['auroc_seed_range'])} & {est(e['sens'], e['sens_ci'])} & "
                            f"{est(e['spec'], e['spec_ci'])} \\\\")
                if setup != "12lead" and "diff_12lead_minus_this" in e:
                    dd = e["diff_12lead_minus_this"]
                    put_diff(K, f"{k}.diff_vs12", dd["est"], dd["lo"], dd["hi"])
                    rows_d.append(f"{MODEL_TEX[fam]} & {SETUP_TEX[setup]} & {sx3(dd['est'])} "
                                  f"({sx3(dd['lo'])} to {sx3(dd['hi'])}) \\\\")
            rows.append("\\addlinespace")
            rows_d.append("\\addlinespace")
        # sensitivity analysis, all records, subject-level bootstrap
        al = res["tasks"]["sens_all_records_cluster"]
        for fam in FAMILIES:
            for setup in ("12lead", "leadI"):
                if fam in al["families"] and setup in al["families"][fam]:
                    e = al["families"][fam][setup]
                    k = f"{P}.allrec.{fam}.{setup}"
                    put_est(K, f"{k}.auroc", e["auroc"], e["auroc_ci"])
                    if setup == "leadI":
                        dd = e["diff_12lead_minus_this"]
                        put_diff(K, f"{k}.diff_vs12", dd["est"], dd["lo"], dd["hi"])
        for gname in ("acute", "former_only"):
            t = res["tasks"].get(f"primary_{gname}_vs_controls")
            if not t or "skipped" in t:
                continue
            K[f"{P}.{gname}.n_pos"] = cnt(t["n_pos"])
            for fam in FAMILIES:
                for setup in ("12lead", "leadI"):
                    if fam in t["families"] and setup in t["families"][fam]:
                        e = t["families"][fam][setup]
                        k = f"{P}.{gname}.{fam}.{setup}"
                        put_est(K, f"{k}.auroc", e["auroc"], e["auroc_ci"])
                        put_est(K, f"{k}.sens", e["sens"], e["sens_ci"])
                        rows_s.append(f"{gname.replace('_only', '').replace('_', ' ').capitalize()} "
                                      f"($n={t['n_pos']}$) & {MODEL_TEX[fam]} & {SETUP_TEX[setup]} & "
                                      f"{est(e['auroc'], e['auroc_ci'])} & {est(e['sens'], e['sens_ci'])} \\\\")
            rows_s.append("\\addlinespace")
        write_table(tab / f"tab_rev1_ptbdb{sfx}.tex", rows)
        write_table(tab / f"tab_rev1_ptbdb_diff{sfx}.tex", rows_d)
        if rows_s:
            write_table(tab / f"tab_rev1_ptbdb_split{sfx}.tex", rows_s)
    Xs = np.load(X.CACHE_EXT / f"{ds}_X100.npy", mmap_mode="r")
    res["signal_scale_lead_I_mV"] = dict(
        dataset=scale_summary(np.asarray(Xs[:, :, 0])),
        ptbxl_test_fold=scale_summary(np.asarray(np.load(C.CACHE_DIR / "X100.npy", mmap_mode="r")[
            D.split_indices(D.load_meta())["test"]][:, :, 0])))
    for who, v in ({} if tags else res["signal_scale_lead_I_mV"]).items():
        tag = "ds" if who == "dataset" else "ptbxl"
        K[f"rev1.{ds}.leadI_sd_median_{tag}"] = f"{v['sd_median']:.2f}"
        K[f"rev1.{ds}.leadI_sd_p5_p95_{tag}"] = f"{v['sd_p5']:.2f}--{v['sd_p95']:.2f}"
        K[f"rev1.{ds}.leadI_offset_gt_0p5mV_pct_{tag}"] = pct1(v["share_abs_mean_gt_0p5mV"])
    res["note"] = ("Frozen PTB-XL models, temperatures and 90%-specificity thresholds; nothing refitted. "
                   f"n_boot={N_BOOT}, boot_seed={C.BOOT_SEED}.")
    (d / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    numbers_path.write_text(json.dumps(dict(sorted(K.items())), indent=1))
    print(f"analysed {ds} in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "flip", "dc", "offsets", "predict", "analyse"])
    ap.add_argument("--dataset", default="ptbdb",
                    choices=["cinc2017", "cinc2017flip", "ptbdb", "cinc2017dc", "cinc2017flipdc", "ptbdbdc"],
                    help="for the dc stage: the cache set to remove the offset from (without the dc suffix)")
    ap.add_argument("--raw-dir", default=None, help="folder with the downloaded records")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="first N headers only (testing)")
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.dataset, a.raw_dir, min(a.jobs, 4), a.limit)
    elif a.stage == "flip":
        flip_stage()
    elif a.stage == "dc":
        dc_stage(a.dataset)
    elif a.stage == "offsets":
        offset_shares()
    elif a.stage == "predict":
        predict(a.dataset)
    else:
        analyse(a.dataset)


if __name__ == "__main__":
    main()
