"""External evaluation of finished P2 runs on Georgia and Chapman-Shaoxing (Challenge 2021).

  python -I evaluate_external.py --run 12lead__xresnet1d__seed0
  python -I evaluate_external.py --all            every finished run in results/, skipping ones already done

Needs data/external/cache from external_data.py. For each run the lead subset of its set-up is selected,
signals are z-scored with the PTB-XL training-set mean and SD (data.py:35-42, same as in training), and the
saved model predicts the six outputs. Nothing is refit on external data: the per-class temperatures come
from the run's metrics.json (fitted on PTB-XL fold 9 by evaluate.py).

Reported per dataset and label (AFIB, NORM, and CD / STTC / HYP when mapped with at least 30 positives;
sensitivity labels AFIB_AFL, AFIB_exclAFL and AFL): n, positives, prevalence, AUROC with a 95% percentile
bootstrap CI (1,000 record-level resamples, seed config.BOOT_SEED), AUPRC, ECE (15 bins) and Brier before and
after temperature scaling. AFIB AUROC is also given by sex and by age band (same bands as PTB-XL) when the
subgroup has at least 20 positives. Output: results/external/<run>/metrics.json, preds_<dataset>.npz and one
block of rows appended to results/external/summary.csv.

LightGBM runs do not save the fitted models (train.py keeps only predictions), so the six binary models are
refit here with the same hyper-parameters and seed, using the saved best iteration of each output as the number
of trees. The refit is checked against the run's saved validation logits (max absolute difference is stored in
metrics.json under lgbm_refit_check) and cached in results/external/<run>/lgbm_models.joblib.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import evaluate as E
import external_data as X

torch.set_num_threads(2)
N_BOOT_EXT = 1000
MIN_POS_LABEL = 30  # CD / STTC / HYP and AFL are reported only with at least this many positives
MIN_POS_SUBGROUP = 20
RUN_RE = re.compile(r"^\w+__\w+__seed\d+$")
OUT_COLS = ["run", "setup", "model", "seed", "dataset", "label", "kind", "group", "n", "n_pos", "prevalence",
            "auroc", "auroc_lo", "auroc_hi", "auprc", "ece_uncal", "ece_cal", "brier_uncal", "brier_cal",
            "temperature", "ptbxl_test_auroc"]


def ext_dir():
    return C.RESULTS_DIR / "external"


# ------------------------------------------------------------------ inputs
def ptbxl_norm():
    """Per-lead mean and SD of the PTB-XL training rows, computed exactly as in data.load_splits (lines 35-38),
    because the saved models were trained on data z-scored with these float32 values."""
    p = X.CACHE_EXT / "ptbxl_train_norm.npz"
    if p.exists():
        z = np.load(p)
        return z["mu"], z["sd"]
    meta = D.load_meta()
    idx = D.split_indices(meta)
    Xall = np.load(C.CACHE_DIR / "X100.npy", mmap_mode="r")
    Xtr = np.asarray(Xall[idx["train"]])
    mu = Xtr.mean(axis=(0, 1))  # float32 accumulation, identical to training (a float64 SD differs by up to 3%)
    sd = Xtr.std(axis=(0, 1)) + 1e-8
    del Xtr
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, mu=mu, sd=sd)
    return mu, sd


def load_external(name, cache=None):
    cache = Path(cache or X.CACHE_EXT)
    Xe = np.load(cache / f"{name}_X100.npy", mmap_mode="r")
    meta = pd.read_parquet(cache / f"{name}_meta.parquet")
    assert len(meta) == len(Xe)
    return Xe, meta


def batches_z(Xe, mu, sd, leads, bs=512):
    for i in range(0, len(Xe), bs):
        x = (np.asarray(Xe[i:i + bs]) - mu) / sd  # same z-score as data.py:42, all 12 leads then select
        yield np.ascontiguousarray(x[:, :, leads].transpose(0, 2, 1), dtype=np.float32)


# ------------------------------------------------------------------ models
class DeepRun:
    def __init__(self, run_dir, info):
        import models as M
        self.leads = C.SETUPS[info["setup"]]
        self.model = M.build_model(info["model"], len(self.leads))
        self.model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def predict(self, Xe, meta, mu, sd, feats=None):
        out = [self.model(torch.from_numpy(b)).numpy() for b in batches_z(Xe, mu, sd, self.leads)]
        return np.concatenate(out).astype(np.float32)


def _feat_cols(setup):
    import features as FT
    return FT.columns_for_setup(setup)


def refit_lgbm(run_dir, info):
    """Refit the six LightGBM models of a run (same settings as train.train_lgbm); returns (models, check)."""
    import joblib
    import lightgbm as lgb
    cache = ext_dir() / run_dir.name / "lgbm_models.joblib"
    if cache.exists():
        d = joblib.load(cache)
        return d["models"], d["check"]
    cols = _feat_cols(info["setup"])
    meta = D.load_meta()
    idx = D.split_indices(meta)
    feats = pd.read_parquet(C.CACHE_DIR / "features.parquet").set_index("ecg_id")
    get = lambda s: feats.loc[meta.ecg_id.values[idx[s]], cols].values.astype(np.float32)
    ytr, yva = (meta[C.CLASSES].values[idx[s]].astype(np.float32) for s in ("train", "val"))
    Xtr, Xva = get("train"), get("val")
    models = []
    zv = np.zeros((len(Xva), len(C.CLASSES)), np.float32)
    for j in range(len(C.CLASSES)):
        clf = lgb.LGBMClassifier(
            n_estimators=int(info["best_iterations"][j]), learning_rate=0.05, num_leaves=31, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=info["seed"],
            n_jobs=2, verbose=-1)
        clf.fit(Xtr, ytr[:, j])
        models.append(clf)
        zv[:, j] = clf.predict(Xva, raw_score=True)
    pv = E.load_preds(run_dir, "val")
    assert (pv["ecg_id"] == meta.ecg_id.values[idx["val"]]).all()
    diff = np.abs(zv - pv["logits"])
    check = dict(max_abs_logit_diff=float(diff.max()), mean_abs_logit_diff=float(diff.mean()),
                 val_auroc_refit_afib=float(E.auroc(yva[:, 5], zv[:, 5])),
                 val_auroc_saved_afib=float(E.auroc(yva[:, 5], pv["logits"][:, 5])))
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(models=models, check=check), cache)
    return models, check


class LgbmRun:
    def __init__(self, run_dir, info):
        self.cols = _feat_cols(info["setup"])
        self.models, self.check = refit_lgbm(run_dir, info)
        print("  lgbm refit check:", self.check, flush=True)

    def predict(self, Xe, meta, mu, sd, feats=None):
        assert (feats.record.values == meta.record.values).all()
        Xf = feats[self.cols].values.astype(np.float32)
        return np.stack([m.predict(Xf, raw_score=True) for m in self.models], 1).astype(np.float32)


# ------------------------------------------------------------------ metrics
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def boot_auroc_ci(y, s, n_boot=N_BOOT_EXT):
    rng = np.random.default_rng(C.BOOT_SEED)
    n = len(y)
    v = np.full(n_boot, np.nan)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        v[b] = E.auroc(y[i], s[i])
    if np.isnan(v).all():
        return np.nan, np.nan
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def label_metrics(y, z, T):
    """y in {0,1}, z logits of one output, T temperature of that output."""
    p_u, p_c = sigmoid(z), sigmoid(z / T)
    lo, hi = boot_auroc_ci(y, z)
    return dict(n=int(len(y)), n_pos=int(y.sum()), prevalence=float(y.mean()), auroc=float(E.auroc(y, z)),
                auroc_lo=lo, auroc_hi=hi, auprc=float(E.auprc(y, z)),
                ece_uncal=E.ece_score(y, p_u), ece_cal=E.ece_score(y, p_c),
                brier_uncal=float(np.mean((p_u - y) ** 2)), brier_cal=float(np.mean((p_c - y) ** 2)),
                temperature=float(T))


def evaluate_dataset(meta, Z, T):
    """Z: [n, 6] logits in C.CLASSES order, T: dict class -> temperature. Returns (rows, nested dict)."""
    col = {c: j for j, c in enumerate(C.CLASSES)}
    plan = [("AFIB", "AFIB", "primary"), ("NORM", "NORM", "primary")]
    for lab in ("CD", "STTC", "HYP"):
        if (meta[lab] == 1).sum() >= MIN_POS_LABEL:
            plan.append((lab, lab, "secondary"))
    plan.append(("AFIB_AFL", "AFIB", "sensitivity"))
    plan.append(("AFIB_exclAFL", "AFIB", "sensitivity"))
    if (meta["AFL"] == 1).sum() >= MIN_POS_LABEL:
        plan.append(("AFL", "AFIB", "sensitivity"))
    rows, nested = [], dict(labels={}, afib_subgroups={})
    for lab, out, kind in plan:
        if lab == "AFIB_exclAFL":  # AFIB, with flutter-only records removed from the negatives
            y = meta["AFIB"].where(~((meta["AFL"] == 1) & (meta["AFIB"] != 1)))
        else:
            y = meta[lab]
        ok = y.notna().values
        yy, zz = y.values[ok].astype(np.float64), Z[ok, col[out]].astype(np.float64)
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        m = label_metrics(yy, zz, T[out])
        m.update(output=out, kind=kind, n_excluded_missing=int((~ok).sum()))
        nested["labels"][lab] = m
        rows.append(dict(label=lab, kind=kind, group="all", output=out,
                         **{k: m[k] for k in m if k in OUT_COLS and k != "kind"}))
    # AFIB by sex and age band (primary label)
    y = meta["AFIB"]
    ok0 = y.notna().values
    groups = {"sex=male": (meta.sex == 0).values, "sex=female": (meta.sex == 1).values}
    groups.update({f"age={b}": (meta.age_band == b).values for b in C.AGE_BANDS})
    for g, mk in groups.items():
        mk = mk & ok0
        yy, zz = y.values[mk].astype(np.float64), Z[mk, col["AFIB"]].astype(np.float64)
        if len(yy) == 0 or yy.sum() < MIN_POS_SUBGROUP:
            nested["afib_subgroups"][g] = dict(n=int(len(yy)), n_pos=int(yy.sum()), skipped="fewer than 20 positives")
            continue
        m = label_metrics(yy, zz, T["AFIB"])
        nested["afib_subgroups"][g] = m
        rows.append(dict(label="AFIB", kind="subgroup", group=g, output="AFIB",
                         **{k: m[k] for k in m if k in OUT_COLS}))
    return rows, nested


# ------------------------------------------------------------------ driver
def finished_runs():
    out = []
    for d in sorted(C.RESULTS_DIR.iterdir()):
        if d.is_dir() and RUN_RE.match(d.name) and (d / "metrics.json").exists() and (d / "preds_test.npz").exists():
            out.append(d.name)
    return out


def evaluate_one(run, datasets, cache=None, force=False, mu_sd=None):
    run_dir = C.RESULTS_DIR / run
    out_dir = ext_dir() / run
    if (out_dir / "metrics.json").exists() and not force:
        print("exists, skipping", run, flush=True)
        return None
    info = json.load(open(run_dir / "run_info.json"))
    assert not info.get("smoke"), "smoke runs are not evaluated externally"
    mj = json.load(open(run_dir / "metrics.json"))
    T = mj["temperature"]  # fitted on PTB-XL fold 9 only
    mu, sd = mu_sd or ptbxl_norm()
    runner = LgbmRun(run_dir, info) if info["model"] == "lgbm" else DeepRun(run_dir, info)
    ref = {c: mj["groups"]["all"]["uncal"]["auroc"][c]["est"] for c in C.CLASSES}
    t0 = time.time()
    res = dict(run=run, setup=info["setup"], model=info["model"], seed=info["seed"], temperature=T,
               temperature_source="PTB-XL fold 9 (results/%s/metrics.json); not refit on external data" % run,
               n_boot=N_BOOT_EXT, boot_seed=C.BOOT_SEED, ptbxl_test_auroc=ref, datasets={})
    if info["model"] == "lgbm":
        res["lgbm_refit_check"] = runner.check
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        Xe, meta = load_external(name, cache)
        feats = None
        if info["model"] == "lgbm":
            feats = pd.read_parquet(Path(cache or X.CACHE_EXT) / f"{name}_features.parquet")
        Z = runner.predict(Xe, meta, mu, sd, feats)
        assert np.isfinite(Z).all(), "non-finite logits"
        np.savez_compressed(out_dir / f"preds_{name}.npz", record=meta.record.values.astype("U16"),
                            logits=Z, classes=np.array(C.CLASSES))
        r, nested = evaluate_dataset(meta, Z, T)
        for x in r:
            x.update(run=run, setup=info["setup"], model=info["model"], seed=info["seed"], dataset=name,
                     ptbxl_test_auroc=ref[x.pop("output")])
        rows += r
        res["datasets"][name] = dict(n_records=int(len(meta)), **nested)
        for lab in ("AFIB", "NORM"):
            if lab in nested["labels"]:
                m = nested["labels"][lab]
                flag = "  <-- CHECK (near chance while PTB-XL is high)" if m["auroc"] < 0.6 and ref[lab] > 0.8 else ""
                print(f"  {name:8s} {lab:5s} AUROC {m['auroc']:.3f} [{m['auroc_lo']:.3f}, {m['auroc_hi']:.3f}] "
                      f"(PTB-XL test {ref[lab]:.3f}){flag}", flush=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(res, f, indent=1)
    append_summary(run, rows)
    print(f"done {run} in {time.time() - t0:.0f}s", flush=True)
    return res


def append_summary(run, rows):
    p = ext_dir() / "summary.csv"
    new = pd.DataFrame(rows).reindex(columns=OUT_COLS)
    if p.exists():
        old = pd.read_csv(p)
        old = old[old.run != run]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(p, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run folder name in results/, e.g. 12lead__xresnet1d__seed0")
    ap.add_argument("--all", action="store_true", help="every finished run not yet evaluated externally")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dataset", nargs="+", default=list(X.DATASETS), choices=list(X.DATASETS))
    ap.add_argument("--cache-dir", default=None, help="external cache folder (default data/external/cache)")
    a = ap.parse_args()
    if not a.run and not a.all:
        ap.error("give --run NAME or --all")
    runs = finished_runs() if a.all else [Path(a.run).name]
    if a.all:
        print(f"{len(runs)} finished runs found", flush=True)
    mu_sd = ptbxl_norm()
    for r in runs:
        print("run", r, flush=True)
        evaluate_one(r, a.dataset, a.cache_dir, a.force, mu_sd)


if __name__ == "__main__":
    main()
