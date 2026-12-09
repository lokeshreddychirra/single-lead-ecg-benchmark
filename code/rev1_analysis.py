"""First-revision analyses from saved model outputs only (no retraining). Writes results/rev1/*.csv.

  python -I rev1_analysis.py [a1 a2 a3 a4 a5 a6 a7 a8]      (no argument = all)

a1  AF versus atrial flutter labels and AFIB-output performance on AF-only positives
a2  MI statements, injury versus infarction, localisation and PTB-XL infarction stadium; MI output by subgroup
a3  calibration before/after temperature scaling: ECE, Brier, Murphy decomposition, calibration intercept/slope
a4  operating points (frozen 90%-specificity threshold) for every output x set-up x model family
a5  sensitivity/specificity by sex and age band (MI, AF)
a6  external sets: sensitivity/specificity at the frozen PTB-XL thresholds, AUROC CI of the seed-averaged logits
a7  LightGBM features: missing-value rates by feature group and set-up
a8  code facts: interactions, DeLong aggregation, latency
Seed handling for a1-a5: see rev1_common.py (per seed, then averaged; CI from seed-averaged resamples).
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev1_common import *  # noqa: F401,F403
import rev1_common as RC

MODELS = ["xresnet1d", "inception", "hybrid", "lgbm"]
SETUPS = ["12lead", "limb6", "leadII", "leadI"]
CLS = C.CLASSES
J = {c: i for i, c in enumerate(CLS)}


def keys(setups):
    R = all_runs()
    return [(m, s) for m in MODELS for s in setups if (m, s) in R]


# ------------------------------------------------------------------ labels beyond the 6 outputs
def label_table():
    """Per-ECG label detail (database order): AF / flutter codes, MI statements, infarction stadium."""
    db = pd.read_csv(C.DATA_DIR / "ptbxl_database.csv")
    scp = pd.read_csv(C.DATA_DIR / "scp_statements.csv", index_col=0)
    meta = pd.read_parquet(C.CACHE_DIR / "meta.parquet")
    assert (db.ecg_id.values == meta.ecg_id.values).all()
    codes = db.scp_codes.apply(ast.literal_eval)
    mi_codes = scp[(scp.diagnostic == 1) & (scp.diagnostic_class == "MI")].index.tolist()
    t = pd.DataFrame({"ecg_id": db.ecg_id.values, "fold": db.strat_fold.values, "has_label": meta.has_label.values,
                      "AF": codes.apply(lambda d: "AFIB" in d).values, "FL": codes.apply(lambda d: "AFLT" in d).values,
                      "AF_lik0": codes.apply(lambda d: d.get("AFIB", 1) == 0 and "AFIB" in d).values,
                      "FL_lik0": codes.apply(lambda d: d.get("AFLT", 1) == 0 and "AFLT" in d).values,
                      "stad1": db.infarction_stadium1.values, "stad2": db.infarction_stadium2.values})
    for c in mi_codes:
        t[c] = codes.apply(lambda d, c=c: c in d).values
    t["split"] = np.where(t.fold == C.TEST_FOLD, "test", np.where(t.fold == C.VAL_FOLD, "val", "train"))
    return t, scp, mi_codes


def test_labels():
    t, scp, mi_codes = label_table()
    r = ref_run()
    tt = t.set_index("ecg_id").loc[r.ecg].reset_index()
    assert tt.has_label.all() and (tt.fold == C.TEST_FOLD).all()
    assert (tt.AF | tt.FL).astype(int).values.tolist() == r.yt[:, J["AFIB"]].astype(int).tolist()
    return tt, t, scp, mi_codes


# ------------------------------------------------------------------ a1
def a1():
    tt, t, scp, _ = test_labels()
    u = t[t.has_label]
    rows = []
    for sp in ("train", "val", "test"):
        d = u[u.split == sp]
        rows.append(dict(split=sp, n_ecgs=len(d), af_only=int((d.AF & ~d.FL).sum()), flutter_only=int((~d.AF & d.FL).sum()),
                         both=int((d.AF & d.FL).sum()), afib_output_positive=int((d.AF | d.FL).sum()),
                         af_code_likelihood0=int(d.AF_lik0.sum()), flutter_code_likelihood0=int(d.FL_lik0.sum())))
    save(pd.DataFrame(rows), "a1_af_flutter_counts.csv")

    W = weights()
    af_only = (tt.AF & ~tt.FL).values
    fl_any = tt.FL.values
    neg = (~tt.AF & ~tt.FL).values
    n_flonly = int((~tt.AF & tt.FL).sum())
    subsets = {"af_only": (af_only | neg, af_only.astype(float))}
    # flutter-only has fewer than 10 test positives: analysis (ii) is not done; a descriptive count is written below
    rows, drows = [], []
    j = J["AFIB"]
    for m in MODELS:
        res = {}
        for s in ("12lead", "leadI"):
            runs = all_runs().get((m, s))
            if not runs:
                continue
            for name, (mask, y) in subsets.items():
                au = [w_auroc(W, y, r.zt[:, j], mask) for r in runs]
                op = [op_stats(W, y, r.zt[:, j], r.thr[j], mask) for r in runs]
                res[(s, name, "auroc")] = combine(au)
                res[(s, name, "sens")] = combine([o["sens"] for o in op])
                res[(s, name, "spec")] = combine([o["spec"] for o in op])
        for (s, name, metric), c in res.items():
            rows.append(dict(model=m, setup=s, subset=name, metric=metric, n_pos=int(af_only.sum()), n_neg=int(neg.sum()),
                             n_seeds=c["n_seeds"], est=c["est"], sd=c["sd"], lo=c["lo"], hi=c["hi"]))
        for name in subsets:
            for metric in ("auroc", "sens", "spec"):
                if ("12lead", name, metric) in res and ("leadI", name, metric) in res:
                    d = diff(res[("12lead", name, metric)], res[("leadI", name, metric)])
                    drows.append(dict(model=m, subset=name, metric=metric, **d))
    save(pd.DataFrame(rows), "a1_af_only_perf.csv")
    save(pd.DataFrame(drows), "a1_af_only_diff.csv")
    # descriptive: ECGs with an atrial flutter code (n small): detected at the frozen AFIB threshold, mean over seeds
    drows = []
    for (m, s), runs in all_runs().items():
        for name, mk in (("flutter_only", (~tt.AF & tt.FL).values), ("flutter_any", fl_any), ("both", (tt.AF & tt.FL).values)):
            k = [int((r.zt[mk, j] > r.thr[j]).sum()) for r in runs]
            drows.append(dict(model=m, setup=s, group=name, n=int(mk.sum()), detected_mean=float(np.mean(k)),
                              detected_min=min(k), detected_max=max(k), n_seeds=len(k)))
    save(pd.DataFrame(drows), "a1_flutter_descriptive.csv")
    print("flutter-only test positives:", n_flonly)


# ------------------------------------------------------------------ a2
INJ = ["INJAS", "INJAL", "INJIN", "INJLA", "INJIL"]
LOC = {"anterior (AMI, ASMI, ALMI)": ["AMI", "ASMI", "ALMI"],
       "inferior (IMI, ILMI, IPMI, IPLMI)": ["IMI", "ILMI", "IPMI", "IPLMI"],
       "lateral (LMI)": ["LMI"], "posterior (PMI)": ["PMI"]}


def a2():
    tt, t, scp, mi_codes = test_labels()
    u = t[t.has_label]
    rows = []
    for c in mi_codes:
        rows.append(dict(code=c, description=scp.loc[c, "description"], subclass=scp.loc[c, "diagnostic_subclass"],
                         kind="injury" if c in INJ else "infarction",
                         n_train=int(u[u.split == "train"][c].sum()), n_val=int(u[u.split == "val"][c].sum()),
                         n_test=int(u[u.split == "test"][c].sum())))
    save(pd.DataFrame(rows).sort_values("n_test", ascending=False), "a2_mi_statements.csv")
    infar = [c for c in mi_codes if c not in INJ]
    any_inj = tt[INJ].any(axis=1).values
    any_inf = tt[infar].any(axis=1).values
    mi = (tt[mi_codes].any(axis=1)).values
    r0 = ref_run()
    assert (mi == (r0.yt[:, J["MI"]] == 1)).all(), "MI statements do not reproduce the MI label"
    subs = {"all MI": mi, "any injury statement (INJ*)": any_inj, "injury only (no infarction statement)": any_inj & ~any_inf,
            "any infarction statement": any_inf, "infarction only (no INJ*)": any_inf & ~any_inj}
    for k, cs in LOC.items():
        subs[k] = tt[cs].any(axis=1).values
    for c in mi_codes:
        subs["stmt " + c] = tt[c].values
    # PTB-XL infarction stadium (metadata column infarction_stadium1) among MI ECGs
    st = tt.stad1.fillna("none")
    for v in sorted(st[mi].unique()):
        subs[f"stadium1 = {v}"] = mi & (st == v).values
    srows = [dict(group=k, n_test_pos=int(v.sum())) for k, v in subs.items()]
    save(pd.DataFrame(srows), "a2_mi_subgroup_sizes.csv")
    # stadium counts across all splits (descriptive)
    sc = u[u[mi_codes].any(axis=1)].groupby(["split", u.stad1.fillna("none")]).size().reset_index(name="n")
    save(sc, "a2_mi_stadium_counts.csv")
    # second stadium column (infarction_stadium2: only Stadium I, II, III occur), counted over MI ECGs of the labelled set
    mi_all = u[mi_codes].any(axis=1)
    sc2 = u[mi_all].groupby(["split", u.stad2.fillna("none")]).size().reset_index(name="n")
    save(sc2, "a2_mi_stadium2_counts.csv")

    W = weights()
    j = J["MI"]
    neg = ~mi
    rows, drows = [], []
    for m in MODELS:
        for name, pos in subs.items():
            if pos.sum() < 20:
                continue
            mask = pos | neg
            y = pos.astype(float)
            res = {}
            for s in ("12lead", "leadI"):
                runs = all_runs().get((m, s))
                if not runs:
                    continue
                res[(s, "auroc")] = combine([w_auroc(W, y, r.zt[:, j], mask) for r in runs])
                res[(s, "sens")] = combine([op_stats(W, y, r.zt[:, j], r.thr[j], mask)["sens"] for r in runs])
            for (s, metric), c in res.items():
                rows.append(dict(model=m, setup=s, group=name, metric=metric, n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                                 n_seeds=c["n_seeds"], est=c["est"], sd=c["sd"], lo=c["lo"], hi=c["hi"]))
            for metric in ("auroc", "sens"):
                if ("12lead", metric) in res and ("leadI", metric) in res:
                    drows.append(dict(model=m, group=name, metric=metric, n_pos=int(pos.sum()),
                                      **diff(res[("12lead", metric)], res[("leadI", metric)])))
    save(pd.DataFrame(rows), "a2_mi_subgroup_perf.csv")
    save(pd.DataFrame(drows), "a2_mi_subgroup_diff.csv")


# ------------------------------------------------------------------ a3
CAL_METRICS = ["ece", "brier", "reliability", "resolution", "uncertainty", "within_bin_residual", "cal_intercept",
               "cal_slope", "cal_citl"]


def a3():
    W = weights()
    rows, seedrows, trows = [], [], []
    comb = {}
    for (m, s) in keys(("12lead", "leadI")):
        runs = all_runs()[(m, s)]
        per = {}
        for r in runs:
            for calib in ("uncal", "cal"):
                for j, c in enumerate(CLS):
                    z = r.zt[:, j] if calib == "uncal" else r.zt[:, j] / r.T[j]
                    out = cal_metrics(W, r.yt[:, j], z)
                    for k in CAL_METRICS:
                        per.setdefault((calib, c, k), []).append(out[k])
                    seedrows.append(dict(model=m, setup=s, seed=r.seed, calib=calib, cls=c, ece=out["ece"][0],
                                         brier=out["brier"][0]))
            trows.append(dict(model=m, setup=s, seed=r.seed, **{f"T_{c}": r.T[j] for j, c in enumerate(CLS)},
                              **{f"thr_logit_{c}": r.thr[j] for j, c in enumerate(CLS)}))
        for calib in ("uncal", "cal"):
            for k in CAL_METRICS:
                per_cls = {c: per[(calib, c, k)] for c in CLS}
                per[(calib, "macro", k)] = [np.mean([per_cls[c][i] for c in CLS], 0) for i in range(len(runs))]
        for (calib, c, k), v in per.items():
            cb = combine(v)
            comb[(m, s, calib, c, k)] = cb
            rows.append(dict(model=m, setup=s, calib=calib, cls=c, metric=k, n_seeds=cb["n_seeds"], est=cb["est"],
                             sd=cb["sd"], lo=cb["lo"], hi=cb["hi"]))
        print("a3 done", m, s, flush=True)
    save(pd.DataFrame(rows), "a3_calibration.csv")
    drows = []
    for (m, s, calib, c, k), a in comb.items():
        if s != "12lead" or (m, "leadI", calib, c, k) not in comb:
            continue
        drows.append(dict(model=m, calib=calib, cls=c, metric=k, **diff(a, comb[(m, "leadI", calib, c, k)])))
    save(pd.DataFrame(drows), "a3_calibration_diff.csv")
    save(pd.DataFrame(seedrows), "a3_ece_brier_per_seed.csv")
    save(pd.DataFrame(trows), "a3_temperature_threshold_per_seed.csv")


def a3b():
    """Bootstrap bias of the macro ECE (mean of the seed-averaged resample values minus the point estimate)."""
    W = weights()
    rows, comb = [], {}
    for (m, s) in keys(("12lead", "leadI")):
        for calib in ("uncal", "cal"):
            per = []
            for r in all_runs()[(m, s)]:
                per.append(np.mean([cal_metrics(W, r.yt[:, j], r.zt[:, j] if calib == "uncal" else r.zt[:, j] / r.T[j],
                                                want_logistic=False)["ece"] for j in range(NC)], 0))
            c = combine(per)
            comb[(m, s, calib)] = c
            rows.append(dict(model=m, setup=s, calib=calib, what="macro_ece", point=c["est"], boot_mean=float(c["draws"].mean()),
                             bias=float(c["draws"].mean() - c["est"]), pct_lo=c["lo"], pct_hi=c["hi"],
                             basic_lo=2 * c["est"] - c["hi"], basic_hi=2 * c["est"] - c["lo"]))
    for m in MODELS:
        for calib in ("uncal", "cal"):
            a_, b_ = comb[(m, "12lead", calib)], comb[(m, "leadI", calib)]
            d = b_["draws"] - a_["draws"]
            pt = b_["est"] - a_["est"]
            rows.append(dict(model=m, setup="leadI-12lead", calib=calib, what="macro_ece_diff", point=pt, boot_mean=float(d.mean()),
                             bias=float(d.mean() - pt), pct_lo=float(np.percentile(d, 2.5)), pct_hi=float(np.percentile(d, 97.5)),
                             basic_lo=2 * pt - float(np.percentile(d, 97.5)), basic_hi=2 * pt - float(np.percentile(d, 2.5))))
    save(pd.DataFrame(rows), "a3_macro_ece_bootstrap_bias.csv")


# ------------------------------------------------------------------ a4
def a4():
    W = weights()
    rows = []
    r0 = ref_run()
    for (m, s) in keys(SETUPS):
        runs = all_runs()[(m, s)]
        for c in CLS:
            j = J[c]
            ops = [op_stats(W, r.yt[:, j], r.zt[:, j], r.thr[j]) for r in runs]
            comb = {k: combine([o[k] for o in ops]) for k in ("sens", "spec", "ppv", "npv")}
            vspec = [float(np.mean(r.zv[r.yv[:, j] == 0, j] <= r.thr[j])) for r in runs]
            vsens = [float(np.mean(r.zv[r.yv[:, j] == 1, j] > r.thr[j])) for r in runs]
            thr = np.array([r.thr[j] for r in runs])
            thrp = sigmoid(thr)
            thrc = np.array([sigmoid(r.thr[j] / r.T[j]) for r in runs])
            row = dict(model=m, setup=s, cls=c, n_seeds=len(runs), n_test=len(r0.yt), n_test_pos=int(r0.yt[:, j].sum()),
                       test_prevalence=float(r0.yt[:, j].mean()), thr_logit=thr.mean(), thr_prob_uncal=thrp.mean(),
                       thr_prob_cal=thrc.mean(), thr_prob_uncal_min=thrp.min(), thr_prob_uncal_max=thrp.max(),
                       val_spec=np.mean(vspec), val_sens=np.mean(vsens))
            for k, cb in comb.items():
                row.update({k: cb["est"], k + "_sd": cb["sd"], k + "_lo": cb["lo"], k + "_hi": cb["hi"]})
            rows.append(row)
    save(pd.DataFrame(rows), "a4_operating_points.csv")


# ------------------------------------------------------------------ a5
def a5():
    W = weights()
    r0 = ref_run()
    groups = {"all": np.ones(len(r0.sex), bool), "sex=male": r0.sex == 0, "sex=female": r0.sex == 1}
    groups.update({f"age={b}": r0.band == b for b in C.AGE_BANDS})
    rows, drows = [], []
    for m in MODELS:
        for c in ("MI", "AFIB"):
            j = J[c]
            for g, mk in groups.items():
                npos = int(((r0.yt[:, j] == 1) & mk).sum())
                nneg = int(((r0.yt[:, j] == 0) & mk).sum())
                res = {}
                for s in ("12lead", "leadI"):
                    runs = all_runs().get((m, s))
                    if not runs:
                        continue
                    ops = [op_stats(W, r.yt[:, j], r.zt[:, j], r.thr[j], mk) for r in runs]
                    for k in ("sens", "spec"):
                        if k == "sens" and npos < 10:
                            continue
                        res[(s, k)] = combine([o[k] for o in ops])
                for (s, k), cb in res.items():
                    rows.append(dict(model=m, cls=c, group=g, setup=s, metric=k, n_pos=npos, n_neg=nneg,
                                     n_seeds=cb["n_seeds"], est=cb["est"], sd=cb["sd"], lo=cb["lo"], hi=cb["hi"]))
                for k in ("sens", "spec"):
                    if ("12lead", k) in res and ("leadI", k) in res:
                        drows.append(dict(model=m, cls=c, group=g, metric=k, n_pos=npos, n_neg=nneg,
                                          **diff(res[("12lead", k)], res[("leadI", k)])))
    save(pd.DataFrame(rows), "a5_subgroup_operating.csv")
    save(pd.DataFrame(drows), "a5_subgroup_operating_diff.csv")


# ------------------------------------------------------------------ a6
def a6():
    import external_data as X
    ext = RES / "external"
    sumry = pd.read_csv(ext / "summary.csv").drop_duplicates(["run", "dataset", "label", "group"], keep="last")
    rows = []
    for dset in X.DATASETS:
        meta = pd.read_parquet(C.ROOT / "data" / "external" / "cache" / f"{dset}_meta.parquet")
        n = len(meta)
        rng = np.random.default_rng(C.BOOT_SEED)
        Wx = np.ones((B + 1, n), dtype=np.float64)
        for b in range(B):
            Wx[b + 1] = np.bincount(rng.integers(0, n, n), minlength=n)  # record-level (no patient ids in the data)
        # labels evaluated in the paper (evaluate_external.evaluate_dataset): label name -> (output, y with NaN = excluded)
        plan = {"AFIB": ("AFIB", meta["AFIB"]), "NORM": ("NORM", meta["NORM"])}
        for lab in ("CD", "STTC", "HYP"):
            if (meta[lab] == 1).sum() >= 30:
                plan[lab] = (lab, meta[lab])
        plan["AFIB_AFL"] = ("AFIB", meta["AFIB_AFL"])
        plan["AFIB_exclAFL"] = ("AFIB", meta["AFIB"].where(~((meta["AFL"] == 1) & (meta["AFIB"] != 1))))
        if (meta["AFL"] == 1).sum() >= 30:
            plan["AFL"] = ("AFIB", meta["AFL"])
        for (m, s) in keys(SETUPS):
            runs = all_runs()[(m, s)]
            Z = []
            for r in runs:
                d = np.load(ext / r.dir.name / f"preds_{dset}.npz", allow_pickle=False)
                assert (d["record"] == meta.record.values.astype("U16")).all()
                Z.append(d["logits"].astype(np.float64))
            Zens = np.mean(Z, 0)  # seed-averaged logits
            for lab, (out, y) in plan.items():
                j = J[out]
                ok = y.notna().values
                yy = np.nan_to_num(y.values.astype(np.float64))
                if yy[ok].sum() == 0:
                    continue
                au = w_auroc(Wx, yy, Zens[:, j], ok)
                lo, hi = np.nanpercentile(au[1:], [2.5, 97.5])
                ops = [op_stats(Wx, yy, z[:, j], r.thr[j], ok) for z, r in zip(Z, runs)]
                sens, spec = combine([o["sens"] for o in ops]), combine([o["spec"] for o in ops])
                sub = sumry[(sumry.model == m) & (sumry.setup == s) & (sumry.dataset == dset) & (sumry.label == lab) &
                            (sumry.group == "all")]
                rows.append(dict(dataset=dset, label=lab, model=m, setup=s, n=int(ok.sum()), n_pos=int(yy[ok].sum()),
                                 n_seeds=len(runs), auroc_ens=float(au[0]), auroc_ens_lo=float(lo), auroc_ens_hi=float(hi),
                                 auroc_seedmean=float(sub.auroc.mean()), auroc_seedmin=float(sub.auroc.min()),
                                 auroc_seedmax=float(sub.auroc.max()),
                                 sens=sens["est"], sens_sd=sens["sd"], sens_lo=sens["lo"], sens_hi=sens["hi"],
                                 spec=spec["est"], spec_sd=spec["sd"], spec_lo=spec["lo"], spec_hi=spec["hi"]))
            print("a6", dset, m, s, flush=True)
    save(pd.DataFrame(rows), "a6_external_operating.csv")


# ------------------------------------------------------------------ a7
FGROUPS = {
    "amplitude/distribution": ["mean", "std", "min", "max", "ptp", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "skew",
                               "kurt", "mad", "mean_abs_diff", "mean_cross_rate"],
    "spectral band power": ["bp_0.5-5", "bp_5-15", "bp_15-40", "bp_tot"],
    "R-peak count": ["n_peaks"],
    "rhythm (RR/HRV)": ["hr_mean", "rr_mean", "rr_median", "rr_sd", "rr_cv", "rr_range", "rmssd", "nrmssd", "pnn50"],
    "R-amplitude": ["r_amp_mean", "r_amp_sd", "r_amp_cv"],
}


def a7():
    import features as FT
    F = pd.read_parquet(C.CACHE_DIR / "features.parquet").set_index("ecg_id")
    meta = pd.read_parquet(C.CACHE_DIR / "meta.parquet").set_index("ecg_id")
    assert set(sum(FGROUPS.values(), [])) == set(FT.FEATURE_NAMES)
    use = meta[meta.has_label]
    rows = []
    for split, folds in (("train", C.TRAIN_FOLDS), ("val", [C.VAL_FOLD]), ("test", [C.TEST_FOLD]), ("all labelled", list(range(1, 11)))):
        ids = use.index[use.strat_fold.isin(folds)]
        for setup in SETUPS:
            leads = [C.LEADS[i] for i in C.SETUPS[setup]]
            for g, names in FGROUPS.items():
                cols = [f"{l}_{k}" for l in leads for k in names]
                sub = F.loc[ids, cols]
                miss = sub.isna()
                row = dict(split=split, setup=setup, group=g, n_features=len(cols), n_ecgs=len(ids),
                           cell_missing_rate=float(miss.values.mean()),
                           ecg_any_missing=float(miss.any(axis=1).mean()), ecg_all_missing=float(miss.all(axis=1).mean()))
                rows.append(dict(**row))
    save(pd.DataFrame(rows), "a7_feature_missing.csv")
    # per lead: share of ECGs without usable R-peak features (n_peaks < 3), all labelled ECGs and AF-positive test ECGs
    ids_all = use.index
    ids_af = use.index[(use.AFIB == 1)]
    ids_te = use.index[use.strat_fold == C.TEST_FOLD]
    ids_te_af = use.index[(use.strat_fold == C.TEST_FOLD) & (use.AFIB == 1)]
    rr = []
    for l in C.LEADS:
        col = f"{l}_hr_mean"
        rr.append(dict(lead=l, missing_all=float(F.loc[ids_all, col].isna().mean()),
                       missing_af_pos=float(F.loc[ids_af, col].isna().mean()),
                       missing_af_neg=float(F.loc[use.index[use.AFIB == 0], col].isna().mean()),
                       missing_test=float(F.loc[ids_te, col].isna().mean()),
                       missing_test_af_pos=float(F.loc[ids_te_af, col].isna().mean())))
    save(pd.DataFrame(rr), "a7_rhythm_missing_by_lead.csv")


# ------------------------------------------------------------------ a8
def a8():
    ix = pd.read_csv(RES / "summary_interactions.csv")
    info = dict(n_interactions=int(len(ix)), by_model=ix.groupby("model").size().to_dict(),
                by_kind=ix.groupby("kind").size().to_dict(), outputs=sorted(ix.cls.unique().tolist()),
                n_ci_excludes_zero=int(((ix.ci_lo > 0) | (ix.ci_hi < 0)).sum()),
                n_p_lt_005=int((ix.p_boot < 0.05).sum()),
                expected_by_chance_at_5pct=round(0.05 * len(ix), 2))
    ex = ix[(ix.ci_lo > 0) | (ix.ci_hi < 0)][["model", "kind", "cls", "delta", "ci_lo", "ci_hi", "p_boot"]]
    info["ci_excluding_zero_rows"] = ex.round(4).to_dict("records")
    r = [json.load(open(d / "run_info.json")) for d in sorted(RES.glob("*__*__seed*")) if (d / "run_info.json").exists()]
    info["latency_threads_field_values"] = sorted({x.get("threads") for x in r})
    info["torch_versions"] = sorted({x.get("torch") for x in r if x.get("torch")})
    lat = pd.DataFrame([dict(model=x["model"], setup=x["setup"], seed=x["seed"], lat=x.get("latency_ms_1thread")) for x in r])
    info["latency_ms_available_for"] = lat.dropna().groupby("model").size().to_dict()
    with open(OUT / "a8_code_facts.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "ci_excluding_zero_rows"}, indent=1))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["a1", "a2", "a3", "a3b", "a4", "a5", "a6", "a7", "a8"]
    for t in todo:
        print("=== ", t, flush=True)
        globals()[t]()
