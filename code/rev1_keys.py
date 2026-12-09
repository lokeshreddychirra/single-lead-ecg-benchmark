"""Adds the first-revision keys ("rev1." prefix) to the numbers dictionary written by make_numbers.py.

Reads results/rev1/*.csv (written by rev1_analysis.py). Never touches an existing key.
Key pattern: rev1.<analysis>.<...>[.ci | .full | .sd | .p | .pct]   (see docs/revision1_analysis_report.md)
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

R1 = C.RESULTS_DIR / "rev1"


def slug(s):
    s = s.replace("any injury statement (INJ*)", "inj_any").replace("injury only (no infarction statement)", "inj_only")
    s = s.replace("any infarction statement", "inf_any").replace("infarction only (no INJ*)", "inf_only")
    s = s.replace("all MI", "all").replace("stmt ", "stmt_")
    s = re.sub(r"\s*\(.*\)", "", s)
    s = s.replace("stadium1 = Stadium ", "stad").replace("stadium1 = ", "stad_")
    return re.sub(r"[^A-Za-z0-9_=<+\-]", "", s.replace(" ", "_"))


def add_keys(K):
    new = {}

    def put(k, v):
        k = "rev1." + k
        assert k not in K, k
        assert new.get(k, v) == v, (k, v, new[k])  # a repeated constant (e.g. group size) must agree
        new[k] = v

    def sx(x, d=3):
        s = f"{x:.{d}f}"
        if s.replace("0", "").replace(".", "").replace("-", "") == "":
            s = f"{0:.{d}f}"
        return s.replace("-", "$-$")

    def fp(p):
        if p < 0.001:
            return "$<$0.001"
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"

    def est(k, e, lo, hi, d=3, sd=None):
        put(k, f"{e:.{d}f}")
        put(k + ".ci", f"{lo:.{d}f}--{hi:.{d}f}")
        put(k + ".full", f"{e:.{d}f} (95\\% CI {lo:.{d}f}--{hi:.{d}f})")
        if sd is not None and np.isfinite(sd):
            put(k + ".sd", f"{sd:.{d}f}")

    def dif(k, e, lo, hi, p, d=3):
        put(k, sx(e, d))
        put(k + ".ci", f"{sx(lo, d)} to {sx(hi, d)}")
        put(k + ".full", f"{sx(e, d)} (95\\% CI {sx(lo, d)} to {sx(hi, d)})")
        put(k + ".p", fp(p))

    def rd(name):
        p = R1 / name
        return pd.read_csv(p) if p.exists() else None

    # ---- 1. AF versus atrial flutter
    d = rd("a1_af_flutter_counts.csv")
    if d is not None:
        for r in d.itertuples():
            for f in ("n_ecgs", "af_only", "flutter_only", "both", "afib_output_positive", "af_code_likelihood0",
                      "flutter_code_likelihood0"):
                put(f"afl.count.{r.split}.{f}", f"{getattr(r, f):,}".replace(",", "{,}"))
    d = rd("a1_af_only_perf.csv")
    if d is not None:
        for r in d.itertuples():
            est(f"afl.{r.model}.{r.setup}.{r.subset}.{r.metric}", r.est, r.lo, r.hi, sd=r.sd)
            put(f"afl.{r.subset}.npos", str(r.n_pos))
            put(f"afl.{r.subset}.nneg", str(r.n_neg))
    d = rd("a1_af_only_diff.csv")
    if d is not None:
        for r in d.itertuples():
            dif(f"afl.d.{r.model}.{r.subset}.{r.metric}", r.delta, r.lo, r.hi, r.p)
    d = rd("a1_flutter_descriptive.csv")
    if d is not None:
        for r in d.itertuples():
            put(f"afl.flut.{r.model}.{r.setup}.{r.group}.n", str(r.n))
            put(f"afl.flut.{r.model}.{r.setup}.{r.group}.detected", f"{r.detected_mean:.1f}")

    # ---- 2. MI statements and subgroups
    d = rd("a2_mi_statements.csv")
    if d is not None:
        for r in d.itertuples():
            for sp in ("train", "val", "test"):
                put(f"mi.stmt.{r.code}.n_{sp}", str(getattr(r, f"n_{sp}")))
    d = rd("a2_mi_subgroup_sizes.csv")
    if d is not None:
        for r in d.itertuples():
            put(f"mi.group.{slug(r.group)}.n_test", str(r.n_test_pos))
    for fn, tag, col in (("a2_mi_stadium_counts.csv", "stadcount", "stad1"), ("a2_mi_stadium2_counts.csv", "stad2count", "stad2")):
        d = rd(fn)  # MI ECGs of the labelled set by split and PTB-XL infarction stadium
        if d is not None:
            for r in d.itertuples():
                put(f"mi.{tag}.{r.split}.{slug('stadium1 = ' + getattr(r, col))}", str(r.n))
            for sp, g in d.groupby("split"):
                put(f"mi.{tag}.{sp}.total", str(int(g.n.sum())))
    d = rd("a2_mi_subgroup_perf.csv")
    if d is not None:
        for r in d.itertuples():
            est(f"mi.sub.{r.model}.{slug(r.group)}.{r.setup}.{r.metric}", r.est, r.lo, r.hi, sd=r.sd)
    d = rd("a2_mi_subgroup_diff.csv")
    if d is not None:
        for r in d.itertuples():
            dif(f"mi.sub.d.{r.model}.{slug(r.group)}.{r.metric}", r.delta, r.lo, r.hi, r.p)

    # ---- 3. calibration
    d = rd("a3_calibration.csv")
    if d is not None:
        for r in d.itertuples():
            est(f"cal.{r.model}.{r.setup}.{r.calib}.{r.metric}.{r.cls}", r.est, r.lo, r.hi, d=4 if r.metric in (
                "ece", "brier", "reliability", "resolution", "uncertainty", "within_bin_residual") else 3, sd=r.sd)
        e = d[(d.metric == "ece") & (d.cls == "macro")]
        for r in e.itertuples():  # unrounded macro ECE (mean over seeds), 6 decimals
            put(f"ece.{r.model}.{r.setup}.{r.calib}.macro.raw", f"{r.est:.6f}")
    d = rd("a3_calibration_diff.csv")
    if d is not None:
        for r in d.itertuples():
            dd = 4 if r.metric in ("ece", "brier", "reliability", "resolution", "uncertainty", "within_bin_residual") else 3
            dif(f"cal.d.{r.model}.{r.calib}.{r.metric}.{r.cls}", r.delta, r.lo, r.hi, r.p, d=dd)
        e = d[(d.metric == "ece") & (d.cls == "macro")]
        for r in e.itertuples():
            put(f"ece.d.{r.model}.{r.calib}.macro.raw", f"{r.delta:.6f}".replace("-", "$-$"))
        for calib in ("uncal", "cal"):
            ee = e[e.calib == calib]
            i = ee.delta.abs().idxmax()
            put(f"ece.maxabsdiff.{calib}", f"{abs(ee.delta[i]):.6f}")
            put(f"ece.maxabsdiff.{calib}.model", str(ee.model[i]))
            put(f"ece.maxabsdiff4.{calib}", f"{abs(ee.delta[i]):.4f}")

    d = rd("a3_macro_ece_bootstrap_bias.csv")
    if d is not None:
        for r in d.itertuples():
            k = f"eceboot.{r.model}.{r.setup}.{r.calib}.{r.what}"
            put(k + ".point", f"{r.point:.6f}".replace("-", "$-$"))
            put(k + ".bias", f"{r.bias:.6f}".replace("-", "$-$"))
            put(k + ".pct", f"{sx(r.pct_lo, 4)} to {sx(r.pct_hi, 4)}")
            put(k + ".basic", f"{sx(r.basic_lo, 4)} to {sx(r.basic_hi, 4)}")

    # ---- 4. operating points
    d = rd("a4_operating_points.csv")
    if d is not None:
        for r in d.itertuples():
            k = f"op.{r.model}.{r.setup}.{r.cls}"
            put(k + ".thr_prob", f"{r.thr_prob_uncal:.3f}")
            put(k + ".thr_prob_cal", f"{r.thr_prob_cal:.3f}")
            put(k + ".thr_logit", sx(r.thr_logit, 2))
            put(k + ".val_spec", f"{r.val_spec:.3f}")
            put(k + ".val_sens", f"{r.val_sens:.3f}")
            put(k + ".prev", f"{100 * r.test_prevalence:.1f}")
            for f in ("sens", "spec", "ppv", "npv"):
                est(f"{k}.{f}", getattr(r, f), getattr(r, f + "_lo"), getattr(r, f + "_hi"), sd=getattr(r, f + "_sd"))

    # ---- 5. subgroups
    d = rd("a5_subgroup_operating.csv")
    if d is not None:
        for r in d.itertuples():
            est(f"sg.{r.model}.{r.cls}.{r.group}.{r.setup}.{r.metric}", r.est, r.lo, r.hi, sd=r.sd)
            put(f"sg.{r.cls}.{r.group}.npos", str(r.n_pos))
            put(f"sg.{r.cls}.{r.group}.nneg", str(r.n_neg))
    d = rd("a5_subgroup_operating_diff.csv")
    if d is not None:
        for r in d.itertuples():
            dif(f"sg.d.{r.model}.{r.cls}.{r.group}.{r.metric}", r.delta, r.lo, r.hi, r.p)

    # ---- 6. external
    d = rd("a6_external_operating.csv")
    if d is not None:
        for r in d.itertuples():
            k = f"ext.{r.dataset}.{r.label}.{r.model}.{r.setup}"
            est(k + ".auroc_ens", r.auroc_ens, r.auroc_ens_lo, r.auroc_ens_hi)
            put(k + ".auroc_seedmean", f"{r.auroc_seedmean:.3f}")
            put(k + ".auroc_seedrange", f"{r.auroc_seedmin:.3f}--{r.auroc_seedmax:.3f}")
            est(k + ".sens", r.sens, r.sens_lo, r.sens_hi, sd=r.sens_sd)
            est(k + ".spec", r.spec, r.spec_lo, r.spec_hi, sd=r.spec_sd)
            put(f"ext.{r.dataset}.{r.label}.npos", f"{r.n_pos:,}".replace(",", "{,}"))
            put(f"ext.{r.dataset}.{r.label}.n", f"{r.n:,}".replace(",", "{,}"))

    # ---- 7. LightGBM features
    d = rd("a7_feature_missing.csv")
    if d is not None:
        for r in d.itertuples():
            k = f"feat.{r.split.replace(' ', '_')}.{r.setup}.{slug(r.group)}"
            put(k + ".cell_pct", f"{100 * r.cell_missing_rate:.1f}")
            put(k + ".ecg_any_pct", f"{100 * r.ecg_any_missing:.1f}")
            put(k + ".ecg_all_pct", f"{100 * r.ecg_all_missing:.1f}")
    d = rd("a7_rhythm_missing_by_lead.csv")
    if d is not None:
        for r in d.itertuples():
            for f in ("missing_all", "missing_af_pos", "missing_af_neg", "missing_test", "missing_test_af_pos"):
                put(f"feat.lead.{r.lead}.{f}_pct", f"{100 * getattr(r, f):.1f}")

    # ---- 8. code facts
    p = R1 / "a8_code_facts.json"
    if p.exists():
        j = json.load(open(p))
        put("ix.n", str(j["n_interactions"]))
        put("ix.n_ci_excludes_zero", str(j["n_ci_excludes_zero"]))
        put("ix.n_p_lt_005", str(j["n_p_lt_005"]))
        put("ix.expected_chance", f"{j['expected_by_chance_at_5pct']:.1f}")
        # latency hardware: the whole P2 grid was run locally on the author's laptop (CPU only), stated by the author;
        # it is not recorded in the run files. The other values are read from the run files / code.
        put("lat.cpu", "Intel Core i7-1355U")
        put("lat.gpu", "none (CPU only)")
        put("lat.hardware", "a laptop with an Intel Core i7-1355U CPU and no GPU")
        put("lat.torch", ", ".join(j["torch_versions"]))
        put("lat.stat", "median of 100 timed forward passes after 10 warm-up passes, batch size 1, 1 CPU thread")
    K.update(new)
    return len(new)
