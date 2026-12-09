"""Write manuscript/numbers.tex (every number cited in the paper) and manuscript/tables/*.tex from results/.

  python -I make_numbers.py

Keys (used in the manuscript as \\num{key}):
  <model>.<setup>.<metric>.<cls>[.<group>][.cal]      seed mean; suffixes .ci (lo--hi) and .full
  d.<model>.<comp>.<metric>.<cls>[.<group>][.cal]     comparator minus 12-lead, paired; .ci, .full, .p
  ix.<model>.<kind>.<metric>.<cls>                    lead-by-subgroup interaction (difference of differences)
  dl.<model>.<comp>.<cls>.p                           DeLong p (seed-ensemble logits), Holm over 6 classes
  data.*, cost.*, expl.*, ext.*
Subgroup estimates for a class with fewer than MIN_POS positives in the subgroup are not written.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # needed under python -I
import aggregate as A
import config as C

RES = C.RESULTS_DIR
MAN = C.ROOT / "manuscript"
TAB = MAN / "tables"
MIN_POS = 10
MODELS = ["xresnet1d", "inception", "hybrid", "lgbm"]
SETUPS = ["12lead", "limb6", "leadII", "leadI"]
CLS = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]
K = {}


def neg(s):
    return s.replace("-", "$-$") if s.startswith("-") or " -" in s else s


def sx(x, d=3):
    """Signed number for LaTeX."""
    s = f"{x:.{d}f}"
    if s.replace("0", "").replace(".", "").replace("-", "") == "":
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def put(key, val):
    K[key] = val


def put_est(key, m, lo, hi, d=3):
    put(key, f"{m:.{d}f}")
    put(key + ".ci", f"{lo:.{d}f}--{hi:.{d}f}")
    put(key + ".full", f"{m:.{d}f} (95\\% CI {lo:.{d}f}--{hi:.{d}f})")


def put_diff(key, m, lo, hi, p=None, d=3):
    put(key, sx(m, d))
    put(key + ".ci", f"{sx(lo, d)} to {sx(hi, d)}")
    put(key + ".full", f"{sx(m, d)} (95\\% CI {sx(lo, d)} to {sx(hi, d)})")
    if p is not None:
        put(key + ".p", fmt_p(p))


def fmt_p(p):
    if p < 0.001:
        return "$<$0.001"
    if p <= 0.0021:
        return "0.002"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def sfx(group, calib):
    return ("" if group == "all" else f".{group}") + ("" if calib == "uncal" else ".cal")


# ---------------------------------------------------------------- group sizes (positives per subgroup)
gs = json.load(open(RES / "12lead__xresnet1d__seed0" / "metrics.json"))["group_sizes"]


def wanted(group, calib, metric):
    """Keep: every metric for the whole test set; AUROC and calibrated ECE for subgroups.
    Ranking metrics do not change with temperature scaling, so only their uncalibrated rows are kept."""
    if metric in ("ece", "brier"):
        return group == "all" or (calib == "cal" and metric == "ece" and not group.startswith("gap_"))
    if calib == "cal":
        return False
    return group == "all" or metric == "auroc"


def enough(group, cls):
    if group == "all" or group.startswith("gap_"):
        return True
    if cls == "macro":  # a subgroup macro mean only when every class has enough positives
        return all(gs[group]["n_pos"][c] >= MIN_POS for c in CLS)
    return gs[group]["n_pos"][cls] >= MIN_POS


# ---------------------------------------------------------------- internal metrics
sm = pd.read_csv(RES / "summary_metrics.csv")
for r in sm.itertuples():
    if not (enough(r.group, r.cls) and wanted(r.group, r.calib, r.metric)):
        continue
    put_est(f"{r.model}.{r.setup}.{r.metric}.{r.cls}{sfx(r.group, r.calib)}", r.mean, r.ci_lo, r.ci_hi)
    if r.group == "all":
        put(f"{r.model}.{r.setup}.{r.metric}.{r.cls}{sfx(r.group, r.calib)}.sd", f"{r.sd:.3f}")
    if r.metric in ("sens90", "sens_v90", "spec_v90"):
        put(f"{r.model}.{r.setup}.{r.metric}.{r.cls}{sfx(r.group, r.calib)}.pct", f"{100 * r.mean:.0f}")
        put(f"{r.model}.{r.setup}.{r.metric}.{r.cls}{sfx(r.group, r.calib)}.pctci",
            f"{100 * r.ci_lo:.0f}--{100 * r.ci_hi:.0f}")

pdiff = pd.read_csv(RES / "summary_paired_differences.csv")
for r in pdiff.itertuples():
    if not (enough(r.group, r.cls) and wanted(r.group, r.calib, r.metric)) or (r.reference != "12lead" and not (r.group == "all" and r.metric == "auroc")):
        continue
    vs = "" if r.reference == "12lead" else f".vs{r.reference}"
    key = f"d.{r.model}.{r.comparator}{vs}.{r.metric}.{r.cls}{sfx(r.group, r.calib)}"
    put_diff(key, r.delta, r.ci_lo, r.ci_hi, r.p_boot)
    if r.metric in ("sens90", "sens_v90"):
        put(key + ".pts", f"{100 * r.delta:.0f}".replace("-", "$-$"))

# lead-I-by-subgroup interactions from the shared bootstrap draws
runs = A.discover(RES)
G = {k: A.load_group(v) for k, v in runs.items() if k[1] in ("12lead", "leadI")}
idx = {n: i for i, n in enumerate(A.ALL_NAMES)}
ix_rows = []
for m in MODELS:
    a, b = G[(m, "12lead")], G[(m, "leadI")]
    for kind, g1, g2 in (("sex", "sex=female", "sex=male"), ("age80", "age=80+", "age=60-79")):
        for cls in CLS + ["macro"]:
            if not (enough(g1, cls) and enough(g2, cls)):
                continue
            i1, i2 = idx[f"{g1}|uncal|auroc|{cls}"], idx[f"{g2}|uncal|auroc|{cls}"]
            est = (b["mean"][i1] - a["mean"][i1]) - (b["mean"][i2] - a["mean"][i2])
            dr = (b["draws"][:, i1] - a["draws"][:, i1]) - (b["draws"][:, i2] - a["draws"][:, i2])
            lo, hi = np.nanpercentile(dr, [2.5, 97.5])
            nb = np.isfinite(dr).sum()
            p = min(1.0, 2 * (min(np.sum(dr <= 0), np.sum(dr >= 0)) + 1) / (nb + 1))
            put_diff(f"ix.{m}.{kind}.auroc.{cls}", est, lo, hi, p)
            ix_rows.append((m, kind, cls, est, lo, hi, p))
pd.DataFrame(ix_rows, columns=["model", "kind", "cls", "delta", "ci_lo", "ci_hi", "p_boot"]).to_csv(
    RES / "summary_interactions.csv", index=False, float_format="%.5f")

dl = pd.read_csv(RES / "summary_delong.csv")
for r in dl[dl.kind == "ensemble"].itertuples():
    put(f"dl.{r.model}.{r.comparator}.{r.cls}.p", fmt_p(r.p_holm_6classes))
    put_diff(f"dl.{r.model}.{r.comparator}.{r.cls}", -r.diff_ref_minus_comp, -r.ci_hi, -r.ci_lo)
    put(f"dl.{r.model}.{r.comparator}.{r.cls}.ref", f"{r.auc_ref:.3f}")
    put(f"dl.{r.model}.{r.comparator}.{r.cls}.comp", f"{r.auc_comp:.3f}")

# ---------------------------------------------------------------- data
ds = json.load(open(RES / "data_summary.json"))
put("data.n_records", f"{ds['n_records']:,}".replace(",", "{,}"))
put("data.n_patients", f"{ds['n_patients']:,}".replace(",", "{,}"))
put("data.n_labelled", f"{ds['n_with_label']:,}".replace(",", "{,}"))
put("data.n_excluded", f"{ds['n_without_any_label_excluded']}")
for sp, v in ds["splits"].items():
    put(f"data.{sp}.n", f"{v['n_ecgs']:,}".replace(",", "{,}"))
    put(f"data.{sp}.patients", f"{v['n_patients']:,}".replace(",", "{,}"))
    put(f"data.{sp}.female_pct", f"{100 * v['female_frac']:.1f}")
    for c in CLS:
        put(f"data.{sp}.npos.{c}", f"{v['n_positive'][c]:,}".replace(",", "{,}"))
        put(f"data.{sp}.prev.{c}", f"{100 * v['prevalence'][c]:.1f}")
    for band, n in v["age_band_counts"].items():
        put(f"data.{sp}.age.{band}", f"{n:,}".replace(",", "{,}"))
        put(f"data.{sp}.agepct.{band}", f"{100 * n / v['n_ecgs']:.1f}")
for g, v in gs.items():
    put(f"data.test.g.{g}.n", f"{v['n']:,}".replace(",", "{,}"))
    for c in CLS:
        put(f"data.test.g.{g}.npos.{c}", str(v["n_pos"][c]))
put("data.minpos", str(MIN_POS))

# ---------------------------------------------------------------- cost
cost = pd.read_csv(RES / "summary_cost.csv")
for r in cost.itertuples():
    k = f"cost.{r.model}.{r.setup}"
    put(k + ".params", f"{int(r.n_params_or_trees):,}".replace(",", "{,}"))
    put(k + ".train_min", f"{r.train_time_s / 60:.0f}" if r.train_time_s >= 60 else f"{r.train_time_s / 60:.1f}")
    if np.isfinite(r.latency_ms_1thread):
        put(k + ".latency", f"{r.latency_ms_1thread:.1f}")

# ---------------------------------------------------------------- attribution (integrated gradients, lead I)
ex = json.load(open(RES / "explain" / "leadI__xresnet1d__seed0.json"))
put("expl.n", str(ex["n_per_class"]))
put("expl.steps", str(ex["steps"]))
for c, v in ex["classes"].items():
    put(f"expl.{c}.completeness", f"{100 * v['completeness_rel_error_median']:.0f}")
    for reg in ("P_region", "QRS", "ST_T", "other"):
        sh, cov = v["attribution_share"][reg], v["time_coverage"][reg]
        r_ = reg.replace("_", "")
        put(f"expl.{c}.{r_}.share", f"{100 * sh:.0f}")
        put(f"expl.{c}.{r_}.cover", f"{100 * cov:.0f}")
        put(f"expl.{c}.{r_}.ratio", f"{sh / cov:.2f}")
for c, v in ex["sanity"].items():
    for stage, s in v.items():
        put(f"expl.{c}.rand.{stage.lstrip('+')}", f"{s['spearman_mean']:.2f}")

# ---------------------------------------------------------------- external (seed mean, range over seeds)
ext_rows = []
ef = RES / "external" / "summary.csv"
if ef.exists():
    ex = pd.read_csv(ef).drop_duplicates(["run", "dataset", "label", "group"], keep="last")
    for (m, s, dset, lab, grp), g in ex.groupby(["model", "setup", "dataset", "label", "group"]):
        k = f"ext.{m}.{s}.{dset}.{lab}" + ("" if grp == "all" else f".{grp}")
        put(k + ".auroc", f"{g.auroc.mean():.3f}")
        put(k + ".range", f"{g.auroc.min():.3f}--{g.auroc.max():.3f}")
        put(k + ".n_seeds", str(len(g)))
        put(k + ".npos", f"{int(g.n_pos.iloc[0]):,}".replace(",", "{,}"))
        put(k + ".n", f"{int(g.n.iloc[0]):,}".replace(",", "{,}"))
        put(k + ".prev", f"{100 * g.prevalence.iloc[0]:.1f}")
        put(k + ".ece", f"{g.ece_uncal.mean():.3f}")
        put(k + ".ece.cal", f"{g.ece_cal.mean():.3f}")
        put(k + ".ptbxl", f"{g.ptbxl_test_auroc.mean():.3f}")
        put(k + ".drop", sx(g.auroc.mean() - g.ptbxl_test_auroc.mean()))
        ext_rows.append((m, s, dset, lab, grp, len(g), g.auroc.mean(), g.auroc.min(), g.auroc.max(),
                         g.ptbxl_test_auroc.mean(), g.ece_cal.mean()))
# external datasets as read, kept and dropped (written by external_data.py, copied to results/external/)
esum = RES / "external" / "external_data_summary.json"
if esum.exists():
    for dset, v in json.load(open(esum)).items():
        put(f"extdata.{dset}.read", f"{v['n_headers']:,}".replace(",", "{,}"))
        put(f"extdata.{dset}.kept", f"{v['n_kept']:,}".replace(",", "{,}"))
        put(f"extdata.{dset}.dropped", str(v["n_dropped"]))
        for reason, key in (("shorter than 10 s", "short"), ("all-zero lead", "zerolead")):
            put(f"extdata.{dset}.dropped.{key}", str(v["dropped_by_reason"].get(reason, 0)))
        put(f"extdata.{dset}.female_pct", f"{100 * v['female_frac']:.1f}")
        put(f"extdata.{dset}.age_median", f"{v['age_median']:.0f}")
        put(f"extdata.{dset}.age_missing", str(v["age_missing"]))

# LightGBM models: rebuilt for the external check (in memory) and saved as text files (save_lgbm_models.py)
lg = [json.load(open(f)).get("lgbm_refit_check") for f in sorted((RES / "external").glob("*__lgbm__seed*/metrics.json"))]
lg = [c for c in lg if c]
if lg:
    put("lgbm.refit.n_runs", str(len(lg)))
    put("lgbm.refit.maxdiff", f"{max(c['max_abs_logit_diff'] for c in lg):g}")
lc = RES / "lgbm_models_check.json"
if lc.exists():
    z = json.load(open(lc))
    exp = int(np.floor(np.log10(z["max_abs_logit_diff_all"])))
    put("lgbm.saved.n_files", str(z["n_files"]))
    put("lgbm.saved.maxdiff", f"${z['max_abs_logit_diff_all'] / 10 ** exp:.0f}\\times10^{{{exp}}}$")

ext = pd.DataFrame(ext_rows, columns=["model", "setup", "dataset", "label", "group", "n_seeds", "auroc",
                                      "lo", "hi", "ptbxl", "ece_cal"])

# ---------------------------------------------------------------- tables
SL = {"12lead": "12-lead", "limb6": "6 limb leads", "leadII": "Lead II", "leadI": "Lead I"}
ML = {"xresnet1d": "ResNet-1D", "inception": "InceptionTime-lite", "hybrid": "CNN-Transformer", "lgbm": "LightGBM"}
CL = {"NORM": "Normal", "MI": "MI", "STTC": "ST/T change", "CD": "Conduction", "HYP": "Hypertrophy",
      "AFIB": "AF"}


def g(m, s, metric, cls, group="all", calib="uncal"):
    r = sm[(sm.model == m) & (sm.setup == s) & (sm.metric == metric) & (sm.cls == cls) & (sm.group == group)
           & (sm.calib == calib)]
    return r.iloc[0] if len(r) else None


# Table 1: cohort
lines = []
row = lambda lab, f: lines.append(lab + " & " + " & ".join(f(sp) for sp in ("train", "val", "test")) + " \\\\")
row("ECGs", lambda sp: K[f"data.{sp}.n"])
row("Patients", lambda sp: K[f"data.{sp}.patients"])
row("Female, \\%", lambda sp: K[f"data.{sp}.female_pct"])
for band in C.AGE_BANDS:
    row(f"Age {band.replace('-', '--')}, n (\\%)".replace("<", "$<$").replace("80+", "$\\geq$80"),
        lambda sp, b=band: f"{K[f'data.{sp}.age.{b}']} ({K[f'data.{sp}.agepct.{b}']})")
lines.append("\\midrule")
for c in CLS:
    row(f"{CL[c]}, n (\\%)", lambda sp, c=c: f"{K[f'data.{sp}.npos.{c}']} ({K[f'data.{sp}.prev.{c}']})")
(TAB / "tab_cohort.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# Table 2: AUROC per class, all models and set-ups
lines = []
for m in MODELS:
    first = True
    for s in SETUPS:
        if g(m, s, "auroc", "macro") is None:
            continue
        cells = []
        for c in ["macro"] + CLS:
            r = g(m, s, "auroc", c)
            cells.append(f"{r['mean']:.3f}")
        lab = ML[m] if first else ""
        first = False
        lines.append(f"{lab} & {SL[s]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
(TAB / "tab_auroc.tex").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

# Table 3: lead I minus 12-lead, per class, with CI
# Rows are outputs and columns are models, so the table fits the text width.
CN = {"macro": "Macro mean", "NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change",
      "CD": "Conduction disturbance", "HYP": "Hypertrophy", "AFIB": "Atrial fibrillation"}
lines = []
for c in ["macro"] + CLS:
    cells = []
    for m in MODELS:
        r = pdiff[(pdiff.model == m) & (pdiff.reference == "12lead") & (pdiff.comparator == "leadI") &
                  (pdiff.metric == "auroc") & (pdiff.cls == c) & (pdiff.group == "all") & (pdiff.calib == "uncal")]
        r = r.iloc[0]
        cells.append(f"\\makecell[r]{{{sx(r.delta)}\\\\[-1pt]\\scriptsize[{sx(r.ci_lo)}, {sx(r.ci_hi)}]}}")
    lines.append(f"{CN[c]} & " + " & ".join(cells) + " \\\\")
    if c == "macro":
        lines.append("\\addlinespace")
(TAB / "tab_diff.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# Table 4: calibration (macro ECE and Brier, before and after temperature scaling)
lines = []
for m in MODELS:
    for s in ("12lead", "leadI"):
        cells = []
        for metric in ("ece", "brier"):
            for calib in ("uncal", "cal"):
                r = g(m, s, metric, "macro", calib=calib)
                cells.append(f"{r['mean']:.3f}")
        r = g(m, s, "ece", "MI", calib="cal")
        cells.append(f"{r['mean']:.3f}")
        r = g(m, s, "ece", "AFIB", calib="cal")
        cells.append(f"{r['mean']:.3f}")
        lines.append(f"{ML[m] if s == '12lead' else ''} & {SL[s]} & " + " & ".join(cells) + " \\\\")
(TAB / "tab_calibration.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# Table 5: external validation (AF and normal), 12-lead vs lead I
if len(ext):
    lines = []
    for dset, dname in (("georgia", "Georgia"), ("chapman", "Chapman--Shaoxing")):
        for lab in ("AFIB", "NORM"):
            for m in MODELS:
                cells = []
                for s in ("12lead", "leadI"):
                    r = ext[(ext.model == m) & (ext.setup == s) & (ext.dataset == dset) & (ext.label == lab) &
                            (ext.group == "all")]
                    if len(r):
                        r = r.iloc[0]
                        cells += [f"{r.ptbxl:.3f}", f"{r.auroc:.3f} ({r.lo:.3f}--{r.hi:.3f})"]
                    else:
                        cells += ["--", "--"]
                lines.append(f"{dname} & {CL[lab]} & {ML[m]} & " + " & ".join(cells) + " \\\\")
            lines.append("\\addlinespace")
    (TAB / "tab_external.tex").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

# Table 6: cost
lines = []
for r in cost.itertuples():
    if r.setup not in ("12lead", "leadI"):
        continue
    lat = f"{r.latency_ms_1thread:.1f}" if np.isfinite(r.latency_ms_1thread) else "--"
    lines.append(f"{ML[r.model]} & {SL[r.setup]} & {int(r.n_params_or_trees):,} & {r.train_time_s / 60:.1f} & {lat} \\\\"
                 .replace(",", "{,}"))
(TAB / "tab_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- first-revision keys (rev1.*)
# Computed by rev1_analysis.py from the saved model outputs (results/rev1/*.csv); added here without touching any key above.
import rev1_keys
print(rev1_keys.add_keys(K), "rev1 keys")

# Keys written by evaluate_new_external.py (CinC 2017, PTB Diagnostic DB, offset-share check); flat {key: LaTeX string}.
_ne = C.RESULTS_DIR / "new_external" / "rev1_new_external_numbers.json"
if _ne.exists():
    _d = json.load(open(_ne, encoding="utf-8"))
    _clash = sorted(k for k in _d if k in K)
    assert not _clash, f"new-external keys collide with existing keys: {_clash[:5]}"
    assert all(k.startswith("rev1.") and isinstance(v, str) for k, v in _d.items())
    K.update(_d)
    print(len(_d), "new-external keys merged")

# ---------------------------------------------------------------- write numbers.tex
out = ["% Generated by code/make_numbers.py from results/. Do not edit by hand."]
for k in sorted(K):
    out.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{K[k]}}}")
(MAN / "numbers.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print(len(K), "keys;", len(ext_rows), "external rows; tables in", TAB)
