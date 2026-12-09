"""Write the supplementary tables (LaTeX table bodies) from the results files.

Run after aggregate.py and evaluate_external.py:  python make_supplement.py
Output: manuscript/supp_tables/*.tex, read by manuscript/supplement.tex.
"""
import json

import numpy as np
import pandas as pd

import config as C

RES = C.RESULTS_DIR
OUT = C.ROOT / "manuscript" / "supp_tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["xresnet1d", "inception", "hybrid", "lgbm"]
SETUPS = ["12lead", "limb6", "leadII", "leadI"]
CLS = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]
OUTS = ["macro"] + CLS
ML = {"xresnet1d": "ResNet-1D", "inception": "InceptionTime-lite", "hybrid": "CNN-Transformer", "lgbm": "LightGBM"}
SL = {"12lead": "12-lead", "limb6": "6 limb leads", "leadII": "Lead II", "leadI": "Lead I"}
GL = {"sex=female": "Women", "sex=male": "Men", "age=<40": "Age $<$40", "age=40-59": "Age 40--59",
      "age=60-79": "Age 60--79", "age=80+": "Age $\\geq$80"}
MIN_POS = 10

m = pd.read_csv(RES / "summary_metrics.csv")
pdf = pd.read_csv(RES / "summary_paired_differences.csv")
dl = pd.read_csv(RES / "summary_delong.csv")
ix = pd.read_csv(RES / "summary_interactions.csv")
ext = pd.read_csv(RES / "external" / "summary.csv")
gs = json.load(open(RES / "12lead__xresnet1d__seed0" / "metrics.json"))["group_sizes"]


def sx(x, d=3):
    s = f"{x:.{d}f}"
    if s.replace("0", "").replace(".", "").replace("-", "") == "":
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def ci(mean, lo, hi, d=3):
    return f"\\makecell[r]{{{sx(mean, d)}\\\\[-1pt]\\scriptsize[{sx(lo, d)}, {sx(hi, d)}]}}"


def fmt_p(p):
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def enough(group, cls):
    if group == "all":
        return True
    if cls == "macro":
        return all(gs[group]["n_pos"][c] >= MIN_POS for c in CLS)
    return gs[group]["n_pos"][cls] >= MIN_POS


def row_of(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


def met(model, setup, metric, cls, group="all", calib="uncal"):
    return row_of(m, model=model, setup=setup, metric=metric, cls=cls, group=group, calib=calib)


def write(name, lines):
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def runs():
    for mo in MODELS:
        for s in SETUPS:
            if met(mo, s, "auroc", "macro") is not None:
                yield mo, s


# S1, S2: AUROC and AUPRC with 95% CI; S3: AUROC mean (seed SD)
for metric, name in [("auroc", "s_auroc"), ("auprc", "s_auprc")]:
    lines, last = [], None
    for mo, s in runs():
        if last and mo != last:
            lines.append("\\addlinespace")
        cells = [ci(r["mean"], r.ci_lo, r.ci_hi) for r in (met(mo, s, metric, c) for c in OUTS)]
        lines.append(f"{ML[mo] if mo != last else ''} & {SL[s]} & " + " & ".join(cells) + " \\\\")
        last = mo
    write(name, lines)

lines, last = [], None
for mo, s in runs():
    if last and mo != last:
        lines.append("\\addlinespace")
    cells = []
    for c in OUTS:
        r = met(mo, s, "auroc", c)
        cells.append(f"{r['mean']:.3f} ({r.sd:.3f})")
    n = int(met(mo, s, "auroc", "macro").n_seeds)
    lines.append(f"{ML[mo] if mo != last else ''} & {SL[s]} & {n} & " + " & ".join(cells) + " \\\\")
    last = mo
write("s_seedsd", lines)

# S4: sensitivity and specificity (%) at the threshold fixed on validation for 90% specificity
lines, last = [], None
for mo, s in runs():
    if last and mo != last:
        lines.append("\\addlinespace")
    cells = []
    for c in CLS:
        se, sp = met(mo, s, "sens_v90", c), met(mo, s, "spec_v90", c)
        cells.append(f"\\makecell[r]{{{100 * se['mean']:.0f} / {100 * sp['mean']:.0f}\\\\[-1pt]"
                     f"\\scriptsize[{100 * se.ci_lo:.0f}, {100 * se.ci_hi:.0f}]}}")
    lines.append(f"{ML[mo] if mo != last else ''} & {SL[s]} & " + " & ".join(cells) + " \\\\")
    last = mo
write("s_operating", lines)

# S5: paired AUROC differences for every comparison, with bootstrap p for the macro mean
pairs = [("12lead", "limb6"), ("12lead", "leadII"), ("12lead", "leadI"), ("limb6", "leadI"), ("leadII", "leadI")]
lines, last = [], None
for mo in MODELS:
    for ref, comp in pairs:
        cells = []
        for c in OUTS:
            r = row_of(pdf, model=mo, reference=ref, comparator=comp, metric="auroc", cls=c, group="all", calib="uncal")
            if r is None:
                break
            cells.append(ci(r.delta, r.ci_lo, r.ci_hi))
        if len(cells) < len(OUTS):
            continue
        if last and mo != last:
            lines.append("\\addlinespace")
        lines.append(f"{ML[mo] if mo != last else ''} & {SL[comp]} $-$ {SL[ref]} & " + " & ".join(cells) + " \\\\")
        last = mo
write("s_diffs", lines)

# S6: DeLong test on the seed-ensemble logits, 12-lead versus each reduced set-up (Holm over 6 classes)
lines, last = [], None
for mo in MODELS:
    for comp in ["limb6", "leadII", "leadI"]:
        q = dl[(dl.model == mo) & (dl.kind == "ensemble") & (dl.reference == "12lead") & (dl.comparator == comp)]
        if q.empty:
            continue
        if last and mo != last:
            lines.append("\\addlinespace")
        cells = []
        for c in CLS:
            r = q[q.cls == c].iloc[0]
            cells.append(f"\\makecell[r]{{{sx(-r.diff_ref_minus_comp)}\\\\[-1pt]\\scriptsize $p$ {fmt_p(r.p_holm_6classes)}}}")
        lines.append(f"{ML[mo] if mo != last else ''} & {SL[comp]} & " + " & ".join(cells) + " \\\\")
        last = mo
write("s_delong", lines)

# S7: ECE per output before / after temperature scaling
lines, last = [], None
for mo, s in runs():
    if last and mo != last:
        lines.append("\\addlinespace")
    cells = []
    for c in OUTS:
        a, b = met(mo, s, "ece", c), met(mo, s, "ece", c, calib="cal")
        cells.append(f"{a['mean']:.3f} / {b['mean']:.3f}")
    lines.append(f"{ML[mo] if mo != last else ''} & {SL[s]} & " + " & ".join(cells) + " \\\\")
    last = mo
write("s_calib", lines)

# S8: subgroup AUROC for ResNet-1D, 12 leads and lead I, and the paired difference
lines = []
for g in GL:
    for i, (kind, s) in enumerate([("12-lead", "12lead"), ("Lead I", "leadI"), ("Difference", None)]):
        cells = []
        for c in OUTS:
            if not enough(g, c):
                cells.append("--")
                continue
            if s:
                r = met("xresnet1d", s, "auroc", c, group=g)
                cells.append(f"{r['mean']:.3f}")
            else:
                r = row_of(pdf, model="xresnet1d", reference="12lead", comparator="leadI", metric="auroc", cls=c,
                           group=g, calib="uncal")
                cells.append(ci(r.delta, r.ci_lo, r.ci_hi))
        lab = f"{GL[g]} (n = {gs[g]['n']:,})" if i == 0 else ""
        lines.append(f"{lab} & {kind} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
write("s_subgroups", lines[:-1])

lines = []
for g in GL:
    lines.append(f"{GL[g]} & {gs[g]['n']:,} & " + " & ".join(str(gs[g]['n_pos'][c]) for c in CLS) + " \\\\")
write("s_groupsizes", lines)

# S9: interactions for every model
KL = {"sex": "Women $-$ men", "age80": "$\\geq$80 $-$ 60--79"}
lines, last = [], None
for mo in MODELS:
    for kind in ["sex", "age80"]:
        q = ix[(ix.model == mo) & (ix.kind == kind)]
        if q.empty:
            continue
        cells = []
        for c in OUTS:
            r = q[q.cls == c]
            cells.append("--" if r.empty or pd.isna(r.iloc[0].delta) else ci(r.iloc[0].delta, r.iloc[0].ci_lo, r.iloc[0].ci_hi))
        if last and mo != last:
            lines.append("\\addlinespace")
        lines.append(f"{ML[mo] if mo != last else ''} & {KL[kind]} & " + " & ".join(cells) + " \\\\")
        last = mo
write("s_interactions", lines)

# S10: external check, all labels (mean over seeds, range of seed estimates)
DL = {"georgia": "Georgia", "chapman": "Chapman--Shaoxing"}
LL = {"AFIB": "AF (primary)", "NORM": "Normal ECG", "CD": "Conduction", "STTC": "ST/T change", "HYP": "Hypertrophy",
      "AFL": "Atrial flutter", "AFIB_AFL": "AF or flutter", "AFIB_exclAFL": "AF, flutter records removed"}
e = ext[ext.group == "all"]
lines = []
for ds in ["georgia", "chapman"]:
    for lab in ["AFIB", "NORM", "CD", "STTC", "HYP", "AFIB_AFL", "AFIB_exclAFL", "AFL"]:
        q = e[(e.dataset == ds) & (e.label == lab)]
        if q.empty:
            continue
        first = True
        for mo in MODELS:
            cells = []
            for s in ["12lead", "leadI"]:
                r = q[(q.model == mo) & (q.setup == s)]
                if r.empty:
                    cells += ["--", "--"]
                    continue
                cells.append(f"{r.auroc.mean():.3f} ({r.auroc.min():.3f}--{r.auroc.max():.3f})")
                cells.append(f"{r.ece_uncal.mean():.3f} / {r.ece_cal.mean():.3f}")
            n, npos = int(q.n.iloc[0]), int(q.n_pos.iloc[0])
            head = f"{DL[ds]} & {LL[lab]} & {npos:,}/{n:,}" if first else " & & "
            lines.append(f"{head} & {ML[mo]} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\addlinespace")
write("s_external", lines[:-1])

# S11: external AF by sex and age (ResNet-1D)
q = ext[(ext.label == "AFIB") & (ext.model == "xresnet1d") & (ext.group != "all")]
lines = []
for ds in ["georgia", "chapman"]:
    for g in ["sex=female", "sex=male", "age=40-59", "age=60-79", "age=80+"]:
        cells = []
        for s in ["12lead", "leadI"]:
            r = q[(q.dataset == ds) & (q.group == g) & (q.setup == s)]
            if r.empty or r.n_pos.iloc[0] < MIN_POS:
                cells.append("--")
            else:
                cells.append(f"{r.auroc.mean():.3f}")
        r = q[(q.dataset == ds) & (q.group == g)]
        np_ = f"{int(r.n_pos.iloc[0]):,}/{int(r.n.iloc[0]):,}" if len(r) else "--"
        lines.append(f"{DL[ds] if g == 'sex=female' else ''} & {GL[g]} & {np_} & " + " & ".join(cells) + " \\\\")
    lines.append("\\addlinespace")
write("s_external_groups", lines[:-1])

# S12: PTB-XL label definitions (diagnostic statements per superclass)
scp = pd.read_csv(C.DATA_DIR / "scp_statements.csv", index_col=0)
dg = scp[scp.diagnostic == 1]
NAMES = {"NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change", "CD": "Conduction disturbance",
         "HYP": "Hypertrophy"}
lines = []
for c in ["NORM", "MI", "STTC", "CD", "HYP"]:
    codes = ", ".join(sorted(dg[dg.diagnostic_class == c].index))
    lines.append(f"{NAMES[c]} & {codes.replace('_', chr(92) + '_')} \\\\")
lines.append("Atrial fibrillation & AFIB, AFLT (rhythm statements) \\\\")
write("s_labels", lines)

# S13: external label mapping (Challenge 2021 abbreviations)
lm = pd.read_csv(C.ROOT / "data" / "external" / "label_mapping.csv")
lines = []
for sup in ["AFIB", "AFL", "NORM", "CD", "STTC", "HYP", "MI"]:
    q = lm[lm.superclass == sup]
    if q.empty:
        continue
    pos = ", ".join(sorted(q[q.role == "positive"].abbreviation.unique()))
    amb = ", ".join(sorted(q[q.role == "ambiguous"].abbreviation.unique())) or "--"
    lines.append(f"{sup} & {pos} & {amb} \\\\".replace("_", "\\_"))
write("s_extlabels", lines)

print("supplement tables written to", OUT)
