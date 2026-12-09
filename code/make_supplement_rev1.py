"""Supplementary table bodies for the first revision (LaTeX rows, same style as make_supplement.py).

  python -I make_supplement_rev1.py
Reads results/rev1/*.csv (rev1_analysis.py). Writes manuscript/supp_tables/rev1_*.tex (table bodies only, to be read
with \\tbody{...}) and manuscript/supp_tables/rev1_wrappers.tex (suggested table headers and captions). supplement.tex is
NOT changed by this script.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

R1 = C.RESULTS_DIR / "rev1"
NLAB = json.load(open(C.RESULTS_DIR / "data_summary.json"))["n_with_label"]
OUT = C.ROOT / "manuscript" / "supp_tables"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["xresnet1d", "inception", "hybrid", "lgbm"]
SETUPS = ["12lead", "limb6", "leadII", "leadI"]
CLS = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]
ML = {"xresnet1d": "ResNet-1D", "inception": "InceptionTime-lite", "hybrid": "CNN-Transformer", "lgbm": "LightGBM"}
SL = {"12lead": "12-lead", "limb6": "6 limb leads", "leadII": "Lead II", "leadI": "Lead I"}
CN = {"NORM": "Normal", "MI": "MI", "STTC": "ST/T", "CD": "CD", "HYP": "HYP", "AFIB": "AF", "macro": "Macro"}
WRAP = []


def sx(x, d=3):
    s = f"{x:.{d}f}"
    if s.replace("0", "").replace(".", "").replace("-", "") == "":
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def cell(e, lo, hi, d=3, pct=False):
    f = (lambda v: sx(100 * v, 1)) if pct else (lambda v: sx(v, d))
    return f"\\makecell[r]{{{f(e)}\\\\[-1pt]\\scriptsize[{f(lo)}, {f(hi)}]}}"


def dcell(e, lo, hi, p=None, d=3, pct=False):
    return cell(e, lo, hi, d, pct)


def esc(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("<", "$<$").replace(">", "$>$")


def write(name, lines, header=None, caption=None, spec=None, longtable=False):
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if header:
        ncol = sum(1 for ch in spec if ch.isalpha())
        wide = ncol >= 8
        size = r"\scriptsize" if wide else r"\footnotesize"
        colsep = "2pt" if wide else "3pt"
        if len(lines) > 40:  # long table: longtable, in landscape when wide
            body = ("\\begin{longtable}{" + spec + "}\n\\caption{" + caption + "}\\\\\n\\toprule\n" + header + " \\\\\n\\midrule\n"
                    "\\endfirsthead\n\\toprule\n" + header + " \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n"
                    "\\tbody{supp_tables/" + name + ".tex}\n\\end{longtable}\n")
            blk = size + "\n\\setlength{\\tabcolsep}{" + colsep + "}\n" + body
            if wide:
                blk = "\\begin{landscape}\n" + blk + "\\end{landscape}\n"
            WRAP.append("% ---- " + name + " (long table)\n{\n" + blk + "}\n")
        else:
            tab = ("\\begin{tabular}{" + spec + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
                   "\\tbody{supp_tables/" + name + ".tex}\n\\bottomrule\n\\end{tabular}")
            if wide:
                tab = "\\resizebox{\\textwidth}{!}{%\n" + tab + "}"
            WRAP.append("% ---- " + name + "\n\\begin{table}[h]\n\\centering\n\\caption{" + caption + "}\n" + size + "\n"
                        "\\setlength{\\tabcolsep}{" + colsep + "}\n" + tab + "\n\\end{table}\n")
    print("wrote", name, len(lines), "rows")


def rd(n):
    p = R1 / n
    return pd.read_csv(p) if p.exists() else None


def row_of(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


# ---------------------------------------------------------------- 1. AF versus flutter
d = rd("a1_af_flutter_counts.csv")
if d is not None:
    lines = [f"{r.split.capitalize()} & {r.n_ecgs:,} & {r.af_only} & {r.flutter_only} & {r.both} & {r.afib_output_positive} \\\\".replace(",", "{,}")
             for r in d.itertuples()]
    write("rev1_afl_counts", lines, "Fold & ECGs & AF only & Flutter only & Both & AF output positive",
          "ECGs with atrial fibrillation (AFIB) and atrial flutter (AFLT) statements. The AF output is positive when either statement is present (statement present, whatever its likelihood).",
          "lrrrrr")
p, dd = rd("a1_af_only_perf.csv"), rd("a1_af_only_diff.csv")
if p is not None:
    lines = []
    for m in MODELS:
        cells = []
        for metric in ("auroc", "sens", "spec"):
            a, b = row_of(p, model=m, setup="12lead", metric=metric), row_of(p, model=m, setup="leadI", metric=metric)
            df_ = row_of(dd, model=m, metric=metric)
            pct = metric != "auroc"
            cells += [cell(a.est, a.lo, a.hi, pct=pct), cell(b.est, b.lo, b.hi, pct=pct),
                      cell(df_.delta, df_.lo, df_.hi, pct=pct)]
        lines.append(f"{ML[m]} & " + " & ".join(cells) + " \\\\")
    write("rev1_afl_perf", lines, "Model & \\multicolumn{3}{c}{AUROC} & \\multicolumn{3}{c}{Sensitivity, \\%} & \\multicolumn{3}{c}{Specificity, \\%}",
          f"AF output on ECGs with an AF statement and no flutter statement ({int(p.n_pos.iloc[0])} test ECGs) against the {int(p.n_neg.iloc[0]):,} test ECGs with neither statement. Columns: 12 leads, lead I, lead I minus 12 leads. Sensitivity and specificity at the frozen 90\\%-specificity threshold. Mean over seeds, 95\\% patient-bootstrap interval.",
          "lrrrrrrrrr")

# ---------------------------------------------------------------- 2. MI
d = rd("a2_mi_statements.csv")
if d is not None:
    lines = [f"{r.code} & {esc(r.description)} & {r.subclass} & {r.kind} & {r.n_train:,} & {r.n_val} & {r.n_test} \\\\".replace(",", "{,}")
             for r in d.itertuples()]
    write("rev1_mi_statements", lines, "Code & SCP statement description & Subclass & Kind & Train & Val & Test",
          "Statements in the PTB-XL diagnostic class MI (scp\\_statements.csv), with the number of ECGs carrying each statement in the labelled training, validation and test folds. An ECG can carry several statements.",
          "llllrrr")
p, dd = rd("a2_mi_subgroup_perf.csv"), rd("a2_mi_subgroup_diff.csv")
if p is not None:
    GN = {"all": "All MI", "inj_any": "Any injury statement (INJ*)", "inf_any": "Any infarction statement",
          "inf_only": "Infarction, no INJ*", "anterior": "Anterior group (AMI, ASMI, ALMI)",
          "inferior": "Inferior group (IMI, ILMI, IPMI, IPLMI)", "lateral": "Lateral (LMI)"}
    from rev1_keys import slug
    p = p.assign(g=p.group.map(slug))
    dd = dd.assign(g=dd.group.map(slug))
    order = list(dict.fromkeys(p.g))

    def gname(g):
        if g in GN:
            return GN[g]
        if g.startswith("stmt_"):
            return "Statement " + g[5:]
        if g.startswith("stad"):
            return "Infarction stadium: " + g[4:].replace("_", " ").strip()
        return g

    for tag, models in (("resnet", ["xresnet1d"]), ("all", MODELS)):
        lines = []
        for m in models:
            for g in order:
                a = row_of(p, model=m, g=g, setup="12lead", metric="auroc")
                if a is None:
                    continue
                cells = []
                for metric in ("auroc", "sens"):
                    x, y = row_of(p, model=m, g=g, setup="12lead", metric=metric), row_of(p, model=m, g=g, setup="leadI", metric=metric)
                    df_ = row_of(dd, model=m, g=g, metric=metric)
                    pct = metric == "sens"
                    cells += [cell(x.est, x.lo, x.hi, pct=pct), cell(y.est, y.lo, y.hi, pct=pct), cell(df_.delta, df_.lo, df_.hi, pct=pct)]
                lab = (ML[m] if g == order[0] else "")
                lines.append(f"{lab} & {gname(g)} & {a.n_pos} & " + " & ".join(cells) + " \\\\")
            lines.append("\\addlinespace")
        write(f"rev1_mi_sub_{tag}", lines[:-1], "Model & Subgroup (positives) & n & \\multicolumn{3}{c}{AUROC} & \\multicolumn{3}{c}{Sensitivity, \\%}",
              f"Exploratory: MI output by MI subgroup. Positives are the ECGs of the subgroup; negatives are all {int(p.n_neg.iloc[0]):,} test ECGs without an MI statement. Subgroups overlap, and only subgroups with at least 20 test positives are shown. Columns: 12 leads, lead I, lead I minus 12 leads. Sensitivity at the frozen 90\\%-specificity threshold.",
              "llrrrrrrr")

# MI ECGs by PTB-XL infarction stadium, and the MI output within the stadium groups with at least 20 test ECGs
sc1, sc2 = rd("a2_mi_stadium_counts.csv"), rd("a2_mi_stadium2_counts.csv")
if sc1 is not None and sc2 is not None:
    def cnt(df, col, sp, v):
        q = df[(df.split == sp) & (df[col] == v)]
        return int(q.n.iloc[0]) if len(q) else 0
    lines = []
    for v in ["Stadium I", "Stadium I-II", "Stadium II", "Stadium II-III", "Stadium III", "unknown"]:
        a = [cnt(sc1, "stad1", sp, v) for sp in ("train", "val", "test")]
        b = [cnt(sc2, "stad2", sp, v) for sp in ("train", "val", "test")]
        lines.append(f"{v.replace('unknown', 'Unknown')} & " + " & ".join(str(x) for x in a + b) + " \\\\")
    tot1 = [int(sc1[sc1.split == sp].n.sum()) for sp in ("train", "val", "test")]
    lines.append("\\midrule")
    lines.append("All MI ECGs & " + " & ".join(str(x) for x in tot1) + " & \\multicolumn{3}{c}{--} \\\\")
    write("rev1_mi_stadium_counts", lines, "Stadium & \\multicolumn{3}{c}{\\texttt{infarction\\_stadium1}} & \\multicolumn{3}{c}{\\texttt{infarction\\_stadium2}} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7} & Train & Val & Test & Train & Val & Test",
          "ECGs with a statement in the PTB-XL diagnostic class MI, by the PTB-XL infarction stadium columns (labelled ECGs; training, validation and test folds). The stadium columns are set only for records with an MI-class statement. \\texttt{infarction\\_stadium2} is empty for most records, and MI ECGs without a second stadium are not counted in its columns. The MI label used for training and testing does not use these columns.",
          "lrrrrrr")
if p is not None:
    stg = [g for g in order if g.startswith("stad")]
    lines = []
    for m in MODELS:
        first = True
        for g in stg:
            a = row_of(p, model=m, g=g, setup="12lead", metric="auroc")
            if a is None:
                continue
            cells = []
            for metric in ("auroc", "sens"):
                x, y = row_of(p, model=m, g=g, setup="12lead", metric=metric), row_of(p, model=m, g=g, setup="leadI", metric=metric)
                df_ = row_of(dd, model=m, g=g, metric=metric)
                pct = metric == "sens"
                cells += [cell(x.est, x.lo, x.hi, pct=pct), cell(y.est, y.lo, y.hi, pct=pct), cell(df_.delta, df_.lo, df_.hi, pct=pct)]
            lines.append(f"{ML[m] if first else ''} & {gname(g)} & {a.n_pos} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\addlinespace")
    write("rev1_mi_stadium_perf", lines[:-1], "Model & Stadium (\\texttt{infarction\\_stadium1}) & n & \\multicolumn{3}{c}{AUROC} & \\multicolumn{3}{c}{Sensitivity, \\%}",
          f"Exploratory: MI output by PTB-XL infarction stadium (\\texttt{{infarction\\_stadium1}}). Positives are the MI ECGs with that stadium; negatives are all {int(p.n_neg.iloc[0]):,} test ECGs without an MI statement. Only stadia with at least 20 test positives are shown (Stadium I and Stadium II have fewer). Columns: 12 leads, lead I, lead I minus 12 leads. Sensitivity at the frozen 90\\%-specificity threshold. Mean over seeds, 95\\% patient-bootstrap interval.",
          "llrrrrrrr")

# ---------------------------------------------------------------- 3. calibration
c, cd = rd("a3_calibration.csv"), rd("a3_calibration_diff.csv")
if c is not None:
    MET = [("ece", "ECE", 4), ("brier", "Brier", 4), ("reliability", "Reliability", 4), ("resolution", "Resolution", 4),
           ("uncertainty", "Uncertainty", 4), ("cal_intercept", "Intercept", 3), ("cal_slope", "Slope", 3)]
    for tag, models in (("resnet", ["xresnet1d"]), ("all", MODELS)):
        lines = []
        for m in models:
            for cls_ in ["macro"] + CLS:
                if tag == "all" and cls_ != "macro":
                    continue
                for calib in ("uncal", "cal"):
                    cells = []
                    for k, _, dg in MET:
                        a, b = row_of(c, model=m, setup="12lead", calib=calib, cls=cls_, metric=k), row_of(c, model=m, setup="leadI", calib=calib, cls=cls_, metric=k)
                        cells.append(f"\\makecell[r]{{{sx(a.est, dg)}\\\\[-1pt]\\scriptsize{{{sx(b.est, dg)}}}}}")
                    lab = ML[m] if (cls_ == ("macro") and calib == "uncal") else ""
                    lines.append(f"{lab} & {CN[cls_]} & {'before' if calib == 'uncal' else 'after'} & " + " & ".join(cells) + " \\\\")
            lines.append("\\addlinespace")
        write(f"rev1_cal_{tag}_est", lines[:-1], "Model & Output & Scaling & " + " & ".join(n for _, n, _ in MET),
              "Calibration on the test fold before and after temperature scaling: ECE (15 bins), Brier score, its Murphy decomposition (reliability, resolution, uncertainty; same 15 bins) and the logistic recalibration intercept and slope. Each cell shows the 12-lead value above the lead I value (mean over seeds; macro = mean over the six outputs). The Brier score equals reliability minus resolution plus uncertainty plus a within-bin term that the 15-bin decomposition leaves out (see the analysis report).",
              "lllrrrrrrr")
        lines = []
        for m in models:
            for cls_ in ["macro"] + CLS:
                if tag == "all" and cls_ != "macro":
                    continue
                for calib in ("uncal", "cal"):
                    cells = []
                    for k, _, dg in MET:
                        r = row_of(cd, model=m, calib=calib, cls=cls_, metric=k)
                        cells.append(cell(r.delta, r.lo, r.hi, d=dg))
                    lab = ML[m] if (cls_ == "macro" and calib == "uncal") else ""
                    lines.append(f"{lab} & {CN[cls_]} & {'before' if calib == 'uncal' else 'after'} & " + " & ".join(cells) + " \\\\")
            lines.append("\\addlinespace")
        write(f"rev1_cal_{tag}_diff", lines[:-1], "Model & Output & Scaling & " + " & ".join(n for _, n, _ in MET),
              "Paired difference in calibration, lead I minus 12 leads (mean over seeds, 95\\% patient-bootstrap interval).",
              "lllrrrrrrr")

# ---------------------------------------------------------------- 4. operating points
o = rd("a4_operating_points.csv")
if o is not None:
    lines = []
    for m in MODELS:
        for s in SETUPS:
            for cls_ in CLS:
                r = row_of(o, model=m, setup=s, cls=cls_)
                if r is None:
                    continue
                pp = (f"{cell(r.ppv, r.ppv_lo, r.ppv_hi, pct=True)} & {cell(r.npv, r.npv_lo, r.npv_hi, pct=True)}"
                      if cls_ in ("MI", "AFIB") else "-- & --")
                lines.append(f"{ML[m] if (s == 'mixed' or (s == SETUPS[0] and cls_ == 'NORM')) else ''} & "
                             f"{SL[s] if cls_ == 'NORM' else ''} & {CN[cls_]} & {100 * r.test_prevalence:.1f} & {sx(r.thr_prob_uncal, 3)} & "
                             f"{sx(100 * r.val_spec, 1)} & {cell(r.sens, r.sens_lo, r.sens_hi, pct=True)} & "
                             f"{cell(r.spec, r.spec_lo, r.spec_hi, pct=True)} & {pp} \\\\")
        lines.append("\\addlinespace")
    write("rev1_operating", lines[:-1], "Model & Leads & Output & Prev. \\% & Threshold & Val. spec. \\% & Test sens. \\% & Test spec. \\% & PPV \\% & NPV \\%",
          "Operating points at the frozen threshold (90\\% specificity on the validation fold). Threshold: probability before temperature scaling, mean over seeds. PPV and NPV at the test-fold prevalence are shown for MI and AF. Mean over seeds with 95\\% patient-bootstrap intervals.",
          "lllrrrrrrr")

# ---------------------------------------------------------------- 5. subgroups
s5, d5 = rd("a5_subgroup_operating.csv"), rd("a5_subgroup_operating_diff.csv")
if s5 is not None:
    GL = {"all": "All", "sex=male": "Men", "sex=female": "Women", "age=<40": "Age $<$40", "age=40-59": "Age 40--59",
          "age=60-79": "Age 60--79", "age=80+": "Age $\\geq$80"}
    for tag, models in (("resnet", ["xresnet1d"]), ("all", MODELS)):
        lines = []
        for m in models:
            for cls_ in ("MI", "AFIB"):
                for g in GL:
                    cells, npos = [], None
                    for metric in ("sens", "spec"):
                        x, y = row_of(s5, model=m, cls=cls_, group=g, setup="12lead", metric=metric), row_of(s5, model=m, cls=cls_, group=g, setup="leadI", metric=metric)
                        df_ = row_of(d5, model=m, cls=cls_, group=g, metric=metric)
                        if x is None or y is None:
                            cells += ["--", "--", "--"]
                            continue
                        cells += [cell(x.est, x.lo, x.hi, pct=True), cell(y.est, y.lo, y.hi, pct=True), cell(df_.delta, df_.lo, df_.hi, pct=True)]
                    a = row_of(s5, model=m, cls=cls_, group=g, metric="spec", setup="12lead")
                    if a is None:
                        continue
                    lines.append(f"{ML[m] if (cls_ == 'MI' and g == 'all') else ''} & {CN[cls_] if g == 'all' else ''} & {GL[g]} & {a.n_pos} / {a.n_neg} & " + " & ".join(cells) + " \\\\")
                lines.append("\\addlinespace")
        write(f"rev1_sg_{tag}", lines[:-1], "Model & Output & Subgroup & Pos. / neg. & \\multicolumn{3}{c}{Sensitivity, \\%} & \\multicolumn{3}{c}{Specificity, \\%}",
              "Sensitivity and specificity at the frozen 90\\%-specificity threshold by sex and age band. Columns: 12 leads, lead I, lead I minus 12 leads (mean over seeds, 95\\% patient-bootstrap interval). Sensitivity is not shown for subgroups with fewer than 10 positive test ECGs.",
              "lllrrrrrrr")

# ---------------------------------------------------------------- 6. external
e = rd("a6_external_operating.csv")
if e is not None:
    LN = {"AFIB": "AF", "NORM": "Normal", "CD": "CD", "STTC": "ST/T", "HYP": "HYP", "AFIB_AFL": "AF or flutter",
          "AFIB_exclAFL": "AF (flutter-only removed)", "AFL": "Flutter"}
    lines = []
    for dset, dn in (("georgia", "Georgia"), ("chapman", "Chapman--Shaoxing")):
        for lab in LN:
            sub = e[(e.dataset == dset) & (e.label == lab)]
            if not len(sub):
                continue
            for m in MODELS:
                for s in SETUPS:
                    r = row_of(sub, model=m, setup=s)
                    if r is None:
                        continue
                    lines.append(f"{dn if (lab == 'AFIB' and m == MODELS[0] and s == SETUPS[0]) else ''} & {LN[lab] if (m == MODELS[0] and s == SETUPS[0]) else ''} & "
                                 f"{ML[m] if s == '12lead' else ''} & {SL[s]} & {r.n_pos:,} / {r.n:,} & "
                                 f"{cell(r.auroc_ens, r.auroc_ens_lo, r.auroc_ens_hi)} & {sx(r.auroc_seedmin)}--{sx(r.auroc_seedmax)} & "
                                 f"{cell(r.sens, r.sens_lo, r.sens_hi, pct=True)} & {cell(r.spec, r.spec_lo, r.spec_hi, pct=True)} \\\\".replace(",", "{,}"))
            lines.append("\\addlinespace")
    write("rev1_external", lines[:-1], "Dataset & Label & Model & Leads & Pos. / n & AUROC, seed-averaged logits & Seed range & Sens. \\% & Spec. \\%",
          "External check at the frozen PTB-XL thresholds. AUROC is for the logits averaged over seeds, with a 95\\% record-level bootstrap interval (no patient identifiers are available); the next column is the range of the single-seed AUROCs, as in the main text. Sensitivity and specificity use each seed's own PTB-XL threshold; cells are means over seeds with record-level bootstrap intervals.",
          "lllllrrrr")

# ---------------------------------------------------------------- 7. features
f = rd("a7_feature_missing.csv")
if f is not None:
    f = f[f.split == "all labelled"]
    G = list(dict.fromkeys(f.group))
    lines = []
    for s in SETUPS:
        cells = []
        for g in G:
            r = row_of(f, setup=s, group=g)
            cells.append(f"{100 * r.cell_missing_rate:.1f} / {100 * r.ecg_any_missing:.1f}")
        lines.append(f"{SL[s]} & " + " & ".join(cells) + " \\\\")
    write("rev1_feat_missing", lines, "Leads & " + " & ".join(esc(g) for g in G),
          f"Missing values among the hand-crafted features used by LightGBM, all {NLAB:,} labelled PTB-XL ECGs. Each cell gives the share of missing feature values / the share of ECGs with at least one missing value in the group, in \\%. Missing values were passed to LightGBM unchanged.",
          "l" + "r" * len(G))

(OUT / "rev1_wrappers.tex").write_text("\n".join(WRAP), encoding="utf-8")
print("wrote rev1_wrappers.tex")
