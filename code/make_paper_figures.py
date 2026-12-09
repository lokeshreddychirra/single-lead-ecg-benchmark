"""Paper figures built from the summary tables in results/ (run aggregate.py and make_numbers.py first).

  python make_paper_figures.py

fig1_design         study design
fig3_differences    lead I minus 12-lead AUROC per class (all models) and sensitivity at a fixed 90% specificity
fig5_subgroups      lead I minus 12-lead AUROC by sex and age band (classes with >= 10 positives per subgroup)
fig6_external       AF and normal-ECG AUROC on PTB-XL test, Georgia and Chapman-Shaoxing
"""
import json

import numpy as np
import pandas as pd

import aggregate as A
import config as C

RES, FIG = C.RESULTS_DIR, C.FIGURES_DIR
plt = A._style()
from matplotlib.patches import FancyBboxPatch  # noqa: E402

MODELS = ["xresnet1d", "inception", "hybrid", "lgbm"]
ML = C.MODEL_LABELS
MCOL = {"xresnet1d": "#0072B2", "inception": "#009E73", "hybrid": "#CC79A7", "lgbm": "#E69F00"}
MMARK = {"xresnet1d": "o", "inception": "s", "hybrid": "D", "lgbm": "^"}
SCOL = {"12lead": "#0072B2", "limb6": "#009E73", "leadII": "#CC79A7", "leadI": "#D55E00"}
CLS_NAME = {"macro": "Macro mean", "NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change",
            "CD": "Conduction disturbance", "HYP": "Hypertrophy", "AFIB": "AF or flutter"}
MIN_POS = 10

sm = pd.read_csv(RES / "summary_metrics.csv")
pdf = pd.read_csv(RES / "summary_paired_differences.csv")
gs = json.load(open(RES / "12lead__xresnet1d__seed0" / "metrics.json"))["group_sizes"]
ds = json.load(open(RES / "data_summary.json"))


def diff(model, cls, group="all", metric="auroc", comp="leadI"):
    r = pdf[(pdf.model == model) & (pdf.reference == "12lead") & (pdf.comparator == comp) & (pdf.metric == metric)
            & (pdf.cls == cls) & (pdf.group == group) & (pdf.calib == "uncal")]
    return r.iloc[0] if len(r) else None


def met(model, setup, metric, cls, group="all", calib="uncal"):
    r = sm[(sm.model == model) & (sm.setup == setup) & (sm.metric == metric) & (sm.cls == cls) & (sm.group == group)
           & (sm.calib == calib)]
    return r.iloc[0] if len(r) else None


def enough(group, cls):
    if group == "all":
        return True
    if cls == "macro":
        return all(gs[group]["n_pos"][c] >= MIN_POS for c in C.CLASSES)
    return gs[group]["n_pos"][cls] >= MIN_POS


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------ Figure 1: study design
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 100), ax.set_ylim(0, 56), ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#555555",
                                    lw=0.7))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=7.2, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=5.9, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#444444"))

    tr, va, te = (ds["splits"][k] for k in ("train", "val", "test"))
    box(1, 22, 21, 32, "PTB-XL v1.0.3",
        f"{ds['n_records']:,} ECGs, 10 s, 100 Hz\n{ds['n_patients']:,} patients\n\n6 labels: normal, MI,\n"
        "ST/T change, conduction,\nhypertrophy, AF\n\nOfficial patient-wise folds\n"
        f"train 1-8: {tr['n_ecgs']:,} ECGs\nvalidation 9: {va['n_ecgs']:,}\ntest 10: {te['n_ecgs']:,}", "#EAF2FB")
    box(26, 22, 21, 32, "Lead set-ups",
        "12-lead (hospital)\n6 limb leads (handheld\n6-lead device)\nLead II (patch monitor)\nLead I (hospital ECG;\nthe smartwatch lead)\n\n"
        "Same ECGs, labels\nand splits; only the\ninput leads change", "#FDF0E6")
    box(51, 22, 21, 32, "Model families",
        "ResNet-1D (5 seeds)\nInceptionTime-lite (3 seeds)\nCNN-Transformer (3 seeds)\nLightGBM on hand-\n"
        "crafted features (5 seeds)\n\nTemperature scaling\nfitted on fold 9", "#EAF6EF")
    box(76, 22, 23, 32, "Evaluation on fold 10",
        "Discrimination: AUROC, AUPRC\nSensitivity at 90% specificity\n(threshold set on fold 9)\n\n"
        "Calibration: ECE, Brier\n\nSubgroups: sex, 4 age bands\n\nPaired patient bootstrap\n(1,000 resamples), DeLong",
        "#F4EEF8")
    for x0 in (22.8, 47.8, 72.8):
        arrow(x0, 38, x0 + 2.4, 38)
    box(26, 2, 46, 15, "External check (no refitting)",
        "Challenge 2021: Georgia (USA), Chapman-Shaoxing (China)\nAF (primary) and normal ECG; PTB-XL thresholds\n"
        "and temperatures. Post hoc: Challenge 2017\nhandheld lead I (AF); PTB Diagnostic (MI, case-control)",
        "#F3F3F3")
    box(76, 2, 23, 15, "Attribution",
        "Integrated gradients on\nlead I (AF, MI), with\ncascading parameter\nrandomisation", "#F3F3F3")
    arrow(61.5, 21.4, 50, 17.6)
    arrow(87.5, 21.4, 87.5, 17.6)
    A.savefig(fig, "fig1_design", FIG)


# ------------------------------------------------------------------ Figure 3: differences and operating point
def fig3():
    fig = plt.figure(figsize=(7.2, 3.4))
    gsp = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.42)
    ax = fig.add_subplot(gsp[0])
    order = ["macro", "AFIB", "STTC", "NORM", "HYP", "CD", "MI"]
    for mi, m in enumerate(MODELS):
        for ci, c in enumerate(order):
            r = diff(m, c)
            y = ci + (mi - 1.5) * 0.17
            ax.errorbar(r.delta, y, xerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt=MMARK[m], ms=3.6,
                        color=MCOL[m], ecolor=MCOL[m], elinewidth=0.9, capsize=1.5, label=ML[m] if ci == 0 else None)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CLS_NAME[c] for c in order])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC difference, lead I minus 12-lead (95% CI)")
    ax.set_xlim(-0.165, 0.07)
    ax.legend(loc="lower right", frameon=True, fontsize=6.2, handletextpad=0.3)
    ax.grid(axis="y", alpha=0)
    panel(ax, "a", -0.42)

    ax = fig.add_subplot(gsp[1])
    setups = ["12lead", "limb6", "leadII", "leadI"]
    w = 0.19
    for si, s in enumerate(setups):
        for ci, c in enumerate(["AFIB", "MI"]):
            r = met("xresnet1d", s, "sens_v90", c)
            x = ci + (si - 1.5) * w
            ax.bar(x, 100 * r["mean"], w * 0.92, color=SCOL[s], label=C.SETUP_LABELS[s] if ci == 0 else None)
            ax.errorbar(x, 100 * r["mean"], yerr=[[100 * (r["mean"] - r.ci_lo)], [100 * (r.ci_hi - r["mean"])]],
                        color="#222222", elinewidth=0.8, capsize=1.5, fmt="none")
            ax.text(x, 100 * r.ci_hi + 1.5, f"{100 * r['mean']:.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["AF or flutter", "Myocardial infarction"])
    ax.set_ylim(0, 138)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Cases detected per 100 (sensitivity, %)")
    ax.set_title("ResNet-1D at 90% specificity\n(threshold fixed on validation fold)", fontsize=7.5)
    ax.legend(loc="upper center", fontsize=6.0, frameon=False, ncol=2, columnspacing=0.8, handlelength=1.2)
    ax.grid(axis="x", alpha=0)
    panel(ax, "b", -0.2)
    A.savefig(fig, "fig3_differences", FIG)


# ------------------------------------------------------------------ Figure 5: subgroups
def fig5():
    groups = ["sex=female", "sex=male", "age=<40", "age=40-59", "age=60-79", "age=80+"]
    glab = ["Female", "Male", "<40", "40-59", "60-79", "≥80"]
    classes = ["macro", "MI", "AFIB", "HYP"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=False)
    for k, (ax, c) in enumerate(zip(axs.ravel(), classes)):
        for mi, m in enumerate(MODELS):
            for gi, g in enumerate(groups):
                x = gi + (gi >= 2) * 0.6 + (mi - 1.5) * 0.15
                if not enough(g, c):
                    if mi == 0:
                        ax.text(gi + (gi >= 2) * 0.6, 0.5, "fewer than\n10 cases", ha="center", va="center", fontsize=5.5,
                                color="#777777", transform=ax.get_xaxis_transform())
                    continue
                r = diff(m, c, g)
                ax.errorbar(x, r.delta, yerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt=MMARK[m], ms=2.8,
                            color=MCOL[m], elinewidth=0.7, capsize=1.0, label=ML[m] if (gi == 0 and k == 0) else None)
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set_xticks([i + (i >= 2) * 0.6 for i in range(len(groups))])
        ax.set_xticklabels(glab, fontsize=6.8)
        ax.set_title(CLS_NAME[c], fontsize=8)
        ax.grid(axis="x", alpha=0)
        panel(ax, "abcd"[k], -0.16)
    for a in axs[:, 0]:
        a.set_ylabel("AUROC difference,\nlead I minus 12-lead")
    fig.legend(loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    A.savefig(fig, "fig5_subgroups", FIG)


# ------------------------------------------------------------------ Figure 6: external check
def fig6():
    ext = pd.read_csv(RES / "external" / "summary.csv").drop_duplicates(["run", "dataset", "label", "group"],
                                                                        keep="last")
    ext = ext[ext.group == "all"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
    sets = [("ptbxl", "PTB-XL test"), ("georgia", "Georgia"), ("chapman", "Chapman-Shaoxing")]
    for k, (ax, lab) in enumerate(zip(axs, ["AFIB", "NORM"])):
        for mi, m in enumerate(MODELS):
            for si, s in enumerate(["12lead", "leadI"]):
                xs, ys, los, his = [], [], [], []
                for di, (dk, _) in enumerate(sets):
                    if dk == "ptbxl":
                        r = met(m, s, "auroc", lab)
                        v, lo, hi = r["mean"], r.ci_lo, r.ci_hi
                    else:
                        g = ext[(ext.model == m) & (ext.setup == s) & (ext.dataset == dk) & (ext.label == lab)]
                        if not len(g):
                            continue
                        v, lo, hi = g.auroc.mean(), g.auroc.min(), g.auroc.max()
                    xs.append(di + (mi - 1.5) * 0.17 + (si - 0.5) * 0.07)
                    ys.append(v), los.append(v - lo), his.append(hi - v)
                ax.errorbar(xs, ys, yerr=[los, his], fmt=MMARK[m], ms=3.2, mfc=MCOL[m] if s == "12lead" else "white",
                            color=MCOL[m], elinewidth=0.7, capsize=1.0, ls="none",
                            label=f"{ML[m]}, {'12-lead' if s == '12lead' else 'lead I'}" if k == 0 else None)
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([n for _, n in sets])
        ax.set_ylabel("AUROC")
        ax.set_title("Atrial fibrillation (AF codes)" if lab == "AFIB" else (CLS_NAME[lab] if lab != "NORM" else "Normal ECG"), fontsize=8)
        ax.grid(axis="x", alpha=0)
        panel(ax, "ab"[k], -0.16)
    fig.legend(loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    A.savefig(fig, "fig6_external", FIG)


if __name__ == "__main__":
    fig1(), fig3(), fig5()
    if (RES / "external" / "summary.csv").exists():
        fig6()
    print("figures written to", FIG)
