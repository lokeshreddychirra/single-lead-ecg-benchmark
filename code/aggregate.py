"""Aggregate all finished runs into summary CSVs and figures.

  python aggregate.py            (reads results/, writes results/summary_*.csv and figures/)

Inputs per run: metrics.json, boot.npz (point estimates + 1000 patient-level bootstrap draws,
identical resamples for every run), preds_test.npz.
For every (model, setup) the seeds are combined as follows:
  * point estimate = mean over seeds, SD = SD over seeds (ddof=1);
  * 95% CI = percentile interval of the seed-averaged bootstrap draws (patient resampling).
Paired differences (comparator - 12-lead) reuse the same resamples, so they are paired by patient.
"""
import argparse
import json
import re
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import evaluate as E

warnings.filterwarnings("ignore", category=RuntimeWarning)

NAME_IDX = {n: i for i, n in enumerate(E.NAMES)}
SEX_G = ["sex=male", "sex=female"]
AGE_G = [f"age={b}" for b in C.AGE_BANDS]
GAP_NAMES = [f"gap_{a}|{c}|{m}|{k}" for a in ("sex", "age") for c in E.CALIBS for m in E.METRICS for k in E.CLS_ALL]
ALL_NAMES = E.NAMES + GAP_NAMES


def add_gaps(v):
    """v [..., K] -> [..., K + n_gap]; gap = max - min over subgroups of an attribute."""
    out = []
    for a, groups in (("sex", SEX_G), ("age", AGE_G)):
        for c in E.CALIBS:
            for m in E.METRICS:
                for k in E.CLS_ALL:
                    idx = [NAME_IDX[f"{g}|{c}|{m}|{k}"] for g in groups]
                    sub = v[..., idx]
                    out.append(np.nanmax(sub, -1) - np.nanmin(sub, -1))
    return np.concatenate([v, np.stack(out, -1)], -1)


def discover(results_dir):
    runs = {}
    for d in sorted(Path(results_dir).glob("*__*__seed*")):
        m = re.match(r"(.+)__(.+)__seed(\d+)$", d.name)
        if m and (d / "metrics.json").exists() and (d / "boot.npz").exists():
            runs.setdefault((m.group(2), m.group(1)), {})[int(m.group(3))] = d
    return runs


def load_group(dirs):
    pts, drs, hashes, infos = [], [], set(), []
    for s in sorted(dirs):
        draws, point, names, h = E.load_boot(dirs[s])
        assert names == E.NAMES
        hashes.add(h)
        pts.append(add_gaps(point))
        drs.append(add_gaps(draws.astype(np.float64)))
        infos.append(json.load(open(dirs[s] / "metrics.json"))["info"])
    assert len(hashes) == 1, "test sets differ between seeds"
    pts, drs = np.array(pts), np.array(drs)
    dm = drs.mean(0)  # seed-averaged bootstrap draws [B, K]
    lo, hi = np.nanpercentile(dm, [2.5, 97.5], axis=0)
    return dict(seeds=sorted(dirs), points=pts, mean=pts.mean(0),
                sd=pts.std(0, ddof=1) if len(pts) > 1 else np.full(pts.shape[1], np.nan),
                lo=lo, hi=hi, draws=dm, infos=infos, ehash=hashes.pop())


def write_summary(G, out):
    rows = []
    for (model, setup), g in G.items():
        for i, nm in enumerate(ALL_NAMES):
            grp, calib, metric, cls = nm.split("|")
            rows.append((model, setup, grp, calib, metric, cls, len(g["seeds"]), g["mean"][i], g["sd"][i],
                         g["lo"][i], g["hi"][i]))
    df = pd.DataFrame(rows, columns=["model", "setup", "group", "calib", "metric", "cls", "n_seeds", "mean", "sd",
                                     "ci_lo", "ci_hi"])
    df.to_csv(out / "summary_metrics.csv", index=False, float_format="%.5f")
    return df


def fmt(m, sd, lo, hi, d=3):
    return f"{m:.{d}f} ± {sd:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(sd) else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def write_headline(df, out):
    """Wide, human-readable table: mean ± SD over seeds [95% patient-bootstrap CI]."""
    keep = [("all", "uncal", "auroc"), ("all", "uncal", "auprc"), ("all", "uncal", "f1"), ("all", "uncal", "ece"),
            ("all", "cal", "ece"), ("all", "uncal", "brier"), ("all", "cal", "brier"), ("all", "uncal", "sens90")]
    sub = df[[tuple(x) in set(keep) for x in zip(df.group, df.calib, df.metric)]].copy()
    sub["val"] = [fmt(*r) for r in zip(sub["mean"], sub["sd"], sub.ci_lo, sub.ci_hi)]
    sub["col"] = sub.metric + "_" + sub.calib + "|" + sub.cls
    wide = sub.pivot_table(index=["model", "setup"], columns="col", values="val", aggfunc="first")
    wide.to_csv(out / "summary_headline.csv")


def paired_table(G, out):
    pairs = [("12lead", "limb6"), ("12lead", "leadI"), ("12lead", "leadII"), ("limb6", "leadI"), ("leadII", "leadI")]
    rows = []
    for model in sorted({m for m, _ in G}):
        for ref, comp in pairs:
            if (model, ref) not in G or (model, comp) not in G:
                continue
            a, b = G[(model, ref)], G[(model, comp)]
            d = b["draws"] - a["draws"]  # comparator - reference, paired resamples
            est = b["mean"] - a["mean"]
            lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
            nb = d.shape[0]
            le = np.sum(d <= 0, 0)
            ge = np.sum(d >= 0, 0)
            p = np.minimum(1.0, 2 * (np.minimum(le, ge) + 1) / (nb + 1))
            for i, nm in enumerate(ALL_NAMES):
                if not np.isfinite(est[i]):
                    continue
                grp, calib, metric, cls = nm.split("|")
                rows.append((model, ref, comp, grp, calib, metric, cls, len(a["seeds"]), len(b["seeds"]),
                             est[i], lo[i], hi[i], p[i]))
    df = pd.DataFrame(rows, columns=["model", "reference", "comparator", "group", "calib", "metric", "cls",
                                     "n_seeds_ref", "n_seeds_comp", "delta", "ci_lo", "ci_hi", "p_boot"])
    df.to_csv(out / "summary_paired_differences.csv", index=False, float_format="%.5f")
    return df


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def delong_table(runs, out):
    rows = []
    for model in sorted({m for m, _ in runs}):
        if (model, "12lead") not in runs:
            continue
        ref_runs = runs[(model, "12lead")]
        for comp in ("limb6", "leadI", "leadII"):
            if (model, comp) not in runs:
                continue
            cr = runs[(model, comp)]
            seeds = sorted(set(ref_runs) & set(cr))
            P = {s: (E.load_preds(ref_runs[s], "test"), E.load_preds(cr[s], "test")) for s in seeds}
            y = P[seeds[0]][0]["y"]
            for s in seeds:
                assert np.array_equal(P[s][0]["ecg_id"], P[s][1]["ecg_id"])
            ens = [np.mean([P[s][i]["logits"].astype(np.float64) for s in seeds], 0) for i in (0, 1)]
            ens_rows = []
            for j, c in enumerate(C.CLASSES):
                r = E.delong_test(y[:, j], ens[0][:, j], ens[1][:, j])
                ens_rows.append(("ensemble", c, r))
                for s in seeds:
                    ens_rows.append((f"seed{s}", c, E.delong_test(y[:, j], P[s][0]["logits"][:, j].astype(np.float64),
                                                                  P[s][1]["logits"][:, j].astype(np.float64))))
            pe = [r["p"] for k, c, r in ens_rows if k == "ensemble"]
            ph = dict(zip(C.CLASSES, holm(pe)))
            for k, c, r in ens_rows:
                rows.append((model, "12lead", comp, k, c, len(seeds), r["auc1"], r["auc2"], r["diff"], r["ci_lo"],
                             r["ci_hi"], r["z"], r["p"], ph[c] if k == "ensemble" else np.nan))
    df = pd.DataFrame(rows, columns=["model", "reference", "comparator", "kind", "cls", "n_seeds", "auc_ref",
                                     "auc_comp", "diff_ref_minus_comp", "ci_lo", "ci_hi", "z", "p",
                                     "p_holm_6classes"])
    df.to_csv(out / "summary_delong.csv", index=False, float_format="%.6g")
    return df


def cost_table(G, out):
    rows = []
    for (model, setup), g in G.items():
        f = lambda k: float(np.mean([i.get(k, np.nan) for i in g["infos"]]))
        rows.append((model, setup, len(g["seeds"]), f("n_params"), f("mean_epoch_time_s"), f("train_time_s"),
                     f("epochs_run"), f("best_epoch"), f("latency_ms_1thread")))
    pd.DataFrame(rows, columns=["model", "setup", "n_seeds", "n_params_or_trees", "mean_epoch_time_s",
                                "train_time_s", "epochs_run", "best_epoch", "latency_ms_1thread"]).to_csv(
        out / "summary_cost.csv", index=False, float_format="%.4f")


# ------------------------------------------------------------------ figures
PAL = {"12lead": "#0072B2", "limb6": "#009E73", "leadI": "#D55E00", "leadII": "#CC79A7"}  # Okabe-Ito
MARK = {"12lead": "o", "limb6": "s", "leadI": "^", "leadII": "D"}
LSTY = {"12lead": "-", "limb6": "--", "leadI": ":", "leadII": "-."}
HATCH = {"12lead": "", "limb6": "//", "leadI": "..", "leadII": "xx"}


def _style():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 300,
                         "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
    return plt


def savefig(fig, name, figdir):
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(figdir / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _g(G, model, setup, name):
    g = G[(model, setup)]
    i = NAME_IDX[name] if name in NAME_IDX else ALL_NAMES.index(name)
    return g["mean"][i], g["lo"][i], g["hi"][i]


def wilson_interval(p, n, z=1.959964):
    """Wilson 95% interval for an observed proportion p from n trials (n may be non-integer: ECGs per seed)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        den = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def fig_reliability(runs, G, figdir, model, comp="leadI", wilson=False):
    """wilson=True adds a per-bin Wilson 95% interval for the observed frequency (n = ECGs per seed in the bin, because
    the seeds score the same ECGs and are not independent samples) and saves the figure as ..._wilson."""
    plt = _style()
    setups = [s for s in ("12lead", comp) if (model, s) in runs]
    if len(setups) < 2:
        return

    def pooled(setup, j):
        yy, pu, pc = [], [], []
        for s, d in runs[(model, setup)].items():
            y = E.load_preds(d, "test")["y"][:, j]
            u, c = E.calibrated_probs(d)
            yy.append(y)
            pu.append(u[:, j])
            pc.append(c[:, j])
        return np.concatenate(yy), np.concatenate(pu), np.concatenate(pc)

    def draw(ax, axh, j, calib):
        for s in setups:
            y, pu, pc = pooled(s, j)
            conf, acc, cnt = E.reliability(y, pu if calib == "uncal" else pc)
            ok = cnt >= 10 * len(runs[(model, s)])  # >= 10 ECGs per seed on average
            ax.plot(conf[ok], acc[ok], LSTY[s], color=PAL[s], marker=MARK[s], ms=3.5, lw=1.1,
                    label=C.SETUP_LABELS[s])
            if wilson:
                lo, hi = wilson_interval(acc[ok], cnt[ok] / len(runs[(model, s)]))
                ax.errorbar(conf[ok], acc[ok], yerr=[np.clip(acc[ok] - lo, 0, None), np.clip(hi - acc[ok], 0, None)], fmt="none", ecolor=PAL[s],
                            elinewidth=0.7, capsize=1.5, alpha=0.8)
            axh.step(np.linspace(0, 1, 16)[:-1], cnt / len(runs[(model, s)]), where="post", color=PAL[s],
                     ls=LSTY[s], lw=1)
        ax.plot([0, 1], [0, 1], color="0.4", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        txt = "\n".join(f"ECE {C.SETUP_LABELS[s]}: {_g(G, model, s, f'all|{calib}|ece|{C.CLASSES[j]}')[0]:.3f}"
                        for s in setups)
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", fontsize=6.5)
        axh.set_yscale("log")
        axh.set_xlim(0, 1)
        axh.set_xlabel("predicted probability" if calib == "cal" else "")

    for tag, cols in (("main", ["AFIB", "MI"]), ("all_classes", C.CLASSES)):
        nc = len(cols)
        fig = plt.figure(figsize=(3.1 * nc if tag != "main" else 3.4 * nc, 6.4 if tag == "main" else 5.6))
        gs = fig.add_gridspec(4, nc, height_ratios=[3, 0.9, 3, 0.9], hspace=0.55, wspace=0.28)
        for ci, cname in enumerate(cols):
            j = C.CLASSES.index(cname)
            for ri, calib in enumerate(("uncal", "cal")):
                ax = fig.add_subplot(gs[2 * ri, ci])
                axh = fig.add_subplot(gs[2 * ri + 1, ci], sharex=ax)
                draw(ax, axh, j, calib)
                ax.set_title({"AFIB": "AF/AFL"}.get(cname, cname) + " - " + ("before" if calib == "uncal" else "after") + " temperature scaling")
                if ci == 0:
                    ax.set_ylabel("observed frequency")
                    axh.set_ylabel("ECGs/seed")
                plt.setp(ax.get_xticklabels(), visible=False)
                if ri == 0 and ci == 0:
                    ax.legend(loc="lower right")
        savefig(fig, f"fig_reliability_{tag}_{model}" + ("_wilson" if wilson else ""), figdir)


def fig_auroc_by_setup(G, figdir, model="xresnet1d"):
    plt = _style()
    setups = [s for s in C.SETUPS if (model, s) in G]
    if not setups:
        return
    fig, axs = plt.subplots(2, 4, figsize=(9.2, 4.6))
    for ax, k in zip(axs.ravel(), C.CLASSES + ["macro"]):
        for i, s in enumerate(setups):
            m, lo, hi = _g(G, model, s, f"all|uncal|auroc|{k}")
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt=MARK[s], color=PAL[s], capsize=3, ms=5, lw=1.2)
        ax.set_xticks(range(len(setups)))
        ax.set_xticklabels([C.SETUP_LABELS[s].replace(" (", "\n(").replace("6 limb leads", "6 limb\nleads") for s in setups], fontsize=6)
        ax.set_title({"NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change", "CD": "Conduction disturbance", "HYP": "Hypertrophy", "AFIB": "AF or flutter"}.get(k, "Macro mean (6 outputs)"))
        ax.set_xlim(-0.6, len(setups) - 0.4)
    axs.ravel()[-1].axis("off")
    axs[0, 0].set_ylabel("AUROC")
    axs[1, 0].set_ylabel("AUROC")
    fig.tight_layout()
    savefig(fig, f"fig_auroc_by_setup_{model}", figdir)


def fig_auroc_by_model(G, figdir):
    plt = _style()
    models = [m for m in C.MODELS if any((m, s) in G for s in ("12lead", "leadI"))]
    if len(models) < 2:
        return
    fig, axs = plt.subplots(2, 4, figsize=(9.2, 4.6))
    for ax, k in zip(axs.ravel(), C.CLASSES + ["macro"]):
        for mi, mdl in enumerate(models):
            for si, s in enumerate(("12lead", "leadI")):
                if (mdl, s) not in G:
                    continue
                m, lo, hi = _g(G, mdl, s, f"all|uncal|auroc|{k}")
                x = mi + (si - 0.5) * 0.3
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=MARK[s], color=PAL[s], capsize=2.5, ms=5, lw=1.1,
                            label=C.SETUP_LABELS[s] if mi == 0 else None)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([C.MODEL_LABELS[m].replace(" ", "\n", 1) for m in models], fontsize=6)
        ax.set_title({"NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change", "CD": "Conduction disturbance", "HYP": "Hypertrophy", "AFIB": "AF or flutter"}.get(k, "Macro mean (6 outputs)"))
    axs[0, 0].legend(loc="lower left")
    axs[0, 0].set_ylabel("AUROC")
    axs[1, 0].set_ylabel("AUROC")
    fig.tight_layout()
    savefig(fig, "fig_auroc_by_model_12lead_vs_leadI", figdir)


def fig_subgroups(G, figdir, model="xresnet1d"):
    plt = _style()
    setups = [s for s in C.SETUPS if (model, s) in G]
    if not setups:
        return
    subs = SEX_G + AGE_G
    labels = ["male", "female"] + C.AGE_BANDS
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 3.1))
    for ax, k in zip(axs, ["macro", "MI", "AFIB"]):
        for si, s in enumerate(setups):
            for gi, g in enumerate(subs):
                m, lo, hi = _g(G, model, s, f"{g}|uncal|auroc|{k}")
                if not np.isfinite(m):
                    continue
                x = gi + (si - (len(setups) - 1) / 2) * 0.13 + (0.25 if gi >= 2 else 0)
                ax.errorbar(x, m, yerr=[[max(m - lo, 0)], [max(hi - m, 0)]], fmt=MARK[s], color=PAL[s], capsize=2,
                            ms=4, lw=1, label=C.SETUP_LABELS[s] if gi == 0 else None)
        ax.set_xticks([gi + (0.25 if gi >= 2 else 0) for gi in range(len(subs))])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(f"AUROC - {k}" if k != "macro" else "AUROC - macro mean")
    axs[0].legend(loc="lower left")
    fig.tight_layout()
    savefig(fig, f"fig_subgroup_auroc_{model}", figdir)
    # gaps
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 3.0))
    for ax, k in zip(axs, ["macro", "MI", "AFIB"]):
        for ai, attr in enumerate(("sex", "age")):
            for si, s in enumerate(setups):
                m, lo, hi = _g(G, model, s, f"gap_{attr}|uncal|auroc|{k}")
                x = ai + (si - (len(setups) - 1) / 2) * 0.14
                ax.errorbar(x, m, yerr=[[max(m - lo, 0)], [max(hi - m, 0)]], fmt=MARK[s], color=PAL[s], capsize=2,
                            ms=5, lw=1, label=C.SETUP_LABELS[s] if ai == 0 else None)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["sex gap", "age-band gap"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(f"AUROC gap (best - worst) - {k}" if k != "macro" else "AUROC gap - macro mean")
    axs[0].set_ylabel("gap in AUROC")
    axs[0].legend(loc="upper left")
    fig.tight_layout()
    savefig(fig, f"fig_subgroup_gaps_{model}", figdir)


def make_figures(runs, G, figdir):
    for model in sorted({m for m, _ in G}):
        if model in ("xresnet1d", "inception", "hybrid"):
            fig_reliability(runs, G, figdir, model)
        fig_auroc_by_setup(G, figdir, model)
        fig_subgroups(G, figdir, model)
    fig_auroc_by_model(G, figdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.RESULTS_DIR))
    ap.add_argument("--figures", default=str(C.FIGURES_DIR))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    out = Path(a.results)
    runs = discover(out)
    if not runs:
        sys.exit("no finished runs found")
    G = {k: load_group(v) for k, v in runs.items()}
    hashes = {g["ehash"] for g in G.values()}
    assert len(hashes) == 1, "different test sets across runs"
    df = write_summary(G, out)
    write_headline(df, out)
    paired_table(G, out)
    delong_table(runs, out)
    cost_table(G, out)
    if not a.no_figures:
        make_figures(runs, G, Path(a.figures))
    print("aggregated", {f"{m}/{s}": len(g["seeds"]) for (m, s), g in G.items()})


if __name__ == "__main__":
    main()
