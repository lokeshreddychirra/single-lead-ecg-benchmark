"""Integrated gradients on lead I (AFib, MI) with a model-parameter-randomisation sanity check.

  python explain.py --setup leadI --model xresnet1d --seed 0 --n 100

* Attribution: integrated gradients (Sundararajan et al. 2017), zero baseline (= the training-mean
  ECG after per-lead z-scoring), 32 steps, target = the class logit; completeness is checked
  (sum of attributions vs logit(x) - logit(baseline)).
* Samples: random true-positive test ECGs of the class.
* Summary: share of |attribution| falling in beat-relative windows (P-wave region, QRS, ST-T,
  other) around detected R peaks, compared with the share of time those windows cover.
* Sanity check (Adebayo et al. 2018): cascading parameter randomisation from the output layer
  down to the input stem; Spearman correlation between |IG| of the trained model and of the
  partly randomised model. A faithful explanation method must change when the model changes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import config as C
import data as D
import features as FT
import models as M

STEPS = 32
WIN = {  # seconds relative to R peak
    "P_region": (-0.30, -0.06), "QRS": (-0.06, 0.08), "ST_T": (0.08, 0.40)}


def integrated_gradients(model, x, cls, steps=STEPS):
    """x: [1, C, T] tensor. Returns (attr [C, T] numpy, completeness_error)."""
    model.eval()
    alphas = torch.linspace(0, 1, steps + 1)[1:].view(-1, 1, 1)  # right Riemann sum
    xs = (alphas * x).requires_grad_(True)
    out = model(xs)[:, cls].sum()
    g, = torch.autograd.grad(out, xs)
    attr = (g.mean(0) * x[0]).detach()
    with torch.no_grad():
        delta = model(x)[0, cls] - model(torch.zeros_like(x))[0, cls]
    err = abs(attr.sum().item() - delta.item()) / (abs(delta.item()) + 1e-8)
    return attr.numpy(), err


def window_shares(abs_attr, peaks):
    T = len(abs_attr)
    lab = np.full(T, "other", dtype=object)
    for p in peaks:
        for nm, (a, b) in WIN.items():
            lo, hi = max(0, p + int(a * C.FS)), min(T, p + int(b * C.FS))
            lab[lo:hi] = nm
    tot = abs_attr.sum() + 1e-12
    cover = {k: float(np.mean(lab == k)) for k in list(WIN) + ["other"]}
    share = {k: float(abs_attr[lab == k].sum() / tot) for k in list(WIN) + ["other"]}
    return share, cover


def cascade_groups(model):
    """Parameter groups from output to input, for cascading randomisation."""
    if hasattr(model, "body"):  # xresnet1d: stem(3) + maxpool + 8 blocks
        blocks = list(model.body.children())
        return [("head", [model.head]), ("stage4", blocks[10:12]), ("stage3", blocks[8:10]),
                ("stage2", blocks[6:8]), ("stage1", blocks[4:6]), ("stem", blocks[0:3])]
    mods = list(model.children())
    return [(f"module{i}", [m]) for i, m in enumerate(reversed(mods))]


def randomise(mods, seed):
    torch.manual_seed(seed)
    for m in mods:
        for sub in m.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", default="leadI")
    ap.add_argument("--model", default="xresnet1d")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100, help="true-positive ECGs per class")
    ap.add_argument("--classes", nargs="*", default=["AFIB", "MI"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    results = C.ROOT / "results_smoke" if a.smoke else C.RESULTS_DIR
    run_dir = results / C.run_name(a.setup, a.model, a.seed)
    sp = D.load_splits(a.setup, smoke=a.smoke)["test"]
    X, Y = sp["X"], sp["y"]
    model = M.build_model(a.model, X.shape[1])
    state = torch.load(run_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    rng = np.random.default_rng(0)
    out = dict(run=run_dir.name, steps=STEPS, n_per_class=a.n, classes={}, sanity={})
    examples = {}
    for cname in a.classes:
        j = C.CLASSES.index(cname)
        pos = np.where(Y[:, j] == 1)[0]
        sel = rng.choice(pos, min(a.n, len(pos)), replace=False)
        attrs, errs, shares, covers, peaks_l = [], [], [], [], []
        model.load_state_dict(state)
        for i in sel:
            x = torch.from_numpy(X[i:i + 1])
            at, err = integrated_gradients(model, x, j)
            lead = at[0]
            raw_sig = X[i, 0]
            pk = FT.detect_rpeaks(raw_sig)
            sh, cv = window_shares(np.abs(lead), pk)
            attrs.append(lead), errs.append(err), shares.append(sh), covers.append(cv), peaks_l.append(pk)
        attrs = np.array(attrs)
        out["classes"][cname] = dict(
            n=int(len(sel)), completeness_rel_error_median=float(np.median(errs)),
            attribution_share={k: float(np.mean([s[k] for s in shares])) for k in shares[0]},
            time_coverage={k: float(np.mean([c[k] for c in covers])) for k in covers[0]})
        examples[cname] = dict(idx=sel[:3], attr=attrs[:3], peaks=peaks_l[:3])
        # cascading randomisation
        cors = {}
        groups = cascade_groups(model)
        for level in range(len(groups)):
            model.load_state_dict(state)
            for nm, mods in groups[:level + 1]:
                randomise(mods, 1000 + level)
            rc = []
            ra = []
            for k, i in enumerate(sel):
                at, _ = integrated_gradients(model, torch.from_numpy(X[i:i + 1]), j)
                r = spearmanr(np.abs(attrs[k]), np.abs(at[0])).statistic
                rc.append(r)
                if k < 3:
                    ra.append(at[0])
            cors[f"+{groups[level][0]}"] = dict(spearman_mean=float(np.nanmean(rc)), spearman_sd=float(np.nanstd(rc)))
            if level in (0, len(groups) - 1):
                examples[cname][f"rand_{level}"] = np.array(ra)
        out["sanity"][cname] = cors
        print(cname, json.dumps(out["classes"][cname]["attribution_share"]), json.dumps(cors), flush=True)
    out_dir = results / "explain"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"{run_dir.name}.json", "w") as f:
        json.dump(out, f, indent=1)
    figure(out, examples, X, out_dir, run_dir.name, a.smoke)


def figure(out, ex, X, out_dir, name, smoke):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    figdir = (C.ROOT / "figures_smoke") if smoke else C.FIGURES_DIR
    figdir.mkdir(parents=True, exist_ok=True)
    cls = list(ex)
    fig, axs = plt.subplots(len(cls), 2, figsize=(9.2, 2.6 * len(cls)), squeeze=False)
    t = np.arange(X.shape[2]) / C.FS
    for r, c in enumerate(cls):
        i = 0
        sig, at = X[ex[c]["idx"][i], 0], ex[c]["attr"][i]
        ax = axs[r, 0]
        ax.plot(t, sig, color="0.15", lw=0.8)
        a = np.abs(at) / (np.abs(at).max() + 1e-12)
        ax.fill_between(t, sig.min() - 0.3, sig.min() - 0.3 + a * 0.8, color="#D55E00", alpha=0.8, lw=0,
                        label="|IG| (trained)")
        rk = ex[c].get("rand_0")
        if rk is not None:
            ar = np.abs(rk[i]) / (np.abs(rk[i]).max() + 1e-12)
            ax.plot(t, sig.min() - 1.4 + ar * 0.8, color="#0072B2", lw=0.7, ls="--", label="|IG| (output layer randomised)")
        ax.set_title(f"{c}: lead I with integrated gradients (true-positive example)")
        ax.set_xlabel("time (s)")
        ax.legend(fontsize=6, loc="upper right")
        ax2 = axs[r, 1]
        cors = out["sanity"][c]
        ks = list(cors)
        ax2.errorbar(range(len(ks)), [cors[k]["spearman_mean"] for k in ks], yerr=[cors[k]["spearman_sd"] for k in ks],
                     fmt="o-", color="#D55E00", capsize=3)
        ax2.set_xticks(range(len(ks)))
        ax2.set_xticklabels(ks, rotation=30, fontsize=7)
        ax2.axhline(0, color="0.5", lw=0.7)
        ax2.set_ylim(-0.3, 1.05)
        ax2.set_ylabel("Spearman vs trained |IG|")
        ax2.set_title(f"{c}: cascading parameter randomisation")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"fig_explain_{name}.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
