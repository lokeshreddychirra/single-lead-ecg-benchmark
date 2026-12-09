"""Graphical abstract (18.0 x 12.5 cm, 300 dpi, sans serif). Numbers are read from manuscript/numbers.tex,
which make_numbers.py writes from the results files. Run after make_numbers.py."""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import config as C

nums = dict(re.findall(r"num@(.+?)\\endcsname\{(.*)\}\s*$",
                       (C.ROOT / "manuscript" / "numbers.tex").read_text(encoding="utf-8"), re.M))


def v(k):
    return float(nums[k].replace("{,}", "").replace("$-$", "-"))


def t(k):
    return nums[k].replace("{,}", ",")


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9})
BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#6b6b6b", "#1a1a1a"
fig = plt.figure(figsize=(18 / 2.54, 12.5 / 2.54), dpi=300)

fig.text(0.5, 0.955, "Single-lead vs 12-lead deep learning ECG: AF preserved, ECG-labelled MI reduced",
         ha="center", va="center", fontsize=11, fontweight="bold", color=DARK)


def box(x, y, w, h, fc="#f4f4f4", ec="#cfcfcf"):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                      transform=fig.transFigure, fc=fc, ec=ec, lw=0.8))


# left: study
box(0.02, 0.28, 0.26, 0.60)
fig.text(0.15, 0.85, "Study", ha="center", fontsize=10, fontweight="bold", color=DARK)
lines = [f"PTB-XL: {t('data.n_records')} ECGs,", f"{t('data.n_patients')} patients",
         "", "Same recordings, labels, splits:", "12 leads (hospital)", "6 limb leads, lead II",
         "Lead I (hospital ECG)", "", "4 model families, 52 runs", "Calibration, sex and age,", "4 external datasets"]
for i, s in enumerate(lines):
    col = ORANGE if s.startswith("Lead I") else (BLUE if "hospital" in s else DARK)
    fig.text(0.04, 0.81 - i * 0.036, s, fontsize=8.5, color=col,
             fontweight="bold" if col != DARK else "normal")

fig.text(0.04, 0.295, "Charts: ResNet-1D, PTB-XL test set.\nSame pattern in all four model families.\nExternal: Georgia, Chapman-Shaoxing,\nChallenge 2017 (handheld),\nPTB Diagnostic (post hoc).",
         fontsize=7, color=GREY, va="bottom")

# middle: AUROC bars
ax = fig.add_axes([0.385, 0.36, 0.25, 0.42])
x = [0, 1]
a12 = [v("xresnet1d.12lead.auroc.AFIB"), v("xresnet1d.12lead.auroc.MI")]
a1 = [v("xresnet1d.leadI.auroc.AFIB"), v("xresnet1d.leadI.auroc.MI")]
w = 0.36
ax.bar([i - w / 2 for i in x], a12, w, color=BLUE, label="12 leads")
ax.bar([i + w / 2 for i in x], a1, w, color=ORANGE, label="Lead I")
for i in x:
    ax.text(i - w / 2, a12[i] + 0.006, f"{a12[i]:.3f}", ha="center", fontsize=8)
    ax.text(i + w / 2, a1[i] + 0.006, f"{a1[i]:.3f}", ha="center", fontsize=8)
ax.set_xticks(x, ["Atrial fibrillation\nor flutter", "ECG-labelled\nMI"])
ax.set_ylim(0.6, 1.02)
ax.set_ylabel("AUROC (test set)")
ax.set_title("Discrimination", fontsize=10, fontweight="bold", color=DARK, pad=18)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, handlelength=1.2)

# right: MI cases found per 100 at 90% specificity
ax2 = fig.add_axes([0.73, 0.36, 0.24, 0.42])
s12, s1 = v("xresnet1d.12lead.sens_v90.MI.pct"), v("xresnet1d.leadI.sens_v90.MI.pct")
ax2.barh([1, 0], [s12, s1], color=[BLUE, ORANGE], height=0.55)
ax2.barh([1, 0], [100, 100], color="none", edgecolor="#bdbdbd", height=0.55, lw=0.8)
ax2.text(s12 + 2, 1, f"{s12:.0f}", va="center", fontsize=10, fontweight="bold", color=BLUE)
ax2.text(s1 + 2, 0, f"{s1:.0f}", va="center", fontsize=10, fontweight="bold", color=ORANGE)
ax2.set_yticks([1, 0], ["12 leads", "Lead I"])
ax2.set_xlim(0, 100)
ax2.set_xlabel("ECG-labelled MI found per 100", fontsize=8)
ax2.set_title("At 90% specificity", fontsize=10, fontweight="bold", color=DARK, pad=18)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)

# bottom: three findings and the take-home message
items = [("Calibration", "ECE similar after scaling;\nBrier score higher"),
         ("Women and men", "no difference in overall\nloss detected"),
         ("External data", "AF: lead I within 0.025 AUROC\nof 12 leads; MI check post hoc")]
for i, (h, b) in enumerate(items):
    x0 = 0.02 + i * 0.327
    box(x0, 0.115, 0.305, 0.135, fc="#ffffff")
    fig.text(x0 + 0.1525, 0.215, h, ha="center", fontsize=9, fontweight="bold", color=DARK)
    fig.text(x0 + 0.1525, 0.165, b, ha="center", va="center", fontsize=8, color=GREY)
fig.text(0.5, 0.045, "With lead I, a normal result speaks to heart rhythm, not to infarction.",
         ha="center", fontsize=10.5, fontweight="bold", color=ORANGE)

out = C.FIGURES_DIR / "graphical_abstract"
for ext in ("png", "pdf", "tiff"):
    fig.savefig(f"{out}.{ext}", dpi=300)
print("written", out)
