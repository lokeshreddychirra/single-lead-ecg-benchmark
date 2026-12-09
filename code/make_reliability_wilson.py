"""Reliability diagrams with per-bin Wilson 95% intervals (figures/fig_reliability_*_<model>_wilson.*).

  python -I make_reliability_wilson.py
Same data and layout as the existing reliability figures (aggregate.fig_reliability); the existing files are not touched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate as A
import config as C

runs = A.discover(C.RESULTS_DIR)
G = {k: A.load_group(v) for k, v in runs.items() if k[1] in ("12lead", "leadI")}
for model in C.MODELS:
    if (model, "12lead") in runs and (model, "leadI") in runs:
        A.fig_reliability(runs, G, C.FIGURES_DIR, model, wilson=True)
print("done")
