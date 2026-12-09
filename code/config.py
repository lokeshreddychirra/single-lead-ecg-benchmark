"""Shared constants and paths for the single-lead vs 12-lead ECG study."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "ptb-xl"
CACHE_DIR = ROOT / "data" / "cache"
# Results / figures locations can be redirected (used by the smoke test).
RESULTS_DIR = Path(os.environ.get("ECG_RESULTS_DIR", ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("ECG_FIGURES_DIR", ROOT / "figures"))

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100

# Lead set-ups (indices into the 12 PTB-XL channels).
SETUPS = {
    "12lead": list(range(12)),
    "limb6": list(range(6)),
    "leadI": [0],
    "leadII": [1],
}
SETUP_LABELS = {
    "12lead": "12-lead",
    "limb6": "6 limb leads",
    "leadI": "Lead I",
    "leadII": "Lead II",
}
MODELS = ["xresnet1d", "inception", "hybrid", "lgbm"]
MODEL_LABELS = {
    "xresnet1d": "ResNet-1D",
    "inception": "InceptionTime-lite",
    "hybrid": "CNN-Transformer",
    "lgbm": "LightGBM",
}

AGE_BANDS = ["<40", "40-59", "60-79", "80+"]
SEX_LABELS = {0: "male", 1: "female"}  # PTB-XL coding: 0 = male, 1 = female

TRAIN_FOLDS = list(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

# Bootstrap / calibration settings (fixed by the protocol).
N_BOOT = 1000
BOOT_SEED = 12345
ECE_BINS = 15

# Default full grid. Each entry: model -> {setups, seeds}.
DEFAULT_GRID = {
    "xresnet1d": {"setups": ["12lead", "limb6", "leadI", "leadII"], "seeds": [0, 1, 2, 3, 4]},
    "inception": {"setups": ["12lead", "leadI"], "seeds": [0, 1, 2]},
    "hybrid": {"setups": ["12lead", "leadI"], "seeds": [0, 1, 2]},
    "lgbm": {"setups": ["12lead", "limb6", "leadI", "leadII"], "seeds": [0, 1, 2, 3, 4]},
}

# Default training hyper-parameters (deep models).
TRAIN_DEFAULTS = dict(epochs=30, batch_size=128, lr=2e-3, weight_decay=1e-2, patience=10, threads=8)


def run_name(setup, model, seed):
    return f"{setup}__{model}__seed{seed}"
