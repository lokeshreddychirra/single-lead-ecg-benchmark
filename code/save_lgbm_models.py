"""Save the fitted LightGBM models of every LightGBM run as text files, and check them against the saved outputs.

train.py keeps only the predictions of a LightGBM run. evaluate_external.refit_lgbm rebuilds the six binary models of a
run with the same settings, the same seed and the saved best iteration count of each output. This script calls that
function, writes each booster in LightGBM text format next to the run's other files
(results/<run>/lgbm_<class>.txt, six per run), then reloads the text files and predicts the validation and test folds
again. The reloaded models must give the saved validation and test logits (preds_val.npz, preds_test.npz).
The largest absolute difference over all runs is written to results/lgbm_models_check.json.

Usage: python save_lgbm_models.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import evaluate as E
import evaluate_external as EX


def main():
    import lightgbm as lgb
    meta = D.load_meta()
    idx = D.split_indices(meta)
    feats = pd.read_parquet(C.CACHE_DIR / "features.parquet").set_index("ecg_id")
    runs = sorted(d for d in C.RESULTS_DIR.iterdir() if d.is_dir() and d.name.split("__")[1:2] == ["lgbm"]
                  and (d / "run_info.json").exists())
    rows, worst = [], 0.0
    for run_dir in runs:
        info = json.loads((run_dir / "run_info.json").read_text())
        if info.get("smoke"):
            continue
        models, _ = EX.refit_lgbm(run_dir, info)
        for cls, clf in zip(C.CLASSES, models):
            clf.booster_.save_model(str(run_dir / f"lgbm_{cls}.txt"))
        cols = EX._feat_cols(info["setup"])
        diffs = {}
        for split in ("val", "test"):
            X_ = feats.loc[meta.ecg_id.values[idx[split]], cols].values.astype(np.float32)
            z = np.stack([lgb.Booster(model_file=str(run_dir / f"lgbm_{cls}.txt")).predict(X_, raw_score=True)
                          for cls in C.CLASSES], 1)
            saved = E.load_preds(run_dir, split)
            assert (saved["ecg_id"] == meta.ecg_id.values[idx[split]]).all()
            diffs[split] = float(np.abs(z - saved["logits"]).max())
        worst = max(worst, *diffs.values())
        rows.append(dict(run=run_dir.name, max_abs_logit_diff_val=diffs["val"], max_abs_logit_diff_test=diffs["test"]))
        print(run_dir.name, diffs, flush=True)
    out = dict(n_runs=len(rows), n_files=6 * len(rows), max_abs_logit_diff_all=worst, runs=rows)
    (C.RESULTS_DIR / "lgbm_models_check.json").write_text(json.dumps(out, indent=1))
    print(f"{len(rows)} runs, {6 * len(rows)} model files, largest absolute logit difference {worst}")


if __name__ == "__main__":
    main()
