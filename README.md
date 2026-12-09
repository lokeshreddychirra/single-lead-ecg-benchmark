# Single-lead versus 12-lead deep learning ECG (PTB-XL)

Code, trained weights and results for the paper

> Chirra LR, Maddika SR. *Single-Lead versus 12-Lead Deep Learning ECG: Preserved Atrial Fibrillation Detection, Reduced Myocardial Infarction Discrimination.* Manuscript in preparation, 2026.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24990687.svg)](https://doi.org/10.5281/zenodo.24990687)

The study trains the same models on 12 leads, the six limb leads, lead II and lead I (the lead a smartwatch records, here from hospital ECGs) of PTB-XL, and compares what each diagnosis loses. It covers accuracy, calibration, results by sex and age, and an external check on two datasets from the PhysioNet/Computing in Cardiology Challenge 2021. Post hoc analyses added after a pre-submission review test the frozen models on handheld single-lead recordings (Challenge 2017, AliveCor) and on the PTB Diagnostic ECG Database (case-control, MI). The study protocol (`protocol.md`) was written before any model was trained.

## Main results (PTB-XL test fold, ResNet-1D, mean over 5 seeds)

| | 12 leads | Lead I |
|---|---|---|
| Macro AUROC (6 outputs) | 0.929 | 0.856 |
| AF or flutter AUROC | 0.972 | 0.975 |
| Myocardial infarction AUROC | 0.917 | 0.781 |
| MI cases found per 100 at 90% specificity | 73 | 44 |

The same pattern holds for InceptionTime-lite, a CNN-Transformer and LightGBM on hand-crafted features. Every number in the paper is produced by the scripts in this repository from the files in `results/`.

## Layout

```
code/        all scripts (run from this folder)
results/     per-run metrics, predictions and weights; summary CSVs; external-check results
figures/     every figure in the paper and supplement
data/        downloaded datasets go here (not included); data/external/label_mapping.csv is included
protocol.md  study protocol and amendment
DATA_CARD.md datasets, versions, licences and integrity checks
```

Each run folder `results/<setup>__<model>__seed<k>/` holds `metrics.json` (all metrics with bootstrap intervals, overall and by subgroup, before and after temperature scaling), `preds_val.npz` and `preds_test.npz` (logits and labels), `run_info.json`, `train_log.json` and, for deep models, `model.pt`. For LightGBM runs, the six fitted models are saved as LightGBM text files (`lgbm_<class>.txt`). LightGBM runs did not save their models at training time; `code/save_lgbm_models.py` rebuilds them from the saved settings and best iteration counts with the run's seed and checks them against the saved logits (`results/lgbm_models_check.json`). Bootstrap draws (`boot.npz`) are not included because `aggregate.py` regenerates them.

## Setup

Python 3.12, CPU only (no GPU needed). Tested on Windows 11.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

PTB-XL v1.0.3 (CC BY 4.0) from https://physionet.org/content/ptb-xl/1.0.3/. Download it and place the contents in `data/ptb-xl/`, so that `data/ptb-xl/ptbxl_database.csv` exists. For example:

```
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```

and move the downloaded `physionet.org/files/ptb-xl/1.0.3/` folder to `data/ptb-xl/`. Check the files with the dataset's own `SHA256SUMS.txt`.

The external datasets (Challenge 2021 v1.0.3, Georgia and Chapman-Shaoxing subsets, CC BY 4.0) are downloaded by `download_external.py`, which checks every file's size and SHA-256.

## Reproduce

Run from `code/`:

| Step | Command |
|---|---|
| Check the statistics code | `python test_delong.py` |
| Prepare data and features | `python prepare_data.py --jobs 8` |
| Smoke test (minutes) | `python run_all.py --smoke --threads 6` |
| One run | `python train.py --setup leadI --model xresnet1d --seed 0` |
| Full grid (52 runs, resumable) | `python run_all.py --threads 8` |
| Summaries and figures | `python aggregate.py` |
| Attribution | `python explain.py --setup leadI --model xresnet1d --seed 0 --n 100` |
| External data | `python -I download_external.py` then `python -I external_data.py --jobs 2` |
| External check | `python -I evaluate_external.py --all` |
| Numbers, tables and figures for the paper | `python make_numbers.py`, `python make_paper_figures.py`, `python make_supplement.py` |

The `-I` flag keeps Python from importing anything from the folder of the downloaded files.

Grid: ResNet-1D and LightGBM on all four lead set-ups with 5 seeds; InceptionTime-lite and the CNN-Transformer on 12 leads and lead I with 3 seeds. The full grid ran on a laptop CPU. Results are deterministic for a given seed and thread count, up to floating-point summation order.

## Method summary

- Labels: five PTB-XL diagnostic superclasses (standard aggregation) and atrial fibrillation (AFIB or AFLT), multi-label. Official folds: 1-8 training, 9 validation, 10 test.
- Training: AdamW, one-cycle schedule, up to 30 epochs, early stopping on validation macro AUROC. Same settings for every lead set-up.
- Calibration: per-output temperature scaling fitted on fold 9.
- Statistics: 1,000 patient-level bootstrap resamples shared by all runs (paired comparisons); DeLong's test with Holm correction for the primary comparison.
- Subgroups: sex and four age bands; estimates need at least 10 positive ECGs.
- External check: no model retrained or tuned on external data; PTB-XL normalisation and temperatures. The LightGBM models were rebuilt from their saved settings and best iteration counts with fixed seeds and reproduced the saved validation outputs exactly in all 20 runs.

See the paper and `protocol.md` for details.

## Licence and citation

Code: MIT (see `LICENSE`). Datasets keep their own licences (CC BY 4.0) and require citation of the original publications (see `DATA_CARD.md`). If you use this repository, please cite the paper and the archived code: Chirra LR, Maddika SR. single-lead-ecg-benchmark (software). Zenodo. https://doi.org/10.5281/zenodo.24990687 (all versions; version 1.0.0 is https://doi.org/10.5281/zenodo.24990688). See `CITATION.cff`.
