# P2 protocol - smartwatch single-lead vs 12-lead ECG

**Working title:** Is Your Smartwatch Enough? Single-Lead vs 12-Lead Deep Learning ECG -
Accuracy, Calibration, and Fairness Across Age and Sex
**Status:** approved by the author (approval confirmed 2026-12-08). Written on 2026-11-17, before any model was trained.

## Question
Does a deep-learning model that sees only lead I (what a smartwatch records) match a 12-lead
model in (1) accuracy, (2) trustworthiness of its confidence (calibration) and (3) equal
performance for women, men, younger and older patients?

## Data
- PTB-XL v1.0.3 (PhysioNet, CC BY 4.0): 21,799 10-second 12-lead ECGs, 18,869 patients; 100 Hz version.
- Official stratified folds: train 1-8, validation 9, test 10 (folds 9-10 are cardiologist-validated).
- Labels: 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP; multi-label) and rhythm label AFib/flutter.
- Demographics: age, sex. PTB-XL codes age > 89 as 300: mapped to the 80+ band.
- External check (phase 2, separate download, to be approved): PhysioNet/CinC Challenge 2021
  Georgia and Chapman-Shaoxing sets, AFib and normal-vs-abnormal only (label mapping is cleanest there).

## Lead set-ups compared
1. 12-lead (hospital)  2. 6 limb leads (KardiaMobile 6L-like)  3. Lead I only (smartwatch)
4. Lead II only (patch monitors)

## Models (5 seeds each)
1. 1D ResNet (xresnet1d-style, strongest PTB-XL baseline in Strodthoff et al. 2020)
2. InceptionTime-lite  3. Small 1D CNN-transformer hybrid
4. Non-deep baseline: hand-crafted features (heart rate and variability from R-peaks, per-lead
   amplitude and interval statistics) + LightGBM

## Metrics
- Discrimination: macro and per-class AUROC, AUPRC; F1 at validation-chosen thresholds.
- Calibration: ECE (15 bins), Brier, reliability diagrams - before and after temperature scaling fit on fold 9.
- Clinically useful point: sensitivity at 90% specificity (AFib and MI).
- Fairness: all metrics per sex and age band (<40, 40-59, 60-79, 80+); gap = best minus worst subgroup.
- Statistics: patient-level paired bootstrap (1,000 resamples) for 12-lead vs lead-I differences;
  DeLong test for AFib AUROC.

## Extras
- Explainability: integrated gradients on lead I for AFib and MI, with a model-randomisation sanity check.
- Cost: parameters, CPU latency per ECG (relevant for on-watch use).

## Hypotheses (stated in advance)
- H1: lead I is close to 12-lead for AFib but clearly worse for MI and HYP.
- H2: lead-I models are worse calibrated, and temperature scaling only partly fixes it.
- H3: subgroup gaps (especially 80+ and women for MI) are larger with lead I.
Results are reported whether or not they support these.

## Reporting
TRIPOD+AI checklist; code, configs and trained weights released.

## Amendments
1. (2026-11-18, before any external data is seen) External check details. Data: Challenge 2021 v1.0.3
   Georgia (10,344 records) and Chapman-Shaoxing (10,247), 500 Hz resampled to 100 Hz, PTB-XL lead order and
   preprocessing. Primary external endpoint: AFib (SNOMED 164889003). Secondary: normal (sinus rhythm with no
   other diagnosis) vs abnormal, and CD/STTC/HYP where the SNOMED mapping is clean (mapping table in the
   supplement). MI is not evaluated externally (too few cases). Temperature from PTB-XL validation only; no
   re-fitting on external data. Positioning after the literature review: accuracy loss with fewer leads is known
   (Saglietto 2024; two 2026 preprints); this study's contribution is calibration, sex x lead interaction, AFib,
   several model families, attribution sanity checks and the external check.

## Target
Preprint arXiv -> European Heart Journal - Digital Health / npj Digital Medicine
(fallback: Computers in Biology and Medicine).
