# Data card - P2

| Dataset | Source | Version / date | Size | License | Local path |
|---|---|---|---|---|---|
| PTB-XL | physionet.org/content/ptb-xl/1.0.3/ | v1.0.3, downloaded 2026-11-17 | zip 1,839,504,686 bytes; records100 544 MB, records500 2.6 GB; 21,799 ECGs, 18,869 patients | CC BY 4.0 | data/ptb-xl/ |

Integrity: zip size matched the server's Content-Length; every extracted file passed the
dataset's own SHA256SUMS.txt check (no failures).

Citation required by PhysioNet: Wagner P. et al., PTB-XL, a large publicly available
electrocardiography dataset, Scientific Data 7, 154 (2020); Goldberger A. et al., PhysioBank,
PhysioToolkit, and PhysioNet, Circulation 101(23) (2000).

## External data (external validation, protocol amendment 1)

| Dataset | Source | Version / date | Records | Size | License | Local path |
|---|---|---|---|---|---|---|
| Georgia (G12EC) | physionet.org/content/challenge-2021/1.0.3/ , folder `training/georgia/` | v1.0.3 (DOI 10.13026/34va-7q14), downloaded 2026-11-18 | 10,344 (20,688 files: .hea + .mat) | 1,245,899,240 bytes | CC BY 4.0 | data/external/challenge2021/georgia/ |
| Chapman-Shaoxing | same, folder `training/chapman_shaoxing/` | same | 10,247 (20,494 files) | 1,237,539,902 bytes | CC BY 4.0 | data/external/challenge2021/chapman_shaoxing/ |

Total download: 41,182 files, 2,483,439,142 bytes (2.48 GB). Only .hea and .mat files were fetched (`code/download_external.py`).
Both sets are 12-lead, 500 Hz; the Georgia headers carry some records shorter than 10 s.

Integrity: every file was compared with the project's `SHA256SUMS.txt` (also stored in `data/external/challenge2021/`): 41,182 of 41,182 files present, correct size, SHA-256 match, no
missing checksum entries; record counts match the expected 10,344 and 10,247 (`data/external/challenge2021/download_verification.json`).

Processing (`code/external_data.py`): header gain and baseline to mV, leads reordered to PTB-XL order, 500 to 100 Hz with `scipy.signal.resample_poly`, first 10 s (1,000 samples);
at evaluation the PTB-XL training-set per-lead mean and SD are applied. Records dropped (logs in `data/external/cache/<name>_drop_log.csv`):

| Dataset | Read | Dropped | Reason | Kept |
|---|---|---|---|---|
| Georgia | 10,344 | 61 | 52 shorter than 10 s, 9 with an all-zero lead | 10,283 |
| Chapman-Shaoxing | 10,247 | 15 | 15 with an all-zero lead | 10,232 |

No record had non-finite samples or a missing Dx code. Demographics of the kept records: Georgia 46.4% female, median age 62, age missing for 77 records (they are left out of age-band results);
Chapman-Shaoxing 44.0% female, median age 62, no missing age or sex.

Labels (SNOMED CT codes in the Challenge header `#Dx` line; code list with names and one-line reasons in `data/external/label_mapping.csv`, taken from the Challenge files `dx_mapping_scored.csv` and `dx_mapping_unscored.csv`).
AFIB = 164889003 (primary); AFL = 164890007 kept as a separate column (sensitivity labels AFIB_AFL = AF or flutter, AFIB_exclAFL = AFIB with flutter-only records removed from the negatives);
NORM = sinus rhythm 426783006 as the only code, ABN = not NORM; CD, STTC, HYP from the mapped codes. A record carrying only related but not equivalent codes (role `ambiguous` in the mapping) is left out of that label.
MI is not evaluated. Positives (negatives in brackets, records left out of the label not counted):

| Label | Georgia (n = 10,283) | Chapman-Shaoxing (n = 10,232) |
|---|---|---|
| AFIB | 565 (9,718) | 1,780 (8,452) |
| AFL (separate) | 186 | 438 |
| AFIB or AFL | 736 | 2,218 |
| NORM | 1,733 | 1,365 |
| ABN | 8,550 | 8,867 |
| CD | 2,223 (8,058; 2 left out) | 1,201 (9,008; 23 left out) |
| STTC | 4,991 (5,208; 84 left out) | 2,949 (7,252; 31 left out) |
| HYP | 2,157 (8,126) | 21 (8,910; 1,301 left out as high-voltage only) - too few, not evaluated |

Note: NORM here means sinus rhythm with no other diagnosis, which is stricter than the PTB-XL NORM superclass, so NORM results are not directly comparable with PTB-XL.

Citations required: Reyna M.A. et al., Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021, Computing in Cardiology 2021 (10.23919/CinC53138.2021.9662687); and the Challenge paper
Reyna M.A. et al., Issues in the automated classification of multilead ECGs using heterogenous labels and populations, Physiological Measurement 43 (2022) 084001 (10.1088/1361-6579/ac79fd);
Zheng J. et al., A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients, Scientific Data 7, 48 (2020), 10.1038/s41597-020-0386-x (Chapman-Shaoxing);
the Georgia 12-lead ECG Challenge (G12EC) database as cited by the Challenge (Perez Alday E.A. et al., Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020, Physiological Measurement 41 (2020), 10.1088/1361-6579/abc960);
and Goldberger A. et al., PhysioBank, PhysioToolkit, and PhysioNet, Circulation 101(23) (2000).

## Further external data (first revision: CinC Challenge 2017 and PTB Diagnostic ECG Database)

| Dataset | Source | Version / date | Records | Size | License | Local path |
|---|---|---|---|---|---|---|
| PhysioNet/CinC Challenge 2017 training set | physionet.org/files/challenge-2017/1.0.0/ (`training2017.zip`, `training/REFERENCE.csv`) | v1.0.0, downloaded 2026-11-22 | 8,528 AliveCor single-lead recordings, 300 Hz, 9-60 s (17,056 .hea/.mat files) | zip 99,226,822 bytes | ODC-By 1.0 | data/external/cinc2017/ |
| PTB Diagnostic ECG Database | physionet.org/files/ptbdb/1.0.0/ | v1.0.0 (DOI 10.13026/C28C71), downloaded 2026-11-22 | 549 records, 290 subjects (patient folders), 15 leads at 1,000 Hz (12 standard + 3 Frank) | 1,652 files, 1,790,142,603 bytes | ODC-By 1.0 | data/external/ptbdb/ |

Integrity (records in `data/external/cinc2017/download_verification.json` and `data/external/ptbdb/download_verification.json`):
- PTB Diagnostic: every file compared with the database's own `SHA256SUMS.txt` (1,651 entries): 1,651 of 1,651 match, sizes match the directory listing, none missing.
- Challenge 2017: the project has no top-level `SHA256SUMS.txt` (HTTP 404), and the `training/SHA256SUMS` file of the folder does not list the zip. The zip was unpacked (member paths checked first) and its 17,056 record files (8,528 .hea and 8,528 .mat) all match `training/SHA256SUMS`; the label file used (`REFERENCE.csv` downloaded from `training/`) also matches. The SHA-256 of the zip itself is recorded without a published reference value. The copy of `REFERENCE.csv` inside the zip differs from the published one in 148 labels, so the published file is used.

Use. Challenge 2017: lead I models, AF output, label A against N + O (noisy recordings kept apart). PTB Diagnostic: MI output, subjects admitted with myocardial infarction against healthy controls (header field `Reason for admission`). Both are test-only; no model, threshold or temperature was refitted. Method, cohort flow and caveats: `docs/revision1_new_external.md`.

Citations required. Challenge 2017: Clifford G.D. et al., AF classification from a short single lead ECG recording: the PhysioNet/Computing in Cardiology Challenge 2017, Computing in Cardiology 44 (2017), 10.22489/CinC.2017.065-469. PTB Diagnostic: Bousseljot R., Kreiseler D., Schnabel A., Biomedizinische Technik 40 (Ergaenzungsband 1), 317 (1995) (the original publication named on the database page); PhysioNet DOI 10.13026/C28C71; and Goldberger A. et al., PhysioBank, PhysioToolkit, and PhysioNet, Circulation 101(23) (2000).
