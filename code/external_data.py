"""External-validation data: PhysioNet/CinC Challenge 2021 Georgia and Chapman-Shaoxing -> PTB-XL format.

  python -I external_data.py --jobs 2                  build both sets (cache in data/external/cache)
  python -I external_data.py --dataset georgia --limit 200 --out-dir <scratch dir>     small test

Per record: header gain/baseline -> mV, leads reordered to PTB-XL order, 500 Hz -> 100 Hz with
scipy.signal.resample_poly (zero-phase FIR anti-alias filter, linear edge extension), exactly 1000
samples (10 s). Outputs, per dataset (georgia, chapman):
  <name>_X100.npy         float32 [n, 1000, 12] in mV, same layout as the PTB-XL cache (data/cache/X100.npy)
  <name>_meta.parquet     record id, age, age band, sex (0 male, 1 female as in PTB-XL), Dx codes, labels
  <name>_features.parquet hand-crafted features (features.py, on the raw mV signal) for the LightGBM model
  <name>_drop_log.csv     records dropped and the reason
Also data/external/label_mapping.csv (SNOMED code -> label, for the supplement).

PTB-XL pipeline rules that are mirrored here
  * prepare_data.py:66-67 (_read): signals are exactly 1000 samples x 12 leads in LEADS order; the PTB-XL
    100 Hz files have exactly 10 s, so there is no crop or pad rule there. Here a record must have at least
    10 s; longer records are cropped to the first 10 s, shorter ones are dropped (never padded).
  * prepare_data.py:108-109: float32 and finite values only.
  * prepare_data.py:24-33 (age_band): the same age bands are used (imported, not copied).
  * data.py:35-42 (load_splits): per-lead z-score with PTB-XL TRAINING-set mean and SD. That is applied at
    evaluation time (evaluate_external.py); the cached arrays stay in mV.
  * features.py:218-224 (record_features) is run on the unnormalised mV signal, as for PTB-XL (build_all).
Records are read as data only: the .mat file is loaded with scipy.io.loadmat (MATLAB v4, no code execution)
and the header is parsed as text.
"""
import argparse
import json
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from prepare_data import age_band  # same age bands as PTB-XL

EXT_DIR = C.ROOT / "data" / "external"
RAW_DIR = EXT_DIR / "challenge2021"
CACHE_EXT = EXT_DIR / "cache"
DATASETS = {"georgia": "georgia", "chapman": "chapman_shaoxing"}  # cache name -> Challenge subset folder
N_SAMPLES = 10 * C.FS  # 1000, the PTB-XL input length
_UNIT = {"mv": 1.0, "uv": 1e-3, "v": 1e3}

# ---------------------------------------------------------------- label mapping
# Codes are looked up by Challenge abbreviation in the official dx_mapping_scored.csv and
# dx_mapping_unscored.csv (never typed from memory). role "positive" = counts as the label;
# role "ambiguous" = related but not equivalent: a record carrying only such codes is left out
# of that label's evaluation (label = missing) instead of being counted as negative.
_SNOMED = {"AFIB": [("AF", "positive", "atrial fibrillation (primary external endpoint)")],
           "AFL": [("AFL", "positive", "atrial flutter (kept as a separate sensitivity label)")]}
_MAP = {
    "CD": [
        ("LBBB", "positive", "left bundle branch block, PTB-XL CLBBB"),
        ("CLBBB", "positive", "complete LBBB, scored as the same diagnosis as LBBB by the Challenge"),
        ("RBBB", "positive", "right bundle branch block, PTB-XL CRBBB"),
        ("CRBBB", "positive", "complete RBBB, scored as the same diagnosis as RBBB by the Challenge"),
        ("IRBBB", "positive", "incomplete RBBB, PTB-XL IRBBB"),
        ("ILBBB", "positive", "incomplete LBBB, PTB-XL ILBBB"),
        ("BBB", "positive", "bundle branch block, side not stated; still a conduction disturbance"),
        ("LAnFB", "positive", "left anterior fascicular block, PTB-XL LAFB"),
        ("LPFB", "positive", "left posterior fascicular block, PTB-XL LPFB"),
        ("NSIVCB", "positive", "non-specific intraventricular conduction disorder, PTB-XL IVCD"),
        ("DIB", "positive", "diffuse intraventricular block, an intraventricular conduction delay (IVCD)"),
        ("IAVB", "positive", "first degree AV block, PTB-XL 1AVB"),
        ("IIAVB", "positive", "second degree AV block, PTB-XL 2AVB"),
        ("MoI", "positive", "Mobitz I (Wenckebach) block, a second degree AV block"),
        ("IIAVBII", "positive", "Mobitz II block, a second degree AV block"),
        ("CHB", "positive", "complete heart block, PTB-XL 3AVB"),
        ("AVB", "positive", "AV block, degree not stated; still a conduction disturbance"),
        ("WPW", "positive", "Wolff-Parkinson-White pattern, PTB-XL WPW"),
        ("LPR", "ambiguous", "prolonged PR interval; close to 1AVB but not the same statement"),
        ("VPEx", "ambiguous", "ventricular pre-excitation; related to WPW but not identical"),
        ("AVD", "ambiguous", "AV dissociation; a rhythm statement in PTB-XL, not a CD statement"),
        ("SAB", "ambiguous", "sinoatrial block; no PTB-XL CD counterpart"),
        ("CIAHB", "ambiguous", "congenital incomplete AV block; not clearly 1AVB or 2AVB"),
    ],
    "STTC": [
        ("TAb", "positive", "T wave abnormal, PTB-XL NDT"),
        ("TInv", "positive", "T wave inversion, PTB-XL STTC T-wave statements"),
        ("STD", "positive", "ST depression, PTB-XL STD_ (STTC)"),
        ("STE", "positive", "ST elevation, PTB-XL STE_ (STTC)"),
        ("NSSTTA", "positive", "non-specific ST-T abnormality, PTB-XL NST_"),
        ("STC", "positive", "ST changes, PTB-XL NST_"),
        ("STIAb", "positive", "ST interval abnormal, PTB-XL NST_"),
        ("ISTD", "positive", "inferior ST depression, PTB-XL STD_"),
        ("LQT", "positive", "prolonged QT interval, PTB-XL LNGQT (STTC)"),
        ("AnMIs", "positive", "anterior ischemia, PTB-XL ISCAN/ISCAS (STTC)"),
        ("IIs", "positive", "inferior ischaemia, PTB-XL ISCIN (STTC)"),
        ("LIs", "positive", "lateral ischaemia, PTB-XL ISCLA (STTC)"),
        ("MIs", "positive", "myocardial ischemia, PTB-XL ISC_ (STTC)"),
        ("AMIs", "positive", "acute myocardial ischemia, PTB-XL ISC_ (STTC)"),
        ("CMI", "positive", "chronic myocardial ischemia, PTB-XL ISC_ (STTC)"),
        ("ERe", "ambiguous", "early repolarization; usually a normal variant, no clean PTB-XL counterpart"),
        ("HTV", "ambiguous", "high T-voltage; not an abnormality statement in PTB-XL"),
        ("UAb", "ambiguous", "abnormal U wave; no PTB-XL STTC counterpart"),
    ],
    "HYP": [
        ("LVH", "positive", "left ventricular hypertrophy, PTB-XL LVH"),
        ("RVH", "positive", "right ventricular hypertrophy, PTB-XL RVH"),
        ("VH", "positive", "ventricular hypertrophy, side not stated; PTB-XL HYP"),
        ("LAE", "positive", "left atrial enlargement, PTB-XL LAO/LAE"),
        ("LAH", "positive", "left atrial hypertrophy, PTB-XL LAO/LAE"),
        ("LAA", "positive", "left atrial abnormality, PTB-XL LAO/LAE"),
        ("RAH", "positive", "right atrial hypertrophy, PTB-XL RAO/RAE"),
        ("RAAb", "positive", "right atrial abnormality, PTB-XL RAO/RAE"),
        ("LVHV", "ambiguous", "left ventricular high voltage; a voltage criterion only, not a diagnosis of LVH"),
        ("RAHV", "ambiguous", "right atrial high voltage; a voltage criterion only"),
        ("LVS", "ambiguous", "left ventricular strain; a repolarisation pattern, not hypertrophy itself"),
    ],
}
# AF-family codes other than AF: excluded from the primary AFIB label (counted only in AFIB_AFL).
_AF_OTHER = [("AFAFL", "atrial fibrillation and flutter"), ("CAF", "chronic atrial fibrillation"),
             ("PAF", "paroxysmal atrial fibrillation"), ("RAF", "rapid atrial fibrillation")]
_NSR = ("NSR", "sinus rhythm")
LABELS = ["AFIB", "AFL", "AFIB_AFL", "NORM", "ABN", "CD", "STTC", "HYP"]


def load_dx_tables():
    d = EXT_DIR
    sc = pd.read_csv(d / "dx_mapping_scored.csv")
    un = pd.read_csv(d / "dx_mapping_unscored.csv")
    t = pd.concat([sc.assign(file="dx_mapping_scored.csv"), un.assign(file="dx_mapping_unscored.csv")],
                  ignore_index=True)
    assert t.Abbreviation.is_unique, "abbreviations are not unique across the two Challenge files"
    return t.set_index("Abbreviation")


def mapping_table():
    """Rows: code, name, abbreviation, superclass, role, reason, source_file."""
    t = load_dx_tables()
    rows = []

    def add(abbr, sup, role, reason):
        r = t.loc[abbr]
        rows.append(dict(code=int(r.SNOMEDCTCode), name=r.Dx, abbreviation=abbr, superclass=sup, role=role,
                         reason=reason, source_file=r.file))

    for sup, lst in _SNOMED.items():
        for a, role, why in lst:
            add(a, sup, role, why)
    add(_NSR[0], "NORM", "positive", "sinus rhythm; NORM requires this to be the only diagnosis code of the record")
    for a, why in _AF_OTHER:
        add(a, "AFIB", "ambiguous", f"{why}; record left out of the primary AFIB label, counted in AFIB_AFL")
    for sup, lst in _MAP.items():
        for a, role, why in lst:
            add(a, sup, role, why)
    return pd.DataFrame(rows)


def write_mapping(path=None):
    path = Path(path or EXT_DIR / "label_mapping.csv")
    m = mapping_table()
    m.to_csv(path, index=False)
    return m


# ---------------------------------------------------------------- reading records
_GAIN = re.compile(r"^([-+0-9.eE]+)(?:\(([-+0-9.eE]+)\))?(?:/(\w+))?$")


def parse_header(path):
    """Returns dict(fs, n_samples, leads, gain, baseline, unit_scale, age, sex, dx) from a .hea file."""
    lines = Path(path).read_text(errors="replace").splitlines()
    top = lines[0].split()
    nsig, fs, nsamp = int(top[1]), float(top[2]), int(top[3])
    leads, gain, base, scale = [], [], [], []
    for ln in lines[1:1 + nsig]:
        f = ln.split()
        m = _GAIN.match(f[2])
        g = float(m.group(1)) or 1.0
        adc_zero = float(f[4]) if len(f) > 4 else 0.0
        b = float(m.group(2)) if m.group(2) is not None else adc_zero  # WFDB: baseline defaults to ADC zero
        unit = (m.group(3) or "mV").lower()
        leads.append(f[-1].upper())
        gain.append(g)
        base.append(b)
        scale.append(_UNIT[unit])
    age, sex, dx = np.nan, np.nan, []
    for ln in lines[1 + nsig:]:
        if not ln.startswith("#"):
            continue
        k, _, v = ln[1:].partition(":")
        k, v = k.strip().lower(), v.strip()
        if k == "age":
            try:
                age = float(v)
            except ValueError:
                pass
        elif k == "sex":
            sex = {"male": 0.0, "female": 1.0}.get(v.lower(), np.nan)  # PTB-XL coding: 0 male, 1 female
        elif k in ("dx", "dx:"):
            dx = [int(x) for x in re.findall(r"\d+", v)]
    return dict(fs=fs, n_samples=nsamp, leads=leads, gain=np.array(gain), baseline=np.array(base),
                unit_scale=np.array(scale), age=age, sex=sex, dx=dx)


def read_record(hea_path):
    """-> (signal float32 [1000, 12] mV at 100 Hz or None, info dict with drop reason)."""
    hea_path = Path(hea_path)
    h = parse_header(hea_path)
    info = dict(record=hea_path.stem, fs_orig=h["fs"], n_samples_orig=h["n_samples"], age=h["age"], sex=h["sex"],
                dx=h["dx"], drop=None)
    try:
        order = [h["leads"].index(l.upper()) for l in C.LEADS]
    except ValueError:
        info["drop"] = "lead names do not match the 12 standard leads"
        return None, info
    val = np.asarray(loadmat(str(hea_path.with_suffix(".mat")))["val"], dtype=np.float64)
    if val.shape[0] != len(h["leads"]) or val.shape[1] != h["n_samples"]:
        info["drop"] = f"header/mat shape mismatch {val.shape} vs {(len(h['leads']), h['n_samples'])}"
        return None, info
    if val.shape[1] < 10 * h["fs"]:
        info["drop"] = "shorter than 10 s"
        return None, info
    mv = (val - h["baseline"][:, None]) / h["gain"][:, None] * h["unit_scale"][:, None]  # digital -> mV
    mv = mv[order]  # PTB-XL lead order
    mv = mv[:, : int(round(10 * h["fs"]))]  # first 10 s
    if not np.isfinite(mv).all():
        info["drop"] = "NaN or infinite samples"
        return None, info
    if (np.abs(mv).max(axis=1) == 0).any():
        info["drop"] = "all-zero lead"
        return None, info
    fr = Fraction(C.FS / h["fs"]).limit_denominator(1000)
    x = resample_poly(mv, fr.numerator, fr.denominator, axis=1, padtype="line")  # 500 -> 100 Hz: up 1, down 5
    if x.shape[1] != N_SAMPLES:
        info["drop"] = f"unexpected length {x.shape[1]} after resampling"
        return None, info
    if not np.isfinite(x).all():
        info["drop"] = "NaN or infinite samples after resampling"
        return None, info
    return x.T.astype(np.float32), info


def _read_chunk(paths):
    return [read_record(p) for p in paths]


# ---------------------------------------------------------------- labels
def build_labels(dx_lists):
    """dx_lists: list of lists of SNOMED codes -> DataFrame of label columns (float, NaN = not evaluable)."""
    m = mapping_table()
    code = lambda ab: int(m[(m.abbreviation == ab)].code.iloc[0])
    af, afl, nsr = code("AF"), code("AFL"), code("NSR")
    af_other = {code(a) for a, _ in _AF_OTHER}
    sets = [set(d) for d in dx_lists]
    out = pd.DataFrame(index=range(len(sets)))
    out["AFIB"] = [np.nan if (af not in s and s & af_other) else float(af in s) for s in sets]
    out["AFL"] = [float(afl in s) for s in sets]
    out["AFIB_AFL"] = [float(bool(s & ({af, afl} | af_other))) for s in sets]
    out["NORM"] = [float(s == {nsr}) for s in sets]
    out["ABN"] = 1.0 - out["NORM"]
    for sup in ("CD", "STTC", "HYP"):
        pos = set(m[(m.superclass == sup) & (m.role == "positive")].code)
        amb = set(m[(m.superclass == sup) & (m.role == "ambiguous")].code)
        out[sup] = [1.0 if s & pos else (np.nan if s & amb else 0.0) for s in sets]
    return out


# ---------------------------------------------------------------- build
def build_dataset(name, jobs=2, limit=None, out_dir=None, do_features=True):
    out_dir = Path(out_dir or CACHE_EXT)
    out_dir.mkdir(parents=True, exist_ok=True)
    heas = sorted((RAW_DIR / DATASETS[name]).glob("*/*.hea"))
    if limit:
        rng = np.random.default_rng(0)
        heas = sorted(rng.choice(heas, min(limit, len(heas)), replace=False).tolist())
    print(f"{name}: {len(heas)} headers", flush=True)
    t0 = time.time()
    chunks = [heas[i:i + 100] for i in range(0, len(heas), 100)]
    res = Parallel(n_jobs=jobs)(delayed(_read_chunk)(c) for c in chunks)
    sigs, rows, drops = [], [], []
    for r in res:
        for x, info in r:
            if info["drop"] is None and not info["dx"]:
                info["drop"] = "no Dx code in header"
            if info["drop"] is not None:
                drops.append(dict(record=info["record"], reason=info["drop"]))
                continue
            sigs.append(x)
            rows.append(info)
    X = np.stack(sigs).astype(np.float32)
    assert np.isfinite(X).all()
    meta = pd.DataFrame({
        "record": [r["record"] for r in rows],
        "dataset": name,
        "age": np.array([r["age"] for r in rows], dtype="float32"),
        "sex": np.array([r["sex"] for r in rows], dtype="float32"),
        "fs_orig": [r["fs_orig"] for r in rows],
        "n_samples_orig": [r["n_samples_orig"] for r in rows],
        "dx": [";".join(map(str, r["dx"])) for r in rows],
    })
    meta["age_band"] = meta.age.apply(age_band)
    meta = pd.concat([meta, build_labels([r["dx"] for r in rows])], axis=1)
    np.save(out_dir / f"{name}_X100.npy", X)
    meta.to_parquet(out_dir / f"{name}_meta.parquet", index=False)
    dl = pd.DataFrame(drops, columns=["record", "reason"])
    dl.to_csv(out_dir / f"{name}_drop_log.csv", index=False)
    print(f"{name}: kept {len(meta)}, dropped {len(dl)} {dl.reason.value_counts().to_dict()} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if do_features:
        import features as FT
        t1 = time.time()
        fch = [np.array(X[i:i + 200]) for i in range(0, len(X), 200)]
        fr = Parallel(n_jobs=jobs)(delayed(FT._chunk)(c) for c in fch)
        F = pd.DataFrame(np.concatenate(fr), columns=FT.feature_columns())
        F.insert(0, "record", meta.record.values)
        F.to_parquet(out_dir / f"{name}_features.parquet", index=False)
        print(f"{name}: features {F.shape} in {time.time() - t1:.0f}s, NaN frac "
              f"{F.iloc[:, 1:].isna().mean().mean():.4f}", flush=True)
    return meta, dl


def summarise(name, meta, dl, n_listed):
    s = dict(dataset=name, n_headers=int(n_listed), n_kept=int(len(meta)), n_dropped=int(len(dl)),
             dropped_by_reason=dl.reason.value_counts().to_dict(),
             female_frac=float((meta.sex == 1).mean()), age_median=float(meta.age.median()),
             age_missing=int(meta.age.isna().sum()), sex_missing=int(meta.sex.isna().sum()),
             age_band_counts={b: int((meta.age_band == b).sum()) for b in C.AGE_BANDS},
             fs_orig=meta.fs_orig.value_counts().to_dict())
    s["labels"] = {c: dict(n_pos=int((meta[c] == 1).sum()), n_neg=int((meta[c] == 0).sum()),
                           n_excluded=int(meta[c].isna().sum())) for c in LABELS}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="random subset of records (testing)")
    ap.add_argument("--out-dir", default=None, help="cache folder (default data/external/cache)")
    ap.add_argument("--no-features", action="store_true")
    a = ap.parse_args()
    a.jobs = min(a.jobs, 4)
    mp = write_mapping(Path(a.out_dir) / "label_mapping.csv" if a.out_dir else None)
    print(f"label mapping: {len(mp)} rows")
    summ = {}
    for name in a.dataset:
        n_listed = len(list((RAW_DIR / DATASETS[name]).glob("*/*.hea")))
        meta, dl = build_dataset(name, a.jobs, a.limit, a.out_dir, not a.no_features)
        summ[name] = summarise(name, meta, dl, n_listed if not a.limit else a.limit)
    out = Path(a.out_dir or CACHE_EXT) / ("external_summary.json" if not a.limit else "external_summary_test.json")
    allsumm = json.load(open(out)) if out.exists() else {}
    allsumm.update(json.loads(json.dumps(summ, default=str)))  # keep the other dataset's entry
    with open(out, "w") as f:
        json.dump(allsumm, f, indent=1)
    if not a.limit and not a.out_dir:  # copy that make_numbers.py reads (the cache is not part of the release)
        (C.RESULTS_DIR / "external").mkdir(parents=True, exist_ok=True)
        with open(C.RESULTS_DIR / "external" / "external_data_summary.json", "w") as f:
            json.dump(allsumm, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "labels"} for k, v in summ.items()}, indent=1,
                     default=str))
    for k, v in summ.items():
        print(k, {c: v["labels"][c]["n_pos"] for c in LABELS})


if __name__ == "__main__":
    main()
