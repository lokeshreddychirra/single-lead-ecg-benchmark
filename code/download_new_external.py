"""Downloader and SHA-256 check for the two further external datasets of the first revision.

  python -I download_new_external.py --dataset cinc2017 ptbdb
  python -I download_new_external.py --dataset ptbdb --verify-only

  cinc2017  PhysioNet/CinC Challenge 2017 v1.0.0, training2017.zip (AliveCor single lead, 300 Hz) and its REFERENCE.csv
            -> data/external/cinc2017/
  ptbdb     PTB Diagnostic ECG Database v1.0.0, every file under https://physionet.org/files/ptbdb/1.0.0/
            -> data/external/ptbdb/

Downloaded files are untrusted data: they are written as bytes, hashed, and (for the zip) unpacked with a path check;
nothing from the downloaded folders is imported or executed. Checksums come from PhysioNet:
  ptbdb       SHA256SUMS.txt of the database (every file)
  cinc2017    the project has no top-level SHA256SUMS.txt (HTTP 404). The training/ folder has its own SHA256SUMS, which
              covers every record file and REFERENCE.csv but not the zip; so the extracted record files are checked
              against it, and the SHA-256 of the zip itself is recorded without a published reference value.
A summary is written to <dataset folder>/download_verification.json.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

EXT = C.ROOT / "data" / "external"
UA = "ecg-external-validation-downloader/1.0"
CINC_BASE = "https://physionet.org/files/challenge-2017/1.0.0/"
PTB_BASE = "https://physionet.org/files/ptbdb/1.0.0/"
_LINK = re.compile(r'<a href="([^"?]+)">[^<]*</a>[ \t]+\S+[ \t]+\S+[ \t]+(\S+)')
_sess = requests.Session()
_sess.headers["User-Agent"] = UA


def get(url, tries=6, **kw):
    err = None
    for k in range(tries):
        try:
            r = _sess.get(url, timeout=120, **kw)
            if r.status_code == 200:
                return r
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = repr(e)
        time.sleep(min(60, 2 ** (k + 1)))
    raise RuntimeError(f"giving up on {url}: {err}")


def looks_like_html(b):
    h = b[:300].lstrip().lower()
    return h.startswith(b"<!doctype") or h.startswith(b"<html") or b"<title>" in h


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sums(text):
    sums = {}
    for line in text.splitlines():
        p = line.split(None, 1)
        if len(p) == 2 and re.fullmatch(r"[0-9a-f]{64}", p[0]):
            sums[p[1].strip().lstrip("*")] = p[0]
    return sums


def list_dir(base, rel):
    r = get(base + rel)
    assert "Index of" in r.text[:400], f"unexpected listing for {rel}"
    dirs, files = [], {}
    for name, size in _LINK.findall(r.text):
        if name.startswith("..") or name.startswith("/"):
            continue
        if name.endswith("/"):
            dirs.append(name)
        elif size.isdigit():
            files[name] = int(size)
    return dirs, files


def fetch(base, rel, dest, size=None):
    """Download one file to dest (skipped when already there with the right size)."""
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for k in range(5):
        with _sess.get(base + rel, timeout=120, stream=True) as r:
            if r.status_code != 200 or "text/html" in r.headers.get("Content-Type", "").lower():
                time.sleep(2 ** (k + 1))
                continue
            n = 0
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    n += len(chunk)
        if size is not None and n != size:
            time.sleep(2 ** (k + 1))
            continue
        part.replace(dest)
        return "ok"
    raise RuntimeError(f"bad response for {rel}")


# ----------------------------------------------------------------------------- Challenge 2017
def run_cinc2017(verify_only=False):
    out = EXT / "cinc2017"
    out.mkdir(parents=True, exist_ok=True)
    _, top = list_dir(CINC_BASE, "")
    _, trn = list_dir(CINC_BASE, "training/")
    z_size = top["training2017.zip"]
    ref_size = trn["REFERENCE.csv"]
    if not verify_only:
        fetch(CINC_BASE, "training2017.zip", out / "training2017.zip", z_size)
        fetch(CINC_BASE, "training/REFERENCE.csv", out / "REFERENCE.csv", ref_size)
        fetch(CINC_BASE, "training/SHA256SUMS", out / "SHA256SUMS_training", trn["SHA256SUMS"])
        fetch(CINC_BASE, "training/RECORDS", out / "RECORDS", trn["RECORDS"])
    zp = out / "training2017.zip"
    sums = load_sums((out / "SHA256SUMS_training").read_text())
    res = dict(source=CINC_BASE, zip_size_listed=z_size, zip_size_on_disk=zp.stat().st_size,
               zip_sha256=sha256_file(zp),
               zip_checksum_note="PhysioNet publishes no SHA-256 for the zip (project SHA256SUMS.txt returns 404, "
                                 "training/SHA256SUMS covers the record files and REFERENCE.csv only)")
    ref = out / "REFERENCE.csv"
    exp = sums.get("REFERENCE.csv")
    res["reference_csv_sha256"] = sha256_file(ref)
    res["reference_csv_sha256_match"] = (exp == res["reference_csv_sha256"])
    dest = out / "extracted"
    n_members = n_ok = n_bad = n_nosum = n_missing = 0
    with zipfile.ZipFile(zp) as z:
        names = [i for i in z.infolist() if not i.is_dir()]
        for i in names:  # path check before anything is written
            p = Path(i.filename)
            assert not p.is_absolute() and ".." not in p.parts, f"unsafe zip member {i.filename}"
        if not verify_only and not dest.exists():
            z.extractall(dest)
        n_members = len(names)
        # members are 'training2017/<name>'; the folder SHA256SUMS lists '<A00>/A00001.mat' etc. and top-level files
        by_base = {Path(k).name: v for k, v in sums.items()}
        bad, nosum_names = [], []
        for i in names:
            f = dest / i.filename
            if not f.exists():
                n_missing += 1
                continue
            e = by_base.get(f.name)
            if e is None:
                n_nosum += 1
                nosum_names.append(i.filename)
                continue
            if sha256_file(f) == e:
                n_ok += 1
            else:
                n_bad += 1
                bad.append(i.filename)
    zref = dest / "training2017" / "REFERENCE.csv"
    canon = dict(l.strip().split(",") for l in ref.read_text().split())
    canon = {k.split("/")[-1]: v for k, v in canon.items()}
    inzip = dict(l.strip().split(",") for l in zref.read_text().split())
    res["zip_reference_csv_labels_differing_from_published_training_REFERENCE_csv"] = sum(
        canon[k] != inzip.get(k) for k in canon)
    res["label_file_used"] = "REFERENCE.csv downloaded from training/ (SHA-256 matches training/SHA256SUMS)"
    res["no_checksum_entry_examples"] = nosum_names[:5]
    res.update(zip_members=n_members, extracted_sha256_match=n_ok, extracted_sha256_mismatch=n_bad,
               extracted_no_checksum_entry=n_nosum, extracted_missing=n_missing, mismatch_examples=bad[:5],
               n_mat=sum(1 for i in names if i.filename.endswith(".mat")),
               n_hea=sum(1 for i in names if i.filename.endswith(".hea")))
    (out / "download_verification.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- PTB Diagnostic
def run_ptbdb(verify_only=False, threads=6):
    out = EXT / "ptbdb"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "SHA256SUMS.txt").exists():
        r = get(PTB_BASE + "SHA256SUMS.txt")
        assert not looks_like_html(r.content)
        (out / "SHA256SUMS.txt").write_bytes(r.content)
    sums = load_sums((out / "SHA256SUMS.txt").read_text())
    dirs, files = list_dir(PTB_BASE, "")
    manifest = {n: s for n, s in files.items()}
    for d in dirs:
        sub, f2 = list_dir(PTB_BASE, d)
        assert not sub
        manifest.update({d + n: s for n, s in f2.items()})
    print(f"ptbdb: {len(manifest)} files in listing, {sum(manifest.values()):,} bytes, {len(sums)} checksum entries",
          flush=True)
    if not verify_only:
        todo = [(rel, s) for rel, s in sorted(manifest.items()) if rel != "SHA256SUMS.txt"]
        done = fail = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = {ex.submit(fetch, PTB_BASE, rel, out / rel, s): rel for rel, s in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                try:
                    fu.result()
                    done += 1
                except Exception as e:
                    fail += 1
                    print("FAILED", futs[fu], e, flush=True)
                if k % 200 == 0:
                    print(f"ptbdb: {k}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)
    missing, bad_size, bad_hash, no_sum, total = [], [], [], 0, 0
    for rel, s in sorted(manifest.items()):
        f = out / rel
        if not f.exists():
            missing.append(rel)
            continue
        if f.stat().st_size != s:
            bad_size.append(rel)
            continue
        total += s
        if rel == "SHA256SUMS.txt":
            continue
        e = sums.get(rel)
        if e is None:
            no_sum += 1
            continue
        if sha256_file(f) != e:
            bad_hash.append(rel)
    res = dict(source=PTB_BASE, files_listed=len(manifest), checksum_entries=len(sums),
               checksum_entries_not_in_listing=len(set(sums) - set(manifest)),
               files_missing=len(missing), size_mismatch=len(bad_size), sha256_mismatch=len(bad_hash),
               no_checksum_entry=no_sum, bytes_verified=total,
               n_hea=sum(1 for r in manifest if r.endswith(".hea")), n_dat=sum(1 for r in manifest if r.endswith(".dat")),
               n_xyz=sum(1 for r in manifest if r.endswith(".xyz")),
               not_listed_in_checksums=sorted(r for r in manifest if r not in sums)[:10])
    (out / "download_verification.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", choices=["cinc2017", "ptbdb"], required=True)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if "cinc2017" in a.dataset:
        run_cinc2017(a.verify_only)
    if "ptbdb" in a.dataset:
        run_ptbdb(a.verify_only, a.threads)


if __name__ == "__main__":
    main()
