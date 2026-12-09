"""Resumable downloader for the external-validation ECG data (PhysioNet/CinC Challenge 2021 v1.0.3).

  python download_external.py                 download georgia and chapman_shaoxing (.hea and .mat only)
  python download_external.py --verify-only   only check sizes and SHA-256 of what is on disk

Files land in data/external/challenge2021/<subset>/<subfolder>/. The directory listings give the
expected size of every file; a file already on disk with the right size is skipped. Each response
is checked for an HTML error page and for the expected size, written to a .part file and renamed.
After the download every file is hashed and compared with the project's SHA256SUMS.txt.
Downloaded files are treated as untrusted data and are only ever read as bytes here.
"""
import argparse
import csv
import hashlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
SUBSETS = ["georgia", "chapman_shaoxing"]
EXPECTED_RECORDS = {"georgia": 10344, "chapman_shaoxing": 10247}
OUT = C.ROOT / "data" / "external" / "challenge2021"
UA = "ecg-external-validation-downloader/1.0"
EXTS = (".hea", ".mat")
_LINK = re.compile(r'<a href="([^"?]+)">[^<]*</a>[ \t]+\S+[ \t]+\S+[ \t]+(\S+)')
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = UA
    return _local.s


def get(url, tries=6, **kw):
    """GET with exponential back-off. Raises after the last try."""
    err = None
    for k in range(tries):
        try:
            r = session().get(url, timeout=60, **kw)
            if r.status_code == 200:
                return r
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = repr(e)
        time.sleep(min(60, 2 ** (k + 1)))
    raise RuntimeError(f"giving up on {url}: {err}")


def list_dir(rel):
    """Parse one Apache-style index page. Returns (subdirs, {filename: size})."""
    r = get(BASE + rel)
    if "Index of" not in r.text[:400]:
        raise RuntimeError(f"unexpected listing page for {rel}")
    dirs, files = [], {}
    for name, size in _LINK.findall(r.text):
        if name.startswith("..") or name.startswith("/"):
            continue
        if name.endswith("/"):
            dirs.append(name)
        elif size.isdigit():
            files[name] = int(size)
    return dirs, files


def build_manifest(subset):
    """All .hea/.mat files of a subset with expected sizes: list of (relpath, size)."""
    top = f"training/{subset}/"
    dirs, files = list_dir(top)
    items = [(top + n, s) for n, s in files.items() if n.endswith(EXTS)]
    for d in dirs:
        sub, f2 = list_dir(top + d)
        assert not sub, f"unexpected nested folder in {top + d}"
        items += [(top + d + n, s) for n, s in f2.items() if n.endswith(EXTS)]
    return sorted(items)


def looks_like_html(b):
    h = b[:300].lstrip().lower()
    return h.startswith(b"<!doctype") or h.startswith(b"<html") or b"<title>" in h


def fetch_one(rel, size):
    dest = OUT / rel.replace("training/", "", 1)
    if dest.exists() and dest.stat().st_size == size:
        return "skip", size
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for k in range(5):
        r = get(BASE + rel)
        b = r.content
        if looks_like_html(b) or "text/html" in r.headers.get("Content-Type", "").lower():
            time.sleep(2 ** (k + 1))
            continue
        if len(b) != size:
            time.sleep(2 ** (k + 1))
            continue
        part.write_bytes(b)
        part.replace(dest)
        return "ok", size
    raise RuntimeError(f"bad response for {rel} after retries")


def download(subsets, threads):
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for s in subsets:
        m = build_manifest(s)
        manifests[s] = m
        with open(OUT / f"manifest_{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "size"])
            w.writerows(m)
        n_rec = sum(1 for p, _ in m if p.endswith(".hea"))
        print(f"{s}: {len(m)} files, {n_rec} records, {sum(z for _, z in m):,} bytes in listing", flush=True)
    for s in subsets:
        todo = manifests[s]
        done = skipped = failed = 0
        nbytes = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = {ex.submit(fetch_one, p, z): p for p, z in todo}
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    st, z = fu.result()
                    if st == "ok":
                        done += 1
                        nbytes += z
                    else:
                        skipped += 1
                except Exception as e:  # keep going; the summary and re-run handle stragglers
                    failed += 1
                    print("FAILED", futs[fu], e, flush=True)
                if i % 1000 == 0:
                    print(f"{s}: {i}/{len(todo)} downloaded {done} skipped {skipped} failed {failed} "
                          f"{nbytes / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
        print(f"{s}: finished, downloaded {done}, skipped {skipped}, failed {failed}", flush=True)
    return manifests


def load_sums(path):
    sums = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split(None, 1)
            if len(p) == 2 and re.fullmatch(r"[0-9a-f]{64}", p[0]):
                sums[p[1].strip().lstrip("*")] = p[0]
    return sums


def fetch_sums():
    p = OUT / "SHA256SUMS.txt"
    if not p.exists():
        r = get(BASE + "SHA256SUMS.txt")
        if looks_like_html(r.content):
            raise RuntimeError("SHA256SUMS.txt looks like an HTML page")
        p.write_bytes(r.content)
    return load_sums(p)


def verify(subsets, manifests=None):
    """Check presence, size and SHA-256 of every expected file. Returns a summary dict."""
    sums = fetch_sums()
    out = {}
    for s in subsets:
        m = manifests[s] if manifests else build_manifest(s)
        missing, bad_size, bad_hash, no_sum, total = [], [], [], 0, 0
        for rel, size in m:
            f = OUT / rel.replace("training/", "", 1)
            if not f.exists():
                missing.append(rel)
                continue
            if f.stat().st_size != size:
                bad_size.append(rel)
                continue
            total += size
            exp = sums.get(rel)
            if exp is None:
                no_sum += 1
                continue
            if hashlib.sha256(f.read_bytes()).hexdigest() != exp:
                bad_hash.append(rel)
        n_hea = sum(1 for p, _ in m if p.endswith(".hea"))
        n_mat = sum(1 for p, _ in m if p.endswith(".mat"))
        out[s] = dict(records_expected=EXPECTED_RECORDS[s], hea_listed=n_hea, mat_listed=n_mat,
                      files_missing=len(missing), size_mismatch=len(bad_size), sha256_mismatch=len(bad_hash),
                      no_checksum_entry=no_sum, bytes_verified=total)
        print(s, out[s], flush=True)
        for lst, nm in ((missing, "missing"), (bad_size, "size"), (bad_hash, "hash")):
            for x in lst[:5]:
                print("  ", nm, x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4, help="parallel downloads (max 4)")
    ap.add_argument("--subsets", nargs="+", default=SUBSETS, choices=SUBSETS)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    a.threads = max(1, min(4, a.threads))
    manifests = None
    if not a.verify_only:
        manifests = download(a.subsets, a.threads)
    if not a.no_verify:
        import json
        res = verify(a.subsets, manifests)
        with open(OUT / "download_verification.json", "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
