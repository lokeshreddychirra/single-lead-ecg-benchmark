"""Run the experiment grid. Resumable: a run is skipped when its metrics.json exists.

  python run_all.py                      # full default grid (see config.DEFAULT_GRID)
  python run_all.py --dry-run            # list what would run
  python run_all.py --models xresnet1d --setups 12lead leadI --seeds 0 1
  python run_all.py --grid my_grid.json  # {"model": {"setups": [...], "seeds": [...]}, ...}
  python run_all.py --jobs 2 --threads 5 # two runs in parallel, 5 torch threads each
  python run_all.py --smoke              # tiny end-to-end test into results_smoke/ and figures_smoke/

Each run executes `train.py` in its own process; stdout/stderr go to results/logs/<run>.log.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import config as C

HERE = Path(__file__).resolve().parent


def build_jobs(grid, models=None, setups=None, seeds=None):
    jobs = []
    for model, spec in grid.items():
        if models and model not in models:
            continue
        for setup in spec["setups"]:
            if setups and setup not in setups:
                continue
            for seed in spec["seeds"]:
                if seeds is not None and seed not in seeds:
                    continue
                jobs.append((setup, model, seed))
    # deep models first (longest), lightgbm last
    jobs.sort(key=lambda j: (j[1] == "lgbm", C.MODELS.index(j[1]), j[2], list(C.SETUPS).index(j[0])))
    return jobs


def run_one(job, results_dir, logs_dir, threads, extra, env):
    setup, model, seed = job
    name = C.run_name(*job)
    if (results_dir / name / "metrics.json").exists():
        return name, "skipped", 0.0
    cmd = [sys.executable, str(HERE / "train.py"), "--setup", setup, "--model", model, "--seed", str(seed),
           "--threads", str(threads)] + extra
    t = time.time()
    with open(logs_dir / f"{name}.log", "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE), env=env)
    return name, ("ok" if rc == 0 else f"FAILED rc={rc}"), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", help="JSON grid file overriding the default grid")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--setups", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--jobs", type=int, default=1, help="parallel runs")
    ap.add_argument("--threads", type=int, default=C.TRAIN_DEFAULTS["threads"], help="threads per run")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="run aggregate.py when finished")
    a = ap.parse_args()

    env = dict(os.environ)
    extra = []
    if a.smoke:
        env["ECG_RESULTS_DIR"] = str(C.ROOT / "results_smoke")
        env["ECG_FIGURES_DIR"] = str(C.ROOT / "figures_smoke")
        extra += ["--smoke", "--epochs", "1", "--n-boot", "50"]
    elif a.epochs:
        extra += ["--epochs", str(a.epochs)]
    results_dir = Path(env.get("ECG_RESULTS_DIR", C.RESULTS_DIR))
    grid = json.load(open(a.grid)) if a.grid else C.DEFAULT_GRID
    if a.smoke and not a.grid:
        grid = {m: {"setups": list(C.SETUPS), "seeds": [0]} for m in C.MODELS}
    jobs = build_jobs(grid, a.models, a.setups, a.seeds)
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (results_dir / C.run_name(*j) / "metrics.json").exists()]
    print(f"{len(jobs)} runs in grid, {len(todo)} to do, {len(jobs) - len(todo)} already finished", flush=True)
    if a.dry_run:
        for j in todo:
            print("  ", C.run_name(*j))
        return
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run_one, j, results_dir, logs_dir, a.threads, extra, env) for j in jobs]
        for f in futs:
            name, status, dt = f.result()
            print(f"[{time.time() - t0:7.0f}s] {name}: {status} ({dt:.0f}s)", flush=True)
    if a.aggregate or a.smoke:
        cmd = [sys.executable, str(HERE / "aggregate.py")]
        subprocess.call(cmd, cwd=str(HERE), env=env)


if __name__ == "__main__":
    main()
