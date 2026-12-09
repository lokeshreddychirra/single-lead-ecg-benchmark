"""Train one (setup, model, seed) run, save predictions, then evaluate.

  python train.py --setup leadI --model xresnet1d --seed 0
Models: xresnet1d | inception | hybrid | lgbm
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import config as C
import data as D
import models as M


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_logits(model, X, bs=512):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + bs])).numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out).astype(np.float32)


def macro_auc(y, z):
    a = []
    for j in range(y.shape[1]):
        if 0 < y[:, j].sum() < len(y):
            a.append(roc_auc_score(y[:, j], z[:, j]))
    return float(np.mean(a))


def save_preds(path, split, z, meta):
    np.savez_compressed(
        path, ecg_id=meta.ecg_id.values, patient_id=meta.patient_id.values, y=meta[C.CLASSES].values.astype(np.uint8),
        logits=z.astype(np.float32), probs=(1 / (1 + np.exp(-z.astype(np.float64)))).astype(np.float32),
        age=meta.age.values, age_band=meta.age_band.values.astype("U8"), sex=meta.sex.values.astype(np.int8),
        classes=np.array(C.CLASSES))


def latency_ms(model, x1, n=100):
    """Median single-ECG CPU latency (batch 1, 1 thread)."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    xt = torch.from_numpy(x1[:1])
    ts = []
    with torch.no_grad():
        for i in range(n + 10):
            t = time.perf_counter()
            model(xt)
            if i >= 10:
                ts.append(time.perf_counter() - t)
    torch.set_num_threads(prev)
    return float(np.median(ts) * 1000)


def train_deep(a, splits, run_dir):
    set_seed(a.seed)
    torch.set_num_threads(a.threads)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Xtr, ytr = tr["X"], tr["y"]
    model = M.build_model(a.model, Xtr.shape[1])
    n_params = M.count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    n = len(Xtr)
    spe = int(np.ceil(n / a.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * spe, pct_start=0.3)
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(a.seed)
    best, best_ep, best_state, bad = -1, -1, None, 0
    log = []
    t_train = time.time()
    for ep in range(a.epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(spe):
            b = perm[i * a.batch_size:(i + 1) * a.batch_size]
            xb = torch.from_numpy(Xtr[b])
            if a.amp_aug > 0:  # mild per-record amplitude jitter
                xb = xb * torch.from_numpy(rng.uniform(1 - a.amp_aug, 1 + a.amp_aug, (len(b), 1, 1)).astype(np.float32))
            yb = torch.from_numpy(ytr[b])
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        zv = predict_logits(model, va["X"])
        auc = macro_auc(va["y"], zv)
        dt = time.time() - t0
        log.append(dict(epoch=ep, train_loss=tot / n, val_macro_auroc=auc, epoch_time_s=dt, lr=sched.get_last_lr()[0]))
        print(f"ep {ep + 1}/{a.epochs} loss {tot / n:.4f} val_auc {auc:.4f} time {dt:.1f}s", flush=True)
        if auc > best:
            best, best_ep, bad = auc, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True)
                break
    train_time = time.time() - t_train
    model.load_state_dict(best_state)
    torch.save(best_state, run_dir / "model.pt")
    zv, zt = predict_logits(model, va["X"]), predict_logits(model, te["X"])
    info = dict(n_params=n_params, epochs_run=len(log), best_epoch=best_ep + 1, best_val_macro_auroc=best,
                train_time_s=train_time, mean_epoch_time_s=float(np.mean([l["epoch_time_s"] for l in log])),
                latency_ms_1thread=latency_ms(model, te["X"]), threads=a.threads,
                hyper=dict(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
                           patience=a.patience, amp_aug=a.amp_aug))
    with open(run_dir / "train_log.json", "w") as f:
        json.dump(log, f, indent=1)
    return zv, zt, info


def train_lgbm(a, splits, run_dir):
    import lightgbm as lgb
    import pandas as pd
    import features as FT
    cols = FT.columns_for_setup(a.setup)
    feats = pd.read_parquet(C.CACHE_DIR / "features.parquet").set_index("ecg_id")

    def get(s):
        return feats.loc[splits[s]["meta"].ecg_id.values, cols].values.astype(np.float32)

    Xtr, Xva, Xte = get("train"), get("val"), get("test")
    t0 = time.time()
    zv = np.zeros((len(Xva), 6), np.float32)
    zt = np.zeros((len(Xte), 6), np.float32)
    best_iters = []
    for j in range(6):
        clf = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=a.seed, n_jobs=a.threads,
            verbose=-1)
        clf.fit(Xtr, splits["train"]["y"][:, j], eval_set=[(Xva, splits["val"]["y"][:, j])], eval_metric="auc",
                callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
        best_iters.append(int(clf.best_iteration_))
        zv[:, j] = clf.predict(Xva, raw_score=True)
        zt[:, j] = clf.predict(Xte, raw_score=True)
        if j == 0:
            t1 = time.time()
            clf.predict(Xte[:1], raw_score=True)
    train_time = time.time() - t0
    info = dict(n_params=int(sum(best_iters)), n_params_note="total boosted trees over the 6 binary models",
                best_iterations=best_iters, n_features=len(cols), train_time_s=train_time,
                best_val_macro_auroc=macro_auc(splits["val"]["y"], zv), threads=a.threads, hyper=dict(
                    learning_rate=0.05, num_leaves=31, colsample_bytree=0.5, subsample=0.8))
    return zv, zt, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, choices=list(C.SETUPS))
    ap.add_argument("--model", required=True, choices=C.MODELS)
    ap.add_argument("--seed", type=int, default=0)
    d = C.TRAIN_DEFAULTS
    ap.add_argument("--epochs", type=int, default=d["epochs"])
    ap.add_argument("--batch-size", type=int, default=d["batch_size"])
    ap.add_argument("--lr", type=float, default=d["lr"])
    ap.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    ap.add_argument("--patience", type=int, default=d["patience"])
    ap.add_argument("--threads", type=int, default=d["threads"])
    ap.add_argument("--amp-aug", type=float, default=0.1)
    ap.add_argument("--smoke", action="store_true", help="tiny subset for pipeline testing")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.smoke and "ECG_RESULTS_DIR" not in os.environ:
        C.RESULTS_DIR = C.ROOT / "results_smoke"  # never mix smoke runs into results/
    run_dir = C.RESULTS_DIR / C.run_name(a.setup, a.model, a.seed)
    if (run_dir / "metrics.json").exists() and not a.force:
        print("exists, skipping", run_dir)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    splits = D.load_splits(a.setup, smoke=a.smoke)
    print({k: len(v["X"]) for k, v in splits.items() if k != "norm"}, flush=True)
    if a.model == "lgbm":
        zv, zt, info = train_lgbm(a, splits, run_dir)
    else:
        zv, zt, info = train_deep(a, splits, run_dir)
    save_preds(run_dir / "preds_val.npz", "val", zv, splits["val"]["meta"])
    save_preds(run_dir / "preds_test.npz", "test", zt, splits["test"]["meta"])
    info.update(setup=a.setup, model=a.model, seed=a.seed, smoke=a.smoke, torch=torch.__version__,
                n_train=len(splits["train"]["X"]), n_val=len(splits["val"]["X"]), n_test=len(splits["test"]["X"]),
                norm="per-lead z-score, train-set statistics")
    with open(run_dir / "run_info.json", "w") as f:
        json.dump(info, f, indent=1)
    import evaluate as E
    E.evaluate_run(run_dir, n_boot=a.n_boot)
    print("done", run_dir, flush=True)


if __name__ == "__main__":
    main()
