"""Validation of the DeLong implementation and the fast metric primitives.

  python test_delong.py

Checks: (1) AUC equals sklearn; (2) DeLong covariance equals a naive O(m*n) implementation of the
original DeLong et al. (1988) definition (placement values / structural components); (3) a hand-worked
tiny example; (4) type-I error close to 5% for two noisy scores of equal quality; (5) power > 0.9
for a clearly better score; (6) fast auroc/auprc/sens@spec/ECE agree with sklearn / manual versions.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

import evaluate as E


def naive_delong(y, S):
    """Direct implementation of DeLong (1988): V10 / V01 placement values with the
    kernel psi(x,y) = 1 (x>y), 0.5 (x==y), 0 (x<y)."""
    y = np.asarray(y)
    pos, neg = S[:, y == 1], S[:, y == 0]
    k, m, n = S.shape[0], pos.shape[1], neg.shape[1]
    psi = lambda a, b: (a > b) + 0.5 * (a == b)
    V10 = np.zeros((k, m))
    V01 = np.zeros((k, n))
    for r in range(k):
        for i in range(m):
            V10[r, i] = np.mean([psi(pos[r, i], neg[r, j]) for j in range(n)])
        for j in range(n):
            V01[r, j] = np.mean([psi(pos[r, i], neg[r, j]) for i in range(m)])
    aucs = V10.mean(1)
    S10 = np.cov(V10)
    S01 = np.cov(V01)
    return aucs, np.atleast_2d(S10) / m + np.atleast_2d(S01) / n


def main():
    rng = np.random.default_rng(0)
    # (1)+(2) random data with ties
    for trial in range(5):
        n = 80
        y = (rng.random(n) < 0.35).astype(int)
        base = y * 0.8 + rng.normal(size=n)
        S = np.vstack([np.round(base + rng.normal(scale=0.5, size=n), 1),
                       np.round(base + rng.normal(scale=1.0, size=n), 1)])
        a1, c1 = E._structural(y, S)
        a2, c2 = naive_delong(y, S)
        assert np.allclose(a1, a2), (a1, a2)
        assert np.allclose(c1, c2, atol=1e-12), (c1, c2)
        assert np.allclose(a1, [roc_auc_score(y, S[0]), roc_auc_score(y, S[1])])
    print("OK: AUC == sklearn, covariance == naive DeLong definition (5 random data sets with ties)")
    # (3) hand-worked example: y=[0,0,1,1], s=[.1,.4,.35,.8] -> AUC 0.75; V10=[0.5,1.0], V01=[1.0,0.5]
    y3 = np.array([0, 0, 1, 1])
    s3 = np.array([[0.1, 0.4, 0.35, 0.8]])
    a, cov = E._structural(y3, s3)
    assert abs(a[0] - 0.75) < 1e-12
    expected = np.var([0.5, 1.0], ddof=1) / 2 + np.var([1.0, 0.5], ddof=1) / 2 
    assert abs(cov[0, 0] - expected) < 1e-12, (cov, expected)
    print("OK: hand-worked 4-sample example (AUC 0.75, var %.5f)" % cov[0, 0])
    # (4) null calibration
    rej, N = 0, 400
    for _ in range(N):
        n = 300
        y = (rng.random(n) < 0.3).astype(int)
        z = y * 0.9 + rng.normal(size=n)  # shared signal
        s1 = z + rng.normal(scale=0.7, size=n)
        s2 = z + rng.normal(scale=0.7, size=n)
        rej += E.delong_test(y, s1, s2)["p"] < 0.05
    rate = rej / N
    assert 0.02 < rate < 0.09, rate
    print(f"OK: type-I error {rate:.3f} over {N} null simulations (target 0.05)")
    # (5) power
    rej = 0
    for _ in range(200):
        n = 300
        y = (rng.random(n) < 0.3).astype(int)
        z = y * 1.2 + rng.normal(size=n)
        rej += E.delong_test(y, z, z * 0.0 + rng.normal(size=n))["p"] < 0.05
    assert rej / 200 > 0.9
    print(f"OK: power {rej / 200:.2f} for clearly different scores")
    # (6) primitives
    y = (rng.random(500) < 0.2).astype(int)
    s = rng.normal(size=500) + y
    assert abs(E.auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert abs(E.auprc(y, s) - average_precision_score(y, s)) < 1e-12
    fpr, tpr, _ = roc_curve(y, s)
    assert abs(E.sens_at_spec(y, s, 0.9) - tpr[fpr <= 0.1].max()) < 1e-12
    p = E.sigmoid(s)
    mp, fp, cnt = E.reliability(y, p)
    ece_manual = np.nansum(np.abs(mp - fp) * cnt) / len(y)
    assert abs(E.ece_score(y, p) - ece_manual) < 1e-12
    thr = E.best_f1_threshold(y, s)
    cand = [E.f1_at(y, s, t) for t in np.unique(s)]
    assert abs(E.f1_at(y, s, thr) - max(cand)) < 1e-12
    print("OK: fast auroc/auprc/sens@90spec/ECE/F1-threshold agree with sklearn / brute force")


if __name__ == "__main__":
    main()
