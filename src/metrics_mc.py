"""3-class metrics with subject-level bootstrap CIs, class-bias calibration, DeLong, Holm (PLAN.md 0.6).

Rows go to results/metrics.csv with the same contract as the binary pipeline (task="cn_mci_ad"),
plus derived pairwise rows (task="cn_ad" / "cn_mci" / "mci_ad", metric="auroc").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from metrics import RES, append_metrics  # noqa: F401  (re-exported)

CLASSES = ["CN", "MCI", "AD"]
PAIRS = {"cn_ad": (0, 2), "cn_mci": (0, 1), "mci_ad": (1, 2)}


# ----------------------------------------------------------------------------- calibration
def fit_temperature_mc(out: np.ndarray, y: np.ndarray, head: str) -> float:
    from mc_common import probs_from_out
    ts = np.exp(np.linspace(np.log(0.25), np.log(4), 61))
    nll = [-np.log(probs_from_out(out, head, t)[np.arange(len(y)), y]).mean() for t in ts]
    return float(ts[int(np.argmin(nll))])


def apply_bias(P: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (np.log(P) + bias).argmax(1)


def fit_bias(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Class-log-prior offsets (bias[0]=0) maximising balanced accuracy on validation (grid search)."""
    grid = np.linspace(-1.5, 1.5, 31)
    best, bb = -1, np.zeros(3)
    for b1 in grid:
        for b2 in grid:
            b = np.array([0.0, b1, b2])
            s = balanced_accuracy_score(y, apply_bias(P, b))
            if s > best + 1e-9 or (abs(s - best) < 1e-9 and np.abs(b).sum() < np.abs(bb).sum()):
                best, bb = s, b
    return bb


# ----------------------------------------------------------------------------- metrics
def ece_top(y, P, bins: int = 15) -> float:
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs((pred[idx == b] == y[idx == b]).mean() - conf[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def pair_score(P: np.ndarray, a: int, b: int) -> np.ndarray:
    Pc = np.clip(np.asarray(P, dtype=float), 1e-12, 1.0)      # avoids 0/0 when a model gives both classes exactly 0
    return Pc[:, b] / (Pc[:, a] + Pc[:, b])


def point_mc(y: np.ndarray, P: np.ndarray, yh: np.ndarray) -> dict:
    y, P, yh = np.asarray(y), np.asarray(P), np.asarray(yh)
    present = np.unique(y)
    o = {"accuracy": accuracy_score(y, yh), "bal_acc": balanced_accuracy_score(y, yh),
         "macro_precision": precision_score(y, yh, labels=[0, 1, 2], average="macro", zero_division=0),
         "macro_recall": recall_score(y, yh, labels=[0, 1, 2], average="macro", zero_division=0),
         "macro_f1": f1_score(y, yh, labels=[0, 1, 2], average="macro", zero_division=0),
         "kappa_qw": cohen_kappa_score(y, yh, weights="quadratic", labels=[0, 1, 2]),
         "ece": ece_top(y, P)}
    o["macro_auroc"] = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=[0, 1, 2]) if len(present) == 3 else np.nan
    pr = precision_score(y, yh, labels=[0, 1, 2], average=None, zero_division=0)
    rc = recall_score(y, yh, labels=[0, 1, 2], average=None, zero_division=0)
    f1 = f1_score(y, yh, labels=[0, 1, 2], average=None, zero_division=0)
    for c, name in enumerate(CLASSES):
        o[f"precision_{name}"], o[f"recall_{name}"], o[f"f1_{name}"] = pr[c], rc[c], f1[c]
        yc = (y == c).astype(int)
        o[f"auroc_{name}"] = roc_auc_score(yc, P[:, c]) if 0 < yc.sum() < len(yc) else np.nan
    for k, (a, b) in PAIRS.items():
        m = np.isin(y, [a, b])
        yy = (y[m] == b).astype(int)
        o[f"pair_auroc_{k}"] = roc_auc_score(yy, pair_score(P[m], a, b)) if 0 < yy.sum() < len(yy) else np.nan
    return o


def bootstrap_mc(y, P, yh, n_boot: int = 2000, seed: int = 0) -> dict:
    y, P, yh = np.asarray(y), np.asarray(P), np.asarray(yh)
    rng = np.random.default_rng(seed)
    base = point_mc(y, P, yh)
    draws = {k: [] for k in base}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        for k, v in point_mc(y[i], P[i], yh[i]).items():
            draws[k].append(v)
    return {k: (base[k], np.nanpercentile(draws[k], 2.5), np.nanpercentile(draws[k], 97.5)) for k in base}


def metric_rows(run_id: str, cohort: str, label_def: str, subset: str, y, P, yh, n_boot: int = 2000) -> list[list]:
    """Rows in the results/metrics.csv contract. Pairwise AUROCs are also written under their binary task."""
    b = bootstrap_mc(y, P, yh, n_boot)
    rows, n = [], len(y)
    y = np.asarray(y)
    for k, (v, lo, hi) in b.items():
        if k.startswith("pair_auroc_"):
            t = k.replace("pair_auroc_", "")
            a, c = PAIRS[t]
            rows.append([run_id, cohort, t, label_def, subset, "auroc", v, lo, hi, int(np.isin(y, [a, c]).sum())])
        else:
            rows.append([run_id, cohort, "cn_mci_ad", label_def, subset, k, v, lo, hi, n])
    return rows


def write_confusion(run_id: str, cohort: str, label_def: str, y, yh) -> None:
    (RES / "confusion").mkdir(parents=True, exist_ok=True)
    conf = [[CLASSES[a], CLASSES[b], int(((np.asarray(y) == a) & (np.asarray(yh) == b)).sum())] for a in range(3) for b in range(3)]
    pd.DataFrame(conf, columns=["true", "pred", "count"]).to_csv(RES / f"confusion/{run_id}_{cohort}_{label_def}.csv", index=False)


def write_roc_ovr(run_id: str, cohort: str, label_def: str, y, P) -> None:
    from sklearn.metrics import roc_curve
    (RES / "curves").mkdir(parents=True, exist_ok=True)
    rows = []
    for c, name in enumerate(CLASSES):
        yc = (np.asarray(y) == c).astype(int)
        if 0 < yc.sum() < len(yc):
            fpr, tpr, _ = roc_curve(yc, P[:, c])
            rows += [[name, a, b] for a, b in zip(fpr, tpr)]
    pd.DataFrame(rows, columns=["cls", "x", "y"]).to_csv(RES / f"curves/{run_id}_{cohort}_{label_def}_roc_ovr.csv", index=False)


# ----------------------------------------------------------------------------- tests
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, s1, s2) -> tuple[float, float, float]:
    """Paired DeLong test. Returns (auc1, auc2, two-sided p)."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    preds = np.vstack([s1, s2])
    aucs, v01, v10 = [], [], []
    for s in preds:
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.r_[s[pos], s[neg]])
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        v01.append((tz[:m] - tx) / n); v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    S = sx / m + sy / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


def paired_boot_diff(y, P1, P2, metric: str = "macro_auroc", n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float, float]:
    """Paired bootstrap of metric(P1) - metric(P2) on the same subjects -> (diff, lo, hi, p)."""
    y = np.asarray(y); rng = np.random.default_rng(seed)
    f = lambda yy, PP: roc_auc_score(yy, PP, multi_class="ovr", average="macro", labels=[0, 1, 2]) if metric == "macro_auroc" \
        else balanced_accuracy_score(yy, PP.argmax(1))
    d0 = f(y, P1) - f(y, P2); ds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 3:
            continue
        ds.append(f(y[i], P1[i]) - f(y[i], P2[i]))
    ds = np.asarray(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return float(d0), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(min(1.0, p))


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj.tolist()


def matched_subset(df: pd.DataFrame, ycol: str = "y", width: float = 2.0, seed: int = 0) -> pd.DataFrame:
    """3-class age/sex-matched subset: coarsened exact matching on sex x 2-year age bins; in every cell keep
    the same number of subjects from each class present in the cohort (random, fixed seed)."""
    d = df.dropna(subset=["age", "sex"]).copy()
    d["_cell"] = d["sex"].astype(str) + "_" + (d["age"] // width).astype(int).astype(str)
    classes = sorted(d[ycol].unique())
    keep = []
    for _, g in d.groupby("_cell"):
        n = min((g[ycol] == c).sum() for c in classes)
        if n == 0:
            continue
        for c in classes:
            keep += g[g[ycol] == c].sample(n, random_state=seed).index.tolist()
    return df.loc[keep]
