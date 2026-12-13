"""3-class baselines (PROTOCOL amendment A3, PLAN.md 2.5): age only, hippocampal volume/ICV + age, MLP (simple ANN).

  python src/baselines_mc.py                 # fit on ADNI train, select on ADNI val, report ADNI test
  python src/baselines_mc.py --external      # + OASIS-3 under clinical / cdr / amyloid labels (configs fixed a priori)

All three are fully specified in the amendment before any 3-class result -> frozen by definition.
Class-bias offsets (balanced accuracy) fitted on ADNI val only.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mc_common import CIDX, CLASSES, ROOT
from metrics_mc import RES, append_metrics, apply_bias, fit_bias, metric_rows, write_confusion

DEFS = {"clinical": "dx_clinical", "cdr": "dx_cdr", "amyloid": "dx_amyloid"}


def qc_ok(cohort: str) -> set:
    import glob
    ok = set()
    for q in glob.glob(str(ROOT / f"data/preprocessed/{cohort}/qc_*.csv")):
        try:
            d = pd.read_csv(q)
        except pd.errors.EmptyDataError:
            continue
        ok |= set(d[(d.status == "ok") & (d.reg_corr >= 0.3)].key)
    return ok


def load(cohort: str) -> pd.DataFrame:
    lab = pd.read_csv(ROOT / f"data/labels/{cohort}_labels.csv")
    lab["hv_norm"] = (lab["hv_l"] + lab["hv_r"]) / lab["icv"] * 1000
    if cohort == "adni":
        lab = lab.merge(pd.read_csv(ROOT / "data/splits/adni_split.csv")[["key", "split"]], on="key")
    else:
        lab["split"] = "test"
    lab = lab[lab.key.isin(qc_ok(cohort))].copy()
    lab["path"] = lab.key.map(lambda k: str(ROOT / f"data/cache/{cohort}_2.0mm/{k}.npy"))
    return lab


def voxels(df: pd.DataFrame) -> np.ndarray:
    return np.stack([F.avg_pool3d(torch.from_numpy(np.load(p).astype(np.float32))[None, None], 4).flatten().numpy()
                     for p in df.path])


def fit_mlp(Xtr, ytr, Xva, yva, rid):
    sc = StandardScaler().fit(Xtr); pca = PCA(128, random_state=0).fit(sc.transform(Xtr))
    T = lambda X: pca.transform(sc.transform(X))
    w = (1 / 3) / (np.bincount(ytr, minlength=3) / len(ytr))[ytr]
    idx = np.random.default_rng(0).choice(len(ytr), size=len(ytr), p=w / w.sum())
    clf = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, learning_rate_init=1e-3, max_iter=1, warm_start=True, random_state=0)
    hist, best, state, wait = [], -1, None, 0
    import warnings
    warnings.filterwarnings("ignore")
    for ep in range(1, 201):
        clf.fit(T(Xtr)[idx], ytr[idx])
        pva = clf.predict_proba(T(Xva))
        vauc = roc_auc_score(yva, pva, multi_class="ovr", average="macro")
        hist.append({"epoch": ep, "train_loss": clf.loss_, "val_loss": log_loss(yva, pva, labels=[0, 1, 2]),
                     "train_acc": clf.score(T(Xtr), ytr), "val_acc": float((pva.argmax(1) == yva).mean()), "val_auc": vauc, "lr": 1e-3})
        if vauc > best:
            best, wait, state = vauc, 0, ([c.copy() for c in clf.coefs_], [b.copy() for b in clf.intercepts_])
        else:
            wait += 1
            if wait >= 20:
                break
    clf.coefs_, clf.intercepts_ = state
    (RES / "training_curves").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(RES / "training_curves" / f"{rid}.csv", index=False)
    return lambda X: clf.predict_proba(T(X)), best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--skip_mlp", action="store_true")
    args = ap.parse_args()
    adni = load("adni")
    adni = adni[adni.dx_clinical.isin(CLASSES)].copy()
    adni["y"] = adni.dx_clinical.map(CIDX)
    tr, va, te = (adni[adni.split == s] for s in ("train", "val", "test"))
    ext = {"oasis3": load("oasis3")} if args.external else {}

    models = {}
    for name, feats in {"age_only": ["age"], "hv_age": ["hv_norm", "age"]}.items():
        t = tr.dropna(subset=feats)
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(t[feats], t.y)
        models[name] = (lambda df, m=m, f=feats: m.predict_proba(df[f]), feats)
    if not args.skip_mlp:
        have = lambda d: d[d.path.map(lambda p: __import__("os").path.exists(p))]
        tr2, va2 = have(tr), have(va)
        f, best = fit_mlp(voxels(tr2), tr2.y.values, voxels(va2), va2.y.values, "mlp_cn_mci_ad")
        models["mlp"] = (lambda df, f=f: f(voxels(df)), None)
        print("mlp best val macro-AUROC", round(best, 4), flush=True)

    rows, runs = [], []
    for name, (pred, feats) in models.items():
        rid = f"{name}_cn_mci_ad"
        need = lambda d: d.dropna(subset=feats) if feats else d[d.path.map(lambda p: __import__("os").path.exists(p))]
        v = need(va)
        bias = fit_bias(pred(v), v.y.values)
        targets = {"adni": {"clinical": need(te)}}
        for coh, df in ext.items():
            targets[coh] = {}
            for ld, col in DEFS.items():
                d = need(df[df[col].isin(CLASSES)].copy())
                d["y"] = d[col].map(CIDX)
                if d.y.nunique() == 3 and len(d) >= 30:
                    targets[coh][ld] = d
        full = {"adni": need(te)}
        for coh, df in ext.items():
            full[coh] = need(df[df[list(DEFS.values())].isin(CLASSES).any(axis=1)].copy())
        for coh, df in full.items():                       # predictions for paired comparisons (local only)
            keep = [c for c in ("key", "dx_clinical", "dx_cdr", "dx_amyloid") if c in df.columns]
            pr = df[keep].copy(); pr[["P_CN", "P_MCI", "P_AD"]] = pred(df)
            (RES / "predictions").mkdir(parents=True, exist_ok=True)
            pr.to_csv(RES / "predictions" / f"{rid}_{coh}.csv", index=False)
        for coh, defs in targets.items():
            for ld, d in defs.items():
                P = pred(d); yh = apply_bias(P, bias)
                rows += metric_rows(rid, coh, ld, "all", d.y.values, P, yh)
                write_confusion(rid, coh, ld, d.y.values, yh)
                print(rid, coh, ld, len(d), "macroAUC", round(roc_auc_score(d.y, P, multi_class="ovr", average="macro"), 4), flush=True)
        runs.append([rid, time.strftime("%Y-%m-%dT%H:%M"), "", name, "cn_mci_ad", "clinical", 0, "src/baselines_mc.py", True,
                     f"done bias={bias.tolist()}"])
    append_metrics(rows)
    idx = RES / "runs_index.csv"
    old = pd.read_csv(idx) if idx.exists() else pd.DataFrame(columns=["run_id"])
    old = old[~old.run_id.isin([r[0] for r in runs])]
    pd.concat([old, pd.DataFrame(runs, columns=["run_id", "timestamp", "git_hash", "model", "task", "label_def", "seed",
                                                "config_path", "frozen", "status"])]).to_csv(idx, index=False)


if __name__ == "__main__":
    main()
