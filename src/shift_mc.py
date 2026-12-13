"""N1: label-definition shift along the AD continuum, 3-class (PLAN.md 3.2; amendment A3).

1. Shapley (order-invariant) decomposition of the ADNI -> OASIS-3 macro-AUROC drop of the frozen final model
   over three factors: L = harmonised labels, A = age/sex matching (within cohort), F = 3T only.
   D(S) = mAUC_ADNI(S) - mAUC_EXT(S); g(S) = D(empty) - D(S); phi_i = Shapley value of g; residual = D(L,A,F).
   phi_L + phi_A + phi_F + residual = D(empty) exactly. Harmonised label = amyloid (pre-registered analogue) and,
   separately, CDR. The pre-registered sequential order (L -> A -> F) is reported next to it.
   1,000 joint subject bootstraps (matching re-done in each resample).
2. Label-migration matrices: clinical vs CDR vs amyloid labels (same subjects), and predicted class vs each label.
3. External error anatomy: share of errors on the MCI/AD vs CN/MCI boundary, and share of clinical-label errors where
   the CDR label agrees with the model (label-attributable).
Outputs: results/shift_mc.csv, results/label_migration_mc.csv, results/error_anatomy_mc.csv
"""
from __future__ import annotations

import argparse
import itertools
from math import factorial

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mc_common import CIDX, CLASSES
from metrics_mc import RES, matched_subset

P = ["P_CN", "P_MCI", "P_AD"]
FACT = ["label", "age_sex", "field"]


def mauc(d: pd.DataFrame, col: str, matched: bool, only3t: bool, seed: int) -> float:
    d = d[d[col].isin(CLASSES)].copy()
    d["y"] = d[col].map(CIDX)
    if only3t:
        d = d[d.fs == "3T"]
    if matched:
        d = matched_subset(d, seed=seed)
    if d.y.nunique() < 3 or len(d) < 15:
        return np.nan
    return roc_auc_score(d.y, d[P].values, multi_class="ovr", average="macro", labels=[0, 1, 2])


def decompose(a: pd.DataFrame, e: pd.DataFrame, harm: str, seed: int = 0) -> dict:
    D = {}
    for S in itertools.chain.from_iterable(itertools.combinations(FACT, r) for r in range(4)):
        col = harm if "label" in S else "dx_clinical"
        D[frozenset(S)] = mauc(a, col, "age_sex" in S, "field" in S, seed) - mauc(e, col, "age_sex" in S, "field" in S, seed)
    base = D[frozenset()]
    g = {S: base - v for S, v in D.items()}
    out = {"total_drop": base}
    n = len(FACT)
    for i in FACT:
        phi = 0.0
        for r in range(n):
            for S in itertools.combinations([f for f in FACT if f != i], r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                phi += w * (g[frozenset(S) | {i}] - g[frozenset(S)])
        out[f"shapley_{i}"] = phi
    out["residual"] = D[frozenset(FACT)]
    out["seq_label"] = base - D[frozenset({"label"})]
    out["seq_age_sex"] = D[frozenset({"label"})] - D[frozenset({"label", "age_sex"})]
    out["seq_field"] = D[frozenset({"label", "age_sex"})] - D[frozenset(FACT)]
    return out


def migration(e: pd.DataFrame) -> pd.DataFrame:
    e = e.copy()
    e["pred"] = np.array(CLASSES)[e["yhat"].values]
    rows = []
    for a, b in [("dx_clinical", "dx_cdr"), ("dx_clinical", "dx_amyloid"), ("dx_cdr", "dx_amyloid"),
                 ("dx_clinical", "pred"), ("dx_cdr", "pred"), ("dx_amyloid", "pred")]:
        d = e[e[a].isin(CLASSES) & e[b].isin(CLASSES)]
        for ra in CLASSES:
            for cb in CLASSES:
                rows.append([a, b, ra, cb, int(((d[a] == ra) & (d[b] == cb)).sum())])
    return pd.DataFrame(rows, columns=["row_def", "col_def", "row", "col", "count"])


def anatomy(e: pd.DataFrame, cohort: str) -> pd.DataFrame:
    rows = []
    for ld in ("dx_clinical", "dx_cdr", "dx_amyloid"):
        d = e[e[ld].isin(CLASSES)]
        y, yh = d[ld].map(CIDX).values, d.yhat.values
        err = y != yh
        if err.sum() == 0:
            continue
        cn_mci = err & (np.minimum(y, yh) == 0) & (np.maximum(y, yh) == 1)
        mci_ad = err & (np.minimum(y, yh) == 1) & (np.maximum(y, yh) == 2)
        cn_ad = err & (np.abs(y - yh) == 2)
        rows += [[cohort, ld, "n_errors", int(err.sum()), len(d)],
                 [cohort, ld, "share_cn_mci_boundary", cn_mci.sum() / err.sum(), len(d)],
                 [cohort, ld, "share_mci_ad_boundary", mci_ad.sum() / err.sum(), len(d)],
                 [cohort, ld, "share_cn_ad_two_step", cn_ad.sum() / err.sum(), len(d)]]
        for other in ("dx_clinical", "dx_cdr", "dx_amyloid"):
            if other == ld:
                continue
            m = err & d[other].isin(CLASSES).values
            if m.sum():
                agree = (d[other].map(CIDX).values[m] == yh[m]).mean()
                rows.append([cohort, ld, f"share_errors_where_{other}_agrees_with_model", agree, int(m.sum())])
    return pd.DataFrame(rows, columns=["cohort", "label_def", "quantity", "value", "n"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="final_mc")
    ap.add_argument("--external", default="oasis3")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    import json
    from infer_mc import FINAL
    bias = np.array(json.loads(FINAL.read_text(encoding="utf-8"))["bias"])
    a = pd.read_csv(RES / "predictions" / f"{args.run}_adni.csv")
    e = pd.read_csv(RES / "predictions" / f"{args.run}_{args.external}.csv")
    for d in (a, e):
        d["yhat"] = (np.log(np.clip(d[P].values, 1e-7, 1)) + bias).argmax(1)

    rows = []
    for harm in ("dx_amyloid", "dx_cdr"):
        point = decompose(a, e, harm)
        rng = np.random.default_rng(0); B = []
        for b in range(args.n_boot):
            ab = a.iloc[rng.integers(0, len(a), len(a))].reset_index(drop=True)
            eb = e.iloc[rng.integers(0, len(e), len(e))].reset_index(drop=True)
            B.append(decompose(ab, eb, harm, seed=b))
        B = pd.DataFrame(B)
        rows += [[args.run, args.external, harm, k, v, np.nanpercentile(B[k], 2.5), np.nanpercentile(B[k], 97.5)] for k, v in point.items()]
        chk = point["shapley_label"] + point["shapley_age_sex"] + point["shapley_field"] + point["residual"]
        assert abs(chk - point["total_drop"]) < 1e-9 or np.isnan(chk), "Shapley terms must sum to the total drop"
    out = pd.DataFrame(rows, columns=["run_id", "cohort", "harmonised_label", "component", "value", "ci_low", "ci_high"])
    out.round(5).to_csv(RES / "shift_mc.csv", index=False)
    migration(e).to_csv(RES / "label_migration_mc.csv", index=False)
    pd.concat([anatomy(a, "adni"), anatomy(e, args.external)]).round(5).to_csv(RES / "error_anatomy_mc.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
