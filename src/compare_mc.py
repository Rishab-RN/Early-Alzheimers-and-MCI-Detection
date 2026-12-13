"""Model comparisons, 3-class (PLAN.md 3.1; amendment A3): paired bootstrap of macro-AUROC / balanced accuracy and
DeLong on the derived CN-vs-AD and CN-vs-MCI AUROCs; Holm correction within each (cohort, label) family.

Pairs: final vs each comparison config; scratch vs transfer (resnet3d vs medicalnet); dual vs its single-stream
backbone; ordinal vs softmax; final vs MLP / hv_age / age_only baselines.
Output: results/comparisons_mc.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mc_common import CIDX, CLASSES
from metrics_mc import RES, delong, holm, pair_score, paired_boot_diff

P = ["P_CN", "P_MCI", "P_AD"]


def load(name: str, cohort: str):
    f = RES / "predictions" / f"{name}_{cohort}.csv"
    return pd.read_csv(f) if f.exists() else None


def main() -> None:
    import json
    from infer_mc import CONFIGS
    cfgs = list(json.loads(CONFIGS.read_text(encoding="utf-8")))
    pairs = [("final_mc", c) for c in cfgs] + [("final_mc", b) for b in ("mlp_cn_mci_ad", "hv_age_cn_mci_ad", "age_only_cn_mci_ad")]
    pairs += [("medicalnet_cn_mci_ad", "resnet3d_cn_mci_ad"), ("resnet3d_cn_mci_ad", "resnet3d_cn_mci_ad_softmax")]
    allc = json.loads(CONFIGS.read_text(encoding="utf-8"))
    if "dual_cn_mci_ad" in allc:
        bb = "medicalnet_cn_mci_ad" if any("medicalnet_dual" in m for m in allc["dual_cn_mci_ad"]["members"]) else "resnet3d_cn_mci_ad"
        pairs.append(("dual_cn_mci_ad", bb))
    rows = []
    for cohort, defs in (("adni", ["dx_clinical"]), ("oasis3", ["dx_cdr", "dx_clinical", "dx_amyloid"])):
        for col in defs:
            fam = []
            for a, b in pairs:
                A, B = load(a, cohort), load(b, cohort)
                if A is None or B is None:
                    continue
                m = A[["key", col]].merge(B[["key"] + P], on="key", suffixes=("", "_b"))
                m = m[m[col].isin(CLASSES)]
                A2 = A.set_index("key").loc[m.key]
                y = m[col].map(CIDX).values
                if len(np.unique(y)) < 3:
                    continue
                PA, PB = np.clip(A2[P].values, 1e-7, 1), np.clip(m[P].values, 1e-7, 1)
                for met in ("macro_auroc", "bal_acc"):
                    d, lo, hi, p = paired_boot_diff(y, PA, PB, met)
                    fam.append([cohort, col[3:], a, b, met, d, lo, hi, p, len(y)])
                for t, (i, j) in {"cn_ad": (0, 2), "cn_mci": (0, 1)}.items():
                    s = np.isin(y, [i, j]); yy = (y[s] == j).astype(int)
                    a1, a2, p = delong(yy, pair_score(PA[s], i, j), pair_score(PB[s], i, j))
                    fam.append([cohort, col[3:], a, b, f"delong_auroc_{t}", a1 - a2, np.nan, np.nan, p, int(s.sum())])
            if fam:
                adj = holm([r[8] for r in fam])
                rows += [r + [q] for r, q in zip(fam, adj)]
    out = pd.DataFrame(rows, columns=["cohort", "label_def", "model_a", "model_b", "metric", "diff", "ci_low", "ci_high",
                                      "p", "n", "p_holm"])
    out.round(5).to_csv(RES / "comparisons_mc.csv", index=False)
    print(out[out.metric == "macro_auroc"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
