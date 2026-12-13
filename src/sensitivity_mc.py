"""Sensitivity: +/-180-day scan-to-assessment window instead of +/-365 (PROTOCOL labels section; PLAN.md 3.7).

Labels are rebuilt in memory with labels_v2.DX_WIN = 180 (files on disk untouched) and the frozen final model's saved
predictions are re-scored. Nothing is re-trained or re-fitted. Rows: run_id final_mc_win180 in results/metrics.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import labels_v2
from infer_mc import FINAL
from mc_common import CIDX, CLASSES
from metrics_mc import RES, append_metrics, apply_bias, metric_rows


def main() -> None:
    bias = np.array(json.loads(FINAL.read_text(encoding="utf-8"))["bias"])
    labels_v2.DX_WIN = 180
    rows, summary = [], []
    for cohort, fn, defs in (("adni", labels_v2.adni, ["dx_clinical"]), ("oasis3", labels_v2.oasis, ["dx_clinical", "dx_cdr", "dx_amyloid"])):
        lab = labels_v2.finish(fn())[["key"] + defs]
        pr = pd.read_csv(RES / f"predictions/final_mc_{cohort}.csv")[["key", "P_CN", "P_MCI", "P_AD"]]
        d = pr.merge(lab, on="key")
        for col in defs:
            s = d[d[col].isin(CLASSES)]
            if s[col].nunique() < 3 or len(s) < 30:
                continue
            y = s[col].map(CIDX).values; P = s[["P_CN", "P_MCI", "P_AD"]].values
            rows += metric_rows("final_mc_win180", cohort, col[3:], "all", y, P, apply_bias(P, bias))
            summary.append([cohort, col[3:], len(s)])
    append_metrics(rows)
    print(pd.DataFrame(summary, columns=["cohort", "label_def", "n_win180"]).to_string(index=False))


if __name__ == "__main__":
    main()
