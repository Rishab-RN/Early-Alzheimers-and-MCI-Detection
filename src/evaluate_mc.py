"""Frozen 3-class evaluation: ADNI test + OASIS-3 (PLAN.md 3.1). Zero-shot, BN-adapt and TENT kept separate.

  python src/evaluate_mc.py [--external] [--cohorts oasis3]

* Every config must be listed in PROTOCOL.md "Frozen configurations" (test-set lock), else refused.
* External labels: clinical / cdr / amyloid (headline 3-class = cdr, amendment A3). Subsets: all, age/sex matched, 1.5T, 3T.
* Predictions -> results/predictions/<config>_<cohort>[_<mode>].csv (local only; subject keys).
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from infer_mc import CONFIGS, FINAL, ensemble, load_cohort
from mc_common import CIDX, CLASSES, ROOT
from metrics_mc import RES, append_metrics, apply_bias, matched_subset, metric_rows, write_confusion, write_roc_ovr

DEFS = {"clinical": "dx_clinical", "cdr": "dx_cdr", "amyloid": "dx_amyloid"}


def frozen_ids() -> set[str]:
    txt = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
    sec = txt.split("## Frozen configurations", 1)[-1].split("\n## ", 1)[0]
    return set(re.findall(r"\|\s*([a-z0-9_+]+)\s*\|", sec))


def score_rows(cfg_id: str, cohort: str, df: pd.DataFrame, P: np.ndarray, bias: np.ndarray, defs: dict) -> list:
    rows = []
    for ld, col in defs.items():
        m = df[col].isin(CLASSES).values
        d = df[m].copy(); Pm = P[m]
        d["y"] = d[col].map(CIDX).values
        if d.y.nunique() < 3 or len(d) < 30:
            continue
        subsets = {"all": d, "age_matched": matched_subset(d), "1.5T": d[d.fs == "1.5T"], "3T": d[d.fs == "3T"]}
        for sname, s in subsets.items():
            if s.y.nunique() < 3 or len(s) < 30:
                continue
            idx = d.index.get_indexer(s.index)
            yh = apply_bias(Pm[idx], bias)
            rows += metric_rows(cfg_id, cohort, ld, sname, s.y.values, Pm[idx], yh, n_boot=2000 if sname == "all" else 500)
        yh = apply_bias(Pm, bias)
        write_confusion(cfg_id, cohort, ld, d.y.values, yh)
        write_roc_ovr(cfg_id, cohort, ld, d.y.values, Pm)
    return rows


def save_pred(name: str, df: pd.DataFrame, out: dict) -> None:
    keep = [c for c in ["key", "subject", "age", "sex", "fs", "split", "dx_clinical", "dx_cdr", "dx_amyloid", "conv36",
                        "cdr", "mmse", "cdrsb", "apoe4", "educ"] if c in df.columns]
    p = df[keep].copy()
    p[["P_CN", "P_MCI", "P_AD"]] = out["P"]; p["score"] = out["score"]; p["ens_sd"] = out["sd"]
    for i, Pm in enumerate(out["members"]):
        p[[f"m{i}_CN", f"m{i}_MCI", f"m{i}_AD"]] = Pm
    (RES / "predictions").mkdir(parents=True, exist_ok=True)
    p.to_csv(RES / "predictions" / f"{name}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--cohorts", default="oasis3")
    args = ap.parse_args()
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    configs = json.loads(CONFIGS.read_text(encoding="utf-8"))
    configs = {"final_mc": final, **configs}
    if args.external:
        fz = frozen_ids()
        missing = [k for k in configs if k not in fz]
        if missing:
            raise SystemExit(f"not frozen in PROTOCOL.md: {missing}; external evaluation refused (test-set lock)")

    adni = load_cohort("adni")
    cohorts = {"adni": adni[(adni.split == "test") & adni.dx_clinical.isin(CLASSES)].reset_index(drop=True)}
    if args.external:
        for c in args.cohorts.split(","):
            d = load_cohort(c)
            cohorts[c] = d[d[list(DEFS.values())].isin(CLASSES).any(axis=1)].reset_index(drop=True)
    rows = []
    for cohort, df in cohorts.items():
        defs = {"clinical": "dx_clinical"} if cohort == "adni" else DEFS
        for cid, cfg in configs.items():
            modes = ["none", "bnadapt", "tent"] if (cid == "final_mc" and cohort != "adni") else ["none"]
            for mode in modes:
                out = ensemble(cfg, df, mode=mode)
                name = cid if mode == "none" else f"{cid}_{mode}"
                save_pred(f"{name}_{cohort}", df, out)
                rows += score_rows(name, cohort, df, out["P"], np.array(cfg["bias"]), defs)
                print(f"{name} {cohort}: n={len(df)}", flush=True)
            if cid == "final_mc" and cfg["tta"]:
                out = ensemble(cfg, df, tta=False)                 # TTA ablation
                save_pred(f"final_mc_notta_{cohort}", df, out)
                rows += score_rows("final_mc_notta", cohort, df, out["P"], np.array(cfg["bias"]), defs)
    append_metrics(rows)
    m = pd.DataFrame(rows, columns=["run_id", "cohort", "task", "label_def", "subset", "metric", "value", "lo", "hi", "n"])
    sel = m[(m.subset == "all") & (m.task == "cn_mci_ad") & m.metric.isin(["macro_auroc", "bal_acc", "macro_f1"])]
    print(sel.pivot_table(index=["run_id", "cohort", "label_def"], columns="metric", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
