"""MRI + clinical fusion, 3-class (PLAN.md 2.6 / 3.4; amendment A3). MRI-only stays the primary imaging result.

Multinomial logistic regression on [continuum score, log P(CN/MCI/AD), age, sex, APOE e4 count + missing flag, education],
fit on ADNI validation (regularisation by 5-fold CV; class-bias offsets on cross-validated val predictions).
Comparator "clinical_only" = same model without MRI features (shows what the scan adds).
MMSE / CDR / ADAS are never inputs. Fit uses ADNI val only; the fitted model is saved before it touches OASIS-3.
Outputs: models/fusion_mc.json, results/metrics.csv rows (fusion_mc, clinical_only_mc), results/fusion_compare_mc.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from infer_mc import ensemble, load_cohort, load_final
from mc_common import CIDX, CLASSES, ROOT
from metrics_mc import RES, append_metrics, apply_bias, fit_bias, metric_rows, paired_boot_diff, write_confusion

MRI = ["score", "lP_CN", "lP_MCI", "lP_AD"]
CLIN = ["age", "male", "apoe4_f", "apoe4_missing", "educ_f"]


def features(d: pd.DataFrame, educ_fill: float, age_fill: float) -> pd.DataFrame:
    d = d.copy()
    d["age"] = pd.to_numeric(d["age"], errors="coerce").fillna(age_fill)      # ADNI-val median (DECISIONS 2026-12-13)
    for c in ("P_CN", "P_MCI", "P_AD"):
        d["l" + c] = np.log(np.clip(d[c], 1e-6, 1))
    sx = d["sex"].astype(str).str.upper()
    d["male"] = np.where(sx.str.startswith("M"), 1.0, np.where(sx.str.startswith("F"), 0.0, 0.5))   # unknown sex -> 0.5
    d["apoe4_missing"] = d["apoe4"].isna().astype(float)
    d["apoe4_f"] = d["apoe4"].fillna(0.0)
    d["educ_f"] = d["educ"].fillna(educ_fill)
    return d


def main() -> None:
    cfg = load_final()
    adni = load_cohort("adni")
    va = adni[(adni.split == "val") & adni.dx_clinical.isin(CLASSES)].reset_index(drop=True)
    out = ensemble(cfg, va)
    va[["P_CN", "P_MCI", "P_AD"]] = out["P"]; va["score"] = out["score"]
    educ_fill = float(va["educ"].median()); age_fill = float(pd.to_numeric(va["age"], errors="coerce").median())
    va = features(va, educ_fill, age_fill); y = va.dx_clinical.map(CIDX).values
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    models, spec = {}, {}
    for name, cols in (("fusion_mc", MRI + CLIN), ("clinical_only_mc", CLIN)):
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=cv, max_iter=5000, class_weight="balanced"))
        Pcv = cross_val_predict(mk(), va[cols], y, cv=cv, method="predict_proba")
        bias = fit_bias(np.clip(Pcv, 1e-7, 1), y)
        m = mk().fit(va[cols], y)
        models[name] = (m, cols, bias)
        lr = m[-1]
        spec[name] = {"features": cols, "C": float(np.atleast_1d(lr.C_)[0]), "bias": bias.tolist(),
                      "coef": lr.coef_.round(4).tolist(), "intercept": lr.intercept_.round(4).tolist(),
                      "scaler_mean": m[0].mean_.round(4).tolist(), "scaler_scale": m[0].scale_.round(4).tolist(),
                      "educ_fill": educ_fill, "age_fill": age_fill, "fit_on": "ADNI val", "n": int(len(y))}
    (ROOT / "models/fusion_mc.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")   # saved before external use

    rows, comp = [], []
    for cohort, defs in (("adni", {"clinical": "dx_clinical"}),
                         ("oasis3", {"clinical": "dx_clinical", "cdr": "dx_cdr", "amyloid": "dx_amyloid"})):
        d = features(pd.read_csv(RES / f"predictions/final_mc_{cohort}.csv"), educ_fill, age_fill)
        for ld, col in defs.items():
            s = d[d[col].isin(CLASSES)].reset_index(drop=True)
            if s[col].nunique() < 3 or len(s) < 30:
                continue
            yy = s[col].map(CIDX).values
            P0 = s[["P_CN", "P_MCI", "P_AD"]].values
            for name, (m, cols, bias) in models.items():
                Pm = m.predict_proba(s[cols])
                yh = apply_bias(np.clip(Pm, 1e-7, 1), bias)
                rows += metric_rows(name, cohort, ld, "all", yy, Pm, yh)
                write_confusion(name, cohort, ld, yy, yh)
                for met in ("macro_auroc", "bal_acc"):
                    diff, lo, hi, p = paired_boot_diff(yy, Pm, P0, met)
                    comp.append([name, "final_mc", cohort, ld, met, diff, lo, hi, p, len(yy)])
    append_metrics(rows)
    c = pd.DataFrame(comp, columns=["model", "vs", "cohort", "label_def", "metric", "diff", "ci_low", "ci_high", "p", "n"])
    c.round(5).to_csv(RES / "fusion_compare_mc.csv", index=False)
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
