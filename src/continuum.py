"""N2: ordinal MRI continuum score, zero-shot (PLAN.md 3.3; amendment A3). Nothing here is trained.

score = mean ordinal latent g(x) of the frozen final ensemble (higher = further along CN -> MCI -> AD).
* sMCI vs pMCI (conversion to AD within 36 months), ADNI test (primary) and ADNI val+test (sensitivity: val was used
  only for diagnostic checkpoint selection, never for conversion), OASIS-3 (small, flagged).
  Compared with P(AD) and the hippocampal-volume/ICV baseline (DeLong).
* Spearman of score with CDR-SB and MMSE, overall and within MCI, in both cohorts (2,000 bootstraps).
Outputs: results/continuum_mc.csv, results/continuum_scores_mc.csv (cohort, label, score; no subject keys)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from infer_mc import ensemble, load_cohort, load_final
from mc_common import CLASSES
from metrics_mc import RES, delong


def boot_auc(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed); y, s = np.asarray(y), np.asarray(s); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.percentile(v, 2.5), np.percentile(v, 97.5)


def boot_rho(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed); x, y = np.asarray(x), np.asarray(y); v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        v.append(spearmanr(x[i], y[i])[0])
    return spearmanr(x, y)[0], np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def main() -> None:
    cfg = load_final()
    a = pd.read_csv(RES / "predictions/final_mc_adni.csv")
    e = pd.read_csv(RES / "predictions/final_mc_oasis3.csv")
    adni = load_cohort("adni")
    va = adni[(adni.split == "val") & (adni.dx_clinical == "MCI") & adni.conv36.notna()].reset_index(drop=True)
    out = ensemble(cfg, va)
    va[["P_CN", "P_MCI", "P_AD"]] = out["P"]; va["score"] = out["score"]
    hv = adni.set_index("key")["hv_norm"]
    rows = []
    sets = {"adni_test": a, "adni_val+test": pd.concat([a[a.dx_clinical == "MCI"], va], ignore_index=True), "oasis3": e}
    for name, d in sets.items():
        d = d.copy()
        if "hv_norm" not in d.columns:
            d["hv_norm"] = d.key.map(hv) if name.startswith("adni") else np.nan
        m = d[d.conv36.isin(["sMCI", "pMCI"])]
        if m.conv36.nunique() == 2:
            y = (m.conv36 == "pMCI").astype(int).values
            for feat, s in (("continuum_score", m.score.values), ("P_AD", m.P_AD.values)):
                v, lo, hi = boot_auc(y, s)
                rows.append([name, "pMCI_vs_sMCI_auroc", feat, v, lo, hi, len(m), int(y.sum())])
            mm = m.dropna(subset=["hv_norm"])
            if len(mm) > 10 and mm.conv36.nunique() == 2:
                yy = (mm.conv36 == "pMCI").astype(int).values
                v, lo, hi = boot_auc(yy, -mm.hv_norm.values)
                rows.append([name, "pMCI_vs_sMCI_auroc", "hippocampal_volume", v, lo, hi, len(mm), int(yy.sum())])
                a1, a2, p = delong(yy, mm.score.values, -mm.hv_norm.values)
                rows.append([name, "delong_p_score_vs_hv", "continuum_score", p, np.nan, np.nan, len(mm), int(yy.sum())])
        if name == "adni_val+test":
            continue
        for clin in ("cdrsb", "mmse"):
            if clin not in d.columns:
                continue
            for grp, g in (("all", d), ("MCI_clinical", d[d.dx_clinical == "MCI"])):
                g = g.dropna(subset=[clin, "score"])
                if len(g) >= 20:
                    v, lo, hi = boot_rho(g.score, g[clin])
                    rows.append([name, f"spearman_{clin}", grp, v, lo, hi, len(g), np.nan])
    res = pd.DataFrame(rows, columns=["set", "quantity", "feature_or_group", "value", "ci_low", "ci_high", "n", "n_pos"])
    res.round(5).to_csv(RES / "continuum_mc.csv", index=False)
    dist = []
    for cohort, d in (("adni", a), ("oasis3", e)):
        for ld in ("dx_clinical", "dx_cdr", "dx_amyloid"):
            g = d[d[ld].isin(CLASSES)]
            dist.append(pd.DataFrame({"cohort": cohort, "label_def": ld[3:], "label": g[ld].values, "score": g.score.values}))
    pd.concat(dist).round(4).to_csv(RES / "continuum_scores_mc.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
