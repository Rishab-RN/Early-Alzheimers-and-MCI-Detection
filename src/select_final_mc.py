"""Choose and FREEZE the final 3-class model on ADNI validation only (PROTOCOL amendment A3, PLAN.md 2.6-2.7).

Rule (fixed in the amendment, applied mechanically):
  * per-member temperature (NLL on ADNI val, no TTA);
  * candidate ensembles: resnet3d x3, medicalnet x3, dual x3, resnet3d+medicalnet x6, all ordinal x9;
    final = highest ADNI-val macro-AUROC (dual stream thereby adopted only if it helps);
  * shift TTA adopted if it raises the final ensemble's val macro-AUROC;
  * class-bias offsets maximising val balanced accuracy.
Writes models/final_mc.json, models/configs_mc.json (comparison configs), ADNI-test metrics,
and appends the frozen rows (with git HEAD + source hash) to PROTOCOL.md. Never reads OASIS-3/AIBL.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from infer_mc import CONFIGS, FINAL, PFX, ensemble, load_cohort
from mc_common import ROOT, probs_from_out
from metrics_mc import append_metrics, apply_bias, fit_bias, fit_temperature_mc, metric_rows, write_confusion

RUNS = ROOT / "results/predictions"


def mauc(y, P) -> float:
    return float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=[0, 1, 2]))


def member(rid: str) -> dict | None:
    f = RUNS / f"{rid}_adni.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    head = "softmax" if "_softmax" in rid else "ordinal"
    v = d[d.split == "val"]
    o = v[["o0", "o1", "o2"]].values
    t = fit_temperature_mc(o, v.y_true.values, head)
    return {"rid": rid, "head": head, "temp": t, "df": d}


def ens_probs(ms: list[dict], split: str):
    ref = ms[0]["df"]; ref = ref[ref.split == split]
    Ps = []
    for m in ms:
        d = m["df"].set_index("key").loc[ref.key]
        Ps.append(probs_from_out(d[["o0", "o1", "o2"]].values, m["head"], m["temp"]))
    return ref.key.values, ref.y_true.values, np.mean(Ps, 0)


def src_hash() -> str:
    h = hashlib.sha256()
    for f in sorted((ROOT / "src").glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def main() -> None:
    ids = {
        "resnet3d_cn_mci_ad": [PFX + f"resnet3d_cn_mci_ad_s{s}" for s in range(3)],
        "medicalnet_cn_mci_ad": [PFX + f"medicalnet_cn_mci_ad_s{s}" for s in range(3)],
        "dual_cn_mci_ad": [PFX + f"{b}_dual_cn_mci_ad_s{s}" for b in ("resnet3d", "medicalnet") for s in range(3)],
        "resnet3d_cn_mci_ad_softmax": [PFX + "resnet3d_cn_mci_ad_softmax_s0"],
    }
    M = {k: [m for m in map(member, v) if m] for k, v in ids.items()}
    M = {k: v for k, v in M.items() if v}
    cands = dict(M)
    cands.pop("resnet3d_cn_mci_ad_softmax", None)
    if "resnet3d_cn_mci_ad" in M and "medicalnet_cn_mci_ad" in M:
        cands["resnet3d+medicalnet_cn_mci_ad"] = M["resnet3d_cn_mci_ad"] + M["medicalnet_cn_mci_ad"]
        if "dual_cn_mci_ad" in M:
            cands["all_ordinal_cn_mci_ad"] = cands["resnet3d+medicalnet_cn_mci_ad"] + M["dual_cn_mci_ad"]
    score = {}
    for k, ms in cands.items():
        _, y, P = ens_probs(ms, "val")
        score[k] = mauc(y, P)
        print(f"val macro-AUROC {k:32s} {score[k]:.4f} ({len(ms)} members)", flush=True)
    best = max(score, key=score.get)

    # comparison configs (each frozen as-is, no TTA) + final
    configs, rows = {}, []
    for k, ms in {**M, **{best: cands[best]}}.items():
        _, yv, Pv = ens_probs(ms, "val")
        bias = fit_bias(Pv, yv)
        configs[k] = {"config_id": k, "members": [m["rid"] for m in ms], "temps": [m["temp"] for m in ms], "tta": False,
                      "bias": bias.tolist(), "val_mauc": mauc(yv, Pv)}
        _, yt, Pt = ens_probs(ms, "test")
        yh = apply_bias(Pt, bias)
        rows += metric_rows(k, "adni", "clinical", "all", yt, Pt, yh)
        write_confusion(k, "adni", "clinical", yt, yh)

    # TTA decision for the final ensemble (GPU, ADNI val only)
    final = dict(configs[best]); final["config_id"] = "final_mc"; final["selected_from"] = best
    adni = load_cohort("adni")
    va = adni[(adni.split == "val") & adni.dx_clinical.isin(["CN", "MCI", "AD"])].reset_index(drop=True)
    va["y"] = va.dx_clinical.map({"CN": 0, "MCI": 1, "AD": 2})
    no = ensemble(final, va, tta=False)["P"]; yes = ensemble(final, va, tta=True)["P"]
    a0, a1 = mauc(va.y, no), mauc(va.y, yes)
    final["tta"] = bool(a1 > a0)
    Pv = yes if final["tta"] else no
    final["bias"] = fit_bias(Pv, va.y.values).tolist()
    final["val_mauc"] = max(a0, a1)
    final["val_mauc_tta"], final["val_mauc_no_tta"] = a1, a0
    te = adni[(adni.split == "test") & adni.dx_clinical.isin(["CN", "MCI", "AD"])].reset_index(drop=True)
    te["y"] = te.dx_clinical.map({"CN": 0, "MCI": 1, "AD": 2})
    Pt = ensemble(final, te)["P"]; yh = apply_bias(Pt, np.array(final["bias"]))
    rows += metric_rows("final_mc", "adni", "clinical", "all", te.y.values, Pt, yh)
    write_confusion("final_mc", "adni", "clinical", te.y.values, yh)
    append_metrics(rows)

    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sh = src_hash()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    for c in [final, *configs.values()]:
        c.update({"frozen": stamp, "git_head": head, "src_sha256": sh, "res": 2.0})
    FINAL.write_text(json.dumps(final, indent=1), encoding="utf-8")
    CONFIGS.write_text(json.dumps(configs, indent=1), encoding="utf-8")

    txt = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
    head_sec, rest = txt.split("## Frozen configurations", 1)
    table, tail = rest.split("\n## ", 1)
    new = [f"| final_mc | {best} ensemble ({len(final['members'])} members), TTA={final['tta']}, bias={np.round(final['bias'], 2).tolist()}, "
           f"val macro-AUROC {final['val_mauc']:.4f} | CN vs MCI vs AD | {stamp} | {head} + src {sh} |"]
    new += [f"| {k} | {len(c['members'])}-member ensemble, temps per member, bias {np.round(c['bias'], 2).tolist()} | CN vs MCI vs AD | {stamp} | {head} + src {sh} |"
            for k, c in configs.items()]
    new += [f"| {b}_cn_mci_ad | 3-class baseline (amendment A3) | CN vs MCI vs AD | {stamp} | {head} + src {sh} |" for b in ("age_only", "hv_age", "mlp")]
    table = table.rstrip("\n") + "\n" + "\n".join(new) + "\n"
    (ROOT / "PROTOCOL.md").write_text(head_sec + "## Frozen configurations" + table + "\n## " + tail, encoding="utf-8")
    with (ROOT / "DECISIONS.md").open("a", encoding="utf-8") as fh:
        fh.write(f"- {stamp[:10]} | Final 3-class model frozen: {best} ({len(final['members'])} members), TTA={final['tta']} "
                 f"(val mAUC {a0:.4f} -> {a1:.4f}), bias {np.round(final['bias'], 2).tolist()} | Mechanical rule of amendment A3 on ADNI val; "
                 f"before any OASIS-3 3-class evaluation (src {sh}).\n")
    print(f"FROZEN final_mc = {best}; TTA {final['tta']}; val mAUC {final['val_mauc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
