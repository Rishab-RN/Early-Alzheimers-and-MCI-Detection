"""Shared 3-class inference: load members, predict (optional shift TTA), BN-adapt, TENT, ensemble probabilities.

The final frozen ensemble is described by models/final_mc.json (written by select_final_mc.py):
  {"config_id", "members": [run_id...], "temps": [...], "tta": bool, "bias": [0,b1,b2], "head", "res", ...}
"""
from __future__ import annotations

import copy
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mc_common import CLASSES, ROOT, MCDataset, build, probs_from_out, score_from_out

DEV = "cuda" if torch.cuda.is_available() and os.environ.get("ANN_APP_CPU") != "1" else "cpu"
TTA_SHIFTS = [(0, 0, 0), (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
PFX = os.environ.get("ANN_RUN_PREFIX", "")
FINAL = ROOT / "models" / f"{PFX}final_mc.json"
CONFIGS = ROOT / "models" / f"{PFX}configs_mc.json"


def load_member(run_id: str):
    ck = torch.load(ROOT / "models/runs" / f"{run_id}.pt", map_location=DEV, weights_only=False)
    a = ck["args"]
    m = build(a["model"], a.get("head", "ordinal"), a.get("dual", False), pretrained=False).to(DEV)   # weights come from the checkpoint
    m.load_state_dict(ck["model"]); m.eval()
    m.head_name, m.is_dual = a.get("head", "ordinal"), a.get("dual", False)
    return m


def _loader(df, dual, bs=4, shuffle=False):
    return DataLoader(MCDataset(df.path, np.zeros(len(df)), df.ppath if dual else None), batch_size=bs, shuffle=shuffle)


@torch.no_grad()
def raw(model, df, tta: bool = False, bs: int = 4) -> np.ndarray:
    """Raw head outputs, shape (V, N, 3); V = number of TTA views (1 without TTA)."""
    model.eval()
    shifts = TTA_SHIFTS if tta else TTA_SHIFTS[:1]
    outs = [[] for _ in shifts]
    for x, xp, _ in _loader(df, model.is_dual, bs):
        x = x.to(DEV); xp = xp.to(DEV) if model.is_dual else None
        for v, s in enumerate(shifts):
            xs = torch.roll(x, shifts=s, dims=(2, 3, 4)) if any(s) else x
            xps = torch.roll(xp, shifts=tuple(2 * k for k in s), dims=(2, 3, 4)) if (xp is not None and any(s)) else xp
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                outs[v].append(model(xs, xps).float().cpu())
    return np.stack([torch.cat(o).numpy() for o in outs])


def member_probs(out_v: np.ndarray, head: str, temp: float) -> np.ndarray:
    return np.mean([probs_from_out(o, head, temp) for o in out_v], axis=0)


def member_score(out_v: np.ndarray, head: str) -> np.ndarray:
    return np.mean([score_from_out(o, head) for o in out_v], axis=0)


def _bn_layers(m):
    return [mod for mod in m.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]


def bn_adapt(model, df, bs: int = 4):
    m = copy.deepcopy(model)
    for mod in _bn_layers(m):
        mod.reset_running_stats(); mod.momentum = None
    m.train()
    with torch.no_grad():
        for x, xp, _ in _loader(df, m.is_dual, bs, shuffle=True):
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                m(x.to(DEV), xp.to(DEV) if m.is_dual else None)
    return m.eval()


def torch_probs(out: torch.Tensor, head: str) -> torch.Tensor:
    if head == "ordinal":
        s = torch.sigmoid(out[:, :2])
        s1 = torch.minimum(s[:, 1], s[:, 0])
        return torch.stack([1 - s[:, 0], s[:, 0] - s1, s1], 1).clamp(min=1e-6)
    return torch.softmax(out, 1)


def tent(model, df, bs: int = 4, lr: float = 1e-4):
    """Protocol TENT: BN-adapt, then 1 epoch entropy minimisation on BN affine params (Adam lr 1e-4, batch 4)."""
    m = bn_adapt(model, df, bs)
    for p in m.parameters():
        p.requires_grad_(False)
    params = []
    for mod in _bn_layers(m):
        params += [mod.weight, mod.bias]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    m.train()
    for x, xp, _ in _loader(df, m.is_dual, bs, shuffle=True):
        p = torch_probs(m(x.to(DEV), xp.to(DEV) if m.is_dual else None).float(), m.head_name)
        ent = -(p * torch.log(p)).sum(1).mean()
        opt.zero_grad(); ent.backward(); opt.step()
    return m.eval()


def load_final() -> dict:
    return json.loads(FINAL.read_text(encoding="utf-8"))


def ensemble(cfg: dict, df: pd.DataFrame, mode: str = "none", tta: bool | None = None) -> dict:
    """Run every member on df. Returns dict with P (N,3), score (N,), per-member P (M,N,3), member sd."""
    tta = cfg["tta"] if tta is None else tta
    Ps, Ss = [], []
    for rid, t in zip(cfg["members"], cfg["temps"]):
        m = load_member(rid)
        if mode == "bnadapt":
            m = bn_adapt(m, df)
        elif mode == "tent":
            m = tent(m, df)
        o = raw(m, df, tta)
        Ps.append(member_probs(o, m.head_name, t)); Ss.append(member_score(o, m.head_name))
        del m
        if DEV == "cuda":
            torch.cuda.empty_cache()
    Ps = np.stack(Ps)
    return {"P": Ps.mean(0), "score": np.mean(Ss, 0), "members": Ps, "sd": Ps.std(0).mean(1)}


def with_paths(df: pd.DataFrame, cohort: str, res: float = 2.0) -> pd.DataFrame:
    df = df.copy()
    df["path"] = df.key.map(lambda k: str(ROOT / f"data/cache/{cohort}_{res}mm/{k}.npy"))
    df["ppath"] = df.key.map(lambda k: str(ROOT / f"data/cache/{cohort}_patch/{k}.npy"))
    return df[df.path.map(os.path.exists) & df.ppath.map(os.path.exists)].reset_index(drop=True)


def qc_keys(cohort: str) -> set:
    ok = set()
    for q in glob.glob(str(ROOT / f"data/preprocessed/{cohort}/qc_*.csv")):
        try:
            d = pd.read_csv(q)
        except pd.errors.EmptyDataError:
            continue
        ok |= set(d[(d.status == "ok") & (d.reg_corr >= 0.3)].key)
    return ok


def load_cohort(cohort: str) -> pd.DataFrame:
    """Labels + covariates + split + cached paths for QC-passed scans."""
    lab = pd.read_csv(ROOT / f"data/labels/{cohort}_labels.csv")
    cov = ROOT / f"data/labels/{cohort}_covariates.csv"
    if cov.exists():
        lab = lab.merge(pd.read_csv(cov), on="key", how="left")
    lab["hv_norm"] = (lab["hv_l"] + lab["hv_r"]) / lab["icv"] * 1000
    lab["fs"] = np.where(lab["field_strength"] >= 2.9, "3T", "1.5T")
    if cohort == "adni":
        lab = lab.merge(pd.read_csv(ROOT / "data/splits/adni_split.csv")[["key", "split"]], on="key")
    else:
        lab["split"] = "test"
    lab = lab[lab.key.isin(qc_keys(cohort))]
    return with_paths(lab, cohort)


__all__ = ["CLASSES", "DEV", "FINAL", "TTA_SHIFTS", "bn_adapt", "ensemble", "load_cohort", "load_final", "load_member",
           "member_probs", "member_score", "raw", "tent", "with_paths"]
