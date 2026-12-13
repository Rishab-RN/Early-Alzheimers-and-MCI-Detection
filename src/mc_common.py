"""Shared pieces for the 3-class CN / MCI / AD task (PLAN.md Step 0.4).

* CLASSES = CN(0) < MCI(1) < AD(2)
* Ordinal head (CORAL-style): one shared score g(x) and two ordered thresholds,
      P(y > 0) = sigmoid(g + b0),  P(y > 1) = sigmoid(g + b1),  b1 = b0 - softplus(d)  (so b1 <= b0)
  -> P(CN) = 1 - P(y>0), P(MCI) = P(y>0) - P(y>1), P(AD) = P(y>1).  g(x) is the continuum score (N2).
* Softmax head (ablation): 3 logits, cross-entropy.
* Dual stream: 2 mm whole brain + 1 mm bilateral hippocampal / medial-temporal patches (shared patch encoder).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["CN", "MCI", "AD"]
CIDX = {c: i for i, c in enumerate(CLASSES)}
PATCH = 48                                   # 1 mm patch edge (voxels)


# ----------------------------------------------------------------------------- heads
class OrdinalHead(nn.Module):
    def __init__(self, in_f: int, dropout: float = 0.2):
        super().__init__()
        self.drop, self.fc = nn.Dropout(dropout), nn.Linear(in_f, 1)
        self.b0 = nn.Parameter(torch.zeros(1))
        self.d = nn.Parameter(torch.ones(1))

    def forward(self, f):
        g = self.fc(self.drop(f))                                   # (B,1) continuum score
        b1 = self.b0 - F.softplus(self.d)
        return torch.cat([g + self.b0, g + b1, g], 1)               # (B,3): logit>0, logit>1, score


class SoftmaxHead(nn.Module):
    def __init__(self, in_f: int, dropout: float = 0.2):
        super().__init__()
        self.drop, self.fc = nn.Dropout(dropout), nn.Linear(in_f, 3)

    def forward(self, f):
        return self.fc(self.drop(f))


def encoder(name: str, pretrained: bool = True):
    """Feature extractor without classifier; returns (module, n_features).
    pretrained=False skips the MedicalNet download when a trained checkpoint is loaded straight after."""
    from monai.networks import nets
    if name == "resnet3d":
        b = nets.resnet18(spatial_dims=3, n_input_channels=1, num_classes=1, widen_factor=0.5)
        n = b.fc.in_features; b.fc = nn.Identity(); return b, n
    if name == "medicalnet":
        b = nets.resnet10(spatial_dims=3, n_input_channels=1, pretrained=pretrained, feed_forward=False,
                          shortcut_type="B", bias_downsample=False)
        return b, 512
    if name == "patch":
        b = nets.resnet10(spatial_dims=3, n_input_channels=1, num_classes=1, widen_factor=0.5)
        n = b.fc.in_features; b.fc = nn.Identity(); return b, n
    raise ValueError(name)


class MCNet(nn.Module):
    """Whole-brain encoder (+ optional patch encoder) -> ordinal or softmax head."""

    def __init__(self, backbone: str = "resnet3d", head: str = "ordinal", dual: bool = False, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        self.enc, n = encoder(backbone, pretrained)
        self.dual, self.head_type = dual, head
        if dual:
            self.penc, pn = encoder("patch")
            n = n + 2 * pn
        self.head = OrdinalHead(n, dropout) if head == "ordinal" else SoftmaxHead(n, dropout)

    def features(self, x, xp=None):
        f = self.enc(x)
        if self.dual:
            B = xp.shape[0]
            pf = self.penc(xp.reshape(B * 2, 1, *xp.shape[2:])).reshape(B, -1)   # left, right patches
            f = torch.cat([f, pf], 1)
        return f

    def forward(self, x, xp=None):
        return self.head(self.features(x, xp))


def build(backbone: str, head: str = "ordinal", dual: bool = False, pretrained: bool = True) -> MCNet:
    return MCNet(backbone, head, dual, pretrained=pretrained)


# ----------------------------------------------------------------------------- loss / probabilities
def loss_fn(out: torch.Tensor, y: torch.Tensor, head: str, class_w: torch.Tensor | None = None) -> torch.Tensor:
    if head == "ordinal":
        t = torch.stack([(y > 0).float(), (y > 1).float()], 1)
        return F.binary_cross_entropy_with_logits(out[:, :2].float(), t)
    return F.cross_entropy(out.float(), y.long(), weight=class_w)


def probs_from_out(out: np.ndarray, head: str, temp: float = 1.0) -> np.ndarray:
    """Model outputs -> (N,3) class probabilities, with temperature scaling."""
    out = np.asarray(out, dtype=np.float64)
    if head == "ordinal":
        s = 1 / (1 + np.exp(-out[:, :2] / temp))
        s[:, 1] = np.minimum(s[:, 1], s[:, 0])
        p = np.stack([1 - s[:, 0], s[:, 0] - s[:, 1], s[:, 1]], 1)
    else:
        z = out[:, :3] / temp
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
    return np.clip(p, 1e-7, 1)


def score_from_out(out: np.ndarray, head: str) -> np.ndarray:
    """Continuum score: ordinal latent g(x); for softmax, expected class index."""
    out = np.asarray(out, dtype=np.float64)
    if head == "ordinal":
        return out[:, 2]
    return probs_from_out(out, head) @ np.arange(3)


# ----------------------------------------------------------------------------- data
def patch_centres() -> np.ndarray:
    """Voxel centres (1 mm MNI grid) of left / right hippocampus+amygdala from the Harvard-Oxford atlas."""
    import nibabel as nib
    lab = pd.read_csv(ROOT / "references/atlas_ho_labels.csv")
    atl = np.asarray(nib.load(str(ROOT / "references/atlas_ho_mni2009c_1mm.nii.gz")).dataobj)
    name = lab.columns[1] if lab.shape[1] > 1 else lab.columns[0]
    out = []
    for side in ("Left", "Right"):
        ids = lab[lab[name].astype(str).str.contains(f"{side} (?:Hippocampus|Amygdala)", regex=True)].iloc[:, 0].astype(int).tolist()
        m = np.isin(atl, ids)
        out.append(np.round(np.argwhere(m).mean(0)).astype(int))
    return np.stack(out)


class MCDataset(Dataset):
    def __init__(self, paths, labels, patch_paths=None, augment=False):
        self.paths, self.y = list(paths), np.asarray(labels, np.int64)
        self.pp = list(patch_paths) if patch_paths is not None else None
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i]).astype(np.float32))[None]
        xp = torch.from_numpy(np.load(self.pp[i]).astype(np.float32)) if self.pp is not None else torch.zeros(1)
        if self.augment:
            sh = [int(s) for s in np.random.randint(-4, 5, 3)]
            x = torch.roll(x, shifts=sh, dims=(1, 2, 3))
            a, b = float(np.random.uniform(0.9, 1.1)), float(np.random.uniform(-0.1, 0.1))
            x = x * a + b
            if self.pp is not None:
                shp = [int(s) for s in np.random.randint(-3, 4, 3)]
                xp = torch.roll(xp, shifts=shp, dims=(1, 2, 3)) * a + b
        return x, xp, torch.tensor(self.y[i])


def load_mc_split(res: float = 2.0, dual: bool = False, label: str = "dx_clinical") -> dict:
    """ADNI 3-class split with cached tensors (QC-passed scans only)."""
    lab = pd.read_csv(ROOT / "data/labels/adni_labels.csv")
    spl = pd.read_csv(ROOT / "data/splits/adni_split.csv")
    df = lab.merge(spl[["key", "split"]], on="key")
    df = df[df[label].isin(CLASSES)].copy()
    df["y"] = df[label].map(CIDX).astype(int)
    df["path"] = df["key"].map(lambda k: str(ROOT / "data/cache" / f"adni_{res}mm" / f"{k}.npy"))
    df["ppath"] = df["key"].map(lambda k: str(ROOT / "data/cache" / "adni_patch" / f"{k}.npy"))
    ok = df["path"].map(lambda p: Path(p).exists())
    if dual:
        ok &= df["ppath"].map(lambda p: Path(p).exists())
    df = df[ok]
    return {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
