"""Cache 1 mm bilateral hippocampus / amygdala patches for the dual-stream model (PLAN.md 0.4, 1.1).

  python src/cache_patches.py --cohort adni|oasis3
Reads data/preprocessed/<cohort>/<key>.nii.gz (1 mm MNI152NLin2009cAsym, already z-scored) and writes
data/cache/<cohort>_patch/<key>.npy, float16 array (2, 48, 48, 48): [left, right]. Resumable.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import nibabel as nib
import numpy as np

from mc_common import PATCH, ROOT, patch_centres


def extract(vol: np.ndarray, centres: np.ndarray) -> np.ndarray:
    h = PATCH // 2
    out = np.zeros((2, PATCH, PATCH, PATCH), np.float32)
    for i, c in enumerate(centres):
        lo = c - h
        src = [slice(max(l, 0), min(l + PATCH, s)) for l, s in zip(lo, vol.shape)]
        dst = [slice(s.start - l, s.stop - l) for s, l in zip(src, lo)]
        out[i][tuple(dst)] = vol[tuple(src)]
    return out.astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    args = ap.parse_args()
    centres = patch_centres()
    out = ROOT / "data/cache" / f"{args.cohort}_patch"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(ROOT / "data/preprocessed" / args.cohort / "*.nii.gz")))
    n = 0
    for f in files:
        key = Path(f).name.replace(".nii.gz", "")
        dst = out / f"{key}.npy"
        if dst.exists():
            continue
        vol = np.asarray(nib.load(f).dataobj, dtype=np.float32)
        tmp = dst.with_name(dst.stem + ".tmp.npy")
        np.save(tmp, extract(vol, centres))
        __import__("os").replace(tmp, dst)
        n += 1
    print(f"{args.cohort}: {n} new patches, centres {centres.tolist()}", flush=True)


if __name__ == "__main__":
    main()
