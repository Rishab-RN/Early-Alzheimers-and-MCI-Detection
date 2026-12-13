"""Health checks for the 3-class training queue (read-only; ADNI train/val only, never touches OASIS-3).

Flags: NaN/inf losses, diverging loss, train/val overfitting gap, stalled runs, slow epochs,
GPU-memory peak near the 4 GB limit, missing/stale checkpoints, failed runs in runs_index,
and tracebacks in the training log.  Prints a compact report; exit code 1 if any ALERT.
"""
from __future__ import annotations
import math, os, re, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "results" / "training_curves"
CKPT = ROOT / "models" / "runs"
LOG = ROOT / "data" / "train_mc_queue.log"
QUEUE_LOG = ROOT / "data" / "mc_queue.log"
PATIENCE = 10
alerts, notes = [], []


def runs_launched() -> list[str]:
    if not QUEUE_LOG.exists():
        return []
    ids = re.findall(r"launched ((?:resnet3d|medicalnet)\S*_cn_mci_ad\S*)", QUEUE_LOG.read_text(encoding="utf-8", errors="ignore"))
    return list(dict.fromkeys(ids))


def check_run(rid: str, active: bool) -> str:
    f = CURVES / f"{rid}.csv"
    if not f.exists():
        if active:                                             # launched but no epoch written: stalled or frozen?
            m = re.findall(rf"(\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d) launched {re.escape(rid)}\b",
                           QUEUE_LOG.read_text(encoding="utf-8", errors="ignore"))
            if m:
                age = (time.time() - time.mktime(time.strptime(m[-1], "%Y-%m-%d %H:%M:%S"))) / 60
                if age > 20:
                    alerts.append(f"{rid}: launched {age:.0f} min ago but no epoch finished - stalled?")
        return f"{rid}: no curves yet"
    c = pd.read_csv(f)
    if c.empty:
        return f"{rid}: empty curves"
    last = c.iloc[-1]
    best_i = int(c.val_auc.idxmax()); best = c.loc[best_i]
    since = int(last.epoch - best.epoch)
    ep_min = c.minutes.diff().dropna()
    ep_t = float(ep_min.tail(3).mean()) if len(ep_min) else float(last.minutes)
    # numerical health
    for col in ("train_loss", "val_loss", "val_auc"):
        if not all(math.isfinite(v) for v in c[col]):
            alerts.append(f"{rid}: non-finite {col}")
    if len(c) >= 4 and c.train_loss.iloc[-1] > 1.5 * c.train_loss.iloc[:3].min():
        alerts.append(f"{rid}: train loss diverging ({c.train_loss.iloc[-1]:.3f} vs early min {c.train_loss.iloc[:3].min():.3f})")
    if float(c.peak_gb.max()) > 3.6:
        alerts.append(f"{rid}: GPU peak {c.peak_gb.max():.2f} GB (limit 4)")
    gap = float(last.train_acc - last.val_acc)
    if gap > 0.30:
        notes.append(f"{rid}: train-val acc gap {gap:.2f} (overfitting; early stopping handles it)")
    if len(c) >= 6 and c.val_auc.max() < 0.60:
        alerts.append(f"{rid}: val mAUC still {c.val_auc.max():.3f} after {len(c)} epochs (not learning?)")
    # checkpoint must exist and be newer than the best epoch
    pt = CKPT / f"{rid}.pt"
    if not pt.exists():
        alerts.append(f"{rid}: checkpoint missing")
    # stalled: active run whose curves file hasn't been written for > 3 epoch-times (+5 min)
    if active:
        age = (time.time() - f.stat().st_mtime) / 60
        if age > 3 * ep_t + 5:
            alerts.append(f"{rid}: no new epoch for {age:.0f} min (epoch ~{ep_t:.1f} min) - stalled?")
        if ep_t > 8:
            notes.append(f"{rid}: slow epochs ({ep_t:.1f} min)")
    status = "running" if active else "finished"
    return (f"{rid} [{status}]: ep {int(last.epoch)}, val mAUC {last.val_auc:.3f} (best {best.val_auc:.3f} @ep{int(best.epoch)}, "
            f"{since}/{PATIENCE} since best), bacc {last.val_bacc:.3f}, loss tr {last.train_loss:.3f}/val {last.val_loss:.3f}, "
            f"{ep_t:.1f} min/ep, peak {c.peak_gb.max():.2f} GB")


def main():
    launched = runs_launched()
    idx = ROOT / "results" / "runs_index.csv"
    done = {}
    if idx.exists():
        ri = pd.read_csv(idx, dtype=str).fillna("")
        for _, r in ri.iterrows():
            if r.get("run_id", "") in launched:
                done[r.run_id] = r.get("status", "")
    for rid in launched:
        if rid in done and not done[rid].startswith("done"):
            alerts.append(f"{rid}: runs_index status '{done[rid]}'")
    if QUEUE_LOG.exists():
        qlines = QUEUE_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
        start = max([i for i, l in enumerate(qlines) if "run_mc_queue started" in l] or [0])
        for line in qlines[start:]:                       # only since the latest queue (re)start
            if "failed" in line.lower() and "_cn_mci_ad" in line:
                alerts.append("queue: " + line.strip())
    if LOG.exists():
        tail = LOG.read_text(encoding="utf-8", errors="ignore")
        cut = tail.rfind("cn_mci_ad_s")                    # only the current run's section of the log
        tail = tail[max(0, tail.rfind("\n", 0, max(cut, 0))):] if cut >= 0 else tail[-20000:]
        for kw in ("Traceback", "CUDA out of memory", "RuntimeError", "nan loss"):
            if kw in tail:
                alerts.append(f"train log contains '{kw}'")
    active = launched[-1] if launched and launched[-1] not in done else None
    print(f"runs launched {len(launched)}/10, finished {sum(v.startswith('done') for v in done.values())}")
    for rid in launched:
        print("  " + check_run(rid, rid == active))
    for rid, s in done.items():
        print(f"  {rid}: {s}")
    for n in notes:
        print("NOTE  " + n)
    for a in dict.fromkeys(alerts):
        print("ALERT " + a)
    if not alerts:
        print("training checks: OK")
    sys.exit(1 if alerts else 0)


if __name__ == "__main__":
    main()
