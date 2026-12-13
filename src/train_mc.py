"""Train one 3-class CN / MCI / AD model on ADNI (clinical labels only; PROTOCOL amendment 2026-12-09).

  python src/train_mc.py --model resnet3d --head ordinal [--dual] --seed 0 --res 2.0

Checkpoint = best ADNI-validation macro-AUROC (one-vs-rest).
Writes models/runs/<run_id>.pt, results/training_curves/<run_id>.csv (loss + accuracy per epoch),
results/predictions/<run_id>_adni.csv (val + test raw outputs), appends results/runs_index.csv.
External cohorts are never touched here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from mc_common import ROOT, MCDataset, build, load_mc_split, loss_fn, probs_from_out

PFX = os.environ.get("ANN_RUN_PREFIX", "")


def run_name(model: str, head: str, dual: bool, seed: int) -> str:
    return PFX + f"{model}{'_dual' if dual else ''}_cn_mci_ad{'' if head == 'ordinal' else '_' + head}_s{seed}"


@torch.no_grad()
def predict(model, df, dual, device, bs=4) -> np.ndarray:
    model.eval(); out = []
    dl = DataLoader(MCDataset(df.path, df.y, df.ppath if dual else None), batch_size=bs, num_workers=0)
    for x, xp, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            o = model(x.to(device), xp.to(device) if dual else None)
        out.append(o.float().cpu())
    return torch.cat(out).numpy()


def macro_auc(y, p) -> float:
    try:
        return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2]))
    except ValueError:
        return float("nan")


def atomic_save(obj, path) -> None:
    """Write to a temp file then rename, so a power cut never leaves a half-written checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def git_hash() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet3d", choices=["resnet3d", "medicalnet"])
    ap.add_argument("--head", default="ordinal", choices=["ordinal", "softmax"])
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap train/val size")
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_id = run_name(args.model, args.head, args.dual, args.seed) + ("_dbg" if args.limit else "")

    data = load_mc_split(args.res, args.dual)
    if args.limit:
        data = {k: v.sample(min(len(v), args.limit), random_state=0).reset_index(drop=True) for k, v in data.items()}
    tr, va = data["train"], data["val"]
    print(f"{run_id}: train {len(tr)} {np.bincount(tr.y, minlength=3).tolist()}, "
          f"val {len(va)} {np.bincount(va.y, minlength=3).tolist()}", flush=True)

    freq = np.bincount(tr.y, minlength=3) / len(tr)
    w = (1 / 3) / freq[tr.y.values]                                  # class-balanced sampling
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
    dl_tr = DataLoader(MCDataset(tr.path, tr.y, tr.ppath if args.dual else None, augment=True), batch_size=args.bs,
                       sampler=sampler, num_workers=args.workers, pin_memory=True, drop_last=True)

    def make():
        model = build(args.model, args.head, args.dual).to(device)
        if args.grad_ckpt:
            from torch.utils.checkpoint import checkpoint
            for name in ("layer1", "layer2", "layer3", "layer4"):
                layer = getattr(model.enc, name)
                layer.forward = (lambda o: (lambda x: checkpoint(o, x, use_reentrant=False)))(layer.forward)
        base_lr = args.lr * (0.3 if args.model == "medicalnet" else 1.0)
        groups = [{"params": model.enc.parameters(), "lr": base_lr},
                  {"params": [p for n, p in model.named_parameters() if not n.startswith("enc.")], "lr": args.lr}]
        opt = torch.optim.AdamW(groups, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
        return model, opt, sched, scaler

    model, opt, sched, scaler = make()
    ckpt = ROOT / "models/runs" / f"{run_id}.pt"; ckpt.parent.mkdir(parents=True, exist_ok=True)
    curves = ROOT / "results/training_curves" / f"{run_id}.csv"; curves.parent.mkdir(parents=True, exist_ok=True)
    best, best_ep, hist, t0, start = -1.0, 0, [], time.time(), 1
    last = ckpt.with_name(f"{run_id}_last.pt")                  # per-epoch resume state (power-loss safety)
    if last.exists():
        try:
            st = torch.load(last, map_location=device, weights_only=False)
            if {k: v for k, v in st["args"].items() if k != "workers"} == {k: v for k, v in vars(args).items() if k != "workers"}:
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
                scaler.load_state_dict(st["scaler"])
                best, best_ep, hist, start = st["best"], st["best_ep"], st["hist"], st["epoch"] + 1
                t0 = time.time() - 60 * hist[-1]["minutes"]
                torch.set_rng_state(st["rng_torch"].cpu()); np.random.set_state(st["rng_np"]); random.setstate(st["rng_py"])
                if device == "cuda" and st.get("rng_cuda") is not None:
                    torch.cuda.set_rng_state(st["rng_cuda"].cpu())
                print(f"resumed {run_id} from epoch {st['epoch']} (best {best:.4f} @ {best_ep})", flush=True)
            else:
                print("resume state has different arguments; starting fresh", flush=True)
        except Exception as e:                                   # unreadable state (e.g. cut mid-write) -> fresh start
            print(f"could not resume ({e}); starting fresh", flush=True)
            best, best_ep, hist, t0, start = -1.0, 0, [], time.time(), 1
            model, opt, sched, scaler = make()
    for ep in range(start, args.epochs + 1):
        if start > 1 and ep - best_ep >= args.patience:
            break
        model.train(); tot, nb, corr, n = 0.0, 0, 0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, xp, y) in enumerate(dl_tr):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = model(x.to(device, non_blocking=True), xp.to(device) if args.dual else None)
                loss = loss_fn(out, y.to(device), args.head) / args.accum
            scaler.scale(loss).backward()
            if (i + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            pred = probs_from_out(out.detach().float().cpu().numpy(), args.head).argmax(1)
            corr += int((pred == y.numpy()).sum()); n += len(y)
            tot += loss.item() * args.accum; nb += 1
        sched.step()
        vo = predict(model, va, args.dual, device, args.bs)
        vp = probs_from_out(vo, args.head)
        vloss = float(loss_fn(torch.tensor(vo), torch.tensor(va.y.values), args.head))
        vauc = macro_auc(va.y, vp)
        vacc = float((vp.argmax(1) == va.y.values).mean())
        vbacc = float(np.mean([(vp.argmax(1)[va.y.values == c] == c).mean() for c in range(3)]))
        peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": vloss, "train_acc": corr / max(n, 1),
                     "val_acc": vacc, "val_bacc": vbacc, "val_auc": vauc, "lr": sched.get_last_lr()[0],
                     "minutes": (time.time() - t0) / 60, "peak_gb": peak})
        print(f"ep {ep:3d} train {tot / max(nb, 1):.4f} acc {corr / max(n, 1):.3f} | val {vloss:.4f} acc {vacc:.3f} "
              f"bacc {vbacc:.3f} mAUC {vauc:.4f} ({(time.time() - t0) / 60:.1f} min, peak {peak:.2f} GB)", flush=True)
        if vauc > best:
            best, best_ep = vauc, ep
            atomic_save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "val_auc": vauc}, ckpt)
        pd.DataFrame(hist).to_csv(curves, index=False)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                     "args": vars(args), "epoch": ep, "best": best, "best_ep": best_ep, "hist": hist,
                     "rng_torch": torch.get_rng_state(), "rng_np": np.random.get_state(), "rng_py": random.getstate(),
                     "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None}, last)
        if ep - best_ep >= args.patience:
            print(f"early stop at {ep}; best epoch {best_ep}", flush=True)
            break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    rows = []
    for s in ("val", "test"):
        d = data[s]
        o = predict(model, d, args.dual, device, args.bs)
        rows.append(pd.DataFrame({"key": d.key, "split": s, "y_true": d.y, "o0": o[:, 0], "o1": o[:, 1], "o2": o[:, 2]}))
    pred_dir = ROOT / "results/predictions"; pred_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(pred_dir / f"{run_id}_adni.csv", index=False)

    idx = ROOT / "results/runs_index.csv"
    new = not idx.exists()
    with idx.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["run_id", "timestamp", "git_hash", "model", "task", "label_def", "seed", "config_path", "frozen", "status"])
        wr.writerow([run_id, time.strftime("%Y-%m-%dT%H:%M"), git_hash(), args.model, "cn_mci_ad", "clinical", args.seed,
                     json.dumps(vars(args)), False, f"done best_val_mauc={best:.4f}@{best_ep}"])
    last.unlink(missing_ok=True)                                 # run fully recorded; resume state no longer needed
    print(f"done {run_id}: best val macro-AUROC {best:.4f} at epoch {best_ep}; {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
