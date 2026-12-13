"""3-class tables + figures, generated from results/ only (PLAN.md 3.8). Aggregate statistics only, no subject keys.

Tables -> results/tables_mc/*.csv|.md : main results, per-class, comparisons, dataset counts, compute feasibility
Figures -> results/figures_mc/*.png    : training curves, confusion matrices, OvR ROC, model comparison, Shapley
                                         decomposition, label migration, continuum score, reliability, stage ROI profiles
Also writes results/compute.csv. Each section is skipped if its inputs do not exist yet.
"""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB, FIG = RES / "tables_mc", RES / "figures_mc"
CLASSES = ["CN", "MCI", "AD"]
# reference categorical palette (dataviz skill, validated light mode), fixed order: blue, orange, aqua, yellow, magenta
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
CLS_COL = dict(zip(CLASSES, SERIES[:3]))
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
NAMES = {"final_mc": "Final ensemble", "resnet3d_cn_mci_ad": "3D ResNet (scratch)", "medicalnet_cn_mci_ad": "MedicalNet (transfer)",
         "dual_cn_mci_ad": "Dual-stream", "resnet3d_cn_mci_ad_softmax": "ResNet softmax head",
         "resnet3d+medicalnet_cn_mci_ad": "ResNet + MedicalNet", "all_ordinal_cn_mci_ad": "All ordinal",
         "mlp_cn_mci_ad": "MLP (simple ANN)", "hv_age_cn_mci_ad": "Hippocampal vol. + age", "age_only_cn_mci_ad": "Age only",
         "fusion_mc": "MRI + clinical fusion", "clinical_only_mc": "Clinical only", "final_mc_bnadapt": "Final + BN-adapt",
         "final_mc_tent": "Final + TENT", "final_mc_notta": "Final, no TTA"}
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "figure.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); plt.close(fig)


def md(df: pd.DataFrame, name: str):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.astype(str).values]
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(v, lo, hi):
    return f"{v:.3f} ({lo:.3f}-{hi:.3f})" if pd.notna(lo) else f"{v:.3f}"


def main_tables():
    m = pd.read_csv(RES / "metrics.csv")
    m = m[(m.task == "cn_mci_ad") | m.task.isin(["cn_ad", "cn_mci", "mci_ad"]) & m.run_id.isin(NAMES)]
    m = m[m.run_id.isin(NAMES) & (m.subset == "all")]
    if m.empty:
        return
    keep = ["macro_auroc", "bal_acc", "accuracy", "macro_f1", "macro_precision", "macro_recall", "kappa_qw", "ece"]
    rows = []
    for (rid, coh, ld), g in m[m.task == "cn_mci_ad"].groupby(["run_id", "cohort", "label_def"]):
        g = g.set_index("metric")
        r = {"model": NAMES[rid], "cohort": coh, "labels": ld, "n": int(g["n"].iloc[0])}
        for k in keep:
            if k in g.index:
                r[k] = fmt(g.loc[k, "value"], g.loc[k, "ci_low"], g.loc[k, "ci_high"])
        pa = m[(m.run_id == rid) & (m.cohort == coh) & (m.label_def == ld) & (m.task != "cn_mci_ad") & (m.metric == "auroc")]
        for _, p in pa.iterrows():
            r[f"auroc_{p.task}"] = fmt(p.value, p.ci_low, p.ci_high)
        rows.append(r)
    md(pd.DataFrame(rows).sort_values(["cohort", "labels", "model"]), "main_results")
    f = m[(m.run_id == "final_mc") & (m.task == "cn_mci_ad")]
    pc = []
    for (coh, ld), g in f.groupby(["cohort", "label_def"]):
        g = g.set_index("metric")
        for c in CLASSES:
            pc.append({"cohort": coh, "labels": ld, "class": c, **{k: fmt(g.loc[f"{k}_{c}", "value"], g.loc[f"{k}_{c}", "ci_low"], g.loc[f"{k}_{c}", "ci_high"])
                                                               for k in ("precision", "recall", "f1", "auroc") if f"{k}_{c}" in g.index}})
    md(pd.DataFrame(pc), "per_class_final")


def fig_model_comparison():
    m = pd.read_csv(RES / "metrics.csv")
    m = m[(m.task == "cn_mci_ad") & (m.metric == "macro_auroc") & (m.subset == "all") & m.run_id.isin(NAMES)]
    panels = [("adni", "clinical", "ADNI test (clinical labels)"), ("oasis3", "cdr", "OASIS-3 external (CDR labels)")]
    panels = [p for p in panels if ((m.cohort == p[0]) & (m.label_def == p[1])).any()]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2), squeeze=False)
    for ax, (coh, ld, title) in zip(axes[0], panels):
        g = m[(m.cohort == coh) & (m.label_def == ld)].sort_values("value")
        y = np.arange(len(g))
        cols = [SERIES[0] if r == "final_mc" else "#9db9dc" for r in g.run_id]
        ax.barh(y, g.value - .5, left=.5, height=.6, color=cols)
        ax.errorbar(g.value, y, xerr=[g.value - g.ci_low, g.ci_high - g.value], fmt="none", ecolor=INK2, lw=.7, capsize=1.5)
        for yi, v in zip(y, g.value):
            ax.text(v + .01, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(y, [NAMES[r] for r in g.run_id]); ax.set_xlim(.5, 1.0); ax.set_xlabel("Macro-AUROC (95% CI)")
        ax.set_title(title, fontsize=8, color=INK); ax.grid(axis="y", visible=False)
    save(fig, "model_comparison")


def fig_confusions():
    items = [(f, Path(f).stem) for f in sorted(glob.glob(str(RES / "confusion/final_mc_*.csv")))]
    items = [(f, s) for f, s in items if s.count("_") <= 3 and not any(t in s for t in ("bnadapt", "tent", "notta", "win180"))]
    if not items:
        return
    fig, axes = plt.subplots(1, len(items), figsize=(2.3 * len(items), 2.3), squeeze=False)
    for ax, (f, s) in zip(axes[0], items):
        d = pd.read_csv(f).pivot(index="true", columns="pred", values="count").loc[CLASSES, CLASSES]
        r = d.values / d.values.sum(1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{d.values[i, j]}\n{r[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if r[i, j] > .55 else INK)
        ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES); ax.grid(False)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        coh, ld = s.replace("final_mc_", "").split("_")[:2]
        ax.set_title(f"{'ADNI test' if coh == 'adni' else 'OASIS-3'} - {ld}", fontsize=8)
    save(fig, "confusion_final")


def fig_roc():
    fs = [f for f in sorted(glob.glob(str(RES / "curves/final_mc_*_roc_ovr.csv"))) if Path(f).stem.count("_") == 5]
    if not fs:
        return
    fig, axes = plt.subplots(1, len(fs), figsize=(2.6 * len(fs), 2.6), squeeze=False)
    for ax, f in zip(axes[0], fs):
        d = pd.read_csv(f)
        for c in CLASSES:
            g = d[d.cls == c]
            ax.plot(g.x, g.y, color=CLS_COL[c], lw=1.5, label=f"{c} vs rest")
        ax.plot([0, 1], [0, 1], ls="--", color=GRID, lw=.8)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        coh, ld = Path(f).stem.replace("final_mc_", "").split("_")[:2]
        ax.set_title(f"{'ADNI test' if coh == 'adni' else 'OASIS-3'} - {ld}", fontsize=8); ax.legend(frameon=False, fontsize=6.5)
    save(fig, "roc_ovr_final")


def fig_curves():
    fs = sorted(glob.glob(str(RES / "training_curves/*cn_mci_ad*.csv")))
    fs = [f for f in fs if "_dbg" not in f and not Path(f).stem.startswith(("t_", "proto"))]
    if not fs:
        return
    fig, axes = plt.subplots(len(fs), 2, figsize=(6, 1.6 * len(fs)), squeeze=False)
    for (a1, a2), f in zip(axes, fs):
        d = pd.read_csv(f)
        a1.plot(d.epoch, d.train_loss, color=SERIES[0], lw=1.2, label="train"); a1.plot(d.epoch, d.val_loss, color=SERIES[1], lw=1.2, label="val")
        a2.plot(d.epoch, d.train_acc, color=SERIES[0], lw=1.2, label="train acc"); a2.plot(d.epoch, d.val_acc, color=SERIES[1], lw=1.2, label="val acc")
        if "val_auc" in d:
            a2.plot(d.epoch, d.val_auc, color=SERIES[2], lw=1.2, label="val macro-AUROC")
        a1.set_ylabel(Path(f).stem.replace("_cn_mci_ad", ""), fontsize=6.5)
        a1.set_title("Loss", fontsize=7); a2.set_title("Accuracy / AUROC", fontsize=7)
    axes[0, 0].legend(frameon=False, fontsize=6); axes[0, 1].legend(frameon=False, fontsize=6)
    axes[-1, 0].set_xlabel("Epoch"); axes[-1, 1].set_xlabel("Epoch")
    save(fig, "training_curves_mc")


def fig_shift():
    f = RES / "shift_mc.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    comps = [("total_drop", "Total drop"), ("shapley_label", "Label definition"), ("shapley_age_sex", "Age / sex"),
             ("shapley_field", "Field strength"), ("residual", "Residual")]
    for ax, h in zip(axes, ("dx_amyloid", "dx_cdr")):
        g = d[d.harmonised_label == h].set_index("component")
        v = [g.loc[c, "value"] for c, _ in comps]
        lo = [g.loc[c, "value"] - g.loc[c, "ci_low"] for c, _ in comps]; hi = [g.loc[c, "ci_high"] - g.loc[c, "value"] for c, _ in comps]
        cols = [INK2] + SERIES[:3] + ["#b0b0b0"]
        ax.bar(range(5), v, color=cols, width=.6); ax.errorbar(range(5), v, yerr=[lo, hi], fmt="none", ecolor=INK, lw=.6, capsize=1.5)
        ax.axhline(0, color=INK2, lw=.6); ax.set_xticks(range(5), [n for _, n in comps], rotation=25, ha="right")
        ax.set_title(f"Harmonised label = {h[3:]}", fontsize=8)
    axes[0].set_ylabel("Macro-AUROC drop (ADNI - OASIS-3)")
    save(fig, "shapley_shift")


def fig_migration():
    f = RES / "label_migration_mc.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    pairs = [("dx_clinical", "dx_cdr"), ("dx_clinical", "pred"), ("dx_cdr", "pred")]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for ax, (a, b) in zip(axes, pairs):
        g = d[(d.row_def == a) & (d.col_def == b)].pivot(index="row", columns="col", values="count").loc[CLASSES, CLASSES]
        r = g.values / np.maximum(g.values.sum(1, keepdims=True), 1)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{g.values[i, j]}", ha="center", va="center", fontsize=6.5, color="white" if r[i, j] > .55 else INK)
        ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
        ax.set_ylabel(a[3:] if a != "pred" else "model"); ax.set_xlabel(b[3:] if b != "pred" else "model prediction")
    fig.suptitle("OASIS-3 label migration", fontsize=8)
    save(fig, "label_migration")


def fig_continuum():
    f = RES / "continuum_scores_mc.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    sets = [("adni", "clinical"), ("oasis3", "cdr"), ("oasis3", "clinical")]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True)
    for ax, (coh, ld) in zip(axes, sets):
        g = d[(d.cohort == coh) & (d.label_def == ld)]
        data = [g[g.label == c].score.values for c in CLASSES]
        if any(len(x) == 0 for x in data):
            continue
        parts = ax.violinplot(data, showmedians=True, widths=.7)
        for b, c in zip(parts["bodies"], CLASSES):
            b.set_facecolor(CLS_COL[c]); b.set_alpha(.75); b.set_edgecolor("white")
        for k in ("cmedians", "cmins", "cmaxes", "cbars"):
            parts[k].set_color(INK2); parts[k].set_linewidth(.7)
        ax.set_xticks([1, 2, 3], [f"{c}\n(n={len(x)})" for c, x in zip(CLASSES, data)])
        ax.set_title(f"{'ADNI test' if coh == 'adni' else 'OASIS-3'} - {ld} labels", fontsize=8)
    axes[0].set_ylabel("MRI continuum score g(x)")
    save(fig, "continuum_score")
    c = RES / "continuum_mc.csv"
    if c.exists():
        md(pd.read_csv(c).round(3), "continuum")


def fig_reliability():
    f = RES / "reliability_mc.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[d.metric == "err_auroc"]
    panels = [(c, l) for c, l in (("adni", "clinical"), ("oasis3", "cdr")) if ((d.cohort == c) & (d.label_def == l)).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 2.4), squeeze=False, sharey=True)
    order = ["msp", "entropy", "mc_dropout", "ensemble", "feature_maha", "adrs", "combined"]
    for ax, (coh, ld) in zip(axes[0], panels):
        g = d[(d.cohort == coh) & (d.label_def == ld)].set_index("method").reindex(order).dropna(subset=["value"])
        cols = [SERIES[1] if m == "adrs" else (SERIES[2] if m == "combined" else "#9db9dc") for m in g.index]
        ax.bar(range(len(g)), g.value - .5, bottom=.5, color=cols, width=.6)
        ax.errorbar(range(len(g)), g.value, yerr=[g.value - g.ci_low, g.ci_high - g.value], fmt="none", ecolor=INK2, lw=.6, capsize=1.5)
        ax.axhline(.5, color=INK2, lw=.6, ls="--")
        ax.set_xticks(range(len(g)), [m.replace("_", " ") for m in g.index], rotation=30, ha="right")
        ax.set_title(f"{'ADNI test' if coh == 'adni' else 'OASIS-3'} - {ld}", fontsize=8)
    axes[0, 0].set_ylabel("Error-detection AUROC")
    save(fig, "reliability_mc")
    md(d.round(3), "reliability")


def fig_stage_rois():
    fs = {c: RES / f"roi_attribution/final_mc_adni_{c}.csv" for c in ("MCI", "AD")}
    if not all(f.exists() for f in fs.values()):
        return
    top = set()
    D = {c: pd.read_csv(f).set_index("roi")["mean"] for c, f in fs.items()}
    for s in D.values():
        top |= set(s.nlargest(8).index)
    top = sorted(top, key=lambda r: -D["AD"].get(r, 0))
    fig, ax = plt.subplots(figsize=(4.6, .22 * len(top) + .8))
    y = np.arange(len(top))
    ax.barh(y - .19, [D["MCI"].get(r, 0) for r in top], .36, color=CLS_COL["MCI"], label="MCI decisions")
    ax.barh(y + .19, [D["AD"].get(r, 0) for r in top], .36, color=CLS_COL["AD"], label="AD decisions")
    ax.set_yticks(y, top, fontsize=6.5); ax.invert_yaxis(); ax.set_xlabel("Share of |IG| attribution (ADNI test)")
    ax.legend(frameon=False, fontsize=6.5); ax.grid(axis="y", visible=False)
    save(fig, "stage_roi_profiles")
    x = RES / "xai_stats_mc.csv"
    if x.exists():
        md(pd.read_csv(x).round(3), "xai_stats")


def dataset_counts():
    rows = []
    for c in ("adni", "oasis3"):
        lab = pd.read_csv(ROOT / f"data/labels/{c}_labels.csv")
        ok = set()
        for q in glob.glob(str(ROOT / f"data/preprocessed/{c}/qc_*.csv")):
            try:
                d = pd.read_csv(q); ok |= set(d[(d.status == "ok") & (d.reg_corr >= 0.3)].key)
            except pd.errors.EmptyDataError:
                pass
        for ld in ("dx_clinical", "dx_cdr", "dx_amyloid"):
            for cl in CLASSES:
                s = lab[lab[ld] == cl]
                rows.append({"cohort": c, "labels": ld[3:], "class": cl, "n_labelled": len(s), "n_after_qc": int(s.key.isin(ok).sum())})
    md(pd.DataFrame(rows), "dataset_counts")


def compute_table():
    rows = []
    for c in ("adni", "oasis3"):
        t = []
        for q in glob.glob(str(ROOT / f"data/preprocessed/{c}/qc_*.csv")):
            try:
                t.append(pd.read_csv(q).seconds)
            except (pd.errors.EmptyDataError, AttributeError):
                pass
        if t:
            s = pd.concat(t).dropna()
            rows.append({"stage": f"preprocessing {c} (N4+HD-BET+affine)", "n": len(s), "median_s_per_scan": round(s.median(), 1),
                         "total_h": round(s.sum() / 3600, 1), "peak_gpu_gb": np.nan})
    for f in sorted(glob.glob(str(RES / "training_curves/*cn_mci_ad*.csv"))):
        if "_dbg" in f or Path(f).stem.startswith(("t_", "mlp")):
            continue
        d = pd.read_csv(f)
        if "minutes" not in d:
            continue
        rows.append({"stage": f"train {Path(f).stem}", "n": len(d), "median_s_per_scan": np.nan,
                     "total_h": round(d.minutes.iloc[-1] / 60, 2), "peak_gpu_gb": round(d.peak_gb.max(), 2),
                     "min_per_epoch": round(d.minutes.iloc[-1] / len(d), 2)})
    if rows:
        out = pd.DataFrame(rows); out.insert(0, "hardware", "RTX 3050 Ti Laptop 4 GB, 16 CPU threads")
        out.to_csv(RES / "compute.csv", index=False); md(out, "compute")


def main():
    for fn in (main_tables, fig_model_comparison, fig_confusions, fig_roc, fig_curves, fig_shift, fig_migration,
               fig_continuum, fig_reliability, fig_stage_rois, dataset_counts, compute_table):
        try:
            fn(); print("ok", fn.__name__, flush=True)
        except Exception as e:                      # one missing input must not block the rest
            print("skip", fn.__name__, type(e).__name__, e, flush=True)
    for name in ("comparisons_mc", "fusion_compare_mc", "shift_mc", "error_anatomy_mc"):
        f = RES / f"{name}.csv"
        if f.exists():
            md(pd.read_csv(f).round(4), name)


if __name__ == "__main__":
    main()
