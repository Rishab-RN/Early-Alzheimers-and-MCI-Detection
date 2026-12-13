"""N3 (stage-dependent explanations under shift) + N4 (reliability), 3-class, frozen final model (PLAN.md 3.5-3.6).

  python src/xai_mc.py [--limit N]

Attributions: member 0 of the frozen ensemble; Integrated Gradients (32 steps, zero baseline) and Grad-CAM (layer4)
w.r.t. log P(predicted class), whole-brain input (patch stream, if any, held fixed). Predictions/errors = full ensemble.
N3: ROI profiles per cohort x predicted class; cross-cohort Spearman/JSD per class (bootstrap CIs); ADNI split-half;
    AD-prior mass; IG vs Grad-CAM; per-scan drift; explanations after BN-adapt / TENT; ROI-deletion faithfulness;
    full cascading model-randomisation (head -> layer4 -> ... -> stem).
N4: ADRS (CLR -> PCA10 on ADNI val -> Mahalanobis to the predicted class, Ledoit-Wolf) vs MSP, entropy, MC-dropout
    (20 passes), ensemble SD, feature Mahalanobis; combined score (logistic stacking on ADNI val); risk-coverage.
    (Energy is undefined for an ordinal head; predictive entropy is used instead.)
Outputs: results/xai_stats_mc.csv, results/roi_attribution/final_mc_*.csv, results/reliability_mc.csv,
         results/risk_coverage/final_mc_*.csv, results/maps/final_mc_*, results/calibration/final_mc_adrs_ref.npz,
         results/predictions/final_mc_xai_scores.csv (local)
"""
from __future__ import annotations

import argparse
import copy
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluate_mc import frozen_ids
from infer_mc import DEV, bn_adapt, ensemble, load_cohort, load_final, load_member, tent, torch_probs
from mc_common import CIDX, CLASSES, ROOT
from metrics_mc import RES
from xai_reliability import EPS, atlas_on_grid, aurc, maha, maha_fit, roi_profile, save_mean_maps

IG_STEPS = int(os.environ.get("ANN_IG_STEPS", 32))
MC_PASSES = int(os.environ.get("ANN_MC_PASSES", 20))


def tensors(r, dual):
    x = torch.from_numpy(np.load(r.path).astype(np.float32))[None, None].to(DEV)
    xp = torch.from_numpy(np.load(r.ppath).astype(np.float32))[None].to(DEV) if dual else None
    return x, xp


def logp(model, x, xp, c):
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        out = model(x, xp).float()
    return torch.log(torch_probs(out, model.head_name)[:, c]).sum()


def ig(model, x, xp, c, steps=IG_STEPS):
    total = torch.zeros_like(x)
    for a in torch.linspace(1.0 / steps, 1.0, steps):
        xi = (x * a).requires_grad_(True)
        g, = torch.autograd.grad(logp(model, xi, xp, c), xi)
        total += g.float()
    return (x * total / steps)[0, 0].detach().cpu().numpy()


def gradcam(model, x, xp, c):
    store = {}
    def fwd(m, i, o):
        store["a"] = o.detach(); o.register_hook(lambda g: store.__setitem__("g", g.detach()))
    h = model.enc.layer4.register_forward_hook(fwd)
    model.zero_grad(); logp(model, x.clone().requires_grad_(True), xp, c).backward(); h.remove()
    a, g = store["a"].float(), store["g"].float()
    cam = torch.relu((g.mean(dim=(2, 3, 4), keepdim=True) * a).sum(1, keepdim=True))
    return F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)[0, 0].detach().cpu().numpy()


@torch.no_grad()
def feats_probs(model, x, xp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        f = model.features(x, xp).float()
        p = torch_probs(model.head(f).float(), model.head_name)
    return f.cpu().numpy().ravel(), p.cpu().numpy().ravel()


@torch.no_grad()
def mc_dropout(model, x, xp, n=MC_PASSES):
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
    ps = []
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            ps.append(torch_probs(model(x, xp).float(), model.head_name).cpu().numpy().ravel())
    model.eval()
    return float(np.std(ps, 0).mean())


@torch.no_grad()
def deletion_auc(model, x, xp, c, atlas_t, order, steps=(0, 1, 2, 4, 8, 16, 32)):
    vals = []
    for k in steps:
        xm = x.clone()
        for r in order[:k]:
            xm[0, 0][atlas_t == (r + 1)] = 0.0
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            vals.append(torch_probs(model(xm, xp).float(), model.head_name)[0, c].item())
    return float(np.trapezoid(vals, dx=1.0 / (len(vals) - 1)))


def cascade_stages(model):
    st = [("head", model.head)]
    for n in ("layer4", "layer3", "layer2", "layer1"):
        st.append((n, getattr(model.enc, n)))
    st.append(("stem", nn.ModuleList([model.enc.conv1, model.enc.bn1])))
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_external", action="store_true")
    args = ap.parse_args()
    cfg = load_final()
    if not args.no_external and "final_mc" not in frozen_ids():
        raise SystemExit("final_mc not frozen; external XAI refused")
    torch.manual_seed(0); np.random.seed(0); rng = np.random.default_rng(0)
    bias = np.array(cfg["bias"])
    model = load_member(cfg["members"][0])
    dual = model.is_dual
    atlas, labels = atlas_on_grid(cfg.get("res", 2.0)); n_roi = len(labels)
    atlas_t = torch.from_numpy(atlas).to(DEV)
    ad_prior = labels.ad_prior.values.astype(bool)

    adni = load_cohort("adni")
    sets = {"adni_val": adni[(adni.split == "val") & adni.dx_clinical.isin(CLASSES)].reset_index(drop=True)}
    a_pred = pd.read_csv(RES / "predictions/final_mc_adni.csv")
    sets["adni"] = adni.merge(a_pred[["key"]], on="key").reset_index(drop=True)
    if not args.no_external:
        e_pred = pd.read_csv(RES / "predictions/final_mc_oasis3.csv")
        sets["oasis3"] = load_cohort("oasis3").merge(e_pred[["key"]], on="key").reset_index(drop=True)
    if args.limit:
        sets = {k: v.head(args.limit) for k, v in sets.items()}
    ensP = {}
    out = ensemble(cfg, sets["adni_val"]); ensP["adni_val"] = (out["P"], out["sd"])
    for k in [s for s in sets if s != "adni_val"]:
        p = pd.read_csv(RES / f"predictions/final_mc_{k}.csv").set_index("key").loc[sets[k].key]
        ensP[k] = (p[["P_CN", "P_MCI", "P_AD"]].values, p["ens_sd"].values)

    recs, ig_maps, cam_maps = [], {}, {}
    for name, df in sets.items():
        P_ens, sd_ens = ensP[name]
        yhat = (np.log(np.clip(P_ens, 1e-7, 1)) + bias).argmax(1)
        for i, r in enumerate(df.itertuples()):
            x, xp = tensors(r, dual)
            c = int(yhat[i])
            f, p0 = feats_probs(model, x, xp)
            attr = ig(model, x, xp, c); prof = roi_profile(attr, atlas, n_roi)
            cam = gradcam(model, x, xp, c); camp = roi_profile(cam, atlas, n_roi)
            key = f"{name}_{CLASSES[c]}"
            for store, arr in ((ig_maps, np.abs(attr)), (cam_maps, cam)):
                acc = store.setdefault(key, [np.zeros(arr.shape, np.float64), 0]); acc[0] += arr; acc[1] += 1
            recs.append({"set": name, "key": r.key, "dx_clinical": r.dx_clinical, "dx_cdr": r.dx_cdr, "dx_amyloid": r.dx_amyloid,
                         "pred": c, "P_CN": P_ens[i, 0], "P_MCI": P_ens[i, 1], "P_AD": P_ens[i, 2], "ens_sd": sd_ens[i],
                         "mc_sd": mc_dropout(model, x, xp), "feat": f, "prof": prof, "camp": camp})
            model.zero_grad(set_to_none=True)
            if DEV == "cuda" and i % 20 == 0:
                torch.cuda.empty_cache()
            if i % 100 == 0:
                print(f"{name}: {i}/{len(df)}", flush=True)
    R = pd.DataFrame(recs)
    save_mean_maps(ig_maps, "final_mc", cfg.get("res", 2.0))
    save_mean_maps(cam_maps, "final_mc", cfg.get("res", 2.0), suffix="gradcam")
    Pr, CPr, Fm = np.stack(R.prof.values), np.stack(R.camp.values), np.stack(R.feat.values)

    # ---------------- N3 ----------------
    out_roi = RES / "roi_attribution"; out_roi.mkdir(parents=True, exist_ok=True)
    stats, mean_prof = [], {}
    for s in R.set.unique():
        for c in range(3):
            m = (R.set.values == s) & (R.pred.values == c)
            if m.sum() < 5:
                continue
            mean_prof[(s, c)] = Pr[m].mean(0)
            pd.DataFrame({"roi": labels.roi, "mean": Pr[m].mean(0), "sd": Pr[m].std(0), "n": int(m.sum()), "ad_prior": ad_prior}) \
                .sort_values("mean", ascending=False).to_csv(out_roi / f"final_mc_{s}_{CLASSES[c]}.csv", index=False)
            pd.DataFrame({"roi": labels.roi, "mean": CPr[m].mean(0), "sd": CPr[m].std(0), "n": int(m.sum()), "ad_prior": ad_prior}) \
                .sort_values("mean", ascending=False).to_csv(out_roi / f"final_mc_{s}_{CLASSES[c]}_gradcam.csv", index=False)
            mass = Pr[m][:, ad_prior].sum(1)
            stats.append([s, CLASSES[c], "ad_prior_mass", mass.mean(), *np.percentile(mass, [2.5, 97.5]), int(m.sum())])
            stats.append([s, CLASSES[c], "ig_vs_gradcam_spearman", spearmanr(Pr[m].mean(0), CPr[m].mean(0))[0], np.nan, np.nan, int(m.sum())])
    for c in range(3):
        m = (R.set.values == "adni") & (R.pred.values == c)
        if m.sum() >= 10:
            Pt = Pr[m]
            h = [spearmanr(Pt[i[: len(i) // 2]].mean(0), Pt[i[len(i) // 2:]].mean(0))[0] for i in (rng.permutation(len(Pt)) for _ in range(200))]
            stats.append(["adni_split_half", CLASSES[c], "spearman", np.mean(h), *np.percentile(h, [2.5, 97.5]), int(m.sum())])
        for ext in [s for s in R.set.unique() if s not in ("adni", "adni_val")]:
            me = (R.set.values == ext) & (R.pred.values == c)
            if m.sum() < 10 or me.sum() < 10:
                continue
            Pa, Pe = Pr[m], Pr[me]; boots = []
            for _ in range(500):
                a = Pa[rng.integers(0, len(Pa), len(Pa))].mean(0); b = Pe[rng.integers(0, len(Pe), len(Pe))].mean(0)
                boots.append((spearmanr(a, b)[0], jensenshannon(a, b) ** 2))
            boots = np.array(boots)
            stats.append([f"adni_vs_{ext}", CLASSES[c], "spearman", spearmanr(Pa.mean(0), Pe.mean(0))[0], *np.percentile(boots[:, 0], [2.5, 97.5]), int(me.sum())])
            stats.append([f"adni_vs_{ext}", CLASSES[c], "jsd", jensenshannon(Pa.mean(0), Pe.mean(0)) ** 2, *np.percentile(boots[:, 1], [2.5, 97.5]), int(me.sum())])
            drift = np.array([spearmanr(p, Pa.mean(0))[0] for p in Pe])            # per-scan drift
            stats.append([f"{ext}_scan_vs_adni_mean", CLASSES[c], "spearman_per_scan", np.mean(drift), *np.percentile(drift, [2.5, 97.5]), int(me.sum())])
    # MCI vs AD stage contrast within ADNI test: which ROIs gain share from MCI to AD decisions
    if ("adni", 1) in mean_prof and ("adni", 2) in mean_prof:
        d = mean_prof[("adni", 2)] - mean_prof[("adni", 1)]
        pd.DataFrame({"roi": labels.roi, "ad_minus_mci": d, "ad_prior": ad_prior}).sort_values("ad_minus_mci", ascending=False) \
            .to_csv(out_roi / "final_mc_stage_contrast_adni.csv", index=False)
        stats.append(["adni", "AD_vs_MCI", "profile_spearman", spearmanr(mean_prof[("adni", 1)], mean_prof[("adni", 2)])[0], np.nan, np.nan, np.nan])

    # explanations after test-time adaptation (subsample of the external cohort)
    for ext in [s for s in sets if s not in ("adni", "adni_val")]:
        sub = sets[ext].sample(min(120, len(sets[ext])), random_state=0).reset_index(drop=True)
        ref = Pr[(R.set.values == "adni")].mean(0)
        zs = Pr[R.set.values == ext].mean(0)
        stats.append([f"{ext}_zero_shot", "all", "spearman_vs_adni", spearmanr(zs, ref)[0], np.nan, np.nan, int((R.set.values == ext).sum())])
        for mode in ("bnadapt", "tent"):
            mm = bn_adapt(model, sets[ext]) if mode == "bnadapt" else tent(model, sets[ext])
            mm.head_name, mm.is_dual = model.head_name, model.is_dual
            profs = []
            for r in sub.itertuples():
                x, xp = tensors(r, dual)
                _, p = feats_probs(mm, x, xp)
                profs.append(roi_profile(ig(mm, x, xp, int(p.argmax())), atlas, n_roi)); mm.zero_grad(set_to_none=True)
            stats.append([f"{ext}_{mode}", "all", "spearman_vs_adni", spearmanr(np.mean(profs, 0), ref)[0], np.nan, np.nan, len(sub)])
            del mm
            if DEV == "cuda":
                torch.cuda.empty_cache()

    # faithfulness + full cascading randomisation (ADNI test subsample)
    sub = R[R.set == "adni"].head(40)
    src = sets["adni"].set_index("key")
    dl_a, dl_r = [], []
    for r in sub.itertuples():
        x, xp = tensors(SimpleNamespace(path=src.loc[r.key, "path"], ppath=src.loc[r.key, "ppath"]), dual)
        dl_a.append(deletion_auc(model, x, xp, r.pred, atlas_t, np.argsort(-r.prof)))
        dl_r.append(deletion_auc(model, x, xp, r.pred, atlas_t, rng.permutation(n_roi)))
    stats.append(["adni", "all", "deletion_auc_attr", np.mean(dl_a), *np.percentile(dl_a, [2.5, 97.5]), len(dl_a)])
    stats.append(["adni", "all", "deletion_auc_random", np.mean(dl_r), *np.percentile(dl_r, [2.5, 97.5]), len(dl_r)])
    rm = copy.deepcopy(model); rm.head_name, rm.is_dual = model.head_name, model.is_dual
    few = sub.head(15)
    for stage, mod in cascade_stages(rm):
        for m in mod.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        sims = []
        for r in few.itertuples():
            x, xp = tensors(SimpleNamespace(path=src.loc[r.key, "path"], ppath=src.loc[r.key, "ppath"]), dual)
            sims.append(spearmanr(r.prof, roi_profile(ig(rm, x, xp, r.pred), atlas, n_roi))[0]); rm.zero_grad(set_to_none=True)
        stats.append(["adni", f"cascade_{stage}", "randomization_sim", np.nanmean(sims), *np.nanpercentile(sims, [2.5, 97.5]), len(sims)])
    S = pd.DataFrame(stats, columns=["comparison", "cls", "metric", "value", "ci_low", "ci_high", "n"])
    S.round(5).to_csv(RES / "xai_stats_mc.csv", index=False)

    # ---------------- N4 ----------------
    val = R.set.values == "adni_val"
    pred = R.pred.values
    Pm = R[["P_CN", "P_MCI", "P_AD"]].values
    fm = {c: maha_fit(Fm[val][pred[val] == c]) for c in range(3) if (pred[val] == c).sum() > 5}
    feat_score = np.array([maha(Fm[i:i + 1], *fm[c])[0] if c in fm else np.nan for i, c in enumerate(pred)])
    clr = np.log(Pr + EPS); clr -= clr.mean(1, keepdims=True)
    pca = PCA(n_components=min(10, int(val.sum()) - 1)).fit(clr[val])
    Z = pca.transform(clr)
    am = {c: maha_fit(Z[val][pred[val] == c]) for c in range(3) if (pred[val] == c).sum() > 11}
    adrs = np.array([maha(Z[i:i + 1], *am[c])[0] if c in am else np.nan for i, c in enumerate(pred)])
    ref_d = {c: maha(Z[val][pred[val] == c], *am[c]) for c in am}
    cut = float(np.percentile(np.concatenate(list(ref_d.values())), 90))
    (RES / "calibration").mkdir(parents=True, exist_ok=True)
    np.savez(RES / "calibration/final_mc_adrs_ref.npz", pca_mean=pca.mean_, pca_components=pca.components_,
             **{f"mu_{c}": am[c][0] for c in am}, **{f"prec_{c}": am[c][1] for c in am}, cutoff=cut, eps=EPS)
    ent = -(np.clip(Pm, 1e-7, 1) * np.log(np.clip(Pm, 1e-7, 1))).sum(1)
    scores = {"msp": -Pm.max(1), "entropy": ent, "mc_dropout": R.mc_sd.values, "ensemble": R.ens_sd.values,
              "feature_maha": feat_score, "adrs": adrs}
    yv = R.dx_clinical[val].map(CIDX).values
    Xs = np.c_[scores["msp"], scores["mc_dropout"], np.nan_to_num(adrs, nan=np.nanmedian(adrs))]
    stack = LogisticRegression(max_iter=1000).fit(Xs[val], (pred[val] != yv).astype(int))
    scores["combined"] = stack.predict_proba(Xs)[:, 1]
    rel, rc_dir = [], RES / "risk_coverage"; rc_dir.mkdir(parents=True, exist_ok=True)
    for s in [x for x in R.set.unique() if x != "adni_val"]:
        for ld in (["dx_clinical"] if s == "adni" else ["dx_cdr", "dx_clinical", "dx_amyloid"]):
            m = (R.set.values == s) & R[ld].isin(CLASSES).values
            y = R[ld].values[m]; y = pd.Series(y).map(CIDX).values
            err = (pred[m] != y).astype(int)
            if err.sum() < 5 or err.sum() == len(err):
                continue
            for meth, sc in scores.items():
                u = np.nan_to_num(sc[m], nan=np.nanmedian(sc[m]))
                au, cov, risk = aurc(-u, err)
                o = np.argsort(u); acc = lambda q: 1 - err[o][: int(len(o) * q)].mean()
                b = []
                for _ in range(500):
                    j = rng.integers(0, len(err), len(err))
                    if 0 < err[j].sum() < len(j):
                        b.append(roc_auc_score(err[j], u[j]))
                rel.append(["final_mc", meth, s, ld[3:], "err_auroc", roc_auc_score(err, u), *np.percentile(b, [2.5, 97.5]), int(m.sum())])
                for met, v in (("aurc", au), ("acc@80", acc(.8)), ("acc@90", acc(.9)), ("acc@100", 1 - err.mean())):
                    rel.append(["final_mc", meth, s, ld[3:], met, v, np.nan, np.nan, int(m.sum())])
                pd.DataFrame({"coverage": cov, "risk": risk}).iloc[:: max(1, len(cov) // 100)] \
                    .to_csv(rc_dir / f"final_mc_{s}_{ld[3:]}_{meth}.csv", index=False)
    Rel = pd.DataFrame(rel, columns=["run_id", "method", "cohort", "label_def", "metric", "value", "ci_low", "ci_high", "n"])
    Rel.round(5).to_csv(RES / "reliability_mc.csv", index=False)
    R.drop(columns=["feat", "prof", "camp"]).assign(adrs=adrs, feat_maha=feat_score, combined=scores["combined"],
                                                    adrs_flag=adrs > cut).to_csv(RES / "predictions/final_mc_xai_scores.csv", index=False)
    np.save(RES / "predictions/final_mc_roi_profiles.npy", Pr)
    print(S.round(3).to_string(index=False))
    print(Rel[Rel.metric == "err_auroc"].pivot_table(index="method", columns=["cohort", "label_def"], values="value").round(3))


if __name__ == "__main__":
    main()
