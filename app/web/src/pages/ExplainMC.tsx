import { useState } from "react";
import { api, fmt, type Row } from "../lib/api";
import { useApi } from "../lib/useApi";
import { C, Chart } from "../components/Chart";
import { Kpi, Note, Pending, Seg } from "../components/ui";
import { BrainViewer } from "./Explain";

/** 3-class explanations of the frozen final model: per-class region profiles, cross-cohort agreement, sanity tests. */
type Cls = "CN" | "MCI" | "AD";
type Coh = "adni" | "oasis3";
const CASCADE: [string, string][] = [["cascade_head", "Head"], ["cascade_layer4", "Block 4"], ["cascade_layer3", "Block 3"],
  ["cascade_layer2", "Block 2"], ["cascade_layer1", "Block 1"], ["cascade_stem", "Stem"]];
const isPrior = (r: Row) => String(r.ad_prior) === "true" || r.ad_prior === true;

export default function ExplainMC() {
  const [cls, setCls] = useState<Cls>("AD");
  const [coh, setCoh] = useState<Coh>("adni");
  const [meth, setMeth] = useState<"ig" | "gradcam">("ig");
  const maps = useApi(api.maps);
  const suf = meth === "gradcam" ? "_gradcam" : "";
  const roi = useApi(() => Promise.all((["adni", "oasis3"] as Coh[]).map((c) => api.file("roi_attribution", `final_mc_${c}_${cls}${suf}`))), [cls, meth]);
  const xs = useApi(() => api.table("xai_stats_mc"));
  const mapName = maps.data?.names.find((n) => n === `final_mc_${coh}_${cls}_mean_${meth}`) ?? null;
  const st = (cmp: string, c: string, metric: string) => (xs.data?.rows ?? []).find((r) => r.comparison === cmp && r.cls === c && r.metric === metric);
  const [a, o] = roi.data ?? [null, null];
  const top = (a?.rows ?? []).slice(0, 15);
  const oByRoi = new Map((o?.rows ?? []).map((r) => [r.roi, r]));
  const bars = [
    { type: "bar", orientation: "h", name: "ADNI", y: top.map((r) => r.roi), x: top.map((r) => r.mean), marker: { color: top.map((r) => (isPrior(r) ? C.int : C.soft)) } },
    ...(o ? [{ type: "bar", orientation: "h", name: "OASIS-3", y: top.map((r) => r.roi), x: top.map((r) => (oByRoi.get(r.roi) as Row | undefined)?.mean ?? null), marker: { color: C.ext } }] : []),
  ];
  const casc = CASCADE.map(([k]) => st("adni", k, "randomization_sim"));
  const tta = [["oasis3_zero_shot", "Zero-shot"], ["oasis3_bnadapt", "BN-adapt"], ["oasis3_tent", "TENT"]].map(([k, l]) => [l, st(k, "all", "spearman_vs_adni")] as const);
  return (
    <>
      <div className="flex flex-wrap items-center gap-4">
        <Seg value={cls} onChange={setCls} options={[["CN", "Explaining CN"], ["MCI", "Explaining MCI"], ["AD", "Explaining AD"]]} />
        <Seg value={coh} onChange={setCoh} options={[["adni", "ADNI"], ["oasis3", "OASIS-3"]]} />
        <Seg value={meth} onChange={setMeth} options={[["ig", "Integrated Gradients"], ["gradcam", "Grad-CAM"]]} />
      </div>
      <div className="grid gap-6 lg:grid-cols-[1.25fr_1fr]">
        <BrainViewer mapName={mapName} />
        <div className="grid grid-cols-2 content-start gap-4">
          <Kpi label={`AD-region focus, ${cls} (ADNI)`} value={fmt(st("adni", cls, "ad_prior_mass")?.value, 2)} sub="share of attribution in a-priori AD regions" />
          <Kpi label={`AD-region focus, ${cls} (OASIS-3)`} value={fmt(st("oasis3", cls, "ad_prior_mass")?.value, 2)} sub="same measure on the external cohort" tone="ext" />
          <Kpi label="Cross-cohort agreement" value={fmt(st("adni_vs_oasis3", cls, "spearman")?.value, 3)}
            sub={`Spearman of ADNI vs OASIS-3 region profiles (ADNI split-half ${fmt(st("adni_split_half", cls, "spearman")?.value, 3)})`} tone="ink" />
          <Kpi label="Per-scan agreement (OASIS-3)" value={fmt(st("oasis3_scan_vs_adni_mean", cls, "spearman_per_scan")?.value, 2)}
            sub={`mean Spearman of each OASIS-3 scan with the ADNI mean (95% of scans ${fmt(st("oasis3_scan_vs_adni_mean", cls, "spearman_per_scan")?.ci_low, 2)}–${fmt(st("oasis3_scan_vs_adni_mean", cls, "spearman_per_scan")?.ci_high, 2)})`} tone="ink" />
        </div>
      </div>
      {a ? (
        <Chart title={`Top 15 regions when the model explains ${cls}`} subtitle="Dark indigo = a-priori Alzheimer's regions (hippocampus, amygdala, parahippocampal, temporal)"
          data={bars as Plotly.Data[]} height={520} layout={{ barmode: "group", margin: { l: 280, r: 20, t: 10, b: 50 }, yaxis: { autorange: "reversed" }, xaxis: { title: { text: "share of attribution (density-normalised)" } } }}
          source="results/roi_attribution" />
      ) : <Pending what="Region attributions for this class" />}
      <div className="grid gap-6 lg:grid-cols-2">
        {casc.some(Boolean) ? (
          <Chart title="Sanity check: cascading randomisation" subtitle="Similarity of explanations to the trained model as layers are randomised from the top down; a faithful method falls towards 0"
            data={[{ type: "scatter", mode: "lines+markers", x: CASCADE.map(([, l]) => l), y: casc.map((r) => (r ? Number(r.value) : null)), line: { color: C.int, width: 3 },
              error_y: { type: "data", symmetric: false, array: casc.map((r) => (r ? Number(r.ci_high) - Number(r.value) : 0)), arrayminus: casc.map((r) => (r ? Number(r.value) - Number(r.ci_low) : 0)) } }] as Plotly.Data[]}
            layout={{ yaxis: { title: { text: "Spearman with trained-model map" }, range: [-0.5, 1.05] }, xaxis: { title: { text: "randomised down to" } }, showlegend: false }} source="results/xai_stats_mc.csv" />
        ) : <Pending what="Randomisation sanity test" />}
        {tta.some(([, r]) => r) ? (
          <Chart title="Do explanations change after test-time adaptation?" subtitle="Spearman of OASIS-3 region profiles with ADNI, for each adaptation mode"
            data={[{ type: "bar", x: tta.map(([l]) => l), y: tta.map(([, r]) => (r ? Number(r.value) : null)), text: tta.map(([, r]) => fmt(r?.value, 3)), textposition: "outside", cliponaxis: false,
              marker: { color: [C.int, C.ext, C.sky] } }] as Plotly.Data[]}
            layout={{ yaxis: { range: [0.9, 1.0], title: { text: "Spearman vs ADNI profile" } }, showlegend: false }} source="results/xai_stats_mc.csv" />
        ) : <Pending what="Adaptation comparison" />}
      </div>
      {st("adni", "all", "deletion_auc_attr") && (
        <Note>
          Faithfulness (ADNI, deletion test): removing the regions the model highlights lowers its confidence with a deletion AUC of {fmt(st("adni", "all", "deletion_auc_attr")?.value, 2)},
          against {fmt(st("adni", "all", "deletion_auc_random")?.value, 2)} when random regions are removed (lower = faster drop). MCI and AD explanations are strongly related
          (Spearman {fmt(st("adni", "AD_vs_MCI", "profile_spearman")?.value, 2)}), consistent with one disease continuum rather than two separate patterns.
        </Note>
      )}
    </>
  );
}
