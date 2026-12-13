import { useState } from "react";
import { api, COHORT, fmt, LABELDEF, type Row, type TableResp } from "../lib/api";
import { useApi } from "../lib/useApi";
import { C, Chart, CLS_COLOR } from "../components/Chart";
import { Note, Pending, Seg } from "../components/ui";

/** 3-class (CN / MCI / AD) results: one frozen model, pairwise views derived from it. */
type Def = "clinical" | "cdr" | "amyloid";
const CLS = ["CN", "MCI", "AD"] as const;
export const MC_MODELS: [string, string][] = [
  ["age_only_cn_mci_ad", "Age only"], ["hv_age_cn_mci_ad", "Hippocampal volume + age"], ["mlp_cn_mci_ad", "MLP (simple ANN)"],
  ["resnet3d_cn_mci_ad_softmax", "ResNet, softmax head"], ["resnet3d_cn_mci_ad", "3D ResNet (from scratch)"],
  ["medicalnet_cn_mci_ad", "MedicalNet (transfer learning)"], ["dual_cn_mci_ad", "Dual-stream (brain + hippocampus)"], ["final_mc", "Final model"],
];
const METRICS: [string, string][] = [["macro_auroc", "Macro AUROC"], ["bal_acc", "Bal. acc."], ["accuracy", "Accuracy"], ["macro_precision", "Precision"],
  ["macro_recall", "Recall"], ["macro_f1", "F1"], ["kappa_qw", "κ (quadratic)"], ["ece", "ECE ↓"]];
const PAIRS: [string, string][] = [["cn_ad", "CN vs AD"], ["cn_mci", "CN vs MCI"], ["mci_ad", "MCI vs AD"]];
const ADAPT: [string, string][] = [["final_mc_notta", "No test-time augmentation"], ["final_mc", "Zero-shot (frozen)"], ["final_mc_bnadapt", "BN-adapt"], ["final_mc_tent", "TENT"]];
const COHORTS = ["adni", "oasis3"] as const;

export default function ResultsMC({ rows }: { rows: Row[] }) {
  const hasExternal = rows.some((r) => r.run_id === "final_mc" && r.cohort === "oasis3");
  const [def, setDef] = useState<Def>(hasExternal ? "cdr" : "clinical");
  const [run, setRun] = useState("resnet3d_cn_mci_ad_s0");
  const get = (id: string, cohort: string, metric: string, task = "cn_mci_ad", d: Def = def, subset = "all") =>
    rows.find((r) => r.run_id === id && r.cohort === cohort && r.task === task && r.metric === metric && r.subset === subset &&
      r.label_def === (cohort === "adni" ? "clinical" : d));
  const conf = useApi(() => Promise.all(COHORTS.map((c) => api.file("confusion", `final_mc_${c}_${c === "adni" ? "clinical" : def}`))), [def]);
  const roc = useApi(() => Promise.all(COHORTS.map((c) => api.file("curves", `final_mc_${c}_${c === "adni" ? "clinical" : def}_roc_ovr`))), [def]);
  const runs = useApi(() => api.list("training_curves"));
  const tc = useApi(() => api.file("training_curves", run), [run]);
  const runNames = (runs.data?.names ?? []).filter((n) => n.includes("cn_mci_ad") && !n.endsWith("_dbg"));
  const models = MC_MODELS.filter(([id]) => rows.some((r) => r.run_id === id));
  const hasFinal = rows.some((r) => r.run_id === "final_mc");
  const ci = (r?: Row) => (r ? `${fmt(r.ci_low, 2)}–${fmt(r.ci_high, 2)}` : "");

  const bars = COHORTS.map((c) => {
    const rr = models.map(([id]) => get(id, c, "macro_auroc"));
    return { type: "bar", name: COHORT[c], x: models.map(([, l]) => l), y: rr.map((r) => (r ? Number(r.value) - 0.4 : null)), base: 0.4,
      marker: { color: c === "adni" ? C.int : C.ext }, customdata: rr.map((r) => fmt(r?.value)), hovertemplate: "%{x}<br>macro AUROC %{customdata}<extra>%{fullData.name}</extra>",
      text: rr.map((r) => (r ? fmt(r.value, 2) : "")), textposition: "inside", insidetextanchor: "start", textfont: { color: "#ffffff", size: 12 },
      error_y: { type: "data", symmetric: false, color: "#94a3b8", array: rr.map((r) => (r ? Number(r.ci_high) - Number(r.value) : 0)), arrayminus: rr.map((r) => (r ? Number(r.value) - Number(r.ci_low) : 0)) } };
  });
  const defBars = COHORTS.filter((c) => c === "oasis3").map(() => ({ type: "bar", name: COHORT.oasis3, x: Object.values(LABELDEF), marker: { color: C.ext },
    y: (["clinical", "cdr", "amyloid"] as Def[]).map((d) => get("final_mc", "oasis3", "macro_auroc", "cn_mci_ad", d)?.value ?? null) }));
  const rocTraces = (roc.data ?? []).flatMap((t, i) => (t ? CLS.map((k) => {
    const pts = t.rows.filter((r) => r.cls === k);
    return { type: "scatter", mode: "lines", name: `${k} vs rest · ${i ? "OASIS-3" : "ADNI"}`, x: pts.map((r) => r.x), y: pts.map((r) => r.y),
      line: { color: CLS_COLOR[k], width: 2.5, dash: i ? "dash" : "solid" } };
  }) : []));

  return (
    <>
      <div className="flex flex-wrap items-center gap-4">
        <Seg value={def} onChange={setDef} options={[["clinical", "Clinical labels"], ["cdr", "CDR labels"], ["amyloid", "Amyloid-confirmed"]]} />
        <span className="text-sm muted">Label definition applies to OASIS-3; ADNI is always scored on clinical diagnosis.</span>
      </div>
      {!hasFinal && <Pending what="3-class evaluation results (they appear once the final model is frozen and evaluated)" />}
      {models.length > 0 && (
        <Chart title="Model comparison: CN vs MCI vs AD" subtitle={`Macro one-vs-rest AUROC with 95% CI · OASIS-3 under ${LABELDEF[def]} labels`} data={bars as Plotly.Data[]} height={400}
          layout={{ barmode: "group", yaxis: { title: { text: "macro AUROC" }, range: [0.4, 1.0] } }} source="results/metrics.csv" />
      )}
      {models.length > 0 && (
        <div className="card overflow-x-auto">
          <h3 className="h2 mb-3">All 3-class metrics</h3>
          <table className="data">
            <thead><tr><th>Model</th><th>Cohort</th>{METRICS.map(([, l]) => <th key={l}>{l}</th>)}<th>n</th></tr></thead>
            <tbody>{models.flatMap(([id, label]) => COHORTS.filter((c) => get(id, c, "macro_auroc")).map((c) => (
              <tr key={id + c}><td className="font-medium">{label}</td><td>{COHORT[c]}</td>
                {METRICS.map(([mk]) => { const r = get(id, c, mk); return <td key={mk}>{fmt(r?.value)}<div className="text-[11px] muted">{ci(r)}</div></td>; })}
                <td>{get(id, c, "macro_auroc")?.n ?? "—"}</td></tr>)))}</tbody>
          </table>
        </div>
      )}
      {hasFinal && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="card overflow-x-auto">
            <h3 className="h2 mb-1">Per-class results: final model</h3>
            <p className="mb-3 text-sm muted">Each class against the other two.</p>
            <table className="data">
              <thead><tr><th>Class</th><th>Cohort</th><th>AUROC</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
              <tbody>{CLS.flatMap((k) => COHORTS.filter((c) => get("final_mc", c, `auroc_${k}`)).map((c) => (
                <tr key={k + c}><td><span className="inline-flex items-center gap-1.5 font-semibold"><span className="swatch" style={{ background: CLS_COLOR[k] }} />{k}</span></td><td>{COHORT[c]}</td>
                  {["auroc", "precision", "recall", "f1"].map((m) => { const r = get("final_mc", c, `${m}_${k}`); return <td key={m}>{fmt(r?.value)}<div className="text-[11px] muted">{ci(r)}</div></td>; })}
                </tr>)))}</tbody>
            </table>
          </div>
          <div className="card overflow-x-auto">
            <h3 className="h2 mb-1">Pairwise views: derived from the same model</h3>
            <p className="mb-3 text-sm muted">AUROC on the subjects of each pair; no separate binary models.</p>
            <table className="data">
              <thead><tr><th>Task</th>{COHORTS.map((c) => <th key={c}>{COHORT[c]}</th>)}</tr></thead>
              <tbody>{PAIRS.map(([t, l]) => (
                <tr key={t}><td className="font-medium">{l}</td>
                  {COHORTS.map((c) => { const r = get("final_mc", c, "auroc", t); return <td key={c}>{fmt(r?.value)}<div className="text-[11px] muted">{ci(r)}{r ? ` · n=${r.n}` : ""}</div></td>; })}
                </tr>))}</tbody>
            </table>
          </div>
        </div>
      )}
      {hasFinal && (
        <div className="grid gap-6 lg:grid-cols-3">
          {(conf.data ?? []).map((d, i) => d && <Confusion key={i} title={COHORT[COHORTS[i]]} t={d} />)}
          <div className="card">
            <h3 className="h2">Test-time adaptation on OASIS-3</h3>
            <p className="mt-1 text-sm muted">Macro AUROC. Zero-shot is the headline; adaptation uses only unlabelled external scans and is reported separately.</p>
            <div className="mt-4 space-y-2">
              {ADAPT.filter(([id]) => get(id, "oasis3", "macro_auroc")).map(([id, l]) => { const r = get(id, "oasis3", "macro_auroc"); return (
                <div key={id} className={`flex items-center justify-between rounded-xl px-4 py-2.5 ring-1 ring-inset ${id === "final_mc" ? "bg-ext-50 ring-orange-200" : "bg-ink-50 ring-ink-100"}`}>
                  <span className="text-sm font-medium">{l}</span><span className="text-lg font-semibold tabular-nums text-ink-900">{fmt(r?.value)}</span>
                </div>); })}
            </div>
          </div>
        </div>
      )}
      {hasFinal && (
        <div className="grid gap-6 lg:grid-cols-2">
          <Chart title="ROC curves, one class vs rest" subtitle="Solid: ADNI test · dashed: OASIS-3" data={[...rocTraces, { type: "scatter", mode: "lines", name: "chance", x: [0, 1], y: [0, 1], line: { dash: "dot", color: C.grey } }] as Plotly.Data[]}
            layout={{ xaxis: { title: { text: "False positive rate" } }, yaxis: { title: { text: "True positive rate" } } }} source="results/curves" />
          {hasExternal && <Chart title="Same model, three label definitions" subtitle="OASIS-3 macro AUROC: how much the score depends on how patients are labelled" data={defBars as Plotly.Data[]}
            layout={{ yaxis: { title: { text: "macro AUROC" }, range: [0.4, 1] } }} source="results/metrics.csv" />}
        </div>
      )}
      {runNames.length > 0 && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-3">
            <h3 className="h2">Training curves</h3>
            <select className="input" value={runNames.includes(run) ? run : runNames[0]} onChange={(e) => setRun(e.target.value)}>
              {runNames.map((n) => <option key={n} value={n}>{n.replace("_cn_mci_ad", "").replace(/_s(\d)$/, " · seed $1")}</option>)}
            </select>
          </div>
          {tc.data && <TrainingCurves t={tc.data} />}
        </div>
      )}
      <Note>Pairwise AUROCs come from the single 3-class model. MMSE, CDR and ADAS are never model inputs; they only define labels.</Note>
    </>
  );
}

function Confusion({ title, t }: { title: string; t: TableResp }) {
  const n = (a: string, b: string) => Number(t.rows.find((r) => r.true === a && r.pred === b)?.count ?? 0);
  return (
    <div className="card">
      <h3 className="h2 mb-3">Confusion matrix: {title}</h3>
      <div className="grid grid-cols-[auto_1fr_1fr_1fr] gap-1.5 text-center text-sm">
        <div />{CLS.map((h) => <div key={h} className="text-xs font-semibold muted">Pred. {h}</div>)}
        {CLS.map((a) => [<div key={a} className="self-center pr-2 text-right text-xs font-semibold muted">True {a}</div>,
          ...CLS.map((b) => <div key={a + b} className={`rounded-lg py-3 text-lg font-semibold tabular-nums ${a === b ? "bg-brand-50 text-brand-700" : "bg-ink-100 text-ink-700"}`}>{n(a, b)}</div>)])}
      </div>
    </div>
  );
}

function TrainingCurves({ t }: { t: TableResp }) {
  const x = t.rows.map((r) => r.epoch);
  const line = (y: unknown[], name: string, color: string, dash?: string) => ({ type: "scatter", mode: "lines", name, x, y, line: { color, width: 3, dash } });
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Chart title="Loss" subtitle="Early stopping on ADNI validation macro AUROC" data={[line(t.rows.map((r) => r.train_loss), "training loss", C.int), line(t.rows.map((r) => r.val_loss), "validation loss", C.ext)] as Plotly.Data[]}
        layout={{ xaxis: { title: { text: "epoch" } }, yaxis: { title: { text: "loss" } } }} source="results/training_curves" />
      <Chart title="Accuracy" subtitle="Training vs validation, plus validation macro AUROC" data={[line(t.rows.map((r) => r.train_acc), "training accuracy", C.int),
        line(t.rows.map((r) => r.val_acc), "validation accuracy", C.ext), line(t.rows.map((r) => r.val_bacc), "validation balanced acc.", C.sky, "dot"),
        line(t.rows.map((r) => r.val_auc), "validation macro AUROC", C.green, "dash")] as Plotly.Data[]}
        layout={{ xaxis: { title: { text: "epoch" } }, yaxis: { title: { text: "accuracy / AUROC" }, range: [0.3, 1] } }} source="results/training_curves" />
    </div>
  );
}
