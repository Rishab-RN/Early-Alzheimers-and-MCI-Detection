import { useState } from "react";
import { api, fmt, LABELDEF, type Row } from "../lib/api";
import { useApi } from "../lib/useApi";
import { C, Chart, CLS_COLOR } from "../components/Chart";
import { Note, Pending, Seg } from "../components/ui";

/** 3-class robustness and reliability: label-definition shift (N1), continuum score (N2), failure detection (N4), fusion. */
type Def = "clinical" | "cdr" | "amyloid";
const CLS = ["CN", "MCI", "AD"];
const DEFNAME: Record<string, string> = { dx_clinical: "Clinical diagnosis", dx_cdr: "CDR", dx_amyloid: "Amyloid-confirmed", pred: "Model prediction" };
const COMP: [string, string][] = [["shapley_label", "Label definition"], ["shapley_age_sex", "Age / sex"], ["shapley_field", "Field strength"], ["residual", "Residual shift"]];
const METHODS: [string, string][] = [["msp", "Softmax confidence"], ["entropy", "Entropy"], ["ensemble", "Ensemble spread"], ["mc_dropout", "MC dropout"],
  ["feature_maha", "Feature Mahalanobis"], ["adrs", "ADRS (ours)"], ["combined", "Combined score"]];
const PAIRS: [string, string][] = [["dx_clinical|dx_cdr", "Clinical → CDR"], ["dx_clinical|dx_amyloid", "Clinical → amyloid"], ["dx_cdr|dx_amyloid", "CDR → amyloid"],
  ["dx_cdr|pred", "CDR → model"], ["dx_clinical|pred", "Clinical → model"], ["dx_amyloid|pred", "Amyloid → model"]];

export default function ReliabilityMC() {
  const [def, setDef] = useState<Def>("cdr");
  const [coh, setCoh] = useState<"adni" | "oasis3">("oasis3");
  const [pair, setPair] = useState("dx_clinical|dx_cdr");
  const shift = useApi(() => api.table("shift_mc"));
  const mig = useApi(() => api.table("label_migration_mc"));
  const anat = useApi(() => api.table("error_anatomy_mc"));
  const cont = useApi(() => api.table("continuum_mc"));
  const scores = useApi(() => api.table("continuum_scores_mc"));
  const rel = useApi(() => api.table("reliability_mc"));
  const fus = useApi(() => api.table("fusion_compare_mc"));
  const ld = coh === "adni" ? "clinical" : def;
  const rc = useApi(() => Promise.all(METHODS.map(([m]) => api.file("risk_coverage", `final_mc_${coh}_${ld}_${m}`))), [coh, ld]);

  const harm = def === "amyloid" ? "dx_amyloid" : "dx_cdr";
  const dec = (shift.data?.rows ?? []).filter((r) => r.harmonised_label === harm);
  const total = dec.find((r) => r.component === "total_drop");
  const comps = COMP.map(([k]) => dec.find((r) => r.component === k));
  const [rowDef, colDef] = pair.split("|");
  const cells = (mig.data?.rows ?? []).filter((r) => r.row_def === rowDef && r.col_def === colDef);
  const z = CLS.map((rr) => CLS.map((cc) => Number(cells.find((r) => r.row === rr && r.col === cc)?.count ?? 0)));
  const an = (q: string) => (anat.data?.rows ?? []).find((r) => r.cohort === coh && r.label_def === `dx_${ld}` && r.quantity === q);
  const ct = (set: string, q: string, f: string) => (cont.data?.rows ?? []).find((r) => r.set === set && r.quantity === q && r.feature_or_group === f);
  const sc = (scores.data?.rows ?? []).filter((r) => r.cohort === coh && r.label_def === ld);
  const relRows = (rel.data?.rows ?? []).filter((r) => r.run_id === "final_mc" && r.cohort === coh && r.label_def === ld);
  const g = (m: string, k: string) => relRows.find((r) => r.method === m && r.metric === k)?.value as number | undefined;
  const ci = (r?: Row) => (r ? `${fmt(r.ci_low, 2)}–${fmt(r.ci_high, 2)}` : "");

  return (
    <>
      <div className="flex flex-wrap items-center gap-4">
        <Seg value={coh} onChange={setCoh} options={[["oasis3", "OASIS-3 (external)"], ["adni", "ADNI (internal)"]]} />
        {coh === "oasis3" && <Seg value={def} onChange={setDef} options={[["cdr", "CDR labels"], ["clinical", "Clinical labels"], ["amyloid", "Amyloid-confirmed"]]} />}
      </div>

      <h3 className="h2">1 · Label-definition shift</h3>
      <div className="grid gap-6 lg:grid-cols-2">
        {cells.length ? (
          <div className="card p-4">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold">Same OASIS-3 subjects, two definitions</div>
              <select className="rounded-lg border px-2 py-1 text-sm" value={pair} onChange={(e) => setPair(e.target.value)}>
                {PAIRS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
            </div>
            <Chart title={`${DEFNAME[rowDef]} (rows) vs ${DEFNAME[colDef]} (columns)`} subtitle="Counts of subjects; off-diagonal cells are subjects whose class depends on the definition"
              data={[{ type: "heatmap", z, x: CLS, y: CLS, colorscale: [[0, "#f1f6fd"], [1, C.int]], showscale: false,
                text: z.map((r) => r.map(String)), texttemplate: "%{text}", hovertemplate: "%{y} → %{x}: %{z}<extra></extra>" }] as Plotly.Data[]}
              height={320} layout={{ yaxis: { autorange: "reversed", title: { text: DEFNAME[rowDef] } }, xaxis: { title: { text: DEFNAME[colDef] }, side: "top" }, margin: { t: 50 } }}
              source="results/label_migration_mc.csv" />
          </div>
        ) : <Pending what="Label-migration matrix" />}
        {total ? (
          <Chart title="What explains the ADNI → OASIS-3 difference?" subtitle={`Order-invariant (Shapley) split of the macro-AUROC change, ${harm === "dx_cdr" ? "CDR" : "amyloid"} labels. Total ${fmt(total.value, 3)} (95% CI ${ci(total)}); negative = OASIS-3 easier`}
            data={[{ type: "waterfall", orientation: "v", measure: [...comps.map(() => "relative"), "total"], x: [...COMP.map(([, l]) => l), "Total change"],
              y: [...comps.map((r) => Number(r?.value ?? 0)), 0], text: [...comps.map((r) => fmt(r?.value, 3)), fmt(total.value, 3)], textposition: "outside",
              increasing: { marker: { color: C.red } }, decreasing: { marker: { color: C.green } }, totals: { marker: { color: C.ext } }, connector: { line: { color: "#cbd5e1" } } }] as Plotly.Data[]}
            layout={{ yaxis: { title: { text: "Δ macro-AUROC (ADNI − OASIS-3)" } }, showlegend: false, margin: { t: 20 } }} source="results/shift_mc.csv" />
        ) : <Pending what="Shift decomposition" />}
      </div>
      {an("n_errors") && (
        <div className="card overflow-x-auto">
          <h3 className="h2 mb-3">Where the errors sit ({coh === "adni" ? "ADNI test" : "OASIS-3"}, {LABELDEF[ld]} labels)</h3>
          <table className="data">
            <thead><tr><th>Errors</th><th>CN↔MCI boundary</th><th>MCI↔AD boundary</th><th>CN↔AD (two steps)</th></tr></thead>
            <tbody><tr><td>{fmt(an("n_errors")?.value, 0)} of {fmt(an("n_errors")?.n, 0)}</td><td>{fmt(Number(an("share_cn_mci_boundary")?.value) * 100, 0)}%</td>
              <td>{fmt(Number(an("share_mci_ad_boundary")?.value) * 100, 0)}%</td><td>{fmt(Number(an("share_cn_ad_two_step")?.value) * 100, 0)}%</td></tr></tbody>
          </table>
        </div>
      )}

      <h3 className="h2">2 · One continuum score: CN → MCI → AD</h3>
      <div className="grid gap-6 lg:grid-cols-2">
        {sc.length ? (
          <Chart title="Continuum score by diagnosis" subtitle={`${coh === "adni" ? "ADNI test" : "OASIS-3"}, ${LABELDEF[ld]} labels; one score per scan from the ordinal head`}
            data={CLS.map((c) => ({ type: "box", name: c, y: sc.filter((r) => r.label === c).map((r) => r.score), marker: { color: CLS_COLOR[c] }, boxpoints: false })) as Plotly.Data[]}
            layout={{ yaxis: { title: { text: "continuum score" } }, showlegend: false }} source="results/continuum_scores_mc.csv" />
        ) : <Pending what="Continuum scores" />}
        {ct("adni_test", "pMCI_vs_sMCI_auroc", "continuum_score") ? (
          <div className="card overflow-x-auto">
            <h3 className="h2 mb-3">Zero-shot uses of the score</h3>
            <table className="data">
              <thead><tr><th>Question</th><th>ADNI test</th><th>OASIS-3</th></tr></thead>
              <tbody>
                <tr><td>MCI → AD within 36 months (AUROC)</td>
                  <td>{fmt(ct("adni_test", "pMCI_vs_sMCI_auroc", "continuum_score")?.value, 3)} <span className="muted">[{ci(ct("adni_test", "pMCI_vs_sMCI_auroc", "continuum_score"))}], {fmt(ct("adni_test", "pMCI_vs_sMCI_auroc", "continuum_score")?.n_pos, 0)}/{fmt(ct("adni_test", "pMCI_vs_sMCI_auroc", "continuum_score")?.n, 0)} converters</span></td>
                  <td>{fmt(ct("oasis3", "pMCI_vs_sMCI_auroc", "continuum_score")?.value, 3)} <span className="muted">[{ci(ct("oasis3", "pMCI_vs_sMCI_auroc", "continuum_score"))}], {fmt(ct("oasis3", "pMCI_vs_sMCI_auroc", "continuum_score")?.n_pos, 0)}/{fmt(ct("oasis3", "pMCI_vs_sMCI_auroc", "continuum_score")?.n, 0)} converters, underpowered</span></td></tr>
                <tr><td>Hippocampal volume, same question</td><td>{fmt(ct("adni_test", "pMCI_vs_sMCI_auroc", "hippocampal_volume")?.value, 3)} <span className="muted">[{ci(ct("adni_test", "pMCI_vs_sMCI_auroc", "hippocampal_volume"))}]</span></td><td>—</td></tr>
                <tr><td>Spearman with CDR-SB (all)</td><td>{fmt(ct("adni_test", "spearman_cdrsb", "all")?.value, 3)}</td><td>{fmt(ct("oasis3", "spearman_cdrsb", "all")?.value, 3)}</td></tr>
                <tr><td>Spearman with MMSE (all)</td><td>{fmt(ct("adni_test", "spearman_mmse", "all")?.value, 3)}</td><td>{fmt(ct("oasis3", "spearman_mmse", "all")?.value, 3)}</td></tr>
              </tbody>
            </table>
          </div>
        ) : <Pending what="Continuum analysis" />}
      </div>

      <h3 className="h2">3 · Can we tell when the model is wrong?</h3>
      <div className="grid gap-6 lg:grid-cols-2">
        {relRows.length ? (
          <Chart title="Detecting the model's own mistakes" subtitle="AUROC for separating wrong from correct 3-class predictions (0.5 = chance)"
            data={[{ type: "bar", x: METHODS.map(([, l]) => l), y: METHODS.map(([m]) => g(m, "err_auroc") ?? null), text: METHODS.map(([m]) => fmt(g(m, "err_auroc"), 2)), textposition: "outside", cliponaxis: false,
              marker: { color: METHODS.map(([m]) => (m === "adrs" ? C.int : m === "combined" ? C.ext : C.soft)) } }] as Plotly.Data[]}
            layout={{ yaxis: { range: [0.2, 1], title: { text: "error-detection AUROC" } }, showlegend: false }} source="results/reliability_mc.csv" />
        ) : <Pending what="Reliability scores" />}
        {rc.data?.some(Boolean) ? (
          <Chart title="Risk–coverage: refer uncertain scans to a clinician" subtitle="Error rate on the scans the model keeps (lower is better)"
            data={rc.data.map((d, i) => d && { type: "scatter", mode: "lines", name: METHODS[i][1], x: d.rows.map((r) => r.coverage), y: d.rows.map((r) => r.risk),
              line: { width: METHODS[i][0] === "adrs" ? 4 : 2, color: METHODS[i][0] === "adrs" ? C.int : undefined } }).filter(Boolean) as Plotly.Data[]}
            layout={{ xaxis: { title: { text: "coverage" }, range: [0.1, 1] }, yaxis: { title: { text: "error rate" } } }} source="results/risk_coverage" />
        ) : <Pending what="Risk–coverage curves" />}
      </div>
      {relRows.length > 0 && (
        <div className="card overflow-x-auto">
          <table className="data">
            <thead><tr><th>Method</th><th>Error-detection AUROC</th><th>AURC ↓</th><th>Accuracy @ 80% coverage</th><th>Accuracy @ 90% coverage</th><th>Accuracy, all scans</th></tr></thead>
            <tbody>{METHODS.map(([m, l]) => (
              <tr key={m} className={m === "adrs" ? "bg-brand-50/60 font-semibold" : ""}><td>{l}</td><td>{fmt(g(m, "err_auroc"))}</td><td>{fmt(g(m, "aurc"))}</td><td>{fmt(g(m, "acc@80"))}</td><td>{fmt(g(m, "acc@90"))}</td><td>{fmt(g(m, "acc@100"))}</td></tr>
            ))}</tbody>
          </table>
        </div>
      )}
      <Note>ADRS (pre-registered) measures how unusual a scan's explanation pattern is relative to ADNI validation scans of the same predicted class. In the 3-class setting it does not detect errors better than chance; softmax confidence and entropy remain the strongest warning signals. This is reported as a negative result, and the app's review flag therefore uses predictive entropy (cutoff: 80th percentile on ADNI validation).</Note>

      {(fus.data?.rows ?? []).length > 0 && (
        <div className="card overflow-x-auto">
          <h3 className="h2 mb-3">Does adding age, sex, APOE ε4 and education help?</h3>
          <table className="data">
            <thead><tr><th>Model vs MRI-only</th><th>Cohort</th><th>Labels</th><th>Metric</th><th>Difference</th><th>95% CI</th><th>p</th></tr></thead>
            <tbody>{(fus.data?.rows ?? []).map((r, i) => (
              <tr key={i}><td>{r.model === "fusion_mc" ? "MRI + clinical" : "Clinical only"}</td><td>{String(r.cohort).toUpperCase().replace("OASIS3", "OASIS-3")}</td><td>{String(r.label_def)}</td>
                <td>{r.metric === "macro_auroc" ? "Macro AUROC" : "Bal. acc."}</td><td>{fmt(r.diff)}</td><td>{fmt(r.ci_low, 3)} to {fmt(r.ci_high, 3)}</td><td>{fmt(r.p, 3)}</td></tr>
            ))}</tbody>
          </table>
          <p className="muted mt-3 text-sm">MRI carries almost all of the signal: clinical features alone lose 0.14–0.16 macro AUROC, and adding them to MRI does not improve external ranking.</p>
        </div>
      )}
    </>
  );
}
