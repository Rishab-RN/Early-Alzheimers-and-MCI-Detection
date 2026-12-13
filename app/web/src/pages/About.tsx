import { ArrowRight, Boxes, Brain, CheckCircle2, Cpu, FileScan, GitBranch, Layers, Lock, Map as MapIcon, ScanLine, ShieldCheck, Sparkles, Target, Users } from "lucide-react";
import { Link } from "react-router-dom";
import { api, fmt, type Row } from "../lib/api";
import { useApi } from "../lib/useApi";

const STEPS: [typeof Brain, string, string][] = [
  [FileScan, "T1-weighted MRI", "ADNI · OASIS-3"], [Layers, "N4 + HD-BET", "bias correction, skull strip"], [MapIcon, "Affine → MNI152", "atrophy preserved"],
  [Cpu, "3D CNN ensemble", "ResNet · MedicalNet · dual-stream"], [Target, "CN / MCI / AD", "calibrated + continuum score"], [Sparkles, "Atlas attributions", "112 brain regions"], [ShieldCheck, "Reliability flag", "confident / review"],
];
/** Key findings are the real computed results (results/*.csv, final_mc frozen 2026-12-12). */
const CONTRIB = [
  { icon: Layers, k: "N1", t: "Label-definition shift", d: "One frozen model scored under clinical, CDR and amyloid labels in two cohorts; label-migration matrices and an order-invariant (Shapley) split of the cross-cohort change.",
    f: "104 of 174 OASIS-3 clinical-AD subjects are MCI under CDR labels" },
  { icon: Target, k: "N2", t: "One CN → MCI → AD continuum score", d: "The ordinal head gives a single disease-stage score, tested zero-shot on MCI → AD conversion and against CDR-SB and MMSE.",
    f: "Predicts MCI → AD conversion at AUROC 0.792 vs 0.732 for hippocampal volume" },
  { icon: Brain, k: "N3", t: "Do explanations survive shift?", d: "Per-class Integrated Gradients and Grad-CAM region profiles across cohorts and after adaptation, with faithfulness and cascading-randomisation sanity tests.",
    f: "Region profiles agree across cohorts at ρ 0.990–0.999 for every class" },
  { icon: ShieldCheck, k: "N4", t: "Can the model flag its own errors?", d: "The pre-registered ADRS score against softmax, entropy, MC dropout, ensemble and feature-distance baselines, with selective prediction.",
    f: "Entropy detects errors at AUROC 0.822; ADRS is at chance (0.466), reported as a negative result" },
];
const PRINCIPLES: [typeof Lock, string, string][] = [
  [Lock, "Leakage-free", "One scan per subject; subject-level splits; the external cohort is never used for training, tuning or thresholds."],
  [GitBranch, "Pre-registered", "Analysis plan, label definitions and the final model were fixed (with git hash) before any external evaluation."],
  [Users, "Confound-controlled", "Age/sex-matched and 1.5 T vs 3 T subsets; age-only, hippocampal-volume and simple-ANN baselines."],
];

const pick = (rows: Row[], run: string, cohort: string, labelDef: string, metric = "macro_auroc") =>
  rows.find((r) => r.run_id === run && r.cohort === cohort && r.task === "cn_mci_ad" && r.label_def === labelDef && r.subset === "all" && r.metric === metric);

function Stat({ label, value, sub, accent }: { label: string; value: string; sub: string; accent: string }) {
  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-white/[0.06] p-5 backdrop-blur">
      <div className="absolute inset-x-0 top-0 h-0.5" style={{ background: accent }} />
      <div className="text-xs font-medium text-ink-400">{label}</div>
      <div className="mt-1.5 text-[32px] font-semibold leading-none tabular-nums tracking-tight text-white" style={{ fontFamily: "var(--font-display)" }}>{value}</div>
      <div className="mt-2 text-xs leading-snug text-ink-400">{sub}</div>
    </div>
  );
}

export default function About() {
  const m = useApi(() => api.table("metrics"));
  const rows = m.data?.rows ?? [];
  const cnnInt = pick(rows, "final_mc", "adni", "clinical");
  const cnnExt = pick(rows, "final_mc", "oasis3", "cdr");
  const hv = pick(rows, "hv_age_cn_mci_ad", "adni", "clinical");
  const ci = (r?: Row) => (r ? `95% CI ${fmt(r.ci_low, 2)}–${fmt(r.ci_high, 2)}` : "");
  return (
    <div className="mx-auto max-w-[1400px] space-y-10 px-5 py-6 lg:px-10 lg:py-8">
      <section className="panel-dark fade-up">
        <div aria-hidden className="grid-bg absolute inset-0" />
        <div className="relative grid gap-10 p-7 lg:grid-cols-[1.25fr_1fr] lg:p-11">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/5 py-1 pl-1.5 pr-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-brand-200">
              <span className="grid h-5 w-5 place-items-center rounded-full bg-brand-500 text-white"><Boxes size={12} /></span>About the project
            </div>
            <h1 className="mt-4 text-3xl font-semibold leading-[1.1] tracking-tight text-white md:text-[46px]" style={{ fontFamily: "var(--font-display)" }}>
              Cross-cohort robust &amp; explainable deep learning for <span className="bg-gradient-to-r from-brand-300 via-violet-300 to-sky-300 bg-clip-text text-transparent">early Alzheimer's detection</span>
            </h1>
            <p className="mt-5 max-w-2xl text-[15px] leading-relaxed text-ink-300">
              Models trained on one research cohort often fail on another. We train one 3D CNN ensemble on <b className="text-white">ADNI</b> to place each scan on the
              CN → MCI → AD continuum and test it, without retraining, on the independent <b className="text-white">OASIS-3</b> cohort. We ask how much of the change comes from
              <b className="text-white"> how each cohort labels patients</b>, whether the model's <b className="text-white">explanations stay consistent</b>, and whether
              the model can <b className="text-white">flag unreliable predictions</b>.
            </p>
            <div className="mt-7 flex flex-wrap gap-3">
              <Link to="/" className="btn-primary"><ScanLine size={16} /> Analyse a scan</Link>
              <Link to="/results" className="btn border border-white/15 bg-white/5 text-white hover:bg-white/10">See the results <ArrowRight size={16} /></Link>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-4 self-center">
            <Stat label="ADNI subjects" value={(3142).toLocaleString()} sub="development cohort (train / val / test)" accent="#257de0" />
            <Stat label="OASIS-3 subjects" value={(1334).toLocaleString()} sub="independent external cohort, locked test set" accent="#f47230" />
            <Stat label="Macro AUROC · ADNI test" value={fmt(cnnInt?.value)} sub={`${ci(cnnInt)}${hv ? ` · hippocampal baseline ${fmt(hv.value)}` : ""}`} accent="#818cf8" />
            <Stat label="Macro AUROC · OASIS-3" value={fmt(cnnExt?.value)} sub={`zero-shot, CDR labels · ${ci(cnnExt)}`} accent="#38bdf8" />
          </div>
        </div>
      </section>

      <section>
        <h2 className="text-lg font-semibold tracking-tight">Pipeline</h2>
        <p className="text-sm muted">The same steps run in the app for every uploaded scan.</p>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-7">
          {STEPS.map(([I, a, b], i) => (
            <div key={a} className="card card-hover relative p-4">
              <div className="flex items-center justify-between">
                <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-brand-50 to-sky-50 text-brand-600 ring-1 ring-brand-100"><I size={17} /></span>
                <span className="font-mono text-[11px] text-ink-300">0{i + 1}</span>
              </div>
              <div className="mt-3 text-sm font-semibold">{a}</div>
              <div className="mt-0.5 text-xs muted">{b}</div>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2 className="text-lg font-semibold tracking-tight">What is new</h2>
        <p className="text-sm muted">Four contributions, each with its key result on the locked external cohort or the ADNI test set.</p>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {CONTRIB.map(({ icon: Icon, k, t, d, f }) => (
            <div key={k} className="card card-hover flex flex-col">
              <div className="flex gap-4">
                <div className="grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-gradient-to-br from-brand-500 to-violet-500 text-white shadow-[0_10px_24px_-10px_rgba(99,102,241,0.9)]"><Icon size={22} /></div>
                <div>
                  <div className="font-mono text-xs font-semibold text-brand-600">{k}</div>
                  <div className="text-[15px] font-semibold">{t}</div>
                  <p className="mt-1 text-sm muted">{d}</p>
                </div>
              </div>
              <div className="mt-4 flex items-start gap-2 rounded-xl bg-ink-50 px-3.5 py-2.5 text-sm text-ink-700 ring-1 ring-inset ring-ink-100">
                <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-600" /><span><b className="font-semibold">Key finding:</b> {f}</span>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        {PRINCIPLES.map(([I, t, d]) => (
          <div key={t} className="card flex gap-4">
            <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-emerald-50 text-emerald-600 ring-1 ring-emerald-100"><I size={18} /></span>
            <div><div className="font-semibold">{t}</div><p className="mt-1 text-sm muted">{d}</p></div>
          </div>
        ))}
      </section>
    </div>
  );
}
