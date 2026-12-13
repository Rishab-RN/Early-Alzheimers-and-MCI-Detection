import { useEffect, useRef, useState } from "react";
import { Niivue } from "@niivue/niivue";
import { AlertTriangle, ArrowRight, Brain, Check, CheckCircle2, Cpu, FileScan, Layers, Loader2, Lock, RotateCcw, ScanLine, ShieldCheck, ShieldQuestion, Sparkles, Timer, UploadCloud } from "lucide-react";
import { Seg } from "../components/ui";

interface Region { roi: string; share: number; ad_region: boolean }
interface TaskRes { negative: string; positive: string; probability: number; threshold: number; prediction: string;
  reliability: { available: boolean; reliable?: boolean; adrs?: number; cutoff?: number }; top_regions: Region[] }
interface Rel { available: boolean; reliable?: boolean; method?: string; score?: number; adrs?: number; cutoff?: number }
interface MCRes { classes: string[]; probabilities: Record<string, number>; prediction: string; continuum_score: number;
  reliability: Rel; top_regions: Region[]; members: number; tta: boolean }
interface Job { step: string; pct: number; done?: boolean; error?: string; result?: { tasks: Record<string, TaskRes>; mc?: MCRes; seconds: number } }
interface Example { id: string; label: string; truth: string; age: number; sex: string }

const STEPS: [string, typeof UploadCloud][] = [["Upload", UploadCloud], ["Preprocess", Layers], ["Predict", Cpu], ["Explain", Sparkles], ["Report", FileScan]];

function Viewer({ job, task }: { job: string; task: string }) {
  const [method, setMethod] = useState<"attr" | "gradcam">("attr");
  const canvas = useRef<HTMLCanvasElement>(null);
  const nv = useRef<Niivue | null>(null);
  const [mode, setMode] = useState<"multi" | "axial" | "render">("multi");
  useEffect(() => {
    if (!canvas.current) return;
    if (!nv.current) { nv.current = new Niivue({ backColor: [0.04, 0.06, 0.12, 1], isColorbar: false, crosshairColor: [0.4, 0.45, 1, 0.5] }); nv.current.attachToCanvas(canvas.current); }
    nv.current.loadVolumes([
      { url: `/api/job/${job}/brain_disp`, name: "brain.nii.gz", colormap: "gray" },
      { url: `/api/job/${job}/${method}_${task}`, name: `${method}.nii.gz`, colormap: "warm", opacity: 0.7, cal_min: 0.3, cal_max: 1 },
    ]).then(() => nv.current?.setSliceType(mode === "multi" ? 3 : mode === "axial" ? 0 : 4));
  }, [job, task, method]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { nv.current?.setSliceType(mode === "multi" ? 3 : mode === "axial" ? 0 : 4); }, [mode]);
  return (
    <div className="overflow-hidden rounded-2xl border border-ink-800 bg-[#0a0f1e] shadow-[0_20px_50px_-24px_rgba(15,23,42,0.6)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-5 py-3.5">
        <div className="flex items-center gap-3">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-white/10 text-brand-300"><Brain size={17} /></span>
          <div><div className="text-sm font-semibold text-white">Where the model looked</div><div className="text-xs text-ink-400">Warm colours = regions that most influenced the decision</div></div>
        </div>
        <div className="flex flex-wrap gap-2">
          <Seg dark value={method} onChange={setMethod} options={[["attr", "Integrated Gradients"], ["gradcam", "Grad-CAM"]]} />
          <Seg dark value={mode} onChange={setMode} options={[["multi", "3 planes"], ["axial", "Axial"], ["render", "3D"]]} />
        </div>
      </div>
      <div style={{ position: "relative", height: 460 }}><canvas ref={canvas} style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} /></div>
    </div>
  );
}

const STAGE_HEX: Record<string, string> = { CN: "#00b894", MCI: "#f2a600", AD: "#ec4647" };
const STAGE_INK: Record<string, string> = { CN: "#0f172a", MCI: "#0f172a", AD: "#ffffff" };   // label ink inside each fill
const STAGE_SOFT: Record<string, string> = { CN: "bg-emerald-50 text-emerald-800 ring-emerald-200", MCI: "bg-amber-50 text-amber-800 ring-amber-200", AD: "bg-rose-50 text-rose-800 ring-rose-200" };
const STAGE_NAME: Record<string, string> = { CN: "Cognitively normal", MCI: "Mild cognitive impairment", AD: "Alzheimer's disease" };

function RelPill({ rel }: { rel: Rel }) {
  const tip = rel.available && rel.score != null ? `Predictive entropy ${rel.score.toFixed(3)} (refer above ${rel.cutoff?.toFixed(3)}, the 80th percentile on ADNI validation)` : undefined;
  return rel.available ? (rel.reliable
    ? <span title={tip} className="pill bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-200"><CheckCircle2 size={13} /> Confident prediction</span>
    : <span title={tip} className="pill bg-amber-50 text-amber-800 ring-1 ring-inset ring-amber-200"><AlertTriangle size={13} /> Uncertain: refer for review</span>)
    : <span className="pill bg-ink-100 text-ink-500"><ShieldQuestion size={13} /> Reliability unavailable</span>;
}

function StageCard({ m }: { m: MCRes }) {
  const p = m.probabilities;
  const stage = (p.MCI ?? 0) + 2 * (p.AD ?? 0);            // expected stage on 0 (CN) .. 2 (AD)
  return (
    <div className="card relative overflow-hidden">
      <div className="absolute inset-x-0 top-0 h-1" style={{ background: STAGE_HEX[m.prediction] }} />
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-semibold uppercase tracking-wider muted">CN vs MCI vs AD · {m.members}-model ensemble</div>
        <RelPill rel={m.reliability} />
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <span className={`pill px-3 py-1 text-sm ring-1 ring-inset ${STAGE_SOFT[m.prediction]}`}><span className="swatch" style={{ background: STAGE_HEX[m.prediction] }} />{m.prediction}</span>
        <div className="text-[28px] font-semibold tracking-tight" style={{ fontFamily: "var(--font-display)" }}>{STAGE_NAME[m.prediction]}</div>
      </div>
      <div className="mt-1 text-sm muted">
        Predicted stage (probability {Math.round(100 * p[m.prediction])}%).
        {m.classes.some((c) => p[c] > p[m.prediction]) && " The decision includes class-balance offsets fitted on ADNI validation, so it can differ from the largest probability."}
      </div>

      <div className="mt-6 flex h-9 gap-[2px] overflow-hidden rounded-xl">
        {m.classes.map((c) => (
          <div key={c} className="flex items-center justify-center text-xs font-semibold transition-all duration-700"
            style={{ width: `${100 * p[c]}%`, background: STAGE_HEX[c], color: STAGE_INK[c] }} title={`${c}: ${(100 * p[c]).toFixed(1)}%`}>
            {p[c] >= 0.1 ? `${c} ${Math.round(100 * p[c])}%` : ""}
          </div>
        ))}
      </div>
      <div className="mt-4 grid grid-cols-3 gap-3">
        {m.classes.map((c) => (
          <div key={c} className={`rounded-xl border px-3 py-2.5 ${c === m.prediction ? "border-ink-300 bg-ink-50" : "border-ink-100"}`}>
            <div className="flex items-center gap-1.5 text-xs font-medium muted"><span className="swatch" style={{ background: STAGE_HEX[c] }} />{STAGE_NAME[c]}</div>
            <div className="mt-0.5 text-xl font-semibold tabular-nums">{(100 * p[c]).toFixed(1)}%</div>
          </div>
        ))}
      </div>

      <div className="mt-6 flex items-center justify-between text-xs font-medium muted"><span>Position on the disease continuum</span><span className="tabular-nums">expected stage {stage.toFixed(2)} / 2</span></div>
      <div className="relative mt-2 h-3 rounded-full" style={{ background: "linear-gradient(90deg, #b3ecdf, #fde4a6 50%, #f8c1c1)" }}>
        <div className="absolute -top-1.5 h-6 w-6 rounded-full border-[3px] border-white bg-ink-900 shadow-md transition-all duration-700" style={{ left: `calc(${50 * stage}% - 12px)` }} />
      </div>
      <div className="mt-1.5 flex justify-between text-xs muted"><span>CN</span><span>MCI</span><span>AD</span></div>
    </div>
  );
}

function RiskCard({ t, active, onClick }: { t: TaskRes; active: boolean; onClick: () => void }) {
  const pct = Math.round(t.probability * 100);
  const pos = t.prediction === t.positive;
  return (
    <button onClick={onClick} className={`card card-hover w-full text-left ${active ? "ring-2 ring-brand-500" : ""}`}>
      <div className="flex items-center justify-between">
        <div className="text-sm font-semibold muted">{t.negative} vs {t.positive}</div>
        <RelPill rel={t.reliability} />
      </div>
      <div className="mt-3 flex items-end gap-3">
        <div className="text-4xl font-semibold tabular-nums">{pct}%</div>
        <div className="pb-1 text-sm muted">probability of <b className="text-ink-700">{t.positive}</b></div>
      </div>
      <div className="relative mt-3 h-2.5 rounded-full" style={{ background: "linear-gradient(90deg, #b3ecdf, #fde4a6 50%, #f8c1c1)" }}>
        <div className="absolute -top-1 h-4.5 w-1.5 rounded-full bg-ink-900" style={{ left: `calc(${pct}% - 3px)` }} />
        <div className="absolute -top-2 h-6 w-px bg-ink-500/60" style={{ left: `${Math.round(t.threshold * 100)}%` }} title="decision threshold" />
      </div>
      <div className="mt-3 text-sm">Model output: <b>{pos ? `consistent with ${t.positive}` : `consistent with ${t.negative}`}</b></div>
    </button>
  );
}

const HOW: [typeof Layers, string, string][] = [
  [Layers, "Standardise", "Bias-field correction, skull stripping and registration to MNI space, identical to training."],
  [Cpu, "Classify", "Nine calibrated 3D CNNs give P(CN), P(MCI), P(AD) and one continuum score."],
  [Sparkles, "Explain", "Integrated Gradients and Grad-CAM maps, summarised over 112 atlas regions."],
  [ShieldCheck, "Flag", "Uncertain predictions (high predictive entropy) are marked for expert review."],
];

export default function Analyze() {
  const [job, setJob] = useState<string | null>(null);
  const [st, setSt] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [task, setTask] = useState("cn_ad");
  const [examples, setExamples] = useState<Example[]>([]);
  const [drag, setDrag] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  useEffect(() => { fetch("/api/examples").then((r) => r.json()).then(setExamples).catch(() => {}); }, []);
  useEffect(() => {
    if (!job) return;
    const t = setInterval(async () => {
      const r = await fetch(`/api/job/${job}`); const j: Job = await r.json(); setSt(j);
      if (j.done) clearInterval(t);
    }, 1200);
    return () => clearInterval(t);
  }, [job]);
  const start = async (p: Promise<Response>) => {
    setErr(null); setSt({ step: "Uploading", pct: 1 });
    try {
      const r = await p; const j = await r.json();
      if (!r.ok) { setErr(j.detail ?? "Upload failed"); setSt(null); return; }
      setJob(j.job);
    } catch { setErr("Could not reach the analysis server. Is it running?"); setSt(null); }
  };
  const upload = (f: File) => { const fd = new FormData(); fd.append("file", f); start(fetch("/api/analyze", { method: "POST", body: fd })); };
  const reset = () => { setJob(null); setSt(null); setErr(null); };
  const res = st?.result;
  const stepIdx = !st ? 0 : st.done ? 5 : st.pct < 10 ? 1 : st.pct < 45 ? 2 : st.pct < 70 ? 3 : 4;

  return (
    <div className="mx-auto max-w-[1400px] px-5 py-6 lg:px-10 lg:py-8">
      {!st && (
        <div className="fade-up space-y-6">
          <section className="panel-dark">
            <div aria-hidden className="grid-bg absolute inset-0" />
            <div className="relative grid items-center gap-10 p-7 lg:grid-cols-[1.05fr_1fr] lg:p-11">
              <div>
                <div className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/5 py-1 pl-1.5 pr-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-brand-200">
                  <span className="grid h-5 w-5 place-items-center rounded-full bg-brand-500 text-white"><ScanLine size={12} /></span>Scan analysis
                </div>
                <h1 className="mt-4 text-3xl font-semibold leading-[1.1] tracking-tight text-white md:text-[44px]" style={{ fontFamily: "var(--font-display)" }}>
                  Analyse a brain MRI for signs of <span className="bg-gradient-to-r from-brand-300 via-violet-300 to-sky-300 bg-clip-text text-transparent">Alzheimer's disease</span>
                </h1>
                <p className="mt-4 max-w-xl text-[15px] leading-relaxed text-ink-300">
                  Upload a T1-weighted MRI. The app standardises it, places it on the cognitively normal → mild cognitive impairment → Alzheimer's disease
                  spectrum, shows which brain regions drove the result, and tells you when the result should not be trusted.
                </p>
                <div className="mt-6 flex flex-wrap gap-2 text-xs text-ink-300">
                  {([[Lock, "Runs locally, nothing leaves this computer"], [Timer, "About a minute per scan"], [Brain, "9-model calibrated ensemble"]] as const).map(([I, t]) => (
                    <span key={t} className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/5 px-3 py-1.5"><I size={13} className="text-brand-300" />{t}</span>
                  ))}
                </div>
              </div>
              <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) upload(f); }}
                onClick={() => fileRef.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && fileRef.current?.click()}
                className={`group flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-14 text-center backdrop-blur transition ${drag ? "border-brand-300 bg-white/15" : "border-white/20 bg-white/[0.04] hover:border-brand-300/70 hover:bg-white/[0.08]"}`}>
                <div className="grid h-16 w-16 place-items-center rounded-2xl bg-gradient-to-br from-brand-500 to-sky-500 text-white shadow-[0_12px_30px_-8px_rgba(99,102,241,0.8)] transition group-hover:scale-105">
                  <UploadCloud size={30} />
                </div>
                <div className="mt-5 text-lg font-semibold text-white">Drop a NIfTI file here</div>
                <div className="mt-1 text-sm text-ink-400">.nii or .nii.gz · T1-weighted structural MRI</div>
                <span className="btn-primary mt-6">Choose a file <ArrowRight size={15} /></span>
                <input ref={fileRef} type="file" accept=".nii,.gz" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
              </div>
            </div>
          </section>
          {err && <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700"><AlertTriangle size={16} />{err}</div>}

          <div className="grid gap-6 lg:grid-cols-[1.35fr_1fr]">
            <div>
              <div className="mb-4">
                <h2 className="text-lg font-semibold tracking-tight">Or try an example scan</h2>
                <p className="text-sm muted">Held-out ADNI test subjects, never seen during training. The clinical diagnosis is shown for comparison.</p>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                {examples.map((e) => (
                  <button key={e.id} onClick={() => start(fetch(`/api/analyze/example/${e.id}`, { method: "POST" }))}
                    className="card card-hover group flex flex-col gap-4 p-5 text-left">
                    <div className="flex items-center gap-3">
                      <div className="grid h-11 w-11 place-items-center rounded-xl bg-gradient-to-br from-brand-50 to-sky-50 text-brand-600 ring-1 ring-brand-100"><FileScan size={20} /></div>
                      <div className="flex-1"><div className="font-semibold">{e.label}</div><div className="text-sm muted">{e.sex === "F" ? "Female" : "Male"}, {e.age} years</div></div>
                      <ArrowRight size={17} className="text-ink-300 transition group-hover:translate-x-0.5 group-hover:text-brand-600" />
                    </div>
                    <div className="flex items-center justify-between border-t border-ink-100 pt-3 text-sm">
                      <span className="muted">Clinical diagnosis</span>
                      <span className={`pill ring-1 ring-inset ${STAGE_SOFT[e.truth] ?? "bg-ink-100 text-ink-700 ring-ink-200"}`}><span className="swatch" style={{ background: STAGE_HEX[e.truth] ?? "#94a3b8" }} />{e.truth}</span>
                    </div>
                  </button>
                ))}
                {examples.length === 0 && [0, 1, 2, 3].map((i) => <div key={i} className="skeleton h-[132px]" />)}
              </div>
            </div>
            <div className="card">
              <h2 className="h2">How it works</h2>
              <ol className="mt-5 space-y-5">
                {HOW.map(([I, t, d], i) => (
                  <li key={t} className="relative flex gap-4">
                    {i < HOW.length - 1 && <span className="absolute left-[19px] top-11 h-[calc(100%-24px)] w-px bg-ink-200" />}
                    <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-brand-50 text-brand-600 ring-1 ring-brand-100"><I size={18} /></span>
                    <div><div className="text-sm font-semibold">{i + 1}. {t}</div><p className="mt-0.5 text-sm muted">{d}</p></div>
                  </li>
                ))}
              </ol>
            </div>
          </div>
        </div>
      )}

      {st && (
        <div className="fade-up space-y-6">
          <div className="card">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <span className={`grid h-11 w-11 place-items-center rounded-xl ${st.error ? "bg-rose-50 text-rose-600" : st.done ? "bg-emerald-50 text-emerald-600" : "bg-brand-50 text-brand-600"}`}>
                  {!st.done ? <Loader2 className="animate-spin" size={22} /> : st.error ? <AlertTriangle size={22} /> : <CheckCircle2 size={22} />}
                </span>
                <div><div className="font-semibold">{st.error ? "Analysis failed" : st.done ? "Analysis complete" : st.step}</div>
                  <div className="text-sm muted">{st.error ?? (st.done && res ? `Finished in ${res.seconds}s` : "This usually takes about a minute")}</div></div>
              </div>
              <button onClick={reset} className="btn-ghost"><RotateCcw size={15} /> New scan</button>
            </div>
            <div className="mt-6 grid grid-cols-5">
              {STEPS.map(([s, I], i) => {
                const done = i < stepIdx, cur = i === stepIdx && !st.done;
                return (
                  <div key={s} className="relative flex flex-col items-center text-center">
                    {i > 0 && <span className={`absolute right-1/2 top-[17px] h-0.5 w-full ${i <= stepIdx ? "bg-brand-500" : "bg-ink-200"}`} />}
                    <span className={`relative z-10 grid h-9 w-9 place-items-center rounded-full ring-4 ring-white transition ${done ? "bg-brand-600 text-white" : cur ? "bg-brand-100 text-brand-700" : "bg-ink-100 text-ink-400"}`}>
                      {done ? <Check size={16} /> : <I size={16} className={cur ? "animate-pulse" : ""} />}
                    </span>
                    <div className={`mt-2 text-xs font-medium ${i <= stepIdx ? "text-ink-700" : "text-ink-400"}`}>{s}</div>
                  </div>
                );
              })}
            </div>
            {!st.done && <div className="mt-5 h-1.5 overflow-hidden rounded-full bg-ink-100"><div className="h-full rounded-full bg-gradient-to-r from-brand-500 to-sky-500 transition-all duration-700" style={{ width: `${Math.max(3, st.pct)}%` }} /></div>}
          </div>
          {res && job && (
            <>
              {res.mc ? (
                <div className="grid gap-6 lg:grid-cols-[1.45fr_1fr]">
                  <StageCard m={res.mc} />
                  <div className="card">
                    <div className="h2">Pairwise views</div>
                    <div className="text-sm muted">Same model, probabilities renormalised to two classes</div>
                    <div className="mt-5 space-y-5">
                      {Object.values(res.tasks).map((t) => (
                        <div key={t.positive}>
                          <div className="flex items-center justify-between text-sm">
                            <span className="flex items-center gap-1.5 font-medium"><span className="swatch" style={{ background: STAGE_HEX[t.negative] }} />{t.negative}<span className="muted">vs</span><span className="swatch" style={{ background: STAGE_HEX[t.positive] }} />{t.positive}</span>
                            <b className="tabular-nums">{Math.round(100 * t.probability)}% {t.positive}</b>
                          </div>
                          <div className="mt-2 flex h-2.5 gap-[2px] overflow-hidden rounded-full">
                            <div style={{ width: `${100 - 100 * t.probability}%`, background: STAGE_HEX[t.negative] }} />
                            <div style={{ width: `${100 * t.probability}%`, background: STAGE_HEX[t.positive] }} />
                          </div>
                        </div>
                      ))}
                    </div>
                    <div className="mt-6 rounded-xl bg-ink-50 px-4 py-3 text-xs leading-relaxed muted">
                      Continuum score {res.mc.continuum_score.toFixed(2)} (ordinal head; higher = further along CN → MCI → AD).
                    </div>
                  </div>
                </div>
              ) : (
                <div className="grid gap-4 md:grid-cols-2">
                  {Object.entries(res.tasks).map(([k, t]) => <RiskCard key={k} t={t} active={k === task} onClick={() => setTask(k)} />)}
                </div>
              )}
              <div className="grid gap-6 lg:grid-cols-[1.55fr_1fr]">
                <Viewer job={job} task={res.mc ? "mc" : res.tasks[task] ? task : Object.keys(res.tasks)[0]} />
                <div className="card">
                  <div className="h2">Most influential regions</div>
                  <div className="text-sm muted">{res.mc ? `for the ${res.mc.prediction} decision` : `${res.tasks[task]?.negative} vs ${res.tasks[task]?.positive} model`}</div>
                  <div className="mt-5 space-y-3.5">
                    {(res.mc ?? res.tasks[task] ?? Object.values(res.tasks)[0]).top_regions.map((r, i, arr) => {
                      const max = arr[0].share;
                      return (
                        <div key={r.roi}>
                          <div className="flex items-center justify-between gap-2 text-sm">
                            <span className="flex min-w-0 items-center gap-2"><span className="w-4 shrink-0 text-right text-xs tabular-nums muted">{i + 1}</span><span className="truncate">{r.roi}</span></span>
                            {r.ad_region && <span className="pill shrink-0 bg-brand-50 text-brand-700 ring-1 ring-inset ring-brand-100">AD region</span>}
                          </div>
                          <div className="ml-6 mt-1.5 h-2 rounded-full bg-ink-100"><div className="h-2 rounded-full bg-gradient-to-r from-brand-500 to-violet-500" style={{ width: `${(100 * r.share) / max}%` }} /></div>
                        </div>
                      );
                    })}
                  </div>
                  <p className="mt-5 text-xs muted">"AD region": hippocampus, amygdala, parahippocampal, entorhinal and temporal cortex, regions known to shrink early in Alzheimer's disease.</p>
                </div>
              </div>
              <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
                <AlertTriangle size={16} className="mt-0.5 shrink-0" />
                Research software, not a medical device. Results are model estimates from research cohorts and must not be used for diagnosis or treatment decisions.
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
