import { lazy, Suspense, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { BarChart3, Brain, Database, Info, Lock, ScanLine, ShieldCheck, Sparkles, type LucideIcon } from "lucide-react";
import { Loading } from "./components/ui";

const Analyze = lazy(() => import("./pages/Analyze"));
const About = lazy(() => import("./pages/About"));
const Data = lazy(() => import("./pages/Data"));
const Results = lazy(() => import("./pages/Results"));
const Explain = lazy(() => import("./pages/Explain"));
const Reliability = lazy(() => import("./pages/Reliability"));

type Item = [string, string, LucideIcon];
const NAV: [string, Item[]][] = [
  ["Tool", [["/", "Analyse scan", ScanLine]]],
  ["Research", [["/results", "Performance", BarChart3], ["/explain", "Explainability", Sparkles], ["/reliability", "Reliability", ShieldCheck], ["/data", "Data & cohorts", Database]]],
  ["Project", [["/about", "About", Info]]],
];
const ALL = NAV.flatMap(([, items]) => items);

function Logo({ dark = true }: { dark?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-brand-500 via-violet-500 to-sky-500 text-white shadow-[0_8px_20px_-6px_rgba(99,102,241,0.8)]">
        <Brain size={21} />
      </div>
      <div className="leading-tight">
        <div className={`text-[15px] font-semibold ${dark ? "text-white" : "text-ink-900"}`}>Cross-Cohort AD</div>
        <div className={`text-[11px] ${dark ? "text-ink-400" : "text-ink-500"}`}>CN · MCI · AD from structural MRI</div>
      </div>
    </div>
  );
}

function useOnline() {
  const [ok, setOk] = useState<boolean | null>(null);
  useEffect(() => { fetch("/api/status").then((r) => setOk(r.ok)).catch(() => setOk(false)); }, []);
  return ok;
}

function Sidebar() {
  const online = useOnline();
  return (
    <aside className="sticky top-0 hidden h-screen flex-col overflow-y-auto bg-ink-950 px-4 py-6 lg:flex"
      style={{ background: "radial-gradient(420px 300px at 0% 0%, rgba(99,102,241,0.22), transparent 70%), #0a0f1e" }}>
      <div className="px-2"><Logo /></div>
      <nav className="mt-9 space-y-7">
        {NAV.map(([group, items]) => (
          <div key={group}>
            <div className="px-3 text-[10.5px] font-semibold uppercase tracking-[0.18em] text-ink-500">{group}</div>
            <div className="mt-2 space-y-1">
              {items.map(([to, label, Icon]) => (
                <NavLink key={to} to={to} end={to === "/"}
                  className={({ isActive }) => `group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition ${isActive
                    ? "bg-white/10 text-white shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)]" : "text-ink-400 hover:bg-white/5 hover:text-white"}`}>
                  {({ isActive }) => (<>
                    {isActive && <span className="absolute -left-4 top-2 bottom-2 w-1 rounded-r-full bg-gradient-to-b from-brand-400 to-sky-400" />}
                    <Icon size={18} className={isActive ? "text-brand-300" : "text-ink-500 group-hover:text-ink-300"} />{label}
                  </>)}
                </NavLink>
              ))}
            </div>
          </div>
        ))}
      </nav>
      <div className="mt-auto space-y-3 pt-8">
        <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-white"><Lock size={13} className="text-brand-300" /> Frozen model</div>
          <div className="mt-2 font-mono text-[12px] text-ink-300">final_mc</div>
          <div className="mt-1 text-[11.5px] leading-snug text-ink-400">9-member ordinal 3D-CNN ensemble · calibrated · frozen 12 Dec 2026, before any external test</div>
        </div>
        <div className="flex items-center gap-2 px-2 text-[11.5px] text-ink-400">
          <span className={`h-2 w-2 rounded-full ${online ? "bg-emerald-400 shadow-[0_0_0_3px_rgba(52,211,153,0.2)]" : online === false ? "bg-rose-400" : "bg-ink-500"}`} />
          {online ? "Analysis server online" : online === false ? "Analysis server offline" : "Connecting…"}
        </div>
        <p className="px-2 text-[11px] leading-snug text-ink-500">Research software, not a medical device.</p>
      </div>
    </aside>
  );
}

function MobileBar() {
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-ink-950/95 backdrop-blur lg:hidden">
      <div className="flex h-16 items-center px-5"><Logo /></div>
      <nav className="flex gap-1 overflow-x-auto px-3 pb-3">
        {ALL.map(([to, label, Icon]) => (
          <NavLink key={to} to={to} end={to === "/"}
            className={({ isActive }) => `flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium ${isActive ? "bg-white/10 text-white" : "text-ink-400"}`}>
            <Icon size={15} />{label}
          </NavLink>
        ))}
      </nav>
    </header>
  );
}

export default function App() {
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo({ top: 0 }); }, [pathname]);
  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[272px_1fr]">
      <Sidebar />
      <div className="min-w-0">
        <MobileBar />
        <main>
          <Suspense fallback={<div className="mx-auto max-w-[1400px] px-5 py-8 lg:px-10"><Loading rows={2} /></div>}>
            <Routes>
              <Route path="/" element={<Analyze />} />
              <Route path="/about" element={<About />} />
              <Route path="/data" element={<Data />} />
              <Route path="/results" element={<Results />} />
              <Route path="/explain" element={<Explain />} />
              <Route path="/reliability" element={<Reliability />} />
            </Routes>
          </Suspense>
        </main>
        <footer className="mx-auto max-w-[1400px] px-5 pb-10 pt-2 text-xs muted lg:px-10">
          Research software, not a medical device. All results are computed from the ADNI and OASIS-3 cohorts. Not for clinical use.
        </footer>
      </div>
    </div>
  );
}
