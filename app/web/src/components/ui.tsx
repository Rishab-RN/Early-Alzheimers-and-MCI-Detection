import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { Info, SearchX } from "lucide-react";

export function Page({ eyebrow, title, lead, icon: Icon, aside, children }: {
  eyebrow?: string; title: string; lead?: ReactNode; icon?: LucideIcon; aside?: ReactNode; children: ReactNode;
}) {
  return (
    <div className="mx-auto max-w-[1400px] space-y-6 px-5 py-6 lg:px-10 lg:py-8">
      <header className="relative overflow-hidden rounded-3xl border border-ink-200/80 bg-white px-6 py-7 shadow-[0_1px_2px_rgba(15,23,42,0.04)] lg:px-9 lg:py-9">
        <div aria-hidden className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-brand-200/50 blur-3xl" />
        <div aria-hidden className="pointer-events-none absolute -bottom-28 right-40 h-60 w-60 rounded-full bg-sky-200/40 blur-3xl" />
        <div className="relative flex flex-wrap items-end justify-between gap-6">
          <div className="max-w-3xl">
            {eyebrow && (
              <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-brand-100 bg-brand-50/80 py-1 pl-1.5 pr-3">
                {Icon && <span className="grid h-5 w-5 place-items-center rounded-full bg-brand-600 text-white"><Icon size={12} /></span>}
                <span className="eyebrow text-[11px]">{eyebrow}</span>
              </div>
            )}
            <h1 className="h1">{title}</h1>
            {lead && <p className="lead mt-3">{lead}</p>}
          </div>
          {aside}
        </div>
      </header>
      <div className="fade-up space-y-6">{children}</div>
    </div>
  );
}

export function Section({ title, sub, icon: Icon, right }: { title: string; sub?: ReactNode; icon?: LucideIcon; right?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-3 pt-2">
      <div className="flex items-center gap-3">
        {Icon && <span className="grid h-9 w-9 place-items-center rounded-xl bg-white text-brand-600 shadow-sm ring-1 ring-ink-200"><Icon size={18} /></span>}
        <div><h2 className="text-lg font-semibold tracking-tight">{title}</h2>{sub && <p className="text-sm muted">{sub}</p>}</div>
      </div>
      {right}
    </div>
  );
}

const TONE = {
  brand: "from-brand-500 to-violet-500", ext: "from-ext-500 to-amber-400", ink: "from-ink-400 to-ink-300",
  green: "from-emerald-500 to-teal-400", int: "from-int-500 to-sky-400",
};

/** Stat tile: label · value (text ink, never the data colour) · sub. Tone only colours the accent bar. */
export function Kpi({ label, value, sub, tone = "brand", icon: Icon }: {
  label: string; value: ReactNode; sub?: ReactNode; tone?: keyof typeof TONE; icon?: LucideIcon;
}) {
  return (
    <div className="card relative overflow-hidden">
      <div className={`absolute inset-x-0 top-0 h-1 bg-gradient-to-r ${TONE[tone]}`} />
      <div className="flex items-center justify-between gap-2">
        <div className="text-sm font-medium muted">{label}</div>
        {Icon && <Icon size={17} className="text-ink-300" />}
      </div>
      <div className="mt-2 text-[34px] font-semibold leading-tight tabular-nums tracking-tight text-ink-900" style={{ fontFamily: "var(--font-display)" }}>{value}</div>
      {sub && <div className="mt-1.5 text-sm leading-snug muted">{sub}</div>}
    </div>
  );
}

/** Shown when a result file is not present in this build. */
export function Pending({ what }: { what: string }) {
  return (
    <div className="card flex items-center gap-3 border-dashed bg-ink-50/60 text-sm muted">
      <SearchX size={18} className="shrink-0 text-ink-300" />
      <span><b className="text-ink-700">{what}</b>: no result file for this selection.</span>
    </div>
  );
}

export function Loading({ rows = 2 }: { rows?: number }) {
  return (
    <div className="space-y-6" aria-busy="true" aria-label="Loading">
      <div className="skeleton h-12 w-80" />
      {Array.from({ length: rows }, (_, i) => <div key={i} className="skeleton h-72" />)}
    </div>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-3 rounded-2xl border border-brand-100 bg-gradient-to-r from-brand-50 to-white px-4 py-3.5 text-sm text-brand-900">
      <Info size={17} className="mt-0.5 shrink-0 text-brand-600" /><div>{children}</div>
    </div>
  );
}

export function Seg<T extends string>({ value, onChange, options, dark }: { value: T; onChange: (v: T) => void; options: [T, string][]; dark?: boolean }) {
  return (
    <div className={dark ? "seg seg-dark" : "seg"} role="tablist">
      {options.map(([v, l]) => <button key={v} role="tab" aria-selected={v === value} data-on={v === value} onClick={() => onChange(v)}>{l}</button>)}
    </div>
  );
}

/** Colour key for a class or cohort; identity comes from the swatch, the text stays ink. */
export function Swatch({ color, children }: { color: string; children: ReactNode }) {
  return <span className="inline-flex items-center gap-1.5"><span className="swatch" style={{ background: color }} />{children}</span>;
}
