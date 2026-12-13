import PlotlyLib from "plotly.js-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { Download } from "lucide-react";
import { useRef, type ReactNode } from "react";

const Plot = createPlotlyComponent(PlotlyLib);

/** Chart identities. Cohort pair and class triple both pass the dataviz palette validator
 *  (CVD ΔE ≥ 10, normal-vision ΔE ≥ 21 on the light surface); low-contrast hues always ship with labels or tables. */
export const C = {
  int: "#257de0", ext: "#f47230", grey: "#94a3b8", green: "#00b894", amber: "#f2a600", red: "#ec4647", sky: "#6a4ce2",
  soft: "#b6d5f8", ink: "#334155",
};
export const CLS_COLOR: Record<string, string> = { CN: C.green, MCI: C.amber, AD: C.red };

interface Props {
  title: string;
  subtitle?: ReactNode;
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  height?: number;
  source?: string;
}

const FONT = "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif";

export function Chart({ title, subtitle, data, layout = {}, height = 340, source }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const exportFig = () => {
    const gd = ref.current?.querySelector(".js-plotly-plot") as HTMLElement | null;
    if (gd) PlotlyLib.downloadImage(gd, { format: "png", filename: title.toLowerCase().replace(/[^a-z0-9]+/g, "_"), width: 1400, height: Math.round(height * 1.6) });
  };
  const axis = { gridcolor: "#edf0f5", zerolinecolor: "#dfe4ec", linecolor: "#cbd5e1", tickfont: { size: 12, color: "#64748b" }, title: { font: { size: 12, color: "#64748b" } } };
  return (
    <div className="card group" ref={ref}>
      <div className="mb-2 flex items-start justify-between gap-3">
        <div>
          <h3 className="h2">{title}</h3>
          {subtitle && <p className="mt-0.5 text-sm muted">{subtitle}</p>}
        </div>
        <button onClick={exportFig} title="Download PNG" aria-label={`Download ${title} as PNG`}
          className="rounded-lg border border-transparent p-1.5 text-ink-300 transition hover:border-ink-200 hover:bg-ink-50 hover:text-ink-700">
          <Download size={16} />
        </button>
      </div>
      <Plot data={data} useResizeHandler style={{ width: "100%", height }}
        layout={{
          autosize: true, height, margin: { l: 56, r: 16, t: 12, b: 80 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
          font: { family: FONT, size: 13, color: "#334155" }, barcornerradius: 4, bargap: 0.35, bargroupgap: 0.12,
          legend: { orientation: "h", y: -0.32, font: { size: 12 } },
          hoverlabel: { font: { family: FONT, size: 13, color: "#0f172a" }, bgcolor: "#ffffff", bordercolor: "#e2e8f0" },
          ...layout,
          xaxis: { ...axis, ...(layout.xaxis ?? {}), title: { ...axis.title, ...((layout.xaxis?.title as object) ?? {}) } },
          yaxis: { ...axis, ...(layout.yaxis ?? {}), title: { ...axis.title, ...((layout.yaxis?.title as object) ?? {}) } },
        } as Partial<Plotly.Layout>}
        config={{ displaylogo: false, responsive: true, displayModeBar: false }} />
      {source && <div className="mt-2 font-mono text-[11px] text-ink-400">source · {source}</div>}
    </div>
  );
}
