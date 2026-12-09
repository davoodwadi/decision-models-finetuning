"use client";

/**
 * Per-persona (per-attribute) evaluation section at the bottom of the dashboard.
 *
 * 1. Per-attribute het_eval heatmaps (mirrors Figure 2 of `src/pipelines/hints_diag/evaluation.py`):
 *    one panel per benchmark, a separated "Human split-half" reference row on top, then one row
 *    per selected run that has finished `het_eval`.
 * 2. Live per-attribute breakdown from validation segment columns, available while a run trains.
 */
import { useMemo, useState } from "react";
import type { EChartsOption, SeriesOption } from "echarts";

import { EChartCard } from "@/components/EChartCard";
import { chartTheme } from "@/components/ValidationCharts";
import { fmtSigned, fmtStep, pickPointForMode } from "@/lib/format";
import { colorForSlot } from "@/lib/palette";
import type {
  ComparisonMode,
  HetEvalAttrCheckpoint,
  HumanLiveSplitHalf,
  LivePersonaAttr,
  LivePersonaStep,
  PersonaMetricKey,
  RunCatalogEntry,
  RunPersonaPayload,
  RunSeriesPayload,
} from "@/lib/types";

interface PerPersonaChartsProps {
  selectedRuns: RunCatalogEntry[];
  seriesMap: Record<string, RunSeriesPayload>;
  personaMap: Record<string, RunPersonaPayload>;
  colorSlots: Record<string, number>;
  baselineRun: RunCatalogEntry | null;
  mode: ComparisonMode;
  matchedStep: number | null;
  dark: boolean;
}

const HEATMAP_BENCHES = ["hints7_val20", "shed2025", "wvs7_val50"] as const;
const LIVE_VALIDATORS = ["hints7_val20", "shed2025"] as const;

const BENCH_TITLES: Record<string, string> = {
  hints7_val20: "HINTS 7 Val (in-survey)",
  shed2025: "SHED 2025 (zero-shot)",
  wvs7_val50: "WVS7 val50 (cross-domain)",
};

// Matplotlib RdYlGn (11-class), the colormap used by the notebook heatmaps.
const RDYLGN = [
  "#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b", "#ffffbf",
  "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837",
];
// disp_ratio is ideal at 1: green in the middle, red on both sides.
const DISP_STOPS = [
  "#a50026", "#f46d43", "#fee08b", "#a6d96a", "#1a9850",
  "#a6d96a", "#fee08b", "#f46d43", "#a50026",
];

interface MetricSpec {
  label: string;
  axisName: string;
  min: number;
  max: number;
  stops: string[];
  hasHumanCeiling: boolean;
}

const METRIC_SPECS: Record<PersonaMetricKey, MetricSpec> = {
  R2_het: { label: "R²_het", axisName: "R²_het(d)", min: -0.5, max: 1.0, stops: RDYLGN, hasHumanCeiling: true },
  corr_rho: { label: "corr ρ", axisName: "ρ(d)", min: -0.5, max: 1.0, stops: RDYLGN, hasHumanCeiling: false },
  slope_s: { label: "slope s", axisName: "s(d)", min: -0.5, max: 1.0, stops: RDYLGN, hasHumanCeiling: false },
  disp_ratio: { label: "disp ratio", axisName: "disp(d)", min: 0.5, max: 1.5, stops: DISP_STOPS, hasHumanCeiling: false },
};

type LiveMetricKey = "contrastR2" | "contrastR" | "distKl";

const LIVE_METRICS: Record<
  LiveMetricKey,
  {
    label: string;
    better: "higher" | "lower";
    clampMin: number | null;
    desc: string;
    /** Field of the human split-half ceiling drawn as the human bar; null where none is defined. */
    humanKey: keyof HumanLiveSplitHalf | null;
  }
> = {
  contrastR2: {
    label: "Segment R² (proxy)",
    better: "higher",
    clampMin: -2,
    desc: "1 − Σ(Δm−Δh)² / ΣΔh² on level-centred, question-averaged answer positions",
    humanKey: "contrastR2",
  },
  contrastR: {
    label: "Contrast r",
    better: "higher",
    clampMin: null,
    desc: "Pearson r of human vs. model level contrasts (needs ≥3 levels)",
    humanKey: "contrastR",
  },
  distKl: {
    label: "dist_kl",
    better: "lower",
    clampMin: null,
    desc: "unweighted mean of per-level dist_kl (nats)",
    humanKey: null,
  },
};

// ---------------------------------------------------------------------------
// Colour helpers
// ---------------------------------------------------------------------------

function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Interpolate a colour from evenly spaced stops for `value` clamped to [min, max]. */
function colorFromStops(stops: string[], min: number, max: number, value: number): string {
  const t = Math.min(1, Math.max(0, (value - min) / (max - min)));
  const pos = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - i;
  const a = hexToRgb(stops[i]);
  const b = hexToRgb(stops[i + 1]);
  const mix = a.map((c, k) => Math.round(c + (b[k] - c) * f));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}

/** Pick a legible label colour (white on dark cells, near-black on light cells). */
function labelColorFor(rgb: string): string {
  const [r, g, b] = rgb.match(/\d+/g)!.map(Number);
  const luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return luminance < 0.5 ? "#ffffff" : "#111111";
}

/** Middle-ellipsis truncation so both the notebook prefix and the regime suffix stay readable. */
function truncate(label: string, maxLen: number): string {
  if (label.length <= maxLen) return label;
  const head = Math.ceil((maxLen - 1) / 2);
  const tail = Math.floor((maxLen - 1) / 2);
  return `${label.slice(0, head)}…${label.slice(label.length - tail)}`;
}

/** Ordered attribute list for a benchmark: human split-half order first, then any extras. */
function orderedAttrs(
  bench: string,
  human: Record<string, number> | undefined,
  checkpoints: (HetEvalAttrCheckpoint | null)[],
): string[] {
  const attrs: string[] = human ? Object.keys(human) : [];
  for (const cp of checkpoints) {
    const byAttr = cp?.benchmarks[bench];
    if (!byAttr) continue;
    for (const a of Object.keys(byAttr)) if (!attrs.includes(a)) attrs.push(a);
  }
  return attrs;
}

// ---------------------------------------------------------------------------
// Heatmap option
// ---------------------------------------------------------------------------

interface HeatmapRow {
  key: string;
  label: string;
  color: string | null;
  isBaseline: boolean;
  step: number | null;
  values: Record<string, number | null>;
  nQuestions: Record<string, number | null>;
}

function buildHeatmapOption({
  attrs,
  humanRow,
  rows,
  baselineValues,
  metric,
  dark,
}: {
  attrs: string[];
  humanRow: HeatmapRow | null;
  rows: HeatmapRow[];
  baselineValues: Record<string, number | null> | null;
  metric: PersonaMetricKey;
  dark: boolean;
}): { option: EChartsOption; height: number } {
  const t = chartTheme(dark);
  const spec = METRIC_SPECS[metric];
  const rowH = 30;
  const gap = 10;
  const top = 10;
  const labelWidth = 190;
  const legendWidth = 64;
  const bottomAxis = 44;

  // Grids: optional single-row human grid on top, then the runs grid below it.
  const grids: { top: number; height: number }[] = [];
  if (humanRow) grids.push({ top, height: rowH });
  const runsTop = humanRow ? top + rowH + gap : top;
  grids.push({ top: runsTop, height: Math.max(rowH, rowH * rows.length) });
  const height = runsTop + Math.max(rowH, rowH * rows.length) + bottomAxis;

  const gridGroups: HeatmapRow[][] = humanRow ? [[humanRow], rows] : [rows];
  const nullFill = dark ? "#262b36" : "#ececea";
  // ECharts heatmaps colour cells through a visualMap. Values are clamped into the colour range
  // (labels and tooltips still show the true value); missing cells get an out-of-range sentinel.
  const nullSentinel = spec.min - 1;

  const series: SeriesOption[] = gridGroups.map((group, gi) => ({
    type: "heatmap",
    xAxisIndex: gi,
    yAxisIndex: gi,
    data: group.flatMap((row, yi) =>
      attrs.map((attr, xi) => {
        const v = row.values[attr] ?? null;
        const fill = v === null ? nullFill : colorFromStops(spec.stops, spec.min, spec.max, v);
        const mapped = v === null ? nullSentinel : Math.min(spec.max, Math.max(spec.min, v));
        return {
          value: [xi, yi, mapped],
          label: {
            show: true,
            formatter: v === null ? "n/a" : fmtSigned(v, 2),
            color: v === null ? t.muted : labelColorFor(fill),
            fontSize: 11,
            fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
          },
        };
      }),
    ),
    itemStyle: { borderColor: t.surface, borderWidth: 2 },
    emphasis: { itemStyle: { borderColor: t.ink, borderWidth: 1.5 } },
    progressive: 0,
    animation: false,
  }));

  const rich: Record<string, { color: string; fontSize: number; fontWeight?: number }> = {
    name: { color: t.ink, fontSize: 11 },
    human: { color: t.ink, fontSize: 11, fontWeight: 700 },
    pin: { color: t.muted, fontSize: 10 },
  };
  for (const row of rows) {
    if (row.color) rich[`c${row.key.replace(/[^a-zA-Z0-9]/g, "")}`] = { color: row.color, fontSize: 13 };
  }

  const yAxes = gridGroups.map((group, gi) => ({
    type: "category" as const,
    gridIndex: gi,
    data: group.map((r) => r.key),
    inverse: true,
    axisTick: { show: false },
    axisLine: { show: false },
    axisLabel: {
      width: labelWidth - 14,
      overflow: "truncate" as const,
      formatter: (key: string) => {
        const row = group.find((r) => r.key === key);
        if (!row) return key;
        if (row === humanRow) return `{human|${row.label}}`;
        const dotStyle = `c${row.key.replace(/[^a-zA-Z0-9]/g, "")}`;
        const pin = row.isBaseline ? " {pin|◆}" : "";
        return `{${dotStyle}|●} {name|${truncate(row.label, 26)}}${pin}`;
      },
      rich,
    },
  }));

  const xAxes = gridGroups.map((_, gi) => ({
    type: "category" as const,
    gridIndex: gi,
    data: attrs,
    position: "bottom" as const,
    axisTick: { show: false },
    axisLine: { show: false },
    axisLabel: {
      show: gi === gridGroups.length - 1,
      color: t.muted,
      fontSize: 10.5,
      interval: 0,
      formatter: (a: string) => a.replace(/_/g, "\n"),
    },
  }));

  // Gradient legend drawn as graphic elements so it survives PNG export.
  const legendTop = top;
  const legendHeight = height - top - bottomAxis;
  const gradientStops = spec.stops.map((color, i) => ({
    offset: i / (spec.stops.length - 1),
    color,
  }));

  const option: EChartsOption = {
    backgroundColor: "transparent",
    animation: false,
    grid: grids.map((g) => ({
      left: labelWidth,
      right: legendWidth,
      top: g.top,
      height: g.height,
    })),
    xAxis: xAxes,
    yAxis: yAxes,
    visualMap: {
      show: false,
      type: "continuous",
      dimension: 2,
      seriesIndex: gridGroups.map((_, gi) => gi),
      min: spec.min,
      max: spec.max,
      inRange: { color: spec.stops },
      outOfRange: { color: nullFill },
    },
    tooltip: {
      trigger: "item",
      confine: true,
      backgroundColor: t.tooltipBg,
      borderColor: t.tooltipBorder,
      textStyle: { color: t.ink, fontSize: 11.5 },
      formatter: (params: unknown) => {
        const p = params as { seriesIndex: number; data: { value: [number, number, number] } };
        const group = gridGroups[p.seriesIndex];
        const row = group[p.data.value[1]];
        const attr = attrs[p.data.value[0]];
        const v = row.values[attr] ?? null;
        const lines = [
          `<div style="font-weight:600;margin-bottom:2px">${row.label}</div>`,
          `<div>${attr} · ${spec.axisName}: <b style="font-family:monospace">${fmtSigned(v, 4)}</b></div>`,
        ];
        if (row !== humanRow) {
          if (row.step !== null) lines.push(`<div style="opacity:.75">checkpoint @step ${fmtStep(row.step)}</div>`);
          const nq = row.nQuestions[attr];
          if (nq !== null && nq !== undefined) lines.push(`<div style="opacity:.75">${nq} questions</div>`);
          const base = baselineValues?.[attr] ?? null;
          if (row.isBaseline) {
            lines.push(`<div style="opacity:.75">◆ pinned baseline</div>`);
          } else if (base !== null && v !== null) {
            const d = v - base;
            const good = metric === "disp_ratio" ? Math.abs(v - 1) < Math.abs(base - 1) : d > 0;
            const color = Math.abs(d) < 5e-4 ? t.muted : good ? "#10b981" : "#f43f5e";
            lines.push(
              `<div>Δ vs pinned baseline: <b style="font-family:monospace;color:${color}">${fmtSigned(d, 4)}</b></div>`,
            );
          }
          const ceiling = humanRow?.values[attr] ?? null;
          if (spec.hasHumanCeiling && ceiling !== null && v !== null && ceiling > 0 && v > 0) {
            lines.push(
              `<div style="opacity:.75">${Math.round((v / ceiling) * 100)}% of human ceiling (${fmtSigned(ceiling, 3)})</div>`,
            );
          }
        }
        return lines.join("");
      },
    },
    graphic: [
      {
        type: "rect",
        right: 30,
        top: legendTop,
        shape: { width: 12, height: legendHeight },
        style: {
          fill: { type: "linear", x: 0, y: 1, x2: 0, y2: 0, colorStops: gradientStops },
          stroke: t.grid,
        },
        silent: true,
      },
      {
        type: "text",
        right: 4,
        top: legendTop - 2,
        style: { text: fmtSigned(spec.max, 1), fill: t.muted, fontSize: 10 },
        silent: true,
      },
      {
        type: "text",
        right: 4,
        top: legendTop + legendHeight - 10,
        style: { text: fmtSigned(spec.min, 1), fill: t.muted, fontSize: 10 },
        silent: true,
      },
    ],
    series,
  };
  return { option, height };
}

// ---------------------------------------------------------------------------
// Live bar option
// ---------------------------------------------------------------------------

interface LiveRunPoint {
  run: RunCatalogEntry;
  color: string;
  isBaseline: boolean;
  step: number;
  attrs: Record<string, LivePersonaAttr>;
}

/** Live step for a target training step: exact, else the latest step <= target, else null. */
function liveStepAt(steps: LivePersonaStep[], target: number): LivePersonaStep | null {
  let found: LivePersonaStep | null = null;
  for (const s of steps) {
    if (s.step === target) return s;
    if (s.step <= target) found = s;
  }
  return found;
}

const HUMAN_BAR_NAME = "Human split-half";

function buildLiveBarOption({
  points,
  attrs,
  metric,
  baselinePoint,
  human,
  dark,
}: {
  points: LiveRunPoint[];
  attrs: string[];
  metric: LiveMetricKey;
  baselinePoint: LiveRunPoint | null;
  /** attribute -> human split-half ceilings for this validator (undefined if not computed). */
  human: Record<string, HumanLiveSplitHalf> | undefined;
  dark: boolean;
}): { option: EChartsOption; clampMin: number | null; hasHuman: boolean } {
  const t = chartTheme(dark);
  const spec = LIVE_METRICS[metric];
  const rawValues = points.flatMap((p) => attrs.map((a) => p.attrs[a]?.[metric] ?? null));
  const finite = rawValues.filter((v): v is number => v !== null);
  const dataMin = finite.length > 0 ? Math.min(...finite) : 0;
  const clampMin = spec.clampMin !== null && dataMin < spec.clampMin ? spec.clampMin : null;

  const series: SeriesOption[] = points.map((p) => ({
    type: "bar",
    name: p.run.id,
    barMaxWidth: 18,
    itemStyle: {
      color: p.color,
      borderRadius: 2,
      // Pinned baseline gets a dashed outline so it stays identifiable without a legend.
      borderColor: p.isBaseline ? t.ink : "transparent",
      borderWidth: p.isBaseline ? 1.5 : 0,
      borderType: "dashed",
    },
    data: attrs.map((a) => {
      const v = p.attrs[a]?.[metric] ?? null;
      if (v === null) return null;
      return clampMin !== null ? Math.max(v, clampMin) : v;
    }),
  }));

  // Human split-half ceiling: what an independent half of the human sample scores against the other half
  // on the same metric (computed offline from respondent data; contrast r needs ≥3 levels).
  const humanKey = spec.humanKey;
  const humanValues = attrs.map((a) => (humanKey !== null ? (human?.[a]?.[humanKey] ?? null) : null));
  const hasHuman = humanValues.some((v) => v !== null);
  if (hasHuman) {
    series.unshift({
      type: "bar",
      name: HUMAN_BAR_NAME,
      barMaxWidth: 18,
      itemStyle: { color: t.ink, opacity: 0.8, borderRadius: 2 },
      data: humanValues,
    });
  }

  const option: EChartsOption = {
    backgroundColor: "transparent",
    animation: false,
    grid: { left: 52, right: 16, top: hasHuman ? 30 : 16, bottom: 44 },
    legend:
      hasHuman
        ? {
            data: [HUMAN_BAR_NAME],
            top: 4,
            right: 8,
            itemWidth: 12,
            itemHeight: 9,
            textStyle: { color: t.muted, fontSize: 10.5 },
          }
        : undefined,
    xAxis: {
      type: "category",
      data: attrs,
      axisTick: { show: false },
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: {
        color: t.muted,
        fontSize: 10.5,
        interval: 0,
        formatter: (a: string) => a.replace(/_/g, "\n"),
      },
    },
    yAxis: {
      type: "value",
      min: clampMin ?? undefined,
      scale: metric === "distKl",
      axisLabel: { color: t.muted, fontSize: 10.5 },
      splitLine: { lineStyle: { color: t.grid } },
    },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      confine: true,
      backgroundColor: t.tooltipBg,
      borderColor: t.tooltipBorder,
      textStyle: { color: t.ink, fontSize: 11.5 },
      formatter: (params: unknown) => {
        const list = Array.isArray(params) ? (params as { dataIndex: number }[]) : [];
        if (list.length === 0) return "";
        const attr = attrs[list[0].dataIndex];
        const base = baselinePoint?.attrs[attr]?.[metric] ?? null;
        const lines = [`<div style="font-weight:600;margin-bottom:2px">${attr} · ${spec.label}</div>`];
        const human = humanValues[list[0].dataIndex];
        if (human !== null) {
          lines.push(
            `<div><span style="color:${t.ink}">■</span> ${HUMAN_BAR_NAME}: <b style="font-family:monospace">${fmtSigned(human, 4)}</b></div>`,
          );
        }
        for (const p of points) {
          const a = p.attrs[attr];
          const v = a?.[metric] ?? null;
          let delta = "";
          if (!p.isBaseline && base !== null && v !== null) {
            const d = v - base;
            const good = spec.better === "higher" ? d > 0 : d < 0;
            const color = Math.abs(d) < 5e-4 ? t.muted : good ? "#10b981" : "#f43f5e";
            delta = ` <span style="font-family:monospace;color:${color}">${fmtSigned(d, 3)}</span>`;
          }
          const levels = a ? ` <span style="opacity:.6">(${a.nLevels} lv)</span>` : "";
          lines.push(
            `<div><span style="color:${p.color}">●</span> ${truncate(p.run.shortLabel, 34)}${p.isBaseline ? " ◆" : ""} <span style="opacity:.6">@${fmtStep(p.step)}</span>: <b style="font-family:monospace">${fmtSigned(v, 4)}</b>${delta}${levels}</div>`,
          );
        }
        if (clampMin !== null) lines.push(`<div style="opacity:.6;margin-top:2px">bars clipped at ${clampMin}</div>`);
        return lines.join("");
      },
    },
    series,
  };
  return { option, clampMin, hasHuman };
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

function SegmentedToggle<T extends string>({
  options,
  value,
  onChange,
}: {
  options: { id: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex items-center gap-0.5 rounded-lg bg-[var(--bg-subtle)] p-0.5">
      {options.map((opt) => (
        <button
          key={opt.id}
          type="button"
          onClick={() => onChange(opt.id)}
          className={`rounded-md px-2 py-1 text-xs font-medium transition ${
            value === opt.id
              ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
              : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
          }`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

export function PerPersonaCharts({
  selectedRuns,
  seriesMap,
  personaMap,
  colorSlots,
  baselineRun,
  mode,
  matchedStep,
  dark,
}: PerPersonaChartsProps) {
  const [checkpoint, setCheckpoint] = useState<"best" | "last">("best");
  const [metric, setMetric] = useState<PersonaMetricKey>("R2_het");
  const [showStep0, setShowStep0] = useState(true);
  const [liveMetric, setLiveMetric] = useState<LiveMetricKey>("contrastR2");

  const colorOf = (run: RunCatalogEntry) => colorForSlot(colorSlots[run.id] ?? 0, dark);

  // Runs with / without finished het_eval for the heatmaps.
  const withHetEval = selectedRuns.filter((r) => personaMap[r.id]?.hetEval?.[checkpoint]);
  const awaitingHetEval = selectedRuns.filter((r) => personaMap[r.id] && !personaMap[r.id].hetEval?.[checkpoint]);
  const errored = selectedRuns.filter((r) => personaMap[r.id]?.error);

  // Shared references: human split-half and step-0 from the first selected run that has them.
  const humanSource = selectedRuns
    .map((r) => personaMap[r.id])
    .find((p) => p && Object.keys(p.humanSplitHalf).length > 0);
  const humanLiveSource = [...selectedRuns, ...(baselineRun ? [baselineRun] : [])]
    .map((r) => personaMap[r.id])
    .find((p) => p && Object.keys(p.humanLiveSplitHalf).length > 0);
  const step0 = selectedRuns.map((r) => personaMap[r.id]?.hetEval?.step0).find((cp) => cp) ?? null;
  const baselineCheckpoint = baselineRun ? (personaMap[baselineRun.id]?.hetEval?.[checkpoint] ?? null) : null;

  const heatmaps = useMemo(() => {
    const spec = METRIC_SPECS[metric];
    return HEATMAP_BENCHES.map((bench) => {
      const human = humanSource?.humanSplitHalf[bench];
      const checkpoints = withHetEval.map((r) => personaMap[r.id].hetEval![checkpoint]);
      const attrs = orderedAttrs(bench, human, checkpoints);
      const humanRow: HeatmapRow | null =
        spec.hasHumanCeiling && human
          ? {
              key: "__human__",
              label: "Human split-half",
              color: null,
              isBaseline: false,
              step: null,
              values: Object.fromEntries(attrs.map((a) => [a, human[a] ?? null])),
              nQuestions: {},
            }
          : null;
      const rowFrom = (
        key: string,
        label: string,
        color: string | null,
        cp: HetEvalAttrCheckpoint,
        isBaseline: boolean,
      ): HeatmapRow => ({
        key,
        label,
        color,
        isBaseline,
        step: cp.step,
        values: Object.fromEntries(attrs.map((a) => [a, cp.benchmarks[bench]?.[a]?.[metric] ?? null])),
        nQuestions: Object.fromEntries(attrs.map((a) => [a, cp.benchmarks[bench]?.[a]?.nQuestions ?? null])),
      });
      const rows: HeatmapRow[] = [];
      if (showStep0 && step0 && step0.benchmarks[bench]) {
        rows.push(rowFrom("__step0__", "Step 0 (fresh r128)", dark ? "#a1a1aa" : "#71717a", step0, false));
      }
      for (const r of withHetEval) {
        const cp = personaMap[r.id].hetEval![checkpoint]!;
        if (!cp.benchmarks[bench]) continue;
        rows.push(rowFrom(r.id, r.shortLabel, colorOf(r), cp, baselineRun?.id === r.id));
      }
      const baselineValues = baselineCheckpoint?.benchmarks[bench]
        ? Object.fromEntries(attrs.map((a) => [a, baselineCheckpoint.benchmarks[bench][a]?.[metric] ?? null]))
        : null;
      const hasRuns = rows.some((r) => r.key !== "__step0__");
      const built = buildHeatmapOption({ attrs, humanRow, rows, baselineValues, metric, dark });
      return { bench, attrs, hasRuns, ...built };
    });
    // colorOf depends on colorSlots + dark, both listed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metric, checkpoint, showStep0, personaMap, selectedRuns, colorSlots, baselineRun, dark]);

  // Live per-attribute validator maps at the active comparison step (baseline included for deltas).
  const liveSnapshots = useMemo(() => {
    const out: { run: RunCatalogEntry; color: string; isBaseline: boolean; step: LivePersonaStep }[] = [];
    const runs = [...selectedRuns];
    if (baselineRun && !runs.some((r) => r.id === baselineRun.id)) runs.push(baselineRun);
    for (const run of runs) {
      const payload = personaMap[run.id];
      if (!payload || payload.live.steps.length === 0) continue;
      const target = pickPointForMode(run, seriesMap[run.id], mode, matchedStep)?.step ?? null;
      if (target === null) continue;
      const step = liveStepAt(payload.live.steps, target);
      if (!step) continue;
      out.push({ run, color: colorOf(run), isBaseline: baselineRun?.id === run.id, step });
    }
    return out;
    // colorOf depends on colorSlots + dark, both listed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedRuns, baselineRun, personaMap, seriesMap, mode, matchedStep, colorSlots, dark]);

  const liveCharts = useMemo(() => {
    const selectedIds = new Set(selectedRuns.map((r) => r.id));
    return LIVE_VALIDATORS.map((validator) => {
      // Narrow each snapshot to this validator's per-attribute aggregates.
      const allPoints: LiveRunPoint[] = liveSnapshots
        .filter((s) => validator in s.step.validators)
        .map((s) => ({
          run: s.run,
          color: s.color,
          isBaseline: s.isBaseline,
          step: s.step.step,
          attrs: s.step.validators[validator],
        }));
      const points = allPoints.filter((p) => selectedIds.has(p.run.id));
      const baselinePoint = allPoints.find((p) => p.isBaseline) ?? null;
      const human = humanSource?.humanSplitHalf[validator];
      const attrs: string[] = human ? Object.keys(human).filter((a) => points.some((p) => a in p.attrs)) : [];
      for (const p of points) for (const a of Object.keys(p.attrs)) if (!attrs.includes(a)) attrs.push(a);
      return {
        validator,
        points,
        ...buildLiveBarOption({
          points,
          attrs,
          metric: liveMetric,
          baselinePoint,
          human: humanLiveSource?.humanLiveSplitHalf[validator],
          dark,
        }),
      };
    });
  }, [liveSnapshots, selectedRuns, humanSource, humanLiveSource, liveMetric, dark]);


  const modeLabel =
    mode === "matched"
      ? `Matched Step ${fmtStep(matchedStep)}`
      : mode === "best_r2"
        ? "Best R² step"
        : mode === "best_kl"
          ? "Best KL step"
          : "Final step";

  const spec = METRIC_SPECS[metric];

  return (
    <section id="section-personas" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-[var(--ink-primary)]">
            Per-Persona Evaluation
          </h2>
          <p className="text-xs text-[var(--ink-muted)]">
            Per-attribute {spec.axisName} from <code className="font-mono">het_eval</code> (the
            notebook&rsquo;s Figure 2), plus a live per-attribute breakdown for runs still training.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedToggle
            options={[
              { id: "best", label: "best.pt" },
              { id: "last", label: "last.pt" },
            ]}
            value={checkpoint}
            onChange={setCheckpoint}
          />
          <SegmentedToggle
            options={(Object.keys(METRIC_SPECS) as PersonaMetricKey[]).map((k) => ({
              id: k,
              label: METRIC_SPECS[k].label,
            }))}
            value={metric}
            onChange={setMetric}
          />
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-[var(--ink-secondary)]">
            <input
              type="checkbox"
              checked={showStep0}
              onChange={(e) => setShowStep0(e.target.checked)}
              className="h-3.5 w-3.5 accent-[var(--ink-primary)]"
            />
            Step-0 row
          </label>
        </div>
      </div>

      {(awaitingHetEval.length > 0 || errored.length > 0 || !spec.hasHumanCeiling) && (
        <div className="space-y-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 px-3 py-2 text-xs text-[var(--ink-secondary)]">
          {awaitingHetEval.length > 0 && (
            <div>
              <span className="font-medium text-[var(--ink-primary)]">
                No {checkpoint}.pt het_eval yet:
              </span>{" "}
              {awaitingHetEval.map((r, i) => (
                <span key={r.id}>
                  {i > 0 && ", "}
                  <span style={{ color: colorOf(r) }}>●</span> {r.shortLabel}
                  {r.status === "running" ? ` (running, step ${fmtStep(r.lastStep)})` : ""}
                </span>
              ))}
              . Their live breakdown is shown below.
            </div>
          )}
          {errored.map((r) => (
            <div key={r.id} className="text-rose-700 dark:text-rose-300">
              Failed to read persona data for {r.shortLabel}: {personaMap[r.id].error}
            </div>
          ))}
          {!spec.hasHumanCeiling && (
            <div>The human split-half ceiling row is defined for R²_het only.</div>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-3">
        {heatmaps.map((h) => (
          <EChartCard
            key={h.bench}
            title={`${BENCH_TITLES[h.bench] ?? h.bench}: per-attribute ${spec.axisName}`}
            subtitle={`${checkpoint}.pt · colour range ${fmtSigned(spec.min, 1)} … ${fmtSigned(spec.max, 1)} · ◆ = pinned baseline`}
            option={h.option}
            height={h.height}
            dark={dark}
            isEmpty={!h.hasRuns || h.attrs.length === 0}
            emptyMessage={`No selected run has a ${checkpoint}.pt het_eval for this benchmark yet.`}
          />
        ))}
      </div>

      <div className="flex flex-wrap items-end justify-between gap-3 pt-2">
        <div>
          <h3 className="text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
            Live per-attribute breakdown
          </h3>
          <p className="text-xs text-[var(--ink-muted)]">
            From the validation segment columns at <strong>{modeLabel}</strong>, so it works before{" "}
            <code className="font-mono">het_eval</code> finishes. {LIVE_METRICS[liveMetric].desc}.
            This summary uses question-averaged positions, so it is not the same number as het_eval
            R²_het.{" "}
            {LIVE_METRICS[liveMetric].humanKey !== null &&
              (humanLiveSource
                ? "Dark bars: human split-half ceiling, i.e. one random half of the survey respondents scored against the other half on the same metric (20 splits)."
                : "No human split-half ceiling for these runs yet: run src/pipelines/hints_diag/segment_split_half.py.")}
          </p>
        </div>
        <SegmentedToggle
          options={(Object.keys(LIVE_METRICS) as LiveMetricKey[]).map((k) => ({
            id: k,
            label: LIVE_METRICS[k].label,
          }))}
          value={liveMetric}
          onChange={setLiveMetric}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {liveCharts.map((c) => (
          <EChartCard
            key={c.validator}
            title={`${BENCH_TITLES[c.validator] ?? c.validator}: ${LIVE_METRICS[liveMetric].label}`}
            subtitle={`${c.hasHuman ? "dark bar = human split-half ceiling · " : ""}dashed outline = pinned baseline${c.clampMin !== null ? ` · bars clipped at ${c.clampMin} (hover for exact values)` : ""}`}
            directionBadge={{
              text: LIVE_METRICS[liveMetric].better === "higher" ? "↑ better" : "↓ better",
              tone: LIVE_METRICS[liveMetric].better === "higher" ? "up" : "down",
            }}
            option={c.option}
            height={300}
            dark={dark}
            isEmpty={c.points.length === 0}
            emptyMessage="No validation segment data at this step for the selected runs."
          />
        ))}
      </div>

    </section>
  );
}
