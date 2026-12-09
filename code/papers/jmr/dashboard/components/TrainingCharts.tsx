"use client";

import { useState } from "react";
import type { EChartsOption, SeriesOption } from "echarts";

import { EChartCard } from "@/components/EChartCard";
import { fmtNum, fmtPct } from "@/lib/format";
import { colorForSlot } from "@/lib/palette";
import type { RunCatalogEntry, RunSeriesPayload, SmoothedStepPoint } from "@/lib/types";

interface TrainingChartsProps {
  selectedRuns: RunCatalogEntry[];
  seriesMap: Record<string, RunSeriesPayload>;
  colorSlots: Record<string, number>;
  smoothWindow: number;
  onSmoothChange: (w: number) => void;
  dark: boolean;
}

const SMOOTH_OPTIONS = [
  { value: 1, label: "Raw" },
  { value: 50, label: "50-step" },
  { value: 100, label: "100-step" },
  { value: 200, label: "200-step" },
];

function themeColors(dark: boolean) {
  return {
    ink: dark ? "#e4e4e7" : "#18181b",
    muted: dark ? "#a1a1aa" : "#52525b",
    grid: dark ? "rgba(255,255,255,0.08)" : "rgba(24,24,27,0.08)",
    refLine: dark ? "rgba(161,161,170,0.45)" : "rgba(82,82,91,0.45)",
    tooltipBg: dark ? "#1b202c" : "#ffffff",
    tooltipBorder: dark ? "#2e3547" : "#e4e3dc",
  };
}

function buildStepOption({
  runs,
  seriesMap,
  colorSlots,
  dark,
  logY,
  yMin,
  yMax,
  unit,
  seriesBuilder,
  markLines,
}: {
  runs: RunCatalogEntry[];
  seriesMap: Record<string, RunSeriesPayload>;
  colorSlots: Record<string, number>;
  dark: boolean;
  logY?: boolean;
  yMin?: number;
  yMax?: number;
  unit?: "pct" | "num";
  seriesBuilder: (run: RunCatalogEntry, payload: RunSeriesPayload, color: string) => SeriesOption[];
  markLines?: Record<string, unknown>[];
}): { option: EChartsOption; hasData: boolean } {
  const t = themeColors(dark);
  const series: SeriesOption[] = [];

  for (const run of runs) {
    const payload = seriesMap[run.id];
    if (!payload || payload.stepPoints.length === 0) continue;
    const color = colorForSlot(colorSlots[run.id] ?? 0, dark);
    series.push(...seriesBuilder(run, payload, color));
  }

  const hasData = series.some((s) => Array.isArray(s.data) && s.data.length > 0);

  if (hasData && markLines && markLines.length > 0) {
    (series[0] as Record<string, unknown>).markLine = {
      silent: true,
      symbol: "none",
      animation: false,
      data: markLines,
    };
  }

  const option: EChartsOption = {
    animationDuration: 180,
    grid: { top: 18, right: 16, bottom: 48, left: 54 },
    tooltip: {
      trigger: "axis",
      confine: true,
      backgroundColor: t.tooltipBg,
      borderColor: t.tooltipBorder,
      textStyle: { color: t.ink, fontSize: 11.5 },
      axisPointer: {
        type: "line",
        lineStyle: { color: t.refLine, type: "dashed" },
      },
      formatter: (params: unknown) => {
        const list = Array.isArray(params) ? params : [];
        if (list.length === 0) return "";
        const step = list[0]?.axisValue;
        const rows = list
          .map((item: { marker?: string; seriesName?: string; value?: [number, number] }) => {
            const v = item.value?.[1];
            const txt = unit === "pct" ? fmtPct(v, 1) : fmtNum(v, 4);
            return `<div style="display:flex;justify-content:space-between;gap:14px;align-items:center;margin-top:2px;">
              <span>${item.marker ?? ""}${item.seriesName ?? ""}</span>
              <strong style="font-family:ui-monospace,monospace;font-variant-numeric:tabular-nums;">${txt}</strong>
            </div>`;
          })
          .join("");
        return `<div style="font-size:11px;font-weight:600;margin-bottom:4px;">Step ${Number(step).toLocaleString()}</div>${rows}`;
      },
    },
    legend: {
      bottom: 0,
      type: "scroll",
      icon: "roundRect",
      itemWidth: 10,
      itemHeight: 3,
      textStyle: { color: t.muted, fontSize: 11 },
    },
    xAxis: {
      type: "value",
      min: "dataMin",
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.muted, fontSize: 10.5 },
      splitLine: { show: false },
    },
    yAxis: {
      type: logY ? "log" : "value",
      scale: !logY && yMin === undefined && yMax === undefined,
      min: logY ? undefined : yMin,
      max: logY ? undefined : yMax,
      axisLabel: {
        color: t.muted,
        fontSize: 10.5,
        formatter: (v: number) =>
          unit === "pct" ? `${v}%` : logY ? String(v) : fmtNum(v, 2),
      },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series,
  };

  return { option, hasData };
}

function extractPoints(
  pts: SmoothedStepPoint[],
  key: keyof Omit<SmoothedStepPoint, "step">,
  positiveOnly = false,
): [number, number][] {
  const out: [number, number][] = [];
  for (const p of pts) {
    const v = p[key];
    if (v !== null && Number.isFinite(v) && (!positiveOnly || v > 0)) {
      out.push([p.step, v]);
    }
  }
  return out;
}

export function TrainingCharts({
  selectedRuns,
  seriesMap,
  colorSlots,
  smoothWindow,
  onSmoothChange,
  dark,
}: TrainingChartsProps) {
  const [gradLogY, setGradLogY] = useState(true);
  const t = themeColors(dark);

  const distinctClips = Array.from(
    new Set(
      selectedRuns
        .map((r) => r.config.gradClip)
        .filter((v): v is number => v !== null && v > 0),
    ),
  ).sort((a, b) => a - b);

  // 1. Stream A train_kl (plus dashed marginal_ce for w_ce == 0 runs)
  const trainKlChart = buildStepOption({
    runs: selectedRuns,
    seriesMap,
    colorSlots,
    dark,
    seriesBuilder: (run, payload, color) => {
      if (run.loss.wCe === 0 && payload.hasMarginalCe) {
        const data = extractPoints(payload.stepPoints, "marginal_ce_loss");
        return data.length
          ? [
              {
                name: `${run.shortLabel} (1-trait CE)`,
                type: "line",
                data,
                showSymbol: false,
                lineStyle: { color, width: 2, type: "dashed" },
                itemStyle: { color },
              },
            ]
          : [];
      }
      const data = extractPoints(payload.stepPoints, "train_kl");
      return data.length
        ? [
            {
              name: run.shortLabel,
              type: "line",
              data,
              showSymbol: false,
              lineStyle: { color, width: 2 },
              itemStyle: { color },
            },
          ]
        : [];
    },
  });

  // 2. Stream B raw r2_loss (1 - R2_het)
  const r2LossChart = buildStepOption({
    runs: selectedRuns,
    seriesMap,
    colorSlots,
    dark,
    markLines: [
      {
        yAxis: 1.0,
        lineStyle: { color: t.refLine, type: "dashed", width: 1.1 },
        label: {
          show: true,
          position: "insideEndTop",
          formatter: "1.0 (grand mean)",
          color: t.muted,
          fontSize: 10,
        },
      },
    ],
    seriesBuilder: (run, payload, color) => {
      const data = extractPoints(payload.stepPoints, "r2_loss");
      return data.length
        ? [
            {
              name: run.shortLabel,
              type: "line",
              data,
              showSymbol: false,
              lineStyle: { color, width: 2 },
              itemStyle: { color },
            },
          ]
        : [];
    },
  });

  // 3. Total grad_norm (solid) + Stream A grad_norm (dashed)
  const gradChart = buildStepOption({
    runs: selectedRuns,
    seriesMap,
    colorSlots,
    dark,
    logY: gradLogY,
    markLines: distinctClips.map((clip) => ({
      yAxis: clip,
      lineStyle: { color: t.refLine, type: "dashed", width: 1.1 },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: `clip=${clip}`,
        color: t.muted,
        fontSize: 10,
      },
    })),
    seriesBuilder: (run, payload, color) => {
      const out: SeriesOption[] = [];
      const tot = extractPoints(payload.stepPoints, "grad_norm", gradLogY);
      if (tot.length) {
        out.push({
          name: run.shortLabel,
          type: "line",
          data: tot,
          showSymbol: false,
          lineStyle: { color, width: 2 },
          itemStyle: { color },
        });
      }
      if (payload.hasStreamAGrad) {
        const ga = extractPoints(payload.stepPoints, "grad_norm_stream_a", gradLogY);
        if (ga.length) {
          out.push({
            name: `${run.shortLabel} (Stream A)`,
            type: "line",
            data: ga,
            showSymbol: false,
            lineStyle: { color, width: 1.6, type: "dashed", opacity: 0.8 },
            itemStyle: { color },
          });
        }
      }
      return out;
    },
  });

  // 4. Rolling clipping rate (%)
  const clipChart = buildStepOption({
    runs: selectedRuns,
    seriesMap,
    colorSlots,
    dark,
    yMin: 0,
    yMax: 105,
    unit: "pct",
    seriesBuilder: (run, payload, color) => {
      const data = extractPoints(payload.stepPoints, "clip_rate_pct");
      return data.length
        ? [
            {
              name: payload.clipRateDerived ? `${run.shortLabel}*` : run.shortLabel,
              type: "line",
              data,
              showSymbol: false,
              lineStyle: { color, width: 2 },
              itemStyle: { color },
            },
          ]
        : [];
    },
  });

  // 5. Stream A share (grad_norm_stream_a / grad_norm)
  const shareChart = buildStepOption({
    runs: selectedRuns,
    seriesMap,
    colorSlots,
    dark,
    yMin: 0,
    yMax: 1.05,
    markLines: [
      {
        yAxis: 0.5,
        lineStyle: { color: t.refLine, type: "dashed", width: 1.1 },
        label: {
          show: true,
          position: "insideEndTop",
          formatter: "0.50 (balanced)",
          color: t.muted,
          fontSize: 10,
        },
      },
    ],
    seriesBuilder: (run, payload, color) => {
      if (!payload.hasStreamAGrad) return [];
      const data = extractPoints(payload.stepPoints, "stream_a_share");
      return data.length
        ? [
            {
              name: run.shortLabel,
              type: "line",
              data,
              showSymbol: false,
              lineStyle: { color, width: 2 },
              itemStyle: { color },
            },
          ]
        : [];
    },
  });

  return (
    <section id="section-training" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-[var(--ink-primary)]">
            Training Losses &amp; Gradient Telemetry
          </h2>
          <p className="text-xs text-[var(--ink-muted)]">
            Aligned on the same step axis as validation. Dashed lines in Gradient Norm show Stream A
            alone (<code className="font-mono">grad_norm_stream_a</code>).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs font-medium text-[var(--ink-muted)]">Rolling window:</span>
          <div className="flex items-center gap-0.5 rounded-lg bg-[var(--bg-subtle)] p-0.5">
            {SMOOTH_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => onSmoothChange(opt.value)}
                className={`rounded-md px-2 py-1 text-xs font-medium transition ${
                  smoothWindow === opt.value
                    ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <EChartCard
          title="Stream A Training KL (train_kl)"
          subtitle="Solid = Stream A marginal KL; dashed = 1-trait CE for w_ce = 0 runs"
          directionBadge={{ text: "↓ lower is better", tone: "down" }}
          option={trainKlChart.option}
          isEmpty={!trainKlChart.hasData}
          syncGroup="jmr-step-sync"
          dark={dark}
        />

        <EChartCard
          title="Stream B Heterogeneity Loss (r2_loss = 1 − R²_het)"
          subtitle="Logged in raw unscaled units regardless of RMS shift scaling (0 = exact fit, 1 = grand mean)"
          directionBadge={{ text: "↓ lower is better", tone: "down" }}
          option={r2LossChart.option}
          isEmpty={!r2LossChart.hasData}
          emptyMessage="None of the selected runs log het_r2 r2_loss."
          syncGroup="jmr-step-sync"
          dark={dark}
        />

        <EChartCard
          title="Pre-Clip Gradient Norm (Total & Stream A)"
          subtitle="Solid = combined L2 norm; dashed = Stream A norm alone"
          option={gradChart.option}
          isEmpty={!gradChart.hasData}
          syncGroup="jmr-step-sync"
          dark={dark}
          headerRight={
            <button
              type="button"
              onClick={() => setGradLogY((v) => !v)}
              className={`rounded-md border px-2 py-0.5 text-[11px] font-medium transition ${
                gradLogY
                  ? "border-blue-500/40 bg-blue-500/10 text-blue-700 dark:text-blue-300"
                  : "border-[var(--border-hairline)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              }`}
            >
              {gradLogY ? "Log Y" : "Linear Y"}
            </button>
          }
        />

        <EChartCard
          title="Rolling Gradient Clipping Rate (%)"
          subtitle="Percentage of steps exceeding grad_clip (* derived from grad_norm > clip on legacy runs)"
          directionBadge={{ text: "↓ less saturation", tone: "down" }}
          option={clipChart.option}
          isEmpty={!clipChart.hasData}
          syncGroup="jmr-step-sync"
          dark={dark}
        />
      </div>

      {shareChart.hasData && (
        <EChartCard
          title="Stream A Gradient Share (grad_norm_stream_a / grad_norm)"
          subtitle="Values near 1.0 indicate Stream A dominates updates; values near 0.0 indicate Stream B dominates"
          directionBadge={{ text: "balance diagnostic", tone: "neutral" }}
          option={shareChart.option}
          height={230}
          syncGroup="jmr-step-sync"
          dark={dark}
        />
      )}
    </section>
  );
}
