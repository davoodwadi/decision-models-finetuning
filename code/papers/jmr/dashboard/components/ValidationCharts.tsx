"use client";

import { useMemo, useState } from "react";
import type { EChartsOption, SeriesOption } from "echarts";
import { ChevronDown, ChevronRight } from "lucide-react";

import { EChartCard } from "@/components/EChartCard";
import { fmtNum, fmtSigned, pickPointForMode } from "@/lib/format";
import { colorForSlot } from "@/lib/palette";
import type {
  ComparisonMode,
  HumanCeilings,
  RunCatalogEntry,
  RunSeriesPayload,
  ValidatorMetrics,
} from "@/lib/types";

interface ValidationChartsProps {
  selectedRuns: RunCatalogEntry[];
  seriesMap: Record<string, RunSeriesPayload>;
  colorSlots: Record<string, number>;
  baselineRun: RunCatalogEntry | null;
  ceilings: HumanCeilings;
  mode: ComparisonMode;
  matchedStep: number | null;
  includeStep0: boolean;
  showCeiling: boolean;
  dark: boolean;
}

const VALIDATOR_TITLES: Record<string, string> = {
  hints7_val20: "HINTS 7 Val (in-survey)",
  shed2025: "SHED 2025 (zero-shot)",
  wvs7_val50: "WVS7 val50 (cross-domain)",
  issp2022_v1_gender: "ISSP 2022 Val",
};

export function chartTheme(dark: boolean) {
  return {
    ink: dark ? "#e4e4e7" : "#18181b",
    muted: dark ? "#a1a1aa" : "#52525b",
    grid: dark ? "rgba(255,255,255,0.08)" : "rgba(24,24,27,0.08)",
    zeroLine: dark ? "rgba(255,255,255,0.32)" : "rgba(24,24,27,0.38)",
    refLine: dark ? "rgba(161,161,170,0.45)" : "rgba(82,82,91,0.45)",
    tooltipBg: dark ? "#1b202c" : "#ffffff",
    tooltipBorder: dark ? "#2e3547" : "#e4e3dc",
    surface: dark ? "#151922" : "#ffffff",
  };
}

function buildMetricLineOption({
  runs,
  seriesMap,
  colorSlots,
  baselineRun,
  validator,
  metric,
  includeStep0,
  showZeroLine,
  targetLine,
  ceilingValue,
  baselineMode,
  matchedStep,
  signed,
  dark,
}: {
  runs: RunCatalogEntry[];
  seriesMap: Record<string, RunSeriesPayload>;
  colorSlots: Record<string, number>;
  baselineRun: RunCatalogEntry | null;
  validator: string;
  metric: keyof ValidatorMetrics;
  includeStep0: boolean;
  showZeroLine?: boolean;
  targetLine?: { value: number; label: string };
  ceilingValue?: number | null;
  baselineMode: ComparisonMode;
  matchedStep: number | null;
  signed?: boolean;
  dark: boolean;
}): { option: EChartsOption; hasData: boolean } {
  const t = chartTheme(dark);
  const series: SeriesOption[] = [];
  let hasData = false;

  const basePt = baselineRun
    ? pickPointForMode(baselineRun, seriesMap[baselineRun.id], baselineMode, matchedStep)
    : null;
  const baseRefVal = basePt?.validators[validator]?.[metric] ?? null;

  for (const run of runs) {
    const payload = seriesMap[run.id];
    const pts = (payload?.valPoints ?? []).filter((p) => includeStep0 || p.step > 0);
    const data: [number, number][] = [];
    for (const p of pts) {
      const v = p.validators[validator]?.[metric];
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        data.push([p.step, v]);
        hasData = true;
      }
    }
    if (data.length === 0) continue;

    const color = colorForSlot(colorSlots[run.id] ?? 0, dark);
    const activePt = pickPointForMode(run, payload, baselineMode, matchedStep);
    const activeVal = activePt?.validators[validator]?.[metric] ?? null;

    const markPointData =
      activePt && activeVal !== null && (includeStep0 || activePt.step > 0)
        ? [
            {
              name: `${run.shortLabel} @${activePt.step}`,
              coord: [activePt.step, activeVal],
              symbol: "diamond",
              symbolSize: 9,
              itemStyle: {
                color,
                borderColor: t.surface,
                borderWidth: 2,
              },
            },
          ]
        : [];

    series.push({
      name: run.shortLabel,
      type: "line",
      data,
      smooth: false,
      showSymbol: data.length <= 16,
      symbolSize: 5,
      lineStyle: {
        width: run.status === "running" ? 2.6 : 2.0,
        color,
      },
      itemStyle: { color },
      emphasis: { focus: "series" },
      markPoint:
        markPointData.length > 0
          ? { silent: true, animation: false, tooltip: { show: false }, data: markPointData }
          : undefined,
    });
  }

  // Reference lines attached to first series so they render cleanly once
  const markLineData: Record<string, unknown>[] = [];
  if (showZeroLine) {
    markLineData.push({
      yAxis: 0,
      lineStyle: { color: t.zeroLine, type: "solid", width: 1.2 },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: "0 (grand mean)",
        color: t.muted,
        fontSize: 10,
      },
    });
  }
  if (targetLine) {
    markLineData.push({
      yAxis: targetLine.value,
      lineStyle: { color: t.zeroLine, type: "dashed", width: 1.2 },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: targetLine.label,
        color: t.muted,
        fontSize: 10,
      },
    });
  }
  if (ceilingValue !== null && ceilingValue !== undefined) {
    markLineData.push({
      yAxis: ceilingValue,
      lineStyle: { color: "#059669", type: "dotted", width: 1.4 },
      label: {
        show: true,
        position: "insideEndBottom",
        formatter: `Human split-half (${ceilingValue.toFixed(3)})`,
        color: dark ? "#34d399" : "#047857",
        fontSize: 10,
      },
    });
  }
  if (baseRefVal !== null && baselineRun) {
    markLineData.push({
      yAxis: baseRefVal,
      lineStyle: { color: t.refLine, type: "dashed", width: 1.1 },
      label: {
        show: true,
        position: "insideStartTop",
        formatter: `Base: ${signed ? fmtSigned(baseRefVal, 3) : fmtNum(baseRefVal, 3)}`,
        color: t.muted,
        fontSize: 10,
      },
    });
  }

  if (series.length > 0 && markLineData.length > 0) {
    (series[0] as Record<string, unknown>).markLine = {
      silent: true,
      symbol: "none",
      animation: false,
      data: markLineData,
    };
  }

  const option: EChartsOption = {
    animationDuration: 220,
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
            const txt = signed ? fmtSigned(v, 4) : fmtNum(v, 4);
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
      min: includeStep0 ? 0 : "dataMin",
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.muted, fontSize: 10.5 },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: {
        color: t.muted,
        fontSize: 10.5,
        formatter: (v: number) => (signed ? fmtSigned(v, 2) : fmtNum(v, 2)),
      },
      splitLine: { lineStyle: { color: t.grid } },
    },
    series,
  };

  return { option, hasData };
}

export function ValidationCharts({
  selectedRuns,
  seriesMap,
  colorSlots,
  baselineRun,
  ceilings,
  mode,
  matchedStep,
  includeStep0,
  showCeiling,
  dark,
}: ValidationChartsProps) {
  const [showDecomp, setShowDecomp] = useState(true);
  const [decompValidator, setDecompValidator] = useState<string>("hints7_val20");

  // Determine active validators across selected runs (preferring hints7_val20 + shed2025)
  const availableValidators = useMemo(() => {
    const set = new Set<string>();
    for (const r of selectedRuns) {
      for (const v of r.validators) set.add(v);
    }
    const ordered: string[] = [];
    for (const pref of ["hints7_val20", "shed2025", "wvs7_val50", "issp2022_v1_gender"]) {
      if (set.has(pref)) ordered.push(pref);
    }
    for (const v of set) {
      if (!ordered.includes(v)) ordered.push(v);
    }
    return ordered;
  }, [selectedRuns]);

  const primaryValidators = availableValidators.slice(0, 2);
  const activeDecompVal = availableValidators.includes(decompValidator)
    ? decompValidator
    : (availableValidators[0] ?? "hints7_val20");

  return (
    <section id="section-validation" className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-[var(--ink-primary)]">
            Validation Metrics per Step
          </h2>
          <p className="text-xs text-[var(--ink-muted)]">
            Crosshairs are synchronized across all validation and training charts. Diamonds mark the
            active comparison step ({mode === "matched" ? `step ${matchedStep ?? "—"}` : mode}).
          </p>
        </div>
      </div>

      {/* Primary Tradeoff Grid: R2_het and dist_kl for each primary validator */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {primaryValidators.map((valName) => {
          const titlePrefix = VALIDATOR_TITLES[valName] ?? valName;
          const r2Chart = buildMetricLineOption({
            runs: selectedRuns,
            seriesMap,
            colorSlots,
            baselineRun,
            validator: valName,
            metric: "R2_het_avg",
            includeStep0,
            showZeroLine: true,
            ceilingValue: showCeiling ? (ceilings[valName]?.R2_het_split_half_avg ?? null) : null,
            baselineMode: mode,
            matchedStep,
            signed: true,
            dark,
          });
          return (
            <EChartCard
              key={`${valName}-r2`}
              title={`${titlePrefix} · R²_het`}
              subtitle="Pooled demographic shift variance explained (0 = grand mean)"
              directionBadge={{ text: "↑ higher is better", tone: "up" }}
              option={r2Chart.option}
              isEmpty={!r2Chart.hasData}
              syncGroup="jmr-step-sync"
              dark={dark}
            />
          );
        })}

        {primaryValidators.map((valName) => {
          const titlePrefix = VALIDATOR_TITLES[valName] ?? valName;
          const klChart = buildMetricLineOption({
            runs: selectedRuns,
            seriesMap,
            colorSlots,
            baselineRun,
            validator: valName,
            metric: "dist_kl",
            includeStep0,
            baselineMode: mode,
            matchedStep,
            signed: false,
            dark,
          });
          return (
            <EChartCard
              key={`${valName}-kl`}
              title={`${titlePrefix} · dist_kl`}
              subtitle="Marginal response distribution KL divergence (nats)"
              directionBadge={{ text: "↓ lower is better", tone: "down" }}
              option={klChart.option}
              isEmpty={!klChart.hasData}
              syncGroup="jmr-step-sync"
              dark={dark}
            />
          );
        })}
      </div>

      {/* Heterogeneity Decomposition (collapsible) */}
      <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]/60 p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setShowDecomp((v) => !v)}
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-[var(--ink-primary)]"
          >
            {showDecomp ? (
              <ChevronDown className="h-4 w-4 text-[var(--ink-muted)]" />
            ) : (
              <ChevronRight className="h-4 w-4 text-[var(--ink-muted)]" />
            )}
            Heterogeneity Decomposition (Why is R²_het moving?)
          </button>

          {showDecomp && availableValidators.length > 0 && (
            <div className="flex items-center gap-1 rounded-lg bg-[var(--bg-subtle)] p-0.5">
              {availableValidators.map((v) => (
                <button
                  key={v}
                  type="button"
                  onClick={() => setDecompValidator(v)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                    activeDecompVal === v
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {VALIDATOR_TITLES[v] ?? v}
                </button>
              ))}
            </div>
          )}
        </div>

        {showDecomp && (
          <div className="mt-3 grid grid-cols-1 gap-4 xl:grid-cols-2">
            {(
              [
                {
                  metric: "corr_rho_avg" as const,
                  title: "Directional Correlation (corr_rho_avg)",
                  subtitle: "Sign & relative ordering of demographic shifts, independent of scale",
                  badge: { text: "↑ higher is better", tone: "up" as const },
                },
                {
                  metric: "slope_s_avg" as const,
                  title: "Regression Slope (slope_s_avg)",
                  subtitle: "Signal attenuation (< 1.0) vs. overshoot (> 1.0)",
                  badge: { text: "→ target 1.0", tone: "target" as const },
                  targetLine: { value: 1.0, label: "1.0 (unbiased slope)" },
                },
                {
                  metric: "amp" as const,
                  title: "Derived Shift Amplitude (a = slope_s / corr_rho)",
                  subtitle: "Predicted / human shift spread; excess amplitude drags down R²_het",
                  badge: { text: "optimal a ≈ ρ", tone: "neutral" as const },
                  targetLine: { value: 1.0, label: "1.0" },
                },
                {
                  metric: "disp_ratio_avg" as const,
                  title: "Dispersion Ratio (disp_ratio_avg)",
                  subtitle: "Option-distribution spread vs. human responses (1.0 = calibrated)",
                  badge: { text: "→ target 1.0", tone: "target" as const },
                  targetLine: { value: 1.0, label: "1.0 (calibrated)" },
                },
              ] as const
            ).map((cfg) => {
              const chart = buildMetricLineOption({
                runs: selectedRuns,
                seriesMap,
                colorSlots,
                baselineRun,
                validator: activeDecompVal,
                metric: cfg.metric,
                includeStep0,
                targetLine: "targetLine" in cfg ? cfg.targetLine : undefined,
                baselineMode: mode,
                matchedStep,
                signed: false,
                dark,
              });
              return (
                <EChartCard
                  key={`${activeDecompVal}-${cfg.metric}`}
                  title={`${VALIDATOR_TITLES[activeDecompVal] ?? activeDecompVal} · ${cfg.title}`}
                  subtitle={cfg.subtitle}
                  directionBadge={cfg.badge}
                  option={chart.option}
                  isEmpty={!chart.hasData}
                  height={250}
                  syncGroup="jmr-step-sync"
                  dark={dark}
                />
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
