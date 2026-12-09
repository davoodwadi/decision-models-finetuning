"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";
import { Download } from "lucide-react";

export interface EChartCardProps {
  title: string;
  subtitle?: string;
  directionBadge?: {
    text: string;
    tone?: "neutral" | "up" | "down" | "target";
  };
  option: EChartsOption;
  height?: number;
  syncGroup?: string;
  dark: boolean;
  headerRight?: React.ReactNode;
  emptyMessage?: string;
  isEmpty?: boolean;
}

const connectedGroups = new Set<string>();

export function EChartCard({
  title,
  subtitle,
  directionBadge,
  option,
  height = 290,
  syncGroup,
  dark,
  headerRight,
  emptyMessage = "No data available for selected runs.",
  isEmpty = false,
}: EChartCardProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || isEmpty) return;

    const instance = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = instance;

    if (syncGroup) {
      instance.group = syncGroup;
      if (!connectedGroups.has(syncGroup)) {
        echarts.connect(syncGroup);
        connectedGroups.add(syncGroup);
      }
    }

    const ro = new ResizeObserver(() => {
      instance.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
  }, [syncGroup, isEmpty]);

  useEffect(() => {
    if (!chartRef.current || isEmpty) return;
    chartRef.current.setOption(option, { notMerge: true });
  }, [option, dark, isEmpty]);

  const handleExportPng = () => {
    if (!chartRef.current) return;
    const url = chartRef.current.getDataURL({
      type: "png",
      pixelRatio: 2,
      backgroundColor: dark ? "#151922" : "#ffffff",
    });
    const a = document.createElement("a");
    a.href = url;
    a.download = `${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.png`;
    a.click();
  };

  const badgeToneClass =
    directionBadge?.tone === "up"
      ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/20"
      : directionBadge?.tone === "down"
        ? "bg-blue-500/10 text-blue-700 dark:text-blue-300 border-blue-500/20"
        : directionBadge?.tone === "target"
          ? "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/20"
          : "bg-zinc-500/10 text-zinc-600 dark:text-zinc-300 border-zinc-500/20";

  return (
    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
      <div className="mb-2 flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
              {title}
            </h3>
            {directionBadge && (
              <span
                className={`inline-flex items-center rounded-md border px-1.5 py-0.5 text-[11px] font-medium ${badgeToneClass}`}
              >
                {directionBadge.text}
              </span>
            )}
          </div>
          {subtitle && (
            <p className="mt-0.5 text-xs text-[var(--ink-muted)]">{subtitle}</p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {headerRight}
          {!isEmpty && (
            <button
              type="button"
              onClick={handleExportPng}
              title="Export chart as PNG"
              className="rounded-md border border-[var(--border-hairline)] p-1 text-[var(--ink-muted)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
            >
              <Download className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {isEmpty ? (
        <div
          style={{ height }}
          className="flex items-center justify-center rounded-lg bg-[var(--bg-subtle)]/60 text-xs text-[var(--ink-muted)]"
        >
          {emptyMessage}
        </div>
      ) : (
        <div ref={containerRef} style={{ height, width: "100%" }} />
      )}
    </div>
  );
}
