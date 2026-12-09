"use client";

import { useMemo, useState } from "react";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowUpDown, SlidersHorizontal, Table2 } from "lucide-react";

import {
  deltaPolarity,
  fmtLr,
  fmtNum,
  fmtPct,
  fmtSigned,
  fmtStep,
  pickPointForMode,
} from "@/lib/format";
import { colorForSlot } from "@/lib/palette";
import type {
  ComparisonMode,
  RunCatalogEntry,
  RunSeriesPayload,
} from "@/lib/types";

interface ComparisonTablesProps {
  selectedRuns: RunCatalogEntry[];
  seriesMap: Record<string, RunSeriesPayload>;
  colorSlots: Record<string, number>;
  baselineRun: RunCatalogEntry | null;
  mode: ComparisonMode;
  matchedStep: number | null;
  dark: boolean;
}

interface MetricRow {
  id: string;
  label: string;
  status: string;
  color: string;
  isBaseline: boolean;
  step: number | null;
  h_R2: number | null;
  h_dR2: number | null;
  h_kl: number | null;
  h_dKl: number | null;
  h_rho: number | null;
  h_slope: number | null;
  h_amp: number | null;
  h_disp: number | null;
  s_R2: number | null;
  s_dR2: number | null;
  s_kl: number | null;
  s_dKl: number | null;
  s_rho: number | null;
  s_amp: number | null;
  wvs_R2: number | null;
  med_gn: number | null;
  med_ga: number | null;
  a_share: number | null;
  clip_pct: number | null;
  clip_derived: boolean;
  step_ms: number | null;
}

function DeltaPill({
  val,
  better,
  digits = 4,
}: {
  val: number | null;
  better: "higher" | "lower";
  digits?: number;
}) {
  if (val === null || !Number.isFinite(val)) {
    return <span className="text-[var(--ink-muted)]">—</span>;
  }
  const pol = deltaPolarity(val, better);
  const cls =
    pol === "good"
      ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
      : pol === "bad"
        ? "bg-rose-500/12 text-rose-700 dark:text-rose-300"
        : "bg-zinc-500/10 text-[var(--ink-secondary)]";
  return (
    <span className={`inline-block rounded px-1.5 py-0.5 font-mono text-[11px] tabular-nums ${cls}`}>
      {fmtSigned(val, digits)}
    </span>
  );
}

const colHelper = createColumnHelper<MetricRow>();

export function ComparisonTables({
  selectedRuns,
  seriesMap,
  colorSlots,
  baselineRun,
  mode,
  matchedStep,
  dark,
}: ComparisonTablesProps) {
  const [activeTab, setActiveTab] = useState<"metrics" | "metadata">("metrics");
  const [diffsOnly, setDiffsOnly] = useState(false);
  const [sorting, setSorting] = useState<SortingState>([]);

  const baselinePoint = useMemo(() => {
    if (!baselineRun) return null;
    return pickPointForMode(baselineRun, seriesMap[baselineRun.id], mode, matchedStep);
  }, [baselineRun, seriesMap, mode, matchedStep]);

  const metricRows = useMemo<MetricRow[]>(() => {
    const baseH = baselinePoint?.validators.hints7_val20;
    const baseS = baselinePoint?.validators.shed2025;

    return selectedRuns.map((r) => {
      const pt = pickPointForMode(r, seriesMap[r.id], mode, matchedStep);
      const h = pt?.validators.hints7_val20;
      const s = pt?.validators.shed2025;
      const isBase = baselineRun?.id === r.id;

      const hR2 = h?.R2_het_avg ?? null;
      const hKl = h?.dist_kl ?? null;
      const sR2 = s?.R2_het_avg ?? null;
      const sKl = s?.dist_kl ?? null;

      return {
        id: r.id,
        label: r.shortLabel,
        status: r.status,
        color: colorForSlot(colorSlots[r.id] ?? 0, dark),
        isBaseline: isBase,
        step: pt?.step ?? null,
        h_R2: hR2,
        h_dR2:
          !isBase && hR2 !== null && baseH?.R2_het_avg != null
            ? hR2 - baseH.R2_het_avg
            : null,
        h_kl: hKl,
        h_dKl:
          !isBase && hKl !== null && baseH?.dist_kl != null ? hKl - baseH.dist_kl : null,
        h_rho: h?.corr_rho_avg ?? null,
        h_slope: h?.slope_s_avg ?? null,
        h_amp: h?.amp ?? null,
        h_disp: h?.disp_ratio_avg ?? null,
        s_R2: sR2,
        s_dR2:
          !isBase && sR2 !== null && baseS?.R2_het_avg != null
            ? sR2 - baseS.R2_het_avg
            : null,
        s_kl: sKl,
        s_dKl:
          !isBase && sKl !== null && baseS?.dist_kl != null ? sKl - baseS.dist_kl : null,
        s_rho: s?.corr_rho_avg ?? null,
        s_amp: s?.amp ?? null,
        wvs_R2: r.hetEvalBest?.benchmarks.wvs7_val50?.R2_het_avg ?? null,
        med_gn: r.telemetrySummary.medianGradNorm,
        med_ga: r.telemetrySummary.medianGradStreamA,
        a_share: r.telemetrySummary.medianStreamAShare,
        clip_pct: r.telemetrySummary.clipRatePct,
        clip_derived: r.telemetrySummary.clipRateDerived,
        step_ms: r.telemetrySummary.medianStepMs,
      };
    });
  }, [selectedRuns, seriesMap, colorSlots, baselineRun, baselinePoint, mode, matchedStep, dark]);

  const columns = useMemo(
    () => [
      colHelper.accessor("label", {
        header: "Regime",
        cell: (info) => {
          const row = info.row.original;
          return (
            <div className="flex items-center gap-2 whitespace-nowrap">
              <span
                className="h-2.5 w-2.5 shrink-0 rounded-full"
                style={{ backgroundColor: row.color }}
              />
              <span className="font-medium text-[var(--ink-primary)]">{row.label}</span>
              {row.isBaseline && (
                <span className="rounded bg-zinc-800 px-1 py-0.5 text-[9px] font-semibold uppercase text-white dark:bg-zinc-200 dark:text-zinc-900">
                  Base
                </span>
              )}
              {row.status === "running" && (
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
              )}
            </div>
          );
        },
      }),
      colHelper.accessor("step", {
        header: "Step",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
            {fmtStep(info.getValue())}
          </span>
        ),
      }),
      colHelper.accessor("h_R2", {
        header: "HINTS R² ↑",
        cell: (info) => (
          <span className="font-mono text-xs font-semibold tabular-nums">
            {fmtSigned(info.getValue(), 4)}
          </span>
        ),
      }),
      colHelper.accessor("h_dR2", {
        header: "Δ R²",
        cell: (info) => <DeltaPill val={info.getValue()} better="higher" />,
      }),
      colHelper.accessor("h_kl", {
        header: "HINTS KL ↓",
        cell: (info) => (
          <span className="font-mono text-xs font-semibold tabular-nums">
            {fmtNum(info.getValue(), 4)}
          </span>
        ),
      }),
      colHelper.accessor("h_dKl", {
        header: "Δ KL",
        cell: (info) => <DeltaPill val={info.getValue()} better="lower" />,
      }),
      colHelper.accessor("h_rho", {
        header: "HINTS ρ ↑",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums">{fmtNum(info.getValue(), 3)}</span>
        ),
      }),
      colHelper.accessor("h_slope", {
        header: "HINTS s →1",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums">{fmtNum(info.getValue(), 3)}</span>
        ),
      }),
      colHelper.accessor("h_amp", {
        header: "HINTS a",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
            {fmtNum(info.getValue(), 3)}
          </span>
        ),
      }),
      colHelper.accessor("s_R2", {
        header: "SHED R² ↑",
        cell: (info) => (
          <span className="font-mono text-xs font-semibold tabular-nums">
            {fmtSigned(info.getValue(), 4)}
          </span>
        ),
      }),
      colHelper.accessor("s_dR2", {
        header: "Δ SHED R²",
        cell: (info) => <DeltaPill val={info.getValue()} better="higher" />,
      }),
      colHelper.accessor("s_kl", {
        header: "SHED KL ↓",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums">{fmtNum(info.getValue(), 4)}</span>
        ),
      }),
      colHelper.accessor("s_amp", {
        header: "SHED a",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
            {fmtNum(info.getValue(), 3)}
          </span>
        ),
      }),
      colHelper.accessor("wvs_R2", {
        header: "WVS7 R² ↑",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
            {info.getValue() !== null ? fmtSigned(info.getValue(), 3) : "pending"}
          </span>
        ),
      }),
      colHelper.accessor("med_gn", {
        header: "Med ‖g‖",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums">{fmtNum(info.getValue(), 2)}</span>
        ),
      }),
      colHelper.accessor("a_share", {
        header: "A / tot",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums">
            {info.getValue() !== null ? fmtNum(info.getValue(), 2) : "—"}
          </span>
        ),
      }),
      colHelper.accessor("clip_pct", {
        header: "Clip %",
        cell: (info) => {
          const row = info.row.original;
          return (
            <span
              className="font-mono text-xs tabular-nums"
              title={
                row.clip_derived
                  ? "Derived from grad_norm > grad_clip (historical run without was_clipped column)"
                  : "Directly logged was_clipped rate"
              }
            >
              {fmtPct(info.getValue(), 1)}
              {row.clip_derived && (
                <span className="ml-0.5 text-[10px] text-[var(--ink-muted)]">*</span>
              )}
            </span>
          );
        },
      }),
    ],
    [],
  );

  const table = useReactTable({
    data: metricRows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  // Side-by-side transposed metadata & loss-weight matrix
  const metadataSpecs = useMemo(() => {
    const specs: {
      section: "Loss Weights" | "Optimization" | "Data & Selection";
      label: string;
      getter: (r: RunCatalogEntry) => string;
    }[] = [
      { section: "Loss Weights", label: "Loss kind", getter: (r) => r.loss.kind },
      {
        section: "Loss Weights",
        label: "w_ce (Stream A)",
        getter: (r) => (r.loss.wCe !== null ? String(r.loss.wCe) : "—"),
      },
      {
        section: "Loss Weights",
        label: "w_r2 (Stream B)",
        getter: (r) => (r.loss.wR2 !== null ? String(r.loss.wR2) : "—"),
      },
      {
        section: "Loss Weights",
        label: "w_marginal_ce (1-trait CE)",
        getter: (r) => (r.loss.wMarginalCe !== null ? String(r.loss.wMarginalCe) : "—"),
      },
      {
        section: "Loss Weights",
        label: "w_contrast",
        getter: (r) =>
          r.loss.wContrast !== null
            ? `${r.loss.wContrast}${r.loss.contrastScope ? ` (${r.loss.contrastScope})` : ""}`
            : "—",
      },
      {
        section: "Loss Weights",
        label: "RMS shift scaling",
        getter: (r) =>
          r.loss.normalizeR2ByRmsShift === null
            ? "—"
            : r.loss.normalizeR2ByRmsShift
              ? "true"
              : "false",
      },
      {
        section: "Loss Weights",
        label: "r2_backward_scale",
        getter: (r) =>
          r.loss.r2BackwardScale !== null ? fmtNum(r.loss.r2BackwardScale, 6) : "—",
      },
      {
        section: "Loss Weights",
        label: "Effective w_r2 (w_eff)",
        getter: (r) =>
          r.loss.effectiveR2Weight !== null ? fmtNum(r.loss.effectiveR2Weight, 4) : "—",
      },
      {
        section: "Loss Weights",
        label: "den_mode",
        getter: (r) => r.loss.denMode ?? "—",
      },
      {
        section: "Loss Weights",
        label: "min_attr_den_ratio",
        getter: (r) =>
          r.loss.minAttrDenRatio !== null ? String(r.loss.minAttrDenRatio) : "—",
      },
      {
        section: "Loss Weights",
        label: "attrs_per_step / min_level_n",
        getter: (r) =>
          r.loss.attrsPerStep !== null
            ? `${r.loss.attrsPerStep} / ${r.loss.minLevelN ?? "—"}`
            : "—",
      },
      {
        section: "Optimization",
        label: "grad_clip",
        getter: (r) => (r.config.gradClip !== null ? String(r.config.gradClip) : "—"),
      },
      {
        section: "Optimization",
        label: "lr / schedule",
        getter: (r) => `${fmtLr(r.config.lr)} (${r.config.lrSchedule ?? "—"})`,
      },
      {
        section: "Optimization",
        label: "epochs / sample_size / micro_chunk",
        getter: (r) =>
          `${r.config.epochs ?? "—"} / ${r.config.sampleSize ?? "—"} / ${r.config.microChunk ?? "—"}`,
      },
      {
        section: "Optimization",
        label: "LoRA rank / alpha",
        getter: (r) => `r=${r.config.loraRank ?? "—"} / α=${r.config.loraAlpha ?? "—"}`,
      },
      {
        section: "Optimization",
        label: "skip_stream_a_augmentation",
        getter: (r) =>
          r.config.skipStreamAAugmentation === null
            ? "false (legacy)"
            : String(r.config.skipStreamAAugmentation),
      },
      {
        section: "Data & Selection",
        label: "k_schedule",
        getter: (r) =>
          r.config.kSchedule ? `(${r.config.kSchedule.join(", ")})` : "—",
      },
      {
        section: "Data & Selection",
        label: "best_metric (mode)",
        getter: (r) =>
          r.config.bestMetric
            ? `${r.config.bestMetric} (${r.config.bestMode ?? "?"})`
            : "—",
      },
      {
        section: "Data & Selection",
        label: "train_datasets",
        getter: (r) => r.config.trainDatasets.join(", ") || "—",
      },
      {
        section: "Data & Selection",
        label: "batching / seed",
        getter: (r) => `${r.config.batching ?? "—"} / seed=${r.config.seed ?? "—"}`,
      },
    ];

    return specs.map((spec) => {
      const values = selectedRuns.map((r) => spec.getter(r));
      const unique = new Set(values);
      return {
        ...spec,
        values,
        differs: selectedRuns.length > 1 && unique.size > 1,
      };
    });
  }, [selectedRuns]);

  const visibleMetaRows = diffsOnly
    ? metadataSpecs.filter((row) => row.differs)
    : metadataSpecs;

  const modeLabel =
    mode === "matched"
      ? `Matched Step ${fmtStep(matchedStep)}`
      : mode === "best_r2"
        ? "Best HINTS7 R²_het checkpoint"
        : mode === "best_kl"
          ? "Best HINTS7 dist_kl checkpoint"
          : "Latest / Final validation step";

  return (
    <section
      id="section-comparison"
      className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-3">
        <div className="flex items-center gap-1 rounded-lg bg-[var(--bg-subtle)] p-1">
          <button
            type="button"
            onClick={() => setActiveTab("metrics")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-semibold transition ${
              activeTab === "metrics"
                ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Table2 className="h-3.5 w-3.5" />
            Metric-by-Metric Comparison
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("metadata")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-semibold transition ${
              activeTab === "metadata"
                ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Metadata &amp; Loss Weights
            {metadataSpecs.filter((r) => r.differs).length > 0 && (
              <span className="rounded bg-amber-500/15 px-1.5 py-0.2 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                {metadataSpecs.filter((r) => r.differs).length} diffs
              </span>
            )}
          </button>
        </div>

        <div className="flex items-center gap-3 text-xs text-[var(--ink-muted)]">
          {activeTab === "metrics" ? (
            <span>
              Aligned at <strong className="text-[var(--ink-primary)]">{modeLabel}</strong>
              {baselineRun ? (
                <>
                  {" "}
                  · Δ vs.{" "}
                  <strong className="text-[var(--ink-primary)]">
                    {baselineRun.shortLabel}
                  </strong>
                </>
              ) : null}
            </span>
          ) : (
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-[var(--ink-secondary)]">
              <input
                type="checkbox"
                checked={diffsOnly}
                onChange={(e) => setDiffsOnly(e.target.checked)}
                className="h-3.5 w-3.5 accent-blue-600"
              />
              Show differing hyperparameters only
            </label>
          )}
        </div>
      </div>

      {activeTab === "metrics" ? (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              {table.getHeaderGroups().map((hg) => (
                <tr
                  key={hg.id}
                  className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60"
                >
                  {hg.headers.map((header) => (
                    <th
                      key={header.id}
                      onClick={header.column.getToggleSortingHandler()}
                      className="cursor-pointer select-none whitespace-nowrap px-3 py-2 text-[11px] font-semibold text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    >
                      <span className="inline-flex items-center gap-1">
                        {flexRender(header.column.columnDef.header, header.getContext())}
                        <ArrowUpDown className="h-2.5 w-2.5 opacity-45" />
                      </span>
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody>
              {table.getRowModel().rows.map((row) => (
                <tr
                  key={row.id}
                  className={`border-b border-[var(--border-hairline)]/60 last:border-b-0 hover:bg-[var(--bg-subtle)]/40 ${
                    row.original.isBaseline ? "bg-zinc-500/[0.04]" : ""
                  }`}
                >
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id} className="whitespace-nowrap px-3 py-2">
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)]/70 px-4 py-2 text-[11px] text-[var(--ink-muted)]">
            <span>
              * Clip % marked with asterisk is derived from{" "}
              <code className="font-mono">grad_norm &gt; grad_clip</code> for historical runs
              predating <code className="font-mono">was_clipped</code>. Shift amplitude{" "}
              <code className="font-mono">a = slope_s / corr_rho</code>.
            </span>
            <span>WVS7 R² reads from sibling het_eval/diag_summary.json after eval completes.</span>
          </div>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60">
                <th className="sticky left-0 z-10 bg-[var(--bg-subtle)] px-3 py-2 text-[11px] font-semibold text-[var(--ink-secondary)]">
                  Parameter
                </th>
                {selectedRuns.map((r) => (
                  <th
                    key={r.id}
                    className="whitespace-nowrap px-3 py-2 text-[11px] font-semibold text-[var(--ink-primary)]"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{
                          backgroundColor: colorForSlot(colorSlots[r.id] ?? 0, dark),
                        }}
                      />
                      {r.shortLabel}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visibleMetaRows.length === 0 ? (
                <tr>
                  <td
                    colSpan={selectedRuns.length + 1}
                    className="px-4 py-6 text-center text-xs text-[var(--ink-muted)]"
                  >
                    All selected runs share identical hyperparameters.
                  </td>
                </tr>
              ) : (
                visibleMetaRows.map((row) => (
                  <tr
                    key={row.label}
                    className={`border-b border-[var(--border-hairline)]/60 last:border-b-0 ${
                      row.differs ? "bg-amber-500/[0.06]" : ""
                    }`}
                  >
                    <td
                      className={`sticky left-0 z-10 whitespace-nowrap px-3 py-1.5 font-medium ${
                        row.differs
                          ? "border-l-2 border-l-amber-500 bg-amber-50/90 text-[var(--ink-primary)] dark:bg-[#231f16]"
                          : "bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                      }`}
                    >
                      <span className="mr-2 text-[10px] uppercase tracking-wide text-[var(--ink-muted)]">
                        {row.section === "Loss Weights"
                          ? "LOSS"
                          : row.section === "Optimization"
                            ? "OPT"
                            : "DATA"}
                      </span>
                      {row.label}
                    </td>
                    {row.values.map((val, idx) => (
                      <td
                        key={`${row.label}-${idx}`}
                        className={`whitespace-nowrap px-3 py-1.5 font-mono text-[11.5px] tabular-nums ${
                          row.differs
                            ? "font-semibold text-[var(--ink-primary)]"
                            : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
