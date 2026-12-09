"use client";

import { useMemo, useState } from "react";
import { Check, Search, Sparkles, X } from "lucide-react";

import { fmtLossPill, fmtNum, fmtSigned, fmtStep } from "@/lib/format";
import { analyzeGroupHyperparams, fullHyperparamText, HYPERPARAM_FIELDS } from "@/lib/hyperparams";
import { colorForSlot, MAX_COMPARE_RUNS } from "@/lib/palette";
import type { LossKind, RunCatalogEntry } from "@/lib/types";

interface RunSidebarProps {
  runs: RunCatalogEntry[];
  selectedIds: string[];
  colorSlots: Record<string, number>;
  baselineId: string | null;
  dark: boolean;
  onToggleRun: (id: string) => void;
  onApplyPreset: (preset: "active_ablation" | "k_ablation_r2" | "k1234_ce_r2" | "clear") => void;
}

const GROUP_ORDER = [
  "het-r2-ablation",
  "k-ablation",
  "05-diag-hints7-to-shed2025",
  "04-explore-contrast-weight-wvs7-issp2022",
  "03-explore-marginal-contrast-loss-issp2022",
  "train-issp",
];

const GROUP_LABELS: Record<string, string> = {
  "het-r2-ablation": "het_r2 Loss Ablation (Active)",
  "k-ablation": "k-Schedule Ablation (HINTS 7)",
  "05-diag-hints7-to-shed2025": "05 Diag HINTS 7 → SHED 2025",
  "04-explore-contrast-weight-wvs7-issp2022": "04 Contrast Weight (ISSP → WVS7)",
  "03-explore-marginal-contrast-loss-issp2022": "03 Marginal Contrast (ISSP)",
  "train-issp": "Base ISSP Training",
};

export function RunSidebar({
  runs,
  selectedIds,
  colorSlots,
  baselineId,
  dark,
  onToggleRun,
  onApplyPreset,
}: RunSidebarProps) {
  const [query, setQuery] = useState("");
  const [lossFilter, setLossFilter] = useState<"all" | LossKind>("all");

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = runs.filter((r) => {
      if (lossFilter !== "all" && r.loss.kind !== lossFilter) return false;
      if (!q) return true;
      const hyperparams = HYPERPARAM_FIELDS.map((f) => `${f.label}=${f.value(r) ?? ""}`).join(" ");
      const hay = `${r.shortLabel} ${r.group} ${r.notebook} ${r.regime} ${fmtLossPill(r.loss)} ${hyperparams}`.toLowerCase();
      return hay.includes(q);
    });

    const map = new Map<string, RunCatalogEntry[]>();
    for (const r of filtered) {
      const arr = map.get(r.group) ?? [];
      arr.push(r);
      map.set(r.group, arr);
    }

    const entries = Array.from(map.entries());
    entries.sort((a, b) => {
      const ia = GROUP_ORDER.indexOf(a[0]);
      const ib = GROUP_ORDER.indexOf(b[0]);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a[0].localeCompare(b[0]);
    });
    return entries;
  }, [runs, query, lossFilter]);

  // Which hyperparameters tell a group's runs apart, from every run of the group (not only the filtered ones),
  // so filtering does not change what a card shows
  const groupHyperparams = useMemo(() => {
    const byGroup = new Map<string, RunCatalogEntry[]>();
    for (const r of runs) {
      const arr = byGroup.get(r.group) ?? [];
      arr.push(r);
      byGroup.set(r.group, arr);
    }
    const result = new Map<string, ReturnType<typeof analyzeGroupHyperparams> & { multiNotebook: boolean }>();
    for (const [group, groupRuns] of byGroup) {
      const notebooks = new Set(groupRuns.map((r) => `${r.notebook}/${r.sweep ?? ""}`));
      result.set(group, { ...analyzeGroupHyperparams(groupRuns), multiNotebook: notebooks.size > 1 });
    }
    return result;
  }, [runs]);

  return (
    <aside className="flex h-full flex-col border-r border-[var(--border-hairline)] bg-[var(--bg-surface)]">
      <div className="border-b border-[var(--border-hairline)] p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
            Regimes ({selectedIds.length}/{MAX_COMPARE_RUNS})
          </span>
          {selectedIds.length > 0 && (
            <button
              type="button"
              onClick={() => onApplyPreset("clear")}
              className="text-[11px] font-medium text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            >
              Clear
            </button>
          )}
        </div>

        {/* Presets */}
        <div className="mb-2.5 flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => onApplyPreset("active_ablation")}
            className="inline-flex items-center gap-1 rounded-md border border-blue-500/30 bg-blue-500/10 px-2 py-1 text-[11px] font-medium text-blue-700 transition hover:bg-blue-500/15 dark:text-blue-300"
          >
            <Sparkles className="h-3 w-3" />
            Active + 04-k1234
          </button>
          <button
            type="button"
            onClick={() => onApplyPreset("k_ablation_r2")}
            className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:text-[var(--ink-primary)]"
          >
            k-ablation R²
          </button>
          <button
            type="button"
            onClick={() => onApplyPreset("k1234_ce_r2")}
            className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:text-[var(--ink-primary)]"
          >
            04-k1234 CE vs R²
          </button>
        </div>

        {/* Search */}
        <div className="relative mb-2">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter regime, notebook, w_r2=3, den=floored..."
            className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] py-1.5 pr-7 pl-8 text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:border-blue-500 focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="absolute top-1/2 right-2 -translate-y-1/2 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {/* Loss filter pills */}
        <div className="flex gap-1">
          {(["all", "het_r2", "contrast", "ce"] as const).map((k) => {
            const active = lossFilter === k;
            return (
              <button
                key={k}
                type="button"
                onClick={() => setLossFilter(k)}
                className={`flex-1 rounded-md px-1.5 py-1 text-[11px] font-medium transition ${
                  active
                    ? "bg-[var(--ink-primary)] text-[var(--bg-surface)]"
                    : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {k === "all" ? "All" : k}
              </button>
            );
          })}
        </div>
      </div>

      {/* Grouped run list */}
      <div className="flex-1 overflow-y-auto p-2.5">
        {grouped.length === 0 ? (
          <p className="px-2 py-6 text-center text-xs text-[var(--ink-muted)]">
            No runs match this filter.
          </p>
        ) : (
          <div className="space-y-4">
            {grouped.map(([group, groupRuns]) => {
              const hp = groupHyperparams.get(group);
              return (
              <div key={group}>
                <div className="mb-1.5 flex items-center justify-between px-1">
                  <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                    {GROUP_LABELS[group] ?? group}
                  </span>
                  <span className="tabular-nums text-[10px] text-[var(--ink-muted)]">
                    {groupRuns.length}
                  </span>
                </div>
                {hp && hp.shared.length > 0 && (
                  <details className="group/shared mb-1.5 px-1 text-[10px] text-[var(--ink-muted)]">
                    <summary className="cursor-pointer select-none hover:text-[var(--ink-primary)]">
                      Shared settings ({hp.shared.length})
                    </summary>
                    <div className="mt-1 flex flex-wrap gap-x-2 gap-y-0.5 font-mono leading-snug">
                      {hp.shared.map(({ field, value }) => (
                        <span key={field.key} className="whitespace-nowrap">
                          {field.label} <span className="text-[var(--ink-secondary)]">{value}</span>
                        </span>
                      ))}
                    </div>
                  </details>
                )}
                <div className="space-y-1">
                  {groupRuns.map((r) => {
                    const isSelected = selectedSet.has(r.id);
                    const slot = colorSlots[r.id];
                    const swatch =
                      isSelected && slot !== undefined
                        ? colorForSlot(slot, dark)
                        : undefined;
                    const disabled = !isSelected && selectedIds.length >= MAX_COMPARE_RUNS;
                    const isBase = baselineId === r.id;

                    const hintsBest =
                      r.checkpoints.bestByR2?.validators.hints7_val20 ??
                      r.checkpoints.latest?.validators.hints7_val20;

                    return (
                      <button
                        key={r.id}
                        type="button"
                        disabled={disabled}
                        onClick={() => onToggleRun(r.id)}
                        title={fullHyperparamText(r)}
                        className={`group flex w-full flex-col gap-1 rounded-lg border px-2.5 py-2 text-left transition ${
                          isSelected
                            ? "border-blue-500/40 bg-blue-500/[0.06] dark:bg-blue-500/[0.1]"
                            : "border-transparent bg-[var(--bg-canvas)]/70 hover:border-[var(--border-hairline)] hover:bg-[var(--bg-subtle)]/70"
                        } ${disabled ? "cursor-not-allowed opacity-45" : "cursor-pointer"}`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span
                              className="mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-[4px] border"
                              style={
                                swatch
                                  ? { backgroundColor: swatch, borderColor: swatch }
                                  : { borderColor: "var(--border-hairline)" }
                              }
                            >
                              {isSelected && <Check className="h-2.5 w-2.5 text-white" strokeWidth={3} />}
                            </span>
                            <span className="min-w-0">
                              <span className="block text-xs font-semibold break-all text-[var(--ink-primary)]">
                                {r.regime}
                              </span>
                              {hp?.multiNotebook && (
                                <span className="block truncate text-[10px] text-[var(--ink-muted)]">
                                  {r.notebook}
                                  {r.sweep ? ` / ${r.sweep}` : ""}
                                </span>
                              )}
                            </span>
                          </div>
                          <div className="flex shrink-0 items-center gap-1">
                            {isBase && (
                              <span className="rounded bg-zinc-800 px-1 py-0.5 text-[9px] font-semibold uppercase text-white dark:bg-zinc-200 dark:text-zinc-900">
                                Base
                              </span>
                            )}
                            {r.status === "running" ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
                                LIVE
                              </span>
                            ) : r.status === "interrupted" ? (
                              <span className="rounded-full bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300">
                                stopped
                              </span>
                            ) : null}
                          </div>
                        </div>

                        {hp && hp.varying.length > 0 && (
                          <div className="flex flex-wrap gap-1 pl-5.5">
                            {/* A setting unset on this run does not apply to it (e.g. w_con on a het_r2 run): no chip */}
                            {hp.varying.filter((field) => field.value(r) !== null).map((field) => (
                              <span
                                key={field.key}
                                className="inline-flex items-baseline gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1 py-px font-mono text-[10px] leading-tight"
                              >
                                <span className="text-[var(--ink-muted)]">{field.label}</span>
                                <span className="font-semibold text-[var(--ink-primary)]">{field.value(r)}</span>
                              </span>
                            ))}
                          </div>
                        )}

                          <div className="flex items-center gap-2.5 pl-5.5 font-mono text-[10.5px] tabular-nums text-[var(--ink-secondary)]">
                            {hintsBest && (
                            <>
                            <span>
                              R²{" "}
                              <strong className="font-semibold text-[var(--ink-primary)]">
                                {fmtSigned(hintsBest.R2_het_avg, 3)}
                              </strong>
                            </span>
                            <span>
                              KL{" "}
                              <strong className="font-semibold text-[var(--ink-primary)]">
                                {fmtNum(hintsBest.dist_kl, 3)}
                              </strong>
                            </span>
                            </>
                            )}
                            <span className="ml-auto text-[10px] text-[var(--ink-muted)]">
                              {fmtStep(r.lastStep)}
                              {r.totalSteps
                                ? `/${fmtStep(r.totalSteps)}`
                                : r.estimatedTotalSteps
                                  ? `/~${fmtStep(r.estimatedTotalSteps)}`
                                  : ""}
                            </span>
                          </div>
                      </button>
                    );
                  })}
                </div>
              </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
}
