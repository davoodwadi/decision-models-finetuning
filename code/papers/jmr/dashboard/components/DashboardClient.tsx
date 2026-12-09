"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  CloudDownload,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  RefreshCw,
  Sun,
  X,
} from "lucide-react";

import { ComparisonTables } from "@/components/ComparisonTables";
import { PerPersonaCharts } from "@/components/PerPersonaCharts";
import { RunSidebar } from "@/components/RunSidebar";
import { TrainingCharts } from "@/components/TrainingCharts";
import { ValidationCharts } from "@/components/ValidationCharts";
import {
  deltaPolarity,
  fmtEta,
  fmtNum,
  fmtPct,
  fmtSigned,
  fmtStep,
  pickPointForMode,
} from "@/lib/format";
import { MAX_COMPARE_RUNS } from "@/lib/palette";
import {
  decodeLegacyPrefs,
  defaultSelection,
  encodePrefsCookie,
  LEGACY_PREFS_STORAGE_KEY,
  PREFS_COOKIE,
  PREFS_COOKIE_MAX_AGE_SEC,
  type DashboardPrefs,
} from "@/lib/prefs";
import type {
  ComparisonMode,
  RunCatalogEntry,
  RunsCatalogResponse,
  RunPersonaPayload,
  RunSeriesPayload,
  RunsPersonaResponse,
  RunsSeriesResponse,
} from "@/lib/types";

/** In-page jump targets for the sticky section bar (ids are set by each section component). */
const SECTION_LINKS = [
  { id: "section-comparison", label: "Comparison" },
  { id: "section-validation", label: "Validation" },
  { id: "section-training", label: "Training" },
  { id: "section-personas", label: "Per-persona" },
] as const;

function personasUrl(ids: string[]): string {
  return `/api/runs/personas?ids=${encodeURIComponent(ids.join(","))}`;
}

interface DashboardClientProps {
  initialCatalog: RunsCatalogResponse;
  /** Saved (cookie) or default preferences, resolved on the server so the first render already uses them. */
  initialPrefs: DashboardPrefs;
  hasSavedPrefs: boolean;
}

export function DashboardClient({ initialCatalog, initialPrefs, hasSavedPrefs }: DashboardClientProps) {
  const [catalog, setCatalog] = useState<RunsCatalogResponse>(initialCatalog);
  const [selectedIds, setSelectedIds] = useState<string[]>(initialPrefs.selectedIds);
  const [colorSlots, setColorSlots] = useState<Record<string, number>>(initialPrefs.colorSlots);
  const nextSlotRef = useRef(initialPrefs.selectedIds.length);
  const [baselineId, setBaselineId] = useState<string | null>(initialPrefs.baselineId);
  const [mode, setMode] = useState<ComparisonMode>(initialPrefs.mode);
  const [manualMatchedStep, setManualMatchedStep] = useState<number | null>(null);
  const [smoothWindow, setSmoothWindow] = useState<number>(initialPrefs.smoothWindow);
  const [includeStep0, setIncludeStep0] = useState<boolean>(initialPrefs.includeStep0);
  const [showCeiling, setShowCeiling] = useState<boolean>(initialPrefs.showCeiling);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);
  const [autoPoll, setAutoPoll] = useState<boolean>(true);
  const [dark, setDark] = useState<boolean>(initialPrefs.dark);
  const [seriesMap, setSeriesMap] = useState<Record<string, RunSeriesPayload>>({});
  const [personaMap, setPersonaMap] = useState<Record<string, RunPersonaPayload>>({});
  const [loadingSeries, setLoadingSeries] = useState<boolean>(false);
  const [pulling, setPulling] = useState<boolean>(false);
  const [pullNotice, setPullNotice] = useState<{ ok: boolean; message: string } | null>(null);
  const pullTimerRef = useRef<number | null>(null);

  // One-time migration: a selection saved by the old localStorage-based version is moved into the prefs cookie
  useEffect(() => {
    if (hasSavedPrefs) return;
    let legacyRaw: string | null = null;
    try {
      legacyRaw = window.localStorage.getItem(LEGACY_PREFS_STORAGE_KEY);
      window.localStorage.removeItem(LEGACY_PREFS_STORAGE_KEY);
    } catch {
      // localStorage unavailable (privacy mode): nothing to migrate
    }
    const legacy = decodeLegacyPrefs(legacyRaw, initialCatalog.runs);
    if (legacy === null) return;
    setSelectedIds(legacy.selectedIds);
    setColorSlots(legacy.colorSlots);
    nextSlotRef.current = legacy.selectedIds.length;
    setBaselineId(legacy.baselineId);
    setMode(legacy.mode);
    setSmoothWindow(legacy.smoothWindow);
    setIncludeStep0(legacy.includeStep0);
    setShowCeiling(legacy.showCeiling);
    setDark(legacy.dark);
    // Runs once on mount against the server-supplied catalog
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Persist selections & view settings in a cookie the server reads on the next reload
  useEffect(() => {
    const value = encodePrefsCookie({
      selectedIds,
      colorSlots,
      baselineId,
      mode,
      smoothWindow,
      includeStep0,
      showCeiling,
      dark,
    });
    document.cookie = `${PREFS_COOKIE}=${value}; Path=/; Max-Age=${PREFS_COOKIE_MAX_AGE_SEC}; SameSite=Lax`;
  }, [selectedIds, colorSlots, baselineId, mode, smoothWindow, includeStep0, showCeiling, dark]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  const selectedRuns = useMemo(() => {
    const byId = new Map(catalog.runs.map((r) => [r.id, r]));
    return selectedIds
      .map((id) => byId.get(id))
      .filter((r): r is RunCatalogEntry => r !== undefined);
  }, [catalog.runs, selectedIds]);

  const baselineRun = useMemo(
    () => catalog.runs.find((r) => r.id === baselineId) ?? null,
    [catalog.runs, baselineId],
  );

  const liveRuns = useMemo(
    () => selectedRuns.filter((r) => r.status === "running"),
    [selectedRuns],
  );
  const primaryLiveRun = liveRuns[0] ?? null;

  // All non-zero validation steps available across selected runs for the matched-step picker
  const availableMatchSteps = useMemo(() => {
    const stepSet = new Set<number>();
    for (const r of selectedRuns) {
      for (const s of r.valSteps) {
        if (s > 0) stepSet.add(s);
      }
    }
    return Array.from(stepSet).sort((a, b) => a - b);
  }, [selectedRuns]);

  const effectiveMatchedStep = useMemo(() => {
    if (manualMatchedStep !== null && availableMatchSteps.includes(manualMatchedStep)) {
      return manualMatchedStep;
    }
    if (primaryLiveRun) {
      const liveSteps = primaryLiveRun.valSteps.filter((s) => s > 0);
      if (liveSteps.length > 0) return liveSteps[liveSteps.length - 1];
    }
    return availableMatchSteps.length > 0
      ? availableMatchSteps[availableMatchSteps.length - 1]
      : null;
  }, [manualMatchedStep, availableMatchSteps, primaryLiveRun]);

  // Fetch series whenever selectedIds or smoothWindow changes
  const fetchIds = useMemo(() => {
    const set = new Set(selectedIds);
    if (baselineId) set.add(baselineId);
    return Array.from(set);
  }, [selectedIds, baselineId]);

  const fetchAll = useCallback(
    async (silent = false) => {
      if (!silent) setLoadingSeries(true);
      try {
        const [catRes, serRes, perRes] = await Promise.all([
          fetch("/api/runs", { cache: "no-store" }),
          fetchIds.length > 0
            ? fetch(
                `/api/runs/series?ids=${encodeURIComponent(fetchIds.join(","))}&smooth=${smoothWindow}`,
                { cache: "no-store" },
              )
            : Promise.resolve(null),
          fetchIds.length > 0
            ? fetch(personasUrl(fetchIds), { cache: "no-store" })
            : Promise.resolve(null),
        ]);

        if (catRes.ok) {
          const catJson = (await catRes.json()) as RunsCatalogResponse;
          setCatalog(catJson);
        }
        if (serRes && serRes.ok) {
          const serJson = (await serRes.json()) as RunsSeriesResponse;
          setSeriesMap(serJson.series);
        }
        if (perRes && perRes.ok) {
          const perJson = (await perRes.json()) as RunsPersonaResponse;
          setPersonaMap(perJson.series);
        }
      } finally {
        if (!silent) setLoadingSeries(false);
      }
    },
    [fetchIds, smoothWindow],
  );

  // Initial + dependency-driven series fetch
  useEffect(() => {
    let cancelled = false;
    if (fetchIds.length === 0) {
      setSeriesMap({});
      setPersonaMap({});
      return;
    }
    setLoadingSeries(true);
    fetch(
      `/api/runs/series?ids=${encodeURIComponent(fetchIds.join(","))}&smooth=${smoothWindow}`,
      { cache: "no-store" },
    )
      .then((res) => (res.ok ? res.json() : null))
      .then((json: RunsSeriesResponse | null) => {
        if (!cancelled && json) {
          setSeriesMap(json.series);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingSeries(false);
      });
    return () => {
      cancelled = true;
    };
  }, [fetchIds, smoothWindow]);

  // Per-persona payloads depend only on the run set (not the smoothing window)
  useEffect(() => {
    if (fetchIds.length === 0) return;
    let cancelled = false;
    fetch(personasUrl(fetchIds), { cache: "no-store" })
      .then((res) => (res.ok ? res.json() : null))
      .then((json: RunsPersonaResponse | null) => {
        if (!cancelled && json) setPersonaMap(json.series);
      });
    return () => {
      cancelled = true;
    };
  }, [fetchIds]);

  // 10-second live polling while any run is actively running
  const anyRunning = catalog.runs.some((r) => r.status === "running");
  useEffect(() => {
    if (!autoPoll || !anyRunning) return;
    const timer = window.setInterval(() => {
      void fetchAll(true);
    }, 10_000);
    return () => window.clearInterval(timer);
  }, [autoPoll, anyRunning, fetchAll]);

  useEffect(() => {
    return () => {
      if (pullTimerRef.current !== null) {
        window.clearTimeout(pullTimerRef.current);
      }
    };
  }, []);

  const handlePullNarval = useCallback(async () => {
    if (pulling) return;
    if (pullTimerRef.current !== null) {
      window.clearTimeout(pullTimerRef.current);
      pullTimerRef.current = null;
    }
    setPulling(true);
    setPullNotice(null);
    try {
      const res = await fetch("/api/pull", { method: "POST", cache: "no-store" });
      const data = (await res.json()) as {
        ok?: boolean;
        filesUpdated?: number;
        elapsedMs?: number;
        error?: string;
      };
      if (!res.ok || !data.ok) {
        setPullNotice({
          ok: false,
          message: data.error ?? `Narval pull failed (HTTP ${res.status})`,
        });
        return;
      }
      await fetchAll(false);
      const count = data.filesUpdated ?? 0;
      const secs = ((data.elapsedMs ?? 0) / 1000).toFixed(1);
      const message =
        count > 0
          ? `Pulled from Narval · ${count} file${count === 1 ? "" : "s"} updated (${secs}s)`
          : `Narval up to date (${secs}s)`;
      setPullNotice({ ok: true, message });
      pullTimerRef.current = window.setTimeout(() => {
        setPullNotice(null);
        pullTimerRef.current = null;
      }, 8_000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Network error while pulling from Narval";
      setPullNotice({ ok: false, message: msg });
    } finally {
      setPulling(false);
    }
  }, [pulling, fetchAll]);

  const handleToggleRun = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) {
        return prev.filter((x) => x !== id);
      }
      if (prev.length >= MAX_COMPARE_RUNS) return prev;
      setColorSlots((slots) => {
        if (slots[id] !== undefined) return slots;
        const used = new Set(prev.map((x) => slots[x]));
        let chosen = -1;
        for (let i = 0; i < MAX_COMPARE_RUNS; i += 1) {
          if (!used.has(i)) {
            chosen = i;
            break;
          }
        }
        if (chosen === -1) {
          chosen = nextSlotRef.current;
          nextSlotRef.current += 1;
        }
        return { ...slots, [id]: chosen };
      });
      return [...prev, id];
    });
  };

  const handleApplyPreset = (
    preset: "active_ablation" | "k_ablation_r2" | "k1234_ce_r2" | "clear",
  ) => {
    if (preset === "clear") {
      setSelectedIds([]);
      return;
    }
    let nextIds: string[] = [];
    let nextBase: string | null = baselineId;
    if (preset === "active_ablation") {
      const def = defaultSelection(catalog.runs);
      nextIds = def.ids;
      nextBase = def.baselineId;
    } else if (preset === "k_ablation_r2") {
      const kRuns = catalog.runs
        .filter((r) => r.group === "k-ablation" && r.regime === "r2")
        .sort((a, b) => a.notebook.localeCompare(b.notebook));
      nextIds = kRuns.map((r) => r.id).slice(0, MAX_COMPARE_RUNS);
      nextBase =
        kRuns.find((r) => r.notebook === "04-k1234-ce-vs-r2")?.id ?? nextIds[0] ?? null;
    } else if (preset === "k1234_ce_r2") {
      const k4 = catalog.runs.filter((r) => r.notebook === "04-k1234-ce-vs-r2");
      nextIds = k4.map((r) => r.id);
      nextBase = k4.find((r) => r.regime === "r2")?.id ?? nextIds[0] ?? null;
    }
    const nextSlots: Record<string, number> = {};
    nextIds.forEach((id, idx) => {
      nextSlots[id] = idx;
    });
    nextSlotRef.current = nextIds.length;
    setColorSlots(nextSlots);
    setSelectedIds(nextIds);
    setBaselineId(nextBase);
  };

  // Hero KPI focus run: active live run if present, else first non-baseline selected run
  const focusRun =
    primaryLiveRun ??
    selectedRuns.find((r) => r.id !== baselineId) ??
    selectedRuns[0] ??
    null;

  const focusPoint = focusRun
    ? pickPointForMode(focusRun, seriesMap[focusRun.id], mode, effectiveMatchedStep)
    : null;
  const basePoint = baselineRun
    ? pickPointForMode(baselineRun, seriesMap[baselineRun.id], mode, effectiveMatchedStep)
    : null;

  const etaStr = primaryLiveRun
    ? fmtEta(
        primaryLiveRun.estimatedTotalSteps !== null
          ? primaryLiveRun.estimatedTotalSteps - primaryLiveRun.lastStep
          : null,
        primaryLiveRun.telemetrySummary.medianStepMs,
      )
    : null;

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      {/* Sticky Top Control Bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 backdrop-blur-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              title={sidebarOpen ? "Collapse sidebar" : "Open sidebar"}
              className="rounded-lg border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
            >
              {sidebarOpen ? (
                <PanelLeftClose className="h-4 w-4" />
              ) : (
                <PanelLeftOpen className="h-4 w-4" />
              )}
            </button>

            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-tight text-[var(--ink-primary)]">
                  JMR Regime Workbench
                </h1>
                {primaryLiveRun ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
                    {primaryLiveRun.regime} · step {fmtStep(primaryLiveRun.lastStep)}
                    {primaryLiveRun.estimatedTotalSteps
                      ? ` / ~${fmtStep(primaryLiveRun.estimatedTotalSteps)}`
                      : ""}
                    {etaStr ? ` · ETA ${etaStr}` : ""}
                  </span>
                ) : (
                  <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-muted)]">
                    {catalog.runs.length} runs discovered
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Global Controls */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {/* Baseline selector */}
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-1">
              <span className="text-[11px] font-medium text-[var(--ink-muted)]">Baseline</span>
              <select
                value={baselineId ?? ""}
                onChange={(e) => setBaselineId(e.target.value || null)}
                className="max-w-[190px] bg-transparent font-medium text-[var(--ink-primary)] focus:outline-none"
              >
                <option value="">None</option>
                {catalog.runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.shortLabel}
                  </option>
                ))}
              </select>
            </label>

            {/* Alignment Mode */}
            <div className="flex items-center gap-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
              {(
                [
                  { id: "matched", label: "Matched Step" },
                  { id: "best_r2", label: "Best R²" },
                  { id: "best_kl", label: "Best KL" },
                  { id: "latest", label: "Latest" },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMode(m.id)}
                  className={`rounded-md px-2 py-1 text-[11px] font-semibold transition ${
                    mode === m.id
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {mode === "matched" && availableMatchSteps.length > 0 && (
              <select
                aria-label="Matched step"
                value={effectiveMatchedStep ?? ""}
                onChange={(e) => setManualMatchedStep(Number(e.target.value))}
                className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-1 font-mono text-xs tabular-nums text-[var(--ink-primary)] focus:outline-none"
              >
                {availableMatchSteps.map((s) => (
                  <option key={s} value={s}>
                    step {s.toLocaleString()}
                  </option>
                ))}
              </select>
            )}

            {/* Step 0 & Ceiling toggles */}
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)]">
              <input
                type="checkbox"
                checked={includeStep0}
                onChange={(e) => setIncludeStep0(e.target.checked)}
                className="h-3 w-3 accent-blue-600"
              />
              Step 0
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)]">
              <input
                type="checkbox"
                checked={showCeiling}
                onChange={(e) => setShowCeiling(e.target.checked)}
                className="h-3 w-3 accent-emerald-600"
              />
              Human ceiling
            </label>

            {/* Live Poll & Refresh */}
            {anyRunning && (
              <button
                type="button"
                onClick={() => setAutoPoll((v) => !v)}
                title={autoPoll ? "Pause 10s live polling" : "Resume 10s live polling"}
                className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium ${
                  autoPoll
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                    : "border-[var(--border-hairline)] text-[var(--ink-muted)]"
                }`}
              >
                {autoPoll ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                10s
              </button>
            )}
            <button
              type="button"
              onClick={() => void handlePullNarval()}
              disabled={pulling}
              title="Pull latest Narval het-r2-ablation logs & evals (no checkpoints)"
              className="inline-flex items-center gap-1.5 rounded-lg border border-blue-500/30 bg-blue-500/10 px-2.5 py-1 text-[11px] font-semibold text-blue-700 transition hover:bg-blue-500/15 disabled:cursor-wait disabled:opacity-60 dark:text-blue-300"
            >
              <CloudDownload className={`h-3.5 w-3.5 ${pulling ? "animate-bounce" : ""}`} />
              {pulling ? "Pulling..." : "Pull Narval"}
            </button>
            <button
              type="button"
              onClick={() => void fetchAll(false)}
              title="Refresh runs now"
              className="rounded-lg border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingSeries ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              onClick={() => setDark((v) => !v)}
              title="Toggle light/dark theme"
              className="rounded-lg border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
            >
              {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>
        {pullNotice && (
          <div
            role="status"
            className={`flex items-center justify-between gap-2 border-t px-4 py-1.5 text-xs ${
              pullNotice.ok
                ? "border-emerald-500/20 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200"
                : "border-rose-500/20 bg-rose-500/10 text-rose-800 dark:text-rose-200"
            }`}
          >
            <span className="inline-flex items-center gap-1.5 font-medium">
              {pullNotice.ok ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              ) : (
                <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              )}
              {pullNotice.message}
            </span>
            <button
              type="button"
              onClick={() => setPullNotice(null)}
              aria-label="Dismiss pull status"
              className="rounded p-0.5 opacity-70 hover:opacity-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </header>

      {/* Main Body: Left Rail + Scrollable Workspace */}
      <div className="flex flex-1">
        {sidebarOpen && (
          <div className="sticky top-[53px] h-[calc(100vh-53px)] w-[290px] shrink-0">
            <RunSidebar
              runs={catalog.runs}
              selectedIds={selectedIds}
              colorSlots={colorSlots}
              baselineId={baselineId}
              dark={dark}
              onToggleRun={handleToggleRun}
              onApplyPreset={handleApplyPreset}
            />
          </div>
        )}

        <main className="min-w-0 flex-1 space-y-6 p-5">
          {selectedRuns.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[var(--border-hairline)] bg-[var(--bg-surface)] py-20 text-center">
              <Activity className="mb-3 h-8 w-8 text-[var(--ink-muted)]" />
              <p className="text-sm font-semibold text-[var(--ink-primary)]">
                Select one or more regimes from the sidebar to compare
              </p>
              <p className="mt-1 text-xs text-[var(--ink-muted)]">
                Use the &ldquo;Active + 04-k1234&rdquo; preset to immediately compare Priority 1
                against the archived winning anchor.
              </p>
            </div>
          ) : (
            <>
              {/* Floating section-jump pill (stays visible regardless of header height) */}
              <nav
                aria-label="Dashboard sections"
                className="fixed bottom-4 right-5 z-30"
              >
                <div className="flex items-center gap-0.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)]/90 p-0.5 shadow-[0_2px_8px_rgba(0,0,0,0.12)] backdrop-blur-sm">
                  {SECTION_LINKS.map((link) => (
                    <a
                      key={link.id}
                      href={`#${link.id}`}
                      onClick={(e) => {
                        e.preventDefault();
                        document
                          .getElementById(link.id)
                          ?.scrollIntoView({ behavior: "smooth", block: "start" });
                      }}
                      className="rounded-full px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
                    >
                      {link.label}
                    </a>
                  ))}
                </div>
              </nav>

              {/* Hero KPI Strip for Focus Run vs. Pinned Baseline */}
              {focusRun && (
                <div className="grid grid-cols-[repeat(auto-fit,minmax(185px,1fr))] gap-3">
                  {(
                    [
                      {
                        label: "HINTS 7 R²_het",
                        value: fmtSigned(focusPoint?.validators.hints7_val20?.R2_het_avg, 4),
                        delta:
                          baselineRun &&
                          baselineRun.id !== focusRun.id &&
                          focusPoint?.validators.hints7_val20?.R2_het_avg != null &&
                          basePoint?.validators.hints7_val20?.R2_het_avg != null
                            ? focusPoint.validators.hints7_val20.R2_het_avg -
                              basePoint.validators.hints7_val20.R2_het_avg
                            : null,
                        better: "higher" as const,
                        sub: `${focusRun.regime} @step ${fmtStep(focusPoint?.step)}`,
                      },
                      {
                        label: "HINTS 7 dist_kl",
                        value: fmtNum(focusPoint?.validators.hints7_val20?.dist_kl, 4),
                        delta:
                          baselineRun &&
                          baselineRun.id !== focusRun.id &&
                          focusPoint?.validators.hints7_val20?.dist_kl != null &&
                          basePoint?.validators.hints7_val20?.dist_kl != null
                            ? focusPoint.validators.hints7_val20.dist_kl -
                              basePoint.validators.hints7_val20.dist_kl
                            : null,
                        better: "lower" as const,
                        sub: "in-survey calibration (nats)",
                      },
                      {
                        label: "SHED 2025 R²_het",
                        value: fmtSigned(focusPoint?.validators.shed2025?.R2_het_avg, 4),
                        delta:
                          baselineRun &&
                          baselineRun.id !== focusRun.id &&
                          focusPoint?.validators.shed2025?.R2_het_avg != null &&
                          basePoint?.validators.shed2025?.R2_het_avg != null
                            ? focusPoint.validators.shed2025.R2_het_avg -
                              basePoint.validators.shed2025.R2_het_avg
                            : null,
                        better: "higher" as const,
                        sub: "zero-shot transfer",
                      },
                      {
                        label: "SHED 2025 dist_kl",
                        value: fmtNum(focusPoint?.validators.shed2025?.dist_kl, 4),
                        delta:
                          baselineRun &&
                          baselineRun.id !== focusRun.id &&
                          focusPoint?.validators.shed2025?.dist_kl != null &&
                          basePoint?.validators.shed2025?.dist_kl != null
                            ? focusPoint.validators.shed2025.dist_kl -
                              basePoint.validators.shed2025.dist_kl
                            : null,
                        better: "lower" as const,
                        sub: "zero-shot calibration (nats)",
                      },
                      {
                        label: "Clip Rate / Stream A",
                        value: `${fmtPct(focusRun.telemetrySummary.clipRatePct, 1)} · ${
                          focusRun.telemetrySummary.medianStreamAShare !== null
                            ? `${Math.round(focusRun.telemetrySummary.medianStreamAShare * 100)}% A`
                            : `‖g‖=${fmtNum(focusRun.telemetrySummary.medianGradNorm, 1)}`
                        }`,
                        delta: null,
                        better: "lower" as const,
                        sub: `grad_clip=${focusRun.config.gradClip ?? "—"} · ${fmtNum(focusRun.telemetrySummary.medianStepMs, 0)} ms/step`,
                      },
                    ] as const
                  ).map((kpi) => {
                    const pol = deltaPolarity(kpi.delta, kpi.better);
                    const deltaCls =
                      pol === "good"
                        ? "text-emerald-700 dark:text-emerald-300"
                        : pol === "bad"
                          ? "text-rose-700 dark:text-rose-300"
                          : "text-[var(--ink-muted)]";
                    return (
                      <div
                        key={kpi.label}
                        className="min-w-0 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3.5 py-3 shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
                      >
                        <div className="truncate text-[11px] font-medium text-[var(--ink-muted)]">
                          {kpi.label}
                        </div>
                        <div className="mt-1 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                          <span className="font-mono text-base font-bold tracking-tight tabular-nums text-[var(--ink-primary)]">
                            {kpi.value}
                          </span>
                          {kpi.delta !== null && (
                            <span
                              className={`font-mono text-xs font-semibold tabular-nums ${deltaCls}`}
                            >
                              {fmtSigned(kpi.delta, 4)}
                            </span>
                          )}
                        </div>
                        <div className="mt-0.5 truncate text-[11px] text-[var(--ink-muted)]">
                          {kpi.sub}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Side-by-Side Comparison & Hyperparameter Tables */}
              <ComparisonTables
                selectedRuns={selectedRuns}
                seriesMap={seriesMap}
                colorSlots={colorSlots}
                baselineRun={baselineRun}
                mode={mode}
                matchedStep={effectiveMatchedStep}
                dark={dark}
              />

              {/* Validation Curves + Pareto Frontier + Heterogeneity Decomposition */}
              <ValidationCharts
                selectedRuns={selectedRuns}
                seriesMap={seriesMap}
                colorSlots={colorSlots}
                baselineRun={baselineRun}
                ceilings={catalog.ceilings}
                mode={mode}
                matchedStep={effectiveMatchedStep}
                includeStep0={includeStep0}
                showCeiling={showCeiling}
                dark={dark}
              />

              {/* Training Losses & Gradient Telemetry */}
              <TrainingCharts
                selectedRuns={selectedRuns}
                seriesMap={seriesMap}
                colorSlots={colorSlots}
                smoothWindow={smoothWindow}
                onSmoothChange={setSmoothWindow}
                dark={dark}
              />

              {/* Per-attribute (persona) het_eval heatmaps + live segment breakdown */}
              <PerPersonaCharts
                selectedRuns={selectedRuns}
                seriesMap={seriesMap}
                personaMap={personaMap}
                colorSlots={colorSlots}
                baselineRun={baselineRun}
                mode={mode}
                matchedStep={effectiveMatchedStep}
                dark={dark}
              />
            </>
          )}
        </main>
      </div>
    </div>
  );
}
