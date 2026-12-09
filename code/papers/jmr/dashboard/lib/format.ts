import type {
  ComparisonMode,
  LossMeta,
  RunCatalogEntry,
  RunSeriesPayload,
  ValPoint,
} from "./types";

export function fmtNum(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return val.toFixed(digits);
}

export function fmtSigned(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(digits)}`;
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${val.toFixed(digits)}%`;
}

export function fmtStep(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return Math.round(val).toLocaleString("en-US");
}

export function fmtLr(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return val.toExponential(1);
}

export function fmtEta(remainingSteps: number | null, medianStepMs: number | null): string | null {
  if (
    remainingSteps === null ||
    medianStepMs === null ||
    remainingSteps <= 0 ||
    medianStepMs <= 0
  ) {
    return null;
  }
  const sec = (remainingSteps * medianStepMs) / 1000;
  if (sec < 60) return `${Math.round(sec)}s`;
  const mins = Math.round(sec / 60);
  if (mins < 60) return `${mins}m`;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return `${h}h ${m}m`;
}

export function fmtLossPill(loss: LossMeta): string {
  if (loss.kind === "het_r2") {
    const parts: string[] = [];
    if (loss.wCe !== null) parts.push(`ce=${loss.wCe}`);
    if (loss.wR2 !== null) parts.push(`r2=${loss.wR2}`);
    if (loss.wMarginalCe !== null && loss.wMarginalCe > 0) parts.push(`mce=${loss.wMarginalCe}`);
    if (loss.denMode) parts.push(loss.denMode);
    parts.push(loss.normalizeR2ByRmsShift ? "rms" : "raw");
    return parts.join(" · ");
  }
  if (loss.kind === "contrast") {
    return `ce=${loss.wCe ?? 1} · con=${loss.wContrast ?? 0}${loss.contrastScope ? ` (${loss.contrastScope})` : ""}`;
  }
  return `ce=${loss.wCe ?? 1}`;
}

export function pickPointForMode(
  run: RunCatalogEntry,
  series: RunSeriesPayload | undefined,
  mode: ComparisonMode,
  matchedStep: number | null,
): ValPoint | null {
  if (mode === "matched" && matchedStep !== null) {
    const pts = series?.valPoints ?? [];
    const exact = pts.find((p) => p.step === matchedStep);
    if (exact) return exact;
    // Fallback to nearest step <= matchedStep (excluding step 0 unless matchedStep === 0)
    let best: ValPoint | null = null;
    for (const p of pts) {
      if (p.step <= matchedStep && (matchedStep === 0 || p.step > 0)) {
        best = p;
      }
    }
    return best;
  }
  if (mode === "best_r2") return run.checkpoints.bestByR2 ?? run.checkpoints.latest;
  if (mode === "best_kl") return run.checkpoints.bestByKl ?? run.checkpoints.latest;
  return run.checkpoints.latest;
}

export function deltaPolarity(
  delta: number | null,
  better: "higher" | "lower",
  threshold = 0.0005,
): "good" | "bad" | "neutral" {
  if (delta === null || !Number.isFinite(delta) || Math.abs(delta) < threshold) {
    return "neutral";
  }
  if (better === "higher") return delta > 0 ? "good" : "bad";
  return delta < 0 ? "good" : "bad";
}
