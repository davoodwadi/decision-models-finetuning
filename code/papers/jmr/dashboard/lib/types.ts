export type RunStatus = "running" | "finished" | "interrupted";

export type LossKind = "het_r2" | "contrast" | "ce";

export type ComparisonMode = "matched" | "best_r2" | "best_kl" | "latest";

export interface LossMeta {
  kind: LossKind;
  wCe: number | null;
  wR2: number | null;
  wMarginalCe: number | null;
  wContrast: number | null;
  contrastScope: string | null;
  denMode: string | null;
  minAttrDenRatio: number | null;
  attrsPerStep: number | null;
  minLevelN: number | null;
  normalizeR2ByRmsShift: boolean | null;
  qBatchWeighted: boolean | null;
  r2BackwardScale: number | null;
  effectiveR2Weight: number | null;
}

export interface RunConfigMeta {
  trainDatasets: string[];
  valDatasets: string[];
  epochs: number | null;
  lr: number | null;
  lrSchedule: string | null;
  weightDecay: number | null;
  gradClip: number | null;
  sampleSize: number | null;
  microChunk: number | null;
  loraRank: number | null;
  loraAlpha: number | null;
  seed: number | null;
  bestMetric: string | null;
  bestMode: "min" | "max" | null;
  evalEvery: number | null;
  batching: string | null;
  kSchedule: (number | string)[] | null;
  skipStreamAAugmentation: boolean | null;
  trainItemsCount: number | null;
}

export interface ValidatorMetrics {
  dist_kl: number | null;
  ce: number | null;
  ce_over_null: number | null;
  R2_het_avg: number | null;
  slope_s_avg: number | null;
  corr_rho_avg: number | null;
  disp_ratio_avg: number | null;
  amp: number | null;
  contrast_r: number | null;
  contrast_slope: number | null;
  contrast_sign_acc: number | null;
}

export interface ValPoint {
  step: number;
  epoch: number | null;
  rowsSeen: number | null;
  trainElapsedSec: number | null;
  validators: Record<string, ValidatorMetrics>;
}

export interface HetEvalSummary {
  step: number | null;
  benchmarks: Record<
    string,
    {
      R2_het_avg: number | null;
      slope_s_avg: number | null;
      corr_rho_avg: number | null;
      disp_ratio_avg: number | null;
    }
  >;
}

export interface StepTelemetrySummary {
  medianGradNorm: number | null;
  p90GradNorm: number | null;
  medianGradStreamA: number | null;
  medianStreamAShare: number | null;
  clipRatePct: number | null;
  clipRateDerived: boolean;
  medianStepMs: number | null;
  last100R2Loss: number | null;
  last100TrainKl: number | null;
}

export interface RunCatalogEntry {
  id: string;
  source: string;
  relPath: string;
  group: string;
  notebook: string;
  sweep: string | null;
  regime: string;
  shortLabel: string;
  status: RunStatus;
  createdAt: string | null;
  updatedAt: string;
  lastStep: number;
  totalSteps: number | null;
  estimatedTotalSteps: number | null;
  valSteps: number[];
  validators: string[];
  config: RunConfigMeta;
  loss: LossMeta;
  telemetrySummary: StepTelemetrySummary;
  checkpoints: {
    step0: ValPoint | null;
    bestConfigured: ValPoint | null;
    bestByR2: ValPoint | null;
    bestByKl: ValPoint | null;
    latest: ValPoint | null;
  };
  hetEvalBest: HetEvalSummary | null;
  parseError: string | null;
}

export interface HumanCeilings {
  [benchmark: string]: {
    R2_het_split_half_avg: number;
    R2_het_split_half_core_avg: number | null;
  };
}

export interface RunsCatalogResponse {
  generatedAt: string;
  runs: RunCatalogEntry[];
  ceilings: HumanCeilings;
  roots: { label: string; path: string }[];
}

export interface SmoothedStepPoint {
  step: number;
  train_kl: number | null;
  ce_loss: number | null;
  r2_loss: number | null;
  step_r2_unscaled: number | null;
  marginal_ce_loss: number | null;
  contrast_loss: number | null;
  total_loss: number | null;
  grad_norm: number | null;
  grad_norm_stream_a: number | null;
  stream_a_share: number | null;
  clip_rate_pct: number | null;
  lr: number | null;
  step_ms: number | null;
}

export interface RunSeriesPayload {
  id: string;
  status: RunStatus;
  lastStep: number;
  gradClip: number | null;
  wCe: number | null;
  clipRateDerived: boolean;
  hasStreamAGrad: boolean;
  hasR2Loss: boolean;
  hasMarginalCe: boolean;
  valPoints: ValPoint[];
  stepPoints: SmoothedStepPoint[];
}

export interface RunsSeriesResponse {
  generatedAt: string;
  smoothWindow: number;
  series: Record<string, RunSeriesPayload>;
}

// ---------------------------------------------------------------------------
// Per-persona (per-attribute) evaluation payloads
// ---------------------------------------------------------------------------

/** Per-attribute metrics written by `het_eval` (diag_summary.json `by_attr`). */
export type PersonaMetricKey = "R2_het" | "slope_s" | "corr_rho" | "disp_ratio";

export interface PersonaAttrMetrics {
  R2_het: number | null;
  slope_s: number | null;
  corr_rho: number | null;
  disp_ratio: number | null;
  nQuestions: number | null;
}

/** One evaluated checkpoint (best / last / step-0 reference): benchmark -> attribute -> metrics. */
export interface HetEvalAttrCheckpoint {
  modelKey: string;
  label: string;
  step: number | null;
  benchmarks: Record<string, Record<string, PersonaAttrMetrics>>;
}

/** Live per-attribute aggregate of the `/segment/<attr>=<level>/...` validation columns. */
export interface LivePersonaAttr {
  nLevels: number;
  /** Unweighted mean of per-level dist_kl (nats). */
  distKl: number | null;
  /** Pearson r between human and model level contrasts (null when fewer than 3 levels). */
  contrastR: number | null;
  /** Reference-invariant segment-mean R² proxy: 1 - Σ(Δm-Δh)² / ΣΔh² on level-centered positions. */
  contrastR2: number | null;
}

export interface LivePersonaStep {
  step: number;
  validators: Record<string, Record<string, LivePersonaAttr>>;
}

/** Human split-half value of each live metric that has one (dist_kl has none). */
export interface HumanLiveSplitHalf {
  contrastR2: number;
  contrastR: number | null;
}

export interface RunPersonaPayload {
  id: string;
  status: RunStatus;
  regime: string;
  hetEval: {
    best: HetEvalAttrCheckpoint | null;
    last: HetEvalAttrCheckpoint | null;
    step0: HetEvalAttrCheckpoint | null;
  } | null;
  /** benchmark -> attribute -> human split-half R2_het ceiling. */
  humanSplitHalf: Record<string, Record<string, number>>;
  /**
   * validator -> attribute -> human split-half ceiling of the live segment metrics, from
   * `het_eval/human_segment_split_half.json` (empty when that file has not been computed).
   */
  humanLiveSplitHalf: Record<string, Record<string, HumanLiveSplitHalf>>;
  live: {
    source: "val_history" | "segments" | "none";
    steps: LivePersonaStep[];
  };
  error: string | null;
}

export interface RunsPersonaResponse {
  generatedAt: string;
  series: Record<string, RunPersonaPayload>;
}
