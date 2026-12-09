import fs from "node:fs";
import path from "node:path";

import { parseNullableNumber, readCsvFile } from "./csv.ts";
import type {
  HetEvalSummary,
  HumanCeilings,
  LossKind,
  LossMeta,
  RunCatalogEntry,
  RunConfigMeta,
  RunsCatalogResponse,
  RunSeriesPayload,
  RunsSeriesResponse,
  RunStatus,
  SmoothedStepPoint,
  StepTelemetrySummary,
  ValidatorMetrics,
  ValPoint,
} from "./types.ts";

const SKIP_DIRS = new Set([
  "checkpoints",
  "het_eval",
  "segments",
  "memory_tune",
  "eval",
  ".ipynb_checkpoints",
  "node_modules",
]);

const KNOWN_VAL_SUFFIXES = new Set([
  "dist_kl",
  "ce",
  "ce_over_null",
  "R2_het_avg",
  "slope_s_avg",
  "corr_rho_avg",
  "disp_ratio_avg",
  "contrast_r",
  "contrast_slope",
  "contrast_sign_acc",
]);

export interface RunRootSpec {
  label: string;
  path: string;
}

export function resolvePaperDir(cwd: string = process.cwd()): string {
  const resolved = path.resolve(/*turbopackIgnore: true*/ cwd);
  const candidates = [
    path.resolve(/*turbopackIgnore: true*/ resolved, ".."),
    resolved,
    path.resolve(/*turbopackIgnore: true*/ resolved, "code/papers/jmr"),
  ];
  for (const c of candidates) {
    if (
      fs.existsSync(/*turbopackIgnore: true*/ path.join(c, "runs")) &&
      fs.existsSync(/*turbopackIgnore: true*/ path.join(c, "src"))
    ) {
      return c;
    }
  }
  throw new Error(`Could not locate code/papers/jmr from cwd=${resolved}`);
}

export function resolveRunRoots(cwd: string = process.cwd()): RunRootSpec[] {
  const envRoots = process.env.JMR_RUNS_ROOTS;
  if (envRoots && envRoots.trim().length > 0) {
    return envRoots
      .split(";")
      .map((entry) => entry.trim())
      .filter(Boolean)
      .map((entry) => {
        const eq = entry.indexOf("=");
        if (eq <= 0) {
          throw new Error(`Invalid JMR_RUNS_ROOTS entry "${entry}"; expected "label=path"`);
        }
        const label = entry.slice(0, eq).trim();
        const rootPath = path.resolve(/*turbopackIgnore: true*/ cwd, entry.slice(eq + 1).trim());
        return { label, path: rootPath };
      });
  }

  const paperDir = resolvePaperDir(cwd);
  const roots: RunRootSpec[] = [
    { label: "local", path: path.join(/*turbopackIgnore: true*/ paperDir, "runs") },
  ];
  for (const [label, folder] of [
    ["rorqual", "runs-rorqual"],
    ["nibi", "runs-nibi"],
  ] as const) {
    const p = path.join(/*turbopackIgnore: true*/ paperDir, folder);
    if (
      fs.existsSync(/*turbopackIgnore: true*/ p) &&
      fs.statSync(/*turbopackIgnore: true*/ p).isDirectory()
    ) {
      roots.push({ label, path: p });
    }
  }
  return roots;
}

export function discoverRunDirs(rootDir: string): string[] {
  const found: string[] = [];
  if (!fs.existsSync(rootDir)) return found;

  function walk(dir: string): void {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    const hasRunJson = entries.some((e) => e.isFile() && e.name === "run.json");
    if (hasRunJson) {
      found.push(dir);
      return;
    }
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      if (entry.name.startsWith(".") || SKIP_DIRS.has(entry.name)) continue;
      walk(path.join(dir, entry.name));
    }
  }

  walk(rootDir);
  found.sort();
  return found;
}

function toPosix(relPath: string): string {
  return relPath.split(path.sep).join("/");
}

function deriveGrouping(relPosix: string, metaNotebook: string | null): {
  group: string;
  notebook: string;
  sweep: string | null;
  regime: string;
  shortLabel: string;
} {
  const parts = relPosix.split("/");
  const regime = parts[parts.length - 1] ?? relPosix;
  let group = parts[0] ?? "runs";
  let notebook = metaNotebook ?? regime;
  let sweep: string | null = null;

  if (parts[0] === "explore") {
    if (parts.length >= 5) {
      // explore/<group>/<notebook>/<sweep>/<regime>
      group = parts[1];
      notebook = metaNotebook ?? parts[2];
      sweep = parts[3];
    } else if (parts.length === 4) {
      // explore/<notebook>/<sweep>/<regime>
      group = parts[1];
      notebook = metaNotebook ?? parts[1];
      sweep = parts[2];
    } else if (parts.length >= 2) {
      group = parts[1];
    }
  } else if (parts[0] === "train") {
    group = "train-issp";
    notebook = metaNotebook ?? regime;
  }

  const compactNb = notebook
    .replace(/^0\d-/, (m) => m)
    .replace(/-ce-vs-r2$/, "")
    .replace(/-loss-ablation-k1234$/, "")
    .replace(/-hints7-to-shed2025$/, "");

  const shortLabel =
    regime === notebook ? compactNb : `${compactNb} · ${regime}`;

  return { group, notebook, sweep, regime, shortLabel };
}

function extractLossMeta(
  lossObj: Record<string, unknown>,
  firstR2BackwardScale: number | null,
): LossMeta {
  const rawKind =
    typeof lossObj.kind === "string"
      ? lossObj.kind
      : typeof lossObj.loss_type === "string"
        ? lossObj.loss_type
        : null;
  const wCe = parseNullableNumber(lossObj.w_ce as number | string | null);
  const wR2 = parseNullableNumber(lossObj.w_r2 as number | string | null);
  const wMarginalCe = parseNullableNumber(lossObj.w_marginal_ce as number | string | null);
  const wContrast = parseNullableNumber(lossObj.w_contrast as number | string | null);

  let kind: LossKind = "ce";
  if (rawKind === "het_r2" || (wR2 !== null && wR2 > 0)) {
    kind = "het_r2";
  } else if (wContrast !== null && wContrast > 0) {
    kind = "contrast";
  }

  const normalizeR2ByRmsShift =
    typeof lossObj.normalize_r2_by_rms_shift === "boolean"
      ? lossObj.normalize_r2_by_rms_shift
      : kind === "het_r2"
        ? false
        : null;

  const r2BackwardScale =
    firstR2BackwardScale !== null
      ? firstR2BackwardScale
      : kind === "het_r2" && normalizeR2ByRmsShift === false
        ? 1.0
        : null;

  const effectiveR2Weight =
    wR2 !== null && r2BackwardScale !== null ? wR2 * r2BackwardScale : null;

  return {
    kind,
    wCe: wCe ?? (kind === "ce" ? 1.0 : null),
    wR2,
    wMarginalCe,
    wContrast,
    contrastScope: typeof lossObj.contrast_scope === "string" ? lossObj.contrast_scope : null,
    denMode: typeof lossObj.den_mode === "string" ? lossObj.den_mode : null,
    minAttrDenRatio: parseNullableNumber(lossObj.min_attr_den_ratio as number | string | null),
    attrsPerStep: parseNullableNumber(lossObj.attrs_per_step as number | string | null),
    minLevelN: parseNullableNumber(lossObj.min_level_n as number | string | null),
    normalizeR2ByRmsShift,
    qBatchWeighted:
      typeof lossObj.q_batch_weighted === "boolean" ? lossObj.q_batch_weighted : null,
    r2BackwardScale,
    effectiveR2Weight,
  };
}

function firstMapNumber(obj: unknown): number | null {
  if (typeof obj === "number" && Number.isFinite(obj)) return obj;
  if (obj && typeof obj === "object") {
    for (const val of Object.values(obj as Record<string, unknown>)) {
      const n = parseNullableNumber(val as number | string | null);
      if (n !== null) return n;
    }
  }
  return null;
}

function extractConfigMeta(identity: Record<string, unknown>): RunConfigMeta {
  const cfg = (identity.config ?? {}) as Record<string, unknown>;
  const meta = (identity.run_metadata ?? {}) as Record<string, unknown>;
  const marginal = (meta.marginal ?? {}) as Record<string, unknown>;
  const trainItems = (identity.train_items ?? {}) as Record<string, Record<string, unknown>>;

  let trainItemsCount: number | null = null;
  for (const entry of Object.values(trainItems)) {
    const items = parseNullableNumber(entry?.items as number | string | null);
    if (items !== null) {
      trainItemsCount = (trainItemsCount ?? 0) + items;
    }
  }

  return {
    trainDatasets: Array.isArray(cfg.train_datasets) ? cfg.train_datasets.map(String) : [],
    valDatasets: Array.isArray(cfg.val_datasets) ? cfg.val_datasets.map(String) : [],
    epochs: parseNullableNumber(cfg.epochs as number | string | null),
    lr: parseNullableNumber(cfg.lr as number | string | null),
    lrSchedule: typeof cfg.lr_schedule === "string" ? cfg.lr_schedule : null,
    weightDecay: parseNullableNumber(cfg.weight_decay as number | string | null),
    gradClip: parseNullableNumber(cfg.grad_clip as number | string | null),
    sampleSize: firstMapNumber(cfg.sample_size_by_dataset),
    microChunk: firstMapNumber(cfg.micro_chunk),
    loraRank: parseNullableNumber(cfg.lora_rank as number | string | null),
    loraAlpha: parseNullableNumber(cfg.lora_alpha as number | string | null),
    seed: parseNullableNumber(cfg.seed as number | string | null),
    bestMetric: typeof cfg.best_metric === "string" ? cfg.best_metric : null,
    bestMode: cfg.best_mode === "min" || cfg.best_mode === "max" ? cfg.best_mode : null,
    evalEvery: firstMapNumber(cfg.eval_every_by_validator),
    batching: typeof meta.batching === "string" ? meta.batching : null,
    kSchedule: Array.isArray(marginal.k_schedule)
      ? (marginal.k_schedule as (number | string)[])
      : null,
    skipStreamAAugmentation:
      typeof meta.skip_stream_a_augmentation === "boolean"
        ? meta.skip_stream_a_augmentation
        : null,
    trainItemsCount,
  };
}

export function parseValHistory(valPath: string): {
  points: ValPoint[];
  validators: string[];
} {
  const parsed = readCsvFile(valPath, (h) => !h.includes("/segment/"));
  if (parsed.headers.length === 0 || parsed.rows.length === 0) {
    return { points: [], validators: [] };
  }

  const validatorSet = new Set<string>();
  for (const h of parsed.headers) {
    const slash = h.indexOf("/");
    if (slash <= 0) continue;
    const prefix = h.slice(0, slash);
    const metric = h.slice(slash + 1);
    if (prefix === "val") continue;
    if (KNOWN_VAL_SUFFIXES.has(metric)) {
      validatorSet.add(prefix);
    }
  }
  const validators = Array.from(validatorSet);

  const points: ValPoint[] = [];
  for (const row of parsed.rows) {
    const step = parseNullableNumber(row.step);
    if (step === null) continue;
    const valMap: Record<string, ValidatorMetrics> = {};
    for (const v of validators) {
      const slope = parseNullableNumber(row[`${v}/slope_s_avg`]);
      const rho = parseNullableNumber(row[`${v}/corr_rho_avg`]);
      const amp =
        slope !== null && rho !== null && Math.abs(rho) > 1e-6 ? slope / rho : null;
      valMap[v] = {
        dist_kl: parseNullableNumber(row[`${v}/dist_kl`]),
        ce: parseNullableNumber(row[`${v}/ce`]),
        ce_over_null: parseNullableNumber(row[`${v}/ce_over_null`]),
        R2_het_avg: parseNullableNumber(row[`${v}/R2_het_avg`]),
        slope_s_avg: slope,
        corr_rho_avg: rho,
        disp_ratio_avg: parseNullableNumber(row[`${v}/disp_ratio_avg`]),
        amp,
        contrast_r: parseNullableNumber(row[`${v}/contrast_r`]),
        contrast_slope: parseNullableNumber(row[`${v}/contrast_slope`]),
        contrast_sign_acc: parseNullableNumber(row[`${v}/contrast_sign_acc`]),
      };
    }
    points.push({
      step,
      epoch: parseNullableNumber(row.epoch),
      rowsSeen: parseNullableNumber(row.rows_seen),
      trainElapsedSec: parseNullableNumber(row.train_elapsed_sec),
      validators: valMap,
    });
  }

  points.sort((a, b) => a.step - b.step);
  return { points, validators };
}

function pickBestValPoint(
  points: ValPoint[],
  validator: string,
  metric: keyof ValidatorMetrics,
  mode: "min" | "max",
  excludeStep0 = true,
): ValPoint | null {
  let best: ValPoint | null = null;
  let bestVal: number | null = null;
  for (const pt of points) {
    if (excludeStep0 && pt.step === 0) continue;
    const v = pt.validators[validator]?.[metric];
    if (v === null || v === undefined) continue;
    if (
      bestVal === null ||
      (mode === "max" ? v > bestVal : v < bestVal)
    ) {
      bestVal = v;
      best = pt;
    }
  }
  return best;
}

function quantile(values: number[], q: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function meanOf(values: number[]): number | null {
  if (values.length === 0) return null;
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

function extractStepSummaryAndScale(
  stepsPath: string,
  gradClip: number | null,
): {
  lastStep: number;
  firstR2BackwardScale: number | null;
  summary: StepTelemetrySummary;
} {
  const parsed = readCsvFile(stepsPath);
  if (parsed.rows.length === 0) {
    return {
      lastStep: 0,
      firstR2BackwardScale: null,
      summary: {
        medianGradNorm: null,
        p90GradNorm: null,
        medianGradStreamA: null,
        medianStreamAShare: null,
        clipRatePct: null,
        clipRateDerived: false,
        medianStepMs: null,
        last100R2Loss: null,
        last100TrainKl: null,
      },
    };
  }

  const hasWasClipped = parsed.headers.includes("was_clipped");
  const gradNorms: number[] = [];
  const gradStreamA: number[] = [];
  const streamAShares: number[] = [];
  const clippedFlags: number[] = [];
  const stepMsVals: number[] = [];
  let lastStep = 0;
  let firstR2BackwardScale: number | null = null;

  for (const row of parsed.rows) {
    const step = parseNullableNumber(row.step);
    if (step !== null && step > lastStep) lastStep = step;
    if (firstR2BackwardScale === null) {
      firstR2BackwardScale = parseNullableNumber(row.r2_backward_scale);
    }
    const gn = parseNullableNumber(row.grad_norm);
    if (gn !== null) gradNorms.push(gn);
    const ga = parseNullableNumber(row.grad_norm_stream_a);
    if (ga !== null) {
      gradStreamA.push(ga);
      if (gn !== null && gn > 1e-12) {
        streamAShares.push(ga / gn);
      }
    }
    if (hasWasClipped) {
      const wc = parseNullableNumber(row.was_clipped);
      if (wc !== null) clippedFlags.push(wc > 0 ? 1 : 0);
    } else if (gn !== null && gradClip !== null) {
      clippedFlags.push(gn > gradClip ? 1 : 0);
    }
    const ms = parseNullableNumber(row.step_ms);
    if (ms !== null) stepMsVals.push(ms);
  }

  const tail = parsed.rows.slice(-100);
  const tailR2 = tail
    .map((r) => parseNullableNumber(r.r2_loss))
    .filter((v): v is number => v !== null);
  const tailKl = tail
    .map((r) => parseNullableNumber(r.train_kl))
    .filter((v): v is number => v !== null);

  const clipMean = meanOf(clippedFlags);

  return {
    lastStep,
    firstR2BackwardScale,
    summary: {
      medianGradNorm: quantile(gradNorms, 0.5),
      p90GradNorm: quantile(gradNorms, 0.9),
      medianGradStreamA: quantile(gradStreamA, 0.5),
      medianStreamAShare: quantile(streamAShares, 0.5),
      clipRatePct: clipMean !== null ? 100 * clipMean : null,
      clipRateDerived: !hasWasClipped && clippedFlags.length > 0,
      medianStepMs: quantile(stepMsVals, 0.5),
      last100R2Loss: meanOf(tailR2),
      last100TrainKl: meanOf(tailKl),
    },
  };
}

function loadSiblingHetEval(
  runDir: string,
  regime: string,
): { hetEvalBest: HetEvalSummary | null; ceilings: HumanCeilings } {
  const parentDir = path.dirname(runDir);
  const hetDir = path.join(parentDir, "het_eval");
  const ceilings: HumanCeilings = {};
  let hetEvalBest: HetEvalSummary | null = null;

  const shPath = path.join(hetDir, "human_split_half.json");
  if (fs.existsSync(shPath)) {
    try {
      const sh = JSON.parse(fs.readFileSync(shPath, "utf-8")) as {
        benchmarks?: Record<
          string,
          { R2_het_split_half_avg?: number; R2_het_split_half_core_avg?: number }
        >;
      };
      if (sh.benchmarks) {
        for (const [bName, bVal] of Object.entries(sh.benchmarks)) {
          if (typeof bVal.R2_het_split_half_avg === "number") {
            ceilings[bName] = {
              R2_het_split_half_avg: bVal.R2_het_split_half_avg,
              R2_het_split_half_core_avg:
                typeof bVal.R2_het_split_half_core_avg === "number"
                  ? bVal.R2_het_split_half_core_avg
                  : null,
            };
          }
        }
      }
    } catch {
      // Ignore partial write to sibling json
    }
  }

  const diagPath = path.join(hetDir, "diag_summary.json");
  if (fs.existsSync(diagPath)) {
    try {
      const diag = parsePythonJson(fs.readFileSync(diagPath, "utf-8")) as {
        models?: Record<
          string,
          {
            benchmarks?: Record<
              string,
              { summary?: Record<string, number> }
            >;
          }
        >;
      };
      const bestKey = `${regime}_best`;
      const entry = diag.models?.[bestKey];
      if (entry?.benchmarks) {
        let step: number | null = null;
        const metaPath = path.join(hetDir, bestKey, "meta.json");
        if (fs.existsSync(metaPath)) {
          try {
            const metaJson = JSON.parse(fs.readFileSync(metaPath, "utf-8")) as {
              meta?: { step?: number };
            };
            if (typeof metaJson.meta?.step === "number") {
              step = metaJson.meta.step;
            }
          } catch {
            // ignore
          }
        }
        const benchmarks: HetEvalSummary["benchmarks"] = {};
        for (const [bName, bObj] of Object.entries(entry.benchmarks)) {
          const s = bObj.summary ?? {};
          benchmarks[bName] = {
            R2_het_avg: parseNullableNumber(s.R2_het_avg),
            slope_s_avg: parseNullableNumber(s.slope_s_avg),
            corr_rho_avg: parseNullableNumber(s.corr_rho_avg),
            disp_ratio_avg: parseNullableNumber(s.disp_ratio_avg),
          };
        }
        hetEvalBest = { step, benchmarks };
      }
    } catch {
      // ignore
    }
  }

  return { hetEvalBest, ceilings };
}

function newestMtimeIso(files: string[]): string {
  let maxMs = 0;
  for (const f of files) {
    if (fs.existsSync(f)) {
      const ms = fs.statSync(f).mtimeMs;
      if (ms > maxMs) maxMs = ms;
    }
  }
  return new Date(maxMs || Date.now()).toISOString();
}

export function loadRunsCatalog(cwd: string = process.cwd()): RunsCatalogResponse {
  const roots = resolveRunRoots(cwd);
  const runs: RunCatalogEntry[] = [];
  const ceilings: HumanCeilings = {};

  for (const root of roots) {
    const runDirs = discoverRunDirs(root.path);
    for (const runDir of runDirs) {
      const relPosix = toPosix(path.relative(root.path, runDir));
      const id = `${root.label}/${relPosix}`;
      const runJsonPath = path.join(runDir, "run.json");
      const stepsPath = path.join(runDir, "steps.csv");
      const valPath = path.join(runDir, "val_history.csv");

      try {
        const rawJson = JSON.parse(fs.readFileSync(runJsonPath, "utf-8")) as Record<
          string,
          unknown
        >;
        const identity = (rawJson.identity ?? {}) as Record<string, unknown>;
        const runMetadata = (identity.run_metadata ?? {}) as Record<string, unknown>;
        const lossObj = (runMetadata.loss ?? {}) as Record<string, unknown>;
        const summaryObj = (rawJson.summary ?? null) as Record<string, unknown> | null;

        const config = extractConfigMeta(identity);
        const grouping = deriveGrouping(
          relPosix,
          typeof runMetadata.notebook === "string" ? runMetadata.notebook : null,
        );

        const { points: valPoints, validators } = parseValHistory(valPath);
        const {
          lastStep: stepLast,
          firstR2BackwardScale,
          summary: telemetrySummary,
        } = extractStepSummaryAndScale(stepsPath, config.gradClip);

        const loss = extractLossMeta(lossObj, firstR2BackwardScale);
        const valLastStep = valPoints.length > 0 ? valPoints[valPoints.length - 1].step : 0;
        const summaryTotal = summaryObj
          ? parseNullableNumber(summaryObj.total_steps as number | string | null)
          : null;
        const lastStep = Math.max(stepLast, valLastStep, summaryTotal ?? 0);

        const estimatedTotalSteps =
          summaryTotal ??
          (config.trainItemsCount !== null &&
          config.sampleSize !== null &&
          config.sampleSize > 0 &&
          config.epochs !== null
            ? Math.floor(config.trainItemsCount / config.sampleSize) * config.epochs
            : null);

        const primaryVal = validators.includes("hints7_val20")
          ? "hints7_val20"
          : (validators[0] ?? "");

        let bestConfigured: ValPoint | null = null;
        if (config.bestMetric && config.bestMode) {
          const slash = config.bestMetric.indexOf("/");
          if (slash > 0) {
            const vName = config.bestMetric.slice(0, slash);
            const mName = config.bestMetric.slice(slash + 1) as keyof ValidatorMetrics;
            if (KNOWN_VAL_SUFFIXES.has(mName)) {
              bestConfigured = pickBestValPoint(valPoints, vName, mName, config.bestMode);
            }
          }
        }

        const bestByR2 = primaryVal
          ? pickBestValPoint(valPoints, primaryVal, "R2_het_avg", "max")
          : null;
        const bestByKl = primaryVal
          ? pickBestValPoint(valPoints, primaryVal, "dist_kl", "min")
          : null;

        const { hetEvalBest, ceilings: sibCeilings } = loadSiblingHetEval(
          runDir,
          grouping.regime,
        );
        for (const [k, v] of Object.entries(sibCeilings)) {
          if (!ceilings[k]) ceilings[k] = v;
        }

        const rawStatus = rawJson.status;
        const status: RunStatus =
          rawStatus === "running" || rawStatus === "finished" || rawStatus === "interrupted"
            ? rawStatus
            : "interrupted";

        runs.push({
          id,
          source: root.label,
          relPath: relPosix,
          group: grouping.group,
          notebook: grouping.notebook,
          sweep: grouping.sweep,
          regime: grouping.regime,
          shortLabel: grouping.shortLabel,
          status,
          createdAt: typeof rawJson.created === "string" ? rawJson.created : null,
          updatedAt: newestMtimeIso([runJsonPath, stepsPath, valPath]),
          lastStep,
          totalSteps: summaryTotal,
          estimatedTotalSteps,
          valSteps: valPoints.map((p) => p.step),
          validators,
          config,
          loss,
          telemetrySummary,
          checkpoints: {
            step0: valPoints.find((p) => p.step === 0) ?? null,
            bestConfigured,
            bestByR2,
            bestByKl,
            latest: valPoints.length > 0 ? valPoints[valPoints.length - 1] : null,
          },
          hetEvalBest,
          parseError: null,
        });
      } catch (err) {
        const grouping = deriveGrouping(relPosix, null);
        runs.push({
          id,
          source: root.label,
          relPath: relPosix,
          group: grouping.group,
          notebook: grouping.notebook,
          sweep: grouping.sweep,
          regime: grouping.regime,
          shortLabel: grouping.shortLabel,
          status: "interrupted",
          createdAt: null,
          updatedAt: newestMtimeIso([runJsonPath]),
          lastStep: 0,
          totalSteps: null,
          estimatedTotalSteps: null,
          valSteps: [],
          validators: [],
          config: extractConfigMeta({}),
          loss: extractLossMeta({}, null),
          telemetrySummary: {
            medianGradNorm: null,
            p90GradNorm: null,
            medianGradStreamA: null,
            medianStreamAShare: null,
            clipRatePct: null,
            clipRateDerived: false,
            medianStepMs: null,
            last100R2Loss: null,
            last100TrainKl: null,
          },
          checkpoints: {
            step0: null,
            bestConfigured: null,
            bestByR2: null,
            bestByKl: null,
            latest: null,
          },
          hetEvalBest: null,
          parseError: err instanceof Error ? err.message : String(err),
        });
      }
    }
  }

  // Sort running runs first, then newest updatedAt descending
  runs.sort((a, b) => {
    if (a.status === "running" && b.status !== "running") return -1;
    if (b.status === "running" && a.status !== "running") return 1;
    return b.updatedAt.localeCompare(a.updatedAt);
  });

  return {
    generatedAt: new Date().toISOString(),
    runs,
    ceilings,
    roots,
  };
}

export function smoothAndDownsampleSteps(
  rows: Record<string, string>[],
  headers: string[],
  gradClip: number | null,
  windowSize: number,
  maxPoints = 400,
): {
  points: SmoothedStepPoint[];
  clipRateDerived: boolean;
  hasStreamAGrad: boolean;
  hasR2Loss: boolean;
  hasMarginalCe: boolean;
} {
  const n = rows.length;
  if (n === 0) {
    return {
      points: [],
      clipRateDerived: false,
      hasStreamAGrad: false,
      hasR2Loss: false,
      hasMarginalCe: false,
    };
  }

  const hasWasClipped = headers.includes("was_clipped");
  const hasStreamAGrad = headers.includes("grad_norm_stream_a");
  const hasR2Loss = headers.includes("r2_loss");
  const hasMarginalCe = headers.includes("marginal_ce_loss");
  const hasStepR2Unscaled = headers.includes("step_r2_unscaled");
  const hasTrainR2Est = headers.includes("train_r2_est");
  const hasTrainKl = headers.includes("train_kl");
  const hasTrainKlNats = headers.includes("train_kl_nats");

  const steps: number[] = new Array(n);
  const rawSeries: Record<keyof Omit<SmoothedStepPoint, "step">, (number | null)[]> = {
    train_kl: new Array(n),
    ce_loss: new Array(n),
    r2_loss: new Array(n),
    step_r2_unscaled: new Array(n),
    marginal_ce_loss: new Array(n),
    contrast_loss: new Array(n),
    total_loss: new Array(n),
    grad_norm: new Array(n),
    grad_norm_stream_a: new Array(n),
    stream_a_share: new Array(n),
    clip_rate_pct: new Array(n),
    lr: new Array(n),
    step_ms: new Array(n),
  };

  for (let i = 0; i < n; i += 1) {
    const r = rows[i];
    steps[i] = parseNullableNumber(r.step) ?? i + 1;
    const gn = parseNullableNumber(r.grad_norm);
    const ga = hasStreamAGrad ? parseNullableNumber(r.grad_norm_stream_a) : null;
    rawSeries.train_kl[i] = hasTrainKl
      ? parseNullableNumber(r.train_kl)
      : hasTrainKlNats
        ? parseNullableNumber(r.train_kl_nats)
        : null;
    rawSeries.ce_loss[i] = parseNullableNumber(r.ce_loss);
    rawSeries.r2_loss[i] = hasR2Loss ? parseNullableNumber(r.r2_loss) : null;
    rawSeries.step_r2_unscaled[i] = hasStepR2Unscaled
      ? parseNullableNumber(r.step_r2_unscaled)
      : hasTrainR2Est
        ? parseNullableNumber(r.train_r2_est)
        : null;
    rawSeries.marginal_ce_loss[i] = hasMarginalCe
      ? parseNullableNumber(r.marginal_ce_loss)
      : null;
    rawSeries.contrast_loss[i] = parseNullableNumber(r.contrast_loss);
    rawSeries.total_loss[i] = parseNullableNumber(r.total_loss);
    rawSeries.grad_norm[i] = gn;
    rawSeries.grad_norm_stream_a[i] = ga;
    rawSeries.stream_a_share[i] =
      ga !== null && gn !== null && gn > 1e-12 ? ga / gn : null;
    if (hasWasClipped) {
      const wc = parseNullableNumber(r.was_clipped);
      rawSeries.clip_rate_pct[i] = wc !== null ? (wc > 0 ? 100 : 0) : null;
    } else if (gn !== null && gradClip !== null) {
      rawSeries.clip_rate_pct[i] = gn > gradClip ? 100 : 0;
    } else {
      rawSeries.clip_rate_pct[i] = null;
    }
    rawSeries.lr[i] = parseNullableNumber(r.lr);
    rawSeries.step_ms[i] = parseNullableNumber(r.step_ms);
  }

  const w = Math.max(1, Math.floor(windowSize));
  const keys = Object.keys(rawSeries) as (keyof Omit<SmoothedStepPoint, "step">)[];
  const smoothed: Record<keyof Omit<SmoothedStepPoint, "step">, (number | null)[]> = {
    train_kl: [],
    ce_loss: [],
    r2_loss: [],
    step_r2_unscaled: [],
    marginal_ce_loss: [],
    contrast_loss: [],
    total_loss: [],
    grad_norm: [],
    grad_norm_stream_a: [],
    stream_a_share: [],
    clip_rate_pct: [],
    lr: [],
    step_ms: [],
  };

  for (const key of keys) {
    const arr = rawSeries[key];
    if (w === 1) {
      smoothed[key] = arr;
      continue;
    }
    const out: (number | null)[] = new Array(n);
    let sum = 0;
    let count = 0;
    for (let i = 0; i < n; i += 1) {
      const add = arr[i];
      if (add !== null) {
        sum += add;
        count += 1;
      }
      if (i >= w) {
        const drop = arr[i - w];
        if (drop !== null) {
          sum -= drop;
          count -= 1;
        }
      }
      out[i] = count > 0 ? sum / count : null;
    }
    smoothed[key] = out;
  }

  // Deterministically downsample indices while always keeping index 0 and n - 1
  const indices: number[] = [];
  if (n <= maxPoints) {
    for (let i = 0; i < n; i += 1) indices.push(i);
  } else {
    const stride = (n - 1) / (maxPoints - 1);
    for (let k = 0; k < maxPoints; k += 1) {
      indices.push(Math.round(k * stride));
    }
  }

  const points: SmoothedStepPoint[] = indices.map((idx) => ({
    step: steps[idx],
    train_kl: smoothed.train_kl[idx],
    ce_loss: smoothed.ce_loss[idx],
    r2_loss: smoothed.r2_loss[idx],
    step_r2_unscaled: smoothed.step_r2_unscaled[idx],
    marginal_ce_loss: smoothed.marginal_ce_loss[idx],
    contrast_loss: smoothed.contrast_loss[idx],
    total_loss: smoothed.total_loss[idx],
    grad_norm: smoothed.grad_norm[idx],
    grad_norm_stream_a: smoothed.grad_norm_stream_a[idx],
    stream_a_share: smoothed.stream_a_share[idx],
    clip_rate_pct: smoothed.clip_rate_pct[idx],
    lr: smoothed.lr[idx],
    step_ms: smoothed.step_ms[idx],
  }));

  return {
    points,
    clipRateDerived: !hasWasClipped && gradClip !== null,
    hasStreamAGrad,
    hasR2Loss,
    hasMarginalCe,
  };
}

/**
 * Map a catalog run id (`<rootLabel>/<relPath>`) to its absolute directory.
 * Returns null for malformed ids, unknown roots, or paths escaping the run root (path traversal).
 */
export function resolveRunDirFromId(id: string, rootMap: Map<string, string>): string | null {
  const slash = id.indexOf("/");
  if (slash <= 0) return null;
  const rootDir = rootMap.get(id.slice(0, slash));
  if (!rootDir) return null;
  const resolvedDir = path.resolve(rootDir, id.slice(slash + 1));
  const relativeBack = path.relative(rootDir, resolvedDir);
  if (relativeBack.startsWith("..") || path.isAbsolute(relativeBack)) return null;
  return resolvedDir;
}

/**
 * Parse JSON written by Python's `json.dump`, which emits bare `NaN` / `Infinity` / `-Infinity`
 * tokens that strict JSON.parse rejects. Those tokens (outside string literals) become `null`.
 */
export function parsePythonJson(raw: string): unknown {
  let out = "";
  let inString = false;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (inString) {
      out += ch;
      if (ch === "\\") {
        out += raw[i + 1];
        i += 1;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
    } else if (raw.startsWith("NaN", i)) {
      out += "null";
      i += 2;
    } else if (raw.startsWith("-Infinity", i)) {
      out += "null";
      i += 8;
    } else if (raw.startsWith("Infinity", i)) {
      out += "null";
      i += 7;
    } else {
      out += ch;
    }
  }
  return JSON.parse(out);
}

export function loadRunsSeries(
  runIds: string[],
  smoothWindow = 100,
  cwd: string = process.cwd(),
): RunsSeriesResponse {
  const roots = resolveRunRoots(cwd);
  const rootMap = new Map(roots.map((r) => [r.label, r.path]));
  const series: Record<string, RunSeriesPayload> = {};

  for (const id of runIds) {
    const resolvedDir = resolveRunDirFromId(id, rootMap);
    if (resolvedDir === null) continue;

    const runJsonPath = path.join(resolvedDir, "run.json");
    if (!fs.existsSync(runJsonPath)) continue;

    const rawJson = JSON.parse(fs.readFileSync(runJsonPath, "utf-8")) as Record<
      string,
      unknown
    >;
    const identity = (rawJson.identity ?? {}) as Record<string, unknown>;
    const config = extractConfigMeta(identity);
    const lossObj = ((identity.run_metadata as Record<string, unknown> | undefined)?.loss ??
      {}) as Record<string, unknown>;
    const loss = extractLossMeta(lossObj, null);

    const { points: valPoints } = parseValHistory(path.join(resolvedDir, "val_history.csv"));
    const stepsCsv = readCsvFile(path.join(resolvedDir, "steps.csv"));
    const smoothed = smoothAndDownsampleSteps(
      stepsCsv.rows,
      stepsCsv.headers,
      config.gradClip,
      smoothWindow,
    );

    const lastStep = Math.max(
      smoothed.points.length > 0 ? smoothed.points[smoothed.points.length - 1].step : 0,
      valPoints.length > 0 ? valPoints[valPoints.length - 1].step : 0,
    );

    const rawStatus = rawJson.status;
    const status: RunStatus =
      rawStatus === "running" || rawStatus === "finished" || rawStatus === "interrupted"
        ? rawStatus
        : "interrupted";

    series[id] = {
      id,
      status,
      lastStep,
      gradClip: config.gradClip,
      wCe: loss.wCe,
      clipRateDerived: smoothed.clipRateDerived,
      hasStreamAGrad: smoothed.hasStreamAGrad,
      hasR2Loss: smoothed.hasR2Loss,
      hasMarginalCe: smoothed.hasMarginalCe,
      valPoints,
      stepPoints: smoothed.points,
    };
  }

  return {
    generatedAt: new Date().toISOString(),
    smoothWindow,
    series,
  };
}
