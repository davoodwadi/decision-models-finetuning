/**
 * Per-persona (per-attribute) evaluation loading for the dashboard's bottom section.
 *
 * Two sources per run:
 *  1. Finished `het_eval` output (sibling `het_eval/diag_summary.json`): exact per-attribute
 *     R2_het / slope_s / corr_rho / disp_ratio for the `<regime>_best`, `<regime>_last` and
 *     `step0_fresh` checkpoints, plus `human_split_half.json` per-attribute ceilings.
 *  2. Live validation segments for runs still training: the `<validator>/segment/<attr>=<level>/...`
 *     columns of `val_history.csv` (falling back to `segments/step_*.csv`), aggregated per attribute.
 */
import fs from "node:fs";
import path from "node:path";

import { parseCsvText, parseNullableNumber, readCsvFile } from "./csv.ts";
import { parsePythonJson, resolveRunDirFromId, resolveRunRoots } from "./runs.ts";
import type {
  HumanLiveSplitHalf,
  HetEvalAttrCheckpoint,
  LivePersonaAttr,
  LivePersonaStep,
  PersonaAttrMetrics,
  RunPersonaPayload,
  RunsPersonaResponse,
  RunStatus,
} from "./types.ts";

const SEGMENT_MARKER = "/segment/";

/** One demographic level's question-averaged answer positions for a validator at one step. */
interface SegmentLevel {
  humanPosition: number;
  modelPosition: number;
  distKl: number | null;
}

// ---------------------------------------------------------------------------
// het_eval (diag_summary.json + human_split_half.json)
// ---------------------------------------------------------------------------

function asRecord(value: unknown, what: string): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`Expected object for ${what}`);
  }
  return value as Record<string, unknown>;
}

function numOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Read `het_eval/<modelKey>/meta.json` -> meta.step (the evaluated checkpoint's training step). */
function readCheckpointStep(hetDir: string, modelKey: string): number | null {
  const metaPath = path.join(hetDir, modelKey, "meta.json");
  if (!fs.existsSync(metaPath)) return null;
  const metaJson = asRecord(parsePythonJson(fs.readFileSync(metaPath, "utf-8")), metaPath);
  return numOrNull(asRecord(metaJson.meta, `${metaPath}:meta`).step);
}

/** Extract benchmark -> attribute -> metrics from one `models[<key>]` entry of diag_summary.json. */
export function extractByAttrCheckpoint(
  models: Record<string, unknown>,
  modelKey: string,
  hetDir: string,
): HetEvalAttrCheckpoint | null {
  if (!(modelKey in models)) return null;
  const entry = asRecord(models[modelKey], `models.${modelKey}`);
  const benchmarksRaw = asRecord(entry.benchmarks, `models.${modelKey}.benchmarks`);
  const benchmarks: HetEvalAttrCheckpoint["benchmarks"] = {};
  for (const [bench, benchVal] of Object.entries(benchmarksRaw)) {
    const byAttr = asRecord(
      asRecord(benchVal, `${modelKey}.${bench}`).by_attr,
      `${modelKey}.${bench}.by_attr`,
    );
    const attrs: Record<string, PersonaAttrMetrics> = {};
    for (const [attr, attrVal] of Object.entries(byAttr)) {
      const m = asRecord(attrVal, `${modelKey}.${bench}.by_attr.${attr}`);
      attrs[attr] = {
        R2_het: numOrNull(m.R2_het),
        slope_s: numOrNull(m.slope_s),
        corr_rho: numOrNull(m.corr_rho),
        disp_ratio: numOrNull(m.disp_ratio),
        nQuestions: numOrNull(m.n_questions),
      };
    }
    benchmarks[bench] = attrs;
  }
  return {
    modelKey,
    label: typeof entry.label === "string" ? entry.label : modelKey,
    step: readCheckpointStep(hetDir, modelKey),
    benchmarks,
  };
}

/** benchmark -> attribute -> R2_het_split_half from a `{<bench>: {by_attr: {...}}}` block. */
function extractHumanSplitHalf(
  benchmarks: Record<string, unknown>,
): Record<string, Record<string, number>> {
  const out: Record<string, Record<string, number>> = {};
  for (const [bench, benchVal] of Object.entries(benchmarks)) {
    const benchObj = asRecord(benchVal, `human_split_half.${bench}`);
    if (!("by_attr" in benchObj)) continue;
    const byAttr = asRecord(benchObj.by_attr, `human_split_half.${bench}.by_attr`);
    const attrs: Record<string, number> = {};
    for (const [attr, attrVal] of Object.entries(byAttr)) {
      const v = numOrNull(asRecord(attrVal, `${bench}.${attr}`).R2_het_split_half);
      if (v !== null) attrs[attr] = v;
    }
    out[bench] = attrs;
  }
  return out;
}

/**
 * Human split-half ceilings of the live segment metrics for a run directory `<sweep>/<regime>`, written by
 * `src/pipelines/hints_diag/segment_split_half.py` to `<sweep>/het_eval/human_segment_split_half.json`.
 */
export function loadHumanLiveSplitHalf(runDir: string): RunPersonaPayload["humanLiveSplitHalf"] {
  const filePath = path.join(path.dirname(runDir), "het_eval", "human_segment_split_half.json");
  if (!fs.existsSync(filePath)) return {};
  const root = asRecord(JSON.parse(fs.readFileSync(filePath, "utf-8")), filePath);
  const out: RunPersonaPayload["humanLiveSplitHalf"] = {};
  for (const [validator, benchVal] of Object.entries(asRecord(root.benchmarks, `${filePath}:benchmarks`))) {
    const byAttr = asRecord(asRecord(benchVal, validator).by_attr, `${validator}.by_attr`);
    const attrs: Record<string, HumanLiveSplitHalf> = {};
    for (const [attr, attrVal] of Object.entries(byAttr)) {
      const entry = asRecord(attrVal, `${validator}.${attr}`);
      const contrastR2 = numOrNull(entry.segment_r2_split_half);
      if (contrastR2 === null) throw new Error(`${filePath}: ${validator}.${attr} has no segment_r2_split_half`);
      attrs[attr] = { contrastR2, contrastR: numOrNull(entry.contrast_r_split_half) };
    }
    out[validator] = attrs;
  }
  return out;
}

/**
 * Load per-attribute het_eval results for a run directory `<sweep>/<regime>`.
 * het_eval lives beside the regime folder (`<sweep>/het_eval`), keyed `<regime>_best` / `_last`.
 */
export function loadHetEvalByAttr(runDir: string): {
  hetEval: RunPersonaPayload["hetEval"];
  humanSplitHalf: Record<string, Record<string, number>>;
} {
  const regime = path.basename(runDir);
  const hetDir = path.join(path.dirname(runDir), "het_eval");
  let humanSplitHalf: Record<string, Record<string, number>> = {};

  // Standalone ceilings file exists before the diag summary (written at the start of het_eval).
  const shPath = path.join(hetDir, "human_split_half.json");
  if (fs.existsSync(shPath)) {
    const sh = asRecord(parsePythonJson(fs.readFileSync(shPath, "utf-8")), shPath);
    humanSplitHalf = extractHumanSplitHalf(asRecord(sh.benchmarks, `${shPath}:benchmarks`));
  }

  const diagPath = path.join(hetDir, "diag_summary.json");
  if (!fs.existsSync(diagPath)) return { hetEval: null, humanSplitHalf };

  const diag = asRecord(parsePythonJson(fs.readFileSync(diagPath, "utf-8")), diagPath);
  if (Object.keys(humanSplitHalf).length === 0 && "human_split_half" in diag) {
    humanSplitHalf = extractHumanSplitHalf(asRecord(diag.human_split_half, "human_split_half"));
  }
  const models = asRecord(diag.models, `${diagPath}:models`);
  const best = extractByAttrCheckpoint(models, `${regime}_best`, hetDir);
  const last = extractByAttrCheckpoint(models, `${regime}_last`, hetDir);
  const step0 = extractByAttrCheckpoint(models, "step0_fresh", hetDir);
  // A diag summary that never evaluated this regime (shared sweep folder) counts as "no het_eval".
  const hetEval = best || last ? { best, last, step0 } : null;
  return { hetEval, humanSplitHalf };
}

// ---------------------------------------------------------------------------
// Live segment aggregation
// ---------------------------------------------------------------------------

function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

/**
 * Aggregate one attribute's levels into live per-persona metrics.
 * Contrasts are `position - reference_position`, so level-centering positions gives the same
 * vectors for any reference level: r and the R² proxy are reference-invariant.
 */
export function aggregateAttrLevels(levels: SegmentLevel[]): LivePersonaAttr {
  const n = levels.length;
  const distKls = levels.map((l) => l.distKl).filter((v): v is number => v !== null);
  const meanHuman = mean(levels.map((l) => l.humanPosition)) ?? 0;
  const meanModel = mean(levels.map((l) => l.modelPosition)) ?? 0;
  let sse = 0;
  let ssHuman = 0;
  let ssModel = 0;
  let cross = 0;
  for (const l of levels) {
    const dh = l.humanPosition - meanHuman;
    const dm = l.modelPosition - meanModel;
    sse += (dm - dh) ** 2;
    ssHuman += dh * dh;
    ssModel += dm * dm;
    cross += dh * dm;
  }
  const contrastR2 = n >= 2 && ssHuman > 1e-12 ? 1 - sse / ssHuman : null;
  const contrastR =
    n >= 3 && ssHuman > 1e-12 && ssModel > 1e-12 ? cross / Math.sqrt(ssHuman * ssModel) : null;
  return { nLevels: n, distKl: mean(distKls), contrastR, contrastR2 };
}

/** validator -> attribute -> levels, accumulated while scanning one step's segment values. */
type StepLevelMap = Map<string, Map<string, SegmentLevel[]>>;

function addLevel(map: StepLevelMap, validator: string, attr: string, level: SegmentLevel): void {
  let byAttr = map.get(validator);
  if (!byAttr) {
    byAttr = new Map();
    map.set(validator, byAttr);
  }
  const list = byAttr.get(attr);
  if (list) list.push(level);
  else byAttr.set(attr, [level]);
}

function finalizeStep(step: number, map: StepLevelMap): LivePersonaStep {
  const validators: LivePersonaStep["validators"] = {};
  for (const [validator, byAttr] of map) {
    const attrs: Record<string, LivePersonaAttr> = {};
    for (const [attr, levels] of byAttr) attrs[attr] = aggregateAttrLevels(levels);
    validators[validator] = attrs;
  }
  return { step, validators };
}

/** Parsed `<validator>/segment/<attr>=<level>/<metric>` header. Levels may contain "/" or ",". */
function parseSegmentHeader(
  header: string,
): { validator: string; segment: string; attr: string; metric: string } | null {
  const markerAt = header.indexOf(SEGMENT_MARKER);
  if (markerAt <= 0) return null;
  const rest = header.slice(markerAt + SEGMENT_MARKER.length);
  const lastSlash = rest.lastIndexOf("/");
  const eq = rest.indexOf("=");
  if (lastSlash <= 0 || eq <= 0 || eq > lastSlash) return null;
  return {
    validator: header.slice(0, markerAt),
    segment: rest.slice(0, lastSlash),
    attr: rest.slice(0, eq),
    metric: rest.slice(lastSlash + 1),
  };
}

/**
 * Live per-attribute steps from the segment columns of `val_history.csv` (one file, one row per
 * validation step). A torn trailing row on an active run is dropped by the CSV parser.
 */
export function parseLiveSegmentsFromValHistory(valPath: string): LivePersonaStep[] {
  const parsed = readCsvFile(valPath, (h) => h === "step" || h.includes(SEGMENT_MARKER));
  // segment key ("<validator>|<attr>=<level>") -> column names for its three needed metrics
  const segmentCols = new Map<
    string,
    { validator: string; attr: string; human?: string; model?: string; kl?: string }
  >();
  for (const h of parsed.headers) {
    const p = parseSegmentHeader(h);
    if (!p) continue;
    const key = `${p.validator}|${p.segment}`;
    const entry = segmentCols.get(key) ?? { validator: p.validator, attr: p.attr };
    if (p.metric === "human_position") entry.human = h;
    else if (p.metric === "model_position") entry.model = h;
    else if (p.metric === "dist_kl") entry.kl = h;
    segmentCols.set(key, entry);
  }
  if (segmentCols.size === 0) return [];

  const steps: LivePersonaStep[] = [];
  for (const row of parsed.rows) {
    const step = parseNullableNumber(row.step);
    if (step === null) continue;
    const map: StepLevelMap = new Map();
    for (const cols of segmentCols.values()) {
      if (!cols.human || !cols.model) continue;
      const humanPosition = parseNullableNumber(row[cols.human]);
      const modelPosition = parseNullableNumber(row[cols.model]);
      if (humanPosition === null || modelPosition === null) continue;
      addLevel(map, cols.validator, cols.attr, {
        humanPosition,
        modelPosition,
        distKl: cols.kl ? parseNullableNumber(row[cols.kl]) : null,
      });
    }
    if (map.size > 0) steps.push(finalizeStep(step, map));
  }
  steps.sort((a, b) => a.step - b.step);
  return steps;
}

/** Live per-attribute steps from `segments/step_XXXXXX.csv` files (fallback source). */
export function parseLiveSegmentsFromDir(segmentsDir: string): LivePersonaStep[] {
  if (!fs.existsSync(segmentsDir)) return [];
  const steps: LivePersonaStep[] = [];
  for (const name of fs.readdirSync(segmentsDir)) {
    const match = /^step_(\d+)\.csv$/.exec(name);
    if (!match) continue;
    const parsed = parseCsvText(fs.readFileSync(path.join(segmentsDir, name), "utf-8"));
    const map: StepLevelMap = new Map();
    for (const row of parsed.rows) {
      const humanPosition = parseNullableNumber(row.human_position);
      const modelPosition = parseNullableNumber(row.model_position);
      if (humanPosition === null || modelPosition === null) continue;
      addLevel(map, row.validator, row.attribute, {
        humanPosition,
        modelPosition,
        distKl: parseNullableNumber(row.dist_kl),
      });
    }
    if (map.size > 0) steps.push(finalizeStep(Number(match[1]), map));
  }
  steps.sort((a, b) => a.step - b.step);
  return steps;
}

// ---------------------------------------------------------------------------
// Public loader
// ---------------------------------------------------------------------------

/** Load per-persona payloads for the given catalog run ids (unknown ids are skipped). */
export function loadRunsPersonas(
  runIds: string[],
  cwd: string = process.cwd(),
): RunsPersonaResponse {
  const rootMap = new Map(resolveRunRoots(cwd).map((r) => [r.label, r.path]));
  const series: Record<string, RunPersonaPayload> = {};

  for (const id of runIds) {
    const runDir = resolveRunDirFromId(id, rootMap);
    if (runDir === null) continue;
    const runJsonPath = path.join(runDir, "run.json");
    if (!fs.existsSync(runJsonPath)) continue;

    const payload: RunPersonaPayload = {
      id,
      status: "interrupted",
      regime: path.basename(runDir),
      hetEval: null,
      humanSplitHalf: {},
      humanLiveSplitHalf: {},
      live: { source: "none", steps: [] },
      error: null,
    };
    // Errors are surfaced per run in the UI instead of failing the whole response.
    try {
      const rawStatus = asRecord(JSON.parse(fs.readFileSync(runJsonPath, "utf-8")), runJsonPath)
        .status;
      payload.status =
        rawStatus === "running" || rawStatus === "finished" || rawStatus === "interrupted"
          ? (rawStatus as RunStatus)
          : "interrupted";

      const { hetEval, humanSplitHalf } = loadHetEvalByAttr(runDir);
      payload.hetEval = hetEval;
      payload.humanSplitHalf = humanSplitHalf;
      payload.humanLiveSplitHalf = loadHumanLiveSplitHalf(runDir);

      const fromHistory = parseLiveSegmentsFromValHistory(path.join(runDir, "val_history.csv"));
      if (fromHistory.length > 0) {
        payload.live = { source: "val_history", steps: fromHistory };
      } else {
        const fromDir = parseLiveSegmentsFromDir(path.join(runDir, "segments"));
        if (fromDir.length > 0) payload.live = { source: "segments", steps: fromDir };
      }
    } catch (err) {
      payload.error = err instanceof Error ? err.message : String(err);
    }
    series[id] = payload;
  }

  return { generatedAt: new Date().toISOString(), series };
}
