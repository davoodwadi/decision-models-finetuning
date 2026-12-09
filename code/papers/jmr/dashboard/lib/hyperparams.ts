import type { RunCatalogEntry } from "./types";

/** One hyperparameter shown in the run sidebar: a short label and its display value for a run (null when unset). */
export interface HyperparamField {
  key: string;
  label: string;
  value: (run: RunCatalogEntry) => string | null;
}

function num(val: number | null | undefined): string | null {
  if (val === null || val === undefined || !Number.isFinite(val)) return null;
  return String(val);
}

function lr(val: number | null | undefined): string | null {
  if (val === null || val === undefined || !Number.isFinite(val)) return null;
  // 1e-5, 1.5e-5, 2e-4: exponent form without trailing zeros
  return Number(val.toPrecision(3)).toExponential();
}

function bool(val: boolean | null | undefined, yes: string, no: string): string | null {
  if (val === null || val === undefined) return null;
  return val ? yes : no;
}

// Order is display order: loss weights first (what the ablations vary), then optimisation, then data
export const HYPERPARAM_FIELDS: HyperparamField[] = [
  { key: "loss", label: "loss", value: (r) => r.loss.kind },
  { key: "wCe", label: "w_ce", value: (r) => num(r.loss.wCe) },
  { key: "wR2", label: "w_r2", value: (r) => num(r.loss.wR2) },
  { key: "wMarginalCe", label: "w_mce", value: (r) => num(r.loss.wMarginalCe) },
  { key: "wContrast", label: "w_con", value: (r) => num(r.loss.wContrast) },
  { key: "contrastScope", label: "con scope", value: (r) => r.loss.contrastScope },
  // The floor ratio only acts when den is floored, so it is folded into that value: "floored(1)"
  {
    key: "denMode",
    label: "den",
    value: (r) =>
      r.loss.denMode === "floored" && r.loss.minAttrDenRatio !== null
        ? `floored(${r.loss.minAttrDenRatio})`
        : r.loss.denMode,
  },
  { key: "rms", label: "R² scale", value: (r) => bool(r.loss.normalizeR2ByRmsShift, "rms", "raw") },
  { key: "attrsPerStep", label: "attrs/step", value: (r) => num(r.loss.attrsPerStep) },
  { key: "minLevelN", label: "min level n", value: (r) => num(r.loss.minLevelN) },
  { key: "k", label: "k", value: (r) => (r.config.kSchedule ? `(${r.config.kSchedule.join(",")})` : null) },
  { key: "lr", label: "lr", value: (r) => lr(r.config.lr) },
  { key: "lrSchedule", label: "lr sched", value: (r) => r.config.lrSchedule },
  { key: "gradClip", label: "clip", value: (r) => num(r.config.gradClip) },
  { key: "epochs", label: "epochs", value: (r) => num(r.config.epochs) },
  { key: "sampleSize", label: "sample", value: (r) => num(r.config.sampleSize) },
  { key: "weightDecay", label: "wd", value: (r) => num(r.config.weightDecay) },
  { key: "loraRank", label: "lora r", value: (r) => num(r.config.loraRank) },
  { key: "seed", label: "seed", value: (r) => num(r.config.seed) },
  { key: "bestMetric", label: "best by", value: (r) => r.config.bestMetric },
  { key: "train", label: "train", value: (r) => (r.config.trainDatasets.length ? r.config.trainDatasets.join("+") : null) },
];

export interface GroupHyperparams {
  /** Fields whose value differs between runs of the group: shown on every run card. */
  varying: HyperparamField[];
  /** Fields with one value across the whole group: shown once under the group heading. */
  shared: { field: HyperparamField; value: string }[];
}

/**
 * Split hyperparameters into those that tell a group's runs apart and those every run shares.
 * A field set on some runs and unset on others counts as varying (the sidebar shows no chip where it is unset).
 * A group of one run has nothing varying: its own values are all "shared" and still shown under the heading.
 */
export function analyzeGroupHyperparams(runs: RunCatalogEntry[]): GroupHyperparams {
  const varying: HyperparamField[] = [];
  const shared: { field: HyperparamField; value: string }[] = [];
  for (const field of HYPERPARAM_FIELDS) {
    const values = new Set(runs.map((r) => field.value(r)));
    if (values.size > 1) {
      varying.push(field);
    } else {
      const [only] = values;
      if (only !== null && only !== undefined) shared.push({ field, value: only });
    }
  }
  return { varying, shared };
}

/** Every set hyperparameter of a run, one per line, for a hover tooltip. */
export function fullHyperparamText(run: RunCatalogEntry): string {
  const lines = [run.relPath];
  for (const field of HYPERPARAM_FIELDS) {
    const value = field.value(run);
    if (value !== null) lines.push(`${field.label}: ${value}`);
  }
  return lines.join("\n");
}
