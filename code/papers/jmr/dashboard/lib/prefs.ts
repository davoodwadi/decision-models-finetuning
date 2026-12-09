import { MAX_COMPARE_RUNS } from "./palette.ts";
import type { ComparisonMode, RunCatalogEntry } from "./types.ts";

/**
 * Dashboard view preferences (selected runs, colors, baseline, view toggles), persisted in a cookie.
 *
 * A cookie (not localStorage) is used so the server reads the saved selection and renders it in the first paint;
 * restoring from localStorage after hydration made every reload flash the default selection first.
 */
export const PREFS_COOKIE = "jmr-dashboard-prefs";
export const PREFS_COOKIE_MAX_AGE_SEC = 60 * 60 * 24 * 365;
/** Pre-cookie storage key; read once on the client to migrate an existing selection, then deleted. */
export const LEGACY_PREFS_STORAGE_KEY = "jmr-dashboard:prefs:v1";

const COMPARISON_MODES: readonly ComparisonMode[] = ["matched", "best_r2", "best_kl", "latest"];
const SMOOTH_WINDOWS: readonly number[] = [1, 50, 100, 200];

export interface DashboardPrefs {
  selectedIds: string[];
  /** Color slot per selected run, keyed by run id; every selected id has a distinct slot. */
  colorSlots: Record<string, number>;
  baselineId: string | null;
  mode: ComparisonMode;
  smoothWindow: number;
  includeStep0: boolean;
  showCeiling: boolean;
  dark: boolean;
}

/** Compact cookie payload: `slots[i]` is the color slot of `ids[i]` (ids are not repeated, keeping it < 4 KB). */
interface StoredPrefsV2 {
  v: 2;
  ids: string[];
  slots: number[];
  base: string | null;
  mode: string;
  smooth: number;
  step0: boolean;
  ceil: boolean;
  dark: boolean;
}

/** Default selection: every het-r2-ablation run (live first), then the 04-k1234 r2 / ce anchors. */
export function defaultSelection(runs: RunCatalogEntry[]): { ids: string[]; baselineId: string | null } {
  const ids: string[] = [];
  const add = (r: RunCatalogEntry | undefined) => {
    if (r && !ids.includes(r.id) && ids.length < MAX_COMPARE_RUNS) {
      ids.push(r.id);
    }
  };

  for (const r of runs.filter((x) => x.group === "het-r2-ablation")) {
    add(r);
  }
  const histR2 = runs.find((x) => x.notebook === "04-k1234-ce-vs-r2" && x.regime === "r2");
  const histCe = runs.find((x) => x.notebook === "04-k1234-ce-vs-r2" && x.regime === "ce");
  add(histR2);
  add(histCe);

  if (ids.length === 0) {
    for (const r of runs.slice(0, 4)) add(r);
  }
  return { ids, baselineId: histR2?.id ?? ids[0] ?? null };
}

export function defaultPrefs(runs: RunCatalogEntry[]): DashboardPrefs {
  const sel = defaultSelection(runs);
  const selectedRunsLive = runs.some((r) => r.status === "running" && sel.ids.includes(r.id));
  return {
    selectedIds: sel.ids,
    colorSlots: Object.fromEntries(sel.ids.map((id, idx) => [id, idx])),
    baselineId: sel.baselineId,
    mode: selectedRunsLive ? "matched" : "best_r2",
    smoothWindow: 100,
    includeStep0: false,
    showCeiling: false,
    dark: false,
  };
}

/** Give every id a distinct non-negative slot, keeping valid saved slots and filling the rest lowest-first. */
function assignColorSlots(ids: string[], savedSlots: Record<string, unknown>): Record<string, number> {
  const slots: Record<string, number> = {};
  const used = new Set<number>();
  for (const id of ids) {
    const s = savedSlots[id];
    if (typeof s === "number" && Number.isInteger(s) && s >= 0 && !used.has(s)) {
      slots[id] = s;
      used.add(s);
    }
  }
  let nextFree = 0;
  for (const id of ids) {
    if (slots[id] === undefined) {
      while (used.has(nextFree)) nextFree += 1;
      slots[id] = nextFree;
      used.add(nextFree);
    }
  }
  return slots;
}

/**
 * Validate untrusted saved preferences against the current catalog, falling back field-by-field to `defaultPrefs`.
 * Unknown run ids (deleted or renamed runs) are dropped; the selection is capped at `MAX_COMPARE_RUNS`.
 */
function sanitizePrefs(
  raw: {
    ids: unknown;
    slotsById: Record<string, unknown>;
    baselineId: unknown;
    mode: unknown;
    smoothWindow: unknown;
    includeStep0: unknown;
    showCeiling: unknown;
    dark: unknown;
  },
  runs: RunCatalogEntry[],
): DashboardPrefs {
  const defaults = defaultPrefs(runs);
  const knownIds = new Set(runs.map((r) => r.id));

  let selectedIds = defaults.selectedIds;
  let colorSlots = defaults.colorSlots;
  if (Array.isArray(raw.ids)) {
    selectedIds = raw.ids
      .filter((id): id is string => typeof id === "string" && knownIds.has(id))
      .filter((id, idx, arr) => arr.indexOf(id) === idx)
      .slice(0, MAX_COMPARE_RUNS);
    colorSlots = assignColorSlots(selectedIds, raw.slotsById);
  }

  let baselineId = defaults.baselineId;
  if (raw.baselineId === null) {
    baselineId = null;
  } else if (typeof raw.baselineId === "string" && knownIds.has(raw.baselineId)) {
    baselineId = raw.baselineId;
  }

  return {
    selectedIds,
    colorSlots,
    baselineId,
    mode: COMPARISON_MODES.includes(raw.mode as ComparisonMode) ? (raw.mode as ComparisonMode) : defaults.mode,
    smoothWindow:
      typeof raw.smoothWindow === "number" && SMOOTH_WINDOWS.includes(raw.smoothWindow)
        ? raw.smoothWindow
        : defaults.smoothWindow,
    includeStep0: typeof raw.includeStep0 === "boolean" ? raw.includeStep0 : defaults.includeStep0,
    showCeiling: typeof raw.showCeiling === "boolean" ? raw.showCeiling : defaults.showCeiling,
    dark: typeof raw.dark === "boolean" ? raw.dark : defaults.dark,
  };
}

function toBase64Url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(value: string): string {
  const b64 = value.replace(/-/g, "+").replace(/_/g, "/");
  const binary = atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4));
  return new TextDecoder().decode(Uint8Array.from(binary, (ch) => ch.charCodeAt(0)));
}

/** Serialize preferences into a cookie-safe (base64url JSON) value. */
export function encodePrefsCookie(prefs: DashboardPrefs): string {
  const stored: StoredPrefsV2 = {
    v: 2,
    ids: prefs.selectedIds,
    slots: prefs.selectedIds.map((id) => prefs.colorSlots[id]),
    base: prefs.baselineId,
    mode: prefs.mode,
    smooth: prefs.smoothWindow,
    step0: prefs.includeStep0,
    ceil: prefs.showCeiling,
    dark: prefs.dark,
  };
  return toBase64Url(JSON.stringify(stored));
}

/**
 * Decode a prefs cookie value; returns null when the cookie is absent or unreadable (a stale or hand-edited cookie
 * must not break the dashboard, so the caller falls back to `defaultPrefs`).
 */
export function decodePrefsCookie(value: string | undefined, runs: RunCatalogEntry[]): DashboardPrefs | null {
  if (value === undefined || value.length === 0) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(fromBase64Url(value));
  } catch {
    return null;
  }
  if (typeof parsed !== "object" || parsed === null || (parsed as { v?: unknown }).v !== 2) return null;
  const stored = parsed as Partial<StoredPrefsV2>;
  const ids = Array.isArray(stored.ids) ? stored.ids : null;
  const slots = Array.isArray(stored.slots) ? stored.slots : [];
  const slotsById: Record<string, unknown> = {};
  if (ids) {
    ids.forEach((id, idx) => {
      if (typeof id === "string") slotsById[id] = slots[idx];
    });
  }
  return sanitizePrefs(
    {
      ids,
      slotsById,
      baselineId: stored.base,
      mode: stored.mode,
      smoothWindow: stored.smooth,
      includeStep0: stored.step0,
      showCeiling: stored.ceil,
      dark: stored.dark,
    },
    runs,
  );
}

/** Parse the pre-cookie localStorage payload (`{selectedIds, colorSlots, baselineId, ...}`); null if unreadable. */
export function decodeLegacyPrefs(raw: string | null, runs: RunCatalogEntry[]): DashboardPrefs | null {
  if (raw === null) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (typeof parsed !== "object" || parsed === null) return null;
  const saved = parsed as Record<string, unknown>;
  const slotsById =
    typeof saved.colorSlots === "object" && saved.colorSlots !== null
      ? (saved.colorSlots as Record<string, unknown>)
      : {};
  return sanitizePrefs(
    {
      ids: saved.selectedIds,
      slotsById,
      baselineId: saved.baselineId,
      mode: saved.mode,
      smoothWindow: saved.smoothWindow,
      includeStep0: saved.includeStep0,
      showCeiling: saved.showCeiling,
      dark: saved.dark,
    },
    runs,
  );
}

/** Lightweight dark-mode read for the root layout (no catalog needed). */
export function prefsCookieWantsDark(value: string | undefined): boolean {
  if (value === undefined || value.length === 0) return false;
  try {
    const parsed = JSON.parse(fromBase64Url(value)) as { v?: unknown; dark?: unknown };
    return parsed.v === 2 && parsed.dark === true;
  } catch {
    return false;
  }
}
