import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { parseCsvText, parseNullableNumber } from "./csv.ts";
import { groupRunsByNewest } from "./grouping.ts";
import type { HetEvalAttrCheckpoint, LivePersonaAttr } from "./types.ts";
import { MAX_COMPARE_RUNS } from "./palette.ts";
import {
  decodeLegacyPrefs,
  decodePrefsCookie,
  defaultPrefs,
  encodePrefsCookie,
  prefsCookieWantsDark,
} from "./prefs.ts";
import {
  aggregateAttrLevels,
  loadRunsPersonas,
  parseLiveSegmentsFromDir,
  parseLiveSegmentsFromValHistory,
} from "./personas.ts";
import {
  loadRunsCatalog,
  loadRunsSeries,
  parsePythonJson,
  resolveRunRoots,
  smoothAndDownsampleSteps,
} from "./runs.ts";

const DASHBOARD_DIR = path.resolve(import.meta.dirname, "..");

test("parseCsvText drops incomplete trailing line and filters columns", () => {
  const raw =
    'step,"hints7_val20/segment/income=$10,000/dist_kl",hints7_val20/dist_kl,hints7_val20/R2_het_avg\n' +
    "0,0.9,0.5007,-0.6152\n" +
    "200,0.4,0.1756,0.0454\n" +
    "400,0.3,0.17"; // missing newline -> active write

  const parsed = parseCsvText(raw, (h) => !h.includes("/segment/"));
  assert.equal(parsed.droppedIncompleteLine, true);
  assert.deepEqual(parsed.headers, ["step", "hints7_val20/dist_kl", "hints7_val20/R2_het_avg"]);
  assert.equal(parsed.rows.length, 2);
  assert.equal(parseNullableNumber(parsed.rows[1]["hints7_val20/R2_het_avg"]), 0.0454);
});

test("loadRunsCatalog discovers all JMR runs, live status, metadata, and ceilings", () => {
  const catalog = loadRunsCatalog(DASHBOARD_DIR);
  assert.ok(catalog.runs.length >= 24, `Expected >=24 runs, got ${catalog.runs.length}`);

  const p1 = catalog.runs.find((r) => r.regime === "rms_scaled_r2_w1_floored");
  assert.ok(p1, "Expected Priority 1 rms_scaled_r2_w1_floored run to be discovered");
  assert.equal(p1.parseError, null);
  assert.equal(p1.loss.kind, "het_r2");
  assert.equal(p1.loss.wCe, 1);
  assert.equal(p1.loss.wR2, 1);
  assert.equal(p1.loss.denMode, "floored");
  assert.equal(p1.loss.minAttrDenRatio, 1);
  assert.equal(p1.loss.normalizeR2ByRmsShift, true);
  assert.ok(
    p1.loss.r2BackwardScale !== null && Math.abs(p1.loss.r2BackwardScale - 0.109135) < 1e-4,
    `Unexpected r2BackwardScale=${p1.loss.r2BackwardScale}`,
  );
  assert.ok(
    p1.loss.effectiveR2Weight !== null && Math.abs(p1.loss.effectiveR2Weight - 0.109135) < 1e-4,
  );
  assert.equal(p1.config.gradClip, 2);
  assert.equal(p1.config.bestMetric, "hints7_val20/R2_het_avg");
  assert.equal(p1.telemetrySummary.clipRateDerived, false);
  assert.ok(p1.telemetrySummary.medianGradStreamA !== null);

  const histR2 = catalog.runs.find(
    (r) => r.notebook === "04-k1234-ce-vs-r2" && r.regime === "r2",
  );
  assert.ok(histR2, "Expected archived 04-k1234 r2 run");
  assert.equal(histR2.status, "finished");
  assert.equal(histR2.config.gradClip, 1);
  assert.equal(histR2.loss.normalizeR2ByRmsShift, false);
  assert.equal(histR2.loss.r2BackwardScale, 1);
  assert.equal(histR2.telemetrySummary.clipRateDerived, true);
  assert.ok(histR2.hetEvalBest !== null, "Expected sibling het_eval diag_summary.json");
  assert.ok(histR2.hetEvalBest.benchmarks.wvs7_val50.R2_het_avg !== null);

  assert.ok(
    catalog.ceilings.hints7_val20 &&
      Math.abs(catalog.ceilings.hints7_val20.R2_het_split_half_avg - 0.7657) < 1e-3,
  );
  assert.ok(
    catalog.ceilings.shed2025 &&
      Math.abs(catalog.ceilings.shed2025.R2_het_split_half_avg - 0.8275) < 1e-3,
  );
});

test("loadRunsSeries returns aligned validation series and smoothed steps", () => {
  const catalog = loadRunsCatalog(DASHBOARD_DIR);
  const p1 = catalog.runs.find((r) => r.regime === "rms_scaled_r2_w1_floored")!;
  const histR2 = catalog.runs.find(
    (r) => r.notebook === "04-k1234-ce-vs-r2" && r.regime === "r2",
  )!;

  const res = loadRunsSeries([p1.id, histR2.id], 50, DASHBOARD_DIR);
  assert.ok(res.series[p1.id]);
  assert.ok(res.series[histR2.id]);
  assert.ok(res.series[p1.id].valPoints.length >= 4);
  assert.equal(res.series[p1.id].hasStreamAGrad, true);
  assert.equal(res.series[histR2.id].hasStreamAGrad, false);
  assert.equal(res.series[histR2.id].clipRateDerived, true);
  assert.ok(res.series[histR2.id].stepPoints.length <= 400);
  assert.equal(res.series[histR2.id].stepPoints[0].step, 1);
  assert.equal(
    res.series[histR2.id].stepPoints[res.series[histR2.id].stepPoints.length - 1].step,
    4650,
  );
});

test("smoothAndDownsampleSteps derives clip rate when was_clipped absent", () => {
  const rows = [
    { step: "1", grad_norm: "0.5", train_kl: "0.4" },
    { step: "2", grad_norm: "1.5", train_kl: "0.2" },
    { step: "3", grad_norm: "2.5", train_kl: "0.1" },
  ];
  const out = smoothAndDownsampleSteps(rows, ["step", "grad_norm", "train_kl"], 1.0, 2, 100);
  assert.equal(out.clipRateDerived, true);
  assert.equal(out.points.length, 3);
  assert.equal(out.points[0].clip_rate_pct, 0);
  assert.equal(out.points[1].clip_rate_pct, 50);
  assert.equal(out.points[2].clip_rate_pct, 100);
  assert.ok(Math.abs((out.points[2].train_kl ?? 0) - 0.15) < 1e-9);
});

test("groupRunsByNewest lists the folder with the newest run first and keeps order stable under filtering", () => {
  const catalog = loadRunsCatalog(DASHBOARD_DIR);
  const groups = groupRunsByNewest(catalog.runs, catalog.runs);
  const newestPerGroup = groups.map(([, groupRuns]) =>
    groupRuns.reduce((newest, r) => (r.updatedAt > newest ? r.updatedAt : newest), ""),
  );
  for (let i = 1; i < newestPerGroup.length; i += 1) {
    assert.ok(newestPerGroup[i - 1] >= newestPerGroup[i], `Group order not newest-first: ${newestPerGroup}`);
  }
  assert.equal(groups.reduce((n, [, groupRuns]) => n + groupRuns.length, 0), catalog.runs.length);

  // Filtering to an older folder's runs keeps that folder, ranked by the full catalog's recency
  const [oldestGroup] = groups[groups.length - 1];
  const filtered = catalog.runs.filter((r) => r.group === oldestGroup);
  assert.deepEqual(
    groupRunsByNewest(filtered, catalog.runs).map(([g]) => g),
    [oldestGroup],
  );
  assert.throws(() => groupRunsByNewest(catalog.runs, []), /missing from recencyRuns/);
});

test("prefs cookie round-trips the selection, drops unknown runs, and rejects garbage", () => {
  const { runs } = loadRunsCatalog(DASHBOARD_DIR);
  const chosen = runs.slice(-3).map((r) => r.id);
  const prefs = {
    selectedIds: chosen,
    colorSlots: { [chosen[0]]: 5, [chosen[1]]: 0, [chosen[2]]: 2 },
    baselineId: chosen[1],
    mode: "best_kl" as const,
    smoothWindow: 50,
    includeStep0: true,
    showCeiling: true,
    dark: true,
  };
  const encoded = encodePrefsCookie(prefs);
  assert.match(encoded, /^[A-Za-z0-9_-]+$/, "cookie value must be cookie-safe base64url");
  assert.ok(encoded.length < 3500, `cookie too large: ${encoded.length}`);
  assert.deepEqual(decodePrefsCookie(encoded, runs), prefs);
  assert.equal(prefsCookieWantsDark(encoded), true);

  // A deleted run disappears and a full selection stays within MAX_COMPARE_RUNS
  const withStale = encodePrefsCookie({ ...prefs, selectedIds: ["local/gone", ...chosen], baselineId: "local/gone" });
  const decoded = decodePrefsCookie(withStale, runs);
  assert.ok(decoded);
  assert.deepEqual(decoded.selectedIds, chosen);
  assert.equal(decoded.baselineId, defaultPrefs(runs).baselineId);
  const full = encodePrefsCookie({
    ...prefs,
    selectedIds: runs.slice(0, MAX_COMPARE_RUNS + 2).map((r) => r.id),
    colorSlots: {},
  });
  const fullDecoded = decodePrefsCookie(full, runs);
  assert.ok(fullDecoded);
  assert.equal(fullDecoded.selectedIds.length, Math.min(MAX_COMPARE_RUNS, runs.length));
  assert.equal(new Set(Object.values(fullDecoded.colorSlots)).size, fullDecoded.selectedIds.length);

  for (const bad of [undefined, "", "not base64 !!", encodePrefsCookie(prefs).slice(0, 10)]) {
    assert.equal(decodePrefsCookie(bad, runs), null);
  }
  assert.equal(prefsCookieWantsDark("garbage"), false);

  const legacy = decodeLegacyPrefs(
    JSON.stringify({ selectedIds: chosen, colorSlots: prefs.colorSlots, baselineId: null, mode: "latest" }),
    runs,
  );
  assert.ok(legacy);
  assert.deepEqual(legacy.selectedIds, chosen);
  assert.equal(legacy.baselineId, null);
  assert.equal(legacy.mode, "latest");
  assert.equal(decodeLegacyPrefs("{oops", runs), null);
});

// ---------------------------------------------------------------------------
// Per-persona loading
// ---------------------------------------------------------------------------

const W20_RUN_ID =
  "local/explore/het-r2-ablation/03-het-r2-exact-w20-k1234/lr1e-05_ep1_full_k1-2-3-4_het_r2_exact_w20/rms_scaled_r2_w20";

function runDirFor(id: string): string {
  const slash = id.indexOf("/");
  const root = resolveRunRoots(DASHBOARD_DIR).find((r) => r.label === id.slice(0, slash));
  assert.ok(root, `No run root for ${id}`);
  return path.join(root.path, id.slice(slash + 1));
}

test("parsePythonJson maps bare NaN/Infinity to null but keeps them inside strings", () => {
  const parsed = parsePythonJson(
    '{"a": NaN, "b": -Infinity, "c": Infinity, "label": "NaN \\"Infinity\\" ok", "d": [1, NaN]}',
  ) as Record<string, unknown>;
  assert.deepEqual(parsed, {
    a: null,
    b: null,
    c: null,
    label: 'NaN "Infinity" ok',
    d: [1, null],
  });
});

test("loadRunsPersonas extracts best/last by_attr and human split-half from het_eval", () => {
  const res = loadRunsPersonas([W20_RUN_ID], DASHBOARD_DIR);
  const p = res.series[W20_RUN_ID];
  assert.ok(p, "Expected the w20 run payload");
  assert.equal(p.error, null);
  assert.ok(p.hetEval?.best && p.hetEval.last && p.hetEval.step0);
  assert.equal(p.hetEval.best.step, 800);
  assert.equal(p.hetEval.last.step, 4650);

  // Spot value checked against diag_summary.json by hand.
  const shedGender = p.hetEval.best.benchmarks.shed2025.gender;
  assert.equal(shedGender.R2_het, -0.1251671891296775);
  assert.equal(shedGender.nQuestions, 114);
  assert.equal(p.humanSplitHalf.hints7_val20.political_ideology, 0.6184059417813582);

  // Every by_attr metric for both checkpoints and all three benchmarks matches the raw file.
  const diag = JSON.parse(
    fs.readFileSync(path.join(path.dirname(runDirFor(W20_RUN_ID)), "het_eval", "diag_summary.json"), "utf-8"),
  );
  for (const milestone of ["best", "last"] as const) {
    const raw = diag.models[`rms_scaled_r2_w20_${milestone}`].benchmarks;
    const cp: HetEvalAttrCheckpoint = p.hetEval[milestone]!;
    assert.deepEqual(Object.keys(cp.benchmarks).sort(), ["hints7_val20", "shed2025", "wvs7_val50"]);
    for (const [bench, benchVal] of Object.entries(raw) as [string, { by_attr: Record<string, Record<string, number>> }][]) {
      for (const [attr, m] of Object.entries(benchVal.by_attr)) {
        const got = cp.benchmarks[bench][attr];
        assert.equal(got.R2_het, m.R2_het, `${milestone} ${bench} ${attr} R2_het`);
        assert.equal(got.slope_s, m.slope_s);
        assert.equal(got.corr_rho, m.corr_rho);
        assert.equal(got.disp_ratio, m.disp_ratio);
      }
    }
  }
  for (const [bench, benchVal] of Object.entries(diag.human_split_half) as [string, { by_attr: Record<string, { R2_het_split_half: number }> }][]) {
    for (const [attr, v] of Object.entries(benchVal.by_attr)) {
      assert.equal(p.humanSplitHalf[bench][attr], v.R2_het_split_half);
    }
  }
});

test("loadRunsPersonas reads het_eval summaries that contain Python NaN tokens", () => {
  const catalog = loadRunsCatalog(DASHBOARD_DIR);
  const kRuns = catalog.runs.filter((r) => r.group === "k-ablation");
  assert.ok(kRuns.length > 0);
  const res = loadRunsPersonas(kRuns.map((r) => r.id), DASHBOARD_DIR);
  for (const r of kRuns) {
    const p = res.series[r.id];
    assert.equal(p.error, null, `${r.id}: ${p.error}`);
    assert.ok(p.hetEval?.best, `${r.id} should expose a best het_eval checkpoint`);
    // The catalog's best summary must load too (it previously failed on NaN silently).
    assert.ok(r.hetEvalBest, `${r.id} catalog hetEvalBest should not be null`);
  }
});

test("live per-attribute segments agree between val_history.csv and segments/step_*.csv", () => {
  const runDir = runDirFor(W20_RUN_ID);
  const fromHistory = parseLiveSegmentsFromValHistory(path.join(runDir, "val_history.csv"));
  const fromDir = parseLiveSegmentsFromDir(path.join(runDir, "segments"));
  assert.ok(fromHistory.length >= 20, `Expected >=20 live steps, got ${fromHistory.length}`);
  assert.deepEqual(
    fromHistory.map((s) => s.step).filter((st) => fromDir.some((d) => d.step === st)).length > 0,
    true,
  );

  const step = fromHistory.find((s) => s.step === 800);
  const dirStep = fromDir.find((s) => s.step === 800);
  assert.ok(step && dirStep, "Expected step 800 in both sources");
  assert.deepEqual(Object.keys(step.validators).sort(), ["hints7_val20", "shed2025"]);
  for (const [validator, attrs] of Object.entries(step.validators)) {
    assert.deepEqual(Object.keys(attrs).sort(), Object.keys(dirStep.validators[validator]).sort());
    for (const [attr, a] of Object.entries(attrs)) {
      const b: LivePersonaAttr = dirStep.validators[validator][attr];
      assert.equal(a.nLevels, b.nLevels, `${validator} ${attr} levels`);
      for (const key of ["distKl", "contrastR", "contrastR2"] as const) {
        if (a[key] === null || b[key] === null) {
          assert.equal(a[key], b[key], `${validator} ${attr} ${key}`);
        } else {
          assert.ok(Math.abs(a[key]! - b[key]!) < 1e-9, `${validator} ${attr} ${key}`);
        }
      }
    }
  }
  // HINTS age has 6 levels; gender has 2 so Pearson r is undefined.
  assert.equal(step.validators.hints7_val20.age.nLevels, 6);
  assert.equal(step.validators.hints7_val20.gender.contrastR, null);
  assert.notEqual(step.validators.hints7_val20.gender.contrastR2, null);
});

test("runs without diag_summary.json still expose live per-attribute data", (t) => {
  const catalog = loadRunsCatalog(DASHBOARD_DIR);
  const candidates = catalog.runs.filter(
    (r) =>
      r.validators.includes("hints7_val20") &&
      !fs.existsSync(path.join(path.dirname(runDirFor(r.id)), "het_eval", "diag_summary.json")),
  );
  if (candidates.length === 0) {
    t.skip("every HINTS run already has het_eval");
    return;
  }
  const res = loadRunsPersonas(candidates.map((r) => r.id), DASHBOARD_DIR);
  for (const r of candidates) {
    const p = res.series[r.id];
    assert.equal(p.error, null);
    assert.equal(p.hetEval, null);
    assert.equal(p.live.source, "val_history");
    assert.ok(p.live.steps.length > 0, `${r.id} should have live steps`);
    const last = p.live.steps[p.live.steps.length - 1];
    assert.ok(last.validators.hints7_val20 && last.validators.shed2025);
  }
});

test("aggregateAttrLevels is reference-invariant and drops torn trailing val_history rows", () => {
  const levels = [
    { humanPosition: 0.4, modelPosition: 0.45, distKl: 0.1 },
    { humanPosition: 0.5, modelPosition: 0.5, distKl: 0.2 },
    { humanPosition: 0.7, modelPosition: 0.6, distKl: 0.3 },
  ];
  const agg = aggregateAttrLevels(levels);
  // Centered human: [-0.1333, -0.0333, 0.1667]; centered model: [-0.0667, -0.0167, 0.0833]
  assert.equal(agg.nLevels, 3);
  assert.ok(Math.abs(agg.distKl! - 0.2) < 1e-12);
  assert.ok(Math.abs(agg.contrastR! - 1) < 1e-9);
  assert.ok(Math.abs(agg.contrastR2! - 0.75) < 1e-9);
  const shifted = aggregateAttrLevels(levels.map((l) => ({ ...l, humanPosition: l.humanPosition + 1 })));
  assert.ok(Math.abs(shifted.contrastR2! - agg.contrastR2!) < 1e-9);

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "persona-live-"));
  const csvPath = path.join(dir, "val_history.csv");
  const header = ["step"];
  for (const lvl of ["a", "b", "c/d"]) {
    for (const m of ["dist_kl", "human_position", "model_position"]) header.push(`"v/segment/x=${lvl}/${m}"`);
  }
  fs.writeFileSync(
    csvPath,
    `${header.join(",")}\n0,0.1,0.4,0.45,0.2,0.5,0.5,0.3,0.7,0.6\n200,0.1,0.4,0.4`,
  );
  const steps = parseLiveSegmentsFromValHistory(csvPath);
  fs.rmSync(dir, { recursive: true });
  assert.equal(steps.length, 1, "torn trailing row must be dropped");
  assert.equal(steps[0].validators.v.x.nLevels, 3);
  assert.ok(Math.abs(steps[0].validators.v.x.contrastR2! - 0.75) < 1e-9);
});

test("loadRunsPersonas exposes the human split-half ceiling of the live segment metrics", () => {
  const p = loadRunsPersonas([W20_RUN_ID], DASHBOARD_DIR).series[W20_RUN_ID];
  assert.equal(p.error, null);
  const raw = JSON.parse(
    fs.readFileSync(
      path.join(path.dirname(runDirFor(W20_RUN_ID)), "het_eval", "human_segment_split_half.json"),
      "utf-8",
    ),
  );
  assert.deepEqual(Object.keys(p.humanLiveSplitHalf).sort(), ["hints7_val20", "shed2025"]);
  for (const [validator, bench] of Object.entries(raw.benchmarks as Record<string, { by_attr: object }>)) {
    for (const [attr, v] of Object.entries(bench.by_attr as Record<string, Record<string, number | null>>)) {
      assert.equal(p.humanLiveSplitHalf[validator][attr].contrastR2, v.segment_r2_split_half);
      assert.equal(p.humanLiveSplitHalf[validator][attr].contrastR, v.contrast_r_split_half);
    }
  }
  // Two-level attributes have no contrast r, for humans as for models.
  assert.equal(p.humanLiveSplitHalf.shed2025.gender.contrastR, null);
  assert.ok(p.humanLiveSplitHalf.shed2025.age.contrastR! > 0.9);
});
