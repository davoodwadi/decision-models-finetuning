import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";

import { parseCsvText, parseNullableNumber } from "./csv.ts";
import { loadRunsCatalog, loadRunsSeries, smoothAndDownsampleSteps } from "./runs.ts";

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
