// Run: node --experimental-strip-types --test web-app/tests/forecast.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  FORECAST_WARMING_BANNER,
  fbLaterMin,
  fmtLater,
  fmtOpensIn,
  forecastLabel,
  horizonNoticeText,
  legNoLiveText,
  uncoveredMass,
} from '../src/forecast.ts';

test('fmtOpensIn formats minutes, hours, days (>=48h) and clamps negatives', () => {
  assert.equal(fmtOpensIn(0), '0m');
  assert.equal(fmtOpensIn(35), '35m');
  assert.equal(fmtOpensIn(60), '1h');
  assert.equal(fmtOpensIn(892), '14h 52m');
  assert.equal(fmtOpensIn(1465), '24h 25m');
  assert.equal(fmtOpensIn(2880), '2d');
  assert.equal(fmtOpensIn(3000), '2d 2h');
  assert.equal(fmtOpensIn(7320), '5d 2h');
  assert.equal(fmtOpensIn(-5), '0m');
});

test('forecastLabel never says a bare "No forecast" when the server explains why', () => {
  const beyond = forecastLabel({ forecast_status: 'beyond_horizon', forecast_opens_in_min: 892 });
  assert.equal(beyond.hasMetrics, false);
  assert.equal(beyond.short, 'Forecast in 14h 52m');
  assert.match(beyond.long, /Too early/);

  const done = forecastLabel({ forecast_status: 'completed' });
  assert.equal(done.short, 'Already ran');
  assert.match(done.long, /already run/);

  for (const s of ['in_progress', 'not_covered', 'partial', 'model_unavailable']) {
    const l = forecastLabel({ forecast_status: s });
    assert.notEqual(l.short, 'No forecast', s);
    assert.equal(l.hasMetrics, false, s);
  }
  assert.equal(forecastLabel({ forecast_status: 'full' }).hasMetrics, true);
});

test('forecastLabel falls back to the generic text only for servers without forecast_status', () => {
  const legacy = forecastLabel({ metrics: { has_forecast: false } });
  assert.equal(legacy.status, 'unknown');
  assert.equal(legacy.short, 'No forecast');
  assert.equal(legacy.hasMetrics, false);
  assert.equal(forecastLabel({ metrics: { has_forecast: true } }).hasMetrics, true);
});

test('forecastLabel distinguishes schedule-only future ML forecasts from live forecasts', () => {
  const futureMl = forecastLabel({
    forecast_status: 'full',
    metrics: { has_forecast: true },
    legs: [{ is_telemetry_missing: true }, { is_telemetry_missing: true }],
  });
  assert.equal(futureMl.hasMetrics, true);
  assert.equal(futureMl.short, 'Forecast');
  assert.match(futureMl.long, /schedule-based/i);
  assert.doesNotMatch(futureMl.long, /^Live forecast available/i);

  const liveMixed = forecastLabel({
    forecast_status: 'full',
    metrics: { has_forecast: true },
    legs: [{ is_telemetry_missing: false }, { is_telemetry_missing: true }],
  });
  assert.equal(liveMixed.long, 'Live forecast available.');
});

test('forecastLabel treats metrics.has_forecast === true as hasMetrics even if forecast_status is partial or withheld', () => {
  for (const s of ['partial', 'completed', 'beyond_horizon', 'in_progress', 'not_covered', 'model_unavailable']) {
    const l = forecastLabel({ forecast_status: s, metrics: { has_forecast: true } });
    assert.equal(l.hasMetrics, true, s);
    assert.equal(l.status, 'full', s);
    assert.doesNotMatch(l.long, /not shown/i, s);
    assert.notEqual(l.short, 'Partial forecast', s);
  }
});

test('legNoLiveText does not claim an average for legs without an ML forecast', () => {
  assert.equal(legNoLiveText({ is_ml_forecast: true }, 0), 'No live · on time avg');
  assert.equal(legNoLiveText({ is_ml_forecast: true }, 3), 'No live · +3m avg');
  assert.equal(legNoLiveText({ is_ml_forecast: false, forecast_reason: 'completed' }, 0), 'No live · already ran');
  assert.equal(
    legNoLiveText({ is_ml_forecast: false, forecast_reason: 'beyond_horizon' }, 0),
    'No live · forecast opens later'
  );
  assert.equal(legNoLiveText({ is_ml_forecast: false }, 0), 'No live data');
});

test('fallback "later" uses one reference: scheduled fallback arrival minus Plan A arrival', () => {
  // Screenshot case: Plan A arrives 18:10 (1090), ICE 47 fallback arrives 19:10 (1150).
  const fb = { scheduled_final_arr_min: 1150, later_than_plan_min: 60 };
  assert.equal(fbLaterMin(fb, 1090), 60);
  assert.equal(fmtLater(60), '+60m later');
  // Plan A with a live-delayed catch (reference moves to the live arrival).
  assert.equal(fbLaterMin(fb, 1105), 45);
  // Older server without the scheduled arrival: use the server number.
  assert.equal(fbLaterMin({ later_than_plan_min: 30 }, 1090), 30);
  assert.equal(fbLaterMin({}, 1090), null);
  assert.equal(fmtLater(0), 'Same arrival');
  assert.equal(fmtLater(-4), '4m earlier');
});

test('uncoveredMass reports the probability not covered by listed scenarios', () => {
  assert.ok(Math.abs(uncoveredMass([0.08, 0.89, 0.01]) - 0.02) < 1e-12);
  assert.equal(uncoveredMass([0.6, 0.6]), 0);
  assert.equal(uncoveredMass([]), 1);
  assert.equal(uncoveredMass([Number.NaN, 0.5]), 0.5);
});

test('forecastLabel and legNoLiveText handle warming status cleanly instead of No forecast', () => {
  const warming = forecastLabel({ forecast_status: 'warming' });
  assert.equal(warming.status, 'warming');
  assert.equal(warming.hasMetrics, false);
  assert.equal(warming.short, 'Warming up');
  assert.match(warming.long, /still computing/i);
  assert.equal(legNoLiveText({ is_ml_forecast: false, forecast_reason: 'warming' }, 0), 'No live · forecast warming up');
  assert.match(FORECAST_WARMING_BANNER, /Warming up forecasts/i);
});

test('horizonNoticeText qualifies earliest departure when opens_in_min varies across rows', () => {
  assert.equal(
    horizonNoticeText({
      orderedCount: 5,
      beyondHorizonCount: 5,
      partialCount: 0,
      minOpensInMin: 1465,
      maxOpensInMin: 1518,
    }),
    'Forecast opens in ~24h 25m for the earliest covered departure — live odds only cover the next hours.'
  );
  assert.equal(
    horizonNoticeText({
      orderedCount: 2,
      beyondHorizonCount: 2,
      partialCount: 0,
      minOpensInMin: 1465,
      maxOpensInMin: 1465,
    }),
    'Forecast opens in ~24h 25m — live odds only cover the next hours.'
  );
});
