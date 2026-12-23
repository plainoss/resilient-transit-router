// Run: node --experimental-strip-types --test web-app/tests/utils.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  canceledTimeFlags,
  classifyTransitProduct,
  compareItinerariesByTime,
  connectionOkColor,
  hasUnabsorbedChronicTrain,
  legResidualOverrun,
  okToneClass,
  transferRiskAssessment,
} from '../src/utils.ts';

function makeLeg(overrides = {}) {
  return {
    trip_id: 't1',
    raw_trip_id: 't1',
    route_short: 'ICE 47',
    train_cat: 'ICE',
    is_long_distance: true,
    from_id: 's1',
    from_name: 'Mannheim Hbf',
    to_id: 's2',
    to_name: 'Stuttgart Hbf',
    dep_min: 600,
    arr_min: 640,
    live_delay_min: null,
    live_dep_delay_min: null,
    is_ml_forecast: true,
    live_canceled: false,
    expected_arr_delay_min: 0,
    p_delay_gt5: 0.1,
    p_delay_gt15: 0.02,
    p_cancel: 0,
    arr_delay_pmf: [],
    to_bottleneck_added_delay: 0,
    to_station_rho: 0,
    is_bottleneck_hub: false,
    ...overrides,
  };
}

function makeTransfer(overrides = {}) {
  return {
    station_id: 's2',
    station_name: 'Stuttgart Hbf',
    scheduled_buffer_min: 34,
    effective_buffer_min: 21,
    min_transfer_min: 7,
    max_catch_delay_min: 14,
    catch_prob: 0.85,
    fallbacks: [],
    ...overrides,
  };
}

function makeItinerary(overrides = {}) {
  const leg0 = makeLeg();
  const leg1 = makeLeg({ trip_id: 't2', route_short: 'RE 1', train_cat: 'RE', dep_min: 674, arr_min: 730 });
  const tn0 = makeTransfer();
  return {
    id: 'it_test',
    dep_min: 600,
    scheduled_arr_min: 730,
    scheduled_duration_min: 130,
    scheduled_wait_min: 34,
    transfers: 1,
    legs: [leg0, leg1],
    transfer_nodes: [tn0],
    origin_cancel_fallbacks: [],
    bottleneck_warnings: [],
    metrics: {
      has_forecast: true,
      expected_arr_min: 740,
      expected_duration_min: 140,
      p10_duration_min: 130,
      p50_duration_min: 136,
      p80_duration_min: 145,
      p90_duration_min: 155,
      p95_duration_min: 165,
      p90_arr_min: 755,
      cvar90_duration_min: 170,
      cvar90_arr_min: 770,
      entropic_score_min: 142,
      delta_vs_fastest_min: 0,
      prob_within_fastest_20m: 0.85,
      prob_on_time_10m: 0.8,
      prob_on_time_15m: 0.84,
      prob_arrive_by_deadline: null,
      prob_no_missed_transfer: 0.82,
      prob_zugbindung_lifted_20m: 0.1,
      prob_fahrgastrechte_60m: 0.01,
      is_pareto_optimal: true,
      is_fsd_dominated: false,
      fsd_dominated_by: null,
      arrival_peaks: [],
    },
    score: 142,
    ...overrides,
  };
}

test('B-HEUR1: legResidualOverrun does not double-count live_delay_min already in effective_buffer_min', () => {
  // M1 reproducer: +13m live arrival delay already baked into effective_buffer_min=21;
  // total expected arrival delay vs schedule is +19m -> residual overrun is +6m, even when
  // is_delayed_earlier_catch is false.
  const lg = makeLeg({
    live_delay_min: 13,
    expected_arr_delay_min: 19,
    is_delayed_earlier_catch: false,
  });
  assert.equal(legResidualOverrun(lg), 6);

  // Delayed-earlier-catch with live_dep_delay_min fallback
  const delayedCatchLeg = makeLeg({
    live_delay_min: null,
    live_dep_delay_min: 10,
    expected_arr_delay_min: 14,
    is_delayed_earlier_catch: true,
  });
  assert.equal(legResidualOverrun(delayedCatchLeg), 4);
});

test('B-HEUR1: M1 reproducer (85% catch, 82% on plan) is never rated bad or painted red', () => {
  const leg0 = makeLeg({
    live_delay_min: 13,
    expected_arr_delay_min: 19,
    is_delayed_earlier_catch: false,
  });
  const tn0 = makeTransfer({
    scheduled_buffer_min: 34,
    effective_buffer_min: 21,
    min_transfer_min: 7,
    catch_prob: 0.85,
  });
  const it = makeItinerary({
    legs: [leg0, makeLeg({ trip_id: 't2', route_short: 'MEX 12', dep_min: 674, arr_min: 730 })],
    transfer_nodes: [tn0],
  });

  const risk85 = transferRiskAssessment(it, tn0, 0);
  assert.equal(risk85.level, 'good');
  assert.equal(hasUnabsorbedChronicTrain(it), false);

  const tn849 = { ...tn0, catch_prob: 0.849 };
  const it849 = { ...it, transfer_nodes: [tn849] };
  assert.equal(transferRiskAssessment(it849, tn849, 0).level, 'mid');

  const okClr = connectionOkColor(it);
  assert.equal(okClr, 'var(--good)');
  assert.equal(okToneClass(okClr), 'tone-good');
});

test('B-HEUR1: healthy MC catch_prob (>= 0.80) overrides skewed point-estimate heuristics', () => {
  // Even if expected_arr_delay_min (mean of a skewed tail) exceeds puf, or live delay eats scheduled buffer
  // when walk floor / holding yields catch_prob = 0.82, never rate 'bad' or paint 82% on-plan red.
  const leg0 = makeLeg({ live_delay_min: 10, expected_arr_delay_min: 24 });
  const tn0 = makeTransfer({
    scheduled_buffer_min: 14,
    effective_buffer_min: 4,
    min_transfer_min: 6,
    catch_prob: 0.82,
  });
  const it = makeItinerary({
    legs: [leg0, makeLeg({ trip_id: 't2', dep_min: 654, arr_min: 730 })],
    transfer_nodes: [tn0],
  });

  const risk = transferRiskAssessment(it, tn0, 0);
  assert.notEqual(risk.level, 'bad');
  assert.equal(risk.level, 'mid');
  assert.equal(hasUnabsorbedChronicTrain(it), false);
  assert.equal(connectionOkColor(it), 'var(--good)');
});

test('transferRiskAssessment uses fbLaterMin for fallback penalty instead of wait_added_min', () => {
  const tn = makeTransfer({
    catch_prob: 0.65,
    fallbacks: [
      {
        trigger_label: 'miss',
        next_trip_id: 'fb1',
        next_route_short: 'ICE 49',
        next_dep_min: 720,
        wait_added_min: 10,
        scheduled_final_arr_min: 790,
        expected_final_arr_min: 795,
        expected_added_delay_min: 12,
        later_than_plan_min: 60,
        trigger_prob: 0.35,
        joint_prob: 0.35,
        min_trigger_delay_min: 15,
        max_trigger_delay_min: 120,
        catch_prob: 1.0,
        expected_trigger_arr_min: 660,
        missed_route_short: 'RE 1',
        missed_dep_min: 674,
        fallback_legs: [],
      },
    ],
  });
  const it = makeItinerary({ scheduled_arr_min: 730, transfer_nodes: [tn] });
  const risk = transferRiskAssessment(it, tn, 0);
  assert.equal(risk.level, 'bad');
  assert.equal(risk.reason, 'tight · fallback +60m later');
});

test('connectionOkColor uses neutral muted tone when forecast is unavailable', () => {
  const tn = makeTransfer({ catch_prob: null });
  const it = makeItinerary({
    transfer_nodes: [tn],
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: false,
      prob_no_missed_transfer: null,
    },
  });
  assert.equal(transferRiskAssessment(it, tn, 0).level, 'none');
  const clr = connectionOkColor(it);
  assert.equal(clr, 'var(--muted)');
  assert.equal(okToneClass(clr), 'tone-neutral');
});

test('B-CANCEL1: canceledTimeFlags only strikes departure when leg 0 is canceled', () => {
  const leg0 = makeLeg({ live_canceled: false });
  const leg1 = makeLeg({ trip_id: 't2', live_canceled: true });
  assert.deepEqual(
    canceledTimeFlags(makeItinerary({ is_canceled: true, legs: [leg1, leg0] })),
    { strikeDep: true, strikeArr: true }
  );
  assert.deepEqual(
    canceledTimeFlags(makeItinerary({ is_canceled: true, legs: [leg0, leg1] })),
    { strikeDep: false, strikeArr: true }
  );
  assert.deepEqual(
    canceledTimeFlags(makeItinerary({ is_canceled: false, legs: [leg0, makeLeg({ trip_id: 't2' })] })),
    { strikeDep: false, strikeArr: false }
  );
});

test('B-CANCEL1: compareItinerariesByTime places viable rows before canceled rows at equal dep_min', () => {
  const canceledEarlierArr = makeItinerary({
    id: 'it_cancel',
    dep_min: 1151,
    scheduled_arr_min: 1270,
    is_canceled: true,
  });
  const viableLaterArr = makeItinerary({
    id: 'it_viable',
    dep_min: 1151,
    scheduled_arr_min: 1331,
    is_canceled: false,
  });
  const earlierDep = makeItinerary({
    id: 'it_early',
    dep_min: 1140,
    scheduled_arr_min: 1260,
    is_canceled: false,
  });
  const sorted = [canceledEarlierArr, viableLaterArr, earlierDep].sort(compareItinerariesByTime);
  assert.deepEqual(
    sorted.map((x) => x.id),
    ['it_early', 'it_viable', 'it_cancel']
  );
});

test('Slice 3: classifyTransitProduct handles THA, ECM, FV, EST, WB, and IRX', () => {
  assert.equal(classifyTransitProduct('THA 9400', 'THA'), 'ice');
  assert.equal(classifyTransitProduct('EST 9000', 'EST'), 'ice');
  assert.equal(classifyTransitProduct('WB 900', 'WB'), 'ice');
  assert.equal(classifyTransitProduct('ECM 1', 'ECM'), 'ic');
  assert.equal(classifyTransitProduct('FV 82', 'FV'), 'ic');
  assert.equal(classifyTransitProduct('82', 'FV'), 'ic');
  assert.equal(classifyTransitProduct('IRX 100', 'IRX'), 'ic');
  // Existing regional prefixes stay regional.
  assert.equal(classifyTransitProduct('IRE 1', 'IRE'), 're');
});
