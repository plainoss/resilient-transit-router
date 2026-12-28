// Run: node --experimental-strip-types --test web-app/tests/utils.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  applyFrozenAndPrependedOrder,
  applyOptimisticSimCancel,
  boardingExitLabel,
  boardingTierLabel,
  buildCascadeScenarios,
  buildMiniCascadeBranches,
  canceledReasonCopy,
  canceledTimeFlags,
  classifyTransitProduct,
  compareItinerariesByBest,
  compareItinerariesByTime,
  computeTimeRangeLabel,
  computeTimelineTicks,
  computeWindowRanking,
  condenseSameDepartureRows,
  connectionOkColor,
  customWalkInfeasibleSummary,
  deadlineBannerState,
  computeRouteCoverTarget,
  computeMiniCascadeRowLayout,
  detailDroppedItineraryState,
  simulatedTransferGapMin,
  detailVerdict,
  displayEndpointName,
  displayLegEstArrDelay,
  isRawStationId,
  effectiveLegBoardingSuggestion,
  extractApiErrorMessage,
  fastestFilterLabel,
  fmtDbStatus,
  fmtTime,
  fmtTransferSpan,
  formatBoardingBucket,
  formatBoardingCloser,
  formatBoardingLabel,
  formatBoardingSavings,
  formatCondensedAlternativesSummary,
  formatFallbackTitle,
  formatFallbackWaitDelta,
  formatOverviewFallbackLabel,
  formatTrainLabel,
  cumulativeFallbackProb,
  cumulativeProbsByArrival,
  fmtScenarioProb,
  formatCascadeChipSub,
  formatCascadeProbLabel,
  hasMiniCascadeFor,
  hasUnabsorbedChronicTrain,
  isItineraryCanceled,
  isItineraryInProgress,
  isItineraryPast,
  isStayOnBoardFallback,
  isTightTransfer,
  isTransferWalkPending,
  itinPlanDur,
  itinTopDbDivergence,
  ledgerColumnLabels,
  legDbAgrees,
  legDbArrDelay,
  legDbDepDelay,
  legDbDiffers,
  legEstArrDelay,
  legEstDepDelay,
  legPortionWarningText,
  legResidualOverrun,
  legTrackChanged,
  liveBadgeState,
  matchesStationFilter,
  miniCascadeGapWidth,
  okToneClass,
  partitionAlternativesForFallback,
  pruneSlowerConnections,
  resetSearchToNow,
  resolveTopFallbackIndex,
  shallowSearchEqual,
  shortHubName,
  shouldResetHubWalkOnStep,
  shouldShowBoardingBadgeOnLeg,
  shouldShowGuidedCatchHint,
  shouldShowMiniCascadeGapLabel,
  simulatedLegDelayMin,
  topFallbackOf,
  transferRiskAssessment,
  truncationBannerText,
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

test('fmtTime formats +1d, +2d, +3d day rollovers dynamically', () => {
  assert.equal(fmtTime(1392), '23:12');
  assert.equal(fmtTime(1440), '+1d 00:00');
  assert.equal(fmtTime(1880), '+1d 07:20');
  assert.equal(fmtTime(2880), '+2d 00:00');
  assert.equal(fmtTime(4121), '+2d 20:41');
  assert.equal(fmtTime(4325), '+3d 00:05');
});

test('matchesStationFilter folds German umlauts and eszett in both directions', () => {
  assert.equal(matchesStationFilter('Würzburg Hbf', 'wurzburg'), true);
  assert.equal(matchesStationFilter('Würzburg Hbf', 'wuerzburg'), true);
  assert.equal(matchesStationFilter('Köln Hbf', 'koln'), true);
  assert.equal(matchesStationFilter('Köln Hbf', 'koeln'), true);
  assert.equal(matchesStationFilter('München Hbf', 'munchen'), true);
  assert.equal(matchesStationFilter('Düsseldorf Hbf', 'dusseldorf'), true);
  assert.equal(matchesStationFilter('Gießen Bahnhof', 'giessen'), true);
  assert.equal(matchesStationFilter('Hamburg Hbf', 'munich'), false);
});

test('extractApiErrorMessage turns raw API JSON into plain English', () => {
  assert.equal(
    extractApiErrorMessage(400, '{"error":"invalid_query","message":"invalid query request: origin and destination clusters must differ"}'),
    'Origin and destination must be different stations.'
  );
  assert.equal(
    extractApiErrorMessage(404, '{"error":"not_found","message":"unknown `from` station \\"zzzznotastation\\""}'),
    "We couldn't find the origin station “zzzznotastation”. Try choosing a station from the suggestions."
  );
  assert.equal(extractApiErrorMessage(500, '{"error":"internal"}'), "Couldn't load connections. Try again in a moment.");
});

test('computeTimelineTicks keeps 24h-52h spans readable without overlapping ticks', () => {
  for (const span of [180, 720, 1440, 1920, 3120]) {
    const desk = computeTimelineTicks(span, false);
    const mob = computeTimelineTicks(span, true);
    assert.ok(desk.length >= 2 && desk.length <= 8, `desktop ticks for ${span}: ${desk}`);
    assert.ok(mob.length >= 2 && mob.length <= 6, `mobile ticks for ${span}: ${mob}`);
    assert.equal(desk[0], 0);
  }
});

test('computeTimeRangeLabel uses true min/max departure regardless of sort order', () => {
  assert.equal(
    computeTimeRangeLabel([{ dep_min: 1350 }, { dep_min: 1293 }, { dep_min: 1404 }, { dep_min: 1380 }], 1290),
    '21:33–23:24'
  );
  assert.equal(computeTimeRangeLabel([], 540), '09:00');
});

test('isItineraryPast & computeWindowRanking never crown finished trips as Window best', () => {
  const pastIt = makeItinerary({ id: 'it_past', dep_min: 700, scheduled_arr_min: 900, forecast_status: 'completed' });
  const futureIt = makeItinerary({ id: 'it_future', dep_min: 1200, scheduled_arr_min: 1400 });
  assert.equal(isItineraryPast(pastIt, '2026-12-23', '2026-12-23', 1000), true);
  assert.equal(isItineraryPast(futureIt, '2026-12-23', '2026-12-23', 1000), false);
  const rank = computeWindowRanking([pastIt, futureIt], true, (x) => isItineraryPast(x, '2026-12-23', '2026-12-23', 1000));
  assert.equal(rank.bestInWinId, 'it_future');

  // Already-departed in-progress train (06:18-11:58 at 10:31) must not beat or dominate upcoming train.
  const runningIt = makeItinerary({ id: 'it_running', dep_min: 378, scheduled_arr_min: 718 });
  const leavingNow = makeItinerary({ id: 'it_now', dep_min: 630, scheduled_arr_min: 970 });
  const upcomingIt = makeItinerary({ id: 'it_upcoming', dep_min: 650, scheduled_arr_min: 990 });
  assert.equal(isItineraryInProgress(pastIt, '2026-12-25', '2026-12-25', 631), false);
  assert.equal(isItineraryInProgress(runningIt, '2026-12-25', '2026-12-25', 631), true);
  assert.equal(isItineraryInProgress(leavingNow, '2026-12-25', '2026-12-25', 631), false);
  assert.equal(isItineraryInProgress(runningIt, '2026-12-26', '2026-12-25', 631), false);
  const ipFn = (x) => isItineraryInProgress(x, '2026-12-25', '2026-12-25', 631);
  const pFn = (x) => isItineraryPast(x, '2026-12-25', '2026-12-25', 631);
  const ipRank = computeWindowRanking([runningIt, upcomingIt], true, pFn, ipFn);
  assert.equal(ipRank.arrivalDominatedBy.has('it_upcoming'), false);
  assert.equal(ipRank.bestInWinId, 'it_upcoming');
  const sortedIp = [runningIt, upcomingIt].sort((a, b) =>
    compareItinerariesByBest(a, b, {
      isPast: pFn,
      isInProgress: ipFn,
      arrivalDominatedBy: ipRank.arrivalDominatedBy,
      winScore: ipRank.winScore,
    })
  );
  assert.deepEqual(
    sortedIp.map((x) => x.id),
    ['it_upcoming', 'it_running']
  );
});

test('computeWindowRanking never lets unviable multi-transfer options beat or dominate viable ones', () => {
  // Rostock -> Hannover 2026-12-26 09:00 regression: 0% multi-transfer option (3h 48m)
  // must not beat viable 88% sibling (3h 49m) for Window best.
  const doomed = makeItinerary({
    id: 'it_hro_0pct',
    dep_min: 544,
    scheduled_arr_min: 743,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_duration_min: 228,
      cvar90_duration_min: 245,
      expected_arr_min: 772,
      cvar90_arr_min: 789,
      prob_no_missed_transfer: 0.0,
    },
  });
  const viable = makeItinerary({
    id: 'it_hro_88pct',
    dep_min: 544,
    scheduled_arr_min: 758,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_duration_min: 229,
      cvar90_duration_min: 246,
      expected_arr_min: 773,
      cvar90_arr_min: 790,
      prob_no_missed_transfer: 0.88,
    },
  });
  assert.equal(computeWindowRanking([doomed, viable], true).bestInWinId, 'it_hro_88pct');
  assert.equal(computeWindowRanking([doomed], true).bestInWinId, 'it_hro_0pct');

  // Earlier unviable decoy must not mark a later viable row as arrival-dominated.
  const earlierDoomed = makeItinerary({ ...doomed, id: 'it_earlier_doomed', dep_min: 543 });
  const domRank = computeWindowRanking([earlierDoomed, viable], true);
  assert.equal(domRank.arrivalDominatedBy.has('it_hro_88pct'), false);
  assert.equal(domRank.bestInWinId, 'it_hro_88pct');

  // Boundary (0.049 unviable vs 0.05 viable), direct (transfers === 0), and null/NaN stay eligible.
  const borderLow = makeItinerary({ ...doomed, id: 'it_0049', metrics: { ...doomed.metrics, prob_no_missed_transfer: 0.049 } });
  const borderOk = makeItinerary({ ...viable, id: 'it_0050', metrics: { ...viable.metrics, prob_no_missed_transfer: 0.05 } });
  assert.equal(computeWindowRanking([borderLow, borderOk], true).bestInWinId, 'it_0050');

  const directLow = makeItinerary({ ...doomed, id: 'it_direct', transfers: 0 });
  assert.equal(computeWindowRanking([directLow, viable], true).bestInWinId, 'it_direct');

  const nullProb = makeItinerary({ ...doomed, id: 'it_null', metrics: { ...doomed.metrics, prob_no_missed_transfer: null } });
  assert.equal(computeWindowRanking([nullProb, viable], true).bestInWinId, 'it_null');

  const nanProb = makeItinerary({ ...doomed, id: 'it_nan', metrics: { ...doomed.metrics, prob_no_missed_transfer: Number.NaN } });
  assert.equal(computeWindowRanking([nanProb, viable], true).bestInWinId, 'it_nan');

  // Sort: Best places viable Window best ahead of unviable multi-transfer rows with slightly lower winScore.
  const sorted = [doomed, viable].sort((a, b) =>
    compareItinerariesByBest(a, b, {
      isPast: () => false,
      arrivalDominatedBy: computeWindowRanking([doomed, viable], true).arrivalDominatedBy,
      winScore: computeWindowRanking([doomed, viable], true).winScore,
    })
  );
  assert.deepEqual(
    sorted.map((x) => x.id),
    ['it_hro_88pct', 'it_hro_0pct']
  );

  // Even a dominated viable row stays ahead of an unviable multi-transfer row in Sort: Best.
  const domViable = makeItinerary({ ...viable, id: 'it_viable_dom', dep_min: 550 });
  const mixedRank = computeWindowRanking([doomed, viable, domViable], true);
  const mixedSorted = [doomed, domViable, viable].sort((a, b) =>
    compareItinerariesByBest(a, b, {
      isPast: () => false,
      arrivalDominatedBy: mixedRank.arrivalDominatedBy,
      winScore: mixedRank.winScore,
    })
  );
  assert.deepEqual(
    mixedSorted.map((x) => x.id),
    ['it_hro_88pct', 'it_viable_dom', 'it_hro_0pct']
  );

  // Pass 101 SCH->BON regression: 16% trip (exp 172.2m, cvar 192.0m) must NOT arrival-dominate
  // or beat reliable 98.4% (exp 174.2m, cvar 186.3m) or 88.8% (exp 164.6m, cvar 215.5m).
  const low16 = makeItinerary({
    id: 'it_low_16',
    dep_min: 1031,
    scheduled_arr_min: 1150,
    transfers: 2,
    metrics: {
      has_forecast: true,
      expected_duration_min: 172.2,
      cvar90_duration_min: 192.0,
      expected_arr_min: 1203.2,
      cvar90_arr_min: 1223.0,
      prob_no_missed_transfer: 0.161,
    },
  });
  const safe98 = makeItinerary({
    id: 'it_safe_98',
    dep_min: 1038,
    scheduled_arr_min: 1210,
    transfers: 2,
    metrics: {
      has_forecast: true,
      expected_duration_min: 174.2,
      cvar90_duration_min: 186.3,
      expected_arr_min: 1212.2,
      cvar90_arr_min: 1224.3,
      prob_no_missed_transfer: 0.984,
    },
  });
  const fast89 = makeItinerary({
    id: 'it_fast_89',
    dep_min: 1055,
    scheduled_arr_min: 1210,
    transfers: 2,
    metrics: {
      has_forecast: true,
      expected_duration_min: 164.6,
      cvar90_duration_min: 215.5,
      expected_arr_min: 1219.6,
      cvar90_arr_min: 1270.5,
      prob_no_missed_transfer: 0.888,
    },
  });
  const sbPair = computeWindowRanking([low16, safe98], true);
  assert.equal(sbPair.arrivalDominatedBy.has('it_safe_98'), false);
  assert.equal(sbPair.bestInWinId, 'it_safe_98');
  const sbAll = computeWindowRanking([low16, safe98, fast89], true);
  assert.equal(sbAll.arrivalDominatedBy.get('it_fast_89')?.id, 'it_safe_98');
  assert.equal(sbAll.bestInWinId, 'it_safe_98');
});

test('computeWindowRanking suppresses Window best on unforecasted/partial rows and protects forecasted rows', () => {
  // Pass 120 FRA->ZRH 2026-12-27 regression: partial-horizon rows without combined forecast
  // must not receive a fake Window best badge (matches backend best_tradeoff_id: None).
  const partial2Tx = makeItinerary({
    id: 'it_e770f76107f2',
    dep_min: 710,
    scheduled_arr_min: 960,
    transfers: 2,
    forecast_status: 'partial',
    metrics: {
      has_forecast: false,
      expected_duration_min: null,
      cvar90_duration_min: null,
      expected_arr_min: null,
      cvar90_arr_min: null,
      prob_no_missed_transfer: null,
    },
  });
  const partial1Tx = makeItinerary({
    id: 'it_f6352cadfd33',
    dep_min: 890,
    scheduled_arr_min: 1140,
    transfers: 1,
    forecast_status: 'partial',
    metrics: {
      has_forecast: false,
      expected_duration_min: null,
      cvar90_duration_min: null,
      expected_arr_min: null,
      cvar90_arr_min: null,
      prob_no_missed_transfer: null,
    },
  });
  assert.equal(computeWindowRanking([partial2Tx, partial1Tx], true).bestInWinId, null);

  // Mixed window: an unforecasted row must neither win Window best nor arrival-dominate a forecasted row.
  const forecastedLater = makeItinerary({
    id: 'it_fc_later',
    dep_min: 720,
    scheduled_arr_min: 980,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_duration_min: 262,
      cvar90_duration_min: 278,
      expected_arr_min: 982,
      cvar90_arr_min: 998,
      prob_no_missed_transfer: 0.94,
    },
  });
  const mixed = computeWindowRanking([partial2Tx, forecastedLater], true);
  assert.equal(mixed.arrivalDominatedBy.has('it_fc_later'), false);
  assert.equal(mixed.bestInWinId, 'it_fc_later');

  // Equal winScore tie breaks in favor of fewer transfers before earlier departure.
  const twoTxTie = makeItinerary({
    id: 'it_tie_2tx',
    dep_min: 700,
    scheduled_arr_min: 900,
    transfers: 2,
    metrics: {
      has_forecast: true,
      expected_duration_min: 200,
      cvar90_duration_min: 200,
      expected_arr_min: 900,
      cvar90_arr_min: 900,
      prob_no_missed_transfer: 1,
    },
  });
  const oneTxTie = makeItinerary({
    id: 'it_tie_1tx',
    dep_min: 760,
    scheduled_arr_min: 960,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_duration_min: 200,
      cvar90_duration_min: 200,
      expected_arr_min: 960,
      cvar90_arr_min: 960,
      prob_no_missed_transfer: 1,
    },
  });
  const tieRank = computeWindowRanking([twoTxTie, oneTxTie], false);
  assert.equal(tieRank.bestInWinId, 'it_tie_1tx');
  const tieSorted = [twoTxTie, oneTxTie].sort((a, b) =>
    compareItinerariesByBest(a, b, {
      isPast: () => false,
      arrivalDominatedBy: tieRank.arrivalDominatedBy,
      winScore: tieRank.winScore,
    })
  );
  assert.deepEqual(
    tieSorted.map((x) => x.id),
    ['it_tie_1tx', 'it_tie_2tx']
  );
});

test('buildCascadeScenarios fixes catch copy and hides fake 0% fallback odds when beyond_horizon', () => {
  const tn = makeTransfer({
    catch_prob: null,
    fallbacks: [
      {
        trigger_label: 'miss',
        next_trip_id: 'fb1',
        next_route_short: 'IC 55',
        next_dep_min: 658,
        wait_added_min: 61,
        scheduled_final_arr_min: 1096,
        expected_final_arr_min: 1096,
        expected_added_delay_min: 61,
        later_than_plan_min: 61,
        trigger_prob: 0,
        joint_prob: 0,
        min_trigger_delay_min: 10,
        max_trigger_delay_min: 120,
        catch_prob: 1,
        expected_trigger_arr_min: 650,
        missed_route_short: 'ICE 10',
        missed_dep_min: 674,
        fallback_legs: [
          {
            trip_id: 'fb1',
            from_id: 's2',
            to_id: 's3',
            route_short: 'IC 55',
            from_name: 'Stuttgart Hbf',
            to_name: 'Ulm Hbf',
            dep_min: 658,
            arr_min: 1096,
          },
        ],
      },
    ],
  });
  const it = makeItinerary({
    forecast_status: 'beyond_horizon',
    transfer_nodes: [tn],
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: false,
      prob_no_missed_transfer: null,
    },
  });
  const scens = buildCascadeScenarios(it);
  assert.equal(scens[0].impact, 'Holds if you catch Stuttgart');
  assert.equal(scens[0].prob, '—');
  assert.equal(scens[1].prob, '—');
});

test('buildCascadeScenarios hides fake 0% / rare C0 odds on direct beyond_horizon train with origin_cancel_fallbacks', () => {
  const it = makeItinerary({
    transfers: 0,
    forecast_status: 'beyond_horizon',
    legs: [makeLeg({ p_cancel: 0 })],
    transfer_nodes: [],
    origin_cancel_fallbacks: [
      {
        trigger_label: 'If cancelled',
        next_trip_id: 'fb_ocf',
        next_route_short: 'ICE 99',
        next_dep_min: 660,
        wait_added_min: 60,
        scheduled_final_arr_min: 790,
        expected_final_arr_min: 790,
        expected_added_delay_min: 60,
        later_than_plan_min: 60,
        trigger_prob: 0,
        joint_prob: 0,
        min_trigger_delay_min: 0,
        max_trigger_delay_min: 0,
        catch_prob: 1,
        expected_trigger_arr_min: 600,
        missed_route_short: 'ICE 47',
        missed_dep_min: 600,
        fallback_legs: [
          {
            trip_id: 'fb_ocf',
            from_id: 's1',
            to_id: 's2',
            route_short: 'ICE 99',
            from_name: 'Mannheim Hbf',
            to_name: 'Stuttgart Hbf',
            dep_min: 660,
            arr_min: 790,
          },
        ],
      },
    ],
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: false,
      prob_no_missed_transfer: null,
    },
  });
  const scens = buildCascadeScenarios(it);
  const c0 = scens.find((s) => s.id === 'C0');
  assert.ok(c0);
  assert.equal(c0.prob, '—');
  assert.equal(c0.isRare, false);
});

test('buildCascadeScenarios renders Plan A as — (not 100%) on direct beyond_horizon train', () => {
  const it = makeItinerary({
    transfers: 0,
    forecast_status: 'beyond_horizon',
    legs: [makeLeg({ route_short: 'ICE 43', p_cancel: 0 })],
    transfer_nodes: [],
    origin_cancel_fallbacks: [
      {
        trigger_label: 'If cancelled',
        next_trip_id: 'fb_ocf',
        next_route_short: 'ICE 78',
        next_dep_min: 1037,
        wait_added_min: 17,
        scheduled_final_arr_min: 1280,
        expected_final_arr_min: 1280,
        expected_added_delay_min: 17,
        later_than_plan_min: 17,
        trigger_prob: 0,
        joint_prob: 0,
        min_trigger_delay_min: 0,
        max_trigger_delay_min: 0,
        catch_prob: 1,
        expected_trigger_arr_min: 1020,
        missed_route_short: 'ICE 43',
        missed_dep_min: 1020,
        fallback_legs: [
          {
            trip_id: 'fb_ocf',
            from_id: 's1',
            to_id: 's2',
            route_short: 'ICE 78',
            from_name: 'Köln Hbf',
            to_name: 'Hamburg Hbf',
            dep_min: 1037,
            arr_min: 1280,
          },
        ],
      },
    ],
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: false,
      prob_no_missed_transfer: null,
    },
  });
  const scens = buildCascadeScenarios(it);
  assert.equal(scens[0].id, 'A');
  assert.equal(scens[0].prob, '—');
  assert.equal(scens[1].id, 'C0');
  assert.equal(scens[1].prob, '—');
});

test('compareItinerariesByBest always places canceled and leg-canceled itineraries strictly after viable', () => {
  const canceledFlag = makeItinerary({
    id: 'it_canceled_flag',
    dep_min: 1315,
    scheduled_arr_min: 1500,
    is_canceled: true,
    score: 10,
  });
  const canceledLeg = makeItinerary({
    id: 'it_canceled_leg',
    dep_min: 1320,
    scheduled_arr_min: 1500,
    is_canceled: false,
    legs: [makeLeg({ live_canceled: false }), makeLeg({ trip_id: 't2', live_canceled: true })],
    score: 15,
  });
  const viableGood = makeItinerary({
    id: 'it_viable_good',
    dep_min: 1363,
    scheduled_arr_min: 1573,
    is_canceled: false,
    score: 210,
  });
  const viableDominated = makeItinerary({
    id: 'it_viable_dom',
    dep_min: 1400,
    scheduled_arr_min: 1680,
    is_canceled: false,
    score: 280,
  });
  assert.equal(isItineraryCanceled(canceledFlag), true);
  assert.equal(isItineraryCanceled(canceledLeg), true);
  assert.equal(isItineraryCanceled(viableGood), false);

  const dominated = new Set(['it_viable_dom']);
  const scores = new Map([
    ['it_canceled_flag', 10],
    ['it_canceled_leg', 15],
    ['it_viable_good', 210],
    ['it_viable_dom', 280],
  ]);
  const sorted = [canceledFlag, viableDominated, canceledLeg, viableGood].sort((a, b) =>
    compareItinerariesByBest(a, b, {
      isPast: () => false,
      isLate: (x) => x.id === 'it_viable_dom',
      arrivalDominatedBy: dominated,
      winScore: (x) => scores.get(x.id) ?? 999,
    })
  );
  assert.deepEqual(
    sorted.map((x) => x.id),
    ['it_viable_good', 'it_viable_dom', 'it_canceled_flag', 'it_canceled_leg']
  );

  // computeWindowRanking also excludes leg-canceled rows
  const rank = computeWindowRanking([canceledLeg, viableGood], true);
  assert.equal(rank.bestInWinId, 'it_viable_good');
});

test('deadlineBannerState returns no_forecast when prob_arrive_by_deadline is null across all rows', () => {
  const rowOnTime = makeItinerary({
    id: 'it_ontime',
    scheduled_arr_min: 600,
    metrics: { ...makeItinerary().metrics, has_forecast: false, prob_arrive_by_deadline: null },
  });
  const rowLate = makeItinerary({
    id: 'it_late',
    scheduled_arr_min: 780,
    metrics: { ...makeItinerary().metrics, has_forecast: false, prob_arrive_by_deadline: null },
  });
  assert.deepEqual(deadlineBannerState(750, [rowOnTime, rowLate]), {
    kind: 'no_forecast',
    cutoffMin: 750,
  });

  const rowUnlikely = makeItinerary({
    id: 'it_unlikely',
    scheduled_arr_min: 780,
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_arrive_by_deadline: 0.01 },
  });
  assert.deepEqual(deadlineBannerState(750, [rowUnlikely]), {
    kind: 'impossible',
    cutoffMin: null,
  });

  const rowPossible = makeItinerary({
    id: 'it_ok',
    scheduled_arr_min: 690,
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_arrive_by_deadline: 0.85 },
  });
  assert.deepEqual(deadlineBannerState(750, [rowPossible, rowUnlikely]), {
    kind: 'ok',
    cutoffMin: 750,
  });
});

test('liveBadgeState shows Scheduled / Forecast only on future dates instead of Offline', () => {
  const futureNone = {
    date_str: '2026-12-24',
    feed_timestamp: 0,
    total_entities: 0,
    matched_trips: 0,
    delayed_trips: 0,
    canceled_trips: 0,
    last_refresh_source: 'none',
    simulated_trip_ids: [],
  };
  const nowMs = Date.UTC(2026, 11, 23, 21, 0, 0);

  const sched = liveBadgeState({
    live: futureNone,
    routeDate: '2026-12-24',
    hasForecast: false,
    sims: 0,
    nowMs,
    todayISO: '2026-12-23',
  });
  assert.equal(sched.kind, 'scheduled');
  assert.equal(sched.fullLabel, 'Scheduled');

  const pastEmpty = liveBadgeState({
    live: { ...futureNone, date_str: '2026-12-23' },
    routeDate: '2026-12-23',
    hasForecast: false,
    sims: 0,
    nowMs: Date.UTC(2026, 11, 24, 0, 20, 0),
    todayISO: '2026-12-24',
  });
  assert.equal(pastEmpty.kind, 'scheduled');
  assert.equal(pastEmpty.fullLabel, 'Scheduled');
  assert.match(pastEmpty.popoverSummary, /Past schedule/);

  const fcOnly = liveBadgeState({
    live: futureNone,
    routeDate: '2026-12-24',
    hasForecast: true,
    sims: 0,
    nowMs,
    todayISO: '2026-12-23',
  });
  assert.equal(fcOnly.kind, 'forecast_only');
  assert.equal(fcOnly.fullLabel, 'Forecast only');

  const todayOutage = liveBadgeState({
    live: { ...futureNone, date_str: '2026-12-23' },
    routeDate: '2026-12-23',
    hasForecast: false,
    sims: 0,
    nowMs,
    todayISO: '2026-12-23',
  });
  assert.equal(todayOutage.kind, 'offline');
  assert.equal(todayOutage.fullLabel, 'Offline');

  const liveOk = liveBadgeState({
    live: {
      ...futureNone,
      date_str: '2026-12-23',
      matched_trips: 1200,
      delayed_trips: 34,
      feed_timestamp: Math.floor(nowMs / 1000) - 20,
      last_refresh_source: 'live:openboards',
    },
    sims: 0,
    nowMs,
    todayISO: '2026-12-23',
  });
  assert.equal(liveOk.kind, 'live');
  assert.equal(liveOk.fullLabel, '34 delayed');

  // Stale today live overlay must never masquerade as live delays on a future-date view.
  const crossDayStale = liveBadgeState({
    live: {
      ...futureNone,
      date_str: '2026-12-23',
      matched_trips: 11800,
      delayed_trips: 1671,
      feed_timestamp: Math.floor(nowMs / 1000) - 10,
      last_refresh_source: 'live:openboards+siri+gtfs-rt',
    },
    routeDate: '2026-12-25',
    searchDate: '2026-12-25',
    hasForecast: false,
    sims: 0,
    nowMs,
    todayISO: '2026-12-23',
  });
  assert.equal(crossDayStale.kind, 'scheduled');
  assert.equal(crossDayStale.fullLabel, 'Scheduled');
});

test('transferRiskAssessment labels canceled onward train cleanly instead of likely miss', () => {
  const leg0 = makeLeg({ live_canceled: false });
  const leg1 = makeLeg({ trip_id: 't2', live_canceled: true });
  const tn0 = makeTransfer({ scheduled_buffer_min: 209, effective_buffer_min: 209, min_transfer_min: 7, catch_prob: 0 });
  const it = makeItinerary({ is_canceled: true, legs: [leg0, leg1], transfer_nodes: [tn0] });
  const risk = transferRiskAssessment(it, tn0, 0);
  assert.equal(risk.level, 'bad');
  assert.equal(risk.reason, 'Canceled onward train');
});

test('legTrackChanged respects per-endpoint flags without false-highlighting unchanged endpoint', () => {
  assert.deepEqual(legTrackChanged({ track_changed: true, dep_track_changed: true }), {
    dep: true,
    arr: false,
  });
  assert.deepEqual(legTrackChanged({ track_changed: true, arr_track_changed: true }), {
    dep: false,
    arr: true,
  });
  assert.deepEqual(
    legTrackChanged({ track_changed: true, dep_track_changed: true, arr_track_changed: true }),
    { dep: true, arr: true }
  );
  assert.deepEqual(legTrackChanged({ track_changed: true }), { dep: true, arr: true });
  assert.deepEqual(legTrackChanged({ track_changed: false }), { dep: false, arr: false });
  assert.deepEqual(legTrackChanged(null), { dep: false, arr: false });
});

test('topFallbackOf picks the highest-probability fallback across all entries on a transfer node', () => {
  const rb38 = {
    trigger_label: 'miss',
    next_trip_id: 'fb_rb38',
    next_route_short: 'RB 38',
    next_dep_min: 500,
    wait_added_min: 10,
    expected_final_arr_min: 513,
    expected_added_delay_min: 10,
    trigger_prob: 0.08,
    joint_prob: 0.08,
    min_trigger_delay_min: 5,
    max_trigger_delay_min: 15,
    catch_prob: 1,
    expected_trigger_arr_min: 495,
    missed_route_short: 'S 6',
    missed_dep_min: 498,
    fallback_legs: [],
  };
  const s12 = {
    ...rb38,
    next_trip_id: 'fb_s12',
    next_route_short: 'S 12',
    next_dep_min: 507,
    expected_final_arr_min: 520,
    trigger_prob: 0.3,
    joint_prob: 0.3,
  };
  const it = makeItinerary({ transfer_nodes: [makeTransfer({ fallbacks: [rb38, s12] })] });
  const top = topFallbackOf(it);
  assert.ok(top);
  assert.equal(top.next_route_short, 'S 12');
  assert.equal(top.joint_prob, 0.3);
});

test('ledgerColumnLabels uses Sched copy when no live DB telemetry is present', () => {
  assert.deepEqual(ledgerColumnLabels(false), {
    leftCol: 'Sched',
    keyHint: 'Sched left · Est if ≠',
  });
  assert.deepEqual(ledgerColumnLabels(true), {
    leftCol: 'DB',
    keyHint: 'DB left · Est if ≠',
  });
  assert.deepEqual(ledgerColumnLabels(false, true), {
    leftCol: 'Sim',
    keyHint: 'What-if · Est if ≠',
  });
  assert.deepEqual(ledgerColumnLabels(true, true), {
    leftCol: 'DB/Sim',
    keyHint: 'DB/Sim left · Est if ≠',
  });
});

test('detailVerdict avoids crowning single-row refetches and low-reliability Pareto rows', () => {
  const best = makeItinerary({
    id: 'it_best',
    transfers: 0,
    metrics: { ...makeItinerary().metrics, is_pareto_optimal: true, delta_vs_fastest_min: 0 },
  });
  const riskyPareto = makeItinerary({
    id: 'it_risky',
    transfers: 1,
    metrics: {
      ...makeItinerary().metrics,
      is_pareto_optimal: true,
      prob_no_missed_transfer: 0.54,
      delta_vs_fastest_min: 8,
    },
  });
  const safePareto = makeItinerary({
    id: 'it_safe',
    transfers: 1,
    metrics: {
      ...makeItinerary().metrics,
      is_pareto_optimal: true,
      prob_no_missed_transfer: 0.88,
      delta_vs_fastest_min: 12,
    },
  });

  // Single re-fetched row: never crowned against itself
  assert.equal(detailVerdict(best, { itineraries: [best], best_tradeoff_id: 'it_best' }, false, ''), null);

  // Full multi-option list
  const list = { itineraries: [best, riskyPareto, safePareto], best_tradeoff_id: 'it_best' };
  assert.equal(detailVerdict(best, list, false, '')?.text, 'Best trade-off · fastest overall');
  assert.equal(detailVerdict(riskyPareto, list, false, ''), null);
  assert.equal(detailVerdict(safePareto, list, false, '')?.text, 'Top trade-off');

  // Past or already-departed in-progress connections suppress winner badges, while keeping deadline warnings
  assert.equal(detailVerdict(best, list, false, '', { isInProgress: true }), null);
  assert.equal(detailVerdict(safePareto, list, false, '', { isPast: true }), null);
  assert.equal(detailVerdict(best, list, true, '12:00', { isInProgress: true })?.text, 'Cannot arrive by 12:00');
  assert.equal(detailVerdict(safePareto, list, true, '12:00', { isPast: true })?.text, 'Cannot arrive by 12:00');
});

test('legDb*/legEst* delays and fmtDbStatus preserve signed early RT offsets and normalize -0', () => {
  const earlyLeg = makeLeg({
    live_delay_min: -7.2,
    live_dep_delay_min: -2.6,
    expected_arr_delay_min: -7.0,
    expected_dep_delay_min: null,
    live_canceled: false,
    is_telemetry_missing: false,
  });
  assert.equal(legDbArrDelay(earlyLeg), -7);
  assert.equal(legDbDepDelay(earlyLeg), -3);
  assert.equal(legEstArrDelay(earlyLeg), -7);
  assert.equal(legEstDepDelay(earlyLeg), -3);
  assert.equal(legDbAgrees(earlyLeg), true);
  assert.equal(legDbDiffers(earlyLeg), false);
  assert.equal(fmtDbStatus(-7), '-7m');
  assert.equal(fmtDbStatus(0), 'on time');
  assert.equal(fmtDbStatus(4), '+4m');
  assert.equal(legDbArrDelay({ ...earlyLeg, live_canceled: true }), null);
  assert.equal(legDbDepDelay({ ...earlyLeg, is_telemetry_missing: true }), null);

  // -0 rounding normalization
  const nearZero = makeLeg({
    live_delay_min: -0.3,
    live_dep_delay_min: -0.4,
    expected_arr_delay_min: -0.2,
    expected_dep_delay_min: -0.1,
    live_canceled: false,
    is_telemetry_missing: false,
  });
  assert.equal(Object.is(legDbArrDelay(nearZero), 0), true);
  assert.equal(Object.is(legDbDepDelay(nearZero), 0), true);
  assert.equal(Object.is(legEstArrDelay(nearZero), 0), true);
  assert.equal(Object.is(legEstDepDelay(nearZero), 0), true);
  assert.equal(fmtDbStatus(-0.3), 'on time');

  // Early DB (-7) vs model predicting scheduled (0) truthfully diverges
  const earlyVsModel = makeLeg({
    route_short: 'ICE 573',
    live_delay_min: -7.0,
    expected_arr_delay_min: 0.0,
    live_canceled: false,
    is_telemetry_missing: false,
  });
  assert.equal(legDbAgrees(earlyVsModel), false);
  assert.equal(legDbDiffers(earlyVsModel), true);
  const div = itinTopDbDivergence(makeItinerary({ legs: [earlyVsModel] }));
  assert.deepEqual(div, { route: 'ICE 573', dbArrD: -7, estArrD: 0 });
});

test('buildCascadeScenarios aligns direct single-leg Plan A expArrMin with hero expected_arr_min', () => {
  const it = makeItinerary({
    id: 'it_451fda68d9c1',
    dep_min: 541,
    scheduled_arr_min: 806,
    scheduled_duration_min: 265,
    transfers: 0,
    legs: [
      makeLeg({
        route_short: 'ICE 25',
        dep_min: 541,
        arr_min: 806,
        live_delay_min: null,
        live_arr_delay_min: null,
        expected_arr_delay_min: 6.98375,
      }),
    ],
    transfer_nodes: [],
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 812.3366,
      expected_duration_min: 271.3366,
      prob_no_missed_transfer: 1,
    },
  });
  const scens = buildCascadeScenarios(it);
  assert.equal(scens[0].id, 'A');
  assert.equal(scens[0].expArrMin, 812);
});

test('displayLegEstArrDelay floors simulated what-if delay without touching real forecasts', () => {
  const simLeg = makeLeg({
    trip_id: '1404w',
    live_dep_delay_min: 15,
    live_arr_delay_min: 15,
    live_delay_min: 15,
    expected_arr_delay_min: 1.85675,
  });
  // From simOverrides
  const d1 = simulatedLegDelayMin(simLeg, { '1404w': { delayMin: 15, canceled: false } }, []);
  assert.equal(d1, 15);
  assert.equal(displayLegEstArrDelay(simLeg, { simDelayMin: d1 }), 15);

  // From live.simulated_trip_ids fallback
  const d2 = simulatedLegDelayMin(simLeg, {}, ['1404w']);
  assert.equal(d2, 15);
  assert.equal(displayLegEstArrDelay(simLeg, { simDelayMin: d2 }), 15);

  // Real non-simulated leg stays completely untouched
  assert.equal(simulatedLegDelayMin(simLeg, {}, []), null);
  assert.equal(displayLegEstArrDelay(simLeg, { simDelayMin: null }), 2);

  // Single-leg direct hero alignment still preserved
  const directLeg = makeLeg({ arr_min: 806, expected_arr_delay_min: 6.98375 });
  assert.equal(
    displayLegEstArrDelay(directLeg, {
      simDelayMin: null,
      isSingleDirectNoDb: true,
      heroExpectedArrMin: 812.3366,
    }),
    6
  );
});

test('fastestFilterLabel never prints All loaded when truncated', () => {
  assert.equal(fastestFilterLabel(true, 0, false), 'Fastest');
  assert.equal(fastestFilterLabel(true, 5, true), 'Fastest (5 hidden)');
  assert.equal(fastestFilterLabel(false, 0, false), 'Showing all');
  assert.equal(fastestFilterLabel(false, 4, false), 'Showing all (+4)');
  assert.equal(fastestFilterLabel(false, 0, true), 'All in window');
  assert.equal(fastestFilterLabel(false, 4, true), 'All in window (+4)');
  assert.doesNotMatch(fastestFilterLabel(false, 0, true), /All loaded/i);
});

test('customWalkInfeasibleSummary names the offending hub walk over the transfer gap', () => {
  const tn = makeTransfer({
    station_id: 'hh',
    station_name: 'Hamburg Hbf',
    override_key: 'hh',
    scheduled_buffer_min: 8,
    effective_buffer_min: 8,
  });
  const it = makeItinerary({ transfer_nodes: [tn] });
  assert.equal(
    customWalkInfeasibleSummary(it, { hh: { walkMin: 13, label: 'Hamburg' } }),
    'Hamburg 13m > 8m'
  );
  assert.equal(
    customWalkInfeasibleSummary(it, { other: { walkMin: 12, label: 'Lübeck' } }),
    'Lübeck 12m'
  );
});

test('formatTrainLabel deduplicates doubled cross-border category prefixes', () => {
  assert.equal(formatTrainLabel('IC IC', 'IC'), 'IC');
  assert.equal(formatTrainLabel('EC ECM', 'EC'), 'ECM');
  assert.equal(formatTrainLabel('11', 'ICE'), 'ICE 11');
  assert.equal(formatTrainLabel('ICE 11', 'ICE'), 'ICE 11');
  assert.equal(formatTrainLabel('RE1', 'RE'), 'RE1');
  assert.equal(formatTrainLabel('S3', 'S'), 'S3');
  assert.equal(formatTrainLabel('ICE ICE 11', 'ICE'), 'ICE 11');
  assert.equal(formatTrainLabel('EC EC8', 'EC'), 'EC8');
  assert.equal(formatTrainLabel('RE 1', 'RE'), 'RE 1');
  assert.equal(formatTrainLabel('IC 87', 'IC'), 'IC 87');
  assert.equal(formatTrainLabel('TGV 9552', 'FV'), 'TGV 9552');
  assert.equal(formatTrainLabel('RS4', 'REG'), 'RS4');
  assert.equal(formatTrainLabel('WB 962', 'FV'), 'WB 962');
  assert.equal(formatTrainLabel('RE1', 'REG'), 'RE1');
});

test('transferRiskAssessment uses sim tag instead of live for simulated incoming leg delays', () => {
  const leg0 = makeLeg({
    trip_id: 'fdss',
    route_short: 'RE2',
    train_cat: 'RE',
    live_delay_min: 15,
    expected_arr_delay_min: 15,
  });
  const tn0 = makeTransfer({
    scheduled_buffer_min: 17,
    effective_buffer_min: 2,
    min_transfer_min: 5,
    catch_prob: 0,
  });
  const it = makeItinerary({ legs: [leg0, makeLeg({ trip_id: 't2', route_short: 'RB77' })], transfer_nodes: [tn0] });

  const simRisk = transferRiskAssessment(it, tn0, 0, ['fdss']);
  assert.equal(simRisk.level, 'bad');
  assert.match(simRisk.reason, /RE2 sim \+15m breaks 17m gap/);

  const liveRisk = transferRiskAssessment(it, tn0, 0, []);
  assert.equal(liveRisk.level, 'bad');
  assert.match(liveRisk.reason, /RE2 live \+15m breaks 17m gap/);
});

test('truncationBannerText reconciles displayed count vs loaded count', () => {
  assert.equal(
    truncationBannerText(30, 40, 75),
    'Showing 30 connections (40 of 75 loaded) — narrow the time window or click '
  );
  assert.equal(
    truncationBannerText(1, 40, 75),
    'Showing 1 connection (40 of 75 loaded) — narrow the time window or click '
  );
  assert.equal(
    truncationBannerText(40, 40, 75),
    'Showing 40 of 75 connections — narrow the time window or click '
  );
  assert.equal(
    truncationBannerText(43, 106, 102),
    'Showing 43 connections (106 loaded) — narrow the time window or click '
  );
  assert.equal(
    truncationBannerText(106, 106, 102),
    'Showing 106 connections — narrow the time window or click '
  );
});

test('itinPlanDur preserves scheduled duration on live-delayed departure and uses live plan for delayed earlier catch', () => {
  const liveDelayed = makeItinerary({
    dep_min: 382,
    scheduled_dep_min: 382,
    scheduled_arr_min: 459,
    scheduled_duration_min: 77,
    effective_dep_min: 389,
    effective_duration_min: 70,
    has_delayed_earlier_catch: false,
  });
  assert.equal(itinPlanDur(liveDelayed), 77);

  const delayedCatch = makeItinerary({
    dep_min: 382,
    scheduled_arr_min: 459,
    scheduled_duration_min: 77,
    effective_duration_min: 62,
    has_delayed_earlier_catch: true,
  });
  assert.equal(itinPlanDur(delayedCatch), 62);

  const missingSchedDur = makeItinerary({
    dep_min: 382,
    scheduled_dep_min: 382,
    scheduled_arr_min: 459,
    scheduled_duration_min: undefined,
    effective_duration_min: 70,
    has_delayed_earlier_catch: false,
  });
  assert.equal(itinPlanDur(missingSchedDur), 77);
});

test('shallowSearchEqual detects Earlier winStart/winSpan updates and ignores omitted undefined keys', () => {
  const before = { from: 'Lübeck Hbf', to: 'Konstanz Bahnhof', time: '07:45', winStart: 465, winSpan: 564 };
  const afterEarlier = { from: 'Lübeck Hbf', to: 'Konstanz Bahnhof', time: '07:45', winStart: 345, winSpan: 684 };
  assert.equal(shallowSearchEqual(before, afterEarlier), false);

  const sameDifferentOrder = { winSpan: 684, time: '07:45', to: 'Konstanz Bahnhof', from: 'Lübeck Hbf', winStart: 345 };
  assert.equal(shallowSearchEqual(afterEarlier, sameDifferentOrder), true);

  assert.equal(
    shallowSearchEqual({ from: 'A', to: 'B', winStart: undefined }, { from: 'A', to: 'B' }),
    true
  );
  assert.equal(
    shallowSearchEqual({ from: 'A', to: 'B', winStart: 0 }, { from: 'A', to: 'B', winStart: undefined }),
    false
  );
});

test('boarding suggestion labels cover front/middle/back and never fabricate null sectors or coaches', () => {
  assert.equal(formatBoardingBucket('front'), 'Board front');
  assert.equal(formatBoardingBucket('middle'), 'Board middle');
  assert.equal(formatBoardingBucket('back'), 'Board back');

  const tierBNoRanges = {
    bucket: 'front',
    sector_range: null,
    coach_range: null,
    estimated_savings_m: 346,
    estimated_savings_sec: 346,
    tier: 'tier_b',
    confidence: 0.85,
    rationale: 'Stub-end head at Stuttgart Hbf',
  };
  const labelNoRanges = formatBoardingLabel(tierBNoRanges);
  assert.equal(labelNoRanges, 'Board front');
  assert.ok(!/sector/i.test(labelNoRanges));
  assert.ok(!/coach/i.test(labelNoRanges));

  assert.equal(
    formatBoardingLabel({ bucket: 'middle', sector_range: '  ', coach_range: undefined }),
    'Board middle'
  );
  assert.equal(
    formatBoardingLabel({ bucket: 'middle', sector_range: 'C–D', coach_range: null }),
    'Board middle · Sectors C–D'
  );
  assert.equal(
    formatBoardingLabel({ bucket: 'back', sector_range: 'E–G', coach_range: '12–14' }),
    'Board back · Sectors E–G · Coaches 12–14'
  );
});

test('formatBoardingSavings formats >= 60 s in minutes and < 60 s in seconds', () => {
  assert.equal(
    formatBoardingSavings({ estimated_savings_m: 346, estimated_savings_sec: 346 }),
    'saves ~346 m (~6 min)'
  );
  assert.equal(
    formatBoardingSavings({ estimated_savings_m: 72, estimated_savings_sec: 60 }),
    'saves ~72 m (~1 min)'
  );
  assert.equal(
    formatBoardingSavings({ estimated_savings_m: 50, estimated_savings_sec: 45 }),
    'saves ~50 m (~45 s)'
  );
});

test('boardingExitLabel and formatBoardingCloser match Android calm rail spine copy with word boundaries', () => {
  assert.equal(
    boardingExitLabel('Stuttgart Hbf is a terminus station (head concourse at buffer stop)'),
    'head concourse'
  );
  assert.equal(
    boardingExitLabel('Mannheim Hbf transfer central underpass is centrally positioned along the platform'),
    'central underpass'
  );
  assert.equal(boardingExitLabel('Front coaches exit directly to Vaihingen underpass.'), 'underpass');
  assert.equal(boardingExitLabel('Shortest walk to station overpass'), 'overpass');
  assert.equal(boardingExitLabel('Close to escalator at Vaihingen'), 'escalator');
  assert.equal(boardingExitLabel('Near elevator'), 'elevator');
  assert.equal(boardingExitLabel('Closest to stairs'), 'stairs');
  assert.equal(boardingExitLabel('Step-free ramp access'), 'ramp');
  assert.equal(boardingExitLabel('No portal keyword here'), 'exit');
  // Must match whole words so "trampoline" never matches "ramp"
  assert.equal(boardingExitLabel('Trampoline park complexity'), 'exit');

  assert.equal(
    formatBoardingCloser({
      estimated_savings_m: 317,
      estimated_savings_sec: 280,
      rationale: 'Mannheim Hbf central underpass',
    }),
    '317m closer to central underpass (~5 min)'
  );
  assert.equal(
    formatBoardingCloser({
      estimated_savings_m: 50,
      estimated_savings_sec: 45,
      rationale: 'Close to escalator',
    }),
    '50m closer to escalator (~45s)'
  );
});

test('isTightTransfer and shouldShowBoardingBadgeOnLeg show collapsed pills only on tight transfers', () => {
  const sug = {
    bucket: 'front',
    sector_range: 'A–C',
    coach_range: '21–24',
    estimated_savings_m: 200,
    estimated_savings_sec: 160,
    tier: 'tier_a',
    rationale: 'Closest to underpass',
  };
  const makeBaseIt = (tnOverrides = {}, legOverrides = {}) => ({
    id: 'it_tight_test',
    dep_min: 600,
    scheduled_arr_min: 700,
    transfers: 1,
    legs: [
      makeLeg({ trip_id: 't1', dep_min: 600, arr_min: 640, boarding_suggestion: sug, ...legOverrides }),
      makeLeg({ trip_id: 't2', dep_min: 650, arr_min: 700 }),
    ],
    transfer_nodes: [
      {
        station_id: 's_hub',
        station_name: 'Mannheim Hbf',
        scheduled_buffer_min: 10,
        effective_buffer_min: 10,
        min_transfer_min: 4,
        catch_prob: 0.87,
        fallbacks: [],
        ...tnOverrides,
      },
    ],
    metrics: {},
  });

  // Comfortable transfer (87% catch, +6m margin) stays calm when collapsed
  const comfortable = makeBaseIt({ catch_prob: 0.87 });
  assert.equal(isTightTransfer(comfortable, comfortable.transfer_nodes[0], 0), false);
  assert.equal(shouldShowBoardingBadgeOnLeg(comfortable, 0, sug), false);

  // Moderate transfer (78% >= 72%) stays calm when collapsed
  const moderate = makeBaseIt({ catch_prob: 0.78 });
  assert.equal(shouldShowBoardingBadgeOnLeg(moderate, 0, sug), false);

  // Borderline tight (< 72%) shows collapsed pill
  const tight71 = makeBaseIt({ catch_prob: 0.71 });
  assert.equal(shouldShowBoardingBadgeOnLeg(tight71, 0, sug), true);

  // Custom walk exceeding effective buffer shows collapsed pill
  assert.equal(shouldShowBoardingBadgeOnLeg(comfortable, 0, sug, 11), true);

  // Delayed earlier catch with >= 15% recovery miss risk shows collapsed pill
  const decRisky = makeBaseIt({ catch_prob: 0.80, is_delayed_earlier_catch: true, recovery_miss_prob: 0.20 });
  assert.equal(shouldShowBoardingBadgeOnLeg(decRisky, 0, sug), true);

  // No-forecast live broken transfer shows collapsed pill
  const noForecastBroken = makeBaseIt({ catch_prob: null, min_transfer_min: 5 }, { live_delay_min: 8 });
  assert.equal(shouldShowBoardingBadgeOnLeg(noForecastBroken, 0, sug), true);

  // No-forecast tight margin (effBuf - walk <= 2) shows collapsed pill
  const noForecastTight = makeBaseIt({ catch_prob: null, effective_buffer_min: 6, min_transfer_min: 4 });
  assert.equal(shouldShowBoardingBadgeOnLeg(noForecastTight, 0, sug), true);

  // Null suggestion never shows a badge
  assert.equal(shouldShowBoardingBadgeOnLeg(tight71, 0, null), false);
});

test('boardingTierLabel maps tier_a, tier_b, and tier_c cleanly', () => {
  assert.equal(boardingTierLabel('tier_a'), 'Live formation');
  assert.equal(boardingTierLabel('tier_b'), 'Stopping rule');
  assert.equal(boardingTierLabel('tier_c'), 'Layout prior');
});

test('legPortionWarningText shows neutral portion warning only when boarding_suggestion is absent and leg is active', () => {
  const warningLeg = makeLeg({
    boarding_suggestion: null,
    portion_warning: 'Train splits at Eutingen; board the section signed for Freudenstadt',
    live_canceled: false,
  });
  assert.equal(
    legPortionWarningText(warningLeg),
    'Train splits at Eutingen; board the section signed for Freudenstadt'
  );

  assert.equal(
    legPortionWarningText(
      makeLeg({
        boarding_suggestion: {
          bucket: 'front',
          estimated_savings_m: 145,
          estimated_savings_sec: 145,
          tier: 'tier_b',
          confidence: 0.8,
          rationale: 'Stub-end concourse',
          portion_note: 'Front unit continues to Horb',
        },
        portion_warning: 'Should be suppressed when boarding_suggestion exists',
        live_canceled: false,
      })
    ),
    null
  );

  // When boarding tips are toggled off, still surface portion_note / portion_warning as a safety alert.
  assert.equal(
    legPortionWarningText(
      makeLeg({
        boarding_suggestion: {
          bucket: 'front',
          estimated_savings_m: 145,
          estimated_savings_sec: 145,
          tier: 'tier_b',
          confidence: 0.8,
          rationale: 'Stub-end concourse',
          portion_note: 'Front unit continues to Horb',
        },
        portion_warning: 'Fallback split warning',
        live_canceled: false,
      }),
      false
    ),
    'Front unit continues to Horb'
  );
  assert.equal(
    legPortionWarningText(
      makeLeg({
        boarding_suggestion: {
          bucket: 'front',
          estimated_savings_m: 145,
          estimated_savings_sec: 145,
          tier: 'tier_b',
          confidence: 0.8,
          rationale: 'Stub-end concourse',
        },
        portion_warning: 'Fallback split warning',
        live_canceled: false,
      }),
      false
    ),
    'Fallback split warning'
  );

  assert.equal(
    legPortionWarningText(makeLeg({ boarding_suggestion: null, portion_warning: 'Train splits', live_canceled: true })),
    null
  );
  assert.equal(
    legPortionWarningText(makeLeg({ boarding_suggestion: null, portion_warning: '   ', live_canceled: false })),
    null
  );
});

test('shouldShowGuidedCatchHint enforces >1% gain, non-null suggestion, and is_user_override suppression', () => {
  const sug = {
    bucket: 'front',
    estimated_savings_m: 346,
    estimated_savings_sec: 346,
    tier: 'tier_b',
    confidence: 0.85,
    rationale: 'Stub-end concourse',
  };

  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: false,
        catch_prob: 0.72,
        guided_catch_prob: 0.89,
        boarding_suggestion: sug,
      })
    ),
    true
  );

  // Suppressed when user manually overrode walk time
  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: true,
        catch_prob: 0.72,
        guided_catch_prob: 0.89,
        boarding_suggestion: sug,
      })
    ),
    false
  );

  // Suppressed when gain <= 1%
  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: false,
        catch_prob: 0.85,
        guided_catch_prob: 0.86,
        boarding_suggestion: sug,
      })
    ),
    false
  );
  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: false,
        catch_prob: 0.85,
        guided_catch_prob: 0.85,
        boarding_suggestion: sug,
      })
    ),
    false
  );

  // Suppressed when boarding_suggestion or probabilities are absent
  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: false,
        catch_prob: 0.72,
        guided_catch_prob: 0.89,
        boarding_suggestion: null,
      })
    ),
    false
  );
  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: false,
        catch_prob: null,
        guided_catch_prob: 0.89,
        boarding_suggestion: sug,
      })
    ),
    false
  );
  assert.equal(
    shouldShowGuidedCatchHint(
      makeTransfer({
        is_user_override: false,
        catch_prob: 0.72,
        guided_catch_prob: null,
        boarding_suggestion: sug,
      })
    ),
    false
  );
});

test('effectiveLegBoardingSuggestion suppresses tip when leg or onward leg is canceled live or via what-if', () => {
  const sug = {
    bucket: 'middle',
    sector_range: 'B–D',
    coach_range: '3–5',
    estimated_savings_m: 93,
    estimated_savings_sec: 120,
    tier: 'tier_c',
    confidence: 0.6,
    rationale: 'Transfer underpass',
  };
  const legs = [
    makeLeg({ trip_id: 'ic56', boarding_suggestion: sug, live_canceled: false }),
    makeLeg({ trip_id: 'jn4b', boarding_suggestion: null, live_canceled: false }),
  ];

  assert.deepEqual(effectiveLegBoardingSuggestion(legs, 0, true, {}), sug);
  assert.equal(effectiveLegBoardingSuggestion(legs, 0, false, {}), null);
  assert.equal(effectiveLegBoardingSuggestion(legs, 0, true, { jn4b: { canceled: true } }), null);
  assert.equal(effectiveLegBoardingSuggestion(legs, 0, true, { ic56: { canceled: true } }), null);
  // Delay-only what-if does not suppress the suggestion
  assert.deepEqual(effectiveLegBoardingSuggestion(legs, 0, true, { jn4b: { canceled: false } }), sug);

  const liveCanceledNext = [
    makeLeg({ trip_id: 'ic56', boarding_suggestion: sug, live_canceled: false }),
    makeLeg({ trip_id: 'jn4b', boarding_suggestion: null, live_canceled: true }),
  ];
  assert.equal(effectiveLegBoardingSuggestion(liveCanceledNext, 0, true, {}), null);
});

test('canceledReasonCopy uses what-if simulation copy only when cancellation comes solely from simOverrides', () => {
  const simOnly = makeItinerary({
    canceled_reason: 'Canceled or skipped in live feed',
    legs: [
      makeLeg({ trip_id: 'ic56', live_canceled: false }),
      makeLeg({ trip_id: 'jn4b', live_canceled: true }),
    ],
  });
  assert.deepEqual(canceledReasonCopy(simOnly, { jn4b: { canceled: true } }), {
    label: 'Canceled in what-if simulation',
    title: 'Canceled in what-if simulation',
  });

  // Live-only cancellation keeps backend copy
  assert.deepEqual(canceledReasonCopy(simOnly, {}), {
    label: 'Canceled or skipped in live feed',
    title: 'Canceled or skipped in live feed',
  });

  // Mixed live + sim cancellation does not hide the real live cancellation
  const mixed = makeItinerary({
    canceled_reason: 'Canceled or skipped in live feed',
    legs: [
      makeLeg({ trip_id: 'ic56', live_canceled: true }),
      makeLeg({ trip_id: 'jn4b', live_canceled: true }),
    ],
  });
  assert.deepEqual(canceledReasonCopy(mixed, { jn4b: { canceled: true } }), {
    label: 'Canceled or skipped in live feed',
    title: 'Canceled or skipped in live feed',
  });

  // Default fallback when canceled_reason is absent
  assert.deepEqual(canceledReasonCopy({ canceled_reason: undefined, legs: [] }, {}), {
    label: 'Does not run as scheduled',
    title: 'Canceled in live feeds',
  });
});

test('pruneSlowerConnections keeps normal train when same-minute sibling is a delayed earlier catch', () => {
  const normal = makeItinerary({
    id: 'it_normal',
    dep_min: 500,
    scheduled_arr_min: 580,
    scheduled_duration_min: 80,
    effective_arr_min: 580,
    effective_duration_min: 80,
    has_delayed_earlier_catch: false,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 580,
      expected_duration_min: 80,
      cvar90_arr_min: 590,
      cvar90_duration_min: 90,
      prob_no_missed_transfer: 0.9,
    },
  });
  const lateCatch = makeItinerary({
    id: 'it_late_catch',
    dep_min: 500,
    scheduled_arr_min: 580,
    scheduled_duration_min: 80,
    effective_arr_min: 580,
    effective_duration_min: 80,
    has_delayed_earlier_catch: true,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 580,
      expected_duration_min: 80,
      cvar90_arr_min: 590,
      cvar90_duration_min: 90,
      prob_no_missed_transfer: 0.92,
    },
  });

  const res = pruneSlowerConnections([normal, lateCatch]);
  assert.deepEqual(
    res.kept.map((it) => it.id).sort(),
    ['it_late_catch', 'it_normal']
  );

  // Control: when both are normal same-minute duplicates, one is still pruned
  const normalDup = { ...lateCatch, id: 'it_normal_dup', has_delayed_earlier_catch: false };
  const control = pruneSlowerConnections([normal, normalDup]);
  assert.equal(control.kept.length, 1);
  assert.equal(control.hiddenBy.size, 1);

  // Same-minute 0% 3-transfer detour is pruned behind faster 75% 2-transfer sibling
  // even when a fallback/quantile artifact makes its CVaR90 much lower.
  const fast1611 = makeItinerary({
    id: 'it_fast_1611',
    dep_min: 971,
    scheduled_arr_min: 1090,
    scheduled_duration_min: 119,
    effective_arr_min: 1090,
    effective_duration_min: 119,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1114,
      expected_duration_min: 143,
      cvar90_arr_min: 1163,
      cvar90_duration_min: 192,
      prob_no_missed_transfer: 0.75,
    },
  });
  const dom0pct = makeItinerary({
    id: 'it_dom_0pct',
    dep_min: 971,
    scheduled_arr_min: 1126,
    scheduled_duration_min: 155,
    effective_arr_min: 1126,
    effective_duration_min: 155,
    transfers: 3,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1142,
      expected_duration_min: 171,
      cvar90_arr_min: 1135,
      cvar90_duration_min: 164,
      prob_no_missed_transfer: 0,
    },
  });
  const resDom = pruneSlowerConnections([dom0pct, fast1611]);
  assert.deepEqual(resDom.kept.map((x) => x.id), ['it_fast_1611']);
  assert.equal(resDom.hiddenBy.get('it_dom_0pct')?.witness.id, 'it_fast_1611');

  // Viable same-minute tail hedge (p_ok >= 5%, CVaR90 > 15m better) stays visible.
  const tailHedge = {
    ...fast1611,
    id: 'it_tail_hedge',
    scheduled_arr_min: 1095,
    scheduled_duration_min: 124,
    effective_arr_min: 1095,
    effective_duration_min: 124,
    metrics: {
      ...fast1611.metrics,
      expected_arr_min: 1116,
      expected_duration_min: 145,
      cvar90_arr_min: 1130,
      cvar90_duration_min: 159,
    },
  };
  const resHedge = pruneSlowerConnections([tailHedge, fast1611]);
  assert.equal(resHedge.kept.length, 2);

  // Regression: SCH-BON dep=705 — 0% 3-transfer detour (arr=886, fallback jitter exp=853.11)
  // must be pruned behind 96.1% 2-transfer sibling (arr=850, exp=853.89) in BOTH orders.
  const fast705 = {
    ...fast1611,
    id: 'it_52694219febe',
    dep_min: 705,
    scheduled_arr_min: 850,
    scheduled_duration_min: 145,
    effective_arr_min: 850,
    effective_duration_min: 145,
    transfers: 2,
    metrics: {
      ...fast1611.metrics,
      expected_arr_min: 853.89,
      expected_duration_min: 148.89,
      cvar90_arr_min: 872.57,
      cvar90_duration_min: 167.57,
      prob_no_missed_transfer: 0.961,
    },
  };
  const doomed705 = {
    ...fast705,
    id: 'it_7515139c88a3',
    scheduled_arr_min: 886,
    scheduled_duration_min: 181,
    effective_arr_min: 886,
    effective_duration_min: 181,
    transfers: 3,
    metrics: {
      ...fast705.metrics,
      expected_arr_min: 853.11,
      expected_duration_min: 148.11,
      cvar90_arr_min: 873.95,
      cvar90_duration_min: 168.95,
      prob_no_missed_transfer: 0,
    },
  };
  for (const pair of [[doomed705, fast705], [fast705, doomed705]]) {
    const r = pruneSlowerConnections(pair);
    assert.deepEqual(r.kept.map((x) => x.id), ['it_52694219febe']);
    assert.equal(r.hiddenBy.get('it_7515139c88a3')?.witness.id, 'it_52694219febe');
  }

  // Regression: SCH-BON 08:11 — 0% IC 2083->Horb->MEX14 (arr=646, tx=3) behind
  // 0% MEX14 direct (arr=610, tx=2) must be pruned despite <=5m fallback jitter.
  const fast491 = {
    ...fast705,
    id: 'it_646008acd490',
    dep_min: 491,
    scheduled_arr_min: 610,
    scheduled_duration_min: 119,
    effective_arr_min: 610,
    effective_duration_min: 119,
    metrics: {
      ...fast705.metrics,
      expected_arr_min: 656,
      expected_duration_min: 165,
      cvar90_arr_min: 670,
      cvar90_duration_min: 179,
      prob_no_missed_transfer: 0,
    },
  };
  const ic2083 = {
    ...fast491,
    id: 'it_1d3f9486135f',
    scheduled_arr_min: 646,
    scheduled_duration_min: 155,
    effective_arr_min: 646,
    effective_duration_min: 155,
    transfers: 3,
    metrics: {
      ...fast491.metrics,
      expected_arr_min: 655,
      expected_duration_min: 164,
      cvar90_arr_min: 672,
      cvar90_duration_min: 181,
    },
  };
  for (const pair of [[ic2083, fast491], [fast491, ic2083]]) {
    const r491 = pruneSlowerConnections(pair);
    assert.deepEqual(r491.kept.map((x) => x.id), ['it_646008acd490']);
  }

  // Guard: 0% sibling genuinely >5m faster in expected arrival via fallback stays visible.
  const genuinelyFaster = {
    ...doomed705,
    metrics: { ...doomed705.metrics, expected_arr_min: 845, expected_duration_min: 140 },
  };
  assert.equal(pruneSlowerConnections([genuinelyFaster, fast705]).kept.length, 2);

  // Guard: unforecasted (null) multi-transfer sibling must NOT receive the 5m jitter tolerance.
  const unfc705 = {
    ...fast705,
    id: 'it_unfc_705',
    transfers: 3,
    metrics: {
      has_forecast: false,
      expected_arr_min: null,
      expected_duration_min: null,
      cvar90_arr_min: null,
      cvar90_duration_min: null,
      prob_no_missed_transfer: null,
    },
  };
  assert.equal(pruneSlowerConnections([unfc705, fast705]).kept.length, 2);

  // HAN-ZUR Pass 83 repro: bestTradeoffId must survive Check 1 sameMinDup, and Check 2/3 must
  // not let a fragile later-departing train (dep_diff=60m > 45m) hide a far more reliable option.
  const bestF68 = makeItinerary({
    id: 'it_f6813e029875',
    dep_min: 713,
    scheduled_arr_min: 1200,
    scheduled_duration_min: 487,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_arr_min: 1206.95,
      cvar90_arr_min: 1240.34,
      expected_duration_min: 493.95,
      cvar90_duration_min: 527.34,
      prob_no_missed_transfer: 0.995,
    },
  });
  const faster84 = makeItinerary({
    id: 'it_84ad8ac4d24d',
    dep_min: 713,
    scheduled_arr_min: 1140,
    scheduled_duration_min: 427,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_arr_min: 1153.02,
      cvar90_arr_min: 1205.8,
      expected_duration_min: 440.02,
      cvar90_duration_min: 492.8,
      prob_no_missed_transfer: 0.978,
    },
  });
  assert.equal(
    pruneSlowerConnections([bestF68, faster84], { bestTradeoffId: 'it_f6813e029875' }).hiddenBy.has('it_f6813e029875'),
    false
  );
  const fragileA9 = makeItinerary({
    id: 'it_a9a948578d1c',
    dep_min: 773,
    scheduled_arr_min: 1200,
    scheduled_duration_min: 427,
    transfers: 2,
    metrics: {
      has_forecast: true,
      expected_arr_min: 1358.52,
      cvar90_arr_min: 2052.26,
      expected_duration_min: 585.52,
      cvar90_duration_min: 1279.26,
      prob_no_missed_transfer: 0.817,
    },
  });
  assert.equal(
    pruneSlowerConnections([bestF68, fragileA9]).hiddenBy.has('it_f6813e029875'),
    false
  );
  for (const triple of [
    [bestF68, faster84, fragileA9],
    [fragileA9, bestF68, faster84],
  ]) {
    assert.equal(
      pruneSlowerConnections(triple, { bestTradeoffId: 'it_f6813e029875' }).hiddenBy.has('it_f6813e029875'),
      false
    );
  }
  const earlierChk3 = makeItinerary({
    id: 'it_earlier_chk3',
    dep_min: 713,
    scheduled_arr_min: 1194,
    scheduled_duration_min: 481,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_arr_min: 1210,
      cvar90_arr_min: 1250,
      expected_duration_min: 497,
      cvar90_duration_min: 537,
      prob_no_missed_transfer: 0.98,
    },
  });
  const witnessChk3 = makeItinerary({
    id: 'it_witness_chk3',
    dep_min: 773,
    scheduled_arr_min: 1200,
    scheduled_duration_min: 427,
    transfers: 2,
    metrics: {
      has_forecast: true,
      expected_arr_min: 1225,
      cvar90_arr_min: 1300,
      expected_duration_min: 452,
      cvar90_duration_min: 527,
      prob_no_missed_transfer: 0.8,
    },
  });
  assert.equal(
    pruneSlowerConnections([earlierChk3, witnessChk3]).hiddenBy.has('it_earlier_chk3'),
    false
  );
  assert.equal(
    pruneSlowerConnections([{ ...bestF68, id: 'it_too_early', dep_min: 593 }, fragileA9]).hiddenBy.has('it_too_early'),
    true
  );
  const lowImpact = makeItinerary({
    id: 'it_low_impact',
    dep_min: 713,
    scheduled_arr_min: 1200,
    scheduled_duration_min: 487,
    transfers: 1,
    metrics: {
      has_forecast: true,
      expected_arr_min: 1223,
      cvar90_arr_min: 1290,
      expected_duration_min: 510,
      cvar90_duration_min: 577,
      prob_no_missed_transfer: 0.96,
    },
  });
  assert.equal(
    pruneSlowerConnections([lowImpact, witnessChk3]).hiddenBy.has('it_low_impact'),
    true
  );

  // Bondorf -> Schifferstadt 14:47 regression: later-scheduled safe 2-tx S2 sibling
  // stochastically dominates earlier-scheduled fragile 3-tx S6->RE4 and 0% S3 ghost
  // when fallback-blended expected arrival & CVaR90 are at least as good.
  const s2Safe = makeItinerary({
    id: 'it_s2_safe',
    dep_min: 887,
    scheduled_arr_min: 1035,
    effective_arr_min: 1035,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1035.6,
      cvar90_arr_min: 1039.1,
      expected_duration_min: 148.6,
      cvar90_duration_min: 152.1,
      prob_no_missed_transfer: 0.993,
    },
  });
  const s6Re4Tx3 = makeItinerary({
    id: 'it_s6_re4_tx3',
    dep_min: 887,
    scheduled_arr_min: 1024,
    effective_arr_min: 1024,
    transfers: 3,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1037.0,
      cvar90_arr_min: 1055.9,
      expected_duration_min: 150.0,
      cvar90_duration_min: 168.9,
      prob_no_missed_transfer: 0.421,
    },
  });
  const s3Ghost = makeItinerary({
    id: 'it_s3_ghost',
    dep_min: 887,
    scheduled_arr_min: 1006,
    effective_arr_min: 1006,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1033.6,
      cvar90_arr_min: 1055.6,
      expected_duration_min: 146.6,
      cvar90_duration_min: 168.6,
      prob_no_missed_transfer: 0.0,
    },
  });
  const bonPruned = pruneSlowerConnections([s3Ghost, s6Re4Tx3, s2Safe], {
    bestTradeoffId: 'it_s2_safe',
  });
  assert.equal(bonPruned.hiddenBy.has('it_s6_re4_tx3'), true);
  assert.equal(bonPruned.hiddenBy.has('it_s3_ghost'), true);
  assert.equal(bonPruned.hiddenBy.has('it_s2_safe'), false);

  // Genuine trade-off (18:17): faster 83.3% option survives beside safer 95.9%.
  const fast1817 = makeItinerary({
    id: 'it_fast_1817',
    dep_min: 1097,
    scheduled_arr_min: 1241,
    effective_arr_min: 1241,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1250.6,
      cvar90_arr_min: 1283.5,
      expected_duration_min: 153.6,
      cvar90_duration_min: 186.5,
      prob_no_missed_transfer: 0.833,
    },
  });
  const safe1817 = makeItinerary({
    id: 'it_safe_1817',
    dep_min: 1097,
    scheduled_arr_min: 1274,
    effective_arr_min: 1274,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 1277.5,
      cvar90_arr_min: 1294.0,
      expected_duration_min: 180.5,
      cvar90_duration_min: 197.0,
      prob_no_missed_transfer: 0.959,
    },
  });
  const tradePruned = pruneSlowerConnections([fast1817, safe1817]);
  assert.equal(tradePruned.kept.length, 2);

  // Unforecasted direct train (no delay/tail model) MUST NOT falsely prune a forecasted 1-tx sibling
  // via `sameMinStochDom` (even though its fallback cvar90 equals eff_arr_min and okProb = 1.0).
  const fc1tx = makeItinerary({
    id: 'it_fc_1tx',
    dep_min: 600,
    scheduled_arr_min: 660,
    effective_arr_min: 660,
    transfers: 1,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      expected_arr_min: 663.0,
      cvar90_arr_min: 670.0,
      expected_duration_min: 63.0,
      cvar90_duration_min: 70.0,
      prob_no_missed_transfer: 0.95,
    },
  });
  const unfcDirect = makeItinerary({
    id: 'it_unfc_direct',
    dep_min: 600,
    scheduled_arr_min: 663,
    effective_arr_min: 663,
    transfers: 0,
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: false,
      expected_arr_min: null,
      cvar90_arr_min: null,
      expected_duration_min: null,
      cvar90_duration_min: null,
      prob_no_missed_transfer: null,
    },
  });
  const unfcPruned = pruneSlowerConnections([fc1tx, unfcDirect]);
  assert.equal(unfcPruned.hiddenBy.has('it_fc_1tx'), false);
  assert.equal(unfcPruned.hiddenBy.has('it_unfc_direct'), false);

  // Duplicate canceled origin-leg itineraries (e.g. Bondorf 16:11 RE14a) collapse to 1
  // representative (lowest transfers, earliest scheduled arrival); downstream cancels stay.
  const mkCanc = (id, dep, arr, tx, l0Id, l0Canc) =>
    makeItinerary({
      id,
      dep_min: dep,
      scheduled_arr_min: arr,
      effective_arr_min: arr,
      transfers: tx,
      is_canceled: true,
      legs: [makeLeg({ trip_id: l0Id, live_canceled: l0Canc })],
    });
  const c1 = mkCanc('it_c1', 971, 1154, 3, 'kmq9', true);
  const c2 = mkCanc('it_c2', 971, 1126, 3, 'kmq9', true);
  const c3 = mkCanc('it_c3', 971, 1163, 3, 'kmq9', true);
  const cDown1 = mkCanc('it_d1', 971, 1140, 2, 'live_l0', false);
  const cDown2 = mkCanc('it_d2', 971, 1160, 2, 'live_l0', false);
  const cancPruned = pruneSlowerConnections([c1, c2, c3, cDown1, cDown2]);
  assert.equal(cancPruned.hiddenBy.has('it_c2'), false);
  assert.equal(cancPruned.hiddenBy.get('it_c1')?.witness.id, 'it_c2');
  assert.equal(cancPruned.hiddenBy.get('it_c3')?.witness.id, 'it_c2');
  assert.equal(cancPruned.hiddenBy.has('it_d1'), false);
  assert.equal(cancPruned.hiddenBy.has('it_d2'), false);
  assert.equal(cancPruned.kept.length, 3);
});

test('resetSearchToNow clears date/time/window fields while preserving corridor and preferences', () => {
  const input = {
    from: 'Lübeck Hbf',
    to: 'Konstanz Bahnhof',
    date: '2026-12-26',
    time: '18:00',
    timeMode: 'arr',
    winStart: 345,
    winSpan: 684,
    mode: 'sparpreis',
    transfers: 2,
    pace: 'relaxed3',
    sort: 'best',
    fastest: false,
    chart: true,
    shadows: true,
    sim: 'jn4b:15',
  };
  const next = resetSearchToNow(input);
  assert.deepEqual(next, {
    from: 'Lübeck Hbf',
    to: 'Konstanz Bahnhof',
    mode: 'sparpreis',
    transfers: 2,
    pace: 'relaxed3',
    sort: 'best',
    fastest: false,
    chart: true,
    shadows: true,
    sim: 'jn4b:15',
  });
  // Input object is not mutated
  assert.equal(input.date, '2026-12-26');
  assert.equal(input.winStart, 345);
});

test('applyOptimisticSimCancel immediately marks leg/itinerary canceled and clears boarding tips', () => {
  const sug = {
    bucket: 'front',
    sector_range: 'A–B',
    coach_range: '1–2',
    estimated_savings_m: 120,
    estimated_savings_sec: 110,
    tier: 'tier_a',
    confidence: 0.9,
    rationale: 'Underpass',
  };
  const base = makeItinerary({
    is_canceled: false,
    legs: [
      makeLeg({ trip_id: 'f6u7', route_short: 'S3', live_canceled: false, live_delay_min: 1 }),
      makeLeg({ trip_id: 'etje', route_short: 'ICE 11', live_canceled: false, boarding_suggestion: sug }),
    ],
  });
  const overlaid = applyOptimisticSimCancel(base, { f6u7: { canceled: true } });
  assert.equal(overlaid.is_canceled, true);
  assert.equal(overlaid.canceled_reason, 'Canceled in your what-if simulation.');
  assert.equal(overlaid.legs[0].live_canceled, true);
  assert.equal(overlaid.legs[0].live_delay_min, null);
  assert.equal(overlaid.legs[1].boarding_suggestion, null);
  // Original is untouched
  assert.equal(base.is_canceled, false);
  assert.equal(base.legs[1].boarding_suggestion, sug);
  // Delay-only override is a no-op
  assert.equal(applyOptimisticSimCancel(base, { f6u7: { canceled: false } }), base);
  // Canceling leg 0 also suppresses leg 1 via effectiveLegBoardingSuggestion
  assert.equal(effectiveLegBoardingSuggestion(base.legs, 1, true, { f6u7: { canceled: true } }), null);
});

test('formatFallbackTitle shows effective departure when delayed and shortHubName strips Bahnhof', () => {
  assert.equal(
    formatFallbackTitle({ next_route_short: 'ICE 47', next_dep_min: 656, next_eff_dep_min: 694 }, true),
    'ICE 47 ~11:34 (sched. 10:56)'
  );
  assert.equal(
    formatFallbackTitle({ next_route_short: 'ICE 47', next_dep_min: 656, next_eff_dep_min: 694 }, false),
    'ICE 47 ~11:34'
  );
  assert.equal(
    formatFallbackTitle({ next_route_short: 'ICE 42', next_dep_min: 693, next_eff_dep_min: 693 }, true),
    'ICE 42 11:33'
  );
  assert.equal(shortHubName('Schifferstadt, Bahnhof'), 'Schifferstadt');
  assert.equal(shortHubName('Konstanz Bahnhof'), 'Konstanz');
  assert.equal(shortHubName('Frankfurt(Main)Hbf'), 'Frankfurt');
  assert.equal(shortHubName('Freiburg (Breisgau) Hbf'), 'Freiburg');
  assert.equal(shortHubName('Freiburg(Breisgau)Hbf'), 'Freiburg');
  assert.equal(shortHubName('Freiburg (Breisgau)-Wiehre'), 'Freiburg-Wiehre');
  assert.equal(shortHubName('Freiburg (Breisgau), Süd'), 'Freiburg, Süd');
  assert.equal(shortHubName('Frankfurt (Main) Hbf, '), 'Frankfurt');
  assert.equal(shortHubName('Bondorf (b Herrenberg)'), 'Bondorf');
});

test('formatOverviewFallbackLabel uses scheduled fbLaterMin and labels diverging expected arrival', () => {
  const it = { has_delayed_earlier_catch: false, scheduled_arr_min: 876 }; // 14:36
  // Downstream miss tail pushes expected arrival to 18:40 while scheduled fallback is 16:36 (+120m)
  const fbTail = {
    next_route_short: 'RB58',
    scheduled_final_arr_min: 996, // 16:36 (+120m vs 14:36)
    expected_final_arr_min: 1120, // 18:40
    later_than_plan_min: 120,
  };
  assert.equal(
    formatOverviewFallbackLabel(it, 876, 669, fbTail, 0.79, true),
    'Fallback: 79% → 5h 27m (16:36, RB58, +120m later) · exp. ~18:40'
  );

  // When expected matches scheduled, no redundant exp. note is appended
  const fbExact = {
    next_route_short: 'ICE 42',
    scheduled_final_arr_min: 936, // 15:36 (+60m)
    expected_final_arr_min: 936,
    later_than_plan_min: 60,
  };
  assert.equal(
    formatOverviewFallbackLabel(it, 876, 669, fbExact, 0.25, false),
    '25% → 4h 27m (15:36, ICE 42, +60m later)'
  );
});

test('isRawStationId and displayEndpointName resolve opaque cluster IDs safely', () => {
  assert.equal(isRawStationId('e1:4030'), true);
  assert.equal(isRawStationId('  e1:1zgn  '), true);
  assert.equal(isRawStationId('E1:4030'), true);
  assert.equal(isRawStationId('de:08111:6118:1:1'), false);
  assert.equal(isRawStationId('8000105'), false);
  assert.equal(isRawStationId('e1:'), false);
  assert.equal(isRawStationId('S1: Berlin'), false);
  assert.equal(isRawStationId('Berlin Hbf'), false);
  assert.equal(isRawStationId(''), false);
  assert.equal(isRawStationId(null), false);
  assert.equal(isRawStationId(undefined), false);
  assert.equal(displayEndpointName('e1:4030', '  Berlin Hbf  '), 'Berlin Hbf');
  assert.equal(displayEndpointName('e1:4030', 'e1:4030'), 'e1:4030');
  assert.equal(displayEndpointName('e1:4030', ''), 'e1:4030');
  assert.equal(displayEndpointName('Berlin Hbf', 'Köln Hbf'), 'Berlin Hbf');
});

test('isStayOnBoardFallback detects same-trip fallbacks and labels clearly', () => {
  const inc = { trip_id: 're96_z7uj' };
  const sameNext = { next_trip_id: 're96_z7uj', fallback_legs: [] };
  const sameFirstLeg = { next_trip_id: 'other', fallback_legs: [{ trip_id: 're96_z7uj' }] };
  const diffFirstLeg = { next_trip_id: 're96_z7uj', fallback_legs: [{ trip_id: 's_123' }] };
  const diffTrip = { next_trip_id: 's_123', fallback_legs: [{ trip_id: 's_123' }] };
  assert.equal(isStayOnBoardFallback(inc, sameNext), true);
  assert.equal(isStayOnBoardFallback(inc, sameFirstLeg), true);
  assert.equal(isStayOnBoardFallback(inc, diffFirstLeg), false);
  assert.equal(isStayOnBoardFallback(inc, diffTrip), false);
  assert.equal(isStayOnBoardFallback({ trip_id: '' }, sameNext), false);
  assert.equal(isStayOnBoardFallback(undefined, sameNext), false);

  const itStay = {
    has_delayed_earlier_catch: false,
    scheduled_dep_min: 642,
    scheduled_arr_min: 752,
    transfers: 1,
    forecast_status: 'full',
    metrics: { has_forecast: true, prob_no_missed_transfer: 0.9 },
    legs: [
      { trip_id: 're96_z7uj', route_short: 'RE96', dep_min: 642, arr_min: 735, live_canceled: false },
      { trip_id: 's_742', route_short: 'S', dep_min: 742, arr_min: 752, live_canceled: false },
    ],
    transfer_nodes: [
      {
        station_name: 'Lindau-Insel',
        scheduled_buffer_min: 7,
        min_transfer_min: 4,
        catch_prob: 0.9,
        fallbacks: [
          {
            next_trip_id: 're96_z7uj',
            next_route_short: 'RE96',
            next_dep_min: 757,
            next_eff_dep_min: 757,
            missed_route_short: 'S',
            missed_dep_min: 742,
            scheduled_final_arr_min: 761,
            expected_final_arr_min: 761,
            later_than_plan_min: 9,
            trigger_prob: 0.1,
            joint_prob: 0.1,
            min_trigger_delay_min: 4,
            max_trigger_delay_min: 18,
            trigger_label: 'If +4..18m late',
            fallback_legs: [{ trip_id: 're96_z7uj', dep_min: 757, arr_min: 761, route_short: 'RE96' }],
          },
        ],
      },
    ],
  };
  assert.equal(topFallbackOf(itStay)?.incTripId, 're96_z7uj');
  const scens = buildCascadeScenarios(itStay);
  assert.equal(scens[1].title, 'Stay on board RE96 12:37');
  assert.match(scens[1].impact, /stay on board RE96 12:37/);

  assert.equal(
    formatFallbackTitle({ next_route_short: 'RE96', next_dep_min: 757 }, true, true),
    'Stay on board RE96 12:37'
  );
  assert.equal(
    formatFallbackTitle({ next_route_short: 'RE96', next_dep_min: 757, next_eff_dep_min: 760 }, true, true),
    'Stay on board RE96 ~12:40 (sched. 12:37)'
  );
  assert.equal(
    formatOverviewFallbackLabel(
      { has_delayed_earlier_catch: false, scheduled_arr_min: 752 },
      752,
      642,
      {
        next_route_short: 'RE96',
        scheduled_final_arr_min: 761,
        expected_final_arr_min: 761,
        later_than_plan_min: 9,
      },
      0.074,
      true,
      true
    ),
    'Fallback: 7% → 1h 59m (12:41, stay on board RE96, +9m later)'
  );
});

test('shouldResetHubWalkOnStep and isTransferWalkPending prevent stale default-override mismatch', () => {
  // Stepping back onto the hub default clears the override instead of pinning hub_walks=default
  // (which disables platform-delta and guided boarding odds in copula/MEAT).
  assert.equal(shouldResetHubWalkOnStep(7, 7), true);
  assert.equal(shouldResetHubWalkOnStep(6, 7), false);
  assert.equal(shouldResetHubWalkOnStep(9, 7), false);
  assert.equal(shouldResetHubWalkOnStep(7, null), false);

  // Default state
  const defTn = { min_transfer_min: 7, is_user_override: false };
  assert.equal(isTransferWalkPending(defTn, undefined, false), false);
  assert.equal(isTransferWalkPending(defTn, undefined, true), false);

  // Stepped 7 -> 9 (immediately pending during 250ms debounce before loading flips true)
  assert.equal(isTransferWalkPending(defTn, 9, false), true);
  assert.equal(isTransferWalkPending(defTn, 9, true), true);

  // Server replied for 9m override
  const ovTn = { min_transfer_min: 9, is_user_override: true };
  assert.equal(isTransferWalkPending(ovTn, 9, false), false);

  // Reset clicked (ovWalkMin removed, server still has is_user_override=true while loading)
  assert.equal(isTransferWalkPending(ovTn, undefined, true), true);
  // Never sticks forever if server still reports override after loading completes
  assert.equal(isTransferWalkPending(ovTn, undefined, false), false);

  // Same-minute override explicitly provided (e.g., from legacy localStorage)
  assert.equal(isTransferWalkPending(defTn, 7, true), true);
  assert.equal(isTransferWalkPending(defTn, 7, false), false);
});

test('detailDroppedItineraryState invalidates stale KPIs when what-if delay drops itinerary', () => {
  // Found or loading or no cached itinerary -> never flagged as dropped
  assert.equal(
    detailDroppedItineraryState({
      foundIt: true,
      loading: false,
      hasSameKeyCache: true,
      hasCustomWalks: false,
      hasSimCancel: false,
      hasSimDelay: true,
    }),
    'none'
  );
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: true,
      hasSameKeyCache: true,
      hasCustomWalks: false,
      hasSimCancel: false,
      hasSimDelay: true,
    }),
    'none'
  );
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: false,
      hasSameKeyCache: false,
      hasCustomWalks: false,
      hasSimCancel: false,
      hasSimDelay: true,
    }),
    'none'
  );
  // Simulated cancel is handled by applyOptimisticSimCancel
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: false,
      hasSameKeyCache: true,
      hasCustomWalks: false,
      hasSimCancel: true,
      hasSimDelay: true,
    }),
    'none'
  );
  // Simulated delay breaking a transfer drops itinerary -> sim_delay_dropped (wins over custom walks)
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: false,
      hasSameKeyCache: true,
      hasCustomWalks: false,
      hasSimCancel: false,
      hasSimDelay: true,
    }),
    'sim_delay_dropped'
  );
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: false,
      hasSameKeyCache: true,
      hasCustomWalks: true,
      hasSimCancel: false,
      hasSimDelay: true,
    }),
    'sim_delay_dropped'
  );
  // Custom walk only -> infeasible_custom_walk
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: false,
      hasSameKeyCache: true,
      hasCustomWalks: true,
      hasSimCancel: false,
      hasSimDelay: false,
    }),
    'infeasible_custom_walk'
  );
  // No sim, no custom walks -> departed_from_live
  assert.equal(
    detailDroppedItineraryState({
      foundIt: false,
      loading: false,
      hasSameKeyCache: true,
      hasCustomWalks: false,
      hasSimCancel: false,
      hasSimDelay: false,
    }),
    'departed_from_live'
  );
});

test('pruneSlowerConnections prunes 0% same-minute detour whose top fallback is viable sibling onward leg', () => {
  const viable = {
    id: 'it_viable',
    dep_min: 731,
    scheduled_arr_min: 850,
    effective_arr_min: 850,
    scheduled_duration_min: 119,
    transfers: 2,
    legs: [
      { trip_id: 's3_731', dep_min: 731, arr_min: 746 },
      { trip_id: 'ice_595', dep_min: 753, arr_min: 791 },
      { trip_id: 'mex14_809', dep_min: 809, arr_min: 850 },
    ],
    transfer_nodes: [
      { catch_prob: 0.99, effective_buffer_min: 7, scheduled_buffer_min: 7, min_transfer_min: 5, fallbacks: [] },
      { catch_prob: 0.91, effective_buffer_min: 18, scheduled_buffer_min: 18, min_transfer_min: 7, fallbacks: [] },
    ],
    metrics: { expected_arr_min: 877.11, cvar90_arr_min: 920, prob_no_missed_transfer: 0.9 },
  };
  const decoy = {
    id: 'it_decoy',
    dep_min: 731,
    scheduled_arr_min: 886,
    effective_arr_min: 886,
    scheduled_duration_min: 155,
    transfers: 3,
    legs: [
      { trip_id: 's3_731', dep_min: 731, arr_min: 746 },
      { trip_id: 'ice_595', dep_min: 753, arr_min: 791 },
      { trip_id: 'ic_2087', dep_min: 796, arr_min: 843 },
      { trip_id: 'mex14_871', dep_min: 871, arr_min: 886 },
    ],
    transfer_nodes: [
      { catch_prob: 0.99, effective_buffer_min: 7, scheduled_buffer_min: 7, min_transfer_min: 5, fallbacks: [] },
      {
        catch_prob: 0.0,
        effective_buffer_min: 5,
        scheduled_buffer_min: 5,
        min_transfer_min: 7,
        fallbacks: [{ next_trip_id: 'mex14_809', joint_prob: 0.95, trigger_prob: 0.96 }],
      },
      { catch_prob: 0.98, effective_buffer_min: 28, scheduled_buffer_min: 28, min_transfer_min: 7, fallbacks: [] },
    ],
    // Optimistic deterministic fallback scoring makes expected_arr_min look faster than viable.
    metrics: { expected_arr_min: 871.87, cvar90_arr_min: 915, prob_no_missed_transfer: 0.0 },
  };
  const res = pruneSlowerConnections([decoy, viable]);
  assert.deepEqual(
    res.kept.map((x) => x.id),
    ['it_viable']
  );
  assert.equal(res.hiddenBy.get('it_decoy')?.witness.id, 'it_viable');
  assert.equal(res.hiddenBy.get('it_decoy')?.reason, 'overtaken');

  // Guard: if top fallback does NOT match viable sibling's onward leg, do not trigger sameMinFbDom.
  const otherFbDecoy = {
    ...decoy,
    id: 'it_other_fb',
    transfer_nodes: decoy.transfer_nodes.map((tn, idx) =>
      idx === 1 ? { ...tn, fallbacks: [{ next_trip_id: 'other_leg', joint_prob: 0.95, trigger_prob: 0.96 }] } : tn
    ),
  };
  const resOther = pruneSlowerConnections([otherFbDecoy, viable]);
  assert.equal(resOther.kept.length, 2);
});

test('simulatedTransferGapMin uses signed scheduled gap for Late catch what-if delays', () => {
  // Reproducer: FRA->BER it_486ad979477d (S6 10yfr arr 747, no live) -> (FLX 1240 dep 718, live +43m)
  // Server clamps scheduled_buffer_min to 0; raw signed gap is 718 - 747 = -29.
  // Adding +30m what-if delay on S6 must yield -29 + 43 - 30 = -16m, not 0 + 43 - 30 = +13m.
  assert.equal(
    simulatedTransferGapMin({
      isSimDelayDropped: true,
      scheduledBufferMin: 0,
      prevArrMin: 747,
      nextDepMin: 718,
      prevDbArrDelayMin: null,
      nextDbDepDelayMin: 43,
      prevSimDelayMin: 30,
      nextSimDelayMin: null,
    }),
    -16
  );
  // Normal positive scheduled gap
  assert.equal(
    simulatedTransferGapMin({
      isSimDelayDropped: true,
      scheduledBufferMin: 28,
      prevArrMin: 570,
      nextDepMin: 598,
      prevDbArrDelayMin: 0,
      nextDbDepDelayMin: 0,
      prevSimDelayMin: 30,
      nextSimDelayMin: null,
    }),
    -2
  );
  // Fallback to scheduledBufferMin when leg timestamps are unavailable
  assert.equal(
    simulatedTransferGapMin({
      isSimDelayDropped: true,
      scheduledBufferMin: 7,
      prevArrMin: null,
      nextDepMin: null,
      prevDbArrDelayMin: 0,
      nextDbDepDelayMin: 2,
      prevSimDelayMin: 15,
      nextSimDelayMin: null,
    }),
    -6
  );
  // Guards: not dropped or no sim active -> null
  assert.equal(
    simulatedTransferGapMin({
      isSimDelayDropped: false,
      scheduledBufferMin: 7,
      prevArrMin: 570,
      nextDepMin: 577,
      prevSimDelayMin: 15,
    }),
    null
  );
  assert.equal(
    simulatedTransferGapMin({
      isSimDelayDropped: true,
      scheduledBufferMin: 7,
      prevArrMin: 570,
      nextDepMin: 577,
      prevSimDelayMin: 0,
      nextSimDelayMin: null,
    }),
    null
  );
});

test('computeRouteCoverTarget never paginates arrive-by deadline queries on silent refresh', () => {
  // Reproducer: Pass 142 FRA->HAM Arr 17:00 (timeMode === 'arr')
  // Silent refresh whose 40-row cap cutoff drops 886 -> 826 must NOT fetch (826, 1799).
  assert.equal(
    computeRouteCoverTarget({
      timeMode: 'arr',
      winBaseMin: 300,
      winSpan: 600,
      serviceDayEndMin: 1799,
      fresh: false,
      sameDataKey: true,
      hasExistingData: true,
      loadedThroughMin: 886,
    }),
    null
  );
  // Depart-after mode keeps loadedThrough on refresh and takes max with URL winSpan.
  assert.equal(
    computeRouteCoverTarget({
      timeMode: 'dep',
      winBaseMin: 600,
      winSpan: 240,
      serviceDayEndMin: 1799,
      fresh: false,
      sameDataKey: true,
      hasExistingData: true,
      loadedThroughMin: 960,
    }),
    960
  );
  assert.equal(
    computeRouteCoverTarget({
      timeMode: 'dep',
      winBaseMin: 600,
      winSpan: 480,
      serviceDayEndMin: 1799,
      fresh: false,
      sameDataKey: true,
      hasExistingData: true,
      loadedThroughMin: 900,
    }),
    1080
  );
  // Fresh search or different dataKey ignores stale loadedThrough.
  assert.equal(
    computeRouteCoverTarget({
      timeMode: 'dep',
      winBaseMin: 600,
      winSpan: 180,
      serviceDayEndMin: 1799,
      fresh: true,
      sameDataKey: true,
      hasExistingData: true,
      loadedThroughMin: 960,
    }),
    null
  );
  assert.equal(
    computeRouteCoverTarget({
      timeMode: 'dep',
      winBaseMin: 600,
      winSpan: 180,
      serviceDayEndMin: 1799,
      fresh: false,
      sameDataKey: false,
      hasExistingData: true,
      loadedThroughMin: 960,
    }),
    null
  );
});

test('pruneSlowerConnections back-prunes noisy same-minute sibling and redirects witnesses', () => {
  const noisy = makeItinerary({
    id: 'it_a2eecf978efe',
    dep_min: 827,
    scheduled_arr_min: 976,
    effective_arr_min: 976,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      expected_arr_min: 982.4,
      cvar90_arr_min: 1009.7,
      expected_duration_min: 155.4,
      prob_no_missed_transfer: 0.112,
    },
  });
  const slower = makeItinerary({
    id: 'it_9e2104de73e2',
    dep_min: 827,
    scheduled_arr_min: 983,
    effective_arr_min: 983,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      expected_arr_min: 983.2,
      cvar90_arr_min: 1010.8,
      expected_duration_min: 156.2,
      prob_no_missed_transfer: 0.128,
    },
  });
  const reliable = makeItinerary({
    id: 'it_c1ebb711f91c',
    dep_min: 827,
    scheduled_arr_min: 976,
    effective_arr_min: 976,
    transfers: 2,
    metrics: {
      ...makeItinerary().metrics,
      expected_arr_min: 983.3,
      cvar90_arr_min: 1008.4,
      expected_duration_min: 156.3,
      prob_no_missed_transfer: 0.865,
    },
  });

  for (const order of [
    [noisy, slower, reliable],
    [reliable, slower, noisy],
    [slower, noisy, reliable],
  ]) {
    const res = pruneSlowerConnections(order);
    assert.deepEqual(
      res.kept.map((x) => x.id),
      ['it_c1ebb711f91c']
    );
    assert.equal(res.hiddenBy.get('it_a2eecf978efe')?.witness.id, 'it_c1ebb711f91c');
    assert.equal(res.hiddenBy.get('it_9e2104de73e2')?.witness.id, 'it_c1ebb711f91c');
  }

  // Guard: bestTradeoffId is never back-pruned.
  const bestGuard = pruneSlowerConnections([noisy, reliable], {
    bestTradeoffId: 'it_a2eecf978efe',
  });
  assert.equal(bestGuard.kept.length, 2);

  // Symmetry: normal reliable sibling back-prunes weaker late-catch sibling,
  // while late-catch sibling NEVER back-prunes a normal sibling.
  const noisyLate = { ...noisy, id: 'it_late_noisy', has_delayed_earlier_catch: true };
  const normOverLc = pruneSlowerConnections([noisyLate, reliable]);
  assert.deepEqual(normOverLc.kept.map((x) => x.id), ['it_c1ebb711f91c']);
  assert.equal(normOverLc.hiddenBy.get('it_late_noisy')?.witness.id, 'it_c1ebb711f91c');

  const strongLate = { ...reliable, id: 'it_late_strong', has_delayed_earlier_catch: true };
  const lcOverNorm = pruneSlowerConnections([noisy, strongLate]);
  assert.equal(lcOverNorm.kept.length, 2);

  // Guard: higher-transfer sibling must NEVER back-prune a viable fewer-transfer sibling.
  const fast1tr = makeItinerary({
    id: 'it_1tr_fast',
    dep_min: 827,
    scheduled_arr_min: 976,
    effective_arr_min: 976,
    transfers: 1,
    metrics: {
      ...makeItinerary().metrics,
      expected_arr_min: 980,
      cvar90_arr_min: 1005,
      expected_duration_min: 153,
      prob_no_missed_transfer: 0.8,
    },
  });
  const slower3tr = makeItinerary({
    id: 'it_3tr_slower',
    dep_min: 827,
    scheduled_arr_min: 978,
    effective_arr_min: 978,
    transfers: 3,
    metrics: {
      ...makeItinerary().metrics,
      expected_arr_min: 982,
      cvar90_arr_min: 1010,
      expected_duration_min: 155,
      prob_no_missed_transfer: 0.91,
    },
  });
  for (const pair of [
    [fast1tr, slower3tr],
    [slower3tr, fast1tr],
  ]) {
    const res = pruneSlowerConnections(pair);
    assert.equal(res.hiddenBy.size, 0);
    assert.equal(res.kept.length, 2);
    const resBest = pruneSlowerConnections(pair, { bestTradeoffId: 'it_3tr_slower' });
    assert.equal(resBest.hiddenBy.size, 0);
  }

  // Unviable (<5%) fewer-transfer sibling IS still pruned by a viable higher-transfer sibling.
  const unviable1tr = {
    ...fast1tr,
    id: 'it_1tr_unviable',
    metrics: { ...fast1tr.metrics, prob_no_missed_transfer: 0.02 },
  };
  const resUnviable = pruneSlowerConnections([unviable1tr, slower3tr]);
  assert.deepEqual(resUnviable.kept.map((x) => x.id), ['it_3tr_slower']);
  assert.equal(resUnviable.hiddenBy.get('it_1tr_unviable')?.witness.id, 'it_3tr_slower');
});

test('condenseSameDepartureRows groups same-departure alternatives under first card only when enabled', () => {
  const fast1347 = makeItinerary({
    id: 'it_fast',
    dep_min: 827,
    scheduled_arr_min: 976,
    transfers: 2,
    metrics: { ...makeItinerary().metrics, prob_no_missed_transfer: 0.865 },
  });
  const safe1347 = makeItinerary({
    id: 'it_safe',
    dep_min: 827,
    scheduled_arr_min: 1001,
    transfers: 2,
    metrics: { ...makeItinerary().metrics, prob_no_missed_transfer: 0.976 },
  });
  const late1347 = makeItinerary({
    id: 'it_after_dl',
    dep_min: 827,
    scheduled_arr_min: 1020,
    transfers: 2,
    metrics: { ...makeItinerary().metrics, prob_no_missed_transfer: 0.99 },
  });
  const canc1347 = makeItinerary({
    id: 'it_canc',
    dep_min: 827,
    scheduled_arr_min: 970,
    transfers: 1,
    is_canceled: true,
  });
  const next1447 = makeItinerary({
    id: 'it_next',
    dep_min: 887,
    scheduled_arr_min: 1036,
    transfers: 2,
    metrics: { ...makeItinerary().metrics, prob_no_missed_transfer: 0.92 },
  });

  const ordered = [fast1347, safe1347, canc1347, next1447, late1347];
  const baseOpts = {
    isPast: () => false,
    isInProgress: () => false,
    isAfterDeadline: (it) => it.id === 'it_after_dl',
  };

  // Disabled ("Show all") -> every row stays standalone.
  const flat = condenseSameDepartureRows(ordered, { ...baseOpts, enabled: false });
  assert.equal(flat.length, 5);
  assert.ok(flat.every((g) => g.alternatives.length === 0));

  // Enabled ("Show only fastest") -> safe1347 condenses into fast1347; canceled & after-deadline stay separate.
  const grouped = condenseSameDepartureRows(ordered, { ...baseOpts, enabled: true });
  assert.deepEqual(
    grouped.map((g) => [g.primary.id, g.alternatives.map((a) => a.id)]),
    [
      ['it_fast', ['it_safe']],
      ['it_canc', []],
      ['it_next', []],
      ['it_after_dl', []],
    ]
  );

  assert.equal(
    formatCondensedAlternativesSummary(fast1347, [safe1347]),
    '1 slower alternative · 16:41 (98%)'
  );
  assert.equal(
    formatCondensedAlternativesSummary(fast1347, [safe1347], { bestTradeoffId: 'it_safe' }),
    '1 slower alternative · 16:41 (98% · Best)'
  );
  // Sort: Best order where primary is slower than condensed alternative -> labels "faster".
  assert.equal(
    formatCondensedAlternativesSummary(safe1347, [fast1347]),
    '1 faster alternative · 16:16 (87%)'
  );
  // Multiple alternatives
  const direct1347 = makeItinerary({
    id: 'it_direct',
    dep_min: 827,
    scheduled_arr_min: 1015,
    transfers: 0,
  });
  assert.equal(
    formatCondensedAlternativesSummary(fast1347, [safe1347, direct1347]),
    '2 slower alternatives · 16:41–16:55 (Direct)'
  );

  // Live arrival delay honesty: delayed primary (sched 16:16, eff 16:36) with on-time 16:25 alt
  // must describe the alt as faster (16:25 < 16:36), not slower.
  const delayedPrimary = { ...fast1347, effective_arr_min: 996 };
  const onTime1625 = makeItinerary({
    id: 'it_1625',
    dep_min: 827,
    scheduled_arr_min: 985,
    effective_arr_min: 985,
    transfers: 1,
    metrics: { ...makeItinerary().metrics, prob_no_missed_transfer: 0.94 },
  });
  assert.equal(
    formatCondensedAlternativesSummary(delayedPrimary, [onTime1625]),
    '1 faster alternative · 16:25 (94%)'
  );

  // Stable empty alternatives reference preserves React.memo on non-condensed rows.
  assert.strictEqual(grouped[1].alternatives, grouped[2].alternatives);
});

test('fmtTransferSpan keeps short waits in minutes and formats >=120m layovers in hours', () => {
  assert.equal(fmtTransferSpan(6), '6m');
  assert.equal(fmtTransferSpan(-4), '-4m');
  assert.equal(fmtTransferSpan(119), '119m');
  assert.equal(fmtTransferSpan(120), '2h 00m');
  assert.equal(fmtTransferSpan(658), '10h 58m');
  assert.equal(fmtTransferSpan(653), '10h 53m');
  assert.equal(fmtTransferSpan(-150), '-2h 30m');
  assert.equal(fmtTransferSpan(Number.NaN), '—');
});

test('partitionAlternativesForFallback and Mini Cascade helpers match mobile parity', () => {
  const leg0 = makeLeg({ trip_id: 't_mex14', route_short: 'MEX14', train_cat: 'MEX', dep_min: 827, arr_min: 852 });
  const leg1 = makeLeg({ trip_id: 't_ice596', route_short: 'ICE 596', train_cat: 'ICE', dep_min: 873, arr_min: 928 });
  const leg2 = makeLeg({ trip_id: 't_s3', route_short: 'S3', train_cat: 'S', dep_min: 933, arr_min: 946 });
  const fbS2 = {
    trigger_label: 'If +2..30m late',
    next_trip_id: 't_s2',
    next_route_short: 'S2',
    next_dep_min: 963,
    next_eff_dep_min: 963,
    wait_added_min: 30,
    scheduled_final_arr_min: 976,
    expected_final_arr_min: 978,
    expected_added_delay_min: 32,
    joint_prob: 0.30,
    trigger_prob: 0.30,
    catch_prob: 0.92,
    min_trigger_delay_min: 2,
    max_trigger_delay_min: 30,
    expected_trigger_arr_min: 936,
    missed_route_short: 'S3',
    missed_dep_min: 933,
    fallback_legs: [{ trip_id: 't_s2', route_short: 'S2', dep_min: 963, arr_min: 976 }],
  };
  const primary = makeItinerary({
    id: 'it_plan_a',
    dep_min: 827,
    scheduled_arr_min: 946,
    transfers: 2,
    legs: [leg0, leg1, leg2],
    transfer_nodes: [
      makeTransfer({ station_id: 's_st', station_name: 'Stuttgart Hbf', scheduled_buffer_min: 21, effective_buffer_min: 21, catch_prob: 0.98, fallbacks: [] }),
      makeTransfer({ station_id: 's_ma', station_name: 'Mannheim Hbf', scheduled_buffer_min: 5, effective_buffer_min: 5, catch_prob: 0.63, fallbacks: [fbS2] }),
    ],
    metrics: { prob_no_missed_transfer: 0.61 },
  });

  const topFb = topFallbackOf(primary);
  assert.ok(topFb);
  assert.equal(topFb.transferIdx, 1);
  assert.equal(resolveTopFallbackIndex(primary, topFb), 1);
  assert.equal(hasMiniCascadeFor(primary), true);
  assert.equal(hasMiniCascadeFor({ ...primary, is_canceled: true }), false);
  assert.equal(hasMiniCascadeFor({ ...primary, transfer_nodes: [] }), false);

  // Stale transferIdx falls back to incTripId
  assert.equal(resolveTopFallbackIndex(primary, { ...topFb, transferIdx: 0 }), 1);
  // Missing incTripId falls back to splitArr
  assert.equal(resolveTopFallbackIndex(primary, { ...topFb, transferIdx: -1, incTripId: undefined }), 1);
  assert.equal(resolveTopFallbackIndex(primary, { ...topFb, transferIdx: -1, incTripId: 'missing', splitArr: 9999 }), -1);

  const planBAlt = makeItinerary({
    id: 'it_plan_b',
    dep_min: 827,
    scheduled_arr_min: 976,
    transfers: 2,
    legs: [leg0, leg1, makeLeg({ trip_id: 't_s2', route_short: 'S2', train_cat: 'S', dep_min: 963, arr_min: 976 })],
    metrics: { prob_no_missed_transfer: 0.91 },
  });
  const extraAlt = makeItinerary({
    id: 'it_extra_re4',
    dep_min: 827,
    scheduled_arr_min: 1005,
    transfers: 2,
    legs: [leg0, leg1, makeLeg({ trip_id: 't_re4', route_short: 'RE4', train_cat: 'RE', dep_min: 975, arr_min: 1005 })],
    metrics: { prob_no_missed_transfer: 0.95 },
  });
  const diffPrefixAlt = makeItinerary({
    id: 'it_diff_prefix',
    dep_min: 827,
    scheduled_arr_min: 976,
    transfers: 2,
    legs: [
      leg0,
      makeLeg({ trip_id: 't_ice_other', route_short: 'ICE 1072', train_cat: 'ICE', dep_min: 875, arr_min: 930 }),
      makeLeg({ trip_id: 't_s2', route_short: 'S2', train_cat: 'S', dep_min: 963, arr_min: 976 }),
    ],
    metrics: { prob_no_missed_transfer: 0.88 },
  });
  const dupPlanBAlt = { ...planBAlt, id: 'it_plan_b_dup' };
  const cancAlt = { ...planBAlt, id: 'it_plan_b_canc', is_canceled: true };

  const p = partitionAlternativesForFallback(
    primary,
    [cancAlt, planBAlt, dupPlanBAlt, extraAlt, diffPrefixAlt],
    topFb
  );
  assert.equal(p.matchedFallbackAlt?.id, 'it_plan_b');
  assert.deepEqual(p.extraAlternatives.map((x) => x.id), ['it_plan_b_canc', 'it_extra_re4', 'it_diff_prefix']);

  // Empty fallback_legs heuristic must NOT silently drop a distinct second itinerary
  const fbEmptyLegs = { ...fbS2, fallback_legs: [] };
  const primaryEmpty = {
    ...primary,
    transfer_nodes: [primary.transfer_nodes[0], { ...primary.transfer_nodes[1], fallbacks: [fbEmptyLegs] }],
  };
  const altEmptyA = {
    ...planBAlt,
    id: 'it_empty_a',
    scheduled_arr_min: 976,
    legs: [leg0, leg1, makeLeg({ trip_id: 't_s2', route_short: 'S2', dep_min: 963, arr_min: 970 }), makeLeg({ trip_id: 't_bus_a', route_short: 'Bus A', dep_min: 972, arr_min: 976 })],
  };
  const altEmptyB = {
    ...planBAlt,
    id: 'it_empty_b',
    scheduled_arr_min: 977,
    legs: [leg0, leg1, makeLeg({ trip_id: 't_s2', route_short: 'S2', dep_min: 963, arr_min: 970 }), makeLeg({ trip_id: 't_bus_b', route_short: 'Bus B', dep_min: 972, arr_min: 977 })],
  };
  const pEmpty = partitionAlternativesForFallback(primaryEmpty, [altEmptyA, altEmptyB], topFallbackOf(primaryEmpty));
  assert.equal(pEmpty.matchedFallbackAlt?.id, 'it_empty_a');
  assert.deepEqual(pEmpty.extraAlternatives.map((x) => x.id), ['it_empty_b']);

  // Multi-leg fallback_legs requires exact tail length and trip_id sequence match
  const fbTwoLeg = {
    ...fbS2,
    next_trip_id: 't_re40',
    next_route_short: 'RE40',
    scheduled_final_arr_min: 1020,
    fallback_legs: [
      { trip_id: 't_re40', route_short: 'RE40', dep_min: 960, arr_min: 990 },
      { trip_id: 't_re14b', route_short: 'RE14b', dep_min: 998, arr_min: 1020 },
    ],
  };
  const primaryTwoLeg = {
    ...primary,
    transfer_nodes: [primary.transfer_nodes[0], { ...primary.transfer_nodes[1], fallbacks: [fbTwoLeg] }],
  };
  const partialTailAlt = {
    ...planBAlt,
    id: 'it_partial_tail',
    legs: [leg0, leg1, makeLeg({ trip_id: 't_re40', route_short: 'RE40', dep_min: 960, arr_min: 1015 })],
  };
  const fullTwoLegAlt = {
    ...planBAlt,
    id: 'it_full_two_leg',
    scheduled_arr_min: 1020,
    legs: [
      leg0,
      leg1,
      makeLeg({ trip_id: 't_re40', route_short: 'RE40', dep_min: 960, arr_min: 990 }),
      makeLeg({ trip_id: 't_re14b', route_short: 'RE14b', dep_min: 998, arr_min: 1020 }),
    ],
  };
  const pTwo = partitionAlternativesForFallback(primaryTwoLeg, [partialTailAlt, fullTwoLegAlt], topFallbackOf(primaryTwoLeg));
  assert.equal(pTwo.matchedFallbackAlt?.id, 'it_full_two_leg');
  assert.deepEqual(pTwo.extraAlternatives.map((x) => x.id), ['it_partial_tail']);

  // Stay-on-board fallback matches prefix before splitIdx + incLeg onward
  const stayFb = {
    ...fbS2,
    next_trip_id: 't_ice596',
    next_route_short: 'ICE 596',
    next_dep_min: 928,
    scheduled_final_arr_min: 980,
    expected_final_arr_min: 980,
    joint_prob: 0.25,
    fallback_legs: [{ trip_id: 't_ice596', route_short: 'ICE 596', dep_min: 873, arr_min: 980 }],
  };
  const primaryStay = {
    ...primary,
    transfer_nodes: [primary.transfer_nodes[0], { ...primary.transfer_nodes[1], fallbacks: [stayFb] }],
  };
  const stayAlt = makeItinerary({
    id: 'it_stay',
    dep_min: 827,
    scheduled_arr_min: 980,
    transfers: 1,
    legs: [leg0, makeLeg({ trip_id: 't_ice596', route_short: 'ICE 596', dep_min: 873, arr_min: 980 })],
  });
  const pStay = partitionAlternativesForFallback(primaryStay, [stayAlt, extraAlt], topFallbackOf(primaryStay));
  assert.equal(pStay.matchedFallbackAlt?.id, 'it_stay');
  assert.deepEqual(pStay.extraAlternatives.map((x) => x.id), ['it_extra_re4']);

  // Canceled primary and null topFallback never deduplicate
  const pNull = partitionAlternativesForFallback(primary, [planBAlt], null);
  assert.equal(pNull.matchedFallbackAlt, null);
  assert.deepEqual(pNull.extraAlternatives.map((x) => x.id), ['it_plan_b']);
  const pCanc = partitionAlternativesForFallback({ ...primary, is_canceled: true }, [planBAlt], topFb);
  assert.equal(pCanc.matchedFallbackAlt, null);
  assert.deepEqual(pCanc.extraAlternatives.map((x) => x.id), ['it_plan_b']);

  // Wait delta formatting including >=120m
  assert.equal(formatFallbackWaitDelta(0), '');
  assert.equal(formatFallbackWaitDelta(-5), '');
  assert.equal(formatFallbackWaitDelta(28), '+28m');
  assert.equal(formatFallbackWaitDelta(119), '+119m');
  assert.equal(formatFallbackWaitDelta(120), '+2h');
  assert.equal(formatFallbackWaitDelta(145), '+2h 25m');
  assert.equal(formatFallbackWaitDelta(Number.NaN), '');

  // Summary wording with otherPrefix
  assert.equal(
    formatCondensedAlternativesSummary(primary, [extraAlt], { otherPrefix: true }),
    '1 other slower alt · 16:45 (95%)'
  );
  assert.equal(
    formatCondensedAlternativesSummary(primary, [diffPrefixAlt, extraAlt], { otherPrefix: true }),
    '2 other slower alts · 16:16–16:45 (up to 95%)'
  );
  assert.equal(
    formatCondensedAlternativesSummary(primary, [extraAlt], { bestTradeoffId: 'it_extra_re4', otherPrefix: true }),
    '1 other slower alt · 16:45 (95% · Best)'
  );

  // Cumulative fallback probability helpers
  assert.ok(Math.abs(cumulativeFallbackProb(0.46, 0.52) - 0.98) < 1e-9);
  assert.equal(cumulativeFallbackProb(0.79, 0.25), 1.0);
  assert.equal(cumulativeFallbackProb(0.0, 0.85), 0.85);
  assert.equal(cumulativeFallbackProb(-0.1, 0.5), 0.5);
  assert.equal(cumulativeFallbackProb(0.46, -0.05), 0.46);
  assert.equal(cumulativeFallbackProb(null, 0.52), null);
  assert.equal(cumulativeFallbackProb(0.46, null), null);
  assert.equal(cumulativeFallbackProb(Number.NaN, 0.52), null);
  assert.equal(cumulativeFallbackProb(0.46, Number.POSITIVE_INFINITY), null);

  const cumArr = cumulativeProbsByArrival([
    { arrMin: 941, prob: 0.3, isPrimary: true },
    { arrMin: 976, prob: 0.33 },
    { arrMin: 946, prob: 0.27 },
    { arrMin: 983, prob: 0.08 },
    { arrMin: 995, prob: null },
  ]);
  assert.ok(Math.abs(cumArr[0] - 0.3) < 1e-9);
  assert.ok(Math.abs(cumArr[1] - 0.9) < 1e-9);
  assert.ok(Math.abs(cumArr[2] - 0.57) < 1e-9);
  assert.ok(Math.abs(cumArr[3] - 0.98) < 1e-9);
  assert.equal(cumArr[4], null);
  assert.equal(fmtScenarioProb(0.002, true), '<1%');
  assert.equal(fmtScenarioProb(0.57, false), '—');
});

test('buildCascadeScenarios attaches consistent cumulative probabilities across rare and arrival-ordered fallbacks', () => {
  const tn = {
    station_id: 's2',
    station_name: 'Mannheim Hbf',
    min_transfer_min: 4,
    scheduled_buffer_min: 5,
    effective_buffer_min: 5,
    catch_prob: 0.3,
    fallbacks: [
      {
        trigger_label: 'Miss S1',
        next_trip_id: 'fb_rare',
        next_route_short: 'RE 1',
        next_dep_min: 928,
        wait_added_min: 2,
        scheduled_final_arr_min: 944,
        expected_final_arr_min: 944,
        expected_added_delay_min: 3,
        trigger_prob: 0.014,
        joint_prob: 0.01,
        min_trigger_delay_min: 5,
        catch_prob: 1,
        expected_trigger_arr_min: 926,
        missed_route_short: 'S1',
        missed_dep_min: 926,
        fallback_legs: [
          { trip_id: 'fb_rare', from_id: 's2', to_id: 's3', route_short: 'RE 1', from_name: 'Mannheim Hbf', to_name: 'Schifferstadt', dep_min: 928, arr_min: 944 },
        ],
      },
      {
        trigger_label: 'Miss S1',
        next_trip_id: 'fb_s3',
        next_route_short: 'S3',
        next_dep_min: 931,
        wait_added_min: 5,
        scheduled_final_arr_min: 946,
        expected_final_arr_min: 948,
        expected_added_delay_min: 7,
        trigger_prob: 0.39,
        joint_prob: 0.27,
        min_trigger_delay_min: 5,
        catch_prob: 1,
        expected_trigger_arr_min: 926,
        missed_route_short: 'S1',
        missed_dep_min: 926,
        fallback_legs: [
          { trip_id: 'fb_s3', from_id: 's2', to_id: 's3', route_short: 'S3', from_name: 'Mannheim Hbf', to_name: 'Schifferstadt', dep_min: 931, arr_min: 946 },
        ],
      },
      {
        trigger_label: 'Miss S1',
        next_trip_id: 'fb_s2',
        next_route_short: 'S2',
        next_dep_min: 956,
        wait_added_min: 30,
        scheduled_final_arr_min: 976,
        expected_final_arr_min: 978,
        expected_added_delay_min: 37,
        trigger_prob: 0.47,
        joint_prob: 0.33,
        min_trigger_delay_min: 5,
        catch_prob: 1,
        expected_trigger_arr_min: 926,
        missed_route_short: 'S1',
        missed_dep_min: 926,
        fallback_legs: [
          { trip_id: 'fb_s2', from_id: 's2', to_id: 's3', route_short: 'S2', from_name: 'Mannheim Hbf', to_name: 'Schifferstadt', dep_min: 956, arr_min: 976 },
        ],
      },
    ],
  };
  const it = makeItinerary({
    dep_min: 794,
    scheduled_arr_min: 941,
    transfer_nodes: [tn],
    metrics: {
      ...makeItinerary().metrics,
      has_forecast: true,
      prob_no_missed_transfer: 0.3,
    },
  });
  const scens = buildCascadeScenarios(it);
  const planA = scens.find((s) => s.id === 'A');
  const rare = scens.find((s) => s.arrMin === 944);
  const s3 = scens.find((s) => s.arrMin === 946);
  const s2 = scens.find((s) => s.arrMin === 976);
  assert.equal(planA.cumProb, '30%');
  assert.equal(rare.cumProb, '31%');
  assert.equal(rare.isRare, true);
  assert.equal(s3.cumProb, '58%');
  assert.equal(s2.cumProb, '91%');
  assert.equal(formatCascadeProbLabel(planA), '30%');
  assert.equal(formatCascadeProbLabel(s3), '58% (+27%)');
  assert.equal(formatCascadeProbLabel(s3, true), '58%');
  assert.equal(formatCascadeChipSub(s3), '15:46 · +5m (+27%)');
  assert.ok(s3.impact.startsWith('58% by 15:46 (+27%'));
});

test('buildMiniCascadeBranches folds same-departure alts chronologically with consistent cumulative odds', () => {
  const ic = makeLeg({ trip_id: 't_ic2044', route_short: 'IC 2044', train_cat: 'IC', dep_min: 794, arr_min: 921 });
  const s1 = makeLeg({ trip_id: 't_s1', route_short: 'S1', train_cat: 'S', dep_min: 926, arr_min: 941 });
  const fbS3 = {
    trigger_label: 'Miss S1',
    next_trip_id: 't_s3',
    next_route_short: 'S3',
    next_dep_min: 931,
    wait_added_min: 5,
    scheduled_final_arr_min: 946,
    expected_final_arr_min: 948,
    expected_added_delay_min: 7,
    trigger_prob: 0.39,
    joint_prob: 0.27,
    min_trigger_delay_min: 5,
    catch_prob: 1.0,
    expected_trigger_arr_min: 926,
    missed_route_short: 'S1',
    missed_dep_min: 926,
    fallback_legs: [{ trip_id: 't_s3', from_id: 's2', to_id: 's3', route_short: 'S3', from_name: 'Mannheim Hbf', to_name: 'Dest', dep_min: 931, arr_min: 946 }],
  };
  const fbS2 = {
    ...fbS3,
    next_trip_id: 't_s2',
    next_route_short: 'S2',
    next_dep_min: 956,
    wait_added_min: 30,
    scheduled_final_arr_min: 976,
    expected_final_arr_min: 978,
    trigger_prob: 0.47,
    joint_prob: 0.33,
    fallback_legs: [{ trip_id: 't_s2', from_id: 's2', to_id: 's3', route_short: 'S2', from_name: 'Mannheim Hbf', to_name: 'Dest', dep_min: 956, arr_min: 976 }],
  };
  const fbRe4 = {
    ...fbS3,
    next_trip_id: 't_re4',
    next_route_short: 'RE 4',
    next_dep_min: 962,
    wait_added_min: 36,
    scheduled_final_arr_min: 983,
    expected_final_arr_min: 985,
    trigger_prob: 0.11,
    joint_prob: 0.08,
    catch_prob: 0.99,
    fallback_legs: [{ trip_id: 't_re4', from_id: 's2', to_id: 's3', route_short: 'RE 4', from_name: 'Mannheim Hbf', to_name: 'Dest', dep_min: 962, arr_min: 983 }],
  };
  const primary = makeItinerary({
    id: 'it_s1',
    dep_min: 794,
    scheduled_arr_min: 941,
    transfers: 1,
    legs: [ic, s1],
    transfer_nodes: [{
      station_id: 's_ma',
      station_name: 'Mannheim Hbf',
      scheduled_buffer_min: 5,
      effective_buffer_min: 5,
      min_transfer_min: 3,
      catch_prob: 0.3,
      fallbacks: [fbS2, fbS3, fbRe4],
    }],
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_no_missed_transfer: 0.3 },
  });
  const altS3 = makeItinerary({
    id: 'it_s3',
    dep_min: 794,
    scheduled_arr_min: 946,
    transfers: 1,
    legs: [ic, makeLeg({ trip_id: 't_s3', route_short: 'S3', train_cat: 'S', dep_min: 931, arr_min: 946 })],
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_no_missed_transfer: 0.55 },
  });
  const altS2 = makeItinerary({
    id: 'it_s2',
    dep_min: 794,
    scheduled_arr_min: 976,
    transfers: 1,
    legs: [ic, makeLeg({ trip_id: 't_s2', route_short: 'S2', train_cat: 'S', dep_min: 956, arr_min: 976 })],
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_no_missed_transfer: 0.9 },
  });
  const altRe4 = makeItinerary({
    id: 'it_re4',
    dep_min: 794,
    scheduled_arr_min: 983,
    transfers: 1,
    legs: [ic, makeLeg({ trip_id: 't_re4', route_short: 'RE 4', train_cat: 'RE', dep_min: 962, arr_min: 983 })],
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_no_missed_transfer: 0.98 },
  });

  const topFb = topFallbackOf(primary);
  assert.equal(topFb.next_trip_id, 't_s2');

  const m2 = buildMiniCascadeBranches(primary, [altS3], topFb);
  assert.deepEqual(m2.branches.map((b) => b.arrMin), [946, 976]);
  assert.deepEqual(m2.branches.map((b) => b.legItems[0].label), ['S3', 'S2']);
  assert.deepEqual(m2.branches.map((b) => b.waitText), ['+5m', '+30m']);
  assert.ok(Math.abs(m2.branches[0].cumProb - 0.57) < 1e-9);
  assert.ok(Math.abs(m2.branches[1].cumProb - 0.90) < 1e-9);
  assert.equal(m2.collapsedBranchIndex, 0);
  assert.equal(m2.extraBranchCount, 1);
  assert.equal(m2.branches[0].openDepId, 'it_s3');
  assert.equal(m2.branches[1].openDepId, null);

  const m3 = buildMiniCascadeBranches(primary, [altRe4, altS2, { ...altS2, id: 'it_s2_dup' }, altS3], topFb);
  assert.deepEqual(m3.branches.map((b) => b.legItems[0].label), ['S3', 'S2', 'RE 4']);
  assert.deepEqual(m3.branches.map((b) => b.openDepId), ['it_s3', 'it_s2', 'it_re4']);
  assert.equal(m3.extraBranchCount, 2);

  const diffFirst = makeItinerary({
    id: 'it_diff',
    dep_min: 794,
    scheduled_arr_min: 950,
    transfers: 0,
    legs: [makeLeg({ trip_id: 't_ice999', route_short: 'ICE 999', train_cat: 'ICE', dep_min: 794, arr_min: 950 })],
  });
  const mDiff = buildMiniCascadeBranches(primary, [diffFirst], topFb);
  assert.equal(mDiff.branches[0].isDifferentFirstTrain, true);
  assert.equal(mDiff.branches[0].cumProb, null);
  assert.equal(mDiff.branches[0].isDirect, true);
  assert.equal(mDiff.collapsedBranchIndex, 1);
  assert.ok(Math.abs(mDiff.branches[1].cumProb - 0.63) < 1e-9);

  const noFbPrimary = {
    ...primary,
    transfer_nodes: [{ ...primary.transfer_nodes[0], fallbacks: [] }],
  };
  const mNoFb = buildMiniCascadeBranches(noFbPrimary, [altS3], null);
  assert.equal(mNoFb.branches.length, 1);
  assert.equal(mNoFb.trunkSplitIdx, 0);
  assert.equal(mNoFb.branches[0].waitText, '+5m');
  assert.equal(mNoFb.branches[0].cumProb, null);

  assert.equal(buildMiniCascadeBranches({ ...primary, is_canceled: true }, [altS3], topFb), null);
  assert.equal(buildMiniCascadeBranches(noFbPrimary, [], null), null);

  const trigPrimary = {
    ...primary,
    transfer_nodes: [{ ...primary.transfer_nodes[0], fallbacks: [{ ...fbS2, joint_prob: null, trigger_prob: 0.45 }] }],
  };
  const mTrig = buildMiniCascadeBranches(trigPrimary, [], topFallbackOf(trigPrimary));
  assert.equal(mTrig.branches[0].cumProb, null);
  assert.equal(mTrig.branches[0].triggerProb, 0.45);
});

test('buildMiniCascadeBranches populates sharedPrefixLegs for multi-split trips without duplicating stay-on-board legs', () => {
  const ice = makeLeg({ trip_id: 'mt_ice', route_short: 'ICE 596', train_cat: 'ICE', dep_min: 900, arr_min: 960 });
  const re1 = makeLeg({ trip_id: 'mt_re1', route_short: 'RE 1', train_cat: 'RE', dep_min: 966, arr_min: 990 });
  const s1 = makeLeg({ trip_id: 'mt_s1', route_short: 'S1', train_cat: 'S', dep_min: 996, arr_min: 1020 });
  const fb0 = {
    trigger_label: 'Miss RE 1',
    next_trip_id: 'mt_re2',
    next_route_short: 'RE 2',
    next_dep_min: 980,
    wait_added_min: 14,
    scheduled_final_arr_min: 1035,
    expected_final_arr_min: 1037,
    trigger_prob: 0.3,
    joint_prob: 0.25,
    catch_prob: 0.95,
    fallback_legs: [
      { trip_id: 'mt_re2', route_short: 'RE 2', dep_min: 980, arr_min: 1010 },
      { trip_id: 'mt_s9', route_short: 'S9', dep_min: 1015, arr_min: 1035 },
    ],
  };
  const fb1 = {
    trigger_label: 'Miss S1',
    next_trip_id: 'mt_s3',
    next_route_short: 'S3',
    next_dep_min: 1026,
    wait_added_min: 30,
    scheduled_final_arr_min: 1050,
    expected_final_arr_min: 1052,
    trigger_prob: 0.4,
    joint_prob: 0.2,
    catch_prob: 0.98,
    fallback_legs: [{ trip_id: 'mt_s3', route_short: 'S3', dep_min: 1026, arr_min: 1050 }],
  };
  const fb1Stay = {
    trigger_label: 'Stay on RE 1',
    next_trip_id: 'mt_re1',
    next_route_short: 'RE 1',
    next_dep_min: 990,
    wait_added_min: 0,
    scheduled_final_arr_min: 1045,
    expected_final_arr_min: 1045,
    trigger_prob: 0.1,
    joint_prob: 0.05,
    catch_prob: 1.0,
    fallback_legs: [{ trip_id: 'mt_re1', route_short: 'RE 1', dep_min: 966, arr_min: 1045 }],
  };
  const primary = makeItinerary({
    id: 'it_ms_a',
    dep_min: 900,
    scheduled_arr_min: 1020,
    transfers: 2,
    legs: [ice, re1, s1],
    transfer_nodes: [
      makeTransfer({ station_id: 's_ma', station_name: 'Mannheim Hbf', scheduled_buffer_min: 6, effective_buffer_min: 6, catch_prob: 0.7, fallbacks: [fb0] }),
      makeTransfer({ station_id: 's_hd', station_name: 'Heidelberg Hbf', scheduled_buffer_min: 6, effective_buffer_min: 6, catch_prob: 0.7, fallbacks: [fb1, fb1Stay] }),
    ],
    metrics: { ...makeItinerary().metrics, has_forecast: true, prob_no_missed_transfer: 0.49 },
  });
  const altS3 = makeItinerary({
    id: 'it_ms_s3',
    dep_min: 900,
    scheduled_arr_min: 1050,
    transfers: 2,
    legs: [ice, re1, makeLeg({ trip_id: 'mt_s3', route_short: 'S3', train_cat: 'S', dep_min: 1026, arr_min: 1050 })],
  });
  const altStay = makeItinerary({
    id: 'it_ms_stay',
    dep_min: 900,
    scheduled_arr_min: 1045,
    transfers: 1,
    legs: [ice, makeLeg({ trip_id: 'mt_re1', route_short: 'RE 1', train_cat: 'RE', dep_min: 966, arr_min: 1045 })],
  });
  const m = buildMiniCascadeBranches(primary, [altS3, altStay], topFallbackOf(primary));
  assert.equal(m.trunkSplitIdx, 0);
  const b0 = m.branches.find((b) => b.splitIdx === 0);
  const b1 = m.branches.find((b) => b.openDepId === 'it_ms_s3');
  const bStay = m.branches.find((b) => b.openDepId === 'it_ms_stay');
  assert.deepEqual(b0.sharedPrefixLegs, []);
  assert.deepEqual(b1.sharedPrefixLegs.map((x) => x.label), ['RE 1']);
  assert.deepEqual(b1.legItems.map((x) => x.label), ['S3']);
  assert.deepEqual(bStay.sharedPrefixLegs, []);
  assert.deepEqual(bStay.legItems.map((x) => x.label), ['RE 1']);
});

test('applyFrozenAndPrependedOrder keeps Earlier connections at the top in Sort: Best (scrolled and unscrolled)', () => {
  const q1 = makeItinerary({ id: 'it_0645', dep_min: 405, scheduled_arr_min: 525 });
  const q2 = makeItinerary({ id: 'it_0730', dep_min: 450, scheduled_arr_min: 570 });
  const p1 = makeItinerary({ id: 'it_0815_past', dep_min: 495, scheduled_arr_min: 615, forecast_status: 'completed' });
  const p2 = makeItinerary({ id: 'it_0915_ip', dep_min: 555, scheduled_arr_min: 675 });
  const p2Cancel = makeItinerary({ id: 'it_0915_cancel', dep_min: 555, scheduled_arr_min: 660, is_canceled: true });
  const e1 = makeItinerary({ id: 'it_1030_best', dep_min: 630, scheduled_arr_min: 730 });
  const e2 = makeItinerary({ id: 'it_1000', dep_min: 600, scheduled_arr_min: 720 });
  const e3 = makeItinerary({ id: 'it_1100', dep_min: 660, scheduled_arr_min: 780 });
  const l1 = makeItinerary({ id: 'it_1230_later', dep_min: 750, scheduled_arr_min: 870 });

  // Pure Sort: Best would place past/in-progress/canceled earlier rows at the bottom.
  const freshBestAfterEarlier = [e1, e2, e3, p2, p1, p2Cancel];

  // 1. Scrolled Sort: Best previously assigned rank 99999 to unknown IDs, dumping earlier rows at bottom.
  const scrolledLegacy = applyFrozenAndPrependedOrder(freshBestAfterEarlier, {
    frozenIds: [e1.id, e2.id, e3.id],
    freezeExisting: true,
    prependedIds: [],
  });
  assert.deepEqual(
    scrolledLegacy.ordered.map((x) => x.id),
    [e1.id, e2.id, e3.id, p2.id, p1.id, p2Cancel.id]
  );
  assert.equal(scrolledLegacy.rankingsPendingResort, false);

  // 2. With prependedIds (scrolled): earlier batch lands at top chronologically, existing stay frozen.
  const firstBatch = [p2Cancel, p1, p2].sort(compareItinerariesByTime).map((x) => x.id);
  assert.deepEqual(firstBatch, [p1.id, p2.id, p2Cancel.id]);
  const scrolledWithEarlier = applyFrozenAndPrependedOrder(freshBestAfterEarlier, {
    frozenIds: [e1.id, e2.id, e3.id],
    freezeExisting: true,
    prependedIds: firstBatch,
  });
  assert.deepEqual(
    scrolledWithEarlier.ordered.map((x) => x.id),
    [p1.id, p2.id, p2Cancel.id, e1.id, e2.id, e3.id]
  );
  // Prepending earlier rows alone must NOT raise a spurious "Rankings updated" banner.
  assert.equal(scrolledWithEarlier.rankingsPendingResort, false);

  // 3. Unscrolled Sort: Best with prependedIds also hoists earlier batch to the top (not sunk by Best score/past).
  const unscrolledWithEarlier = applyFrozenAndPrependedOrder(freshBestAfterEarlier, {
    freezeExisting: false,
    prependedIds: firstBatch,
  });
  assert.deepEqual(
    unscrolledWithEarlier.ordered.map((x) => x.id),
    [p1.id, p2.id, p2Cancel.id, e1.id, e2.id, e3.id]
  );
  assert.equal(unscrolledWithEarlier.rankingsPendingResort, false);

  // 4. Repeated Earlier click prepends newer-clicked older batch above previous earlier batch,
  //    while a subsequent Later row appends at the bottom.
  const secondBatch = [q2, q1].sort(compareItinerariesByTime).map((x) => x.id);
  const combinedFresh = [e1, e2, l1, e3, q2, q1, p2, p1, p2Cancel];
  const repeatedAndLater = applyFrozenAndPrependedOrder(combinedFresh, {
    frozenIds: [e1.id, e2.id, e3.id],
    freezeExisting: true,
    prependedIds: [...secondBatch, ...firstBatch],
  });
  assert.deepEqual(
    repeatedAndLater.ordered.map((x) => x.id),
    [q1.id, q2.id, p1.id, p2.id, p2Cancel.id, e1.id, e2.id, e3.id, l1.id]
  );

  // 5. Re-sort clears prependedIds and restores pure freshOrdered order.
  const resorted = applyFrozenAndPrependedOrder(freshBestAfterEarlier, {
    frozenIds: freshBestAfterEarlier.map((x) => x.id),
    freezeExisting: true,
    prependedIds: [],
  });
  assert.deepEqual(
    resorted.ordered.map((x) => x.id),
    freshBestAfterEarlier.map((x) => x.id)
  );
  assert.equal(resorted.rankingsPendingResort, false);

  // 6. When prependedIds already match fresh Best order at the top, rankingsPendingResort stays false.
  const alignedFresh = [p1, p2, e1, e2, e3];
  const aligned = applyFrozenAndPrependedOrder(alignedFresh, {
    frozenIds: [e1.id, e2.id, e3.id],
    freezeExisting: true,
    prependedIds: [p1.id, p2.id],
  });
  assert.deepEqual(
    aligned.ordered.map((x) => x.id),
    [p1.id, p2.id, e1.id, e2.id, e3.id]
  );
  assert.equal(aligned.rankingsPendingResort, false);

  // 7. No duplicate rows even if an ID appears in both frozenIds and prependedIds.
  const overlap = applyFrozenAndPrependedOrder([e1, p1, e2], {
    frozenIds: [e1.id, p1.id, e2.id],
    freezeExisting: true,
    prependedIds: [p1.id],
  });
  assert.deepEqual(
    overlap.ordered.map((x) => x.id),
    [p1.id, e1.id, e2.id]
  );

  // 8. Existing scrolled rank-swap detection without prependedIds continues to work.
  const rankSwap = applyFrozenAndPrependedOrder([e2, e1, e3], {
    frozenIds: [e1.id, e2.id, e3.id],
    freezeExisting: true,
    prependedIds: [],
  });
  assert.deepEqual(
    rankSwap.ordered.map((x) => x.id),
    [e1.id, e2.id, e3.id]
  );
  assert.equal(rankSwap.rankingsPendingResort, true);
});

test('Option C miniCascadeGapWidth and shouldShowMiniCascadeGapLabel handle boundaries', () => {
  assert.equal(miniCascadeGapWidth(-5), 6);
  assert.equal(miniCascadeGapWidth(0), 6);
  assert.equal(miniCascadeGapWidth(5), 6);
  assert.equal(miniCascadeGapWidth(6), 6);
  assert.equal(miniCascadeGapWidth(10), 10);
  assert.equal(miniCascadeGapWidth(22), 22);
  assert.equal(miniCascadeGapWidth(46), 46);
  assert.equal(miniCascadeGapWidth(90), 46);
  assert.equal(miniCascadeGapWidth(Number.NaN), 10);

  assert.equal(shouldShowMiniCascadeGapLabel(-2), true);
  assert.equal(shouldShowMiniCascadeGapLabel(0), true);
  assert.equal(shouldShowMiniCascadeGapLabel(5), true);
  assert.equal(shouldShowMiniCascadeGapLabel(10), true);
  assert.equal(shouldShowMiniCascadeGapLabel(11), false);
  assert.equal(shouldShowMiniCascadeGapLabel(22), false);
  assert.equal(shouldShowMiniCascadeGapLabel(29), false);
  assert.equal(shouldShowMiniCascadeGapLabel(30), true);
  assert.equal(shouldShowMiniCascadeGapLabel(46), true);
  assert.equal(shouldShowMiniCascadeGapLabel(Number.NaN), false);
});

test('computeMiniCascadeRowLayout implements Option C ride-scaled pills with capped non-stretching gaps', () => {
  // Empty and single-leg cases.
  assert.deepEqual(
    computeMiniCascadeRowLayout({ chainWidth: 260, legDurations: [], legMinWidths: [], gapBuffers: [] }),
    { legWidths: [], gapWidths: [] }
  );
  assert.deepEqual(
    computeMiniCascadeRowLayout({ chainWidth: 260, legDurations: [80], legMinWidths: [52], gapBuffers: [] }),
    { legWidths: [260], gapWidths: [] }
  );

  // Bonn -> Schifferstadt 13:14-15:41: IC 2044 (127m) -> 5m -> S1 (15m).
  const icS1 = computeMiniCascadeRowLayout({
    chainWidth: 260,
    legDurations: [127, 15],
    legMinWidths: [52, 24],
    gapBuffers: [5],
  });
  assert.deepEqual(icS1.gapWidths, [6]);
  assert.equal(icS1.legWidths[0] + icS1.legWidths[1] + icS1.gapWidths[0], 260);
  assert.equal(icS1.legWidths[0], 227);
  assert.equal(icS1.legWidths[1], 27);

  // Long transfer capped at 46px (never stretches across card).
  const iceRe = computeMiniCascadeRowLayout({
    chainWidth: 260,
    legDurations: [85, 51],
    legMinWidths: [52, 32],
    gapBuffers: [90],
  });
  assert.deepEqual(iceRe.gapWidths, [46]);
  assert.equal(iceRe.legWidths[0] + iceRe.legWidths[1] + iceRe.gapWidths[0], 260);
  assert.ok(iceRe.legWidths[0] > iceRe.legWidths[1]);

  // 3-leg RB26 (35m) -> 22m -> ICE 919 (83m) -> 11m -> S3 (19m).
  const threeLeg = computeMiniCascadeRowLayout({
    chainWidth: 260,
    legDurations: [35, 83, 19],
    legMinWidths: [36, 52, 24],
    gapBuffers: [22, 11],
  });
  assert.deepEqual(threeLeg.gapWidths, [22, 11]);
  assert.equal(threeLeg.legWidths.reduce((a, b) => a + b, 0) + 33, 260);
  assert.ok(threeLeg.legWidths[1] > threeLeg.legWidths[0]);
  assert.ok(threeLeg.legWidths[0] > threeLeg.legWidths[2]);

  // Water-fill keeps tiny leg legible at minW when paired with very long leg.
  const tinyLeg = computeMiniCascadeRowLayout({
    chainWidth: 260,
    legDurations: [180, 3],
    legMinWidths: [52, 28],
    gapBuffers: [5],
  });
  assert.deepEqual(tinyLeg.gapWidths, [6]);
  assert.equal(tinyLeg.legWidths[1], 28);
  assert.equal(tinyLeg.legWidths[0], 226);

  // Narrow viewport compresses large gaps first so pills keep their natural minimums.
  const narrow = computeMiniCascadeRowLayout({
    chainWidth: 200,
    legDurations: [40, 80, 30, 20],
    legMinWidths: [36, 44, 34, 24],
    gapBuffers: [46, 20, 6],
  });
  const narrowSum =
    narrow.legWidths.reduce((a, b) => a + b, 0) + narrow.gapWidths.reduce((a, b) => a + b, 0);
  assert.equal(narrowSum, 200);
  assert.deepEqual(narrow.legWidths, [36, 44, 34, 24]); // sum = 138, gap budget = 62
  assert.equal(narrow.gapWidths.reduce((a, b) => a + b, 0), 62);
  assert.ok(narrow.gapWidths[0] >= narrow.gapWidths[1]);
  assert.ok(narrow.gapWidths[1] >= narrow.gapWidths[2]);

  // Extreme squeeze: all widths remain >= 1 and fit total width exactly.
  const squeezed = computeMiniCascadeRowLayout({
    chainWidth: 80,
    legDurations: [40, 80, 30, 20],
    legMinWidths: [40, 50, 40, 20],
    gapBuffers: [46, 46, 46],
  });
  const squeezedSum =
    squeezed.legWidths.reduce((a, b) => a + b, 0) + squeezed.gapWidths.reduce((a, b) => a + b, 0);
  assert.equal(squeezedSum, 80);
  assert.ok(squeezed.legWidths.every((w) => w >= 1));
  assert.ok(squeezed.gapWidths.every((g) => g >= 1));

  // Scale factor (density parity) and degenerate durations (0, negative, NaN).
  const scaled = computeMiniCascadeRowLayout({
    chainWidth: 520,
    legDurations: [0, -5, Number.NaN],
    legMinWidths: [80, 80, 80],
    gapBuffers: [5, 90],
    scale: 2,
  });
  assert.deepEqual(scaled.gapWidths, [12, 92]);
  assert.equal(
    scaled.legWidths.reduce((a, b) => a + b, 0) + scaled.gapWidths.reduce((a, b) => a + b, 0),
    520
  );

  // NaN / Infinity chainWidth and minGapFloor never emit NaN widths.
  const nanW = computeMiniCascadeRowLayout({
    chainWidth: Number.NaN,
    legDurations: [60, 20],
    legMinWidths: [40, 24],
    gapBuffers: [5],
    minGapFloor: Number.NaN,
  });
  assert.equal(nanW.legWidths.every((w) => Number.isFinite(w) && w >= 1), true);
  assert.equal(nanW.gapWidths.every((g) => Number.isFinite(g) && g >= 0), true);
  assert.equal(
    nanW.legWidths.reduce((a, b) => a + b, 0) + nanW.gapWidths.reduce((a, b) => a + b, 0),
    2
  );

  // Gap compression never stretches a tight gap above its cap or exceeds 46px max cap.
  const tightNotStretched = computeMiniCascadeRowLayout({
    chainWidth: 389,
    legDurations: [30, 30, 30, 30, 30, 30],
    legMinWidths: [40, 40, 40, 40, 40, 40],
    gapBuffers: [46, 46, 46, 46, 5],
  });
  assert.equal(
    tightNotStretched.legWidths.reduce((a, b) => a + b, 0) +
      tightNotStretched.gapWidths.reduce((a, b) => a + b, 0),
    389
  );
  assert.equal(tightNotStretched.gapWidths[4], 6);
  assert.ok(tightNotStretched.gapWidths.every((g, i) => g <= miniCascadeGapWidth([46, 46, 46, 46, 5][i])));

  const threeMaxCaps = computeMiniCascadeRowLayout({
    chainWidth: 287,
    legDurations: [30, 30, 30, 30],
    legMinWidths: [50, 50, 50, 50],
    gapBuffers: [46, 46, 46],
  });
  assert.equal(
    threeMaxCaps.legWidths.reduce((a, b) => a + b, 0) +
      threeMaxCaps.gapWidths.reduce((a, b) => a + b, 0),
    287
  );
  assert.ok(threeMaxCaps.gapWidths.every((g) => g <= 46));
  assert.deepEqual(threeMaxCaps.gapWidths, [29, 29, 29]);

  // Gap compression preserves relative ordering across density scales (regression for 336/20k inversions).
  const orderedGaps = computeMiniCascadeRowLayout({
    chainWidth: 1314,
    legDurations: [207, 2, 87, 161, 74, 108, 227],
    legMinWidths: [252, 165, 219, 105, 114, 63, 257],
    gapBuffers: [23, 15, -10, 61, 86, 21],
    scale: 3,
  });
  assert.equal(
    orderedGaps.legWidths.reduce((a, b) => a + b, 0) +
      orderedGaps.gapWidths.reduce((a, b) => a + b, 0),
    1314
  );
  assert.ok(orderedGaps.gapWidths[0] >= orderedGaps.gapWidths[5]); // 23m >= 21m
  assert.equal(orderedGaps.gapWidths[2], 18); // -10m capped at 6*3=18px
  assert.ok(orderedGaps.gapWidths[3] >= orderedGaps.gapWidths[0]); // 61m >= 23m
  assert.ok(orderedGaps.gapWidths[4] >= orderedGaps.gapWidths[3]); // 86m >= 61m
});
