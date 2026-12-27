import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  buildCascadeScenarios,
  computeRouteCoverTarget,
  detailDroppedItineraryState,
  formatTrainLabel,
  pruneSlowerConnections,
  shortHubName,
  simulatedTransferGapMin,
  applyOptimisticSimCancel,
} from '../src/utils.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const contractsDir = path.resolve(__dirname, '../../fixtures/contracts');

function readContract(name) {
  return JSON.parse(fs.readFileSync(path.join(contractsDir, name), 'utf8'));
}

function toTsItinerary(item) {
  return {
    id: item.id,
    dep_min: item.dep_min,
    arr_min: item.scheduled_arr_min,
    scheduled_dep_min: item.dep_min,
    scheduled_arr_min: item.scheduled_arr_min,
    scheduled_duration_min: item.eff_dur_min,
    effective_dep_min: item.dep_min,
    effective_arr_min: item.eff_arr_min,
    effective_duration_min: item.eff_dur_min,
    transfers: item.transfers,
    is_canceled: item.is_canceled,
    has_delayed_earlier_catch: item.has_delayed_earlier_catch,
    metrics: {
      has_forecast: item.expected_arr_min != null || item.prob_no_missed_transfer != null,
      prob_no_missed_transfer: item.prob_no_missed_transfer,
      prob_arrive_by_deadline: item.prob_arrive_by_deadline,
      expected_arr_min: item.expected_arr_min,
      cvar90_arr_min: item.cvar90_arr_min,
      expected_duration_min: item.expected_duration_min,
    },
    legs: item.legs.map((l) => ({
      trip_id: l.trip_id,
      live_canceled: l.live_canceled,
      p_cancel: l.p_cancel,
      live_delay_min: l.live_delay_min,
      expected_arr_delay_min: l.expected_arr_delay_min,
    })),
    transfer_nodes: item.transfer_nodes.map((tn) => ({
      effective_buffer_min: tn.effective_buffer_min,
      scheduled_buffer_min: tn.scheduled_buffer_min,
      floor_walk_min: tn.floor_walk_min,
      min_transfer_min: tn.min_transfer_min,
      catch_prob: tn.catch_prob,
      fallbacks: tn.top_fallback_trip_id
        ? [{ next_trip_id: tn.top_fallback_trip_id, trigger_prob: 0.99, fallback_legs: [{ trip_id: tn.top_fallback_trip_id }] }]
        : [],
    })),
  };
}

test('Contract: pruning_and_winners.json matches Rust planner_views bit-for-bit', () => {
  const doc = readContract('pruning_and_winners.json');
  assert.equal(doc.version, 1);

  for (const c of doc.cases) {
    const tsItems = c.items.map(toTsItinerary);
    const toCompact = (res) =>
      new Map([...res.hiddenBy.entries()].map(([k, v]) => [k, { witnessId: v.witness.id, reason: v.reason }]));
    const actual = toCompact(pruneSlowerConnections(tsItems, { bestTradeoffId: c.best_tradeoff_id ?? null, deadlineMin: c.deadline_min ?? null }));
    const expectedMap = new Map(
      Object.entries(c.expected_pruned_by).map(([k, v]) => [k, { witnessId: v.witness_id, reason: v.reason }])
    );
    assert.deepEqual(actual, expectedMap, `forward mismatch in case ${c.id}`);

    // Reverse input order must be strictly identical (order-independent pagination).
    const actualRev = toCompact(pruneSlowerConnections([...tsItems].reverse(), { bestTradeoffId: c.best_tradeoff_id ?? null, deadlineMin: c.deadline_min ?? null }));
    assert.deepEqual(actualRev, expectedMap, `reverse mismatch in case ${c.id}`);
  }
});

test('Contract: cascade_and_buffers.json matches Rust build_cascade_scenarios & buffer slack', () => {
  const doc = readContract('cascade_and_buffers.json');
  assert.equal(doc.version, 1);

  for (const bc of doc.buffer_cases) {
    const planBuf = bc.expected_credited_buffer_min ?? bc.effective_buffer_min;
    const slack = planBuf - bc.min_transfer_min;
    assert.equal(slack, bc.expected_model_plan_slack_min, `buffer slack mismatch on ${bc.id}`);
  }

  for (const cc of doc.cascade_cases) {
    const inp = cc.input;
    const tsIt = {
      id: cc.id,
      transfers: inp.transfers,
      dep_min: inp.eff_dep_min,
      arr_min: inp.scheduled_arr_min,
      scheduled_dep_min: inp.eff_dep_min,
      scheduled_arr_min: inp.scheduled_arr_min,
      effective_dep_min: inp.eff_dep_min,
      effective_arr_min: inp.eff_arr_min,
      effective_duration_min: inp.eff_dur_min,
      has_delayed_earlier_catch: inp.has_delayed_earlier_catch,
      forecast_status: inp.forecast_status,
      metrics: {
        has_forecast: inp.has_forecast,
        expected_arr_min: inp.expected_arr_min,
        prob_no_missed_transfer: inp.prob_no_missed_transfer,
      },
      legs: inp.legs.map((l) => ({
        trip_id: l.trip_id,
        route_short: l.route_short,
        dep_min: l.eff_dep_min,
        arr_min: l.eff_arr_min,
        live_canceled: l.live_canceled,
        live_arr_delay_min: l.has_db_arr_delay ? 0 : null,
        p_cancel: l.p_cancel,
      })),
      transfer_nodes: inp.transfer_nodes,
      origin_cancel_fallbacks: inp.origin_cancel_fallbacks,
    };
    const scenarios = buildCascadeScenarios(tsIt);
    assert.equal(scenarios.length, cc.expected.scenario_count, `scenario count mismatch on ${cc.id}`);
    assert.equal(scenarios[0].id, cc.expected.first_id);
    assert.ok(
      scenarios[1].title.includes(cc.expected.second_title_contains),
      `case ${cc.id}: title ${JSON.stringify(scenarios[1].title)} missing ${JSON.stringify(cc.expected.second_title_contains)}`
    );
    assert.equal(scenarios[1].delta, cc.expected.second_delta, `case ${cc.id}: delta mismatch`);
    assert.equal(scenarios[1].prob, cc.expected.second_prob, `case ${cc.id}: prob mismatch`);
  }
});

test('Contract: labels_and_platforms.json matches formatTrainLabel & shortHubName', () => {
  const doc = readContract('labels_and_platforms.json');
  assert.equal(doc.version, 1);

  for (const row of doc.train_labels) {
    assert.equal(formatTrainLabel(row.route_short, row.train_cat), row.expected);
  }
  for (const row of doc.short_hub_names) {
    assert.equal(shortHubName(row.input), row.expected);
    assert.ok(!/[a-zäöüß]Hbf\b/.test(shortHubName(row.input)), `glued Hbf in ${shortHubName(row.input)}`);
  }
});

test('Contract: whatif_and_pagination.json matches TS what-if & arrive-by pagination guards', () => {
  const doc = readContract('whatif_and_pagination.json');
  assert.equal(doc.version, 1);

  for (const c of doc.sim_transfer_gap_cases) {
    assert.equal(simulatedTransferGapMin(c.input), c.expected, c.id);
  }
  for (const c of doc.cover_target_cases) {
    assert.equal(computeRouteCoverTarget(c.input), c.expected, c.id);
  }
  for (const c of doc.dropped_state_cases) {
    assert.equal(detailDroppedItineraryState(c.input), c.expected, c.id);
  }

  // Optimistic sim-cancel strikes ONLY canceled leg and clears boarding tips on all legs
  const baseIt = {
    id: 'it_sim_cancel',
    is_canceled: false,
    legs: [
      { trip_id: 't1', live_canceled: false, boarding_suggestion: { bucket: 'Front' } },
      { trip_id: 't2', live_canceled: false, boarding_suggestion: { bucket: 'Rear' } },
    ],
  };
  const simIt = applyOptimisticSimCancel(baseIt, { t1: { canceled: true } });
  assert.equal(simIt.is_canceled, true);
  assert.equal(simIt.legs[0].live_canceled, true);
  assert.equal(simIt.legs[1].live_canceled, false);
  assert.equal(simIt.legs[0].boarding_suggestion, null);
  assert.equal(simIt.legs[1].boarding_suggestion, null);
});
