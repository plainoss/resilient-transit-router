import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  INITIAL_ROUTE_DATA_STATE,
  MAX_ROUTE_CACHE_ENTRIES,
  routeDataReducer,
} from '../src/context/routeDataReducer.ts';

function mkResp(id) {
  return {
    origin_name: id,
    dest_name: 'MUC',
    date: '2026-12-24',
    mode: 'flex',
    risk_profile: 'balanced',
    theta: 0.05,
    miss_penalty_min: 10,
    walk_offset_min: 0,
    deadline_min: null,
    fastest_expected_duration_min: null,
    target_duration_bound_min: null,
    subgraph_trips: 0,
    subgraph_connections: 0,
    query_ms: 1,
    delay_bin_upper: [],
    delay_bin_labels: [],
    itineraries: [],
    best_tradeoff_id: null,
    best_reliable_id: null,
    best_mean_id: null,
    best_cvar90_id: null,
    best_p90_id: null,
    live: { active: true, total_updates: 0, delayed_trips: 0, cancelled_trips: 0 },
  };
}

test('routeDataReducer updates state atomically and preserves identity on no-op actions', () => {
  const s0 = INITIAL_ROUTE_DATA_STATE;
  assert.equal(routeDataReducer(s0, { type: 'set_loading', value: false }), s0);
  const s1 = routeDataReducer(s0, { type: 'set_loading', value: true });
  assert.equal(s1.loading, true);
  const s2 = routeDataReducer(s1, { type: 'bump_rt_refresh_seq' });
  assert.equal(s2.rtRefreshSeq, 1);
  const r = mkResp('FRA');
  const s3 = routeDataReducer(s2, { type: 'set_route_data', value: r });
  assert.equal(s3.routeData, r);
  const s4 = routeDataReducer(s3, { type: 'set_route_data', value: (prev) => prev });
  assert.equal(s4, s3);
});

test('routeDataReducer query cache enforces LRU eviction and hydrates hits cleanly', () => {
  let state = INITIAL_ROUTE_DATA_STATE;
  for (let i = 0; i < MAX_ROUTE_CACHE_ENTRIES + 3; i++) {
    state = routeDataReducer(state, {
      type: 'put_cache',
      key: `k${i}`,
      entry: {
        data: mkResp(`S${i}`),
        minDepMin: 500 + i,
        laterExhausted: i % 2 === 0,
        committedAtMs: 1000 + i,
      },
    });
  }
  assert.equal(state.queryCacheOrder.length, MAX_ROUTE_CACHE_ENTRIES);
  assert.equal(state.queryCache.k0, undefined);
  assert.equal(state.queryCache.k1, undefined);
  assert.equal(state.queryCache.k2, undefined);
  assert.ok(state.queryCache.k3);

  const hydrated = routeDataReducer(
    { ...state, error: 'stale error' },
    { type: 'hydrate_from_cache', key: 'k5' }
  );
  assert.equal(hydrated.routeData?.origin_name, 'S5');
  assert.equal(hydrated.loadedMinDepMin, 505);
  assert.equal(hydrated.loadedDataKey, 'k5');
  assert.equal(hydrated.error, null);

  const miss = routeDataReducer(state, { type: 'hydrate_from_cache', key: 'missing' });
  assert.equal(miss, state);
});
