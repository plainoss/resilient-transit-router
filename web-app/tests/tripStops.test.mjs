import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sliceTripStopsBySegment, tripCacheKey } from '../src/tripStops.ts';
import { berlinCurrentMin, berlinTodayISO } from '../src/utils.ts';

function mkStop(seq, station_id, station_name, segment = 'ridden') {
  return {
    seq,
    station_id,
    station_name,
    arr_min: 600 + seq * 10,
    dep_min: 602 + seq * 10,
    expected_delay_min: 0,
    expected_arr_delay_min: 0,
    expected_dep_delay_min: 0,
    live_delay_min: null,
    live_arr_delay_min: null,
    live_dep_delay_min: null,
    live_canceled: false,
    is_bottleneck_hub: false,
    avg_added_delay: 0,
    segment,
  };
}

test('tripCacheKey ignores endpoints and sim parameter', () => {
  assert.equal(tripCacheKey('trip-123', '2026-12-24'), 'trip-123|2026-12-24');
});

test('sliceTripStopsBySegment computes upstream / ridden / mid / onward client-side', () => {
  const stops = [
    mkStop(1, 'de:08111:100', 'Basel SBB', 'ridden'),
    mkStop(2, 'de:08111:200', 'Freiburg', 'ridden'),
    mkStop(3, 'de:08111:300', 'Karlsruhe', 'ridden'),
    mkStop(4, 'de:08111:400', 'Mannheim', 'ridden'),
    mkStop(5, 'de:08111:500', 'Frankfurt', 'ridden'),
  ];

  const seg = sliceTripStopsBySegment(stops, 'de:08111:200', 'de:08111:400');
  assert.deepEqual(
    seg.upstream.map((s) => s.station_name),
    ['Basel SBB']
  );
  assert.deepEqual(
    seg.ridden.map((s) => s.station_name),
    ['Freiburg', 'Karlsruhe', 'Mannheim']
  );
  assert.deepEqual(
    seg.mid.map((s) => s.station_name),
    ['Karlsruhe']
  );
  assert.deepEqual(
    seg.onward.map((s) => s.station_name),
    ['Frankfurt']
  );
});

test('sliceTripStopsBySegment falls back to server segment tags when endpoints are absent', () => {
  const stops = [
    mkStop(1, 's1', 'A', 'upstream'),
    mkStop(2, 's2', 'B', 'ridden'),
    mkStop(3, 's3', 'C', 'ridden'),
    mkStop(4, 's4', 'D', 'ridden'),
    mkStop(5, 's5', 'E', 'onward'),
  ];
  const seg = sliceTripStopsBySegment(stops, null, null);
  assert.equal(seg.upstream.length, 1);
  assert.equal(seg.ridden.length, 3);
  assert.deepEqual(seg.mid.map((s) => s.station_name), ['C']);
  assert.equal(seg.onward.length, 1);
});

test('sliceTripStopsBySegment handles empty stop list safely', () => {
  const seg = sliceTripStopsBySegment([], 'a', 'b');
  assert.deepEqual(seg.upstream, []);
  assert.deepEqual(seg.ridden, []);
  assert.deepEqual(seg.mid, []);
  assert.deepEqual(seg.onward, []);
});

test('berlinTodayISO and berlinCurrentMin format Europe/Berlin around UTC midnight', () => {
  // 2026-12-24T23:30:00Z is 2026-12-25 00:30 CET in Europe/Berlin!
  const winterRollover = Date.UTC(2026, 11, 24, 23, 30, 0);
  assert.equal(berlinTodayISO(winterRollover), '2026-12-25');
  assert.equal(berlinCurrentMin(winterRollover), 30);

  // 2026-07-10T22:15:00Z is 2026-07-11 00:15 CEST in Europe/Berlin!
  const summerRollover = Date.UTC(2026, 6, 10, 22, 15, 0);
  assert.equal(berlinTodayISO(summerRollover), '2026-07-11');
  assert.equal(berlinCurrentMin(summerRollover), 15);
});
