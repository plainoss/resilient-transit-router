import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sanitizeStoredSearch } from '../src/searchSanitize.ts';

test('sanitizeStoredSearch rejects non-objects, arrays, and empty endpoints', () => {
  assert.equal(sanitizeStoredSearch(null), null);
  assert.equal(sanitizeStoredSearch(undefined), null);
  assert.equal(sanitizeStoredSearch('string'), null);
  assert.equal(sanitizeStoredSearch(42), null);
  assert.equal(sanitizeStoredSearch([]), null);
  assert.equal(sanitizeStoredSearch({}), null);
  assert.equal(sanitizeStoredSearch({ from: '   ', to: '' }), null);
  assert.equal(sanitizeStoredSearch({ from: 123, to: true }), null);
});

test('sanitizeStoredSearch preserves valid fields and strips invalid enums, NaN/Infinity, and malformed dates/times', () => {
  const res = sanitizeStoredSearch({
    from: 'FRA',
    to: 'MUC',
    date: '2026-12-24',
    time: '09:30',
    timeMode: 'arr',
    mode: 'sparpreis',
    transfers: 2,
    walk: 5,
    pace: 'relaxed3',
    style: 'safe',
    theta: 0.7,
    miss: 45,
    sort: 'best',
    pareto: true,
    fastest: false,
    chart: true,
    shadows: false,
    winStart: 480,
    winSpan: 180,
    sim: 'trip1:15',
    extraUnknown: 'dropped',
  });
  assert.deepEqual(res, {
    from: 'FRA',
    to: 'MUC',
    date: '2026-12-24',
    time: '09:30',
    timeMode: 'arr',
    mode: 'sparpreis',
    transfers: 2,
    walk: 5,
    pace: 'relaxed3',
    style: 'safe',
    theta: 0.7,
    miss: 45,
    sort: 'best',
    pareto: true,
    fastest: false,
    chart: true,
    shadows: false,
    winStart: 480,
    winSpan: 180,
    sim: 'trip1:15',
  });

  const dirty = sanitizeStoredSearch({
    from: 'FRA',
    date: '24-12-2026',
    time: '9am',
    timeMode: 'invalid',
    mode: 'bahn100',
    transfers: Number.NaN,
    walk: Number.POSITIVE_INFINITY,
    pace: 'sprint',
    style: 'yolo',
    theta: '0.5',
    miss: Number.NEGATIVE_INFINITY,
    sort: 'random',
    pareto: 'true',
    fastest: 1,
    winStart: Number.NaN,
    winSpan: null,
    sim: 123,
  });
  assert.deepEqual(dirty, { from: 'FRA' });
});

test('sanitizeStoredSearch accepts single endpoint searches', () => {
  assert.deepEqual(sanitizeStoredSearch({ to: 'ZRH', time: '8:05' }), {
    to: 'ZRH',
    time: '8:05',
  });
});
