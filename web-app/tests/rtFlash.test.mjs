import assert from 'node:assert/strict';
import test from 'node:test';
import {
  RT_FLASH_MS,
  advanceLiveFlashState,
  computeLiveFlashDiff,
  createLiveFlashState,
  rtFlashClass,
  snapshotActiveTokens,
} from '../src/rtFlash.ts';

test('rtFlashClass returns expected CSS class names', () => {
  assert.equal(rtFlashClass(undefined), '');
  assert.equal(rtFlashClass(false), '');
  assert.equal(rtFlashClass(0), '');
  assert.equal(rtFlashClass(true), ' rt-flash');
  assert.equal(rtFlashClass(1), ' rt-flash');
  assert.equal(rtFlashClass(2), ' rt-flash-b');
  assert.equal(rtFlashClass(3), ' rt-flash');
  assert.equal(rtFlashClass(4), ' rt-flash-b');
});

test('computeLiveFlashDiff does not report newly added keys', () => {
  const prev = new Map([['dbDep', '0']]);
  const { changed, nextMap } = computeLiveFlashDiff(prev, {
    dbDep: '0',
    dbArr: '5',
    track: '7|1',
  });
  assert.deepEqual(changed, []);
  assert.equal(nextMap.get('dbDep'), '0');
  assert.equal(nextMap.get('dbArr'), '5');
  assert.equal(nextMap.get('track'), '7|1');
});

test('computeLiveFlashDiff reports strictly changed existing keys', () => {
  const prev = new Map([
    ['dbDep', '0'],
    ['dbArr', '0'],
    ['track', '7|0'],
    ['okPill', '95%'],
  ]);
  const { changed } = computeLiveFlashDiff(prev, {
    dbDep: '5',
    dbArr: '0',
    track: '9|1',
    okPill: '95%',
  });
  assert.deepEqual(changed, ['dbDep', 'track']);
});

test('advanceLiveFlashState stays silent on initial seed and unchanged updates', () => {
  const st = createLiveFlashState('itin-1');
  const first = advanceLiveFlashState(
    st,
    'itin-1',
    { dbDep: '4', track: '3|1', okPill: '88%' },
    1000
  );
  assert.equal(first.activeChanged, false);
  assert.deepEqual(snapshotActiveTokens(st.active), {});

  const second = advanceLiveFlashState(
    st,
    'itin-1',
    { dbDep: '4', track: '3|1', okPill: '88%' },
    2000
  );
  assert.equal(second.activeChanged, false);
  assert.deepEqual(snapshotActiveTokens(st.active), {});
});

test('advanceLiveFlashState flashes only changed cells, alternates on re-trigger, and expires cleanly', () => {
  const st = createLiveFlashState('itin-1');
  advanceLiveFlashState(st, 'itin-1', { dbDep: '0', dbArr: '0', okPill: '90%' }, 1000);

  // First live change: only dbDep changes
  const r1 = advanceLiveFlashState(st, 'itin-1', { dbDep: '6', dbArr: '0', okPill: '90%' }, 2000);
  assert.equal(r1.activeChanged, true);
  assert.equal(r1.nextExpireInMs, RT_FLASH_MS);
  const t1 = snapshotActiveTokens(st.active);
  assert.equal(Object.keys(t1).length, 1);
  assert.equal(rtFlashClass(t1.dbDep), ' rt-flash');
  assert.equal(t1.dbArr, undefined);

  // Rapid second change to same cell before expiry: alternates class to replay CSS animation
  const r2 = advanceLiveFlashState(st, 'itin-1', { dbDep: '10', dbArr: '0', okPill: '90%' }, 2500);
  assert.equal(r2.activeChanged, true);
  const t2 = snapshotActiveTokens(st.active);
  assert.notEqual(rtFlashClass(t2.dbDep), rtFlashClass(t1.dbDep));
  assert.equal(rtFlashClass(t2.dbDep), ' rt-flash-b');

  // After expiry: clears cleanly
  const r3 = advanceLiveFlashState(st, 'itin-1', { dbDep: '10', dbArr: '0', okPill: '90%' }, 2500 + RT_FLASH_MS);
  assert.equal(r3.activeChanged, true);
  assert.equal(r3.nextExpireInMs, null);
  assert.deepEqual(snapshotActiveTokens(st.active), {});
});

test('advanceLiveFlashState resets silently when entity/sim resetKey changes', () => {
  const st = createLiveFlashState('itin-1|');
  advanceLiveFlashState(st, 'itin-1|', { dbDep: '0', okPill: '95%' }, 1000);
  advanceLiveFlashState(st, 'itin-1|', { dbDep: '12', okPill: '70%' }, 2000);
  assert.equal(st.active.size, 2);

  // Switching simKey clears active flashes and reseeds silently without flashing
  const r = advanceLiveFlashState(st, 'itin-1|T1:15', { dbDep: '15', okPill: '50%' }, 2100);
  assert.equal(r.activeChanged, true);
  assert.equal(r.nextExpireInMs, null);
  assert.deepEqual(snapshotActiveTokens(st.active), {});
});

test('advanceLiveFlashState does not flash when collapsed inline stops re-expand', () => {
  const st = createLiveFlashState('detail-1');
  advanceLiveFlashState(st, 'detail-1', { 'ep:0:dep:db': '0' }, 1000);

  // Expand inline stops -> seeded silently
  const exp1 = advanceLiveFlashState(
    st,
    'detail-1',
    { 'ep:0:dep:db': '0', 'stop:T1:2:dep:db': '3' },
    1100
  );
  assert.equal(exp1.activeChanged, false);
  assert.deepEqual(snapshotActiveTokens(st.active), {});

  // Live update changes stop delay -> flashes strictly that stop
  const upd = advanceLiveFlashState(
    st,
    'detail-1',
    { 'ep:0:dep:db': '0', 'stop:T1:2:dep:db': '8' },
    1200
  );
  assert.equal(upd.activeChanged, true);
  assert.deepEqual(Object.keys(snapshotActiveTokens(st.active)), ['stop:T1:2:dep:db']);

  // Collapse inline stops -> clears stop key from active & prevValues
  const col = advanceLiveFlashState(st, 'detail-1', { 'ep:0:dep:db': '0' }, 1300);
  assert.equal(col.activeChanged, true);
  assert.deepEqual(snapshotActiveTokens(st.active), {});

  // Re-expand with newer value -> seeds silently without flashing
  const exp2 = advanceLiveFlashState(
    st,
    'detail-1',
    { 'ep:0:dep:db': '0', 'stop:T1:2:dep:db': '11' },
    1400
  );
  assert.equal(exp2.activeChanged, false);
  assert.deepEqual(snapshotActiveTokens(st.active), {});
});

test('advanceLiveFlashState prunes expired keys independently while preserving newer flashes', () => {
  const st = createLiveFlashState('trip-1');
  advanceLiveFlashState(st, 'trip-1', { 'stop:1:arr:db': '0', 'stop:2:arr:db': '0' }, 1000);

  const r1 = advanceLiveFlashState(st, 'trip-1', { 'stop:1:arr:db': '4', 'stop:2:arr:db': '0' }, 1100);
  assert.equal(r1.activeChanged, true);
  assert.equal(r1.nextExpireInMs, RT_FLASH_MS);

  const r2 = advanceLiveFlashState(st, 'trip-1', { 'stop:1:arr:db': '4', 'stop:2:arr:db': '7' }, 1600);
  assert.equal(r2.activeChanged, true);
  assert.equal(r2.nextExpireInMs, 1100 + RT_FLASH_MS - 1600);

  // Stop 1 expires, Stop 2 stays active
  const r3 = advanceLiveFlashState(
    st,
    'trip-1',
    { 'stop:1:arr:db': '4', 'stop:2:arr:db': '7' },
    1100 + RT_FLASH_MS
  );
  assert.equal(r3.activeChanged, true);
  assert.deepEqual(Object.keys(snapshotActiveTokens(st.active)), ['stop:2:arr:db']);
  assert.equal(r3.nextExpireInMs, 500);

  // Stop 2 expires cleanly
  const r4 = advanceLiveFlashState(
    st,
    'trip-1',
    { 'stop:1:arr:db': '4', 'stop:2:arr:db': '7' },
    1600 + RT_FLASH_MS
  );
  assert.equal(r4.activeChanged, true);
  assert.equal(r4.nextExpireInMs, null);
  assert.deepEqual(snapshotActiveTokens(st.active), {});
});

test('advanceLiveFlashState uses own-property check when pruning removed keys', () => {
  const st = createLiveFlashState('edge-1');
  advanceLiveFlashState(st, 'edge-1', { toString: 'a', dbDep: '0' }, 1000);
  advanceLiveFlashState(st, 'edge-1', { toString: 'b', dbDep: '0' }, 1100);
  assert.deepEqual(Object.keys(snapshotActiveTokens(st.active)), ['toString']);

  // Removing own property `toString` must clear its active flash (not be fooled by Object.prototype.toString)
  const r = advanceLiveFlashState(st, 'edge-1', { dbDep: '0' }, 1200);
  assert.equal(r.activeChanged, true);
  assert.deepEqual(snapshotActiveTokens(st.active), {});
});
