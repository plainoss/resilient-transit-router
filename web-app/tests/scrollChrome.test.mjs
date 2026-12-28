import assert from 'node:assert/strict';
import test from 'node:test';
import { createScrollChromeState, stepScrollChrome } from '../src/scrollChrome.ts';

test('hides after downward threshold past header and reveals on upward threshold', () => {
  let s = createScrollChromeState(0);
  assert.equal(s.hidden, false);
  assert.equal(s.scrolled, false);

  // Near top: stays visible even with downward scroll.
  s = stepScrollChrome(s, 50, 2000, 800);
  assert.equal(s.hidden, false);
  assert.equal(s.scrolled, true);

  // Past hideAfterY with small delta (75 - 50 = 25 < 28px): still visible.
  s = stepScrollChrome(s, 75, 2000, 800);
  assert.equal(s.hidden, false);

  // Enough accumulated downward delta (25 + 25 = 50 >= 28px) past hideAfterY: hides.
  s = stepScrollChrome(s, 100, 2000, 800);
  assert.equal(s.hidden, true);

  // Small upward jitter (10px < 16px): stays hidden.
  s = stepScrollChrome(s, 90, 2000, 800);
  assert.equal(s.hidden, true);

  // Deliberate upward scroll (10 + 12 = 22 >= 16px): reveals.
  s = stepScrollChrome(s, 78, 2000, 800);
  assert.equal(s.hidden, false);
});

test('clamps Safari rubber-band overscroll at top and bottom', () => {
  let s = createScrollChromeState(0);
  // Negative overscroll at top stays visible and not scrolled.
  s = stepScrollChrome(s, -40, 2000, 800);
  assert.equal(s.hidden, false);
  assert.equal(s.scrolled, false);
  assert.equal(s.lastY, 0);

  // Scroll down to bottom and hide.
  s = stepScrollChrome(s, 1200, 2000, 800);
  assert.equal(s.hidden, true);

  // Bounce past max scroll and recoil back to max scroll: must not reveal as "scrolling up".
  s = stepScrollChrome(s, 1260, 2000, 800);
  assert.equal(s.lastY, 1200);
  assert.equal(s.hidden, true);
  s = stepScrollChrome(s, 1200, 2000, 800);
  assert.equal(s.hidden, true);
});

test('never hides when locked, at top, or when page cannot scroll', () => {
  let s = createScrollChromeState(0);
  // Non-scrollable page stays visible.
  s = stepScrollChrome(s, 120, 600, 800);
  assert.equal(s.hidden, false);
  assert.equal(s.scrolled, false);

  // Locked (e.g., popover open) forces visible.
  s = stepScrollChrome(s, 200, 2000, 800);
  assert.equal(s.hidden, true);
  s = stepScrollChrome(s, 250, 2000, 800, { locked: true });
  assert.equal(s.hidden, false);

  // Returning near top reveals immediately even with small delta.
  s = stepScrollChrome(s, 400, 2000, 800);
  assert.equal(s.hidden, true);
  s = stepScrollChrome(s, 60, 2000, 800);
  assert.equal(s.hidden, false);
});

test('direction flip resets accumulated delta', () => {
  let s = stepScrollChrome(createScrollChromeState(100), 120, 2000, 800);
  assert.equal(s.hidden, false);
  // Slight upward tick resets downward accumulator.
  s = stepScrollChrome(s, 118, 2000, 800);
  assert.equal(s.hidden, false);
  // Another 20px down is still < 28px threshold.
  s = stepScrollChrome(s, 138, 2000, 800);
  assert.equal(s.hidden, false);
  // Crossing threshold hides.
  s = stepScrollChrome(s, 148, 2000, 800);
  assert.equal(s.hidden, true);
});
