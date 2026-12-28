import { useEffect, useRef, useState } from 'react';

export interface ScrollChromeState {
  hidden: boolean;
  scrolled: boolean;
  lastY: number;
  accumDelta: number;
}

export interface ScrollChromeOptions {
  /** Keep the chrome visible (e.g., while a header popover/dialog is open). */
  locked?: boolean;
  /** Scroll offset below which the bar is considered "scrolled" (for subtle elevation). */
  scrolledOffset?: number;
  /** Scroll offset near the top where the bar is always shown. */
  topRevealOffset?: number;
  /** Minimum scroll offset before hiding on downward scroll. */
  hideAfterY?: number;
  /** Accumulated downward scroll delta (px) needed to hide the bar. */
  hideThreshold?: number;
  /** Accumulated upward scroll delta (px) needed to reveal the bar. */
  showThreshold?: number;
}

export function createScrollChromeState(initialY = 0): ScrollChromeState {
  const y = Math.max(0, initialY);
  return {
    hidden: false,
    scrolled: y > 8,
    lastY: y,
    accumDelta: 0,
  };
}

/**
 * Pure state step for hide-on-scroll header chrome.
 * Clamps scrollY to [0, maxScroll] so Safari rubber-band overscroll never flips direction.
 */
export function stepScrollChrome(
  state: ScrollChromeState,
  rawScrollY: number,
  scrollHeight: number,
  innerHeight: number,
  opts: ScrollChromeOptions = {}
): ScrollChromeState {
  const scrolledOffset = opts.scrolledOffset ?? 8;
  const topRevealOffset = opts.topRevealOffset ?? 64;
  const hideAfterY = opts.hideAfterY ?? 72;
  const hideThreshold = opts.hideThreshold ?? 28;
  const showThreshold = opts.showThreshold ?? 16;

  const maxY = Math.max(0, scrollHeight - innerHeight);
  const y = Math.max(0, Math.min(rawScrollY, maxY));
  const scrolled = y > scrolledOffset;

  if (opts.locked || y <= topRevealOffset) {
    if (!state.hidden && state.scrolled === scrolled && state.lastY === y && state.accumDelta === 0) {
      return state;
    }
    return { hidden: false, scrolled, lastY: y, accumDelta: 0 };
  }

  const delta = y - state.lastY;
  if (delta === 0) {
    if (state.scrolled === scrolled) return state;
    return { ...state, scrolled };
  }

  if (delta > 0) {
    const accum = state.accumDelta < 0 ? delta : state.accumDelta + delta;
    const willHide = state.hidden || (y > hideAfterY && accum >= hideThreshold);
    const nextAccum = willHide && !state.hidden ? 0 : accum;
    if (
      state.hidden === willHide &&
      state.scrolled === scrolled &&
      state.lastY === y &&
      state.accumDelta === nextAccum
    ) {
      return state;
    }
    return { hidden: willHide, scrolled, lastY: y, accumDelta: nextAccum };
  }

  const accum = state.accumDelta > 0 ? delta : state.accumDelta + delta;
  const willHide = state.hidden && accum > -showThreshold;
  const nextAccum = !willHide && state.hidden ? 0 : accum;
  if (
    state.hidden === willHide &&
    state.scrolled === scrolled &&
    state.lastY === y &&
    state.accumDelta === nextAccum
  ) {
    return state;
  }
  return { hidden: willHide, scrolled, lastY: y, accumDelta: nextAccum };
}

let suppressUntilMs = 0;

/**
 * Temporarily suppresses hide/show direction changes for programmatic scroll
 * adjustments (e.g., scroll anchoring when prepending earlier departures).
 */
export function suppressScrollChrome(durationMs = 250): void {
  suppressUntilMs = Math.max(suppressUntilMs, Date.now() + durationMs);
}

/**
 * Tracks scroll direction on the window with rAF throttling and hysteresis.
 * Resets visibility when `locked` becomes true or `resetKey` changes.
 */
export function useHideOnScroll({
  locked = false,
  resetKey = '',
}: {
  locked?: boolean;
  resetKey?: string;
}): { hidden: boolean; scrolled: boolean } {
  const [view, setView] = useState<{ hidden: boolean; scrolled: boolean }>(() => {
    const y = typeof window !== 'undefined' ? window.scrollY : 0;
    return { hidden: false, scrolled: y > 8 };
  });
  const stateRef = useRef<ScrollChromeState>(
    createScrollChromeState(typeof window !== 'undefined' ? window.scrollY : 0)
  );
  const lockedRef = useRef(locked);
  lockedRef.current = locked;

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const y = Math.max(0, window.scrollY);
    stateRef.current = { hidden: false, scrolled: y > 8, lastY: y, accumDelta: 0 };
    setView((prev) =>
      !prev.hidden && prev.scrolled === (y > 8) ? prev : { hidden: false, scrolled: y > 8 }
    );
  }, [locked, resetKey]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    let rafId: number | null = null;

    const flush = () => {
      rafId = null;
      const scrollHeight = document.documentElement.scrollHeight;
      const innerHeight = window.innerHeight;
      const maxY = Math.max(0, scrollHeight - innerHeight);
      const clampedY = Math.max(0, Math.min(window.scrollY, maxY));

      if (Date.now() < suppressUntilMs) {
        const scrolled = clampedY > 8;
        const nextHidden = lockedRef.current || clampedY <= 64 ? false : stateRef.current.hidden;
        stateRef.current = {
          hidden: nextHidden,
          scrolled,
          lastY: clampedY,
          accumDelta: 0,
        };
        setView((prev) =>
          prev.hidden === nextHidden && prev.scrolled === scrolled
            ? prev
            : { hidden: nextHidden, scrolled }
        );
        return;
      }

      const next = stepScrollChrome(
        stateRef.current,
        window.scrollY,
        scrollHeight,
        innerHeight,
        { locked: lockedRef.current }
      );
      stateRef.current = next;
      setView((prev) =>
        prev.hidden === next.hidden && prev.scrolled === next.scrolled
          ? prev
          : { hidden: next.hidden, scrolled: next.scrolled }
      );
    };

    const onScrollOrResize = () => {
      if (rafId == null) {
        rafId = window.requestAnimationFrame(flush);
      }
    };

    flush();
    window.addEventListener('scroll', onScrollOrResize, { passive: true });
    window.addEventListener('resize', onScrollOrResize, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScrollOrResize);
      window.removeEventListener('resize', onScrollOrResize);
      if (rafId != null) window.cancelAnimationFrame(rafId);
    };
  }, []);

  return view;
}
