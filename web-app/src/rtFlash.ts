import { useLayoutEffect, useRef, useState } from 'react';

export const RT_FLASH_MS = 1450;

export interface FlashEntry {
  /** Monotonic positive integer; odd -> `rt-flash`, even -> `rt-flash-b` to replay CSS animation cleanly. */
  token: number;
  expiresAt: number;
}

export interface LiveFlashState {
  resetKey: string;
  prevValues: Map<string, string>;
  active: Map<string, FlashEntry>;
  seq: number;
}

/**
 * Returns the CSS flash class for a change token.
 * - `false` / `undefined` / `0` -> `''`
 * - `true` -> `' rt-flash'`
 * - positive number -> alternates `' rt-flash'` / `' rt-flash-b'` so consecutive updates replay immediately.
 */
export function rtFlashClass(token?: boolean | number): string {
  if (!token) return '';
  if (token === true) return ' rt-flash';
  return token % 2 === 1 ? ' rt-flash' : ' rt-flash-b';
}

/**
 * Computes which keys changed compared to `prevValues`.
 * Keys absent from `prevValues` are seeded silently into `nextMap` and NEVER returned in `changed`
 * (preventing flashes on initial mount, reset, or newly revealed sections).
 */
export function computeLiveFlashDiff(
  prevValues: ReadonlyMap<string, string>,
  nextValues: Readonly<Record<string, string>>
): { changed: string[]; nextMap: Map<string, string> } {
  const changed: string[] = [];
  const nextMap = new Map<string, string>();
  for (const key of Object.keys(nextValues)) {
    const val = nextValues[key];
    nextMap.set(key, val);
    if (prevValues.has(key) && prevValues.get(key) !== val) {
      changed.push(key);
    }
  }
  return { changed, nextMap };
}

export function createLiveFlashState(resetKey = ''): LiveFlashState {
  return {
    resetKey,
    prevValues: new Map(),
    active: new Map(),
    seq: 0,
  };
}

/**
 * Advances flash tracking state for a new snapshot.
 * Returns `{ activeChanged: true }` whenever the active flash map changed (new flash or expired keys pruned).
 */
export function advanceLiveFlashState(
  state: LiveFlashState,
  resetKey: string,
  nextValues: Readonly<Record<string, string>>,
  nowMs: number,
  durationMs: number = RT_FLASH_MS
): { activeChanged: boolean; nextExpireInMs: number | null } {
  let activeChanged = false;

  if (state.resetKey !== resetKey) {
    state.resetKey = resetKey;
    state.prevValues = new Map(Object.entries(nextValues));
    if (state.active.size > 0) {
      state.active.clear();
      activeChanged = true;
    }
    return { activeChanged, nextExpireInMs: null };
  }

  for (const [k, entry] of state.active) {
    if (entry.expiresAt <= nowMs || !Object.prototype.hasOwnProperty.call(nextValues, k)) {
      state.active.delete(k);
      activeChanged = true;
    }
  }

  const { changed, nextMap } = computeLiveFlashDiff(state.prevValues, nextValues);
  state.prevValues = nextMap;

  if (changed.length > 0) {
    for (const k of changed) {
      const nextToken = (state.active.get(k)?.token ?? state.seq) + 1;
      state.seq = Math.max(state.seq, nextToken);
      state.active.set(k, { token: nextToken, expiresAt: nowMs + durationMs });
    }
    activeChanged = true;
  }

  let earliest: number | null = null;
  for (const entry of state.active.values()) {
    if (earliest == null || entry.expiresAt < earliest) earliest = entry.expiresAt;
  }
  return {
    activeChanged,
    nextExpireInMs: earliest == null ? null : Math.max(0, earliest - nowMs),
  };
}

export function snapshotActiveTokens(active: ReadonlyMap<string, FlashEntry>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of active) out[k] = v.token;
  return out;
}

const EMPTY_TOKENS: Readonly<Record<string, number>> = Object.freeze({});

/**
 * Tracks per-cell live value changes without flashing on initial mount,
 * entity changes (`resetKey`), or newly expanded sections.
 * Clears automatically after `RT_FLASH_MS` and alternates animation tokens
 * so repeated changes within the window re-trigger cleanly.
 */
export function useLiveFlashMap(
  resetKey: string,
  values: Readonly<Record<string, string>>
): Readonly<Record<string, number>> {
  const stateRef = useRef<LiveFlashState | null>(null);
  const timerRef = useRef<number | null>(null);
  const [tokens, setTokens] = useState<Readonly<Record<string, number>>>(EMPTY_TOKENS);

  const scheduleClear = (delayMs: number | null) => {
    if (timerRef.current != null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (delayMs == null) return;
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      const st = stateRef.current;
      if (!st) return;
      const now = Date.now();
      let pruned = false;
      let earliest: number | null = null;
      for (const [k, entry] of st.active) {
        if (entry.expiresAt <= now) {
          st.active.delete(k);
          pruned = true;
        } else if (earliest == null || entry.expiresAt < earliest) {
          earliest = entry.expiresAt;
        }
      }
      if (pruned) {
        setTokens(st.active.size > 0 ? snapshotActiveTokens(st.active) : EMPTY_TOKENS);
      }
      if (earliest != null) {
        scheduleClear(Math.max(0, earliest - now));
      }
    }, delayMs);
  };

  useLayoutEffect(() => {
    if (stateRef.current == null) {
      stateRef.current = createLiveFlashState(resetKey);
      stateRef.current.prevValues = new Map(Object.entries(values));
      return;
    }
    const { activeChanged, nextExpireInMs } = advanceLiveFlashState(
      stateRef.current,
      resetKey,
      values,
      Date.now(),
      RT_FLASH_MS
    );
    if (activeChanged) {
      const next = stateRef.current.active.size > 0 ? snapshotActiveTokens(stateRef.current.active) : EMPTY_TOKENS;
      setTokens(next);
      scheduleClear(nextExpireInMs);
    }
  });

  useLayoutEffect(() => {
    return () => {
      if (timerRef.current != null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, []);

  return tokens;
}
