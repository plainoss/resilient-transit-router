import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { sharedTripCache } from '../tripCache';
import type {
  HealthResponse,
  LiveSourceFreshness,
  LiveSourcesMap,
  RtRefreshResponse,
  WorldEventSnapshot,
} from '../types';
import { berlinTodayISO } from '../utils';

export type LiveConnectionState =
  | 'connecting'
  | 'live'
  | 'reconnecting'
  | 'offline'
  | 'fallback_poll';

export type StreamMode = 'sse' | 'poll' | 'idle';

export interface RefreshFeedback {
  kind: 'idle' | 'checking' | 'updated' | 'no_change' | 'failed';
  message: string;
  seq: number;
  at: number;
}

export interface WorldChangeMeta {
  bootChanged: boolean;
  ttChanged: boolean;
  overlayChanged: boolean;
  forecastChanged: boolean;
  calibChanged: boolean;
  healthChanged: boolean;
  immediate: boolean;
  snap: WorldEventSnapshot;
}

type WorldChangeListener = (meta: WorldChangeMeta) => void;

interface LiveSyncContextValue {
  connectionState: LiveConnectionState;
  streamMode: StreamMode;
  isLeader: boolean;
  worldMeta: WorldEventSnapshot | null;
  berlinDate: string;
  dayRolloverPending: boolean;
  dismissDayRollover: () => void;
  refreshFeedback: RefreshFeedback;
  requestManualRefresh: () => Promise<void>;
  overlayPulseSeq: number;
  announcement: string;
  announce: (msg: string) => void;
  subscribeWorld: (listener: WorldChangeListener) => () => void;
}

const LiveSyncContext = createContext<LiveSyncContextValue | null>(null);
const ClockContext = createContext<number>(Date.now());

const BC_NAME = 'rtr-live-v1';
const LOCK_NAME = 'rtr-live-leader';
const SILENCE_WATCHDOG_MS = 50_000;
const HIDDEN_RELEASE_MS = 60_000;
const NOW_TICK_MS = 15_000;
const MAX_BACKOFF_MS = 30_000;

interface BroadcastMsg {
  type: 'world' | 'state' | 'manual_refresh' | 'hello';
  snap?: WorldEventSnapshot;
  connectionState?: LiveConnectionState;
  streamMode?: StreamMode;
}

function sameStringArray(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function sameSourceFreshness(
  a?: LiveSourceFreshness,
  b?: LiveSourceFreshness
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    Boolean(a.fresh) === Boolean(b.fresh) &&
    (a.ts ?? 0) === (b.ts ?? 0) &&
    (a.matched_trips ?? 0) === (b.matched_trips ?? 0) &&
    Boolean(a.degraded) === Boolean(b.degraded) &&
    Boolean(a.circuit_open) === Boolean(b.circuit_open)
  );
}

function sameSources(a?: LiveSourcesMap, b?: LiveSourcesMap): boolean {
  if (a === b) return true;
  return (
    sameSourceFreshness(a?.gtfs_rt, b?.gtfs_rt) &&
    sameSourceFreshness(a?.openboards, b?.openboards) &&
    sameSourceFreshness(a?.siri, b?.siri)
  );
}

function isMonotonicallyNewer(prev: WorldEventSnapshot | null, next: WorldEventSnapshot): boolean {
  if (!prev) return true;
  if (prev.boot_id !== next.boot_id) return true;
  if (
    next.tt_gen < prev.tt_gen ||
    next.overlay_gen < prev.overlay_gen ||
    next.forecast_gen < prev.forecast_gen ||
    next.calib_wal_offset < prev.calib_wal_offset ||
    next.health_rev < prev.health_rev ||
    next.last_refresh_seq < prev.last_refresh_seq
  ) {
    return false;
  }
  return (
    next.tt_gen > prev.tt_gen ||
    next.overlay_gen > prev.overlay_gen ||
    next.forecast_gen > prev.forecast_gen ||
    next.calib_wal_offset > prev.calib_wal_offset ||
    next.health_rev > prev.health_rev ||
    next.feed_ts > prev.feed_ts ||
    next.rt_changed_ts > prev.rt_changed_ts ||
    next.last_refresh_seq > prev.last_refresh_seq ||
    next.refresh_in_flight !== prev.refresh_in_flight ||
    next.last_refresh_outcome !== prev.last_refresh_outcome ||
    next.berlin_date !== prev.berlin_date ||
    next.delayed_trips !== prev.delayed_trips ||
    next.canceled_trips !== prev.canceled_trips ||
    next.matched_trips !== prev.matched_trips ||
    next.source !== prev.source ||
    next.ready !== prev.ready ||
    next.degraded !== prev.degraded ||
    next.degraded_reason !== prev.degraded_reason ||
    !sameStringArray(next.degraded_flags, prev.degraded_flags) ||
    next.forecast_warming !== prev.forecast_warming ||
    !sameSources(next.sources, prev.sources)
  );
}

function healthToWorldSnapshot(h: HealthResponse): WorldEventSnapshot | null {
  if (!h.boot_id && !h.generations) return null;
  return {
    boot_id: h.boot_id || 'legacy',
    tt_gen: h.generations?.timetable ?? 0,
    overlay_gen: h.generations?.overlay ?? 0,
    forecast_gen: h.generations?.forecast ?? 0,
    calib_wal_offset: h.calib_wal_offset ?? 0,
    health_rev: h.health_rev ?? 0,
    server_ts: Math.floor(Date.now() / 1000),
    berlin_date: h.berlin_date || h.default_date || berlinTodayISO(),
    feed_ts: h.live?.feed_timestamp ?? 0,
    rt_changed_ts: h.rt_changed_ts ?? h.live?.feed_timestamp ?? 0,
    matched_trips: h.live?.matched_trips ?? 0,
    delayed_trips: h.live?.delayed_trips ?? 0,
    canceled_trips: h.live?.canceled_trips ?? 0,
    source: h.live?.last_refresh_source ?? 'none',
    ready: h.ready ?? h.status === 'ok',
    degraded: h.degraded ?? h.status !== 'ok',
    degraded_reason: h.degraded_reason ?? 'none',
    degraded_flags: h.degraded_flags ?? [],
    forecast_warming: h.forecast_warming ?? false,
    sources: h.sources ?? {},
    refresh_in_flight: h.refresh_in_flight ?? false,
    last_refresh_seq: h.last_refresh_seq ?? 0,
    last_refresh_outcome: h.last_refresh_outcome ?? 'idle',
  };
}

export function LiveSyncProvider({ children }: { children: React.ReactNode }) {
  const [connectionState, setConnectionState] = useState<LiveConnectionState>(() =>
    typeof navigator !== 'undefined' && navigator.onLine === false ? 'offline' : 'connecting'
  );
  const [streamMode, setStreamMode] = useState<StreamMode>('idle');
  const [isLeader, setIsLeader] = useState(false);
  const [worldMeta, setWorldMeta] = useState<WorldEventSnapshot | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [localBerlinDate, setLocalBerlinDate] = useState(() => berlinTodayISO());
  const [overlayPulseSeq, setOverlayPulseSeq] = useState(0);
  const [announcement, setAnnouncement] = useState('');
  const [refreshFeedback, setRefreshFeedback] = useState<RefreshFeedback>({
    kind: 'idle',
    message: '',
    seq: 0,
    at: 0,
  });

  const initialBerlinDateRef = useRef<string>(berlinTodayISO());
  const [dayRolloverPending, setDayRolloverPending] = useState(false);

  const worldMetaRef = useRef<WorldEventSnapshot | null>(null);
  const listenersRef = useRef<Set<WorldChangeListener>>(new Set());
  const pendingRefreshSeqRef = useRef<number | null>(null);
  const immediateNextRef = useRef<boolean>(false);
  const bcRef = useRef<BroadcastChannel | null>(null);
  const kickFallbackPollRef = useRef<(() => void) | null>(null);
  const feedbackTimerRef = useRef<number | null>(null);
  const refreshSafetyTimerRef = useRef<number | null>(null);
  const jitterTimerRef = useRef<number | null>(null);
  const pendingNotifyRef = useRef<WorldChangeMeta | null>(null);

  const announce = useCallback((msg: string) => {
    setAnnouncement('');
    // Clear then set so screen readers announce repeated identical messages cleanly.
    window.setTimeout(() => setAnnouncement(msg), 20);
  }, []);

  const dismissDayRollover = useCallback(() => {
    initialBerlinDateRef.current = worldMetaRef.current?.berlin_date || berlinTodayISO();
    setDayRolloverPending(false);
  }, []);

  const subscribeWorld = useCallback((listener: WorldChangeListener) => {
    listenersRef.current.add(listener);
    return () => {
      listenersRef.current.delete(listener);
    };
  }, []);

  const dispatchWorldMeta = useCallback(
    (meta: WorldChangeMeta) => {
      if (meta.immediate) {
        if (jitterTimerRef.current != null) {
          window.clearTimeout(jitterTimerRef.current);
          jitterTimerRef.current = null;
        }
        pendingNotifyRef.current = null;
        for (const fn of listenersRef.current) fn(meta);
        return;
      }
      // Coalesce bursty invalidations with 200-1200ms jitter so clients don't herd.
      const prev = pendingNotifyRef.current;
      pendingNotifyRef.current = prev
        ? {
            bootChanged: prev.bootChanged || meta.bootChanged,
            ttChanged: prev.ttChanged || meta.ttChanged,
            overlayChanged: prev.overlayChanged || meta.overlayChanged,
            forecastChanged: prev.forecastChanged || meta.forecastChanged,
            calibChanged: prev.calibChanged || meta.calibChanged,
            healthChanged: prev.healthChanged || meta.healthChanged,
            immediate: false,
            snap: meta.snap,
          }
        : meta;
      if (jitterTimerRef.current == null) {
        const delay = 200 + Math.floor(Math.random() * 1000);
        jitterTimerRef.current = window.setTimeout(() => {
          jitterTimerRef.current = null;
          const payload = pendingNotifyRef.current;
          pendingNotifyRef.current = null;
          if (payload) {
            for (const fn of listenersRef.current) fn(payload);
          }
        }, delay);
      }
    },
    []
  );

  const settleRefreshFeedback = useCallback(
    (snap: WorldEventSnapshot) => {
      const pending = pendingRefreshSeqRef.current;
      if (pending == null) return;
      if (snap.last_refresh_seq >= pending && !snap.refresh_in_flight) {
        pendingRefreshSeqRef.current = null;
        if (refreshSafetyTimerRef.current != null) {
          window.clearTimeout(refreshSafetyTimerRef.current);
          refreshSafetyTimerRef.current = null;
        }
        const outcome = snap.last_refresh_outcome;
        if (outcome !== 'updated') {
          immediateNextRef.current = false;
        }
        let kind: RefreshFeedback['kind'] = 'no_change';
        let message = 'Already up to date';
        if (outcome === 'updated') {
          kind = 'updated';
          message = 'Updated just now';
        } else if (outcome === 'failed') {
          kind = 'failed';
          message = "Couldn't refresh feed";
        }
        setRefreshFeedback({ kind, message, seq: snap.last_refresh_seq, at: Date.now() });
        announce(message);
        if (feedbackTimerRef.current != null) window.clearTimeout(feedbackTimerRef.current);
        feedbackTimerRef.current = window.setTimeout(() => {
          setRefreshFeedback((cur) =>
            cur.seq === snap.last_refresh_seq && cur.kind !== 'checking'
              ? { kind: 'idle', message: '', seq: cur.seq, at: Date.now() }
              : cur
          );
        }, 5000);
      }
    },
    [announce]
  );

  const applyWorldSnapshot = useCallback(
    (snap: WorldEventSnapshot, immediate = false) => {
      const prev = worldMetaRef.current;
      if (!isMonotonicallyNewer(prev, snap)) {
        settleRefreshFeedback(snap);
        return;
      }
      const bootChanged = Boolean(prev && prev.boot_id !== snap.boot_id);
      const ttChanged = Boolean(prev && prev.tt_gen !== snap.tt_gen);
      const overlayChanged = Boolean(prev && prev.overlay_gen !== snap.overlay_gen);
      const forecastChanged = Boolean(prev && prev.forecast_gen !== snap.forecast_gen);
      const calibChanged = Boolean(prev && prev.calib_wal_offset !== snap.calib_wal_offset);
      const healthChanged = Boolean(
        prev && (prev.health_rev !== snap.health_rev || !sameSources(prev.sources, snap.sources))
      );

      if (bootChanged) {
        pendingRefreshSeqRef.current = null;
        immediateNextRef.current = false;
        if (refreshSafetyTimerRef.current != null) {
          window.clearTimeout(refreshSafetyTimerRef.current);
          refreshSafetyTimerRef.current = null;
        }
        if (feedbackTimerRef.current != null) {
          window.clearTimeout(feedbackTimerRef.current);
          feedbackTimerRef.current = null;
        }
        setRefreshFeedback((cur) =>
          cur.kind !== 'idle' ? { kind: 'idle', message: '', seq: 0, at: Date.now() } : cur
        );
      }

      sharedTripCache.setBootId(snap.boot_id);
      worldMetaRef.current = snap;
      setWorldMeta(snap);

      if (!prev && snap.berlin_date) {
        // Seed baseline from the server's authoritative Berlin date on initial load
        // so browser clock skew never triggers a false midnight rollover banner.
        initialBerlinDateRef.current = snap.berlin_date;
      } else if (snap.berlin_date && snap.berlin_date > initialBerlinDateRef.current) {
        setDayRolloverPending(true);
      }
      if (overlayChanged) {
        setOverlayPulseSeq((n) => n + 1);
      }
      const pendingBefore = pendingRefreshSeqRef.current;
      const justSettledUpdated =
        pendingBefore != null &&
        snap.last_refresh_seq >= pendingBefore &&
        !snap.refresh_in_flight &&
        snap.last_refresh_outcome === 'updated';
      settleRefreshFeedback(snap);

      const dataChanged = bootChanged || ttChanged || overlayChanged || forecastChanged || calibChanged;
      const useImmediate = immediate || immediateNextRef.current || justSettledUpdated;
      if (justSettledUpdated) {
        immediateNextRef.current = false;
      }
      if (prev && (dataChanged || healthChanged)) {
        if (dataChanged && pendingRefreshSeqRef.current == null) {
          immediateNextRef.current = false;
        }
        dispatchWorldMeta({
          bootChanged,
          ttChanged,
          overlayChanged,
          forecastChanged,
          calibChanged,
          healthChanged,
          immediate: useImmediate,
          snap,
        });
      }
    },
    [dispatchWorldMeta, settleRefreshFeedback]
  );

  // Single shared nowMs tick (15s visible, paused hidden, snapped on foreground).
  useEffect(() => {
    let timer: number | null = null;
    const tickClock = () => {
      const next = Date.now();
      setNowMs(next);
      const nextDate = berlinTodayISO(next);
      setLocalBerlinDate((prev) => (prev === nextDate ? prev : nextDate));
    };
    const start = () => {
      if (timer != null) return;
      timer = window.setInterval(tickClock, NOW_TICK_MS);
    };
    const stop = () => {
      if (timer != null) {
        window.clearInterval(timer);
        timer = null;
      }
    };
    const onVis = () => {
      if (document.visibilityState === 'visible') {
        tickClock();
        immediateNextRef.current = true;
        start();
      } else {
        stop();
      }
    };
    if (document.visibilityState === 'visible') start();
    document.addEventListener('visibilitychange', onVis);
    return () => {
      stop();
      document.removeEventListener('visibilitychange', onVis);
    };
  }, []);

  // BroadcastChannel setup + Web Locks leader election (<= 1 SSE socket per origin).
  useEffect(() => {
    if (typeof window === 'undefined') return;
    let disposed = false;
    let es: EventSource | null = null;
    let watchdogTimer: number | null = null;
    let reconnectTimer: number | null = null;
    let pollTimer: number | null = null;
    let hiddenReleaseTimer: number | null = null;
    let lockRelease: (() => void) | null = null;
    let holdingLock = false;
    let backoffMs = 1000;
    let pollMs = 15_000;
    let consecutiveFailures = 0;
    let usingPollFallback = false;

    const bc = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel(BC_NAME) : null;
    bcRef.current = bc;

    const postBc = (msg: BroadcastMsg) => {
      try {
        bc?.postMessage(msg);
      } catch {
        // Ignore closed channel
      }
    };

    const clearTimers = () => {
      if (watchdogTimer != null) {
        window.clearTimeout(watchdogTimer);
        watchdogTimer = null;
      }
      if (reconnectTimer != null) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (pollTimer != null) {
        window.clearTimeout(pollTimer);
        pollTimer = null;
      }
    };

    const closeEs = () => {
      if (es) {
        es.close();
        es = null;
      }
      if (watchdogTimer != null) {
        window.clearTimeout(watchdogTimer);
        watchdogTimer = null;
      }
    };

    let leaderState: LiveConnectionState = 'connecting';
    let leaderMode: StreamMode = 'idle';

    const setLeaderState = (state: LiveConnectionState, mode: StreamMode) => {
      if (disposed) return;
      leaderState = state;
      leaderMode = mode;
      setConnectionState(state);
      setStreamMode(mode);
      postBc({ type: 'state', connectionState: state, streamMode: mode });
    };

    const resetWatchdog = () => {
      if (watchdogTimer != null) window.clearTimeout(watchdogTimer);
      watchdogTimer = window.setTimeout(() => {
        if (disposed || !holdingLock || navigator.onLine === false) return;
        consecutiveFailures += 1;
        closeEs();
        scheduleReconnect();
      }, SILENCE_WATCHDOG_MS);
    };

    const pollTick = async () => {
      if (disposed || !holdingLock || !usingPollFallback || navigator.onLine === false) return;
      try {
        const r = await fetch('/api/health', { cache: 'no-store' });
        if (r.ok) {
          const h = (await r.json()) as HealthResponse;
          const snap = healthToWorldSnapshot(h);
          if (snap) {
            applyWorldSnapshot(snap);
            postBc({ type: 'world', snap });
          }
          pollMs = Math.min(60_000, Math.round(pollMs * 1.5));
        } else {
          pollMs = Math.min(60_000, pollMs * 2);
        }
      } catch {
        pollMs = Math.min(60_000, pollMs * 2);
      }
      if (!disposed && holdingLock && usingPollFallback) {
        pollTimer = window.setTimeout(() => void pollTick(), pollMs);
      }
    };

    const kickFallbackPoll = (fromBroadcast = false) => {
      if (disposed || !holdingLock || !usingPollFallback || navigator.onLine === false) return;
      if (pollTimer != null) {
        window.clearTimeout(pollTimer);
        pollTimer = null;
      }
      pollMs = 15_000;
      const startRefreshSeq = worldMetaRef.current?.last_refresh_seq ?? 0;
      const checkOnce = async (attempt: number) => {
        if (disposed || !holdingLock || !usingPollFallback || navigator.onLine === false) return;
        let settled = false;
        try {
          const r = await fetch('/api/health', { cache: 'no-store' });
          if (r.ok) {
            const h = (await r.json()) as HealthResponse;
            const snap = healthToWorldSnapshot(h);
            if (snap) {
              applyWorldSnapshot(snap, true);
              postBc({ type: 'world', snap });
              settled = !snap.refresh_in_flight && snap.last_refresh_seq > startRefreshSeq;
            }
          }
        } catch {
          // Ignore transient error; safety timer or next regular poll will recover.
        }
        if (disposed || !holdingLock || !usingPollFallback) return;
        const shouldRetry = !settled && attempt < 7 && (pendingRefreshSeqRef.current != null || fromBroadcast);
        if (shouldRetry) {
          pollTimer = window.setTimeout(() => void checkOnce(attempt + 1), 1500);
        } else {
          pollTimer = window.setTimeout(() => void pollTick(), pollMs);
        }
      };
      pollTimer = window.setTimeout(() => void checkOnce(0), 600);
    };
    kickFallbackPollRef.current = () => kickFallbackPoll(false);

    const startFallbackPoll = () => {
      if (disposed || !holdingLock) return;
      usingPollFallback = true;
      closeEs();
      setLeaderState('fallback_poll', 'poll');
      void pollTick();
      if (reconnectTimer != null) window.clearTimeout(reconnectTimer);
      // Retry SSE once after 60s in case proxy/network recovered.
      reconnectTimer = window.setTimeout(() => {
        reconnectTimer = null;
        if (disposed || !holdingLock || navigator.onLine === false) return;
        usingPollFallback = false;
        if (pollTimer != null) {
          window.clearTimeout(pollTimer);
          pollTimer = null;
        }
        consecutiveFailures = 0;
        openEs();
      }, 60_000);
    };

    const scheduleReconnect = () => {
      if (disposed || !holdingLock || navigator.onLine === false) return;
      if (consecutiveFailures >= 3) {
        startFallbackPoll();
        return;
      }
      setLeaderState('reconnecting', 'sse');
      const jitter = Math.floor(Math.random() * 600);
      const delay = Math.min(MAX_BACKOFF_MS, backoffMs) + jitter;
      backoffMs = Math.min(MAX_BACKOFF_MS, backoffMs * 2);
      reconnectTimer = window.setTimeout(() => {
        if (!disposed && holdingLock && navigator.onLine !== false) {
          openEs();
        }
      }, delay);
    };

    const openEs = () => {
      if (disposed || !holdingLock || navigator.onLine === false) return;
      if (typeof EventSource === 'undefined') {
        startFallbackPoll();
        return;
      }
      closeEs();
      const source = new EventSource('/api/events');
      es = source;
      resetWatchdog();

      source.addEventListener('open', () => {
        if (disposed || es !== source) return;
        pollMs = 15_000;
        usingPollFallback = false;
        setLeaderState('live', 'sse');
        resetWatchdog();
      });

      source.addEventListener('world', (ev) => {
        if (disposed || es !== source) return;
        consecutiveFailures = 0;
        backoffMs = 1000;
        resetWatchdog();
        try {
          const snap = JSON.parse((ev as MessageEvent).data) as WorldEventSnapshot;
          applyWorldSnapshot(snap);
          postBc({ type: 'world', snap });
        } catch {
          // Ignore malformed frame
        }
      });

      source.addEventListener('error', () => {
        if (disposed || es !== source) return;
        consecutiveFailures += 1;
        closeEs();
        scheduleReconnect();
      });
    };

    const releaseLeadership = () => {
      holdingLock = false;
      setIsLeader(false);
      clearTimers();
      closeEs();
      if (lockRelease) {
        const rel = lockRelease;
        lockRelease = null;
        rel();
      }
    };

    const acquireLeadership = () => {
      if (disposed || holdingLock || navigator.onLine === false) return;
      if (typeof navigator !== 'undefined' && navigator.locks?.request) {
        void navigator.locks.request(LOCK_NAME, { ifAvailable: true }, (lock) => {
          if (!lock || disposed) return;
          holdingLock = true;
          setIsLeader(true);
          openEs();
          return new Promise<void>((resolve) => {
            lockRelease = resolve;
          });
        });
      } else if (document.visibilityState === 'visible') {
        // Fallback when Web Locks API is unavailable: open only while visible.
        holdingLock = true;
        setIsLeader(true);
        openEs();
      }
    };

    if (bc) {
      bc.onmessage = (ev: MessageEvent<BroadcastMsg>) => {
        const msg = ev.data;
        if (!msg || disposed) return;
        if (msg.type === 'world' && msg.snap) {
          applyWorldSnapshot(msg.snap);
        } else if (msg.type === 'state' && !holdingLock && msg.connectionState) {
          setConnectionState(msg.connectionState);
          if (msg.streamMode) setStreamMode(msg.streamMode);
        } else if (msg.type === 'hello' && holdingLock) {
          postBc({ type: 'state', connectionState: leaderState, streamMode: leaderMode });
          if (worldMetaRef.current) {
            postBc({ type: 'world', snap: worldMetaRef.current });
          }
        } else if (msg.type === 'manual_refresh' && holdingLock && usingPollFallback) {
          kickFallbackPoll(true);
        }
      };
      // Request current snapshot from an existing leader so new follower tabs don't stall on "Connecting…".
      postBc({ type: 'hello' });
    }

    const onOnline = () => {
      announce('Back online');
      backoffMs = 1000;
      pollMs = 15_000;
      usingPollFallback = false;
      consecutiveFailures = 0;
      immediateNextRef.current = true;
      if (holdingLock) {
        setLeaderState('connecting', 'sse');
        openEs();
      } else {
        setConnectionState('connecting');
        acquireLeadership();
        postBc({ type: 'hello' });
      }
    };

    const onOffline = () => {
      clearTimers();
      closeEs();
      backoffMs = 1000;
      pollMs = 15_000;
      usingPollFallback = false;
      if (holdingLock) {
        setLeaderState('offline', 'idle');
      } else {
        leaderState = 'offline';
        leaderMode = 'idle';
        setConnectionState('offline');
        setStreamMode('idle');
      }
      announce('Offline · showing saved times');
    };

    const onVisChange = () => {
      if (document.visibilityState === 'visible') {
        if (hiddenReleaseTimer != null) {
          window.clearTimeout(hiddenReleaseTimer);
          hiddenReleaseTimer = null;
        }
        immediateNextRef.current = true;
        if (!holdingLock && navigator.onLine !== false) {
          acquireLeadership();
        }
      } else {
        if (hiddenReleaseTimer != null) window.clearTimeout(hiddenReleaseTimer);
        hiddenReleaseTimer = window.setTimeout(() => {
          hiddenReleaseTimer = null;
          if (document.visibilityState !== 'visible') {
            releaseLeadership();
          }
        }, HIDDEN_RELEASE_MS);
      }
    };

    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    document.addEventListener('visibilitychange', onVisChange);

    if (navigator.onLine !== false) {
      acquireLeadership();
    } else {
      setConnectionState('offline');
    }

    // Re-try acquiring leadership when another tab releases its lock.
    const lockRetryTimer = window.setInterval(() => {
      if (!disposed && !holdingLock && document.visibilityState === 'visible' && navigator.onLine !== false) {
        acquireLeadership();
      }
    }, 3000);

    return () => {
      disposed = true;
      window.clearInterval(lockRetryTimer);
      if (hiddenReleaseTimer != null) window.clearTimeout(hiddenReleaseTimer);
      if (feedbackTimerRef.current != null) window.clearTimeout(feedbackTimerRef.current);
      if (refreshSafetyTimerRef.current != null) window.clearTimeout(refreshSafetyTimerRef.current);
      if (jitterTimerRef.current != null) window.clearTimeout(jitterTimerRef.current);
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
      document.removeEventListener('visibilitychange', onVisChange);
      releaseLeadership();
      kickFallbackPollRef.current = null;
      bc?.close();
      bcRef.current = null;
    };
  }, [announce, applyWorldSnapshot]);

  const requestManualRefresh = useCallback(async () => {
    if (navigator.onLine === false) {
      setRefreshFeedback({
        kind: 'failed',
        message: 'Offline — reconnect to refresh',
        seq: 0,
        at: Date.now(),
      });
      announce('Offline — reconnect to refresh');
      return;
    }
    immediateNextRef.current = true;
    setRefreshFeedback({
      kind: 'checking',
      message: 'Checking…',
      seq: pendingRefreshSeqRef.current ?? 0,
      at: Date.now(),
    });
    try {
      const res = await fetch('/api/rt/refresh', { method: 'POST', cache: 'no-store' });
      if (!res.ok) throw new Error('refresh_failed');
      const body = (await res.json()) as RtRefreshResponse;
      const seq = body.refresh_seq ?? 0;
      if (seq > 0) {
        pendingRefreshSeqRef.current = seq;
        setRefreshFeedback({ kind: 'checking', message: 'Checking…', seq, at: Date.now() });
        // If current worldMeta already passed this seq, settle right away.
        if (worldMetaRef.current && worldMetaRef.current.last_refresh_seq >= seq && !worldMetaRef.current.refresh_in_flight) {
          settleRefreshFeedback(worldMetaRef.current);
        } else {
          // In polling-fallback mode (no SSE push), kick a quick health poll so completion settles promptly.
          kickFallbackPollRef.current?.();
          try {
            bcRef.current?.postMessage({ type: 'manual_refresh' } satisfies BroadcastMsg);
          } catch {
            // Ignore closed channel
          }
        }
        // Fallback safety timeout if server has no active refresh loop in dev/tests.
        if (refreshSafetyTimerRef.current != null) {
          window.clearTimeout(refreshSafetyTimerRef.current);
        }
        refreshSafetyTimerRef.current = window.setTimeout(() => {
          refreshSafetyTimerRef.current = null;
          if (pendingRefreshSeqRef.current === seq) {
            pendingRefreshSeqRef.current = null;
            immediateNextRef.current = false;
            setRefreshFeedback({
              kind: 'no_change',
              message: 'Refresh requested',
              seq,
              at: Date.now(),
            });
          }
        }, 12_000);
      } else {
        immediateNextRef.current = false;
        setRefreshFeedback({
          kind: 'updated',
          message: 'Refresh requested',
          seq: 0,
          at: Date.now(),
        });
      }
    } catch {
      pendingRefreshSeqRef.current = null;
      immediateNextRef.current = false;
      setRefreshFeedback({
        kind: 'failed',
        message: "Couldn't refresh feed",
        seq: 0,
        at: Date.now(),
      });
      announce("Couldn't refresh feed");
    }
  }, [announce, settleRefreshFeedback]);

  const berlinDate = worldMeta?.berlin_date || localBerlinDate;

  const value = useMemo<LiveSyncContextValue>(
    () => ({
      connectionState,
      streamMode,
      isLeader,
      worldMeta,
      berlinDate,
      dayRolloverPending,
      dismissDayRollover,
      refreshFeedback,
      requestManualRefresh,
      overlayPulseSeq,
      announcement,
      announce,
      subscribeWorld,
    }),
    [
      connectionState,
      streamMode,
      isLeader,
      worldMeta,
      berlinDate,
      dayRolloverPending,
      dismissDayRollover,
      refreshFeedback,
      requestManualRefresh,
      overlayPulseSeq,
      announcement,
      announce,
      subscribeWorld,
    ]
  );

  return (
    <LiveSyncContext.Provider value={value}>
      <ClockContext.Provider value={nowMs}>{children}</ClockContext.Provider>
      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>
    </LiveSyncContext.Provider>
  );
}

export function useLiveSync() {
  const ctx = useContext(LiveSyncContext);
  if (!ctx) throw new Error('useLiveSync must be used inside LiveSyncProvider');
  return ctx;
}

export function useNowMs(): number {
  return useContext(ClockContext);
}
