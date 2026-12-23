import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { useRouter } from '@tanstack/react-router';
import type {
  HealthResponse,
  HubWalkMap,
  LiveOverlay,
  PlannerSearch,
  RouteApiResponse,
  WalkPace,
} from '../types';
import {
  DEFAULT_FROM,
  DEFAULT_TO,
  currentLocalMin,
  deduplicateItineraries,
  effectiveStyleParams,
  fmtShortTime,
  parseHHMM,
  todayLocalISO,
} from '../utils';

const HUB_WALKS_STORAGE_KEY = 'resilient_rail_hub_walks_v1';

export interface SimOverride {
  delayMin: number;
  canceled: boolean;
}

export type SimMap = Record<string, SimOverride>;

function parseSimParam(raw?: string): SimMap {
  if (!raw) return {};
  const out: SimMap = {};
  for (const part of raw.split(',')) {
    const token = part.trim();
    if (!token) continue;
    const colonIdx = token.lastIndexOf(':');
    if (colonIdx <= 0) continue;
    const tripId = token.slice(0, colonIdx).trim();
    const action = token.slice(colonIdx + 1).trim().toLowerCase();
    if (!tripId) continue;
    if (action === 'cancel') {
      out[tripId] = { delayMin: 0, canceled: true };
    } else {
      const dm = Number(action);
      if (Number.isInteger(dm) && dm >= 0 && dm <= 1440) {
        out[tripId] = { delayMin: dm, canceled: false };
      }
    }
  }
  return out;
}

function serializeSimParam(map: SimMap): string {
  return Object.entries(map)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([tripId, ov]) => `${tripId}:${ov.canceled ? 'cancel' : Math.max(0, Math.round(ov.delayMin))}`)
    .join(',');
}

function loadStoredHubWalks(): HubWalkMap {
  try {
    const raw = window.localStorage.getItem(HUB_WALKS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return {};
    const out: HubWalkMap = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (v && typeof v === 'object') {
        const obj = v as { walkMin?: unknown; label?: unknown };
        const wm = Number(obj.walkMin);
        if (Number.isFinite(wm) && wm >= 2 && wm <= 45) {
          out[k] = {
            walkMin: Math.round(wm),
            label: typeof obj.label === 'string' && obj.label ? obj.label : k,
          };
        }
      }
    }
    return out;
  } catch {
    return {};
  }
}

function saveStoredHubWalks(map: HubWalkMap) {
  try {
    if (Object.keys(map).length === 0) {
      window.localStorage.removeItem(HUB_WALKS_STORAGE_KEY);
    } else {
      window.localStorage.setItem(HUB_WALKS_STORAGE_KEY, JSON.stringify(map));
    }
  } catch {
    // Ignore storage quota / private mode failures
  }
}

function serializeHubWalksParam(map: HubWalkMap): string {
  return Object.entries(map)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([k, v]) => `${k}=${Math.round(v.walkMin)}`)
    .join(',');
}

function resolveWalkPace(search: PlannerSearch): WalkPace {
  if (search.pace) return search.pace;
  if (search.walk != null && search.walk < 0) return 'fast';
  if (search.walk != null && search.walk >= 5) return 'relaxed5';
  if (search.walk != null && search.walk > 0) return 'relaxed3';
  return 'normal';
}

interface RouteDataContextValue {
  health: HealthResponse | null;
  live: LiveOverlay | null;
  routeData: RouteApiResponse | null;
  loading: boolean;
  error: string | null;
  loadedMinDepMin: number | null;
  activeSearch: PlannerSearch;
  hubWalks: HubWalkMap;
  simOverrides: SimMap;
  simParam: string;
  setHubWalk: (key: string, walkMin: number, label: string) => void;
  resetHubWalk: (key: string) => void;
  clearAllHubWalks: () => void;
  syncSearchAndFetch: (search: PlannerSearch) => void;
  ensureEarlierDep: (targetMin: number) => Promise<void>;
  refreshRt: () => Promise<void>;
  rtRefreshSeq: number;
  injectDisruption: (tripId: string, delayMin: number, canceled: boolean) => Promise<void>;
  clearSim: () => Promise<void>;
}

const RouteDataContext = createContext<RouteDataContextValue | null>(null);

export function RouteDataProvider({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [live, setLive] = useState<LiveOverlay | null>(null);
  const [routeData, setRouteData] = useState<RouteApiResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadedMinDepMin, setLoadedMinDepMin] = useState<number | null>(null);
  const [rtRefreshSeq, setRtRefreshSeq] = useState(0);
  const [hubWalks, setHubWalksState] = useState<HubWalkMap>(() => loadStoredHubWalks());
  const [simOverrides, setSimOverrides] = useState<SimMap>(() =>
    parseSimParam(
      typeof window !== 'undefined' ? new URLSearchParams(window.location.search).get('sim') || undefined : undefined
    )
  );

  const reqSeqRef = useRef(0);
  const activeSearchRef = useRef<PlannerSearch>({ from: DEFAULT_FROM, to: DEFAULT_TO });
  const minDepOverrideRef = useRef<number | null>(null);
  const loadedMinDepMinRef = useRef<number | null>(null);
  const lastFetchedKeyRef = useRef<string>('');
  const hubWalksRef = useRef<HubWalkMap>(hubWalks);
  const simOverridesRef = useRef<SimMap>(simOverrides);
  const lastSearchSimRef = useRef<string | undefined>(
    typeof window !== 'undefined' ? new URLSearchParams(window.location.search).get('sim') || undefined : undefined
  );

  useEffect(() => {
    hubWalksRef.current = hubWalks;
  }, [hubWalks]);

  useEffect(() => {
    simOverridesRef.current = simOverrides;
  }, [simOverrides]);

  useEffect(() => {
    fetch('/api/health', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null))
      .then((h: HealthResponse | null) => {
        if (h) {
          setHealth(h);
          setLive(h.live ?? null);
        }
      })
      .catch(() => {});
  }, []);

  const executeFetch = useCallback(
    async (
      search: PlannerSearch,
      minDepOverride?: number | null,
      customWalksOverride?: HubWalkMap,
      customSimOverride?: SimMap,
      silent = false
    ) => {
      const reqId = ++reqSeqRef.current;
      const from = (search.from || DEFAULT_FROM).trim();
      const to = (search.to || DEFAULT_TO).trim();
      const date = search.date || todayLocalISO();
      const isToday = date === todayLocalISO();
      const mode = search.mode || 'flex';
      const maxTransfers =
        search.transfers != null &&
        Number.isInteger(search.transfers) &&
        search.transfers >= 0 &&
        search.transfers <= 3
          ? search.transfers
          : null;
      const walkPace = resolveWalkPace(search);
      const { theta, miss } = effectiveStyleParams(search);
      const timeMode = search.timeMode || 'dep';
      const parsedTime = parseHHMM(search.time);
      const activeWalks = customWalksOverride ?? hubWalksRef.current;
      const hubWalksStr = serializeHubWalksParam(activeWalks);
      const activeSims = customSimOverride ?? simOverridesRef.current;
      const simStr = serializeSimParam(activeSims);

      let minDepMin: number;
      if (minDepOverride != null) {
        minDepMin = Math.max(0, minDepOverride);
      } else if (timeMode === 'arr') {
        minDepMin = 300;
      } else if (parsedTime != null) {
        minDepMin = search.winStart != null ? Math.max(0, Math.min(parsedTime, search.winStart)) : parsedTime;
      } else if (search.winStart != null) {
        minDepMin = Math.max(0, search.winStart);
      } else if (isToday) {
        minDepMin = Math.min(23 * 60, currentLocalMin());
      } else {
        minDepMin = 300;
      }

      const prevLoadedMinDep = loadedMinDepMinRef.current;
      loadedMinDepMinRef.current = minDepMin;

      const params = new URLSearchParams({
        from,
        to,
        date,
        mode,
        theta: String(theta),
        miss_penalty: String(miss),
        walk_pace: walkPace,
        min_dep: fmtShortTime(minDepMin),
        max_dep: '23:30',
      });
      if (maxTransfers != null) {
        params.set('max_transfers', String(maxTransfers));
      }
      if (hubWalksStr) {
        params.set('hub_walks', hubWalksStr);
      }
      if (simStr) {
        params.set('sim', simStr);
      }
      if (timeMode === 'arr' && search.time) {
        params.set('deadline', search.time);
      }

      if (!silent) {
        setLoading(true);
        setError(null);
      }
      try {
        const res = await fetch(`/api/route?${params.toString()}`, { cache: 'no-store' });
        if (reqId !== reqSeqRef.current) return;
        if (!res.ok) {
          if (silent) return;
          const txt = await res.text();
          if (reqId !== reqSeqRef.current) return;
          loadedMinDepMinRef.current = prevLoadedMinDep;
          setError(
            res.status >= 500 || !txt || txt.length > 140
              ? "Couldn't load connections. Try again in a moment."
              : txt
          );
          return;
        }
        const data: RouteApiResponse = await res.json();
        if (reqId !== reqSeqRef.current) return;
        const dedupedData: RouteApiResponse = {
          ...data,
          itineraries: deduplicateItineraries(data.itineraries || []),
        };
        setRouteData(dedupedData);
        setLive(dedupedData.live ?? null);
        loadedMinDepMinRef.current = minDepMin;
        setLoadedMinDepMin(minDepMin);
      } catch {
        if (reqId !== reqSeqRef.current || silent) return;
        loadedMinDepMinRef.current = prevLoadedMinDep;
        setError("Couldn't reach the routing service. Check your connection and try again.");
      } finally {
        if (!silent && reqId === reqSeqRef.current) setLoading(false);
      }
    },
    []
  );

  const buildQueryKey = (search: PlannerSearch, walks: HubWalkMap, sims: SimMap) => {
    const { theta, miss } = effectiveStyleParams(search);
    return JSON.stringify([
      search.from || DEFAULT_FROM,
      search.to || DEFAULT_TO,
      search.date || todayLocalISO(),
      search.time || 'now',
      search.timeMode || 'dep',
      search.mode || 'flex',
      search.transfers ?? 'any',
      resolveWalkPace(search),
      serializeHubWalksParam(walks),
      serializeSimParam(sims),
      theta,
      miss,
    ]);
  };

  const syncSearchAndFetch = useCallback(
    (search: PlannerSearch) => {
      activeSearchRef.current = search;
      const normSim = search.sim?.trim() || undefined;
      if (normSim !== lastSearchSimRef.current) {
        lastSearchSimRef.current = normSim;
        const parsed = parseSimParam(normSim);
        simOverridesRef.current = parsed;
        setSimOverrides(parsed);
      }
      const queryKey = buildQueryKey(search, hubWalksRef.current, simOverridesRef.current);
      if (queryKey === lastFetchedKeyRef.current) {
        if (
          search.timeMode !== 'arr' &&
          search.winStart != null &&
          loadedMinDepMinRef.current != null &&
          search.winStart < loadedMinDepMinRef.current
        ) {
          const targetStart = Math.max(0, search.winStart);
          minDepOverrideRef.current = targetStart;
          executeFetch(search, targetStart);
        }
        return;
      }
      lastFetchedKeyRef.current = queryKey;
      minDepOverrideRef.current = null;
      executeFetch(search, null);
    },
    [executeFetch]
  );

  const applyHubWalksUpdate = useCallback(
    (next: HubWalkMap) => {
      hubWalksRef.current = next;
      setHubWalksState(next);
      saveStoredHubWalks(next);
      lastFetchedKeyRef.current = buildQueryKey(activeSearchRef.current, next, simOverridesRef.current);
      executeFetch(activeSearchRef.current, minDepOverrideRef.current, next);
    },
    [executeFetch]
  );

  const setHubWalk = useCallback(
    (key: string, walkMin: number, label: string) => {
      const clamped = Math.max(2, Math.min(45, Math.round(walkMin)));
      const next: HubWalkMap = {
        ...hubWalksRef.current,
        [key]: { walkMin: clamped, label },
      };
      applyHubWalksUpdate(next);
    },
    [applyHubWalksUpdate]
  );

  const resetHubWalk = useCallback(
    (key: string) => {
      if (!(key in hubWalksRef.current)) return;
      const next: HubWalkMap = { ...hubWalksRef.current };
      delete next[key];
      applyHubWalksUpdate(next);
    },
    [applyHubWalksUpdate]
  );

  const clearAllHubWalks = useCallback(() => {
    if (Object.keys(hubWalksRef.current).length === 0) return;
    applyHubWalksUpdate({});
  }, [applyHubWalksUpdate]);

  const ensureEarlierDep = useCallback(
    async (targetMin: number) => {
      const clamped = Math.max(0, targetMin);
      if (loadedMinDepMin != null && clamped >= loadedMinDepMin) return;
      minDepOverrideRef.current = clamped;
      await executeFetch(activeSearchRef.current, clamped);
    },
    [executeFetch, loadedMinDepMin]
  );

  const refreshRt = useCallback(async () => {
    const res = await fetch('/api/rt/refresh', { method: 'POST', cache: 'no-store' });
    if (res.ok) {
      const ov: LiveOverlay = await res.json();
      setLive({ ...ov, simulated_trip_ids: Object.keys(simOverridesRef.current) });
      setRtRefreshSeq((n) => n + 1);
      await executeFetch(activeSearchRef.current, minDepOverrideRef.current);
    }
  }, [executeFetch]);

  // Auto-poll live feed every 35s while viewing today's schedule in a visible tab,
  // and refetch immediately on visibilitychange when returning to the tab.
  useEffect(() => {
    const pollIfDue = () => {
      if (typeof document !== 'undefined' && document.visibilityState !== 'visible') return;
      const curSearch = activeSearchRef.current;
      const isToday = (curSearch.date || todayLocalISO()) === todayLocalISO();
      if (!isToday) return;
      if (lastFetchedKeyRef.current) {
        void executeFetch(curSearch, minDepOverrideRef.current, undefined, undefined, true).then(
          () => setRtRefreshSeq((n) => n + 1)
        );
      } else {
        fetch('/api/health', { cache: 'no-store' })
          .then((r) => (r.ok ? r.json() : null))
          .then((h: HealthResponse | null) => {
            if (h) {
              setHealth(h);
              setLive(h.live);
            }
          })
          .catch(() => {});
      }
    };
    const id = window.setInterval(pollIfDue, 35_000);
    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        pollIfDue();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.clearInterval(id);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [executeFetch]);

  const syncSimToUrl = useCallback(
    (simStr: string) => {
      const nextSim = simStr || undefined;
      lastSearchSimRef.current = nextSim;
      activeSearchRef.current = { ...activeSearchRef.current, sim: nextSim };
      if (!nextSim || !router.state.location.pathname.startsWith('/hotspots')) {
        void router.navigate({
          to: '.',
          search: (prev: Record<string, unknown>) => {
            const next = { ...prev };
            if (nextSim) {
              next.sim = nextSim;
            } else {
              delete next.sim;
            }
            return next;
          },
          replace: true,
          resetScroll: false,
        } as never);
      }
    },
    [router]
  );

  const injectDisruption = useCallback(
    async (tripId: string, delayMin: number, canceled: boolean) => {
      const next: SimMap = {
        ...simOverridesRef.current,
        [tripId]: {
          delayMin: Math.max(0, Math.round(delayMin)),
          canceled,
        },
      };
      simOverridesRef.current = next;
      setSimOverrides(next);
      const simStr = serializeSimParam(next);
      syncSimToUrl(simStr);
      lastFetchedKeyRef.current = buildQueryKey(activeSearchRef.current, hubWalksRef.current, next);
      await executeFetch(activeSearchRef.current, minDepOverrideRef.current, undefined, next);
    },
    [executeFetch, syncSimToUrl]
  );

  const clearSim = useCallback(async () => {
    const next: SimMap = {};
    simOverridesRef.current = next;
    setSimOverrides(next);
    syncSimToUrl('');
    lastFetchedKeyRef.current = buildQueryKey(activeSearchRef.current, hubWalksRef.current, next);
    await executeFetch(activeSearchRef.current, minDepOverrideRef.current, undefined, next);
  }, [executeFetch, syncSimToUrl]);

  const simParam = serializeSimParam(simOverrides);

  return (
    <RouteDataContext.Provider
      value={{
        health,
        live,
        routeData,
        loading,
        error,
        loadedMinDepMin,
        activeSearch: activeSearchRef.current,
        hubWalks,
        simOverrides,
        simParam,
        setHubWalk,
        resetHubWalk,
        clearAllHubWalks,
        syncSearchAndFetch,
        ensureEarlierDep,
        refreshRt,
        rtRefreshSeq,
        injectDisruption,
        clearSim,
      }}
    >
      {children}
    </RouteDataContext.Provider>
  );
}

export function useRouteData() {
  const ctx = useContext(RouteDataContext);
  if (!ctx) throw new Error('useRouteData must be used inside RouteDataProvider');
  return ctx;
}
