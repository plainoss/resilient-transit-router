import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { useRouter } from '@tanstack/react-router';
import type {
  HealthResponse,
  HubWalkMap,
  LiveOverlay,
  PlannerSearch,
  ResilientItinerary,
  RouteApiResponse,
  WalkPace,
} from '../types';
import {
  DEFAULT_FROM,
  DEFAULT_TO,
  currentLocalMin,
  deduplicateItineraries,
  effectiveStyleParams,
  extractApiErrorMessage,
  fmtShortTime,
  parseHHMM,
  resetSearchToNow,
  shallowSearchEqual,
  todayLocalISO,
} from '../utils';

const HUB_WALKS_STORAGE_KEY = 'resilient_rail_hub_walks_v1';
const BOARDING_TIPS_STORAGE_KEY = 'resilient_rail_boarding_tips_v1';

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
      if (Number.isInteger(dm) && dm >= -60 && dm <= 360) {
        out[tripId] = { delayMin: dm, canceled: false };
      }
    }
  }
  return out;
}

function serializeSimParam(map: SimMap): string {
  return Object.entries(map)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([tripId, ov]) => `${tripId}:${ov.canceled ? 'cancel' : Math.max(-60, Math.min(360, Math.round(ov.delayMin)))}`)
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

function loadStoredBoardingTips(): boolean {
  try {
    const raw = window.localStorage.getItem(BOARDING_TIPS_STORAGE_KEY);
    if (raw === '0' || raw === 'false') return false;
    return true;
  } catch {
    return true;
  }
}

function saveStoredBoardingTips(enabled: boolean) {
  try {
    window.localStorage.setItem(BOARDING_TIPS_STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage quota / private mode failures
  }
}

function resolveWalkPace(search: PlannerSearch): WalkPace {
  if (search.pace) return search.pace;
  if (search.walk != null && search.walk < 0) return 'fast';
  if (search.walk != null && search.walk >= 5) return 'relaxed5';
  if (search.walk != null && search.walk > 0) return 'relaxed3';
  return 'normal';
}

/** Server caps /api/route at this many itineraries per response (`MAX_API_ITINERARIES`). */
const API_ITINERARY_CAP = 40;
/** Initial page upper bound (23:30). Paging goes further, up to the end of the service day. */
const FIRST_PAGE_END_MIN = 23 * 60 + 30;
/** Latest departure the API accepts (`HH` is limited to 00..=29): 29:59. */
const SERVICE_DAY_END_MIN = 29 * 60 + 59;
const MAX_COVERAGE_PAGES = 12;
const MAX_EARLIER_PAGES = 12;

/** `HH:MM` for the API, allowing service-day hours beyond 23 (unlike `fmtShortTime`, which wraps). */
function fmtApiClock(min: number): string {
  const m = Math.max(0, Math.min(SERVICE_DAY_END_MIN, Math.round(min)));
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
}

function bestWinnerIds(d: RouteApiResponse): Set<string> {
  const ids = new Set<string>();
  for (const id of [d.best_tradeoff_id, d.best_reliable_id, d.best_mean_id, d.best_cvar90_id, d.best_p90_id]) {
    if (id) ids.add(id);
  }
  return ids;
}

/**
 * Departure minute up to which a page is known to be complete.
 *
 * An uncapped page contains everything in its window, so it is complete through `windowEndMin`.
 * A capped page (>= 40 rows) keeps the 40 earliest arrivals *plus every `best_*` winner*, and a
 * winner may depart hours after the other rows. Only non-winner rows tell how far the window was
 * really covered, so the winners must not move the cursor.
 */
function pageCoveredThrough(
  data: RouteApiResponse,
  rawCount: number,
  windowEndMin: number,
  fromMin: number
): number {
  if (data.truncated === false || rawCount < API_ITINERARY_CAP) return windowEndMin;
  const winners = bestWinnerIds(data);
  let m = fromMin;
  for (const it of data.itineraries || []) {
    if (!winners.has(it.id) && it.dep_min > m) m = it.dep_min;
  }
  // Guarantee progress even if >= 40 rows share one departure minute.
  return Math.min(windowEndMin, m > fromMin ? m : fromMin + 1);
}

/** Identity of the data set a pager works on (hub walks / sim edits keep it, a new search drops it). */
function searchDataKey(search: PlannerSearch, date: string): string {
  const { theta, miss } = effectiveStyleParams(search);
  return JSON.stringify([
    (search.from || DEFAULT_FROM).trim(),
    (search.to || DEFAULT_TO).trim(),
    date,
    search.time || 'now',
    search.timeMode || 'dep',
    search.mode || 'flex',
    search.transfers ?? 'any',
    resolveWalkPace(search),
    theta,
    miss,
  ]);
}

function maxDepOf(itins: ResilientItinerary[]): number | null {
  let m: number | null = null;
  for (const it of itins) if (m == null || it.dep_min > m) m = it.dep_min;
  return m;
}

function minDepOf(itins: ResilientItinerary[]): number | null {
  let m: number | null = null;
  for (const it of itins) if (m == null || it.dep_min < m) m = it.dep_min;
  return m;
}

function mergeItineraries(
  base: ResilientItinerary[],
  extra: ResilientItinerary[]
): { list: ResilientItinerary[]; added: number } {
  const known = new Set(base.map((i) => i.id));
  const fresh = deduplicateItineraries(extra).filter((i) => !known.has(i.id));
  if (fresh.length === 0) return { list: base, added: 0 };
  const list = [...base, ...fresh].sort(
    (a, b) => a.dep_min - b.dep_min || a.scheduled_arr_min - b.scheduled_arr_min || a.id.localeCompare(b.id)
  );
  return { list, added: fresh.length };
}

function friendlyHttpError(status: number, txt: string): string {
  return extractApiErrorMessage(status, txt);
}

interface RouteQueryInput {
  search: PlannerSearch;
  /** Service date for this request; frozen by the caller so all pages of one list share one anchor. */
  date: string;
  minDepMin: number;
  maxDepMin: number;
  walks: HubWalkMap;
  sims: SimMap;
}

function buildRouteParams({ search, date, minDepMin, maxDepMin, walks, sims }: RouteQueryInput): URLSearchParams {
  const from = (search.from || DEFAULT_FROM).trim();
  const to = (search.to || DEFAULT_TO).trim();
  const maxTransfers =
    search.transfers != null && Number.isInteger(search.transfers) && search.transfers >= 0 && search.transfers <= 8
      ? search.transfers
      : null;
  const { theta, miss } = effectiveStyleParams(search);
  const params = new URLSearchParams({
    from,
    to,
    date,
    mode: search.mode || 'flex',
    theta: String(theta),
    miss_penalty: String(miss),
    walk_pace: resolveWalkPace(search),
    min_dep: fmtApiClock(minDepMin),
    max_dep: fmtApiClock(maxDepMin),
  });
  if (maxTransfers != null) params.set('max_transfers', String(maxTransfers));
  const hubWalksStr = serializeHubWalksParam(walks);
  if (hubWalksStr) params.set('hub_walks', hubWalksStr);
  const simStr = serializeSimParam(sims);
  if (simStr) params.set('sim', simStr);
  if ((search.timeMode || 'dep') === 'arr' && search.time) params.set('deadline', search.time);
  return params;
}

interface RoutePageResult {
  data?: RouteApiResponse;
  rawCount: number;
  error?: string;
  aborted?: boolean;
}

async function requestRoutePage(params: URLSearchParams, signal?: AbortSignal): Promise<RoutePageResult> {
  try {
    const res = await fetch(`/api/route?${params.toString()}`, { cache: 'no-store', signal });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      return { rawCount: 0, error: friendlyHttpError(res.status, txt) };
    }
    const data: RouteApiResponse = await res.json();
    return { data, rawCount: data.itineraries?.length ?? 0 };
  } catch (e: unknown) {
    if (signal?.aborted || (e instanceof Error && e.name === 'AbortError')) {
      return { rawCount: 0, aborted: true };
    }
    return { rawCount: 0, error: "Couldn't reach the routing service. Check your connection and try again." };
  }
}

export interface PagerResult {
  /** Number of itineraries that were not loaded before. */
  added: number;
  /** True when everything up to the end of the service day (29:59) is loaded. */
  exhausted: boolean;
  /** Latest / earliest `dep_min` loaded after the call. */
  maxDepMin: number | null;
  minDepMin: number | null;
  /** All itineraries loaded after the call (merged, deduplicated, sorted by departure). */
  itineraries: ResilientItinerary[];
  error?: string;
  /** The request was superseded by a newer search; ignore the result. */
  stale?: boolean;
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
  showBoardingTips: boolean;
  setShowBoardingTips: (enabled: boolean) => void;
  simOverrides: SimMap;
  simParam: string;
  setHubWalk: (key: string, walkMin: number, label: string) => void;
  resetHubWalk: (key: string) => void;
  clearAllHubWalks: () => void;
  syncSearchAndFetch: (search: PlannerSearch) => void;
  jumpToNow: () => void;
  ensureEarlierDep: (targetMin: number) => Promise<void>;
  /** Fetch the next page of departures after everything already loaded (merged into the list). */
  loadLater: () => Promise<PagerResult>;
  /** Fetch departures between `targetMin` and the earliest loaded departure (merged into the list). */
  loadEarlier: (targetMin: number) => Promise<PagerResult>;
  /** True once the server returned nothing newer for the loaded service day. */
  laterExhausted: boolean;
  /**
   * Identity of the search the loaded `routeData` belongs to. It changes atomically with the data
   * of a *new* search (never for pages, live refreshes, hub-walk or sim edits), so views can tell
   * "more of the same list" from "a different list".
   */
  dataKey: string | null;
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
  const [laterExhausted, setLaterExhausted] = useState(false);
  const [loadedDataKey, setDataKey] = useState<string | null>(null);
  const [rtRefreshSeq, setRtRefreshSeq] = useState(0);
  const [hubWalks, setHubWalksState] = useState<HubWalkMap>(() => loadStoredHubWalks());
  const [showBoardingTips, setShowBoardingTipsState] = useState<boolean>(() =>
    loadStoredBoardingTips()
  );
  const setShowBoardingTips = useCallback((enabled: boolean) => {
    setShowBoardingTipsState(enabled);
    saveStoredBoardingTips(enabled);
  }, []);
  const [simOverrides, setSimOverrides] = useState<SimMap>(() =>
    parseSimParam(
      typeof window !== 'undefined' ? new URLSearchParams(window.location.search).get('sim') || undefined : undefined
    )
  );

  const [activeSearch, setActiveSearch] = useState<PlannerSearch>({
    from: DEFAULT_FROM,
    to: DEFAULT_TO,
  });
  const reqSeqRef = useRef(0);
  const activeFetchAbortRef = useRef<AbortController | null>(null);
  const hubWalkDebounceRef = useRef<number | null>(null);
  const activeSearchRef = useRef<PlannerSearch>(activeSearch);

  const commitActiveSearch = useCallback((next: PlannerSearch) => {
    activeSearchRef.current = next;
    setActiveSearch((prev) => (shallowSearchEqual(prev, next) ? prev : next));
  }, []);
  const minDepOverrideRef = useRef<number | null>(null);
  const loadedMinDepMinRef = useRef<number | null>(null);
  const routeDataRef = useRef<RouteApiResponse | null>(null);
  /** Everything departing in [loadedMin, loadedThrough] is loaded (contiguous). */
  const loadedThroughRef = useRef<number | null>(null);
  /** Search / service date / key the loaded data belongs to (pagers must not mix other queries in). */
  const dataSearchRef = useRef<PlannerSearch | null>(null);
  const dataDateRef = useRef<string | null>(null);
  const dataSearchKeyRef = useRef<string | null>(null);
  /** Request id of the newest non-silent fetch that is still pending. */
  const loudPendingRef = useRef<number | null>(null);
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
          if (!routeDataRef.current) {
            setLive(h.live ?? null);
          }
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
      silent = false,
      fresh = false,
      carryOver = false
    ) => {
      // A silent live poll must never supersede a pending user-visible fetch (it would leave
      // `loading` stuck and drop that fetch's result).
      if (silent && loudPendingRef.current != null) return;
      const reqId = ++reqSeqRef.current;
      if (!silent) {
        activeFetchAbortRef.current?.abort();
        loudPendingRef.current = reqId;
      }
      const controller = new AbortController();
      if (!silent) activeFetchAbortRef.current = controller;
      const fromName = (search.from || DEFAULT_FROM).trim();
      const toName = (search.to || DEFAULT_TO).trim();
      const date = search.date || todayLocalISO();
      const isToday = date === todayLocalISO();
      const timeMode = search.timeMode || 'dep';
      const parsedTime = parseHHMM(search.time);
      const activeWalks = customWalksOverride ?? hubWalksRef.current;
      const activeSims = customSimOverride ?? simOverridesRef.current;
      const dataKey = searchDataKey(search, date);

      // Client-side same-station guard avoids a wasted 400 and clears stale results immediately
      if (fromName && toName && fromName.toLowerCase() === toName.toLowerCase()) {
        if (!silent) {
          routeDataRef.current = null;
          dataSearchRef.current = search;
          dataDateRef.current = date;
          dataSearchKeyRef.current = null;
          loadedThroughRef.current = null;
          setDataKey(null);
          setRouteData(null);
          setLaterExhausted(false);
          setError('Origin and destination must be different stations.');
          setLoading(false);
          if (loudPendingRef.current === reqId) loudPendingRef.current = null;
        }
        return;
      }

      let minDepMin: number;
      if (minDepOverride != null) {
        minDepMin = Math.max(0, minDepOverride);
      } else if (timeMode === 'arr') {
        minDepMin = parsedTime != null && parsedTime < 360 ? Math.max(0, parsedTime - 180) : 300;
      } else if (parsedTime != null) {
        minDepMin = search.winStart != null ? Math.max(0, Math.min(parsedTime, search.winStart)) : parsedTime;
      } else if (search.winStart != null) {
        minDepMin = Math.max(0, search.winStart);
      } else if (isToday) {
        minDepMin = Math.min(23 * 60, currentLocalMin());
      } else {
        minDepMin = 300;
      }

      // Pages already loaded via "Later connections" (or encoded in a shared URL's `winSpan`)
      // are fetched up to the covered horizon so they don't vanish on hub-walk / sim edits or reload.
      const winBase = search.winStart ?? minDepMin;
      const urlCoverTarget =
        timeMode !== 'arr' && search.winSpan != null && search.winSpan > 180
          ? Math.min(SERVICE_DAY_END_MIN, Math.max(0, winBase) + search.winSpan)
          : null;
      const refreshCoverTarget =
        !fresh && dataSearchKeyRef.current === dataKey && routeDataRef.current != null
          ? loadedThroughRef.current
          : null;
      const coverTarget =
        refreshCoverTarget != null && urlCoverTarget != null
          ? Math.max(refreshCoverTarget, urlCoverTarget)
          : refreshCoverTarget ?? urlCoverTarget;

      const prevLoadedMinDep = loadedMinDepMinRef.current;
      loadedMinDepMinRef.current = minDepMin;

      const firstEndMin = Math.min(SERVICE_DAY_END_MIN, Math.max(FIRST_PAGE_END_MIN, minDepMin + 90));
      const pageParams = (fromMin: number, toMin: number) =>
        buildRouteParams({
          search,
          date,
          minDepMin: fromMin,
          maxDepMin: toMin,
          walks: activeWalks,
          sims: activeSims,
        });

      if (!silent) {
        setLoading(true);
        setError(null);
      }
      try {
        const first = await requestRoutePage(pageParams(minDepMin, firstEndMin), controller.signal);
        if (first.aborted || reqId !== reqSeqRef.current) return;
        if (first.error || !first.data) {
          if (silent) return;
          loadedMinDepMinRef.current = prevLoadedMinDep;
          // Clear stale results on error so users never mistake the previous corridor for the failed query
          routeDataRef.current = null;
          dataSearchRef.current = search;
          dataDateRef.current = date;
          dataSearchKeyRef.current = null;
          loadedThroughRef.current = null;
          setDataKey(null);
          setRouteData(null);
          setLaterExhausted(false);
          setError(first.error ?? "Couldn't load connections. Try again in a moment.");
          return;
        }
        let itineraries = deduplicateItineraries(first.data.itineraries || []);
        let through = pageCoveredThrough(first.data, first.rawCount, firstEndMin, minDepMin);
        if (coverTarget != null) {
          for (let page = 0; page < MAX_COVERAGE_PAGES && through < coverTarget && through < SERVICE_DAY_END_MIN; page++) {
            const more = await requestRoutePage(pageParams(through, SERVICE_DAY_END_MIN), controller.signal);
            if (more.aborted || reqId !== reqSeqRef.current) return;
            if (!more.data || more.data.date !== first.data.date) break;
            itineraries = mergeItineraries(itineraries, more.data.itineraries || []).list;
            through = pageCoveredThrough(more.data, more.rawCount, SERVICE_DAY_END_MIN, through);
          }
        }
        if (carryOver && !fresh && dataSearchKeyRef.current === dataKey && routeDataRef.current) {
          // A live refresh may update values, but must not make visible rows vanish: keep rows the new
          // response no longer lists (e.g. cut by the 40-row cap or re-ranked) until they have
          // departed more than 30 min ago.
          const stale = routeDataRef.current.itineraries.filter(
            (it) => !(isToday && it.dep_min < currentLocalMin() - 30)
          );
          itineraries = mergeItineraries(itineraries, stale).list;
        }
        const dedupedData: RouteApiResponse = { ...first.data, itineraries };
        routeDataRef.current = dedupedData;
        dataSearchRef.current = search;
        dataDateRef.current = date;
        dataSearchKeyRef.current = dataKey;
        loadedThroughRef.current = through;
        setLaterExhausted(through >= SERVICE_DAY_END_MIN);
        setDataKey(dataKey);
        setRouteData(dedupedData);
        setLive(dedupedData.live ?? null);
        loadedMinDepMinRef.current = minDepMin;
        setLoadedMinDepMin(minDepMin);
      } finally {
        if (loudPendingRef.current === reqId) loudPendingRef.current = null;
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
      commitActiveSearch(search);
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
      executeFetch(search, null, undefined, undefined, false, true);
    },
    [executeFetch, commitActiveSearch]
  );

  const jumpToNow = useCallback(() => {
    const nextSearch = resetSearchToNow(activeSearchRef.current);
    commitActiveSearch(nextSearch);
    minDepOverrideRef.current = null;
    lastFetchedKeyRef.current = buildQueryKey(nextSearch, hubWalksRef.current, simOverridesRef.current);
    void executeFetch(nextSearch, null, undefined, undefined, false, true);
  }, [commitActiveSearch, executeFetch]);

  const applyHubWalksUpdate = useCallback(
    (next: HubWalkMap, immediate = false) => {
      hubWalksRef.current = next;
      setHubWalksState(next);
      saveStoredHubWalks(next);
      if (hubWalkDebounceRef.current != null) {
        window.clearTimeout(hubWalkDebounceRef.current);
        hubWalkDebounceRef.current = null;
      }
      const run = () => {
        hubWalkDebounceRef.current = null;
        lastFetchedKeyRef.current = buildQueryKey(activeSearchRef.current, next, simOverridesRef.current);
        void executeFetch(activeSearchRef.current, minDepOverrideRef.current, next);
      };
      if (immediate) {
        run();
      } else {
        // Cancel any in-flight request immediately and debounce rapid stepper clicks (~250ms)
        activeFetchAbortRef.current?.abort();
        hubWalkDebounceRef.current = window.setTimeout(run, 250);
      }
    },
    [executeFetch]
  );

  useEffect(() => {
    return () => {
      if (hubWalkDebounceRef.current != null) {
        window.clearTimeout(hubWalkDebounceRef.current);
      }
      activeFetchAbortRef.current?.abort();
    };
  }, []);

  const setHubWalk = useCallback(
    (key: string, walkMin: number, label: string) => {
      const clamped = Math.max(2, Math.min(45, Math.round(walkMin)));
      const next: HubWalkMap = {
        ...hubWalksRef.current,
        [key]: { walkMin: clamped, label },
      };
      applyHubWalksUpdate(next, false);
    },
    [applyHubWalksUpdate]
  );

  const resetHubWalk = useCallback(
    (key: string) => {
      if (!(key in hubWalksRef.current)) return;
      const next: HubWalkMap = { ...hubWalksRef.current };
      delete next[key];
      applyHubWalksUpdate(next, true);
    },
    [applyHubWalksUpdate]
  );

  const clearAllHubWalks = useCallback(() => {
    if (Object.keys(hubWalksRef.current).length === 0) return;
    applyHubWalksUpdate({}, true);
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

  const loadLaterOnce = useCallback(async (): Promise<PagerResult> => {
    const seq = reqSeqRef.current;
    const current = routeDataRef.current;
    const search = dataSearchRef.current;
    const date = dataDateRef.current;
    const itins = current?.itineraries ?? [];
    const snapshot = { maxDepMin: maxDepOf(itins), minDepMin: minDepOf(itins), itineraries: itins };
    if (!current || !search || !date) return { added: 0, exhausted: false, ...snapshot, stale: true };
    const from = loadedThroughRef.current ?? maxDepOf(itins) ?? 0;
    if (from >= SERVICE_DAY_END_MIN) return { added: 0, exhausted: true, ...snapshot };
    const page = await requestRoutePage(
      buildRouteParams({
        search,
        date,
        minDepMin: from,
        maxDepMin: SERVICE_DAY_END_MIN,
        walks: hubWalksRef.current,
        sims: simOverridesRef.current,
      })
    );
    if (seq !== reqSeqRef.current || routeDataRef.current !== current) {
      return { added: 0, exhausted: false, ...snapshot, stale: true };
    }
    if (page.error || !page.data) return { added: 0, exhausted: false, ...snapshot, error: page.error };
    if (page.data.date !== current.date) {
      // A server that re-anchors on min_dep's calendar day would shift every dep_min past midnight;
      // never mix such a page in. Treat the loaded range as the end of what can be paged.
      loadedThroughRef.current = SERVICE_DAY_END_MIN;
      setLaterExhausted(true);
      return { added: 0, exhausted: true, ...snapshot };
    }
    const merged = mergeItineraries(itins, page.data.itineraries || []);
    const through = pageCoveredThrough(page.data, page.rawCount, SERVICE_DAY_END_MIN, from);
    loadedThroughRef.current = through;
    const exhausted = through >= SERVICE_DAY_END_MIN;
    setLaterExhausted(exhausted);
    if (merged.added > 0) {
      const next = { ...current, itineraries: merged.list };
      routeDataRef.current = next;
      setRouteData(next);
    }
    return {
      added: merged.added,
      exhausted,
      maxDepMin: maxDepOf(merged.list),
      minDepMin: minDepOf(merged.list),
      itineraries: merged.list,
    };
  }, []);

  const loadLater = useCallback(async (): Promise<PagerResult> => {
    let res = await loadLaterOnce();
    // A live refresh landed while the request was in flight: retry once against the fresh data,
    // unless a new search is already loading.
    if (res.stale && loudPendingRef.current == null) res = await loadLaterOnce();
    return res;
  }, [loadLaterOnce]);

  const loadEarlier = useCallback(async (targetMin: number): Promise<PagerResult> => {
    const seq = reqSeqRef.current;
    const current = routeDataRef.current;
    const search = dataSearchRef.current;
    const date = dataDateRef.current;
    let itins = current?.itineraries ?? [];
    const base = { maxDepMin: maxDepOf(itins), minDepMin: minDepOf(itins), itineraries: itins };
    if (!current || !search || !date) return { added: 0, exhausted: false, ...base, stale: true };
    const target = Math.max(0, targetMin);
    const upper = loadedMinDepMinRef.current ?? minDepOf(itins) ?? target;
    if (target >= upper) return { added: 0, exhausted: target <= 0, ...base };
    let added = 0;
    let cursor = target;
    // Page forward through [target, upper]: the server returns at most 40 itineraries per request
    // (earliest arrivals first), so a 2 h chunk may need more than one request. Nothing is committed
    // unless the whole slice was fetched, so a failed page can never leave an uncovered gap.
    for (let page = 0; page < MAX_EARLIER_PAGES && cursor < upper; page++) {
      const res = await requestRoutePage(
        buildRouteParams({
          search,
          date,
          minDepMin: cursor,
          maxDepMin: upper,
          walks: hubWalksRef.current,
          sims: simOverridesRef.current,
        })
      );
      if (seq !== reqSeqRef.current || routeDataRef.current !== current) {
        return { added: 0, exhausted: false, ...base, stale: true };
      }
      if (res.error || !res.data) return { added: 0, exhausted: false, ...base, error: res.error };
      const merged = mergeItineraries(itins, res.data.itineraries || []);
      added += merged.added;
      itins = merged.list;
      cursor = pageCoveredThrough(res.data, res.rawCount, upper, cursor);
    }
    if (cursor < upper) {
      return { added: 0, exhausted: false, ...base, error: 'Too many departures in that period. Please try again.' };
    }
    loadedMinDepMinRef.current = target;
    setLoadedMinDepMin(target);
    minDepOverrideRef.current = target;
    if (added > 0) {
      const next = { ...current, itineraries: itins };
      routeDataRef.current = next;
      setRouteData(next);
    }
    return {
      added,
      exhausted: false,
      maxDepMin: maxDepOf(itins),
      minDepMin: minDepOf(itins),
      itineraries: itins,
    };
  }, []);

  const refreshRt = useCallback(async () => {
    const res = await fetch('/api/rt/refresh', { method: 'POST', cache: 'no-store' });
    if (res.ok) {
      const ov: LiveOverlay = await res.json();
      setLive({ ...ov, simulated_trip_ids: Object.keys(simOverridesRef.current) });
      setRtRefreshSeq((n) => n + 1);
      await executeFetch(activeSearchRef.current, minDepOverrideRef.current, undefined, undefined, false, false, true);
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
        void executeFetch(curSearch, minDepOverrideRef.current, undefined, undefined, true, false, true).then(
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
      commitActiveSearch({ ...activeSearchRef.current, sim: nextSim });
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
    [router, commitActiveSearch]
  );

  const injectDisruption = useCallback(
    async (tripId: string, delayMin: number, canceled: boolean) => {
      const next: SimMap = {
        ...simOverridesRef.current,
        [tripId]: {
          delayMin: Math.max(-60, Math.min(360, Math.round(delayMin))),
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
        activeSearch,
        hubWalks,
        showBoardingTips,
        setShowBoardingTips,
        simOverrides,
        simParam,
        setHubWalk,
        resetHubWalk,
        clearAllHubWalks,
        syncSearchAndFetch,
        jumpToNow,
        ensureEarlierDep,
        loadLater,
        loadEarlier,
        laterExhausted,
        dataKey: loadedDataKey,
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
