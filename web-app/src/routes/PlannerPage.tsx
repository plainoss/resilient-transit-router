import { Outlet, getRouteApi, useNavigate } from '@tanstack/react-router';
import type React from 'react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  IconCheck,
  IconExpandLess,
  IconExpandMore,
  IconSchedule,
  IconShowChart,
  IconSparkle,
  IconSwapVert,
} from '../components/Icons';
import { ItineraryRow } from '../components/ItineraryRow';
import { ResilienceChart } from '../components/ResilienceChart';
import { SearchBar } from '../components/SearchBar';
import { useLiveSync, useNowMs } from '../context/LiveSyncContext';
import { useRouteData } from '../context/RouteDataContext';
import { FORECAST_WARMING_BANNER, forecastLabel, horizonNoticeText } from '../forecast';
import { suppressScrollChrome } from '../scrollChrome';
import type { PlannerSearch, SortMode } from '../types';
import {
  addDaysISO,
  applyFrozenAndPrependedOrder,
  berlinCurrentMin,
  compareItinerariesByBest,
  compareItinerariesByTime,
  computeTimeRangeLabel,
  computeTimelineTicks,
  computeWindowRanking,
  condenseSameDepartureRows,
  deadlineBannerState,
  deduplicateItineraries,
  fastestFilterLabel,
  fmtDayLabel,
  fmtDur,
  fmtShortTime,
  fmtTime,
  isItineraryCanceled,
  isItineraryInProgress,
  isItineraryPast,
  itinEffArr,
  itinEffDep,
  itinEffDur,
  isRawStationId,
  hasMiniCascadeFor,
  matchesStationFilter,
  pct,
  pruneSlowerConnections,
  topFallbackOf,
  truncationBannerText,
  useCompactView,
} from '../utils';

const routeApi = getRouteApi('/_planner');

export function PlannerPage() {
  const search = routeApi.useSearch();
  const navigate = useNavigate({ from: '/' });
  const {
    health,
    routeData,
    loading,
    hasDeferredLiveUpdate,
    applyDeferredLiveUpdate,
    error,
    hubWalks,
    simOverrides,
    clearAllHubWalks,
    syncSearchAndFetch,
    loadLater,
    loadEarlier,
    laterExhausted,
    dataKey,
  } = useRouteData();
  const { berlinDate, dayRolloverPending, dismissDayRollover } = useLiveSync();
  const nowMs = useNowMs();
  const [isScrolled, setIsScrolled] = useState(
    () => typeof window !== 'undefined' && window.scrollY > 120
  );
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onScroll = () => setIsScrolled(window.scrollY > 120);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);
  const [pagerBusy, setPagerBusy] = useState<'earlier' | 'later' | null>(null);
  const [pagerError, setPagerError] = useState<{ dir: 'earlier' | 'later'; msg: string } | null>(null);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [, setSortTick] = useState(0);
  const frozenOrderRef = useRef<{ key: string; ids: string[] }>({ key: '', ids: [] });
  /** Earlier-connection batches explicitly loaded in Sort: Best so they stay prepended at the top. */
  const prependedEarlierRef = useRef<{ key: string; ids: string[] }>({ key: '', ids: [] });
  const latestPrependKeyRef = useRef('');
  const stableOrderedRef = useRef<typeof allItins>([]);
  const compact = useCompactView(720);
  const phoneCompact = useCompactView(480);
  /** Row whose on-screen offset is held constant while pages are merged in (scroll anchoring). */
  const scrollAnchorRef = useRef<{ depId: string; prevTop: number } | null>(null);
  /** Ids that have been visible for the current search; they stay visible (monotonic append). */
  const pinnedRef = useRef<{ key: string; ids: Set<string> }>({ key: '', ids: new Set() });
  const navSeqRef = useRef(0);

  useEffect(() => {
    syncSearchAndFetch(search);
  }, [search, syncSearchAndFetch]);

  const updateSearch = (patch: Partial<PlannerSearch>) => {
    if (
      'from' in patch ||
      'to' in patch ||
      'date' in patch ||
      'time' in patch ||
      'timeMode' in patch ||
      'mode' in patch ||
      'transfers' in patch ||
      'walk' in patch ||
      'pace' in patch ||
      'style' in patch ||
      'theta' in patch ||
      'miss' in patch ||
      'sim' in patch
    ) {
      navSeqRef.current += 1;
    }
    navigate({
      resetScroll: false,
      replace: true,
      search: (prev) => {
        const next: PlannerSearch = { ...prev, ...patch };
        if (!next.time) delete next.time;
        if (!next.date || next.date === berlinDate) delete next.date;
        if (!next.timeMode || next.timeMode === 'dep') delete next.timeMode;
        if (next.winStart == null) delete next.winStart;
        if (next.winSpan == null) delete next.winSpan;
        if (next.mode === 'flex') delete next.mode;
        if (next.transfers == null) delete next.transfers;
        delete (next as Record<string, unknown>).max_transfers;
        if (next.walk === 0) delete next.walk;
        if (next.pace === 'normal') delete next.pace;
        if (next.sort === 'time') delete next.sort;
        if (!next.pareto) delete next.pareto;
        if (next.fastest !== false) delete next.fastest;
        if (!next.chart) delete next.chart;
        if (!next.shadows) delete next.shadows;
        if (!next.sim) delete next.sim;
        return next;
      },
    });
  };

  const searchRef = useRef(search);
  searchRef.current = search;
  const openConnection = useCallback(
    (depId: string) => {
      navigate({
        to: '/connection/$depId',
        params: { depId },
        search: () => searchRef.current,
        resetScroll: false,
      });
    },
    [navigate]
  );

  const allItins = useMemo(
    () => deduplicateItineraries(routeData?.itineraries || []),
    [routeData?.itineraries]
  );
  const dlMode = routeData?.deadline_min != null;
  const dlState = deadlineBannerState(routeData?.deadline_min ?? null, allItins);
  const dlImpossible = dlState.kind === 'impossible';

  // DB-style Fastest Connections pruning (with Resilient Backup exemption).
  // Prefer server-computed order-independent `pruned_by` when it covers the loaded slice.
  const fastestOnly = search.fastest !== false;
  const { kept: fastestPool, hiddenBy } = useMemo(() => {
    const serverPruned = routeData?.pruned_by;
    if (serverPruned !== undefined && routeData && allItins.length === routeData.itineraries.length) {
      const byId = new Map(allItins.map((x) => [x.id, x]));
      const hMap = new Map<string, { witness: (typeof allItins)[number]; reason: 'overtaken' | 'slower' }>();
      for (const [id, entry] of Object.entries(serverPruned)) {
        const w = byId.get(entry.witness_id);
        if (w) hMap.set(id, { witness: w, reason: entry.reason });
      }
      if (hMap.size === Object.keys(serverPruned).length) {
        return { kept: allItins.filter((x) => !hMap.has(x.id)), hiddenBy: hMap };
      }
    }
    return pruneSlowerConnections(allItins, {
      bestTradeoffId: routeData?.best_tradeoff_id,
      deadlineMin: routeData?.deadline_min,
    });
  }, [allItins, routeData]);

  // Compute departure horizon from fastestPool first so toggling Fastest ON/OFF reveals hidden trains in-place
  const todayISO = berlinDate;
  const isToday = !search.date || search.date === todayISO;
  const activeDataDate = routeData?.date || search.date || todayISO;
  const isDataToday = activeDataDate === todayISO;
  const isDataPastDate = activeDataDate < todayISO;
  const isDataFutureDate = activeDataDate > todayISO;
  const isTruncated = Boolean(routeData?.truncated);
  const hubWalkEntries = Object.entries(hubWalks);
  // Detect when currently loaded rows belong to a different corridor or date than the URL (e.g. during Swap)
  const isStaleCorridor = Boolean(
    loading &&
      routeData &&
      ((search.from &&
        (isRawStationId(search.from)
          ? Boolean(routeData.origin) &&
            routeData.origin!.trim().toLowerCase() !== search.from.trim().toLowerCase()
          : Boolean(routeData.origin_name) &&
            !matchesStationFilter(routeData.origin_name, search.from))) ||
        (search.to &&
          (isRawStationId(search.to)
            ? Boolean(routeData.destination) &&
              routeData.destination!.trim().toLowerCase() !== search.to.trim().toLowerCase()
            : Boolean(routeData.dest_name) &&
              !matchesStationFilter(routeData.dest_name, search.to))) ||
        (search.date && routeData.date && search.date !== routeData.date))
  );
  const nowMin = berlinCurrentMin(nowMs);
  const parsedTime = parseHHMMSafe(search.time);
  const defaultAnchor =
    search.timeMode === 'arr'
      ? parsedTime != null && parsedTime < 360
        ? Math.max(0, parsedTime - 180)
        : 300
      : parsedTime ?? (isToday ? nowMin : 300);
  const baseStart = search.winStart ?? defaultAnchor;
  const baseSpan = search.winSpan ?? 180;

  let winMin = baseStart;
  let winMax = baseStart + baseSpan;

  let fastestInWin =
    search.timeMode === 'arr'
      ? fastestPool.filter((r) => r.dep_min >= (search.winStart ?? 0))
      : fastestPool.filter((r) => r.dep_min >= baseStart && r.dep_min <= baseStart + baseSpan);

  const afterFastStart = fastestPool.filter((r) => r.dep_min >= baseStart);
  if (search.timeMode !== 'arr' && fastestInWin.length < Math.min(6, afterFastStart.length)) {
    const expandedEnd = afterFastStart[Math.min(6, afterFastStart.length) - 1].dep_min;
    winMax = Math.max(winMax, expandedEnd);
    fastestInWin = afterFastStart.filter((r) => r.dep_min <= winMax);
  }

  const allInWin =
    search.timeMode === 'arr'
      ? allItins.filter((r) => r.dep_min >= (search.winStart ?? 0))
      : allItins.filter((r) => r.dep_min >= winMin && r.dep_min <= winMax);

  const shownBase = fastestOnly ? fastestInWin : allInWin;

  // Monotonic append: everything that was visible for this list stays visible when pages are merged
  // in, the window moves, or a live refresh lands — except rows newly dominated under Fastest mode.
  // The pinned set is reset
  // only when the loaded list itself is replaced by a different search (the context's `dataKey`, which
  // changes together with the data — not when the URL changes while the old list is still on screen)
  // or when Fastest is toggled.
  const pinKey = JSON.stringify([dataKey, fastestOnly]);
  if (pinnedRef.current.key !== pinKey) pinnedRef.current = { key: pinKey, ids: new Set() };
  const pinnedIds = pinnedRef.current.ids;
  const baseIds = new Set(shownBase.map((r) => r.id));
  // Without an explicit window the view follows the clock (or the requested time): rows before the
  // window start simply dropped out of it, exactly like the unpinned list.
  const followsClock = search.winStart == null;
  const pinnedExtra = allItins.filter(
    (r) =>
      pinnedIds.has(r.id) &&
      !baseIds.has(r.id) &&
      !(fastestOnly && hiddenBy.has(r.id)) &&
      !(followsClock && r.dep_min < baseStart)
  );
  const shown = pinnedExtra.length ? [...shownBase, ...pinnedExtra] : shownBase;
  const shownIdSet = new Set(shown.map((r) => r.id));
  const hiddenInWin = allInWin.filter((r) => !shownIdSet.has(r.id)).length;

  const sortMode: SortMode = search.sort || 'time';
  const isPastRow = (it: (typeof shown)[number]) => isItineraryPast(it, activeDataDate, todayISO, nowMin);
  const isInProgressRow = (it: (typeof shown)[number]) =>
    isItineraryInProgress(it, activeDataDate, todayISO, nowMin);
  const wActive = shown.length > 0;
  const { winScore, arrivalDominatedBy, bestInWinId } = shown.length
    ? computeWindowRanking(shown, true, isPastRow, isInProgressRow)
    : { winScore: () => 0, arrivalDominatedBy: new Map(), bestInWinId: null };

  const dlCutoffMin = dlState.cutoffMin;
  const isPastDeadline = (it: (typeof shown)[number]) =>
    dlCutoffMin != null && !isItineraryCanceled(it) && itinEffArr(it) > dlCutoffMin;

  const freshOrdered = [...shown].sort((a, b) => {
    if (sortMode === 'time') {
      if (dlCutoffMin != null) {
        const aLate = isPastDeadline(a) ? 1 : 0;
        const bLate = isPastDeadline(b) ? 1 : 0;
        if (aLate !== bLate) return aLate - bLate;
      }
      // Chronological with a deterministic tie-break, so rows already on screen never swap places
      // when more rows are merged in, keeping viable rows ahead of canceled ones at equal dep_min.
      return compareItinerariesByTime(a, b);
    }
    return compareItinerariesByBest(a, b, {
      isPast: isPastRow,
      isInProgress: isInProgressRow,
      isLate: dlCutoffMin != null ? isPastDeadline : undefined,
      arrivalDominatedBy,
      winScore,
    });
  });

  // Under Sort: Best, keep explicitly loaded earlier rows prepended (scoped by dataKey + sortMode so
  // toggling Fastest doesn't drop them), and freeze row order only while scrolled (scrollY > 120).
  const prependKey = JSON.stringify([dataKey, sortMode]);
  latestPrependKeyRef.current = prependKey;
  if (prependedEarlierRef.current.key !== prependKey) {
    prependedEarlierRef.current = { key: prependKey, ids: [] };
  }
  const freezeKey = JSON.stringify([dataKey, sortMode, fastestOnly]);
  const prependedIds = sortMode === 'best' ? prependedEarlierRef.current.ids : [];
  const freshIds = freshOrdered.map((r) => r.id);
  const canFreezeBest =
    sortMode === 'best' &&
    frozenOrderRef.current.key === freezeKey &&
    frozenOrderRef.current.ids.length > 0 &&
    isScrolled;
  const { ordered, rankingsPendingResort } = applyFrozenAndPrependedOrder(freshOrdered, {
    frozenIds: canFreezeBest ? frozenOrderRef.current.ids : undefined,
    freezeExisting: canFreezeBest,
    prependedIds,
  });
  if (!canFreezeBest) {
    frozenOrderRef.current = { key: freezeKey, ids: ordered.map((r) => r.id) };
  }

  if (
    stableOrderedRef.current.length !== ordered.length ||
    stableOrderedRef.current.some((item, i) => item !== ordered[i])
  ) {
    stableOrderedRef.current = ordered;
  }
  const stableOrdered = stableOrderedRef.current;

  const condensedGroups = useMemo(
    () =>
      condenseSameDepartureRows(stableOrdered, {
        enabled: fastestOnly,
        isPast: (it) => isItineraryPast(it, activeDataDate, todayISO, nowMin),
        isInProgress: (it) => isItineraryInProgress(it, activeDataDate, todayISO, nowMin),
        isAfterDeadline: (it) =>
          dlCutoffMin != null && !isItineraryCanceled(it) && itinEffArr(it) > dlCutoffMin,
      }),
    [stableOrdered, fastestOnly, activeDataDate, todayISO, nowMin, dlCutoffMin]
  );
  const condensedAltCount = ordered.length - condensedGroups.length;

  const vbW = compact ? (phoneCompact ? 344 : 520) : 680;
  const plotW = compact ? (phoneCompact ? 336 : 512) : 510;
  const endCap = compact ? (phoneCompact ? 340 : 516) : 514;

  const anyMiniCascade = useMemo(
    () => ordered.some((r) => hasMiniCascadeFor(r)),
    [ordered]
  );
  const relSpans = ordered
    .map((r) => {
      const planDur = itinEffDur(r);
      const fb = r.is_canceled ? null : topFallbackOf(r);
      const fbDur = fb ? Math.round(fb.expected_final_arr_min) - itinEffDep(r) : 0;
      return Math.max(planDur, Math.min(planDur + 60, fbDur));
    })
    .sort((a, b) => a - b);
  const p90Span = relSpans[Math.min(relSpans.length - 1, Math.floor(relSpans.length * 0.9))] || 180;
  const maxSpanVal = relSpans[relSpans.length - 1] || 180;
  const rawRelSpan = Math.max(90, Math.min(maxSpanVal, Math.max(p90Span, 120)));
  const maxRelSpan = Math.max(120, Math.ceil(rawRelSpan / 30) * 30);
  const relX = (durMin: number) => Math.min(endCap, 4 + (Math.max(0, durMin) / maxRelSpan) * plotW);
  const durTicks = computeTimelineTicks(maxRelSpan, compact);

  // Optional 1-line out-of-window nudge (only if global best is in the future, meaningfully better & outside visible window)
  const globalBest = routeData?.best_tradeoff_id
    ? allItins.find((x) => x.id === routeData.best_tradeoff_id) || null
    : null;
  const globalBestInPast = Boolean(
    globalBest && (isDataPastDate || (isDataToday && globalBest.dep_min < nowMin))
  );
  const globalBestViable = Boolean(
    globalBest &&
      !hiddenBy.has(globalBest.id) &&
      (globalBest.transfers === 0 ||
        globalBest.metrics?.prob_no_missed_transfer == null ||
        globalBest.metrics.prob_no_missed_transfer >= 0.05)
  );
  const winBest = bestInWinId ? ordered.find((x) => x.id === bestInWinId) || null : null;
  const showOutOfWindowNudge =
    globalBest &&
    globalBestViable &&
    !globalBestInPast &&
    winBest &&
    !ordered.some((x) => x.id === globalBest.id) &&
    ((globalBest.metrics?.expected_duration_min != null &&
      winBest.metrics?.expected_duration_min != null &&
      globalBest.metrics.expected_duration_min <= winBest.metrics.expected_duration_min - 10) ||
      (globalBest.metrics?.cvar90_duration_min != null &&
        winBest.metrics?.cvar90_duration_min != null &&
        globalBest.metrics.cvar90_duration_min <= winBest.metrics.cvar90_duration_min - 15) ||
      (globalBest.metrics?.prob_no_missed_transfer != null &&
        winBest.metrics?.prob_no_missed_transfer != null &&
        globalBest.metrics.prob_no_missed_transfer >= winBest.metrics.prob_no_missed_transfer + 0.15));

  const canEarlier = baseStart > 0;
  const lastShownDep = ordered.length ? Math.max(...ordered.map((r) => r.dep_min)) : winMax;
  const laterPool = fastestOnly ? fastestPool : allItins;
  // Departures that are already loaded but fall outside the visible window can be revealed
  // without a request; otherwise "Later connections" has to fetch the next page from the server.
  const moreLoadedLater = laterPool.some((r) => r.dep_min > lastShownDep);
  const pagingEnabled = search.timeMode !== 'arr';
  const showLaterBtn = pagingEnabled && ordered.length > 0 && (moreLoadedLater || !laterExhausted);
  const showLaterEnd = pagingEnabled && ordered.length > 0 && !moreLoadedLater && laterExhausted;
  const showEarlierEnd = pagingEnabled && ordered.length > 0 && !canEarlier;
  const dayLabel = fmtDayLabel(activeDataDate);
  const nextDayISO = addDaysISO(activeDataDate, 1);
  const prevDayISO = addDaysISO(activeDataDate, -1);
  const canPrevDay = prevDayISO >= todayISO;
  const busy = loading || pagerBusy != null;

  const handleEarlier = async (e: React.MouseEvent<HTMLButtonElement>) => {
    e.currentTarget.blur();
    if (busy) return;
    setPagerError(null);
    const myNav = navSeqRef.current;
    const myPrependKey = prependKey;
    const myFreezeKey = freezeKey;
    const mySortMode = sortMode;
    const myDlCutoff = dlCutoffMin;
    const myShownIds = new Set(shownIdSet);
    const myOrderedIds = ordered.map((r) => r.id);
    let target = Math.max(0, baseStart - 120);
    captureScrollAnchor();
    setPagerBusy('earlier');
    try {
      const visibleNow = (itins: typeof allItins) =>
        (fastestOnly
          ? pruneSlowerConnections(itins, {
              bestTradeoffId: routeData?.best_tradeoff_id,
              deadlineMin: routeData?.deadline_min,
            }).kept
          : itins
        ).filter((r) => r.dep_min >= target && r.dep_min < baseStart && !shownIdSet.has(r.id));
      let res = await loadEarlier(target);
      if (navSeqRef.current !== myNav) {
        scrollAnchorRef.current = null;
        return;
      }
      // Nothing (visible) departs in this slice: keep stepping back (at most 3 extra requests) until
      // something shows up or the service day starts.
      for (
        let step = 0;
        step < 3 && !res.stale && !res.error && visibleNow(res.itineraries).length === 0 && target > 0;
        step++
      ) {
        target = Math.max(0, target - 120);
        res = await loadEarlier(target);
        if (navSeqRef.current !== myNav) {
          scrollAnchorRef.current = null;
          return;
        }
      }
      if (res.stale) {
        scrollAnchorRef.current = null;
        setPagerError({ dir: 'earlier', msg: 'The connections were just refreshed. Tap again to load earlier ones.' });
        return;
      }
      if (res.error) {
        scrollAnchorRef.current = null;
        setPagerError({ dir: 'earlier', msg: `Couldn't load earlier connections: ${res.error}` });
        return;
      }
      // Guard against mid-flight sort/fastest toggles using pre-await snapshot + latest key ref.
      if (mySortMode === 'best' && myDlCutoff == null && latestPrependKeyRef.current === myPrependKey) {
        const newEarlierIds = res.itineraries
          .filter((r) => r.dep_min >= target && r.dep_min < baseStart && !myShownIds.has(r.id))
          .sort(compareItinerariesByTime)
          .map((r) => r.id);
        if (newEarlierIds.length > 0) {
          const prevPrepended =
            prependedEarlierRef.current.key === myPrependKey ? prependedEarlierRef.current.ids : [];
          const newSet = new Set(newEarlierIds);
          prependedEarlierRef.current = {
            key: myPrependKey,
            ids: [...newEarlierIds, ...prevPrepended.filter((id) => !newSet.has(id))],
          };
          if (frozenOrderRef.current.key !== myFreezeKey || frozenOrderRef.current.ids.length === 0) {
            frozenOrderRef.current = { key: myFreezeKey, ids: myOrderedIds };
          }
        }
      }
      // Only ever lowers winStart / extends the span: the end of the window stays where it was.
      updateSearch({ winStart: target, winSpan: baseSpan + Math.max(0, baseStart - target) });
      releaseScrollAnchor();
    } finally {
      setPagerBusy(null);
      releaseScrollAnchor();
    }
  };

  /** Rows revealed per "Later connections" click once a page has been loaded. */
  const REVEAL_ROWS = 8;

  const handleLater = async (e: React.MouseEvent<HTMLButtonElement>) => {
    e.currentTarget.blur();
    if (busy) return;
    setPagerError(null);
    captureScrollAnchor();
    if (moreLoadedLater) {
      // Already loaded but outside the visible window: widen it just enough to show the next rows.
      const nextDeps = laterPool
        .filter((r) => r.dep_min > lastShownDep)
        .map((r) => r.dep_min)
        .sort((a, b) => a - b);
      const revealTo = nextDeps[Math.min(REVEAL_ROWS, nextDeps.length) - 1];
      const nextEnd = Math.max(lastShownDep + 150, nextDeps[0] + 1, Math.min(revealTo + 1, lastShownDep + 360));
      updateSearch({ winStart: baseStart, winSpan: Math.max(baseSpan, nextEnd - baseStart) });
      releaseScrollAnchor();
      return;
    }
    setPagerBusy('later');
    const myNav = navSeqRef.current;
    try {
      let revealTo: number | null = null;
      let loadedTo: number | null = null;
      let exhausted = false;
      // The server returns a capped page of itineraries; fetch further pages until some of them are
      // actually visible (the "Fastest" filter may hide whole pages of slower alternatives).
      for (let page = 0; page < 4; page++) {
        const res = await loadLater();
        if (navSeqRef.current !== myNav) {
          scrollAnchorRef.current = null;
          return;
        }
        if (res.stale) {
          scrollAnchorRef.current = null;
          setPagerError({ dir: 'later', msg: 'The connections were just refreshed. Tap again to load later ones.' });
          return;
        }
        if (res.error) {
          scrollAnchorRef.current = null;
          setPagerError({ dir: 'later', msg: `Couldn't load later connections: ${res.error}` });
          return;
        }
        loadedTo = res.maxDepMin ?? loadedTo;
        const pool = fastestOnly
          ? pruneSlowerConnections(res.itineraries, {
              bestTradeoffId: routeData?.best_tradeoff_id,
              deadlineMin: routeData?.deadline_min,
            }).kept
          : res.itineraries;
        const fresh = pool.map((r) => r.dep_min).filter((d) => d > lastShownDep).sort((a, b) => a - b);
        if (fresh.length > 0) {
          revealTo = fresh[Math.min(REVEAL_ROWS, fresh.length) - 1];
          break;
        }
        if (res.exhausted) {
          exhausted = true;
          break;
        }
      }
      if (revealTo != null) {
        // Exactly up to the revealed rows: the rest of the page stays loaded for the next click.
        updateSearch({ winStart: baseStart, winSpan: Math.max(baseSpan, revealTo + 1 - baseStart) });
        releaseScrollAnchor();
      } else if (!exhausted) {
        setPagerError({
          dir: 'later',
          msg: `No faster connections up to ${fmtShortTime(loadedTo ?? lastShownDep)} yet. Tap again to search further.`,
        });
      }
    } finally {
      setPagerBusy(null);
      releaseScrollAnchor();
    }
  };

  const goToDay = (iso: string, anchor?: { winStart: number; winSpan: number }) => {
    navSeqRef.current += 1;
    scrollAnchorRef.current = null;
    prependedEarlierRef.current = { key: '', ids: [] };
    frozenOrderRef.current = { key: '', ids: [] };
    setPagerError(null);
    updateSearch({
      date: iso,
      time: undefined,
      timeMode: 'dep',
      winStart: anchor?.winStart,
      winSpan: anchor?.winSpan,
    });
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const isDefaultNowView =
    isToday &&
    !search.time &&
    (search.timeMode || 'dep') === 'dep' &&
    search.winStart == null &&
    search.winSpan == null;

  const handleJumpToNow = (e: React.MouseEvent<HTMLButtonElement>) => {
    e.currentTarget.blur();
    if (busy || isDefaultNowView) return;
    navSeqRef.current += 1;
    scrollAnchorRef.current = null;
    prependedEarlierRef.current = { key: '', ids: [] };
    frozenOrderRef.current = { key: '', ids: [] };
    setPagerError(null);
    updateSearch({
      date: undefined,
      time: undefined,
      timeMode: undefined,
      winStart: undefined,
      winSpan: undefined,
    });
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  // Remember what is on screen so it can never be dropped later (see pinnedRef above).
  useLayoutEffect(() => {
    for (const r of ordered) pinnedRef.current.ids.add(r.id);
  });

  // Scroll anchoring: while pages are merged in (rows can land above the viewport, e.g. earlier
  // departures or chronologically interleaved rows), keep the anchor row at its on-screen offset.
  useLayoutEffect(() => {
    const anchor = scrollAnchorRef.current;
    if (!anchor) return;
    const el = document.querySelector<HTMLElement>(`[data-dep-id="${CSS.escape(anchor.depId)}"]`);
    if (!el) return;
    const delta = el.getBoundingClientRect().top - anchor.prevTop;
    if (Math.abs(delta) > 0.5) {
      suppressScrollChrome(250);
      window.scrollBy({ top: delta, behavior: 'instant' as ScrollBehavior });
    }
  });

  const captureScrollAnchor = () => {
    const rows = Array.from(document.querySelectorAll<HTMLElement>('.u-rowbtn'));
    const el = rows.find((row) => row.getBoundingClientRect().bottom > 56) || rows[0];
    const depId = el?.getAttribute('data-dep-id');
    scrollAnchorRef.current = el && depId ? { depId, prevTop: el.getBoundingClientRect().top } : null;
  };
  const releaseScrollAnchor = () => {
    const held = scrollAnchorRef.current;
    window.setTimeout(() => {
      if (scrollAnchorRef.current === held) scrollAnchorRef.current = null;
    }, 700);
  };

  const rangeLabel = computeTimeRangeLabel(ordered, baseStart);
  const hasAnyLiveVisible = ordered.some((r) =>
    (r.legs || []).some(
      (lg) =>
        lg.live_delay_min != null ||
        lg.live_dep_delay_min != null ||
        lg.live_arr_delay_min != null ||
        lg.live_upstream_delay_min != null ||
        lg.live_canceled
    )
  );
  const isFutureNoLiveRt =
    isDataFutureDate &&
    (routeData?.live?.matched_trips || 0) === 0 &&
    (!routeData?.live?.last_refresh_source || routeData.live.last_refresh_source === 'none');
  const hasAnyForecastVisible = ordered.some(
    (r) =>
      r.metrics?.has_forecast === true ||
      r.metrics?.expected_duration_min != null ||
      r.forecast_status === 'full'
  );
  const beyondHorizonRows = ordered.filter((r) => r.forecast_status === 'beyond_horizon');
  const partialRows = ordered.filter((r) => r.forecast_status === 'partial');
  const minOpensIn = beyondHorizonRows.reduce<number | null>(
    (acc, r) =>
      r.forecast_opens_in_min != null && (acc == null || r.forecast_opens_in_min < acc)
        ? r.forecast_opens_in_min
        : acc,
    null
  );
  const maxOpensIn = beyondHorizonRows.reduce<number | null>(
    (acc, r) =>
      r.forecast_opens_in_min != null && (acc == null || r.forecast_opens_in_min > acc)
        ? r.forecast_opens_in_min
        : acc,
    null
  );
  const horizonNotice = horizonNoticeText({
    orderedCount: ordered.length,
    beyondHorizonCount: beyondHorizonRows.length,
    partialCount: partialRows.length,
    minOpensInMin: minOpensIn,
    maxOpensInMin: maxOpensIn,
  });
  const maxLoadedDate = (health?.loaded_service_dates ?? [])
    .map((d) => d.trim())
    .filter(Boolean)
    .reduce<string>((acc, d) => (d > acc ? d : acc), '');
  const horizonEndISO = health?.service_date_max?.trim() || maxLoadedDate || addDaysISO(todayISO, 2);
  const isLikelyBeyondTimetable = allItins.length === 0 && !loading && !error && activeDataDate > horizonEndISO;

  return (
    <>
      <h1 className="sr-only">Resilient Rail Trip Planner</h1>
      <SearchBar
        search={search}
        compact={compact}
        hasResults={Boolean(routeData && allItins.length > 0)}
        onUpdateSearch={updateSearch}
        onOptionsOpenChange={setOptionsOpen}
      />

      {hubWalkEntries.length > 0 && !optionsOpen && (
        <div className="custom-walk-bar" role="status" aria-label="Active custom hub walk overrides">
          <span className="custom-walk-text">
            Custom walk{hubWalkEntries.length === 1 ? '' : 's'}:{' '}
            <strong>
              {hubWalkEntries.map(([, item]) => `${item.label} ${item.walkMin}m`).join(' · ')}
            </strong>
          </span>
          <button type="button" className="btn btn-outlined btn-sm" onClick={() => clearAllHubWalks()}>
            Reset
          </button>
        </div>
      )}

      <div className="live-region-alert" role="alert" aria-live="assertive">
        {error && (
          <div id="status-banner" className="status-banner status-banner-bad">
            {error}
          </div>
        )}
      </div>

      {dlState.kind === 'no_forecast' && routeData?.deadline_min != null && (
        <div id="status-banner" className="status-banner">
          Forecast unavailable for this window — showing scheduled arrivals relative to{' '}
          {fmtTime(routeData.deadline_min)}.
        </div>
      )}

      {dlImpossible && routeData?.deadline_min != null && (
        <div id="status-banner" className="status-banner">
          No departure can reliably arrive at {routeData.dest_name} by {fmtTime(routeData.deadline_min)} — showing
          fastest &amp; safest departures overall.
        </div>
      )}

      {search.chart && routeData && (
        <ResilienceChart data={routeData} compact={compact} onSelectDep={openConnection} />
      )}

      <section className={`card unified-card ${loading ? 'is-loading' : ''} ${isStaleCorridor ? 'is-stale-corridor' : ''}`} aria-busy={loading}>
        {loading && <div className="loading-bar" aria-hidden="true" />}
        {(dayRolloverPending || hasDeferredLiveUpdate || rankingsPendingResort) && (
          <div className="live-update-pill-bar">
            {dayRolloverPending && (
              <button
                type="button"
                className="live-update-pill"
                disabled={busy}
                onClick={(e) => {
                  if (busy) return;
                  dismissDayRollover();
                  handleJumpToNow(e);
                }}
              >
                New day started · Jump to now
              </button>
            )}
            {hasDeferredLiveUpdate && (
              <button
                type="button"
                className="live-update-pill"
                onClick={() => applyDeferredLiveUpdate()}
              >
                Live update available · Apply
              </button>
            )}
            {rankingsPendingResort && (
              <button
                type="button"
                className="live-update-pill"
                onClick={() => {
                  prependedEarlierRef.current = { key: freezeKey, ids: [] };
                  frozenOrderRef.current = { key: freezeKey, ids: freshIds };
                  setSortTick((n) => n + 1);
                }}
              >
                Rankings updated · Re-sort
              </button>
            )}
          </div>
        )}

        <div className="list-toolbar">
          <div className="list-summary">
            <span id="table-count" className="list-meta-line" aria-live="polite" aria-atomic="true">
              {loading && (!ordered.length || isStaleCorridor) ? (
                'Searching…'
              ) : loading ? (
                <>
                  <strong>Searching…</strong> · {rangeLabel}
                </>
              ) : fastestOnly && (hiddenInWin > 0 || condensedAltCount > 0) ? (
                <>
                  <strong>{condensedGroups.length} fastest</strong> (
                  {condensedAltCount > 0
                    ? `+${condensedAltCount} alt${condensedAltCount === 1 ? '' : 's'}${
                        hiddenInWin > 0 ? `, ${hiddenInWin} slower hidden` : ''
                      }`
                    : `${hiddenInWin} slower hidden`}
                  ) · {rangeLabel}
                </>
              ) : (
                <>
                  <strong>
                    {condensedGroups.length} {condensedGroups.length === 1 ? 'connection' : 'connections'}
                  </strong>{' '}
                  · {rangeLabel}
                </>
              )}
            </span>
          </div>

          <div className="list-actions">
            <button
              id="filter-fastest-btn"
              type="button"
              className="win-btn md-filter-chip"
              aria-pressed={fastestOnly}
              onClick={() => updateSearch({ fastest: fastestOnly ? false : undefined })}
            >
              {fastestOnly && <IconCheck size={16} />}
              <span>{fastestFilterLabel(fastestOnly, hiddenInWin, isTruncated)}</span>
            </button>
            <button
              id="chart-toggle-btn"
              type="button"
              className="win-btn md-filter-chip"
              aria-pressed={Boolean(search.chart)}
              onClick={() => updateSearch({ chart: search.chart ? undefined : true })}
            >
              {search.chart ? <IconCheck size={16} /> : <IconShowChart size={16} />}
              <span>24h chart</span>
            </button>
            <button
              id="sort-mode-btn"
              type="button"
              className="win-btn md-assist-chip"
              onClick={() => updateSearch({ sort: sortMode === 'time' ? 'best' : 'time' })}
            >
              <IconSwapVert size={16} />
              <span>{sortMode === 'time' ? 'Sort: Time' : 'Sort: Best'}</span>
            </button>
          </div>
        </div>

        {routeData?.forecast_warming && !loading && (
          <div className="horizon-note" role="note" data-forecast-warming="true">
            <span>{FORECAST_WARMING_BANNER}</span>
          </div>
        )}

        {isTruncated && !loading && (
          <div className="horizon-note" role="note">
            <span>
              {truncationBannerText(
                ordered.length,
                allItins.length,
                routeData?.total_candidates ?? allItins.length
              )}
              <strong>Later</strong>.
            </span>
          </div>
        )}

        {horizonNotice && !loading && (
          <div className="horizon-note" role="note">
            <span>{horizonNotice}</span>
          </div>
        )}

        {showOutOfWindowNudge && globalBest && (
          <div className="out-of-win-nudge">
            <span className="out-of-win-text">
              <IconSparkle size={15} />
              <span>
                <strong>Stronger trade-off at {fmtTime(globalBest.dep_min)}</strong> —{' '}
                {fmtDur(globalBest.metrics?.expected_duration_min ?? itinEffDur(globalBest))} exp.,{' '}
                {globalBest.transfers === 0
                  ? 'Direct'
                  : globalBest.metrics?.prob_no_missed_transfer != null
                  ? `${pct(globalBest.metrics.prob_no_missed_transfer)} on plan`
                  : forecastLabel(globalBest).short}
              </span>
            </span>
            <button type="button" className="btn btn-tonal btn-sm" onClick={() => openConnection(globalBest.id)}>
              View
            </button>
          </div>
        )}

        {(canEarlier || ordered.length > 0) && (
          <div className="pager-top-row">
            {canEarlier && (
              <button
                type="button"
                id="earlier-btn"
                className="pager-btn pager-btn-earlier"
                onClick={handleEarlier}
                disabled={busy}
                aria-busy={pagerBusy === 'earlier'}
              >
                <IconExpandLess size={18} />
                <span>{pagerBusy === 'earlier' ? 'Loading earlier connections…' : 'Earlier connections'}</span>
              </button>
            )}
            <button
              type="button"
              id="now-btn"
              className="pager-btn pager-btn-now"
              aria-label={
                isDefaultNowView
                  ? 'Already showing departures leaving now'
                  : 'Jump to departures leaving now'
              }
              title={
                isDefaultNowView
                  ? 'Already showing departures leaving now'
                  : 'Jump to departures leaving now'
              }
              onClick={handleJumpToNow}
              disabled={busy || isDefaultNowView}
            >
              <IconSchedule size={16} />
              <span>Now</span>
            </button>
          </div>
        )}
        {showEarlierEnd && (
          <div id="earlier-end" className="pager-note">
            <span>No earlier connections on {dayLabel}.</span>
            {canPrevDay && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => goToDay(prevDayISO, { winStart: 1200, winSpan: 240 })}
              >
                Show late connections on {fmtDayLabel(prevDayISO)}
              </button>
            )}
          </div>
        )}
        {pagerError?.dir === 'earlier' && (
          <div role="alert" className="pager-error">
            {pagerError.msg}
          </div>
        )}

        {!compact && ordered.length > 0 && !anyMiniCascade && (
          <div id="timeline-axis" className="unified-axis">
            <span className="axis-pad">
              {isFutureNoLiveRt
                ? hasAnyForecastVisible
                  ? 'Schedule & Our Est'
                  : 'Schedule'
                : isDataFutureDate && !hasAnyLiveVisible
                ? 'Schedule'
                : 'DB live & Our Est'}
            </span>
            <svg viewBox={`0 0 ${vbW} 20`} aria-hidden="true">
              {durTicks.map((d) => (
                <text
                  key={d}
                  x={relX(d).toFixed(1)}
                  y="14"
                  textAnchor={d === 0 ? 'start' : 'middle'}
                  fontSize="11.5"
                  fill="var(--muted)"
                >
                  {d === 0 ? '0h' : d % 60 === 0 ? `${d / 60}h` : fmtDur(d)}
                </text>
              ))}
            </svg>
          </div>
        )}

        <div id="unified-list" className="unified-list">
          {!loading && !error && ordered.length === 0 && (
            <div className="empty-state">
              <p className="muted">
                {isLikelyBeyondTimetable
                  ? `No timetable is loaded for ${dayLabel} yet — schedules currently run through ${fmtDayLabel(horizonEndISO)}.`
                  : search.timeMode !== 'arr' && isToday && !search.time
                  ? `No remaining departures after ${fmtShortTime(baseStart)} today.`
                  : 'No departures match this time window.'}
              </p>
              <div className="empty-state-actions">
                {isLikelyBeyondTimetable && (
                  <button type="button" className="btn btn-tonal btn-sm" onClick={() => goToDay(horizonEndISO)}>
                    Back to {fmtDayLabel(horizonEndISO)}
                  </button>
                )}
                {!isLikelyBeyondTimetable && canEarlier && (
                  <button type="button" className="btn btn-secondary btn-sm" onClick={handleEarlier}>
                    Load earlier departures
                  </button>
                )}
              </div>
            </div>
          )}

          {condensedGroups.map((group, rowIdx) => {
            const r = group.primary;
            const isCanceled = isItineraryCanceled(r);
            const isPast = isPastRow(r);
            const isInProgress = isInProgressRow(r);
            const afterDeadline = isPastDeadline(r);
            const showDeadlineDivider =
              dlCutoffMin != null &&
              afterDeadline &&
              (rowIdx === 0 || !isPastDeadline(condensedGroups[rowIdx - 1].primary));
            const isGlobalBest = !isCanceled && !isPast && !isInProgress && !afterDeadline && r.id === routeData?.best_tradeoff_id;
            const isWinBest = !isCanceled && !isPast && !isInProgress && !afterDeadline && !isGlobalBest && wActive && r.id === bestInWinId;
            const prunedInfo = hiddenBy.get(r.id);
            const prunedWitnessLabel = prunedInfo
              ? `Hidden by default: ${fmtTime(prunedInfo.witness.dep_min)} → ${fmtTime(
                  prunedInfo.witness.scheduled_arr_min
                )} (${pct(
                  prunedInfo.witness.transfers === 0 ? 1 : prunedInfo.witness.metrics.prob_no_missed_transfer
                )} on plan)`
              : null;
            return (
              <ItineraryRow
                key={r.id}
                r={r}
                alternatives={group.alternatives}
                dataKey={dataKey}
                bestTradeoffId={routeData?.best_tradeoff_id ?? null}
                bestInWinId={wActive ? bestInWinId : null}
                loading={loading}
                isPast={isPast}
                isInProgress={isInProgress}
                afterDeadline={afterDeadline}
                showDeadlineDivider={showDeadlineDivider}
                dlCutoffMin={dlCutoffMin}
                isGlobalBest={isGlobalBest}
                isWinBest={isWinBest}
                prunedReason={prunedInfo ? prunedInfo.reason : null}
                prunedWitnessLabel={prunedWitnessLabel}
                fastestOnly={fastestOnly}
                showDelayShadows={search.shadows ?? false}
                vbW={vbW}
                plotW={plotW}
                endCap={endCap}
                maxRelSpan={maxRelSpan}
                compact={compact}
                simOverrides={simOverrides}
                onOpen={openConnection}
              />
            );
          })}
        </div>

        {pagerError?.dir === 'later' && (
          <div role="alert" className="pager-error">
            {pagerError.msg}
          </div>
        )}
        {showLaterBtn && (
          <button type="button" id="later-btn" className="pager-btn" onClick={handleLater} disabled={busy} aria-busy={pagerBusy === 'later'}>
            <IconExpandMore size={18} />
            <span>{pagerBusy === 'later' ? 'Loading later connections…' : 'Later connections'}</span>
          </button>
        )}
        {showLaterEnd && (
          <div id="later-end" className="pager-note">
            <span>No later connections on {dayLabel}.</span>
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => goToDay(nextDayISO)}>
              Show first connections on {fmtDayLabel(nextDayISO)}
            </button>
          </div>
        )}
      </section>

      <Outlet />
    </>
  );
}

function parseHHMMSafe(s?: string): number | null {
  if (!s) return null;
  const m = /^(\d{1,2}):(\d{2})$/.exec(s.trim());
  if (!m) return null;
  const hh = Number(m[1]);
  const mm = Number(m[2]);
  if (hh < 0 || hh > 23 || mm < 0 || mm > 59) return null;
  return hh * 60 + mm;
}
