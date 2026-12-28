import { Link, Outlet, getRouteApi, useCanGoBack, useMatchRoute, useNavigate, useRouter } from '@tanstack/react-router';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CascadeSection } from '../components/CascadeSection';
import {
  IconArrowBack,
  IconBoarding,
  IconBolt,
  IconCheck,
  IconChevronRight,
  IconClose,
  IconEdit,
  IconExpandLess,
  IconExpandMore,
  IconSparkle,
  IconTrendingUp,
  IconWalk,
  IconWarning,
} from '../components/Icons';
import { LedgerTimeCells } from '../components/LedgerStopCells';
import { UnifiedHistograms } from '../components/UnifiedHistograms';
import { useLiveSync, useNowMs } from '../context/LiveSyncContext';
import { useRouteData } from '../context/RouteDataContext';
import { forecastLabel, legNoLiveText } from '../forecast';
import { rtFlashClass, useLiveFlashMap } from '../rtFlash';
import { sharedTripCache, type TripCacheEntry } from '../tripCache';
import { sliceTripStopsBySegment, tripCacheKey } from '../tripStops';
import type { LegInfo, ResilientItinerary } from '../types';
import {
  applyOptimisticSimCancel,
  berlinCurrentMin,
  boardingTierLabel,
  buildCascadeScenarios,
  canceledTimeFlags,
  classifyTransitProduct,
  connectionOkColor,
  customWalkInfeasibleSummary,
  deadlineBannerState,
  detailDroppedItineraryState,
  detailVerdict,
  displayLegEstArrDelay,
  effectiveLegBoardingSuggestion,
  fmtDelta,
  fmtDur,
  fmtFeedFreshness,
  fmtTime,
  fmtTransferSpan,
  formatBoardingBucket,
  formatBoardingCloser,
  formatBoardingLabel,
  formatTrainLabel,
  isItineraryInProgress,
  isItineraryPast,
  isTightTransfer,
  isTransferWalkPending,
  itinEstArrMin,
  itinEstDepMin,
  itinPlanDur,
  ledgerColumnLabels,
  legDbArrDelay,
  legDbDepDelay,
  legEstDepDelay,
  legPortionWarningText,
  legTrackChanged,
  okToneClass,
  pct,
  pct1,
  productColors,
  shortHubName,
  shouldResetHubWalkOnStep,
  shouldShowBoardingBadgeOnLeg,
  shouldShowGuidedCatchHint,
  simulatedLegDelayMin,
  simulatedTransferGapMin,
  targetProb,
  todayLocalISO,
  transferRiskAssessment,
  useCompactView,
} from '../utils';

const routeApi = getRouteApi('/_planner/connection/$depId');

export function ConnectionDetailRoute() {
  const { depId } = routeApi.useParams();
  const search = routeApi.useSearch();
  const router = useRouter();
  const canGoBack = useCanGoBack();
  const navigate = useNavigate();
  const matchRoute = useMatchRoute();
  const isTripView = Boolean(matchRoute({ to: '/connection/$depId/trip/$tripId', fuzzy: true }));
  const {
    routeData,
    loading,
    isRevalidating,
    hasDeferredLiveUpdate,
    applyDeferredLiveUpdate,
    setDeferLiveUpdates,
    live,
    hubWalks,
    showBoardingTips,
    simOverrides,
    injectDisruption,
    clearSim,
    setHubWalk,
    resetHubWalk,
    clearAllHubWalks,
  } = useRouteData();
  const { worldMeta, berlinDate, announce, subscribeWorld } = useLiveSync();
  const nowMs = useNowMs();
  const compact = useCompactView(720);
  const tripDate = search.date || berlinDate;
  const dialogRef = useRef<HTMLDialogElement>(null);
  const modalBodyRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(
    typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null
  );
  const restoreRafRef = useRef<number | null>(null);
  const wasTripViewRef = useRef(false);

  const lastItinRef = useRef<{ key: string; it: ResilientItinerary } | null>(null);
  const itinKey = JSON.stringify([depId, search.from || '', search.to || '', tripDate]);
  const hasCustomWalks = Object.keys(hubWalks).length > 0;

  const foundIt = useMemo(
    () => (routeData?.itineraries || []).find((x) => x.id === depId) || null,
    [routeData, depId]
  );
  if (foundIt) {
    lastItinRef.current = { key: itinKey, it: foundIt };
  }
  const rawIt =
    foundIt || (lastItinRef.current?.key === itinKey ? lastItinRef.current.it : null);
  const hasSimCancel = Boolean(
    rawIt?.legs.some((lg) => simOverrides[lg.trip_id]?.canceled)
  );
  const hasSimDelayOnIt = Boolean(
    rawIt?.legs.some((lg) => {
      const ov = simOverrides[lg.trip_id];
      return Boolean(ov && !ov.canceled && ov.delayMin !== 0);
    })
  );
  const droppedState = detailDroppedItineraryState({
    foundIt: Boolean(foundIt),
    loading,
    hasSameKeyCache: lastItinRef.current?.key === itinKey,
    hasCustomWalks,
    hasSimCancel,
    hasSimDelay: hasSimDelayOnIt,
  });
  const isSimDelayDropped = droppedState === 'sim_delay_dropped';
  const isInfeasibleCustomWalk = droppedState === 'infeasible_custom_walk';
  const isDepartedFromLive = droppedState === 'departed_from_live';
  const isMetricsStale = isInfeasibleCustomWalk || isSimDelayDropped;
  const it = useMemo(
    () => (rawIt ? applyOptimisticSimCancel(rawIt, simOverrides) : null),
    [rawIt, simOverrides]
  );
  const infeasibleWalkDetail =
    it && isInfeasibleCustomWalk ? customWalkInfeasibleSummary(it, hubWalks) : '';
  const isFutureDate = tripDate > berlinDate;
  const { hasRealLiveLeg, hasSimulatedLeg } = useMemo(() => {
    const legs = it?.legs || [];
    const simIds = live?.simulated_trip_ids || [];
    let real = false;
    let sim = false;
    for (const lg of legs) {
      const isSim = Boolean(simOverrides[lg.trip_id] || simIds.includes(lg.trip_id));
      if (isSim) {
        sim = true;
      } else if (
        lg.live_delay_min != null ||
        lg.live_dep_delay_min != null ||
        lg.live_arr_delay_min != null ||
        lg.live_upstream_delay_min != null ||
        lg.live_canceled
      ) {
        real = true;
      }
    }
    return { hasRealLiveLeg: real, hasSimulatedLeg: sim };
  }, [it, simOverrides, live?.simulated_trip_ids]);
  const freshnessLabel =
    !hasRealLiveLeg && (isFutureDate || hasSimulatedLeg) ? null : fmtFeedFreshness(live?.feed_timestamp, nowMs);

  const [selectedTransferIdx, setSelectedTransferIdx] = useState(0);
  const [selectedCaseId, setSelectedCaseId] = useState('A');
  const [selectedHistOutcome, setSelectedHistOutcome] = useState(0);
  const [showRare, setShowRare] = useState(false);
  const [simOpen, setSimOpen] = useState(false);
  const [simLegIdx, setSimLegIdx] = useState(0);
  const [histTab, setHistTab] = useState<'arrival' | 'transfer'>('arrival');
  const [editingWalkIdx, setEditingWalkIdx] = useState<number | null>(null);
  const [expandedInlineLegs, setExpandedInlineLegs] = useState<Record<number, boolean>>({});
  const [tripCacheTick, setTripCacheTick] = useState(0);

  // Defer background live updates while the user is actively editing What-if or walk times.
  useEffect(() => {
    setDeferLiveUpdates('detail-edit', simOpen || editingWalkIdx != null);
    return () => setDeferLiveUpdates('detail-edit', false);
  }, [simOpen, editingWalkIdx, setDeferLiveUpdates]);

  // Announce critical live changes in the open detail view (new cancel or platform swap).
  const prevCriticalRef = useRef<{ key: string; canceled: boolean; tracks: string } | null>(null);
  useEffect(() => {
    if (!it) return;
    const key = `${it.id}|${tripDate}`;
    const tracks = it.legs
      .map((lg) => `${lg.dep_track || ''}:${lg.dep_track_changed ? 1 : 0}/${lg.arr_track || ''}:${lg.arr_track_changed ? 1 : 0}`)
      .join('|');
    const canceled = Boolean(it.is_canceled || it.legs.some((l) => l.live_canceled));
    const prev = prevCriticalRef.current;
    if (prev && prev.key === key) {
      if (!prev.canceled && canceled) {
        announce('Update: a train in this connection was canceled.');
      } else if (prev.tracks !== tracks) {
        const swapped = it.legs.some((l) => l.dep_track_changed || l.arr_track_changed);
        if (swapped) announce('Update: platform changed on this connection.');
      }
    }
    prevCriticalRef.current = { key, canceled, tracks };
  }, [it, tripDate, announce]);

  // Subscribe to sharedTripCache entries only for currently expanded inline legs.
  const renderedInlineEntriesRef = useRef<Map<string, TripCacheEntry | undefined>>(new Map());
  useEffect(() => {
    if (!it) return;
    const unsubs: Array<() => void> = [];
    let missedUpdate = false;
    it.legs.forEach((lg, li) => {
      if (!expandedInlineLegs[li]) return;
      const key = tripCacheKey(lg.trip_id, tripDate);
      unsubs.push(sharedTripCache.subscribe(key, () => setTripCacheTick((n) => n + 1)));
      if (sharedTripCache.get(lg.trip_id, tripDate) !== renderedInlineEntriesRef.current.get(key)) {
        missedUpdate = true;
      }
    });
    if (missedUpdate) setTripCacheTick((n) => n + 1);
    return () => {
      for (const u of unsubs) u();
    };
  }, [it, expandedInlineLegs, tripDate]);

  const fetchInlineStops = useCallback(
    (lg: LegInfo, force = false) => {
      const curOv = isFutureDate ? null : (worldMeta?.overlay_gen ?? null);
      void sharedTripCache.fetchTrip(lg.trip_id, tripDate, force, curOv);
    },
    [tripDate, isFutureDate, worldMeta?.overlay_gen]
  );

  const getInlineEntry = useCallback(
    (lg: LegInfo): TripCacheEntry | undefined => sharedTripCache.get(lg.trip_id, tripDate),
    [tripDate]
  );

  const toggleInlineStops = useCallback(
    (li: number, lg: LegInfo) => {
      const nextOpen = !expandedInlineLegs[li];
      setExpandedInlineLegs((prev) => ({ ...prev, [li]: !prev[li] }));
      if (nextOpen) {
        const entry = sharedTripCache.get(lg.trip_id, tripDate);
        const curOv = !isFutureDate ? (worldMeta?.overlay_gen ?? null) : null;
        const isStaleOverlay =
          entry?.data &&
          !entry.isRevalidating &&
          curOv != null &&
          Math.max(entry.checkedOverlayGen ?? -1, entry.data.generations?.overlay ?? -1) < curOv;
        if (!entry || (!entry.isRevalidating && !entry.data && !entry.error) || isStaleOverlay) {
          void sharedTripCache.fetchTrip(lg.trip_id, tripDate, false, curOv);
        }
      }
    },
    [expandedInlineLegs, tripDate, isFutureDate, worldMeta?.overlay_gen]
  );

  // Revalidate open inline stops when SSE reports relevant semantic changes or tab becomes visible.
  const dirtyWhileHiddenRef = useRef(false);
  useEffect(() => {
    const revalidateOpen = (overlayGen?: number | null) => {
      if (!it) return;
      const keys: string[] = [];
      it.legs.forEach((lg, li) => {
        if (expandedInlineLegs[li]) keys.push(tripCacheKey(lg.trip_id, tripDate));
      });
      if (keys.length > 0) sharedTripCache.revalidateKeys(keys, overlayGen);
    };
    const unsub = subscribeWorld((meta) => {
      if (!it) return;
      const needsRefetch =
        meta.bootChanged ||
        meta.ttChanged ||
        meta.forecastChanged ||
        (meta.overlayChanged && !isFutureDate);
      if (!needsRefetch) return;
      if (typeof document !== 'undefined' && document.visibilityState !== 'visible') {
        dirtyWhileHiddenRef.current = true;
        return;
      }
      dirtyWhileHiddenRef.current = false;
      revalidateOpen(isFutureDate ? null : meta.snap.overlay_gen);
    });
    const onVis = () => {
      if (document.visibilityState !== 'visible' || !it) return;
      const curOv = isFutureDate ? null : (worldMeta?.overlay_gen ?? null);
      if (dirtyWhileHiddenRef.current) {
        dirtyWhileHiddenRef.current = false;
        revalidateOpen(curOv);
        return;
      }
      if (curOv == null) return;
      const staleKeys: string[] = [];
      it.legs.forEach((lg, li) => {
        if (!expandedInlineLegs[li]) return;
        const entry = sharedTripCache.get(lg.trip_id, tripDate);
        const seenOv = entry
          ? Math.max(entry.checkedOverlayGen ?? -1, entry.data?.generations?.overlay ?? -1)
          : -1;
        if (!entry || (!entry.isRevalidating && seenOv < curOv)) {
          staleKeys.push(tripCacheKey(lg.trip_id, tripDate));
        }
      });
      if (staleKeys.length > 0) sharedTripCache.revalidateKeys(staleKeys, curOv);
    };
    document.addEventListener('visibilitychange', onVis);
    return () => {
      unsub();
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [subscribeWorld, it, expandedInlineLegs, tripDate, isFutureDate, worldMeta?.overlay_gen]);

  // Reset selections and pick riskiest transfer ONLY when depId or tripDate changes.
  const transferInitForRef = useRef<string>('');
  useEffect(() => {
    setSelectedCaseId('A');
    setSelectedHistOutcome(0);
    setShowRare(false);
    setSimLegIdx(0);
    setHistTab('arrival');
    setEditingWalkIdx(null);
    setExpandedInlineLegs({});
    transferInitForRef.current = '';
    setSelectedTransferIdx(0);
  }, [depId, tripDate]);

  useEffect(() => {
    const initKey = `${depId}|${tripDate}`;
    if (!it?.transfer_nodes?.length || transferInitForRef.current === initKey) return;
    transferInitForRef.current = initKey;
    let worstIdx = 0;
    let worstProb = 2;
    it.transfer_nodes.forEach((tn, idx) => {
      if (tn.catch_prob != null && tn.catch_prob < worstProb) {
        worstProb = tn.catch_prob;
        worstIdx = idx;
      }
    });
    setSelectedTransferIdx(worstIdx);
  }, [depId, tripDate, it]);

  const handleClose = useCallback(() => {
    if (canGoBack) {
      router.history.back();
    } else {
      navigate({ to: '/', search: () => search, resetScroll: false });
    }
  }, [canGoBack, router, navigate, search]);

  const handleCloseToPlanner = useCallback(() => {
    navigate({ to: '/', search: () => search, resetScroll: false });
  }, [navigate, search]);

  const handleViewAlternatives = useCallback(() => {
    navigate({ to: '/', search: () => ({ ...search, sim: undefined }), resetScroll: false });
  }, [navigate, search]);

  useEffect(() => {
    if (restoreRafRef.current != null) {
      cancelAnimationFrame(restoreRafRef.current);
      restoreRafRef.current = null;
    }
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (!dlg.open) {
      try {
        dlg.showModal();
      } catch {
        // Ignore if already open
      }
    }
    if (!dlg.contains(document.activeElement)) {
      const titleEl = dlg.querySelector<HTMLElement>('#detail-modal-title');
      if (titleEl) {
        titleEl.focus({ preventScroll: true });
      } else {
        const target = Array.from(
          dlg.querySelectorAll<HTMLElement>('button:not([disabled]), [href], input, select, [tabindex="0"]')
        ).find((el) => el.offsetParent !== null);
        target?.focus();
      }
    }
    return () => {
      if (dlg.open) dlg.close();
      const prev = previousFocusRef.current;
      if (prev && prev.isConnected) {
        restoreRafRef.current = requestAnimationFrame(() => {
          restoreRafRef.current = null;
          if (!dialogRef.current?.open && prev.isConnected) prev.focus();
        });
      }
    };
  }, []);

  useEffect(() => {
    if (wasTripViewRef.current && !isTripView) {
      const dlg = dialogRef.current;
      if (dlg && !dlg.contains(document.activeElement)) {
        const target = Array.from(
          dlg.querySelectorAll<HTMLElement>(
            '.itin-link-btn, .itin-stops-cue, .itin-inline-cta, .itin-transfer-row, #detail-modal-back, #detail-modal-close'
          )
        ).find((el) => el.offsetParent !== null);
        target?.focus();
      }
    }
    wasTripViewRef.current = isTripView;
  }, [isTripView]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !isTripView) {
        e.preventDefault();
        handleClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [handleClose, isTripView]);

  const scenarios = useMemo(() => {
    if (!it) return [];
    const srv = it.cascade_scenarios;
    const hasClientOnlyFallbackFlags =
      (it.transfer_nodes || []).some((tn) =>
        (tn.fallbacks || []).some((fb) => fb.is_recovery_fallback || fb.is_crowded_fallback)
      );
    if (srv && srv.length > 0 && !hasClientOnlyFallbackFlags && srv.every((s) => s.impact !== undefined)) {
      return srv.map((s) => ({
        id: s.id,
        title: s.title,
        sub: s.sub,
        probVal: s.prob_val,
        prob: s.prob,
        arrMin: s.arr_min,
        expArrMin: s.exp_arr_min,
        totalDurMin: s.total_dur_min,
        delta: s.delta,
        isRare: s.is_rare,
        impact: s.impact ?? '',
        branchMin: s.branch_min,
        keepPrefix: s.keep_prefix,
        segs: s.segs,
        waits: s.waits,
        delayExt: s.delay_ext
          ? {
              a: s.delay_ext.a,
              b: s.delay_ext.b,
              minDelay: s.delay_ext.min_delay,
              missedCuts: s.delay_ext.missed_cuts,
            }
          : undefined,
      }));
    }
    return buildCascadeScenarios(it);
  }, [it]);

  const handleSelectCase = (caseId: string) => {
    setSelectedCaseId(caseId);
    if (caseId === 'A') {
      setSelectedHistOutcome(0);
    } else {
      const m = /^T(\d+)F(\d+)$/.exec(caseId);
      if (m) {
        setSelectedTransferIdx(Number(m[1]));
        setSelectedHistOutcome(Number(m[2]) + 1);
      }
    }
  };

  const handleSelectPeak = (peakIdx: number) => {
    if (!it) return;
    const peaks = it.metrics.arrival_peaks || [];
    const pk = peaks[peakIdx];
    if (!pk) return;
    if (pk.is_plan_a) {
      setSelectedHistOutcome(0);
      setSelectedCaseId('A');
      return;
    }
    let bestHi = -1;
    let bestFi = -1;
    let bestScore = Infinity;
    (it.transfer_nodes || []).forEach((n, hi) => {
      (n.fallbacks || []).forEach((fb, fi) => {
        const diff = Math.abs(fb.expected_final_arr_min - pk.arr_min);
        const score = diff + (hi === selectedTransferIdx ? -1 : 0);
        if (score < bestScore) {
          bestScore = score;
          bestHi = hi;
          bestFi = fi;
        }
      });
    });
    if (bestHi >= 0) {
      setSelectedTransferIdx(bestHi);
      setSelectedHistOutcome(bestFi + 1);
      setSelectedCaseId(`T${bestHi}F${bestFi}`);
    }
  };

  const dlMode = routeData?.deadline_min != null;
  const dlStr = dlMode && routeData?.deadline_min != null ? fmtTime(routeData.deadline_min) : '';
  const dlState = deadlineBannerState(routeData?.deadline_min ?? null, routeData?.itineraries || []);
  const dlImpossible = dlState.kind === 'impossible';

  const simCount = Math.max(live?.simulated_trip_ids?.length || 0, Object.keys(simOverrides).length);
  const hasSim = simCount > 0;
  const simLeg = it ? it.legs[Math.min(simLegIdx, Math.max(0, it.legs.length - 1))] : null;

  const okColor = it ? (it.is_canceled ? 'var(--bad)' : it.transfers === 0 ? 'var(--good)' : connectionOkColor(it)) : 'var(--good)';
  const okTone = okToneClass(okColor);
  const fcLabel = forecastLabel(it ?? {});
  const cancelFlags = it ? canceledTimeFlags(it) : { strikeDep: false, strikeArr: false };

  const nowMin = berlinCurrentMin(nowMs);
  const activeDataDate = routeData?.date || tripDate;
  const isDetailPast = it ? isItineraryPast(it, activeDataDate, berlinDate, nowMin) : false;
  const isDetailInProgress = it ? isItineraryInProgress(it, activeDataDate, berlinDate, nowMin) : false;
  const verdict = isMetricsStale
    ? null
    : detailVerdict(it, routeData, dlImpossible, dlStr, {
        isPast: isDetailPast,
        isInProgress: isDetailInProgress,
      });
  const ledgerLabels = ledgerColumnLabels(hasRealLiveLeg, hasSimulatedLeg);

  const detailSimKey = useMemo(() => {
    const entries = Object.entries(simOverrides).sort(([a], [b]) => a.localeCompare(b));
    return entries.map(([id, ov]) => `${id}:${ov.canceled ? 'X' : ov.delayMin}`).join(',');
  }, [simOverrides]);

  const detailFlashValues = useMemo(() => {
    void tripCacheTick;
    const map: Record<string, string> = {};
    if (!it) return map;
    map['hero:canceled'] = it.is_canceled ? '1' : '0';
    map['hero:ok'] = it.is_canceled
      ? 'X'
      : isSimDelayDropped
      ? 'SIMDROP'
      : isInfeasibleCustomWalk
      ? 'INF'
      : it.transfers === 0
      ? 'DIR'
      : it.metrics?.prob_no_missed_transfer != null
      ? pct(it.metrics.prob_no_missed_transfer)
      : fcLabel.short;
    it.legs.forEach((lg, li) => {
      const dbDepD = legDbDepDelay(lg);
      const dbArrD = legDbArrDelay(lg);
      const simDelayMin = simulatedLegDelayMin(lg, simOverrides, live?.simulated_trip_ids);
      const depEstD =
        simDelayMin != null && simDelayMin > 0
          ? Math.max(legEstDepDelay(lg), Math.round(simDelayMin))
          : legEstDepDelay(lg);
      const arrEstD = displayLegEstArrDelay(lg, {
        simDelayMin,
        isSingleDirectNoDb:
          it.transfers === 0 && it.legs.length === 1 && !lg.live_canceled && dbArrD == null,
        heroExpectedArrMin: it.metrics?.expected_arr_min,
      });
      const trackChg = legTrackChanged(lg);
      map[`ep:${li}:canceled`] = lg.live_canceled ? '1' : '0';
      map[`ep:${li}:dep:db`] = `${lg.live_canceled ? 'X' : ''}|${dbDepD == null ? '' : Math.round(dbDepD)}`;
      map[`ep:${li}:dep:est`] = `${lg.live_canceled ? 'X' : ''}|${Math.round(depEstD)}`;
      map[`ep:${li}:dep:track`] = `${lg.dep_track || ''}|${trackChg.dep ? 1 : 0}`;
      map[`ep:${li}:arr:db`] = `${lg.live_canceled ? 'X' : ''}|${dbArrD == null ? '' : Math.round(dbArrD)}`;
      map[`ep:${li}:arr:est`] = `${lg.live_canceled ? 'X' : ''}|${Math.round(arrEstD)}`;
      map[`ep:${li}:arr:track`] = `${lg.arr_track || ''}|${trackChg.arr ? 1 : 0}`;
      if (expandedInlineLegs[li]) {
        const inlineEntry = sharedTripCache.get(lg.trip_id, tripDate);
        if (inlineEntry?.data) {
          const seg = sliceTripStopsBySegment(inlineEntry.data.stops || [], lg.from_id, lg.to_id);
          for (const st of seg.mid) {
            const arrDb = st.live_arr_delay_min !== undefined ? st.live_arr_delay_min : st.live_delay_min;
            const depDb = st.live_dep_delay_min !== undefined ? st.live_dep_delay_min : st.live_delay_min;
            const arrEst = st.expected_arr_delay_min ?? st.expected_delay_min ?? 0;
            const depEst = st.expected_dep_delay_min ?? st.expected_delay_min ?? 0;
            map[`stop:${lg.trip_id}:${st.seq}:arr:db`] = `${st.live_canceled ? 'X' : ''}|${arrDb == null ? '' : Math.round(arrDb)}`;
            map[`stop:${lg.trip_id}:${st.seq}:arr:est`] = `${st.live_canceled ? 'X' : ''}|${Math.round(arrEst)}`;
            map[`stop:${lg.trip_id}:${st.seq}:dep:db`] = `${st.live_canceled ? 'X' : ''}|${depDb == null ? '' : Math.round(depDb)}`;
            map[`stop:${lg.trip_id}:${st.seq}:dep:est`] = `${st.live_canceled ? 'X' : ''}|${Math.round(depEst)}`;
            map[`stop:${lg.trip_id}:${st.seq}:track`] = `${st.track || ''}|${st.track_changed ? 1 : 0}`;
            map[`stop:${lg.trip_id}:${st.seq}:skipped`] = st.live_canceled ? '1' : '0';
          }
        }
      }
    });
    return map;
  }, [it, isSimDelayDropped, isInfeasibleCustomWalk, fcLabel.short, simOverrides, live?.simulated_trip_ids, expandedInlineLegs, tripDate, tripCacheTick]);

  const detailFlashMap = useLiveFlashMap(`${depId}|${tripDate}|${detailSimKey}`, detailFlashValues);

  return (
    <dialog
      ref={dialogRef}
      id="detail-overlay"
      className="detail-dialog"
      role="dialog"
      aria-modal="true"
      aria-labelledby={isTripView ? 'trip-modal-title' : 'detail-modal-title'}
      onCancel={(e) => {
        e.preventDefault();
        if (isTripView) {
          if (canGoBack) {
            router.history.back();
          } else {
            navigate({ to: '/connection/$depId', params: { depId }, search: () => search, resetScroll: false });
          }
        } else {
          handleClose();
        }
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) {
          if (isTripView) handleCloseToPlanner();
          else handleClose();
        }
      }}
    >
      <div className="detail-shell">
        {isTripView ? (
          <Outlet />
        ) : (
          <>
          <header className="detail-modal-head">
            {isRevalidating && <div className="revalidate-hairline" aria-hidden="true" />}
            <button
              id="detail-modal-back"
              type="button"
              className="btn-icon-standard detail-back-btn"
              aria-label="Back to connections"
              onClick={handleClose}
            >
              <IconArrowBack size={20} />
            </button>

            <div className="detail-modal-title-wrap">
              <h3 id="detail-modal-title" tabIndex={-1}>
                {routeData
                  ? `${shortHubName(routeData.origin_name)} → ${shortHubName(routeData.dest_name)}`
                  : 'Connection details'}
              </h3>
            </div>

            <div className="detail-head-actions">
              {it && it.legs.length > 0 && (
                <button
                  type="button"
                  className={`md-assist-chip sim-toggle-btn ${hasSim ? 'is-sim-active' : ''}`}
                  aria-expanded={simOpen}
                  aria-controls="sim-drawer"
                  onClick={() =>
                    setSimOpen((v) => {
                      const next = !v;
                      if (next) modalBodyRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
                      return next;
                    })
                  }
                >
                  <IconBolt size={15} />
                  <span>What-if</span>
                </button>
              )}
              <button
                id="detail-modal-close"
                type="button"
                className="btn-icon-standard detail-close-btn"
                aria-label="Close connection details"
                onClick={handleClose}
              >
                <IconClose size={20} />
              </button>
            </div>
          </header>

          <div ref={modalBodyRef} id="detail-modal-body" className={`detail-modal-body${hasDeferredLiveUpdate ? ' has-live-pill' : ''}`}>
            {/* Collapsible Inline What-If Simulator Drawer (scrolls with body so it never clips hero on 390px) */}
            {(hasSim || (it && simOpen)) && (
              <div id="sim-drawer" className={`sim-drawer ${it && simOpen ? 'is-open' : 'is-banner'}`}>
                {!it || !simOpen ? (
                  <div className="sim-banner-row">
                    <span className="sim-banner-lbl">
                      What-if simulation active ({simCount} {simCount === 1 ? 'train' : 'trains'})
                    </span>
                    <div className="sim-banner-btns">
                      {it && (
                        <button
                          type="button"
                          className="btn btn-tonal btn-sm"
                          onClick={() => {
                            setSimOpen(true);
                            modalBodyRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
                          }}
                        >
                          Edit
                        </button>
                      )}
                      {it && (
                        <button type="button" className="btn btn-danger-outline btn-sm" onClick={() => clearSim()}>
                          Reset
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="sim-drawer-top">
                      <span className="muted">Simulate live delay or cancellation on leg:</span>
                      {it.legs.length > 1 && (
                        <div className="sim-leg-pills">
                          {it.legs.map((lg, li) => (
                            <button
                              key={lg.trip_id + li}
                              type="button"
                              className="win-btn md-filter-chip"
                              aria-pressed={li === simLegIdx}
                              onClick={() => setSimLegIdx(li)}
                            >
                              {li === simLegIdx && <IconCheck size={14} />}
                              <span>{formatTrainLabel(lg.route_short, lg.train_cat)}</span>
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                    {simLeg && (() => {
                      const activeLegSim = simOverrides[simLeg.trip_id];
                      return (
                        <div className="sim-action-row">
                          <button
                            type="button"
                            className="btn btn-tonal sim-action-btn"
                            aria-pressed={Boolean(activeLegSim && !activeLegSim.canceled && activeLegSim.delayMin === 15)}
                            onClick={() => injectDisruption(simLeg.trip_id, 15, false)}
                          >
                            +15m on {formatTrainLabel(simLeg.route_short, simLeg.train_cat)}
                          </button>
                          <button
                            type="button"
                            className="btn btn-tonal sim-action-btn"
                            aria-pressed={Boolean(activeLegSim && !activeLegSim.canceled && activeLegSim.delayMin === 30)}
                            onClick={() => injectDisruption(simLeg.trip_id, 30, false)}
                          >
                            +30m
                          </button>
                          <button
                            type="button"
                            className="btn btn-danger-outline sim-action-btn"
                            aria-pressed={Boolean(activeLegSim?.canceled)}
                            onClick={() => injectDisruption(simLeg.trip_id, 0, true)}
                          >
                            Cancel leg
                          </button>
                          {hasSim && (
                            <button
                              type="button"
                              className="btn btn-outlined sim-action-btn"
                              onClick={() => clearSim()}
                            >
                              Reset
                            </button>
                          )}
                        </div>
                      );
                    })()}
                  </>
                )}
              </div>
            )}
            {!it || !routeData ? (
              <div className="empty-state">
                <p className="muted">
                  {loading
                    ? 'Loading route details…'
                    : hasSim
                    ? Object.values(simOverrides).some((o) => o.canceled)
                      ? 'This connection is canceled under your active what-if simulation.'
                      : 'This connection shifted out of the current window under your active what-if delay simulation.'
                    : Object.keys(hubWalks).length > 0
                    ? 'Departure unavailable for the selected filters or custom walk times.'
                    : 'Departure unavailable for the selected filters.'}
                </p>
                <div className="empty-state-actions">
                  {!loading && hasSim && (
                    <button
                      type="button"
                      className="btn btn-danger-outline btn-sm"
                      onClick={() => clearSim()}
                    >
                      Reset simulation
                    </button>
                  )}
                  {!loading && Object.keys(hubWalks).length > 0 && (
                    <button
                      type="button"
                      className="btn btn-tonal btn-sm"
                      onClick={() => clearAllHubWalks()}
                    >
                      Reset custom walks
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={hasSim ? handleViewAlternatives : handleCloseToPlanner}
                  >
                    {hasSim ? 'View alternatives' : 'Back to connections'}
                  </button>
                </div>
              </div>
            ) : (
              <div className="u-drawer u-drawer-modal" data-drawer={it.id}>
                {/* ZONE 1: Hero Summary Card */}
                <section className="detail-hero" aria-label="Connection summary">
                  {isInfeasibleCustomWalk && (
                    <div className="status-banner status-banner-bad" role="alert" style={{ marginBottom: '0.5rem' }}>
                      <IconWarning size={16} />
                      <span>
                        <strong>Infeasible with custom walk</strong> · {infeasibleWalkDetail}. Lower the walk time or reset to default.
                      </span>
                      <button
                        type="button"
                        className="btn btn-tonal btn-sm"
                        style={{ marginLeft: 'auto', flexShrink: 0 }}
                        onClick={() => clearAllHubWalks()}
                      >
                        Reset custom walks
                      </button>
                    </div>
                  )}
                  {isSimDelayDropped && (
                    <div className="status-banner status-banner-bad" role="alert" style={{ marginBottom: '0.5rem' }}>
                      <IconWarning size={16} />
                      <span>
                        <strong>Missed under what-if delay</strong> · The simulated delay breaks this connection or shifts it out of the current window.
                      </span>
                      <div style={{ display: 'flex', gap: '0.5rem', marginLeft: 'auto', flexShrink: 0 }}>
                        <button
                          type="button"
                          className="btn btn-danger-outline btn-sm"
                          onClick={() => clearSim()}
                        >
                          Reset
                        </button>
                        <button
                          type="button"
                          className="btn btn-tonal btn-sm"
                          onClick={handleViewAlternatives}
                        >
                          View alternatives
                        </button>
                      </div>
                    </div>
                  )}
                  {isDepartedFromLive && (
                    <div className="status-banner" style={{ marginBottom: '0.5rem' }}>
                      <IconWarning size={16} />
                      <span>
                        <strong>No longer in live schedule</strong> · Showing last loaded details.
                      </span>
                      <button
                        type="button"
                        className="btn btn-tonal btn-sm"
                        style={{ marginLeft: 'auto', flexShrink: 0 }}
                        onClick={handleViewAlternatives}
                      >
                        View alternatives
                      </button>
                    </div>
                  )}
                  {it.is_canceled && !isInfeasibleCustomWalk && (() => {
                    const isSimCanceled = it.legs.some((lg) => simOverrides[lg.trip_id]?.canceled);
                    return (
                      <div className={`status-banner status-banner-bad${rtFlashClass(detailFlashMap['hero:canceled'])}`} style={{ marginBottom: '0.5rem' }}>
                        <IconWarning size={16} />
                        <span>
                          <strong>Canceled</strong> ·{' '}
                          {isSimCanceled
                            ? 'Canceled in your what-if simulation.'
                            : it.canceled_reason || 'This connection does not run as scheduled.'}
                        </span>
                        {isSimCanceled && (
                          <button
                            type="button"
                            className="btn btn-tonal btn-sm"
                            style={{ marginLeft: 'auto', flexShrink: 0 }}
                            onClick={handleViewAlternatives}
                          >
                            View alternatives
                          </button>
                        )}
                      </div>
                    );
                  })()}
                  {verdict && (
                    <div className="hero-eyebrow">
                      <span className={`badge ${verdict.cls}`}>
                        {verdict.kind === 'best' ? (
                          <IconSparkle size={12} />
                        ) : verdict.kind === 'warn' ? (
                          <IconWarning size={13} />
                        ) : (
                          <IconCheck size={12} />
                        )}
                        <span>{verdict.text}</span>
                      </span>
                      {!isMetricsStale && !it.is_canceled && it.has_delayed_earlier_catch && (
                        <span className="badge badge-mid" title="Catches an earlier-scheduled train currently running late">
                          Late catch
                        </span>
                      )}
                      <span
                        id="detail-modal-ok"
                        aria-busy={(!it.is_canceled && !isMetricsStale && loading) || undefined}
                        className={`hero-ok-pill ${
                          !it.is_canceled && !isMetricsStale && loading ? 'tone-neutral' : okTone
                        }${rtFlashClass(detailFlashMap['hero:ok'])}`}
                      >
                        {it.is_canceled
                          ? 'Canceled'
                          : loading && !isMetricsStale
                          ? 'Updating…'
                          : it.transfers === 0
                          ? 'Direct train'
                          : it.metrics?.prob_no_missed_transfer != null
                          ? `${pct(it.metrics.prob_no_missed_transfer)} on plan`
                          : fcLabel.short}
                      </span>
                    </div>
                  )}

                  <div className="hero-time-row">
                    <div>
                      <strong className="hero-times">
                        {it.is_canceled ? (
                          <>
                            <span className={cancelFlags.strikeDep ? 'u-times-canceled' : undefined}>
                              {fmtTime(it.dep_min)}
                            </span>
                            {' → '}
                            <span className={cancelFlags.strikeArr ? 'u-times-canceled' : undefined}>
                              {fmtTime(it.scheduled_arr_min)}
                            </span>
                          </>
                        ) : !isSimDelayDropped && it.metrics?.expected_arr_min != null ? (
                          `${fmtTime(itinEstDepMin(it))} → ~${fmtTime(it.metrics.expected_arr_min)}`
                        ) : (
                          `${fmtTime(
                            isSimDelayDropped && it.legs[0]
                              ? (() => {
                                  const l0 = it.legs[0];
                                  const sd = simulatedLegDelayMin(l0, simOverrides, live?.simulated_trip_ids);
                                  const d0 =
                                    sd != null && sd > 0
                                      ? Math.max(legEstDepDelay(l0), Math.round(sd))
                                      : legEstDepDelay(l0);
                                  return l0.dep_min + Math.round(d0);
                                })()
                              : itinEstDepMin(it)
                          )} → ${fmtTime(it.scheduled_arr_min)}`
                        )}
                      </strong>
                      <div className="hero-plan-dur">
                        {!it.is_canceled &&
                        !isSimDelayDropped &&
                        (itinEstDepMin(it) !== it.dep_min ||
                          (it.metrics?.expected_arr_min != null &&
                            Math.round(it.metrics.expected_arr_min) !== it.scheduled_arr_min))
                          ? `sched ${fmtTime(it.dep_min)}–${fmtTime(it.scheduled_arr_min)} · ${fmtDur(
                              itinPlanDur(it)
                            )} ${it.has_delayed_earlier_catch ? 'live plan' : 'plan'}`
                          : `${fmtDur(itinPlanDur(it))} ${
                              it.has_delayed_earlier_catch ? 'live plan' : 'plan'
                            }`}
                      </div>
                    </div>
                    {!verdict && !it.is_canceled && (() => {
                      const isHeroUpdating = loading && !isMetricsStale;
                      const okPillText = isSimDelayDropped
                        ? 'Missed under what-if'
                        : isInfeasibleCustomWalk
                        ? 'Infeasible with custom walk'
                        : isHeroUpdating
                        ? 'Updating…'
                        : it.transfers === 0
                        ? 'Direct train'
                        : it.metrics?.prob_no_missed_transfer != null
                        ? `${pct(it.metrics.prob_no_missed_transfer)} on plan`
                        : fcLabel.short;
                      return (
                        <div className="hero-eyebrow">
                          {!isMetricsStale && isDetailPast && okPillText !== 'Already ran' && (
                            <span className="badge badge-neutral">Already ran</span>
                          )}
                          {!isMetricsStale && !isDetailPast && isDetailInProgress && (
                            <span className="badge badge-neutral">In progress</span>
                          )}
                          {!isMetricsStale && it.has_delayed_earlier_catch && (
                            <span className="badge badge-mid">Late catch</span>
                          )}
                          <span
                            id="detail-modal-ok"
                            aria-busy={isHeroUpdating || undefined}
                            className={`hero-ok-pill ${
                              isMetricsStale
                                ? 'tone-bad'
                                : isHeroUpdating
                                ? 'tone-neutral'
                                : okTone
                            }${rtFlashClass(detailFlashMap['hero:ok'])}`}
                          >
                            {okPillText}
                          </span>
                        </div>
                      );
                    })()}
                  </div>

                  {!it.is_canceled && !fcLabel.hasMetrics && !it.metrics?.has_forecast && it.transfers > 0 && (
                    <div className="forecast-note" role="note" data-forecast-status={fcLabel.status}>
                      <IconWarning size={14} />
                      <span>{fcLabel.long}</span>
                    </div>
                  )}

                  {!it.is_canceled && !isMetricsStale && (
                    <div
                      className={`hero-kpis${loading ? ' is-updating' : ''}`}
                      aria-busy={loading || undefined}
                    >
                      <div className="hero-kpi">
                        <span className="hero-kpi-lbl">
                          {it.metrics?.expected_duration_min != null ? 'Expected' : 'Planned'}
                        </span>
                        <strong className="hero-kpi-val">
                          {it.metrics?.expected_duration_min != null
                            ? fmtDur(it.metrics.expected_duration_min)
                            : fmtDur(itinPlanDur(it))}
                        </strong>
                        <span className="hero-kpi-sub">
                          {it.metrics?.expected_arr_min != null
                            ? !it.has_delayed_earlier_catch &&
                              itinEstDepMin(it) !== it.dep_min
                              ? `from ${fmtTime(it.dep_min)} · arr ~${fmtTime(it.metrics.expected_arr_min)}`
                              : `arr ~${fmtTime(it.metrics.expected_arr_min)}`
                            : `sched ${fmtTime(it.scheduled_arr_min)}`}
                        </span>
                      </div>
                      <div className="hero-kpi">
                        <span className="hero-kpi-lbl">Worst 10%</span>
                        <strong className="hero-kpi-val">
                          {it.metrics?.cvar90_duration_min != null
                            ? fmtDur(it.metrics.cvar90_duration_min)
                            : '—'}
                        </strong>
                        <span className="hero-kpi-sub">
                          {it.metrics?.cvar90_arr_min != null
                            ? `arr ~${fmtTime(it.metrics.cvar90_arr_min)}`
                            : fcLabel.short}
                        </span>
                      </div>
                      <div className="hero-kpi">
                        <span className="hero-kpi-lbl">{dlMode ? `By ${dlStr}` : 'On plan (≤15m)'}</span>
                        <strong className="hero-kpi-val">
                          {dlMode
                            ? pct1(targetProb(it, routeData))
                            : it.metrics?.prob_on_time_15m != null
                            ? pct(it.metrics.prob_on_time_15m)
                            : '—'}
                        </strong>
                        <span className="hero-kpi-sub">
                          {it.metrics?.prob_fahrgastrechte_60m != null &&
                          it.metrics.prob_fahrgastrechte_60m >= 0.01
                            ? `≥60m ${pct(it.metrics.prob_fahrgastrechte_60m)}`
                            : it.metrics?.delta_vs_fastest_min != null
                            ? fmtDelta(it.metrics.delta_vs_fastest_min) === 'Fastest'
                              ? 'Fastest'
                              : `${fmtDelta(it.metrics.delta_vs_fastest_min)} vs fastest`
                            : '—'}
                        </span>
                      </div>
                    </div>
                  )}

                  {it.bottleneck_warnings?.length > 0 && (
                    <div className="hero-warn-line">
                      <span className="badge badge-mid">
                        <IconWarning size={13} />
                        <span>{it.bottleneck_warnings.join(' · ')}</span>
                      </span>
                    </div>
                  )}
                </section>

                {/* ZONE 2: Unified Vertical Itinerary Spine (Panel 2 · 2-Column DB | Est Ledger) */}
                <section className="itinerary-card" aria-label="Legs and transfers">
                  <div className="section-head">
                    <h4>Itinerary &amp; transfers</h4>
                    <span className="muted itin-fresh-key">
                      {!it.is_canceled && !isSimDelayDropped && it.transfers > 0
                        ? `If on plan: arr ${fmtTime(itinEstArrMin(it))} (${fmtDur(
                            Math.max(
                              1,
                              itinEstArrMin(it) -
                                (it.has_delayed_earlier_catch ? itinEstDepMin(it) : it.dep_min)
                            )
                          )}) · `
                        : ''}
                      {freshnessLabel ? `${freshnessLabel} · ` : ''}
                      <span style={{ whiteSpace: 'nowrap' }}>{ledgerLabels.keyHint}</span>
                    </span>
                  </div>

                  <div className="itin-ledger-head" aria-label="Itinerary columns">
                    <span className="ledger-col-hdr">{ledgerLabels.leftCol}</span>
                    <span className="ledger-col-hdr">Est</span>
                    <span aria-hidden="true" />
                    <span>Leg / Gl.</span>
                  </div>

                  <div className="itin-timeline">
                    {it.legs.map((lg, li) => {
                      const tn = it.transfer_nodes?.[li] || null;
                      const nextLg = it.legs[li + 1];
                      const prod = productColors(classifyTransitProduct(lg.route_short, lg.train_cat));
                      const dbDepD = legDbDepDelay(lg);
                      const dbArrD = legDbArrDelay(lg);
                      const simDelayMin = simulatedLegDelayMin(lg, simOverrides, live?.simulated_trip_ids);
                      const isLegSimulated = Boolean(
                        simOverrides[lg.trip_id] || live?.simulated_trip_ids?.includes(lg.trip_id)
                      );
                      const depEstD =
                        simDelayMin != null && simDelayMin > 0
                          ? Math.max(legEstDepDelay(lg), Math.round(simDelayMin))
                          : legEstDepDelay(lg);
                      // Align Est with active what-if simulated delay and keep single-leg direct aligned with hero MC mean.
                      const arrEstD = displayLegEstArrDelay(lg, {
                        simDelayMin,
                        isSingleDirectNoDb:
                          it.transfers === 0 && it.legs.length === 1 && !lg.live_canceled && dbArrD == null,
                        heroExpectedArrMin: it.metrics?.expected_arr_min,
                      });
                      const trackChg = legTrackChanged(lg);
                      const schedDur = Math.max(1, lg.arr_min - lg.dep_min);
                      const boardingSug = effectiveLegBoardingSuggestion(
                        it.legs,
                        li,
                        showBoardingTips,
                        simOverrides
                      );
                      const portionWarn = simOverrides[lg.trip_id]?.canceled
                        ? null
                        : legPortionWarningText(lg, Boolean(boardingSug));
                      const interCount = lg.intermediate_stops_count;
                      const hasInlineStops = interCount == null || interCount > 0 || Boolean(boardingSug);
                      const isInlineOpen = Boolean(expandedInlineLegs[li]);
                      const inlineEntry = getInlineEntry(lg);
                      if (isInlineOpen) {
                        renderedInlineEntriesRef.current.set(tripCacheKey(lg.trip_id, tripDate), inlineEntry);
                      }
                      const activeSimTripIds = Array.from(
                        new Set([...Object.keys(simOverrides), ...(live?.simulated_trip_ids || [])])
                      );
                      const ovKeyForLeg = tn ? tn.override_key || tn.station_id : null;
                      const ovWalkForLeg = ovKeyForLeg ? hubWalks[ovKeyForLeg]?.walkMin : undefined;
                      const defWalkForLeg = tn ? tn.default_walk_min ?? tn.min_transfer_min : 0;
                      const isResettingForLeg = Boolean(
                        tn && ovWalkForLeg == null && tn.is_user_override && loading
                      );
                      const activeWalkForLeg = tn
                        ? ovWalkForLeg ?? (isResettingForLeg ? defWalkForLeg : tn.min_transfer_min)
                        : null;
                      const showCollapsedBoardingBadge = shouldShowBoardingBadgeOnLeg(
                        it,
                        li,
                        boardingSug,
                        activeWalkForLeg,
                        activeSimTripIds
                      );
                      const handleLegRowClick = (e: React.MouseEvent<HTMLDivElement>) => {
                        if (!hasInlineStops) return;
                        const target = e.target as HTMLElement | null;
                        if (
                          target?.closest(
                            'button, a, input, select, [role="button"], .itin-boarding-guidance-box, .itin-inline-stops'
                          )
                        ) {
                          return;
                        }
                        toggleInlineStops(li, lg);
                      };
                      const risk = tn ? transferRiskAssessment(it, tn, li, activeSimTripIds) : null;
                      const effBuf = tn ? tn.effective_buffer_min ?? tn.scheduled_buffer_min : 0;
                      const puf = tn ? effBuf - tn.min_transfer_min : 0;
                      const trClr =
                        risk?.level === 'bad'
                          ? 'var(--bad)'
                          : risk?.level === 'mid'
                          ? 'var(--mid)'
                          : risk?.level === 'none'
                          ? 'var(--muted)'
                          : 'var(--good)';
                      const trTone =
                        risk?.level === 'bad'
                          ? 'badge-bad'
                          : risk?.level === 'mid'
                          ? 'tone-mid'
                          : risk?.level === 'none'
                          ? 'tone-neutral'
                          : 'tone-good';

                      const seg = sliceTripStopsBySegment(
                        inlineEntry?.data?.stops || [],
                        lg.from_id,
                        lg.to_id
                      );
                      const midStops = seg.mid;
                      const upstreamCount = seg.upstream.length;
                      const onwardCount = seg.onward.length;

                      return (
                        <div key={lg.trip_id + li} className="itin-block">
                          <div
                            className={`itin-leg-card${hasInlineStops ? ' is-tappable' : ''}`}
                            style={{ '--leg-c': prod.stroke } as React.CSSProperties}
                            onClick={handleLegRowClick}
                          >
                            {/* Departure endpoint row */}
                            <div className="itin-ledger-ev">
                              <LedgerTimeCells
                                schedMin={lg.dep_min}
                                estDelayRaw={depEstD}
                                dbDelayRaw={dbDepD}
                                canceled={lg.live_canceled}
                                isSimulated={isLegSimulated}
                                flashDb={detailFlashMap[`ep:${li}:dep:db`]}
                                flashEst={detailFlashMap[`ep:${li}:dep:est`]}
                              />
                              <div className="itin-spine-col" aria-hidden="true">
                                <span className="itin-dot" style={{ borderColor: prod.stroke }} />
                              </div>
                              <div className="itin-ep-body">
                                <div className="itin-ep-head">
                                  <span className="itin-ep-name">{shortHubName(lg.from_name)}</span>
                                  {lg.dep_track && (
                                    <span
                                      className={`gl-pill${trackChg.dep ? ' is-changed' : ''}${rtFlashClass(detailFlashMap[`ep:${li}:dep:track`])}`}
                                      title={trackChg.dep ? 'Platform changed' : undefined}
                                      aria-label={
                                        trackChg.dep ? `Platform changed to track ${lg.dep_track}` : undefined
                                      }
                                    >
                                      Gl. {lg.dep_track}
                                      {trackChg.dep && <span aria-hidden="true"> ⇄</span>}
                                    </span>
                                  )}
                                </div>
                              </div>
                            </div>

                            {!boardingSug && portionWarn && (
                              <div className="itin-ledger-sub">
                                <div className="ledger-span2-muted" aria-hidden="true" />
                                <div className="itin-spine-col" aria-hidden="true">
                                  <span className="itin-track" style={{ background: prod.stroke }} />
                                </div>
                                <div className="itin-sub-body">
                                  <div className="itin-portion-warning" data-testid="portion-warning" role="note">
                                    <IconWarning size={13} />
                                    <span>{portionWarn}</span>
                                  </div>
                                </div>
                              </div>
                            )}

                            {/* Middle train + action row */}
                            <div className="itin-ledger-mid">
                              <div className="ledger-span2-muted">{fmtDur(schedDur)} sched</div>
                              <div className="itin-spine-col" aria-hidden="true">
                                <span className="itin-track" style={{ background: prod.stroke }} />
                              </div>
                              <div className="itin-mid-body">
                                <div className="itin-mid-main">
                                  <span
                                    className="itin-route-pill"
                                    style={{ background: prod.bg, color: prod.fg }}
                                  >
                                    {formatTrainLabel(lg.route_short, lg.train_cat)}
                                  </span>
                                  {lg.terminus_name && (
                                    <span className="itin-headsign muted">
                                      → {shortHubName(lg.terminus_name)}
                                    </span>
                                  )}
                                  {lg.live_canceled ? (
                                    <span className={`badge badge-bad${rtFlashClass(detailFlashMap[`ep:${li}:canceled`])}`}>Canceled</span>
                                  ) : lg.is_telemetry_missing ? (
                                    <span className="muted itin-avg-hint">
                                      {legNoLiveText(lg, arrEstD)}
                                    </span>
                                  ) : dbArrD == null && lg.live_upstream_delay_min != null ? (
                                    <span
                                      className={`muted itin-avg-hint ${
                                        Math.round(lg.live_upstream_delay_min) >= 10
                                          ? 'is-bad'
                                          : Math.round(lg.live_upstream_delay_min) >= 4
                                          ? 'is-mid'
                                          : 'is-good'
                                      }`}
                                    >
                                      Live{' '}
                                      {Math.round(lg.live_upstream_delay_min) === 0
                                        ? 'on time'
                                        : `${Math.round(lg.live_upstream_delay_min) > 0 ? '+' : ''}${Math.round(lg.live_upstream_delay_min)}m`}
                                      {lg.live_upstream_station
                                        ? ` at ${shortHubName(lg.live_upstream_station)}`
                                        : ''}
                                    </span>
                                  ) : dbArrD == null && arrEstD >= 1 ? (
                                    <span className="muted itin-avg-hint">+{arrEstD}m avg</span>
                                  ) : null}
                                  {lg.is_delayed_earlier_catch && (
                                    <span className="badge badge-mid">Earlier delayed train</span>
                                  )}
                                  {showCollapsedBoardingBadge && boardingSug && !isInlineOpen && (
                                    <span
                                      className="itin-boarding-pill"
                                      data-testid="boarding-suggestion"
                                      data-boarding-tier={boardingSug.tier}
                                      title={`${formatBoardingBucket(boardingSug.bucket)} · ${formatBoardingCloser(boardingSug)}`}
                                      aria-label={`${formatBoardingBucket(boardingSug.bucket)}, ${formatBoardingCloser(boardingSug)}`}
                                    >
                                      <IconBoarding size={12} />
                                      <span>{formatBoardingBucket(boardingSug.bucket)}</span>
                                    </span>
                                  )}
                                </div>
                                <div className="itin-mid-actions">
                                  {hasInlineStops ? (
                                    <button
                                      type="button"
                                      className="itin-link-btn"
                                      data-inline-stops-leg={li}
                                      aria-expanded={isInlineOpen}
                                      onClick={() => toggleInlineStops(li, lg)}
                                    >
                                      <span>
                                        {interCount != null
                                          ? `${interCount} ${interCount === 1 ? 'stop' : 'stops'}`
                                          : 'Stops'}
                                      </span>
                                      {isInlineOpen ? (
                                        <IconExpandLess size={15} />
                                      ) : (
                                        <IconExpandMore size={15} />
                                      )}
                                    </button>
                                  ) : (
                                    <Link
                                      to="/connection/$depId/trip/$tripId"
                                      params={{ depId: it.id, tripId: lg.trip_id }}
                                      search={() => search}
                                      className="itin-stops-cue"
                                      data-open-trip-leg={li}
                                    >
                                      <span>Full trip</span>
                                      <IconChevronRight size={15} />
                                    </Link>
                                  )}
                                </div>
                              </div>
                            </div>

                            {/* Inline Expanded Intermediate Stops (SEPARATE arr & dep rows) */}
                            {isInlineOpen && (
                              <div className="itin-inline-stops">
                                {boardingSug && (() => {
                                  const sector = boardingSug.sector_range?.trim();
                                  const coach = boardingSug.coach_range?.trim();
                                  const portionNote = boardingSug.portion_note?.trim();
                                  const closerTxt = formatBoardingCloser(boardingSug);
                                  return (
                                    <div
                                      className="itin-boarding-guidance-box"
                                      data-testid="boarding-suggestion"
                                      data-boarding-tier={boardingSug.tier}
                                    >
                                      <div className="itin-boarding-guidance-head">
                                        <span className="itin-boarding-primary">
                                          <IconBoarding size={13} />
                                          <span>{formatBoardingBucket(boardingSug.bucket)}</span>
                                        </span>
                                        <span className="itin-boarding-closer">{closerTxt}</span>
                                      </div>
                                      <div className="itin-boarding-meta">
                                        <span className={`itin-boarding-tier is-${boardingSug.tier}`}>
                                          {boardingTierLabel(boardingSug.tier)}
                                        </span>
                                        {sector && (
                                          <span className="itin-boarding-detail">Sectors {sector}</span>
                                        )}
                                        {coach && (
                                          <span className="itin-boarding-detail">Coaches {coach}</span>
                                        )}
                                      </div>
                                      {boardingSug.rationale && (
                                        <div className="itin-boarding-rationale">{boardingSug.rationale}</div>
                                      )}
                                      {portionNote && (
                                        <div className="itin-portion-warning" data-testid="portion-warning" role="note">
                                          <IconWarning size={13} />
                                          <span>{portionNote}</span>
                                        </div>
                                      )}
                                    </div>
                                  );
                                })()}
                                {inlineEntry?.isRevalidating && !inlineEntry?.data && (
                                  <div aria-busy="true">
                                    <span className="sr-only">Loading intermediate stops…</span>
                                    <div className="itin-inline-hdr" aria-hidden="true">
                                      <span className="ledger-col-hdr">DB</span>
                                      <span className="ledger-col-hdr">Est</span>
                                      <span aria-hidden="true" />
                                      <span>Intermediate (arr / dep)</span>
                                    </div>
                                    {Array.from({ length: Math.min(4, Math.max(1, interCount ?? 2)) }).map((_, si) => (
                                      <div key={si} className="itin-inline-skel-block" aria-hidden="true">
                                        <div className="itin-inline-skel-row">
                                          <span className="skeleton-line skeleton-time" />
                                          <span className="skeleton-line skeleton-est" />
                                          <span className="itin-spine-col" />
                                          <span className="skeleton-line skeleton-station" />
                                        </div>
                                        <div className="itin-inline-skel-row">
                                          <span className="skeleton-line skeleton-time" />
                                          <span className="skeleton-line skeleton-est" />
                                          <span className="itin-spine-col" />
                                          <span className="skeleton-line skeleton-sub" />
                                        </div>
                                      </div>
                                    ))}
                                  </div>
                                )}
                                {!inlineEntry?.data && inlineEntry?.error && (
                                  <div className="itin-inline-status">
                                    <span className="muted">{inlineEntry.error}</span>
                                    <button
                                      type="button"
                                      className="itin-link-btn"
                                      onClick={() => fetchInlineStops(lg, true)}
                                    >
                                      Retry
                                    </button>
                                  </div>
                                )}
                                {inlineEntry?.data && (
                                  <>
                                    {midStops.length > 0 ? (
                                      <>
                                        <div className="itin-inline-hdr">
                                          <span className="ledger-col-hdr">DB</span>
                                          <span className="ledger-col-hdr">Est</span>
                                          <span aria-hidden="true" />
                                          <span>Intermediate (arr / dep)</span>
                                        </div>
                                        {midStops.map((st) => {
                                          const arrDb =
                                            st.live_arr_delay_min !== undefined
                                              ? st.live_arr_delay_min
                                              : st.live_delay_min;
                                          const depDb =
                                            st.live_dep_delay_min !== undefined
                                              ? st.live_dep_delay_min
                                              : st.live_delay_min;
                                          const dwell = Math.max(0, st.dep_min - st.arr_min);
                                          return (
                                            <div key={st.seq} className="itin-istop-block">
                                              <div className="itin-istop-row">
                                                <LedgerTimeCells
                                                  kind="arr"
                                                  schedMin={st.arr_min}
                                                  estDelayRaw={st.expected_arr_delay_min ?? st.expected_delay_min ?? 0}
                                                  dbDelayRaw={arrDb}
                                                  canceled={st.live_canceled}
                                                  isSimulated={isLegSimulated}
                                                  flashDb={detailFlashMap[`stop:${lg.trip_id}:${st.seq}:arr:db`]}
                                                  flashEst={detailFlashMap[`stop:${lg.trip_id}:${st.seq}:arr:est`]}
                                                />
                                                <div className="itin-spine-col" aria-hidden="true">
                                                  <span
                                                    className={`itin-dot is-sm ${st.live_canceled ? 'is-skip' : ''}`}
                                                    style={st.live_canceled ? undefined : { borderColor: prod.stroke }}
                                                  />
                                                </div>
                                                <div className="itin-istop-head">
                                                  <span className={`itin-istop-name ${st.live_canceled ? 'is-skip' : ''}`}>
                                                    {st.station_name}
                                                  </span>
                                                  {st.track && (
                                                    <span
                                                      className={`gl-pill${st.track_changed ? ' is-changed' : ''}${rtFlashClass(detailFlashMap[`stop:${lg.trip_id}:${st.seq}:track`])}`}
                                                      title={st.track_changed ? 'Platform changed' : undefined}
                                                      aria-label={
                                                        st.track_changed
                                                          ? `Platform changed to track ${st.track}`
                                                          : undefined
                                                      }
                                                    >
                                                      Gl. {st.track}
                                                      {st.track_changed && <span aria-hidden="true"> ⇄</span>}
                                                    </span>
                                                  )}
                                                  {st.live_canceled && (
                                                    <span className={`badge badge-bad${rtFlashClass(detailFlashMap[`stop:${lg.trip_id}:${st.seq}:skipped`])}`}>Skipped</span>
                                                  )}
                                                </div>
                                              </div>
                                              <div className="itin-istop-row">
                                                <LedgerTimeCells
                                                  kind="dep"
                                                  schedMin={st.dep_min}
                                                  estDelayRaw={st.expected_dep_delay_min ?? st.expected_delay_min ?? 0}
                                                  dbDelayRaw={depDb}
                                                  canceled={st.live_canceled}
                                                  isSimulated={isLegSimulated}
                                                  flashDb={detailFlashMap[`stop:${lg.trip_id}:${st.seq}:dep:db`]}
                                                  flashEst={detailFlashMap[`stop:${lg.trip_id}:${st.seq}:dep:est`]}
                                                />
                                                <div className="itin-spine-col" aria-hidden="true">
                                                  <span className="itin-track is-thin" style={{ background: prod.stroke }} />
                                                </div>
                                                <span className="itin-istop-dwell muted">
                                                  {st.live_canceled
                                                    ? 'bypassed'
                                                    : dwell > 0
                                                    ? `${dwell}m dwell`
                                                    : 'brief stop'}
                                                </span>
                                              </div>
                                            </div>
                                          );
                                        })}
                                      </>
                                    ) : (
                                      <div className="itin-inline-status muted">
                                        Nonstop between {shortHubName(lg.from_name)} and{' '}
                                        {shortHubName(lg.to_name)}.
                                      </div>
                                    )}
                                    <Link
                                      to="/connection/$depId/trip/$tripId"
                                      params={{ depId: it.id, tripId: lg.trip_id }}
                                      search={() => search}
                                      className="itin-inline-cta"
                                      data-open-trip-leg={li}
                                    >
                                      <span>
                                        {(() => {
                                          const parts: string[] = [];
                                          if (upstreamCount > 0) parts.push(`+${upstreamCount} earlier`);
                                          if (onwardCount > 0) {
                                            parts.push(
                                              `+${onwardCount} onward to ${shortHubName(inlineEntry.data.terminus_name)}`
                                            );
                                          }
                                          const extra = parts.length ? ` (${parts.join(' · ')})` : '';
                                          return `Full trip: ${inlineEntry.data.total_stops} stops${extra}`;
                                        })()}
                                      </span>
                                      <IconChevronRight size={15} />
                                    </Link>
                                    {inlineEntry.error && (
                                      <div className="itin-inline-error-footer">
                                        <span className="muted">Couldn&apos;t refresh stops</span>
                                        <button
                                          type="button"
                                          className="itin-link-btn"
                                          onClick={() => fetchInlineStops(lg, true)}
                                        >
                                          Retry
                                        </button>
                                      </div>
                                    )}
                                  </>
                                )}
                              </div>
                            )}

                            {/* Arrival endpoint row */}
                            <div className="itin-ledger-ev">
                              <LedgerTimeCells
                                schedMin={lg.arr_min}
                                estDelayRaw={arrEstD}
                                dbDelayRaw={dbArrD}
                                canceled={lg.live_canceled}
                                isSimulated={isLegSimulated}
                                flashDb={detailFlashMap[`ep:${li}:arr:db`]}
                                flashEst={detailFlashMap[`ep:${li}:arr:est`]}
                              />
                              <div className="itin-spine-col" aria-hidden="true">
                                <span
                                  className="itin-dot is-filled"
                                  style={{ borderColor: prod.stroke, background: prod.stroke }}
                                />
                              </div>
                              <div className="itin-ep-body">
                                <div className="itin-ep-head">
                                  <span className="itin-ep-name">{shortHubName(lg.to_name)}</span>
                                  {lg.arr_track && (
                                    <span
                                      className={`gl-pill${trackChg.arr ? ' is-changed' : ''}${rtFlashClass(detailFlashMap[`ep:${li}:arr:track`])}`}
                                      title={trackChg.arr ? 'Platform changed' : undefined}
                                      aria-label={
                                        trackChg.arr ? `Platform changed to track ${lg.arr_track}` : undefined
                                      }
                                    >
                                      Gl. {lg.arr_track}
                                      {trackChg.arr && <span aria-hidden="true"> ⇄</span>}
                                    </span>
                                  )}
                                </div>
                              </div>
                            </div>
                          </div>

                          {tn && (() => {
                            const hubShort = shortHubName(tn.hub_name || tn.station_name);
                            const fmtZone = (z?: string | null) => (!z || z === 'main' ? hubShort : z);
                            const fromZoneTxt = fmtZone(tn.from_zone);
                            const toZoneTxt = fmtZone(tn.to_zone);
                            const zonePairTxt =
                              tn.is_cross_zone && (tn.from_zone || tn.to_zone) && fromZoneTxt !== toZoneTxt
                                ? `${fromZoneTxt} → ${toZoneTxt}`
                                : null;
                            const ovKey = tn.override_key || tn.station_id;
                            const ovLabel = zonePairTxt
                              ? `${hubShort} (${tn.from_zone || 'main'}↔${tn.to_zone || 'main'})`
                              : hubShort;
                            const defWalk = tn.default_walk_min ?? tn.min_transfer_min;
                            const floorWalk = tn.floor_walk_min ?? 2;
                            const ovWalkMin = ovWalkForLeg;
                            const isResettingWalk = isResettingForLeg;
                            const isWalkPending = isTransferWalkPending(tn, ovWalkMin, loading);
                            const activeWalkMin = ovWalkMin ?? (isResettingWalk ? defWalk : tn.min_transfer_min);
                            const isCustomWalk = ovWalkMin != null || Boolean(tn.is_user_override && !loading);
                            const stepWalk = (nextMin: number) => {
                              if (shouldResetHubWalkOnStep(nextMin, defWalk)) {
                                resetHubWalk(ovKey);
                              } else {
                                setHubWalk(ovKey, nextMin, ovLabel);
                              }
                            };
                            const isEditingWalk = editingWalkIdx === li;
                            const isSamePlat =
                              tn.platform_match_kind === 'same_platform' ||
                              tn.platform_match_kind === 'same_island';
                            const walkKindLabel = tn.platform_walk_label
                              ? tn.platform_walk_label.replace(/\s*\(~?\d+m\)\s*$/i, '').trim()
                              : '';
                            const walkChipLabel = isCustomWalk
                              ? `${activeWalkMin}m custom`
                              : zonePairTxt
                              ? `${activeWalkMin}m ${zonePairTxt}`
                              : walkKindLabel
                              ? `${activeWalkMin}m ${walkKindLabel}`
                              : `${activeWalkMin}m walk`;
                            const fmtMargin = (m: number) => {
                              const r = Math.round(m) || 0;
                              return r >= 0 ? `+${fmtTransferSpan(r)}` : fmtTransferSpan(r);
                            };
                            // The catch % assumes only part of an announced departure delay on the next
                            // train materialises (door-closing haircut + recovery discount); show that
                            // planning margin next to the announced one so both agree with the %.
                            const modelPuf =
                              tn.credited_buffer_min != null ? tn.credited_buffer_min - tn.min_transfer_min : null;
                            const isWalkTooLong = isInfeasibleCustomWalk && isCustomWalk && activeWalkMin > effBuf;
                            const nextSimDelayMin = nextLg
                              ? simulatedLegDelayMin(nextLg, simOverrides, live?.simulated_trip_ids)
                              : null;
                            const nextDbDepD = nextLg ? legDbDepDelay(nextLg) : null;
                            const simGapMin = simulatedTransferGapMin({
                              isSimDelayDropped,
                              scheduledBufferMin: tn.scheduled_buffer_min,
                              prevArrMin: lg.arr_min,
                              nextDepMin: nextLg?.dep_min ?? null,
                              prevDbArrDelayMin: dbArrD,
                              nextDbDepDelayMin: nextDbDepD,
                              prevSimDelayMin: simDelayMin,
                              nextSimDelayMin,
                            });
                            const isSimBrokenTransfer = simGapMin != null && simGapMin < activeWalkMin;
                            const hasCanceledLeg = Boolean(
                              nextLg?.live_canceled ||
                                lg.live_canceled ||
                                simOverrides[lg.trip_id]?.canceled ||
                                (nextLg && simOverrides[nextLg.trip_id]?.canceled)
                            );
                            const marginLabel = hasCanceledLeg
                              ? ''
                              : isSimDelayDropped
                              ? isSimBrokenTransfer
                                ? `Missed under what-if (${fmtTransferSpan(simGapMin)} gap · needs ${activeWalkMin}m)`
                                : 'Unavailable under what-if delay'
                              : isWalkTooLong
                              ? `Needs ${activeWalkMin}m (only ${fmtTransferSpan(effBuf)} gap)`
                              : `${fmtMargin(puf)} ${
                                  tn.is_delayed_earlier_catch ? 'live margin' : 'buffer'
                                }${modelPuf != null && modelPuf < puf ? ` (model plans ${fmtMargin(modelPuf)})` : ''}`;
                            const walkPct =
                              effBuf <= 0
                                ? 100
                                : Math.max(
                                    12,
                                    Math.min(100, Math.round((activeWalkMin / Math.max(effBuf, activeWalkMin)) * 100))
                                  );
                            const marginPct = 100 - walkPct;
                            const isTight = isTightTransfer(it, tn, li, activeWalkMin, activeSimTripIds);
                            const isBadRisk = isWalkTooLong || isSimBrokenTransfer || risk?.level === 'bad';
                            const isMidRisk = !isBadRisk && risk?.level === 'mid';
                            const isRisky = isBadRisk || isMidRisk;
                            const hasFallbackForTransfer =
                              (tn.fallbacks?.length || 0) > 0 &&
                              scenarios.some((s) => s.id === `T${li}F0`);
                            const selectTransfer = () => {
                              setSelectedTransferIdx(li);
                              setSelectedHistOutcome(0);
                              setHistTab('transfer');
                            };
                            const openRiskyFallback = () => {
                              setSelectedTransferIdx(li);
                              if (hasFallbackForTransfer) {
                                setSelectedCaseId(`T${li}F0`);
                                setSelectedHistOutcome(1);
                                document.getElementById('cascade-section')?.scrollIntoView({
                                  behavior: 'smooth',
                                  block: 'nearest',
                                });
                              } else {
                                setSelectedHistOutcome(0);
                                setHistTab('transfer');
                              }
                            };
                            const rawBarReason =
                              isWalkTooLong && risk?.reason && !risk.reason.toLowerCase().includes('walk')
                                ? `Walk (${activeWalkMin}m) exceeds ${effBuf}m buffer · ${risk.reason}`
                                : isWalkTooLong
                                ? `Walk (${activeWalkMin}m) exceeds ${effBuf}m buffer`
                                : risk?.reason || '';
                            const barNote =
                              tn.is_delayed_earlier_catch
                                ? (risk?.level === 'bad' || isWalkTooLong) && rawBarReason
                                  ? { text: rawBarReason, color: trClr, bold: true }
                                  : (tn.recovery_miss_prob ?? 0) > 0.02
                                  ? {
                                      text: `${pct(tn.recovery_miss_prob || 0)} miss risk if train recovers`,
                                      color: trClr,
                                      bold: false,
                                    }
                                  : null
                                : rawBarReason
                                ? { text: rawBarReason, color: trClr, bold: risk?.level === 'bad' || isWalkTooLong }
                                : null;

                            return (
                              <div
                                className={`itin-transfer-wrap${li === selectedTransferIdx ? ' is-selected' : ''}${
                                  isBadRisk && !hasCanceledLeg ? ' is-risk-bad' : isMidRisk && !hasCanceledLeg ? ' is-risk-mid' : ''
                                }`}
                              >
                                <div className="itin-transfer-row itin-transfer-ledger">
                                  <div className="ledger-span2-muted">
                                    {isSimDelayDropped
                                      ? simGapMin != null
                                        ? fmtTransferSpan(simGapMin)
                                        : '—'
                                      : tn.is_delayed_earlier_catch
                                      ? `~${fmtTransferSpan(effBuf)}`
                                      : fmtTransferSpan(effBuf)}
                                  </div>
                                  <div className="itin-spine-col" aria-hidden="true">
                                    <span className="itin-track-dashed" />
                                  </div>
                                  <div className="itin-body">
                                    <div className="itin-tr-head-row">
                                      <div className="itin-tr-walk-group">
                                        <button
                                          type="button"
                                          className={`walk-edit-chip${isCustomWalk ? ' is-custom' : isSamePlat ? ' is-same' : ''}`}
                                          data-walk-edit-idx={li}
                                          aria-expanded={isEditingWalk}
                                          aria-label={`Edit walk time at ${hubShort}: ${walkChipLabel}`}
                                          onClick={() => setEditingWalkIdx(isEditingWalk ? null : li)}
                                        >
                                          <IconWalk size={14} />
                                          <span>{walkChipLabel}</span>
                                          <IconEdit size={12} />
                                        </button>
                                        {isCustomWalk && !isEditingWalk && (
                                          <button
                                            type="button"
                                            className="walk-inline-reset"
                                            onClick={() => resetHubWalk(ovKey)}
                                          >
                                            Reset ({defWalk}m)
                                          </button>
                                        )}
                                        {!isSimDelayDropped && tn.likely_hold_max_min && tn.likely_hold_max_min > 0 ? (
                                          <span
                                            className="itin-hold-badge"
                                            title={tn.hold_policy_label || 'Data-driven Anschlussaufnahme hold'}
                                          >
                                            Likely held up to ~{tn.likely_hold_max_min}m
                                          </span>
                                        ) : null}
                                      </div>
                                        <div className="itin-catch-group">
                                          <button
                                            type="button"
                                            className={`itin-catch-pill ${
                                              isWalkPending && !hasCanceledLeg && !isSimDelayDropped
                                                ? 'badge-neutral'
                                                : isWalkTooLong || isSimBrokenTransfer
                                                ? 'badge-bad'
                                                : isSimDelayDropped
                                                ? 'tone-neutral'
                                                : trTone
                                            } itin-catch-btn`}
                                            aria-busy={isWalkPending && !hasCanceledLeg && !isSimDelayDropped ? true : undefined}
                                            onClick={isRisky && hasFallbackForTransfer && !hasCanceledLeg && !isSimDelayDropped ? openRiskyFallback : selectTransfer}
                                            aria-label={
                                              isRisky && hasFallbackForTransfer && !hasCanceledLeg && !isSimDelayDropped
                                                ? `View Plan B recovery for ${hubShort} (${
                                                    isWalkTooLong
                                                      ? 'Too tight'
                                                      : tn.catch_prob != null
                                                      ? `${pct(tn.catch_prob)} catch`
                                                      : fcLabel.short
                                                  })`
                                                : `Select ${hubShort} transfer risk (${
                                                    hasCanceledLeg
                                                      ? risk?.reason || 'Canceled'
                                                      : isSimDelayDropped
                                                      ? isSimBrokenTransfer
                                                        ? 'Missed under what-if delay'
                                                        : 'Unavailable under what-if delay'
                                                      : isWalkPending
                                                      ? 'Updating transfer odds'
                                                      : isWalkTooLong
                                                      ? 'Infeasible with custom walk'
                                                      : tn.catch_prob != null
                                                      ? `${pct(tn.catch_prob)} catch`
                                                      : fcLabel.short
                                                  })`
                                            }
                                          >
                                            {hasCanceledLeg
                                              ? 'Unavailable'
                                              : isSimDelayDropped
                                              ? isSimBrokenTransfer
                                                ? 'Missed'
                                                : 'Unavailable'
                                              : isWalkPending
                                              ? 'Updating…'
                                              : isWalkTooLong
                                              ? hasFallbackForTransfer
                                                ? 'Too tight · Alt'
                                                : 'Too tight'
                                              : tn.catch_prob != null
                                              ? isRisky && hasFallbackForTransfer
                                                ? `${pct(tn.catch_prob)} · Alt`
                                                : `${pct(tn.catch_prob)} catch`
                                              : isBadRisk && hasFallbackForTransfer
                                              ? 'At risk · Alt'
                                              : isRisky && hasFallbackForTransfer
                                              ? `${fcLabel.short} · Alt`
                                              : fcLabel.short}
                                          </button>
                                          {!hasCanceledLeg &&
                                            !isSimDelayDropped &&
                                            !isWalkPending &&
                                            !isWalkTooLong &&
                                            isTight &&
                                            showBoardingTips &&
                                            shouldShowGuidedCatchHint(tn) && (
                                            <span
                                              className="itin-guided-catch-hint"
                                              data-testid="guided-catch-hint"
                                              title={`Baseline ${pct(tn.catch_prob)} catch without boarding guidance; ${pct(tn.guided_catch_prob)} if you ${formatBoardingLabel(tn.boarding_suggestion!).toLowerCase()}`}
                                            >
                                              <IconTrendingUp size={12} />
                                              <span>{pct(tn.guided_catch_prob)} w/ boarding tip</span>
                                            </span>
                                          )}
                                        </div>
                                    </div>
                                    <button
                                      type="button"
                                      className="itin-tr-bar-btn"
                                      data-tr-idx={li}
                                      aria-expanded={isEditingWalk}
                                      aria-label={`Inspect ${hubShort} transfer options: ${
                                        hasCanceledLeg
                                          ? risk?.reason || 'Canceled'
                                          : isSimDelayDropped
                                          ? marginLabel
                                          : isWalkPending
                                          ? 'Updating buffer…'
                                          : isWalkTooLong
                                          ? marginLabel
                                          : `${fmtTransferSpan(effBuf)} transfer, ${marginLabel}`
                                      }`}
                                      onClick={() => {
                                        selectTransfer();
                                        setEditingWalkIdx(isEditingWalk ? null : li);
                                      }}
                                    >
                                      <div className="itin-tr-split-bar" aria-hidden="true">
                                        <span className="itin-tr-bar-walk" style={{ width: `${walkPct}%` }} />
                                        {!hasCanceledLeg && !isSimDelayDropped && !isWalkPending && !isWalkTooLong && marginPct > 0 && (
                                          <span
                                            className={`itin-tr-bar-margin is-${
                                              risk?.level === 'bad'
                                                ? 'bad'
                                                : risk?.level === 'mid'
                                                ? 'mid'
                                                : 'good'
                                            }`}
                                            style={{ width: `${marginPct}%` }}
                                          />
                                        )}
                                      </div>
                                      <div className="itin-tr-sub muted">
                                        {hasCanceledLeg ? (
                                          <span style={{ color: trClr, fontWeight: 600 }}>
                                            {barNote?.text || 'Canceled onward train'}
                                          </span>
                                        ) : isSimDelayDropped ? (
                                          <span style={isSimBrokenTransfer ? { color: 'var(--bad)', fontWeight: 600 } : undefined}>
                                            {marginLabel}
                                          </span>
                                        ) : isWalkPending ? (
                                          <span>Updating buffer…</span>
                                        ) : isWalkTooLong ? (
                                          <span style={{ color: 'var(--bad)', fontWeight: 600 }}>
                                            {marginLabel}
                                          </span>
                                        ) : (
                                          <>
                                            <span style={puf < 0 ? { color: trClr, fontWeight: 600 } : undefined}>
                                              {marginLabel}
                                            </span>
                                            {barNote ? (
                                              <span style={{ color: barNote.color, fontWeight: barNote.bold ? 600 : 500 }}>
                                                {' · '}
                                                {barNote.text}
                                              </span>
                                            ) : tn.walk_note ? (
                                              <span> · {tn.walk_note}</span>
                                            ) : null}
                                          </>
                                        )}
                                      </div>
                                    </button>
                                  </div>
                                </div>

                                {isEditingWalk && (
                                  <div className="itin-walk-bar itin-walk-ledger">
                                    <div className="ledger-span2-muted" aria-hidden="true" />
                                    <div className="itin-spine-col" aria-hidden="true">
                                      <span className="itin-track-dashed itin-track-dashed-sm" />
                                    </div>
                                    <div className="itin-walk-controls">
                                      <div className="walk-stepper-row" data-walk-stepper-idx={li}>
                                        <span className="muted walk-stepper-lbl">Your walk:</span>
                                        <div className="walk-stepper">
                                          <button
                                            type="button"
                                            className="walk-step-btn"
                                            aria-label={`Decrease walk time at ${hubShort}`}
                                            disabled={activeWalkMin <= 2}
                                            onClick={() => stepWalk(Math.max(2, activeWalkMin - 1))}
                                          >
                                            −
                                          </button>
                                          <span className="walk-step-val">{activeWalkMin}m</span>
                                          <button
                                            type="button"
                                            className="walk-step-btn"
                                            aria-label={`Increase walk time at ${hubShort}`}
                                            disabled={activeWalkMin >= 45}
                                            onClick={() => stepWalk(Math.min(45, activeWalkMin + 1))}
                                          >
                                            +
                                          </button>
                                        </div>
                                        <span className="muted walk-floor-hint">
                                          default {defWalk}m · min ~{floorWalk}m
                                        </span>
                                        <span className="walk-stepper-actions">
                                          {hasFallbackForTransfer && !hasCanceledLeg && !isSimDelayDropped && (
                                            <button
                                              type="button"
                                              className="btn btn-tonal btn-sm walk-planb-btn"
                                              onClick={openRiskyFallback}
                                            >
                                              Plan B recovery
                                            </button>
                                          )}
                                          {isCustomWalk && (
                                            <button
                                              type="button"
                                              className="btn btn-outlined btn-sm walk-reset-btn"
                                              onClick={() => {
                                                resetHubWalk(ovKey);
                                                setEditingWalkIdx(null);
                                              }}
                                            >
                                              Reset to default
                                            </button>
                                          )}
                                          <button
                                            type="button"
                                            className="btn btn-tonal btn-sm walk-done-btn"
                                            onClick={() => setEditingWalkIdx(null)}
                                          >
                                            Done
                                          </button>
                                        </span>
                                      </div>
                                    </div>
                                  </div>
                                )}
                              </div>
                            );
                          })()}
                        </div>
                      );
                    })}
                  </div>
                </section>

                {/* ZONE 3: Fallback Cascade Scenarios */}
                {!it.is_canceled && !isMetricsStale && (
                  <CascadeSection
                    it={it}
                    scenarios={scenarios}
                    selectedCaseId={selectedCaseId}
                    onSelectCase={handleSelectCase}
                    showRare={showRare}
                    onToggleRare={() => setShowRare((v) => !v)}
                    showDelayShadows={search.shadows ?? false}
                    compact={compact}
                  />
                )}

                {/* ZONE 4: Unified Bottom Probability Histograms */}
                {!it.is_canceled && !isMetricsStale && (
                  <UnifiedHistograms
                    it={it}
                    data={routeData}
                    transferIdx={selectedTransferIdx}
                    outcomeIdx={selectedHistOutcome}
                    compact={compact}
                    activeTab={histTab}
                    onTabChange={setHistTab}
                    onSelectTransfer={(hi) => {
                      setSelectedTransferIdx(hi);
                      setSelectedHistOutcome(0);
                    }}
                    onSelectOutcome={(oid, syncCaseId) => {
                      setSelectedHistOutcome(oid);
                      setSelectedCaseId(syncCaseId);
                    }}
                    onSelectPeak={handleSelectPeak}
                  />
                )}
              </div>
            )}
          </div>
          {hasDeferredLiveUpdate && (
            <div className="live-update-pill-bar is-modal">
              <button
                type="button"
                className="live-update-pill"
                onClick={() => applyDeferredLiveUpdate()}
              >
                Live update available · Apply
              </button>
            </div>
          )}
          </>
        )}
      </div>
    </dialog>
  );
}
