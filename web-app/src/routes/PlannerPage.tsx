import { Outlet, getRouteApi, useNavigate } from '@tanstack/react-router';
import type React from 'react';
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import {
  IconCheck,
  IconExpandLess,
  IconExpandMore,
  IconShowChart,
  IconSparkle,
  IconSwapVert,
} from '../components/Icons';
import { OverviewTimeline } from '../components/OverviewTimeline';
import { ResilienceChart } from '../components/ResilienceChart';
import { SearchBar } from '../components/SearchBar';
import { useRouteData } from '../context/RouteDataContext';
import type { PlannerSearch, SortMode } from '../types';
import {
  computeWindowRanking,
  connectionOkColor,
  currentLocalMin,
  deduplicateItineraries,
  delayTone,
  fmtDur,
  fmtShortTime,
  fmtTime,
  itinEffArr,
  itinEffDep,
  itinEffDur,
  legDbArrDelay,
  legDbDepDelay,
  legEstArrDelay,
  legEstDepDelay,
  pct,
  pruneSlowerConnections,
  shortHubName,
  todayLocalISO,
  topFallbackOf,
  transferRiskAssessment,
  useCompactView,
} from '../utils';

const routeApi = getRouteApi('/_planner');

export function PlannerPage() {
  const search = routeApi.useSearch();
  const navigate = useNavigate({ from: '/' });
  const { routeData, loading, error, syncSearchAndFetch, ensureEarlierDep } = useRouteData();
  const compact = useCompactView(720);
  const phoneCompact = useCompactView(480);
  const earlierAnchorRef = useRef<{ depId: string; prevTop: number; prevFirstId: string; targetStart: number } | null>(null);

  useEffect(() => {
    syncSearchAndFetch(search);
  }, [search, syncSearchAndFetch]);

  const updateSearch = (patch: Partial<PlannerSearch>) => {
    navigate({
      resetScroll: false,
      replace: true,
      search: (prev) => {
        const next: PlannerSearch = { ...prev, ...patch };
        if (next.time === '') delete next.time;
        if (next.date === todayLocalISO()) delete next.date;
        if (next.timeMode === 'dep') delete next.timeMode;
        if (next.mode === 'flex') delete next.mode;
        if (next.transfers == null) delete next.transfers;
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

  const openConnection = (depId: string) => {
    navigate({
      to: '/connection/$depId',
      params: { depId },
      search: () => search,
      resetScroll: false,
    });
  };

  const allItins = useMemo(
    () => deduplicateItineraries(routeData?.itineraries || []),
    [routeData?.itineraries]
  );
  const dlMode = routeData?.deadline_min != null;
  const dlImpossible =
    dlMode && allItins.length > 0 && allItins.every((x) => (x.metrics.prob_arrive_by_deadline ?? 0) < 0.05);

  // DB-style Fastest Connections pruning (with Resilient Backup exemption)
  const fastestOnly = search.fastest !== false;
  const { kept: fastestPool, hiddenBy } = useMemo(
    () =>
      pruneSlowerConnections(allItins, {
        bestTradeoffId: routeData?.best_tradeoff_id,
        deadlineMin: routeData?.deadline_min,
      }),
    [allItins, routeData?.best_tradeoff_id, routeData?.deadline_min]
  );

  // Compute departure horizon from fastestPool first so toggling Fastest ON/OFF reveals hidden trains in-place
  const todayISO = todayLocalISO();
  const isToday = !search.date || search.date === todayISO;
  const activeDataDate = routeData?.date || search.date || todayISO;
  const isDataToday = activeDataDate === todayISO;
  const isDataPastDate = activeDataDate < todayISO;
  const nowMin = currentLocalMin();
  const parsedTime = parseHHMMSafe(search.time);
  const defaultAnchor = search.timeMode === 'arr' ? 300 : parsedTime ?? (isToday ? nowMin : 300);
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
    fastestInWin = afterFastStart.slice(0, Math.min(6, afterFastStart.length));
    if (fastestInWin.length > 0) {
      winMax = Math.max(winMax, fastestInWin[fastestInWin.length - 1].dep_min);
    }
  }

  const allInWin =
    search.timeMode === 'arr'
      ? allItins.filter((r) => r.dep_min >= (search.winStart ?? 0))
      : allItins.filter((r) => r.dep_min >= winMin && r.dep_min <= winMax);

  const hiddenInWin = Math.max(0, allInWin.length - fastestInWin.length);
  const shown = fastestOnly ? fastestInWin : allInWin;

  const sortMode: SortMode = search.sort || 'time';
  const wActive = shown.length > 0;
  const { winScore, arrivalDominatedBy, bestInWinId } = shown.length
    ? computeWindowRanking(shown, true)
    : { winScore: () => 0, arrivalDominatedBy: new Map(), bestInWinId: null };

  const ordered = [...shown].sort((a, b) => {
    if (sortMode === 'time') return a.dep_min - b.dep_min || winScore(a) - winScore(b);
    const domDiff = (arrivalDominatedBy.has(a.id) ? 1 : 0) - (arrivalDominatedBy.has(b.id) ? 1 : 0);
    return domDiff || winScore(a) - winScore(b) || a.dep_min - b.dep_min;
  });

  const vbW = compact ? (phoneCompact ? 344 : 520) : 680;
  const plotW = compact ? (phoneCompact ? 336 : 512) : 510;
  const endCap = compact ? (phoneCompact ? 340 : 516) : 514;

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
  const durStep = maxRelSpan <= 150 ? 30 : maxRelSpan >= 480 ? 120 : 60;
  const durTicks: number[] = [];
  for (let d = 0; d <= maxRelSpan; d += durStep) {
    durTicks.push(d);
  }

  // Optional 1-line out-of-window nudge (only if global best is in the future, meaningfully better & outside visible window)
  const globalBest = routeData?.best_tradeoff_id
    ? allItins.find((x) => x.id === routeData.best_tradeoff_id) || null
    : null;
  const globalBestInPast = Boolean(
    globalBest && (isDataPastDate || (isDataToday && globalBest.dep_min < nowMin))
  );
  const winBest = bestInWinId ? ordered.find((x) => x.id === bestInWinId) || null : null;
  const showOutOfWindowNudge =
    globalBest &&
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

  const canEarlier = baseStart > 300;
  const lastShownDep = ordered.length ? Math.max(...ordered.map((r) => r.dep_min)) : winMax;
  const hasLater = afterFastStart.length > fastestInWin.length || lastShownDep < 1380;

  const handleEarlier = async (e: React.MouseEvent<HTMLButtonElement>) => {
    e.currentTarget.blur();
    const target = Math.max(300, baseStart - 120);
    const rows = Array.from(document.querySelectorAll<HTMLElement>('.u-rowbtn'));
    const anchorEl = rows.find((el) => el.getBoundingClientRect().bottom > 56) || rows[0];
    const depId = anchorEl?.getAttribute('data-dep-id');
    earlierAnchorRef.current =
      anchorEl && depId
        ? {
            depId,
            prevTop: anchorEl.getBoundingClientRect().top,
            prevFirstId: ordered[0]?.id || '',
            targetStart: target,
          }
        : null;
    await ensureEarlierDep(target);
    updateSearch({ winStart: target, winSpan: baseSpan + 120 });
  };

  const handleLater = (e: React.MouseEvent<HTMLButtonElement>) => {
    e.currentTarget.blur();
    const nextEnd = Math.max(baseStart + baseSpan + 120, lastShownDep + 150);
    updateSearch({ winStart: baseStart, winSpan: nextEnd - baseStart });
  };

  const firstOrderedId = ordered[0]?.id || '';
  useLayoutEffect(() => {
    const anchor = earlierAnchorRef.current;
    if (!anchor) return;
    if (firstOrderedId && firstOrderedId !== anchor.prevFirstId) {
      const el = document.querySelector<HTMLElement>(`[data-dep-id="${CSS.escape(anchor.depId)}"]`);
      if (el) {
        const delta = el.getBoundingClientRect().top - anchor.prevTop;
        if (Math.abs(delta) > 0.5) {
          window.scrollBy({ top: delta, behavior: 'instant' as ScrollBehavior });
        }
      }
      earlierAnchorRef.current = null;
    } else if (baseStart <= anchor.targetStart && !loading) {
      earlierAnchorRef.current = null;
    }
  }, [firstOrderedId, ordered.length, baseStart, loading]);

  const firstDepStr = ordered.length > 0 ? fmtTime(ordered[0].dep_min) : '';
  const lastDepStr = ordered.length > 0 ? fmtTime(ordered[ordered.length - 1].dep_min) : '';
  const rangeLabel =
    ordered.length === 0
      ? fmtShortTime(baseStart)
      : firstDepStr === lastDepStr
      ? firstDepStr
      : `${firstDepStr}–${lastDepStr}`;

  return (
    <>
      <SearchBar
        search={search}
        compact={compact}
        hasResults={Boolean(routeData && allItins.length > 0)}
        onUpdateSearch={updateSearch}
      />

      <div className="live-region-alert" role="alert" aria-live="assertive">
        {error && (
          <div id="status-banner" className="status-banner status-banner-bad">
            {error}
          </div>
        )}
      </div>

      {dlImpossible && routeData?.deadline_min != null && (
        <div id="status-banner" className="status-banner">
          No departure can reliably arrive at {routeData.dest_name} by {fmtTime(routeData.deadline_min)} — showing
          fastest &amp; safest departures overall.
        </div>
      )}

      {search.chart && routeData && (
        <ResilienceChart data={routeData} compact={compact} onSelectDep={openConnection} />
      )}

      <section className={`card unified-card ${loading ? 'is-loading' : ''}`}>
        {loading && <div className="loading-bar" aria-hidden="true" />}

        <div className="list-toolbar">
          <div className="list-summary">
            <span id="table-count" className="list-meta-line" role="status" aria-live="polite" aria-atomic="true">
              {loading && !ordered.length ? (
                'Searching connections…'
              ) : fastestOnly && hiddenInWin > 0 ? (
                <>
                  <strong>{ordered.length} fastest</strong> ({hiddenInWin} slower hidden) · {rangeLabel}
                </>
              ) : (
                <>
                  <strong>
                    {ordered.length} {ordered.length === 1 ? 'connection' : 'connections'}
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
              <span>
                {fastestOnly
                  ? hiddenInWin > 0
                    ? `Fastest (${hiddenInWin} hidden)`
                    : 'Fastest'
                  : `Showing all${hiddenInWin > 0 ? ` (+${hiddenInWin})` : ''}`}
              </span>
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
                  : 'No forecast'}
              </span>
            </span>
            <button type="button" className="btn btn-tonal btn-sm" onClick={() => openConnection(globalBest.id)}>
              View
            </button>
          </div>
        )}

        {canEarlier && (
          <button type="button" id="earlier-btn" className="pager-btn" onClick={handleEarlier} disabled={loading}>
            <IconExpandLess size={18} />
            <span>Earlier connections</span>
          </button>
        )}

        {!compact && ordered.length > 0 && (
          <div id="timeline-axis" className="unified-axis">
            <span className="axis-pad">DB live &amp; Our Est</span>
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
                  {d === 0 ? '0h' : fmtDur(d)}
                </text>
              ))}
            </svg>
          </div>
        )}

        <div id="unified-list" className="unified-list">
          {!loading && ordered.length === 0 && (
            <div className="empty-state">
              <p className="muted">
                {search.timeMode !== 'arr' && isToday && !search.time
                  ? `No remaining departures after ${fmtShortTime(baseStart)} today.`
                  : 'No departures match this time window.'}
              </p>
              {canEarlier && (
                <button type="button" className="btn btn-secondary btn-sm" onClick={handleEarlier}>
                  Load earlier departures
                </button>
              )}
            </div>
          )}

          {ordered.map((r) => {
            const isCanceled = Boolean(r.is_canceled);
            const isGlobalBest = !isCanceled && r.id === routeData?.best_tradeoff_id;
            const isWinBest = !isCanceled && !isGlobalBest && wActive && r.id === bestInWinId;
            const prunedInfo = hiddenBy.get(r.id);
            const dom = isCanceled || (!isGlobalBest && r.metrics.is_fsd_dominated) || Boolean(prunedInfo);

            const badge = isCanceled ? null : isGlobalBest ? (
              <span className="badge badge-brand">
                <IconSparkle size={12} />
                <span>Best</span>
              </span>
            ) : isWinBest ? (
              <span className="badge badge-brand">Window best</span>
            ) : !fastestOnly && prunedInfo ? (
              <span
                className="badge badge-neutral"
                title={`Hidden by default: ${fmtTime(prunedInfo.witness.dep_min)} → ${fmtTime(
                  prunedInfo.witness.scheduled_arr_min
                )} (${pct(
                  prunedInfo.witness.transfers === 0 ? 1 : prunedInfo.witness.metrics.prob_no_missed_transfer
                )} on plan)`}
              >
                {prunedInfo.reason === 'overtaken' ? 'Overtaken' : 'Slower'}
              </span>
            ) : null;

            const okClr = isCanceled
              ? 'var(--bad)'
              : r.transfers === 0
              ? 'var(--good)'
              : connectionOkColor(r);
            const okTone =
              okClr === 'var(--bad)' ? 'tone-bad' : okClr === 'var(--mid)' ? 'tone-mid' : 'tone-good';

            const firstLeg = (r.legs || [])[0];
            const lastLeg = (r.legs || [])[(r.legs || []).length - 1];
            const dbDepD = !isCanceled && firstLeg ? legDbDepDelay(firstLeg) : null;
            const dbArrD = !isCanceled && lastLeg ? legDbArrDelay(lastLeg) : null;
            const estDepD = !isCanceled && firstLeg ? legEstDepDelay(firstLeg) : 0;
            const estArrD = !isCanceled && lastLeg ? legEstArrDelay(lastLeg) : 0;
            const depHasDb = dbDepD != null;
            const arrHasDb = dbArrD != null;
            const upstreamLeg = !isCanceled
              ? (r.legs || []).find((lg) => lg.live_upstream_delay_min != null && lg.live_dep_delay_min == null && lg.live_delay_min == null)
              : undefined;
            const hasLive = !isCanceled && (depHasDb || arrHasDb || Boolean(upstreamLeg));
            const bothHaveDb = depHasDb && arrHasDb;
            const depAgrees = depHasDb ? Math.abs(estDepD - dbDepD) < 2 : estDepD < 2;
            const arrAgrees = arrHasDb ? Math.abs(estArrD - dbArrD) < 2 : estArrD < 2;
            const needEstRow = !isCanceled && !(depAgrees && arrAgrees);

            const effDep = itinEffDep(r);
            const schedDepMin = Number.isFinite(r.dep_min) ? r.dep_min : (r.scheduled_dep_min ?? effDep);
            const schedArrMin = r.scheduled_arr_min;
            const effDur = Math.round(itinEffDur(r));
            const hasExpDur = r.metrics?.expected_duration_min != null && Number.isFinite(r.metrics.expected_duration_min);
            const expDur = hasExpDur ? Math.round(r.metrics.expected_duration_min!) : effDur;
            const durExcess = !isCanceled && hasExpDur ? expDur - effDur : 0;
            const showDualDur = !isCanceled && hasExpDur && Math.abs(durExcess) >= 1;
            const durTone = durExcess >= 30 ? 'is-bad' : durExcess >= 4 ? 'is-mid' : '';
            const depTrack = !isCanceled ? firstLeg?.dep_track : null;
            const ovX = (m: number) => relX(m - effDep);

            const dbDepEl =
              dbDepD != null ? (
                <span className={`u4b-sub is-${delayTone(dbDepD)}`}>{fmtTime(schedDepMin + dbDepD)}</span>
              ) : Number.isFinite(schedDepMin) ? (
                <span className="u4b-sub is-muted" title="No live DB departure telemetry (showing scheduled)">
                  {fmtTime(schedDepMin)}
                  <span className="sr-only"> (scheduled)</span>
                </span>
              ) : (
                <span className="u4b-sub is-muted" title="No live DB departure telemetry">
                  —
                </span>
              );
            const dbArrEl =
              dbArrD != null ? (
                <span className={`u4b-sub is-${delayTone(dbArrD)}`}>{fmtTime(schedArrMin + dbArrD)}</span>
              ) : Number.isFinite(schedArrMin) ? (
                <span className="u4b-sub is-muted" title="No live DB arrival telemetry (showing scheduled)">
                  {fmtTime(schedArrMin)}
                  <span className="sr-only"> (scheduled)</span>
                </span>
              ) : (
                <span className="u4b-sub is-muted" title="No live DB arrival telemetry">
                  —
                </span>
              );
            const depDotLabel = depHasDb ? 'Our Est agrees with DB live' : 'Our Est matches schedule';
            const arrDotLabel = arrHasDb ? 'Our Est agrees with DB live' : 'Our Est matches schedule';
            const summaryDotLabel = bothHaveDb
              ? 'Our Est agrees with DB live'
              : hasLive
              ? 'Our Est matches available live and planned schedule'
              : 'Our Est matches schedule';

            return (
              <div key={r.id} className="u-item">
                <button
                  type="button"
                  className={`u-rowbtn ${dom ? 'row-dominated' : ''} ${isCanceled ? 'row-canceled' : ''} ${isGlobalBest || isWinBest ? 'u-row-best' : ''}`}
                  data-dep-id={r.id}
                  onClick={() => openConnection(r.id)}
                >
                  <div className="u4b-head">
                    {isCanceled ? (
                      <span className="u4b-sched u-times-canceled">
                        {fmtTime(schedDepMin)} – {fmtTime(schedArrMin)}
                      </span>
                    ) : needEstRow ? (
                      <div className="u4b-time-grid with-prefix">
                        <span className="u4b-prefix">
                          <span className="sr-only">Plan</span>
                        </span>
                        <span className="u4b-sched">{fmtTime(schedDepMin)}</span>
                        <span className="u4b-dash">–</span>
                        <span className="u4b-sched">{fmtTime(schedArrMin)}</span>

                        {hasLive && (
                          <>
                            <span className="u4b-prefix">DB</span>
                            {dbDepEl}
                            <span className="u4b-sub is-dash">–</span>
                            {dbArrEl}
                          </>
                        )}

                        <span className="u4b-prefix is-est">Est</span>
                        {depAgrees ? (
                          <span className="u4b-sub is-est is-muted" title={depDotLabel}>
                            {fmtTime(schedDepMin + (dbDepD ?? 0))}
                          </span>
                        ) : (
                          <span className={`u4b-sub is-est is-${delayTone(estDepD)}`}>
                            ~{fmtTime(schedDepMin + estDepD)}
                          </span>
                        )}
                        <span className="u4b-sub is-dash">–</span>
                        {arrAgrees ? (
                          <span className="u4b-sub is-est is-muted" title={arrDotLabel}>
                            {fmtTime(schedArrMin + (dbArrD ?? 0))}
                          </span>
                        ) : (
                          <span className={`u4b-sub is-est is-${delayTone(estArrD)}`}>
                            ~{fmtTime(schedArrMin + estArrD)}
                          </span>
                        )}
                      </div>
                    ) : (
                      <div className={`u4b-time-grid${hasLive && !bothHaveDb ? ' with-prefix' : ''}`}>
                        {hasLive && !bothHaveDb && (
                          <span className="u4b-prefix">
                            <span className="sr-only">Plan</span>
                          </span>
                        )}
                        <span className="u4b-sched">
                          {fmtTime(schedDepMin)}
                          <span className="sr-only">. {summaryDotLabel}</span>
                        </span>
                        <span className="u4b-dash">–</span>
                        <span className="u4b-sched">{fmtTime(schedArrMin)}</span>

                        {hasLive && (
                          <>
                            {!bothHaveDb ? (
                              <>
                                <span className="u4b-prefix">DB</span>
                                {dbDepEl}
                              </>
                            ) : (
                              <span style={{ display: 'inline' }}>
                                <span className="sr-only">DB live </span>
                                {dbDepEl}
                              </span>
                            )}
                            <span className="u4b-sub is-dash">–</span>
                            {dbArrEl}
                          </>
                        )}
                      </div>
                    )}

                    <div className="u4b-right-stack">
                      <div className="u4b-right-top">
                        {isCanceled ? (
                          <>
                            <strong className="u4b-dur-est is-muted">{fmtDur(effDur)}</strong>
                            <span
                              className="u-ok-pill tone-bad"
                              title={r.canceled_reason || 'Canceled in live feeds'}
                            >
                              Canceled
                            </span>
                          </>
                        ) : (
                          <>
                            <strong className={`u4b-dur-est ${durTone}`}>
                              {showDualDur ? `${fmtDur(expDur)} est` : fmtDur(effDur)}
                            </strong>
                            <span
                              className={`u-ok-pill ${okTone}`}
                              title={
                                r.transfers === 0
                                  ? 'Direct train'
                                  : r.metrics?.prob_no_missed_transfer != null
                                  ? `${pct(r.metrics.prob_no_missed_transfer)} on plan`
                                  : 'No forecast'
                              }
                            >
                              {r.transfers === 0
                                ? 'Direct'
                                : r.metrics?.prob_no_missed_transfer != null
                                ? pct(r.metrics.prob_no_missed_transfer)
                                : `${r.transfers} chg`}
                              <span className="sr-only">
                                {r.transfers === 0
                                  ? ' train'
                                  : r.metrics?.prob_no_missed_transfer != null
                                  ? ' on plan'
                                  : ' transfers'}
                              </span>
                            </span>
                          </>
                        )}
                      </div>
                      {showDualDur && (
                        <span className="u4b-dur-plan">
                          {fmtDur(effDur)} {r.has_delayed_earlier_catch ? 'live plan' : 'plan'}
                        </span>
                      )}
                    </div>
                  </div>

                  <OverviewTimeline
                    it={r}
                    xFn={ovX}
                    showDelayShadows={search.shadows ?? false}
                    vbW={vbW}
                    endCap={endCap}
                    compact={compact}
                  />

                  <div className="u-trs">
                    {isCanceled ? (
                      <span className="u-cancel-reason">
                        {r.canceled_reason || 'Does not run as scheduled'}
                      </span>
                    ) : (
                      <>
                        {badge}
                        {r.has_delayed_earlier_catch && (
                          <span
                            className="badge badge-mid"
                            title="Catches an earlier-scheduled train currently running late"
                          >
                            Late catch
                          </span>
                        )}
                        {depTrack && <span className="u4b-track">Gl. {depTrack}</span>}
                        {!depHasDb && !arrHasDb && upstreamLeg && upstreamLeg.live_upstream_delay_min != null && (
                          <span
                            className={`u4b-track is-${delayTone(Math.round(upstreamLeg.live_upstream_delay_min))}`}
                            title={`Last live DB report at ${upstreamLeg.live_upstream_station || 'upstream stop'}`}
                          >
                            {upstreamLeg.route_short}{' '}
                            {Math.round(upstreamLeg.live_upstream_delay_min) === 0
                              ? 'on time'
                              : `${Math.round(upstreamLeg.live_upstream_delay_min) > 0 ? '+' : ''}${Math.round(upstreamLeg.live_upstream_delay_min)}m`}{' '}
                            live
                          </span>
                        )}
                        {r.transfers === 0 ? (
                          <span>Direct · no changes</span>
                        ) : (
                          (r.transfer_nodes || []).map((tn, idx) => {
                            const risk = transferRiskAssessment(r, tn, idx);
                            const color =
                              risk.level === 'bad' ? 'var(--bad)' : risk.level === 'mid' ? 'var(--mid)' : undefined;
                            const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
                            return (
                              <span
                                key={tn.station_id + idx}
                                style={color ? { color, fontWeight: 600 } : undefined}
                              >
                                {shortHubName(tn.station_name)}{' '}
                                {tn.is_delayed_earlier_catch ? `~${buf}m*` : `${buf}m`}
                                {tn.catch_prob != null ? ` (${pct(tn.catch_prob)})` : ''}
                              </span>
                            );
                          })
                        )}
                      </>
                    )}
                  </div>
                </button>
              </div>
            );
          })}
        </div>

        {hasLater && ordered.length > 0 && (
          <button type="button" id="later-btn" className="pager-btn" onClick={handleLater}>
            <IconExpandMore size={18} />
            <span>Later connections</span>
          </button>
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
