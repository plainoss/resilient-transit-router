import { getRouteApi, useCanGoBack, useNavigate, useRouter } from '@tanstack/react-router';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  IconArrowBack,
  IconCheck,
  IconClose,
  IconExpandLess,
  IconExpandMore,
  IconWarning,
} from '../components/Icons';
import { LedgerTimeCells } from '../components/LedgerStopCells';
import { useRouteData } from '../context/RouteDataContext';
import type { TripTrajectoryResponse } from '../types';
import {
  classifyTransitProduct,
  fmtDbStatus,
  fmtFeedFreshness,
  fmtTime,
  formatTrainLabel,
  ledgerColumnLabels,
  legDbArrDelay,
  legDbDepDelay,
  legEstArrDelay,
  legEstDepDelay,
  productColors,
  shortHubName,
  todayLocalISO,
} from '../utils';

const routeApi = getRouteApi('/_planner/connection/$depId/trip/$tripId');

export function TripTrajectoryRoute() {
  const { depId, tripId } = routeApi.useParams();
  const search = routeApi.useSearch();
  const router = useRouter();
  const canGoBack = useCanGoBack();
  const navigate = useNavigate();
  const { routeData, live, simParam, rtRefreshSeq } = useRouteData();
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 10_000);
    return () => window.clearInterval(id);
  }, []);
  const [trajectory, setTrajectory] = useState<TripTrajectoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [retrySeq, setRetrySeq] = useState(0);
  const [showUpstream, setShowUpstream] = useState(false);
  const [showOnward, setShowOnward] = useState(false);
  const [expandedStopSeq, setExpandedStopSeq] = useState<number | null>(null);
  const backBtnRef = useRef<HTMLButtonElement>(null);

  const it = (routeData?.itineraries || []).find((x) => x.id === depId) || null;
  const leg = it?.legs.find((l) => l.trip_id === tripId) || null;
  const date = search.date || todayLocalISO();
  const isFutureDate = date > todayLocalISO();
  const hasAnyStopLive = (trajectory?.stops || []).some(
    (s) => s.live_arr_delay_min != null || s.live_dep_delay_min != null || s.live_delay_min != null || s.live_canceled
  );
  const freshnessLabel = isFutureDate && !hasAnyStopLive ? null : fmtFeedFreshness(live?.feed_timestamp, nowMs);

  useEffect(() => {
    backBtnRef.current?.focus();
  }, [tripId]);

  const prevTripKeyRef = useRef<string>('');
  useEffect(() => {
    let active = true;
    const tripKey = `${tripId}|${date}|${leg?.from_id || ''}|${leg?.to_id || ''}|${simParam}`;
    const isFreshTrip = prevTripKeyRef.current !== tripKey;
    prevTripKeyRef.current = tripKey;
    if (isFreshTrip) {
      setLoading(true);
      setErrMsg(null);
      setShowUpstream(false);
      setShowOnward(false);
      setExpandedStopSeq(null);
    }
    const qs = new URLSearchParams({ trip_id: tripId, date });
    if (leg?.from_id) qs.set('from_id', leg.from_id);
    if (leg?.to_id) qs.set('to_id', leg.to_id);
    if (simParam) qs.set('sim', simParam);
    fetch(`/api/trip?${qs.toString()}`, { cache: 'no-store' })
      .then(async (res) => {
        if (!res.ok) throw new Error('load_failed');
        return res.json();
      })
      .then((d: TripTrajectoryResponse) => {
        if (active) {
          setTrajectory(d);
          setErrMsg(null);
        }
      })
      .catch(() => {
        if (active && isFreshTrip) setErrMsg("Couldn't load stop sequence.");
      })
      .finally(() => {
        if (active && isFreshTrip) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [tripId, date, leg?.from_id, leg?.to_id, simParam, retrySeq, live?.feed_timestamp, live?.openboards_overlay_ts, rtRefreshSeq]);

  const handleBackToItinerary = useCallback(() => {
    if (canGoBack) {
      router.history.back();
    } else {
      navigate({ to: '/connection/$depId', params: { depId }, search: () => search, resetScroll: false });
    }
  }, [canGoBack, router, navigate, depId, search]);

  const handleCloseModal = useCallback(() => {
    navigate({ to: '/', search: () => search, resetScroll: false });
  }, [navigate, search]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        handleBackToItinerary();
      }
    };
    window.addEventListener('keydown', onKey, { capture: true });
    return () => window.removeEventListener('keydown', onKey, { capture: true });
  }, [handleBackToItinerary]);

  const stops = trajectory?.stops || [];
  const skippedStops = stops.filter((s) => s.live_canceled);
  const isAllStopsSkipped = !trajectory?.live_canceled && stops.length > 0 && skippedStops.length >= stops.length;
  const hasPartialBypass = !trajectory?.live_canceled && skippedStops.length > 0 && !isAllStopsSkipped;
  const upstreamStops = stops.filter((s) => s.segment === 'upstream');
  const riddenStops = stops.filter((s) => s.segment === 'ridden');
  const onwardStops = stops.filter((s) => s.segment === 'onward');

  const visibleStops = [
    ...(showUpstream ? upstreamStops : []),
    ...riddenStops,
    ...(showOnward ? onwardStops : []),
  ];

  const renderStopRow = (st: (typeof stops)[number], idx: number) => {
    const isBoard = riddenStops[0]?.seq === st.seq;
    const isAlight = riddenStops[riddenStops.length - 1]?.seq === st.seq;
    const isOrigin = stops[0]?.seq === st.seq;
    const isTerminus = stops[stops.length - 1]?.seq === st.seq;
    const isExpanded = expandedStopSeq === st.seq && !st.live_canceled;

    type StopEvent = {
      kind: 'arr' | 'dep';
      schedMin: number;
      expDelayRaw: number;
      liveDelay: number | null;
    };

    // Keep boarding/alighting endpoints strictly consistent with the Connection Detail ledger
    const arrEv: StopEvent = isAlight && leg
      ? {
          kind: 'arr',
          schedMin: leg.arr_min,
          expDelayRaw: legEstArrDelay(leg),
          liveDelay: legDbArrDelay(leg),
        }
      : {
          kind: 'arr',
          schedMin: st.arr_min,
          expDelayRaw: st.expected_arr_delay_min ?? (st.live_arr_delay_min != null ? st.live_arr_delay_min : st.expected_delay_min ?? 0),
          liveDelay: st.live_arr_delay_min !== undefined ? st.live_arr_delay_min : st.live_delay_min,
        };
    const depEv: StopEvent = isBoard && leg
      ? {
          kind: 'dep',
          schedMin: leg.dep_min,
          expDelayRaw: legEstDepDelay(leg),
          liveDelay: legDbDepDelay(leg),
        }
      : {
          kind: 'dep',
          schedMin: st.dep_min,
          expDelayRaw: st.expected_dep_delay_min ?? (st.live_dep_delay_min != null ? st.live_dep_delay_min : st.expected_delay_min ?? 0),
          liveDelay: st.live_dep_delay_min !== undefined ? st.live_dep_delay_min : st.live_delay_min,
        };

    const events: StopEvent[] = isTerminus
      ? [arrEv]
      : isOrigin || isBoard
      ? [depEv]
      : [arrEv, depEv];

    const legColor = leg
      ? productColors(classifyTransitProduct(leg.route_short, leg.train_cat)).stroke
      : trajectory
      ? productColors(classifyTransitProduct(trajectory.route_short, trajectory.train_cat)).stroke
      : 'var(--md-sys-color-primary)';

    const renderEventLine = (ev: StopEvent, showStationLine: boolean, isFirstLine: boolean) => {
      const dbRaw = ev.liveDelay != null ? Math.max(0, Math.round(ev.liveDelay)) : null;
      const effArr = arrEv.liveDelay != null ? arrEv.schedMin + Math.round(arrEv.liveDelay) : arrEv.schedMin;
      const effDep = depEv.liveDelay != null ? depEv.schedMin + Math.round(depEv.liveDelay) : depEv.schedMin;
      const dwell =
        arrEv.liveDelay != null || depEv.liveDelay != null
          ? Math.max(0, effDep - effArr)
          : Math.max(0, st.dep_min - st.arr_min);
      return (
        <div key={ev.kind} className="trip-ev-grid">
          <LedgerTimeCells
            kind={ev.kind}
            schedMin={ev.schedMin}
            estDelayRaw={ev.expDelayRaw}
            dbDelayRaw={dbRaw}
            canceled={st.live_canceled}
          />
          <span className="trip-spine-cell" aria-hidden="true">
            {isFirstLine && <span className="trip-stop-dot" />}
          </span>
          {showStationLine ? (
            <span className="trip-stop-head">
              <span className="trip-stop-name">
                <span>{st.station_name}</span>
                {isBoard && <span className="badge badge-brand">Board</span>}
                {isAlight && <span className="badge badge-neutral">Get off</span>}
                {st.track && (
                  <span
                    className={`gl-pill${st.track_changed ? ' is-changed' : ''}`}
                    title={st.track_changed ? 'Platform changed' : undefined}
                    aria-label={st.track_changed ? `Platform changed to track ${st.track}` : undefined}
                  >
                    Gl. {st.track}
                    {st.track_changed && <span aria-hidden="true"> ⇄</span>}
                  </span>
                )}
                {!st.live_canceled && st.is_bottleneck_hub && st.avg_added_delay >= 0.08 && (
                  <span className="trip-hub-note" title="Historical average delay added at this hub">
                    +{st.avg_added_delay.toFixed(1)}m hub
                  </span>
                )}
              </span>
            </span>
          ) : (
            <span className="trip-stop-dwell muted">
              {dwell > 0 ? `${dwell}m dwell` : 'brief stop'}
            </span>
          )}
        </div>
      );
    };

    const fmtCmpLine = (ev: StopEvent) => {
      const expDelayMin = Math.max(0, Math.round(ev.expDelayRaw));
      const estMin = ev.schedMin + expDelayMin;
      const dbRaw = ev.liveDelay != null ? Math.max(0, Math.round(ev.liveDelay)) : null;
      return (
        <span key={ev.kind}>
          <strong>{ev.kind === 'arr' ? 'Arr' : 'Dep'}</strong> Sched {fmtTime(ev.schedMin)} ·{' '}
          {dbRaw != null
            ? `DB ${fmtTime(ev.schedMin + dbRaw)} (${fmtDbStatus(dbRaw)})`
            : 'no DB'}{' '}
          · Est ~{fmtTime(estMin)} ({fmtDbStatus(expDelayMin)})
        </span>
      );
    };

    return (
      <div
        key={`${st.seq}-${st.station_id}-${idx}`}
        style={{ '--trip-spine-c': legColor } as React.CSSProperties}
        className={`trip-stop-wrap seg-${st.segment} ${isBoard ? 'is-board' : ''} ${isAlight ? 'is-alight' : ''} ${st.live_canceled ? 'is-skipped' : ''}`}
      >
        <button
          type="button"
          className={`trip-stop-row trip-stop-ledger seg-${st.segment} ${isBoard ? 'is-board' : ''} ${isAlight ? 'is-alight' : ''} ${st.live_canceled ? 'is-skipped' : ''} ${isExpanded ? 'is-expanded' : ''}`}
          aria-expanded={st.live_canceled ? undefined : isExpanded}
          onClick={() => {
            if (!st.live_canceled) {
              setExpandedStopSeq((v) => (v === st.seq ? null : st.seq));
            }
          }}
        >
          {events.map((ev, eIdx) => renderEventLine(ev, eIdx === 0, eIdx === 0))}
          {st.live_canceled && (
            <span className="trip-stop-canceled-row">
              <span className="badge badge-bad">
                {trajectory?.live_canceled ? 'Canceled' : 'Skipped / bypassed'}
              </span>
            </span>
          )}
        </button>

        {isExpanded && (
          <div className="trip-cmp-rail">
            {events.map(fmtCmpLine)}
          </div>
        )}
      </div>
    );
  };

  return (
    <div id="trip-subview" className="trip-subview">
      <header className="detail-modal-head trip-subview-head">
        <button
          ref={backBtnRef}
          type="button"
          className="btn btn-tonal btn-sm trip-back-pill"
          onClick={handleBackToItinerary}
        >
          <IconArrowBack size={16} />
          <span>Back to itinerary</span>
        </button>
        <div className="detail-modal-title-wrap">
          {(() => {
            const rShort = formatTrainLabel(
              trajectory?.route_short || leg?.route_short || tripId,
              trajectory?.train_cat || leg?.train_cat
            );
            const prod = productColors(classifyTransitProduct(rShort, trajectory?.train_cat || leg?.train_cat));
            return (
              <h3 id="trip-modal-title" className="trip-title-row">
                <span className="db-trip-pill" style={{ background: prod.bg, color: prod.fg }}>
                  {rShort}
                </span>
              </h3>
            );
          })()}
          <div id="trip-modal-sub" className="muted">
            {trajectory
              ? `${shortHubName(trajectory.origin_name)} → ${shortHubName(trajectory.terminus_name)} (${trajectory.total_stops} stops)`
              : leg
              ? `${fmtTime(leg.dep_min)} ${shortHubName(leg.from_name)} → ${fmtTime(leg.arr_min)} ${shortHubName(leg.to_name)}`
              : 'Loading stop sequence…'}
            {freshnessLabel ? ` · ${freshnessLabel}` : ''}
          </div>
        </div>
        <button
          id="trip-modal-close"
          type="button"
          className="btn-icon-standard detail-close-btn"
          aria-label="Close connection details"
          onClick={handleCloseModal}
        >
          <IconClose size={20} />
        </button>
      </header>

      {it && it.legs.length > 1 && (
        <div id="trip-modal-legs" className="trip-modal-legs">
          {it.legs.map((lg, idx) => (
            <button
              key={lg.trip_id + idx}
              type="button"
              className="win-btn md-filter-chip"
              data-trip-leg-tab={idx}
              aria-pressed={lg.trip_id === tripId}
              onClick={() =>
                navigate({
                  to: '/connection/$depId/trip/$tripId',
                  params: { depId, tripId: lg.trip_id },
                  search: () => search,
                  replace: true,
                })
              }
            >
              {lg.trip_id === tripId && <IconCheck size={15} />}
              <span>{formatTrainLabel(lg.route_short, lg.train_cat)}</span>
            </button>
          ))}
        </div>
      )}

      <div id="trip-modal-body" className="trip-modal-body">
        {(trajectory?.live_canceled || isAllStopsSkipped) && (
          <div className="status-banner status-banner-bad" style={{ marginBottom: '0.75rem' }}>
            <IconWarning size={16} />
            <strong>
              {trajectory?.live_canceled
                ? 'This train is marked canceled in live feeds.'
                : `Full cancellation: all ${stops.length} stops skipped / canceled.`}
            </strong>
          </div>
        )}
        {hasPartialBypass && (
          <div className="status-banner" style={{ marginBottom: '0.75rem' }}>
            <IconWarning size={16} />
            <span>
              <strong>Partial diversion:</strong> {skippedStops.length} of {stops.length} stops skipped / bypassed.
            </span>
          </div>
        )}

        <div className="live-region-alert" role="alert" aria-live="assertive">
          {!loading && errMsg && (
            <div className="empty-state">
              <p className="muted">{errMsg}</p>
              <button type="button" className="btn btn-tonal btn-sm" onClick={() => setRetrySeq((n) => n + 1)}>
                Try again
              </button>
            </div>
          )}
        </div>

        {loading && (
          <div className="trip-stop-list" aria-busy="true">
            <span className="sr-only">Loading stop sequence…</span>
            {Array.from({ length: 6 }).map((_, i) => (
              <div key={i} className="skeleton-stop-row" aria-hidden="true">
                <span className="skeleton-line skeleton-time" />
                <span className="skeleton-line skeleton-est" />
                <span className="trip-spine-cell">
                  <span className="trip-stop-dot" />
                </span>
                <span className="skeleton-line skeleton-station" />
              </div>
            ))}
          </div>
        )}

        {!loading && trajectory && (
          <>
            {stops.length > 0 && (() => {
              const hasAnyLiveStop = stops.some(
                (st) => st.live_dep_delay_min != null || st.live_arr_delay_min != null || st.live_canceled
              );
              const stopLabels = ledgerColumnLabels(hasAnyLiveStop);
              return (
                <div className="trip-stops-head trip-stops-head-ledger" aria-label="Stop table columns">
                  <span className="ledger-col-hdr">{stopLabels.leftCol}</span>
                  <span className="ledger-col-hdr">Est</span>
                  <span aria-hidden="true" />
                  <span>Stop (arr / dep)</span>
                </div>
              );
            })()}
            <div className="trip-stop-list">
              {upstreamStops.length > 0 && (
                <button
                  type="button"
                  className="trip-collapse-btn"
                  aria-expanded={showUpstream}
                  onClick={() => setShowUpstream((v) => !v)}
                >
                  {showUpstream ? <IconExpandMore size={18} /> : <IconExpandLess size={18} />}
                  <span>
                    {showUpstream
                      ? `Hide ${upstreamStops.length} earlier ${upstreamStops.length === 1 ? 'stop' : 'stops'}`
                      : `${upstreamStops.length} earlier ${upstreamStops.length === 1 ? 'stop' : 'stops'} from ${trajectory.origin_name}`}
                  </span>
                </button>
              )}

              <div className="trip-stop-rows">
                {visibleStops.map(renderStopRow)}
              </div>

              {onwardStops.length > 0 && (
                <button
                  type="button"
                  className="trip-collapse-btn"
                  aria-expanded={showOnward}
                  onClick={() => setShowOnward((v) => !v)}
                >
                  {showOnward ? <IconExpandLess size={18} /> : <IconExpandMore size={18} />}
                  <span>
                    {showOnward
                      ? `Hide ${onwardStops.length} onward ${onwardStops.length === 1 ? 'stop' : 'stops'}`
                      : `${onwardStops.length} onward ${onwardStops.length === 1 ? 'stop' : 'stops'} to ${trajectory.terminus_name}`}
                  </span>
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
