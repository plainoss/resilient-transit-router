import {
  Link,
  Outlet,
  createRootRoute,
  createRoute,
  createRouter,
  useMatchRoute,
} from '@tanstack/react-router';
import { useEffect, useRef, useState } from 'react';
import { RouteDataProvider, useRouteData } from './context/RouteDataContext';
import { LiveSyncProvider, useLiveSync, useNowMs } from './context/LiveSyncContext';
import { IconBolt } from './components/Icons';
import { useHideOnScroll } from './scrollChrome';
import { ConnectionDetailRoute } from './routes/ConnectionDetailRoute';
import { HotspotsPage } from './routes/HotspotsPage';
import { PlannerPage } from './routes/PlannerPage';
import { TripTrajectoryRoute } from './routes/TripTrajectoryRoute';
import type { PlannerSearch, SortMode, StylePreset, TicketMode, TimeMode, WalkPace } from './types';
import { DEFAULT_FROM, DEFAULT_TO, liveBadgeState, useCompactView } from './utils';

function formatFeedAge(feedTs?: number, nowMs: number = Date.now()): string {
  if (!feedTs) return '';
  const ageSec = Math.max(0, Math.round(nowMs / 1000 - feedTs));
  if (ageSec < 45) return 'just now';
  if (ageSec < 90) return '1m ago';
  if (ageSec < 3600) return `${Math.round(ageSec / 60)}m ago`;
  return `${Math.round(ageSec / 3600)}h ago`;
}

function formatFeedSource(src?: string): string {
  if (!src) return '';
  if (src === 'live:realtime.gtfs.de') return 'GTFS-RT feed';
  if (src === 'live:openboards+siri+gtfs-rt') return 'OpenBoards + SIRI + GTFS-RT';
  if (src === 'live:openboards+siri') return 'OpenBoards + SIRI';
  if (src === 'live:openboards+gtfs-rt') return 'OpenBoards + GTFS-RT';
  if (src === 'live:openboards') return 'DB OpenBoards';
  if (src === 'live:siri+gtfs-rt') return 'SIRI + GTFS-RT';
  if (src === 'live:siri-hasaname') return 'SIRI-ET (has-a.name)';
  if (src.startsWith('live:mobilithek:delfi:')) return 'DELFI-RT';
  if (src.startsWith('live:')) return src.slice(5);
  return src;
}

function RootLayout() {
  const { live, routeData, isRevalidating, refreshRt, clearSim, simOverrides, activeSearch } = useRouteData();
  const {
    connectionState,
    streamMode,
    worldMeta,
    berlinDate,
    refreshFeedback,
    overlayPulseSeq,
  } = useLiveSync();
  const nowMs = useNowMs();
  const [rtOpen, setRtOpen] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [pulsing, setPulsing] = useState(false);
  const liveWrapRef = useRef<HTMLDivElement>(null);
  const compact = useCompactView(720);
  const matchRoute = useMatchRoute();
  const isHotspots = Boolean(matchRoute({ to: '/hotspots' }));
  const savedPlannerSearch = isHotspots ? activeSearch : undefined;
  const { hidden: headerHidden, scrolled: headerScrolled } = useHideOnScroll({
    locked: rtOpen,
    resetKey: isHotspots ? 'hotspots' : 'planner',
  });

  useEffect(() => {
    if (overlayPulseSeq === 0) return;
    setPulsing(true);
    const id = window.setTimeout(() => setPulsing(false), 1150);
    return () => window.clearTimeout(id);
  }, [overlayPulseSeq]);

  const sims = Math.max(live?.simulated_trip_ids?.length || 0, Object.keys(simOverrides).length);
  const ageTxt = formatFeedAge(live?.feed_timestamp, nowMs);
  const routeMatchesView = !activeSearch?.date || !routeData?.date || routeData.date === activeSearch.date;
  const hasForecast =
    routeMatchesView &&
    Boolean(
      routeData?.itineraries?.some(
        (it) => it.metrics?.has_forecast === true || it.forecast_status === 'full'
      )
    );
  const sourceLabel =
    live?.last_refresh_source && live.last_refresh_source !== 'none'
      ? formatFeedSource(live.last_refresh_source)
      : '';
  const liveBadge = liveBadgeState({
    live,
    routeDate: routeData?.date,
    searchDate: activeSearch?.date,
    hasForecast,
    sims,
    nowMs,
    todayISO: berlinDate,
    ageTxt,
    sourceLabel,
  });

  let pillClass =
    liveBadge.kind === 'sim'
      ? 'live-sim'
      : liveBadge.kind === 'stale'
      ? 'live-stale'
      : liveBadge.kind === 'live'
      ? 'live-ok'
      : liveBadge.kind === 'scheduled' || liveBadge.kind === 'forecast_only'
      ? 'live-scheduled'
      : '';
  let pillFullLabel = liveBadge.fullLabel;
  let pillShortLabel = liveBadge.shortLabel;

  if (sims === 0) {
    if (connectionState === 'offline') {
      pillClass = 'live-offline';
      pillFullLabel = 'Offline · saved';
      pillShortLabel = 'Offline';
    } else if (connectionState === 'reconnecting') {
      pillClass = 'live-reconnecting';
      pillFullLabel = 'Reconnecting…';
      pillShortLabel = 'Retry…';
    } else if (
      (isRevalidating || refreshFeedback.kind === 'checking') &&
      liveBadge.kind !== 'scheduled' &&
      liveBadge.kind !== 'forecast_only'
    ) {
      pillClass = 'live-updating';
      pillFullLabel = 'Updating…';
      pillShortLabel = 'Sync…';
    } else if (worldMeta?.degraded && liveBadge.kind === 'live') {
      pillClass = 'live-degraded';
      pillFullLabel = `Degraded · ${liveBadge.fullLabel}`;
      pillShortLabel = 'Degraded';
    }
  }
  if (pulsing && pillClass === 'live-ok') {
    pillClass += ' live-pulse';
  }

  const streamLabel =
    connectionState === 'offline'
      ? 'Offline (cached)'
      : streamMode === 'sse'
      ? connectionState === 'live'
        ? 'SSE live stream'
        : 'SSE reconnecting'
      : streamMode === 'poll'
      ? 'Polling fallback'
      : 'Connecting…';

  const sourceRows: Array<{ label: string; fresh: boolean; ts: number; extra?: string }> = [];
  if (worldMeta?.sources?.gtfs_rt) {
    sourceRows.push({
      label: 'GTFS-RT',
      fresh: worldMeta.sources.gtfs_rt.fresh,
      ts: worldMeta.sources.gtfs_rt.ts,
      extra: worldMeta.sources.gtfs_rt.matched_trips != null ? `${worldMeta.sources.gtfs_rt.matched_trips} trips` : undefined,
    });
  }
  if (worldMeta?.sources?.openboards) {
    sourceRows.push({
      label: 'OpenBoards',
      fresh: worldMeta.sources.openboards.fresh,
      ts: worldMeta.sources.openboards.ts,
      extra: worldMeta.sources.openboards.circuit_open
        ? 'circuit open'
        : worldMeta.sources.openboards.matched_trips != null
        ? `${worldMeta.sources.openboards.matched_trips} trips`
        : undefined,
    });
  }
  if (worldMeta?.sources?.siri) {
    sourceRows.push({
      label: 'SIRI-ET',
      fresh: worldMeta.sources.siri.fresh,
      ts: worldMeta.sources.siri.ts,
      extra: worldMeta.sources.siri.degraded
        ? 'degraded'
        : worldMeta.sources.siri.matched_trips != null
        ? `${worldMeta.sources.siri.matched_trips} trips`
        : undefined,
    });
  }

  useEffect(() => {
    if (!rtOpen) return;
    const onDown = (e: PointerEvent) => {
      if (liveWrapRef.current && !liveWrapRef.current.contains(e.target as Node)) {
        setRtOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setRtOpen(false);
    };
    document.addEventListener('pointerdown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [rtOpen]);

  return (
    <div className="app-shell">
      <header
        className={`topbar${headerScrolled ? ' is-scrolled' : ''}${headerHidden ? ' is-hidden' : ''}${rtOpen ? ' has-popover-open' : ''}`}
      >
        <div className="container topbar-inner">
          <div className="brand-nav">
            <Link
              to="/"
              search={savedPlannerSearch ? () => savedPlannerSearch : undefined}
              className="brand-link"
              aria-label="Resilient Rail home"
            >
              <span className="brand-mark" aria-hidden="true">
                <IconBolt size={18} />
              </span>
              <strong className="brand-text">Resilient Rail</strong>
            </Link>
            <nav className="top-nav" aria-label="Primary">
              <Link
                to="/"
                search={savedPlannerSearch ? () => savedPlannerSearch : undefined}
                className={`nav-link ${!isHotspots ? 'active' : ''}`}
                aria-current={!isHotspots ? 'page' : undefined}
              >
                Planner
              </Link>
              <Link
                to="/hotspots"
                className={`nav-link ${isHotspots ? 'active' : ''}`}
                aria-current={isHotspots ? 'page' : undefined}
              >
                Hotspots
              </Link>
            </nav>
          </div>

          <div className="live-wrap" ref={liveWrapRef}>
            <button
              type="button"
              id="live-badge"
              className={`live-pill md-assist-chip ${pillClass}`}
              aria-expanded={rtOpen}
              onClick={() => setRtOpen((v) => !v)}
            >
              <span className="live-dot" aria-hidden="true" />
              <span className={compact ? 'live-label-short' : 'live-label-full'}>
                {compact ? pillShortLabel : pillFullLabel}
              </span>
            </button>

            {rtOpen && (
              <div className="live-popover" role="dialog" aria-label="Real-time feed status">
                <div className={liveBadge.isStale ? 'live-stale-note' : 'muted'}>
                  {liveBadge.popoverSummary}
                </div>
                {sourceRows.length > 0 && (
                  <div className="live-popover-sources">
                    {sourceRows.map((sr) => (
                      <div key={sr.label} className="live-source-row">
                        <span>
                          <span className={`live-source-dot ${sr.fresh ? 'is-fresh' : 'is-stale'}`} aria-hidden="true" />
                          {sr.label}
                        </span>
                        <span className="muted">
                          {sr.ts > 0 ? formatFeedAge(sr.ts, nowMs) : '—'}
                          {sr.extra ? ` · ${sr.extra}` : ''}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
                <div className="live-popover-meta">
                  {streamLabel}
                  {worldMeta?.berlin_date ? ` · Berlin ${worldMeta.berlin_date}` : ''}
                </div>
                {refreshFeedback.kind !== 'idle' && refreshFeedback.message && (
                  <div className={`live-refresh-feedback${refreshFeedback.kind === 'failed' ? ' is-warn' : ''}`}>
                    {refreshFeedback.message}
                  </div>
                )}
                <div className="live-popover-actions">
                  <button
                    type="button"
                    id="refresh-rt-btn"
                    className="btn btn-tonal btn-sm"
                    disabled={refreshing || refreshFeedback.kind === 'checking'}
                    onClick={async () => {
                      setRefreshing(true);
                      try {
                        await refreshRt();
                      } finally {
                        setRefreshing(false);
                      }
                    }}
                  >
                    {refreshing || refreshFeedback.kind === 'checking' ? 'Checking…' : 'Refresh feed'}
                  </button>
                  {sims > 0 && (
                    <button
                      type="button"
                      id="clear-sim-btn"
                      className="btn btn-danger-outline btn-sm"
                      onClick={() => clearSim()}
                    >
                      Clear sim
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      <main className="container main-content">
        <div key={isHotspots ? 'hotspots' : 'planner'} className="route-stage">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

const rootRoute = createRootRoute({
  component: () => (
    <LiveSyncProvider>
      <RouteDataProvider>
        <RootLayout />
      </RouteDataProvider>
    </LiveSyncProvider>
  ),
});

function validatePlannerSearch(raw: Record<string, unknown>): PlannerSearch {
  const str = (k: string) => (typeof raw[k] === 'string' && raw[k] ? (raw[k] as string) : undefined);
  const num = (k: string) => {
    const v = Number(raw[k]);
    return raw[k] != null && raw[k] !== '' && Number.isFinite(v) ? v : undefined;
  };
  const bool = (k: string) =>
    raw[k] === true || raw[k] === 'true' ? true : raw[k] === false || raw[k] === 'false' ? false : undefined;

  const tm = str('timeMode');
  const mode = str('mode');
  const style = str('style');
  const sort = str('sort');
  const paceRaw = str('pace');
  const walkNum = num('walk');
  const pace: WalkPace | undefined =
    paceRaw === 'fast' || paceRaw === 'normal' || paceRaw === 'relaxed3' || paceRaw === 'relaxed5'
      ? paceRaw
      : walkNum != null && walkNum < 0
      ? 'fast'
      : walkNum != null && walkNum >= 5
      ? 'relaxed5'
      : walkNum != null && walkNum > 0
      ? 'relaxed3'
      : undefined;

  const transfersRaw = num('transfers') ?? num('max_transfers');
  const transfers =
    transfersRaw != null && Number.isInteger(transfersRaw) && transfersRaw >= 0 && transfersRaw <= 8
      ? transfersRaw
      : undefined;

  return {
    from: str('from') || DEFAULT_FROM,
    to: str('to') || DEFAULT_TO,
    date: str('date'),
    time: str('time'),
    timeMode: tm === 'arr' ? ('arr' as TimeMode) : undefined,
    mode: mode === 'sparpreis' || mode === 'regional' || mode === 'flex' ? (mode as TicketMode) : undefined,
    transfers,
    walk: walkNum,
    pace,
    style: style === 'fast' || style === 'balanced' || style === 'safe' ? (style as StylePreset) : undefined,
    theta: num('theta'),
    miss: num('miss'),
    sort: sort === 'best' ? ('best' as SortMode) : undefined,
    pareto: bool('pareto'),
    fastest: bool('fastest'),
    chart: bool('chart'),
    shadows: bool('shadows'),
    winStart: num('winStart'),
    winSpan: num('winSpan'),
    sim: str('sim'),
  };
}

export const plannerLayoutRoute = createRoute({
  getParentRoute: () => rootRoute,
  id: '_planner',
  validateSearch: validatePlannerSearch,
  component: PlannerPage,
});

export const plannerIndexRoute = createRoute({
  getParentRoute: () => plannerLayoutRoute,
  path: '/',
  component: () => null,
});

export const connectionRoute = createRoute({
  getParentRoute: () => plannerLayoutRoute,
  path: 'connection/$depId',
  component: ConnectionDetailRoute,
});

export const tripRoute = createRoute({
  getParentRoute: () => connectionRoute,
  path: 'trip/$tripId',
  component: TripTrajectoryRoute,
});

export const hotspotsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: '/hotspots',
  component: HotspotsPage,
});

const routeTree = rootRoute.addChildren([
  plannerLayoutRoute.addChildren([plannerIndexRoute, connectionRoute.addChildren([tripRoute])]),
  hotspotsRoute,
]);

function NotFoundPage() {
  return (
    <section className="card not-found-card" aria-labelledby="not-found-title">
      <h1 id="not-found-title">Page not found</h1>
      <p className="muted">We couldn&apos;t find that page. Head back to the trip planner to search connections.</p>
      <div className="empty-state-actions">
        <Link to="/" className="btn btn-primary btn-sm">
          Back to Planner
        </Link>
        <Link to="/hotspots" className="btn btn-tonal btn-sm">
          View Hotspots
        </Link>
      </div>
    </section>
  );
}

export const router = createRouter({
  routeTree,
  defaultPreload: 'intent',
  scrollRestoration: true,
  defaultNotFoundComponent: NotFoundPage,
});

declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router;
  }
}
