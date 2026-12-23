import { useEffect, useMemo, useRef, useState } from 'react';
import { IconClose, IconExpandMore, IconSearch } from '../components/Icons';
import type { BottleneckRow } from '../types';
import { matchesStationFilter } from '../utils';

type HotspotSortKey = 'avg_added_delay' | 'avg_delay' | 'p_gt15' | 'cancel_rate';

const BOTTLENECK_THRESHOLDS = [2000, 200, 50, 10, 1] as const;

export function HotspotsPage() {
  const [rows, setRows] = useState<BottleneckRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [sortBy, setSortBy] = useState<HotspotSortKey>('avg_added_delay');
  const [minEventsUsed, setMinEventsUsed] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const fetchRows = () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setErr(null);
    setMinEventsUsed(null);
    (async () => {
      for (const minEvents of BOTTLENECK_THRESHOLDS) {
        const r = await fetch(`/api/bottlenecks?limit=50&min_events=${minEvents}`, {
          signal: controller.signal,
        });
        if (!r.ok) throw new Error('load_failed');
        const d: BottleneckRow[] = await r.json();
        if (Array.isArray(d) && d.length > 0) {
          return { rows: d, minEvents };
        }
      }
      return { rows: [] as BottleneckRow[], minEvents: null as number | null };
    })()
      .then(({ rows: nextRows, minEvents }) => {
        if (controller.signal.aborted) return;
        setRows(nextRows);
        setMinEventsUsed(minEvents);
      })
      .catch((e: unknown) => {
        if (controller.signal.aborted || (e instanceof Error && e.name === 'AbortError')) return;
        setErr("Couldn't load delay hotspots.");
      })
      .finally(() => {
        if (abortRef.current === controller) {
          setLoading(false);
        }
      });
  };

  useEffect(() => {
    fetchRows();
    return () => {
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, []);

  const filtered = useMemo(() => {
    const list = query.trim() ? rows.filter((r) => matchesStationFilter(r.name, query)) : rows;
    return [...list].sort((a, b) => b[sortBy] - a[sortBy]);
  }, [rows, query, sortBy]);

  const maxAdded = Math.max(0.4, ...rows.map((r) => r.avg_added_delay));

  return (
    <section className="card hotspots-card">
      <div className="hotspots-head">
        <div>
          <h2>German rail delay hotspots</h2>
          <p className="muted">
            {minEventsUsed != null && minEventsUsed < 2000
              ? `Stations ranked by incremental delay added per train (n ≥ ${minEventsUsed.toLocaleString()} events, live rolling window).`
              : 'Stations ranked by incremental delay added per train (n ≥ 2,000 events, DB IRIS archive). Spillover (ρ) measures multi-train delay propagation.'}
          </p>
        </div>

        <div className="hotspots-controls">
          <div className="md-search-pill">
            <IconSearch size={18} className="md-search-leading" />
            <input
              type="text"
              inputMode="search"
              className="hotspots-filter-input"
              placeholder="Filter stations…"
              aria-label="Filter stations"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button
                type="button"
                className="input-clear-btn"
                aria-label="Clear filter"
                onClick={() => setQuery('')}
              >
                <IconClose size={16} />
              </button>
            )}
          </div>
          <div className="hotspots-select-wrap">
            <select
              className="hotspots-sort-select"
              aria-label="Sort hotspots by"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as HotspotSortKey)}
            >
              <option value="avg_added_delay">Sort: Added delay</option>
              <option value="avg_delay">Sort: Avg delay</option>
              <option value="p_gt15">Sort: &gt;15m late</option>
              <option value="cancel_rate">Sort: Cancel rate</option>
            </select>
            <IconExpandMore size={18} className="hotspots-select-chevron" />
          </div>
        </div>
      </div>

      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {!loading && !err ? `${filtered.length} ${filtered.length === 1 ? 'station' : 'stations'} shown.` : ''}
      </div>

      <div className="live-region-alert" role="alert" aria-live="assertive">
        {!loading && err && (
          <div className="empty-state">
            <p className="muted">{err}</p>
            <button type="button" className="btn btn-tonal btn-sm" onClick={fetchRows}>
              Try again
            </button>
          </div>
        )}
      </div>

      {loading ? (
        <>
          <span className="sr-only">Loading hotspots…</span>
          <div className="hotspot-cards" aria-hidden="true">
            {Array.from({ length: 6 }).map((_, i) => (
              <div key={i} className="hotspot-card-row skeleton-card">
                <div className="skeleton-line skeleton-title" />
                <div className="skeleton-line skeleton-sub" />
              </div>
            ))}
          </div>
          <div className="table-wrapper" aria-hidden="true">
            <table>
              <thead>
                <tr>
                  <th className="num-col">#</th>
                  <th>Station</th>
                  <th className="num-col">Added delay</th>
                  <th className="num-col">Avg delay</th>
                  <th className="num-col">&gt;5m late</th>
                  <th className="num-col">&gt;15m late</th>
                  <th className="num-col">Cancel rate</th>
                  <th className="num-col">Spillover</th>
                  <th className="num-col">Events</th>
                </tr>
              </thead>
              <tbody>
                {Array.from({ length: 8 }).map((_, i) => (
                  <tr key={i}>
                    <td colSpan={9}>
                      <div className="skeleton-line skeleton-row" />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : err ? null : filtered.length === 0 ? (
        <div className="empty-state">
          <p className="muted">
            {query ? `No stations match “${query}”.` : 'No delay hotspot data available right now.'}
          </p>
          {query && (
            <button type="button" className="btn btn-tonal btn-sm" onClick={() => setQuery('')}>
              Clear filter
            </button>
          )}
        </div>
      ) : (
        <>
          {/* Mobile ranked cards (<= 720px) */}
          <div className="hotspot-cards">
            {filtered.map((r, idx) => {
              const p15 = r.p_gt15 * 100;
              const cr = r.cancel_rate * 100;
              return (
                <article key={r.station_key} className="hotspot-card-row">
                  <div className="hotspot-card-top">
                    <span className="hotspot-rank">#{idx + 1}</span>
                    <strong className="hotspot-name">{r.name}</strong>
                    <span className="badge badge-mid">+{r.avg_added_delay.toFixed(2)}m</span>
                  </div>
                  <div className="hotspot-stats-grid">
                    <div>
                      <span className="muted">Avg</span>
                      <strong>+{r.avg_delay.toFixed(1)}m</strong>
                    </div>
                    <div>
                      <span className="muted">&gt;15m late</span>
                      <strong style={p15 >= 20 ? { color: 'var(--bad)' } : undefined}>{p15.toFixed(1)}%</strong>
                    </div>
                    <div>
                      <span className="muted">Cancel</span>
                      <strong style={cr >= 6 ? { color: 'var(--bad)' } : undefined}>{cr.toFixed(1)}%</strong>
                    </div>
                    <div>
                      <span className="muted">Spillover</span>
                      <strong>
                        {r.rho.toFixed(2)} · {r.n_events >= 1000 ? `${(r.n_events / 1000).toFixed(1)}k` : r.n_events}
                      </strong>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>

          {/* Desktop semantic sortable table (> 720px) */}
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="German rail delay hotspots">
            <table>
              <thead>
                <tr>
                  <th className="num-col">#</th>
                  <th>Station</th>
                  <th className="num-col" aria-sort={sortBy === 'avg_added_delay' ? 'descending' : 'none'}>
                    <button type="button" className="th-sort-btn" onClick={() => setSortBy('avg_added_delay')}>
                      <span>Added delay</span>
                      {sortBy === 'avg_added_delay' && <IconExpandMore size={15} />}
                    </button>
                  </th>
                  <th className="num-col" aria-sort={sortBy === 'avg_delay' ? 'descending' : 'none'}>
                    <button type="button" className="th-sort-btn" onClick={() => setSortBy('avg_delay')}>
                      <span>Avg delay</span>
                      {sortBy === 'avg_delay' && <IconExpandMore size={15} />}
                    </button>
                  </th>
                  <th className="num-col">&gt;5m late</th>
                  <th className="num-col" aria-sort={sortBy === 'p_gt15' ? 'descending' : 'none'}>
                    <button type="button" className="th-sort-btn" onClick={() => setSortBy('p_gt15')}>
                      <span>&gt;15m late</span>
                      {sortBy === 'p_gt15' && <IconExpandMore size={15} />}
                    </button>
                  </th>
                  <th className="num-col" aria-sort={sortBy === 'cancel_rate' ? 'descending' : 'none'}>
                    <button type="button" className="th-sort-btn" onClick={() => setSortBy('cancel_rate')}>
                      <span>Cancel rate</span>
                      {sortBy === 'cancel_rate' && <IconExpandMore size={15} />}
                    </button>
                  </th>
                  <th className="num-col" title="Multi-train spillover correlation (ρ)">
                    Spillover
                  </th>
                  <th className="num-col">Events</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((r, idx) => {
                  const pctBar = Math.min(100, Math.round((r.avg_added_delay / maxAdded) * 100));
                  const p15 = r.p_gt15 * 100;
                  const cr = r.cancel_rate * 100;
                  return (
                    <tr key={r.station_key}>
                      <td className="num-col muted">{idx + 1}</td>
                      <td>
                        <strong>{r.name}</strong>
                      </td>
                      <td className="num-col">
                        <div className="added-cell">
                          <span className="added-bar-track" aria-hidden="true">
                            <span className="added-bar-fill" style={{ width: `${pctBar}%` }} />
                          </span>
                          <span>+{r.avg_added_delay.toFixed(2)}m</span>
                        </div>
                      </td>
                      <td className="num-col">+{r.avg_delay.toFixed(1)}m</td>
                      <td className="num-col">{(r.p_gt5 * 100).toFixed(1)}%</td>
                      <td className="num-col" style={p15 >= 20 ? { color: 'var(--bad)', fontWeight: 600 } : undefined}>
                        {p15.toFixed(1)}%
                      </td>
                      <td className="num-col" style={cr >= 6 ? { color: 'var(--bad)', fontWeight: 600 } : undefined}>
                        {cr.toFixed(2)}%
                      </td>
                      <td className="num-col">{r.rho.toFixed(2)}</td>
                      <td className="num-col muted">{r.n_events.toLocaleString()}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
