import { useEffect, useRef, useState } from 'react';
import { useRouteData } from '../context/RouteDataContext';
import type { PlannerSearch, StationSearchItem, StylePreset, TicketMode, TimeMode, WalkPace } from '../types';
import {
  DEFAULT_FROM,
  DEFAULT_TO,
  POPULAR_ROUTES,
  STYLE_PARAMS,
  displayEndpointName,
  effectiveStyleParams,
  fmtShortTime,
  isRawStationId,
  parseHHMM,
  shortHubName,
  todayLocalISO,
} from '../utils';
import {
  IconCheck,
  IconClose,
  IconExpandMore,
  IconSearch,
  IconSwapHoriz,
  IconSwapVert,
  IconTune,
} from './Icons';

interface SearchBarProps {
  search: PlannerSearch;
  compact: boolean;
  hasResults: boolean;
  onUpdateSearch: (patch: Partial<PlannerSearch>) => void;
  onOptionsOpenChange?: (open: boolean) => void;
}

function useStationAutocomplete() {
  const [items, setItems] = useState<StationSearchItem[]>([]);
  const [hasSearched, setHasSearched] = useState(false);
  const [loading, setLoading] = useState(false);
  const timerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const reset = () => {
    if (timerRef.current) window.clearTimeout(timerRef.current);
    abortRef.current?.abort();
    abortRef.current = null;
    setItems([]);
    setHasSearched(false);
    setLoading(false);
  };

  const query = (q: string) => {
    if (timerRef.current) window.clearTimeout(timerRef.current);
    abortRef.current?.abort();
    abortRef.current = null;
    const trimmed = q.trim();
    if (trimmed.length < 2) {
      setItems([]);
      setHasSearched(false);
      setLoading(false);
      return;
    }
    setLoading(true);
    setHasSearched(false);
    timerRef.current = window.setTimeout(async () => {
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        const res = await fetch(`/api/stations?q=${encodeURIComponent(trimmed)}&limit=8`, {
          signal: controller.signal,
        });
        if (res.ok) {
          const data = await res.json();
          setItems(Array.isArray(data) ? data : []);
        } else {
          setItems([]);
        }
        setHasSearched(true);
      } catch (err) {
        if ((err as { name?: string })?.name === 'AbortError') return;
        setItems([]);
        setHasSearched(true);
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
          setLoading(false);
        }
      }
    }, 140);
  };

  return { items, setItems, hasSearched, loading, reset, query };
}

export function SearchBar({ search, compact, hasResults, onUpdateSearch, onOptionsOpenChange }: SearchBarProps) {
  const [fromVal, setFromVal] = useState(search.from || DEFAULT_FROM);
  const [toVal, setToVal] = useState(search.to || DEFAULT_TO);
  const [dateVal, setDateVal] = useState(search.date || todayLocalISO());
  const [timeVal, setTimeVal] = useState(search.time || '');
  const [timeMode, setTimeMode] = useState<TimeMode>(search.timeMode || 'dep');
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const [swapRotated, setSwapRotated] = useState(false);

  const [fromOpen, setFromOpen] = useState(false);
  const [toOpen, setToOpen] = useState(false);
  const [fromHi, setFromHi] = useState(-1);
  const [toHi, setToHi] = useState(-1);

  const fromAc = useStationAutocomplete();
  const toAc = useStationAutocomplete();
  const fromInputRef = useRef<HTMLInputElement>(null);
  const toInputRef = useRef<HTMLInputElement>(null);
  const suppressOpenOnFocusRef = useRef<'from' | 'to' | null>(null);

  const isMobileCollapsed = compact && hasResults && !mobileExpanded;
  useEffect(() => {
    onOptionsOpenChange?.(optionsOpen && !isMobileCollapsed);
  }, [optionsOpen, isMobileCollapsed, onOptionsOpenChange]);

  const { routeData, loading, hubWalks, resetHubWalk, clearAllHubWalks, showBoardingTips, setShowBoardingTips } =
    useRouteData();

  useEffect(() => {
    setFromVal(search.from || DEFAULT_FROM);
    setToVal(search.to || DEFAULT_TO);
    setDateVal(search.date || todayLocalISO());
    setTimeVal(search.time || '');
    setTimeMode(search.timeMode || 'dep');
  }, [search.from, search.to, search.date, search.time, search.timeMode]);

  // Also resolve raw IDs if the response matches the current search endpoint and
  // the user is not actively editing/typing a different value.
  useEffect(() => {
    if (loading || !routeData) return;
    const fromTrim = fromVal.trim().toLowerCase();
    const sFromTrim = (search.from || '').trim().toLowerCase();
    if (
      !fromOpen &&
      isRawStationId(fromVal) &&
      fromTrim === sFromTrim &&
      routeData.origin &&
      routeData.origin.trim().toLowerCase() === fromTrim &&
      routeData.origin_name
    ) {
      setFromVal(displayEndpointName(fromVal, routeData.origin_name));
    }
    const toTrim = toVal.trim().toLowerCase();
    const sToTrim = (search.to || '').trim().toLowerCase();
    if (
      !toOpen &&
      isRawStationId(toVal) &&
      toTrim === sToTrim &&
      routeData.destination &&
      routeData.destination.trim().toLowerCase() === toTrim &&
      routeData.dest_name
    ) {
      setToVal(displayEndpointName(toVal, routeData.dest_name));
    }
  }, [loading, routeData, fromOpen, toOpen, fromVal, toVal, search.from, search.to]);
  const { style, theta, miss } = effectiveStyleParams(search);
  const mode: TicketMode = search.mode || 'flex';
  const transfers = search.transfers ?? null;
  const pace: WalkPace =
    search.pace ||
    (search.walk != null && search.walk < 0
      ? 'fast'
      : search.walk != null && search.walk >= 5
      ? 'relaxed5'
      : search.walk != null && search.walk > 0
      ? 'relaxed3'
      : 'normal');
  const shadows = search.shadows ?? false;
  const fastestOnly = search.fastest !== false;
  const hubWalkEntries = Object.entries(hubWalks);

  const modeSummary =
    mode === 'flex' ? 'Flexpreis' : mode === 'sparpreis' ? 'Sparpreis' : 'Deutschlandticket';
  const styleSummary = STYLE_PARAMS[style].label;
  const walkSummary =
    pace === 'fast'
      ? 'Fast walk'
      : pace === 'relaxed3'
      ? 'Relaxed +3m'
      : pace === 'relaxed5'
      ? 'Relaxed +5m'
      : null;
  const customWalkSummary =
    hubWalkEntries.length > 0
      ? `${hubWalkEntries.length} custom hub${hubWalkEntries.length === 1 ? '' : 's'}`
      : null;
  const transfersSummary =
    transfers === 0 ? 'Direct only' : transfers != null ? `Max ${transfers} chg` : null;
  const optionsLabel = [
    modeSummary,
    styleSummary,
    ...(transfersSummary ? [transfersSummary] : []),
    ...(walkSummary ? [walkSummary] : []),
    ...(customWalkSummary ? [customWalkSummary] : []),
    ...(!showBoardingTips ? ['No boarding tips'] : []),
    ...(!fastestOnly ? ['All trains'] : []),
  ].join(' · ');

  const isToday = (dateVal || todayLocalISO()) === todayLocalISO();
  const whenSummary = `${isToday ? 'Today' : dateVal}, ${
    timeMode === 'arr'
      ? `Arrive ${timeVal || '18:00'}`
      : timeVal
      ? fmtShortTime(parseHHMM(timeVal) ?? 0)
      : 'Now'
  }`;

  const commitRoute = (nextFrom: string, nextTo: string, collapseOnMobile = true) => {
    onUpdateSearch({
      from: nextFrom.trim() || DEFAULT_FROM,
      to: nextTo.trim() || DEFAULT_TO,
      date: dateVal || todayLocalISO(),
      time: timeVal.trim() || (timeMode === 'arr' ? '18:00' : undefined),
      timeMode,
      winStart: undefined,
      winSpan: undefined,
    });
    if (compact && collapseOnMobile) setMobileExpanded(false);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setFromOpen(false);
    setToOpen(false);
    commitRoute(fromVal, toVal, true);
  };

  const handleSwap = () => {
    setSwapRotated((v) => !v);
    const nextFrom = toVal;
    const nextTo = fromVal;
    setFromOpen(false);
    setToOpen(false);
    setFromVal(nextFrom);
    setToVal(nextTo);
    onUpdateSearch({
      from: nextFrom.trim() || DEFAULT_FROM,
      to: nextTo.trim() || DEFAULT_TO,
      date: dateVal || todayLocalISO(),
      time: timeVal.trim() || (timeMode === 'arr' ? '18:00' : undefined),
      timeMode,
      winStart: undefined,
      winSpan: undefined,
    });
  };

  // Collapsed mobile M3 Search Bar once results are loaded
  if (compact && hasResults && !mobileExpanded) {
    const fromShort = shortHubName(fromVal);
    const toShort = shortHubName(toVal);
    const fromIsShorter = fromShort.length <= toShort.length;
    return (
      <section className="search-summary-card md-search-bar" aria-label="Active trip query">
        <button
          type="button"
          className="search-summary-trigger"
          onClick={() => setMobileExpanded(true)}
        >
          <IconSearch size={20} className="md-search-leading" />
          <div className="search-summary-text">
            <strong className="search-summary-route">
              <span
                className={`search-summary-stop${fromIsShorter ? ' search-summary-stop-short' : ''}`}
              >
                {fromShort}
              </span>
              <span className="sr-only"> to </span>
              <span className="search-summary-arrow" aria-hidden="true">→</span>
              <span
                className={`search-summary-stop${!fromIsShorter ? ' search-summary-stop-short' : ''}`}
              >
                {toShort}
              </span>
            </strong>
            <span className="muted">
              {[whenSummary, modeSummary, ...(transfersSummary ? [transfersSummary] : []), fastestOnly ? 'Fastest' : 'All trains'].join(' · ')}
            </span>
          </div>
          <span className="btn btn-tonal btn-sm">Edit</span>
        </button>
      </section>
    );
  }

  const pickStation = (side: 'from' | 'to', stName: string) => {
    if (side === 'from') {
      setFromVal(stName);
      fromAc.setItems([]);
      setFromOpen(false);
      setFromHi(-1);
      commitRoute(stName, toVal, false);
      if (!toVal.trim()) toInputRef.current?.focus();
    } else {
      setToVal(stName);
      toAc.setItems([]);
      setToOpen(false);
      setToHi(-1);
      commitRoute(fromVal, stName, true);
    }
  };

  const handleAcKeyDown = (side: 'from' | 'to', e: React.KeyboardEvent<HTMLInputElement>) => {
    const ac = side === 'from' ? fromAc : toAc;
    const val = side === 'from' ? fromVal : toVal;
    const isOpen = side === 'from' ? fromOpen : toOpen;
    const hi = side === 'from' ? fromHi : toHi;
    const setHi = side === 'from' ? setFromHi : setToHi;
    const setOpen = side === 'from' ? setFromOpen : setToOpen;
    const isPopularMode = ac.items.length === 0 && val.trim().length < 2;
    const len = ac.items.length > 0 ? ac.items.length : isPopularMode ? POPULAR_ROUTES.length : 0;
    const listVisible = isOpen && len > 0;
    if (e.key === 'ArrowDown') {
      if (!len) return;
      e.preventDefault();
      setOpen(true);
      setHi((hi + 1) % len);
    } else if (e.key === 'ArrowUp') {
      if (!len) return;
      e.preventDefault();
      setOpen(true);
      setHi((hi - 1 + len) % len);
    } else if (e.key === 'Escape') {
      setOpen(false);
      setHi(-1);
    } else if (e.key === 'Enter' && listVisible && hi >= 0) {
      e.preventDefault();
      if (ac.items.length > 0 && ac.items[hi]) {
        pickStation(side, ac.items[hi].name);
      } else if (isPopularMode && POPULAR_ROUTES[hi]) {
        const r = POPULAR_ROUTES[hi];
        setFromVal(r.from);
        setToVal(r.to);
        setOpen(false);
        setHi(-1);
        commitRoute(r.from, r.to, true);
      }
    }
  };

  const fromShowEmpty =
    fromAc.items.length === 0 && fromVal.trim().length >= 2 && fromAc.hasSearched && !fromAc.loading;
  const toShowEmpty =
    toAc.items.length === 0 && toVal.trim().length >= 2 && toAc.hasSearched && !toAc.loading;
  const fromListVisible = fromOpen && (fromAc.items.length > 0 || fromVal.trim().length < 2 || fromShowEmpty);
  const toListVisible = toOpen && (toAc.items.length > 0 || toVal.trim().length < 2 || toShowEmpty);

  return (
    <section className="card search-card">
      {compact && hasResults && (
        <div className="search-collapse-head">
          <strong>Edit trip</strong>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => setMobileExpanded(false)}>
            Done
          </button>
        </div>
      )}

      <form className="db-search-form" onSubmit={handleSubmit}>
        <div className="db-route-row">
          <div className="field db-station-field">
            <label htmlFor="from-input">From</label>
            <div className="station-input-wrap">
              <span className="station-marker is-origin" aria-hidden="true" />
              <input
                ref={fromInputRef}
                id="from-input"
                type="text"
                value={fromVal}
                autoComplete="off"
                placeholder="Origin station"
                role="combobox"
                aria-autocomplete="list"
                aria-expanded={fromListVisible}
                aria-controls="from-listbox"
                aria-activedescendant={fromListVisible && fromHi >= 0 ? `from-opt-${fromHi}` : undefined}
                onFocus={() => {
                  if (suppressOpenOnFocusRef.current === 'from') {
                    suppressOpenOnFocusRef.current = null;
                    return;
                  }
                  setToOpen(false);
                  setFromOpen(true);
                  setFromHi(-1);
                }}
                onBlur={() => window.setTimeout(() => setFromOpen(false), 160)}
                onKeyDown={(e) => handleAcKeyDown('from', e)}
                onChange={(e) => {
                  setFromVal(e.target.value);
                  setFromOpen(true);
                  setFromHi(-1);
                  fromAc.query(e.target.value);
                }}
              />
              {fromVal && (
                <button
                  type="button"
                  className="input-clear-btn"
                  aria-label="Clear origin station"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    setToOpen(false);
                    setFromOpen(false);
                    setFromHi(-1);
                    setFromVal('');
                    fromAc.reset();
                    suppressOpenOnFocusRef.current = 'from';
                    fromInputRef.current?.focus();
                  }}
                >
                  <IconClose size={18} />
                </button>
              )}
            </div>
            {fromListVisible && (
              <div id="from-listbox" className="autocomplete-list" role="listbox" aria-label="Origin station suggestions">
                {fromAc.items.length > 0
                  ? fromAc.items.map((st, idx) => (
                      <button
                        key={st.id || st.gtfs_id}
                        id={`from-opt-${idx}`}
                        type="button"
                        role="option"
                        aria-selected={idx === fromHi}
                        tabIndex={-1}
                        className={`ac-item ${idx === fromHi ? 'is-highlighted' : ''}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => pickStation('from', st.name)}
                      >
                        <span>{st.name}</span>
                        <span className="muted">{st.daily_departures} deps/day</span>
                      </button>
                    ))
                  : fromShowEmpty
                  ? (
                      <div className="ac-item ac-empty" role="status">
                        No stations found
                      </div>
                    )
                  : POPULAR_ROUTES.map((r, idx) => (
                      <button
                        key={r.label}
                        id={`from-opt-${idx}`}
                        type="button"
                        role="option"
                        aria-selected={idx === fromHi}
                        tabIndex={-1}
                        className={`ac-item ${idx === fromHi ? 'is-highlighted' : ''}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => {
                          setFromVal(r.from);
                          setToVal(r.to);
                          setFromOpen(false);
                          commitRoute(r.from, r.to, true);
                        }}
                      >
                        <span>{r.label}</span>
                        <span className="muted">Popular</span>
                      </button>
                    ))}
              </div>
            )}
          </div>

          <button
            type="button"
            id="swap-btn"
            className="btn-icon-tonal db-swap-btn"
            title="Swap stations"
            aria-label="Swap origin and destination"
            onClick={handleSwap}
          >
            <span className={`db-swap-icon${swapRotated ? ' is-rotated' : ''}`} aria-hidden="true">
              {compact ? <IconSwapVert size={20} /> : <IconSwapHoriz size={20} />}
            </span>
          </button>

          <div className="field db-station-field">
            <label htmlFor="to-input">To</label>
            <div className="station-input-wrap">
              <span className="station-marker is-dest" aria-hidden="true" />
              <input
                ref={toInputRef}
                id="to-input"
                type="text"
                value={toVal}
                autoComplete="off"
                placeholder="Destination station"
                role="combobox"
                aria-autocomplete="list"
                aria-expanded={toListVisible}
                aria-controls="to-listbox"
                aria-activedescendant={toListVisible && toHi >= 0 ? `to-opt-${toHi}` : undefined}
                onFocus={() => {
                  if (suppressOpenOnFocusRef.current === 'to') {
                    suppressOpenOnFocusRef.current = null;
                    return;
                  }
                  setFromOpen(false);
                  setToOpen(true);
                  setToHi(-1);
                }}
                onBlur={() => window.setTimeout(() => setToOpen(false), 160)}
                onKeyDown={(e) => handleAcKeyDown('to', e)}
                onChange={(e) => {
                  setToVal(e.target.value);
                  setToOpen(true);
                  setToHi(-1);
                  toAc.query(e.target.value);
                }}
              />
              {toVal && (
                <button
                  type="button"
                  className="input-clear-btn"
                  aria-label="Clear destination station"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    setFromOpen(false);
                    setToOpen(false);
                    setToHi(-1);
                    setToVal('');
                    toAc.reset();
                    suppressOpenOnFocusRef.current = 'to';
                    toInputRef.current?.focus();
                  }}
                >
                  <IconClose size={18} />
                </button>
              )}
            </div>
            {toListVisible && (
              <div id="to-listbox" className="autocomplete-list" role="listbox" aria-label="Destination station suggestions">
                {toAc.items.length > 0
                  ? toAc.items.map((st, idx) => (
                      <button
                        key={st.id || st.gtfs_id}
                        id={`to-opt-${idx}`}
                        type="button"
                        role="option"
                        aria-selected={idx === toHi}
                        tabIndex={-1}
                        className={`ac-item ${idx === toHi ? 'is-highlighted' : ''}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => pickStation('to', st.name)}
                      >
                        <span>{st.name}</span>
                        <span className="muted">{st.daily_departures} deps/day</span>
                      </button>
                    ))
                  : toShowEmpty
                  ? (
                      <div className="ac-item ac-empty" role="status">
                        No stations found
                      </div>
                    )
                  : POPULAR_ROUTES.map((r, idx) => (
                      <button
                        key={r.label}
                        id={`to-opt-${idx}`}
                        type="button"
                        role="option"
                        aria-selected={idx === toHi}
                        tabIndex={-1}
                        className={`ac-item ${idx === toHi ? 'is-highlighted' : ''}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => {
                          setFromVal(r.from);
                          setToVal(r.to);
                          setToOpen(false);
                          commitRoute(r.from, r.to, true);
                        }}
                      >
                        <span>{r.label}</span>
                        <span className="muted">Popular</span>
                      </button>
                    ))}
              </div>
            )}
          </div>
        </div>

        <div className="db-when-row">
          <div className="field db-date-field">
            <label htmlFor="date-input">Date</label>
            <input id="date-input" type="date" value={dateVal} onChange={(e) => setDateVal(e.target.value)} />
          </div>

          <div className="field db-time-field">
            <label htmlFor="time-input">
              <span>{timeMode === 'arr' ? 'Arrive by' : 'Departure'}</span>
              {!timeVal && timeMode === 'dep' && (
                <span className="time-now-cue">{isToday ? 'Now' : '05:00'}</span>
              )}
            </label>
            <div className="time-input-row">
              <input
                id="time-input"
                type="time"
                value={timeVal}
                onChange={(e) => setTimeVal(e.target.value)}
              />
              {timeVal && (
                <button
                  type="button"
                  className="btn btn-tonal btn-sm time-reset-btn"
                  aria-label={
                    timeMode === 'arr'
                      ? 'Clear arrival deadline'
                      : isToday
                      ? 'Reset departure time to now'
                      : 'Clear departure time (start at 05:00)'
                  }
                  onClick={() => {
                    setTimeVal('');
                    setTimeMode('dep');
                    onUpdateSearch({ time: undefined, timeMode: 'dep', winStart: undefined, winSpan: undefined });
                  }}
                >
                  {isToday && timeMode === 'dep' ? 'Now' : 'Clear'}
                </button>
              )}
            </div>
          </div>

          <div className="seg-group db-timemode-seg" role="group" aria-label="Departure or arrival deadline">
            <button
              type="button"
              className="seg-btn"
              aria-pressed={timeMode === 'dep'}
              onClick={() => {
                setTimeMode('dep');
                onUpdateSearch({ timeMode: 'dep', time: timeVal || undefined, winStart: undefined, winSpan: undefined });
              }}
            >
              {timeMode === 'dep' && <IconCheck size={16} />}
              <span>Dep</span>
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={timeMode === 'arr'}
              onClick={() => {
                const fallbackTime = timeVal || '18:00';
                setTimeMode('arr');
                setTimeVal(fallbackTime);
                onUpdateSearch({ timeMode: 'arr', time: fallbackTime, winStart: undefined, winSpan: undefined });
              }}
            >
              {timeMode === 'arr' && <IconCheck size={16} />}
              <span>Arr</span>
            </button>
          </div>

          <button id="search-btn" type="submit" className="btn btn-primary db-search-cta">
            <IconSearch size={18} />
            <span>Search</span>
          </button>
        </div>
      </form>

      <div className="db-options-bar">
        <button
          id="options-toggle-btn"
          type="button"
          className="options-summary-btn"
          aria-expanded={optionsOpen}
          aria-controls="options-panel"
          onClick={() => setOptionsOpen((v) => !v)}
        >
          <span className="options-summary-left">
            <IconTune size={16} />
            <span>
              <strong>Options:</strong> {optionsLabel}
            </span>
          </span>
          <span className="options-summary-right">
            <span>{optionsOpen ? 'Hide' : 'Edit'}</span>
            <IconExpandMore size={18} className={`disclosure-chev${optionsOpen ? ' is-open' : ''}`} />
          </span>
        </button>
      </div>

      {optionsOpen && (
        <div id="options-panel" className="options-panel">
          <div className="options-grid">
            <div className="field">
              <label htmlFor="mode-select">Ticket mode</label>
              <select
                id="mode-select"
                value={mode}
                onChange={(e) => onUpdateSearch({ mode: e.target.value as TicketMode })}
              >
                <option value="flex">Flexpreis / BahnCard</option>
                <option value="sparpreis">Sparpreis (Zugbindung)</option>
                <option value="regional">Deutschlandticket (RE/RB/S)</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="transfers-select">Max transfers</label>
              <select
                id="transfers-select"
                value={transfers == null ? '' : String(transfers)}
                onChange={(e) =>
                  onUpdateSearch({
                    transfers: e.target.value === '' ? undefined : Number(e.target.value),
                  })
                }
              >
                <option value="">Any</option>
                <option value="0">Direct only</option>
                <option value="1">Max 1</option>
                <option value="2">Max 2</option>
                <option value="3">Max 3</option>
              </select>
            </div>

            <div className="field">
              <span className="field-lbl">Walk pace</span>
              <div className="seg-group walk-pace-seg" role="group" aria-label="Transfer walk pace">
                {(
                  [
                    { id: 'fast', label: 'Fast', title: 'Experienced traveler (~30% faster, floored at physical min, tighter spread)' },
                    { id: 'normal', label: 'Normal', title: 'Official DB/hub minimum transfer times (MUZ)' },
                    { id: 'relaxed3', label: '+3m', title: 'Relaxed pace (+3m comfort buffer)' },
                    { id: 'relaxed5', label: '+5m', title: 'Relaxed pace (+5m comfort buffer)' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className="seg-btn"
                    title={opt.title}
                    aria-pressed={pace === opt.id}
                    onClick={() => onUpdateSearch({ pace: opt.id, walk: 0 })}
                  >
                    {pace === opt.id && <IconCheck size={14} />}
                    <span>{opt.label}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <span className="field-lbl">Resilience style</span>
              <div className="seg-group">
                {(['fast', 'balanced', 'safe'] as StylePreset[]).map((st) => (
                  <button
                    key={st}
                    type="button"
                    className="seg-btn"
                    aria-pressed={style === st}
                    onClick={() =>
                      onUpdateSearch({
                        style: st,
                        theta: STYLE_PARAMS[st].theta,
                        miss: STYLE_PARAMS[st].miss,
                      })
                    }
                  >
                    {style === st && <IconCheck size={15} />}
                    <span>{STYLE_PARAMS[st].label}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {hubWalkEntries.length > 0 && (
            <div className="walk-override-bar" aria-label="Custom hub walk times">
              <span className="muted walk-override-lbl">Custom walks:</span>
              <div className="walk-override-chips">
                {hubWalkEntries.map(([key, item]) => (
                  <span key={key} className="walk-override-chip">
                    <span>
                      {item.label}: <strong>{item.walkMin}m</strong>
                    </span>
                    <button
                      type="button"
                      className="walk-chip-remove"
                      aria-label={`Reset custom walk for ${item.label}`}
                      onClick={() => resetHubWalk(key)}
                    >
                      <IconClose size={13} />
                    </button>
                  </span>
                ))}
                <button
                  type="button"
                  className="btn btn-outlined btn-sm walk-reset-all-btn"
                  onClick={() => clearAllHubWalks()}
                >
                  Reset all
                </button>
              </div>
            </div>
          )}

          <div className="options-subrow">
            <label className="md-switch">
              <input
                type="checkbox"
                role="switch"
                className="md-switch-input"
                checked={fastestOnly}
                onChange={(e) => onUpdateSearch({ fastest: e.target.checked ? undefined : false })}
              />
              <span className="md-switch-track" aria-hidden="true">
                <span className="md-switch-thumb">{fastestOnly && <IconCheck size={14} />}</span>
              </span>
              <span className="md-switch-label">Show only fastest connections (keep safer backups)</span>
            </label>

            <label className="md-switch">
              <input
                type="checkbox"
                role="switch"
                className="md-switch-input"
                checked={shadows}
                onChange={(e) => onUpdateSearch({ shadows: e.target.checked })}
              />
              <span className="md-switch-track" aria-hidden="true">
                <span className="md-switch-thumb">{shadows && <IconCheck size={14} />}</span>
              </span>
              <span className="md-switch-label">Show expected delay shadows</span>
            </label>

            <label className="md-switch">
              <input
                type="checkbox"
                role="switch"
                className="md-switch-input"
                checked={showBoardingTips}
                onChange={(e) => setShowBoardingTips(e.target.checked)}
              />
              <span className="md-switch-track" aria-hidden="true">
                <span className="md-switch-thumb">{showBoardingTips && <IconCheck size={14} />}</span>
              </span>
              <span className="md-switch-label">Show boarding position tips</span>
            </label>
          </div>

          <details className="fine-tune-details">
            <summary className="muted">Fine-tune risk sliders (θ={theta.toFixed(3)}, hassle={miss}m)</summary>
            <div className="fine-tune-sliders">
              <label htmlFor="theta-slider">
                <span>Bad-day weight θ: {theta.toFixed(3)}</span>
                <input
                  id="theta-slider"
                  aria-label={`Bad-day weight theta: ${theta.toFixed(3)}`}
                  type="range"
                  min="0"
                  max="0.1"
                  step="0.005"
                  value={theta}
                  onChange={(e) => onUpdateSearch({ theta: Number(e.target.value) })}
                />
              </label>
              <label htmlFor="miss-slider">
                <span>Missed transfer hassle: +{miss}m</span>
                <input
                  id="miss-slider"
                  aria-label={`Missed transfer hassle: ${miss} minutes`}
                  type="range"
                  min="0"
                  max="45"
                  step="5"
                  value={miss}
                  onChange={(e) => onUpdateSearch({ miss: Number(e.target.value) })}
                />
              </label>
            </div>
          </details>
        </div>
      )}
    </section>
  );
}
