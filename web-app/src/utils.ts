import { useEffect, useState } from 'react';
import type {
  ArrivalDensity,
  ArrivalPeak,
  BoardingBucket,
  BoardingPositionSuggestion,
  BoardingTier,
  FallbackOption,
  LegInfo,
  LiveOverlay,
  PlannerSearch,
  ResilientItinerary,
  RouteApiResponse,
  StylePreset,
  TransferNode,
} from './types';
import { fbLaterMin, fmtLater, fmtOpensIn } from './forecast.ts';
import { fmtDelta, fmtDur, fmtShortTime, fmtTime } from './utils/time.ts';
import { shortHubName } from './utils/stations.ts';
export {
  addDaysISO,
  berlinCurrentMin,
  berlinTodayISO,
  computeTimeRangeLabel,
  computeTimelineTicks,
  currentLocalMin,
  fmtDayLabel,
  fmtDelta,
  fmtDur,
  fmtShortTime,
  fmtTime,
  fmtTransferSpan,
  parseHHMM,
  todayLocalISO,
} from './utils/time.ts';
export {
  displayEndpointName,
  extractApiErrorMessage,
  isRawStationId,
  matchesStationFilter,
  normalizeStationFold,
  normalizeStationPlain,
  shortHubName,
} from './utils/stations.ts';

export const DEFAULT_FROM = 'Schifferstadt';
export const DEFAULT_TO = 'Bondorf (b Herrenberg)';

export const LEG_COLORS = ['var(--leg-1)', 'var(--leg-2)', 'var(--leg-3)', 'var(--leg-4)'];

export type TransitProduct = 'ice' | 'ic' | 're' | 'rb' | 's' | 'u' | 'tram' | 'bus' | 'ferry';

export function classifyTransitProduct(routeShort?: string, trainCat?: string): TransitProduct {
  const raw = (routeShort || '').trim().toUpperCase();
  const cat = (trainCat || '').trim().toUpperCase();

  if (
    raw.startsWith('ICE') ||
    raw.startsWith('ECE') ||
    raw.startsWith('TGV') ||
    raw.startsWith('THA') ||
    raw.startsWith('EST') ||
    raw.startsWith('RJ') ||
    raw.startsWith('ES') ||
    raw.startsWith('WB') ||
    cat === 'ICE' ||
    cat === 'ECE' ||
    cat === 'TGV' ||
    cat === 'THA' ||
    cat === 'EST' ||
    cat === 'RJ' ||
    cat === 'RJX' ||
    cat === 'ES' ||
    cat === 'WB'
  ) {
    return 'ice';
  }
  if (
    raw.startsWith('IC') ||
    raw.startsWith('ECM') ||
    raw.startsWith('EC') ||
    raw.startsWith('FLX') ||
    raw.startsWith('NJ') ||
    raw.startsWith('EN') ||
    raw.startsWith('BTE') ||
    raw.startsWith('FV') ||
    raw.startsWith('IRX') ||
    cat === 'IC' ||
    cat === 'ECM' ||
    cat === 'EC' ||
    cat === 'FLX' ||
    cat === 'NJ' ||
    cat === 'EN' ||
    cat === 'FV' ||
    cat === 'IRX'
  ) {
    return 'ic';
  }
  if (/^U\s?\d/.test(raw) || raw === 'U') return 'u';
  if (raw.startsWith('TRAM') || raw.startsWith('STR') || raw.startsWith('STB') || /^T\s?\d/.test(raw)) {
    return 'tram';
  }
  if (raw.startsWith('BUS') || raw.startsWith('SEV') || raw.startsWith('SB') || /^X\s?\d/.test(raw)) {
    return 'bus';
  }
  if (raw.startsWith('FÄHRE') || raw.startsWith('FAHRE') || raw.startsWith('FERRY') || /^F\s?\d/.test(raw)) {
    return 'ferry';
  }
  if (/^S\s?\d/.test(raw) || cat === 'S') return 's';
  if (
    raw.startsWith('RE') ||
    raw.startsWith('IRE') ||
    raw.startsWith('MEX') ||
    raw.startsWith('FEX') ||
    raw.startsWith('RRX') ||
    cat === 'RE'
  ) {
    return 're';
  }
  return 'rb';
}

export function productColors(prod: TransitProduct): { bg: string; fg: string; stroke: string } {
  switch (prod) {
    case 'ice':
      return { bg: 'var(--db-prod-ice-bg)', fg: 'var(--db-prod-ice-fg)', stroke: 'var(--db-prod-ice-bg)' };
    case 'ic':
      return { bg: 'var(--db-prod-ic-bg)', fg: 'var(--db-prod-ic-fg)', stroke: 'var(--db-prod-ic-bg)' };
    case 's':
      return { bg: 'var(--db-prod-s-bg)', fg: 'var(--db-prod-s-fg)', stroke: 'var(--db-prod-s-bg)' };
    case 'u':
      return { bg: 'var(--db-prod-u-bg)', fg: 'var(--db-prod-u-fg)', stroke: 'var(--db-prod-u-bg)' };
    case 'tram':
      return { bg: 'var(--db-prod-tram-bg)', fg: 'var(--db-prod-tram-fg)', stroke: 'var(--db-prod-tram-bg)' };
    case 'bus':
      return { bg: 'var(--db-prod-bus-bg)', fg: 'var(--db-prod-bus-fg)', stroke: 'var(--db-prod-bus-bg)' };
    case 'ferry':
      return { bg: 'var(--db-prod-ferry-bg)', fg: 'var(--db-prod-ferry-fg)', stroke: 'var(--db-prod-ferry-bg)' };
    case 're':
    case 'rb':
    default:
      return { bg: 'var(--db-prod-reg-bg)', fg: 'var(--db-prod-reg-fg)', stroke: 'var(--db-prod-reg-bg)' };
  }
}

export const STYLE_PARAMS: Record<StylePreset, { theta: number; miss: number; label: string }> = {
  fast: { theta: 0.005, miss: 2, label: 'Speed-first' },
  balanced: { theta: 0.025, miss: 10, label: 'Balanced' },
  safe: { theta: 0.06, miss: 25, label: 'Play safe' },
};

export const POPULAR_ROUTES: Array<{ from: string; to: string; label: string }> = [
  { from: 'Schifferstadt', to: 'Bondorf (b Herrenberg)', label: 'Schifferstadt → Bondorf' },
  { from: 'München Hbf', to: 'Hamburg Hbf', label: 'München → Hamburg' },
  { from: 'Berlin Hbf', to: 'Köln Hbf', label: 'Berlin → Köln' },
  { from: 'Freiburg (Breisgau) Hbf', to: 'Berlin Hbf', label: 'Freiburg → Berlin' },
  { from: 'Frankfurt (Main) Hbf', to: 'Stuttgart Hbf', label: 'Frankfurt → Stuttgart' },
];

export const HIST10_GROUPS = [[0], [1, 2], [3], [4, 5], [6], [7], [8], [9], [10], [11, 12, 13, 14]];
export const HIST10_CENTERS = [0, 1.5, 3.5, 7, 11.5, 16, 22, 30, 43, 58];
export const HIST10_EDGES = [0, 0.5, 2.5, 4.5, 9.5, 14, 19, 26, 36, 50, 70];

export function hist10XFrac(minutes: number): number {
  const m = Math.max(0, Math.min(70, minutes));
  const n = HIST10_CENTERS.length;
  for (let i = 0; i < n; i++) {
    const lo = HIST10_EDGES[i];
    const hi = HIST10_EDGES[i + 1];
    if (m <= hi || i === n - 1) {
      const local = (m - lo) / Math.max(0.5, hi - lo);
      return (i + Math.max(0, Math.min(1, local))) / n;
    }
  }
  return 1;
}

export function useCompactView(maxWidth = 720): boolean {
  const query = `(max-width: ${maxWidth}px)`;
  const [compact, setCompact] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia(query).matches : false
  );
  useEffect(() => {
    const mql = window.matchMedia(query);
    const onChange = () => setCompact(mql.matches);
    mql.addEventListener('change', onChange);
    return () => mql.removeEventListener('change', onChange);
  }, [query]);
  return compact;
}

/** True when a connection has already finished running relative to local date/clock. */
export function isItineraryPast(
  it: Pick<ResilientItinerary, 'forecast_status' | 'scheduled_arr_min' | 'effective_arr_min'>,
  dataDate: string,
  todayISO: string,
  nowMin: number
): boolean {
  if (it.forecast_status === 'completed') return true;
  if (dataDate < todayISO) return true;
  if (dataDate === todayISO) {
    const arr = it.effective_arr_min ?? it.scheduled_arr_min;
    if (Number.isFinite(arr) && arr < nowMin) return true;
  }
  return false;
}

/** True when a connection has already departed (>1 min ago) but has not finished arriving yet. */
export function isItineraryInProgress(
  it: Pick<
    ResilientItinerary,
    'forecast_status' | 'dep_min' | 'effective_dep_min' | 'scheduled_arr_min' | 'effective_arr_min'
  >,
  dataDate: string,
  todayISO: string,
  nowMin: number
): boolean {
  if (isItineraryPast(it, dataDate, todayISO, nowMin)) return false;
  if (dataDate !== todayISO) return false;
  const dep = it.effective_dep_min ?? it.dep_min;
  return Number.isFinite(dep) && dep < nowMin - 1;
}

export function pct(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—';
  return `${(x * 100).toFixed(0)}%`;
}

export function pct1(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return '—';
  return `${(x * 100).toFixed(1)}%`;
}

export function targetProb(it: ResilientItinerary, data: RouteApiResponse | null): number {
  if (data && data.deadline_min != null && it.metrics?.prob_arrive_by_deadline != null) {
    return it.metrics.prob_arrive_by_deadline;
  }
  return it.metrics?.prob_within_fastest_20m ?? 0;
}

export function targetColor(p: number): string {
  const r = Math.round(p * 100);
  if (r >= 75) return 'var(--good)';
  if (r >= 50) return 'var(--mid)';
  return 'var(--bad)';
}

export function isTopTier(it: ResilientItinerary): boolean {
  return Boolean(it.metrics?.is_pareto_optimal && !it.metrics?.is_fsd_dominated);
}

export function legEffDep(lg: LegInfo): number {
  const shift = lg.live_dep_delay_min ?? lg.live_delay_min ?? 0;
  return shift > 0 ? lg.dep_min + shift : lg.dep_min;
}

export function legEffArr(lg: LegInfo): number {
  const shift = lg.live_delay_min ?? (lg.is_delayed_earlier_catch ? lg.live_dep_delay_min ?? 0 : 0);
  return shift > 0 ? lg.arr_min + shift : lg.arr_min;
}

export function itinEffDep(it: ResilientItinerary): number {
  return it.effective_dep_min ?? it.dep_min ?? it.scheduled_dep_min;
}

export function itinEffArr(it: ResilientItinerary): number {
  return it.effective_arr_min ?? it.scheduled_arr_min;
}

export function itinEffDur(it: ResilientItinerary): number {
  return it.effective_duration_min ?? it.scheduled_duration_min;
}

export function itinPlanDur(
  it: Pick<
    ResilientItinerary,
    | 'has_delayed_earlier_catch'
    | 'scheduled_duration_min'
    | 'effective_duration_min'
    | 'scheduled_arr_min'
    | 'scheduled_dep_min'
    | 'dep_min'
  >
): number {
  if (it.has_delayed_earlier_catch) {
    return it.effective_duration_min ?? it.scheduled_duration_min;
  }
  if (it.scheduled_duration_min != null && Number.isFinite(it.scheduled_duration_min)) {
    return it.scheduled_duration_min;
  }
  const schedDep = it.scheduled_dep_min ?? it.dep_min;
  if (Number.isFinite(it.scheduled_arr_min) && Number.isFinite(schedDep) && it.scheduled_arr_min > schedDep) {
    return it.scheduled_arr_min - schedDep;
  }
  return it.effective_duration_min ?? it.scheduled_duration_min;
}

export function truncationBannerText(
  displayed: number,
  loaded: number,
  totalCandidates: number
): string {
  if (displayed < loaded) {
    const noun = displayed === 1 ? 'connection' : 'connections';
    const loadedPart =
      totalCandidates > loaded ? `${loaded} of ${totalCandidates} loaded` : `${loaded} loaded`;
    return `Showing ${displayed} ${noun} (${loadedPart}) — narrow the time window or click `;
  }
  if (totalCandidates > loaded) {
    return `Showing ${loaded} of ${totalCandidates} connections — narrow the time window or click `;
  }
  return `Showing ${loaded} connections — narrow the time window or click `;
}

const KNOWN_BRAND_PREFIX_RE = /^(ICE|IC|EC|ECE|TGV|THA|RJX|RJ|NJ|EN|WB|FLX|EST|MEX|IRE|RE|RB|RS|TER|SN|IR|CNL|S|D)(\s|\d|$)/i;
const GENERIC_CAT_TOKENS = new Set(['FV', 'REG', 'NV', 'SPNV', 'LR', 'RAIL', 'TRAIN']);

export function formatTrainLabel(routeShort?: string | null, trainCat?: string | null): string {
  const raw = String(routeShort || '').trim().replace(/\s+/g, ' ');
  const cat = String(trainCat || '').trim();
  if (!raw) return cat;
  // Deduplicate doubled leading category tokens emitted by some cross-border GTFS feeds
  // (e.g. "IC IC" -> "IC", "EC ECM" -> "ECM", "ICE ICE 11" -> "ICE 11").
  const parts = raw.split(' ');
  if (parts.length >= 2) {
    const p0 = parts[0].toUpperCase();
    const p1 = parts[1].toUpperCase();
    if (p1 === p0 || (p1.startsWith(p0) && /^[A-Z0-9]/.test(p1.slice(p0.length)))) {
      return parts.slice(1).join(' ');
    }
  }
  if (!cat) return raw;
  const rawUp = raw.toUpperCase();
  const catUp = cat.toUpperCase();
  if (rawUp === catUp || rawUp.startsWith(`${catUp} `) || rawUp.startsWith(catUp)) {
    return raw;
  }
  // Never prepend generic umbrella categories (e.g. "FV TGV 9552", "REG RS4")
  // or prepend another category when `raw` already carries a rail brand prefix.
  if (GENERIC_CAT_TOKENS.has(catUp) || KNOWN_BRAND_PREFIX_RE.test(raw)) {
    return raw;
  }
  return `${cat} ${raw}`;
}

export function fastestFilterLabel(
  fastestOnly: boolean,
  hiddenInWin: number,
  isTruncated: boolean
): string {
  if (fastestOnly) {
    return hiddenInWin > 0 ? `Fastest (${hiddenInWin} hidden)` : 'Fastest';
  }
  const extra = hiddenInWin > 0 ? ` (+${hiddenInWin})` : '';
  return isTruncated ? `All in window${extra}` : `Showing all${extra}`;
}

export function customWalkInfeasibleSummary(
  it: Pick<ResilientItinerary, 'transfer_nodes'>,
  hubWalks: Record<string, { walkMin: number; label: string }>
): string {
  const offenders: string[] = [];
  for (const tn of it.transfer_nodes || []) {
    const ovKey = tn.override_key || tn.station_id;
    const ov = hubWalks[ovKey];
    if (!ov) continue;
    const effBuf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
    if (ov.walkMin > effBuf) {
      offenders.push(`${shortHubName(tn.hub_name || tn.station_name)} ${ov.walkMin}m > ${effBuf}m`);
    }
  }
  if (offenders.length > 0) return offenders.join(' · ');
  const all = Object.values(hubWalks).map((w) => `${w.label} ${w.walkMin}m`);
  return all.join(' · ');
}

export function shouldResetHubWalkOnStep(
  nextWalkMin: number,
  defaultWalkMin?: number | null
): boolean {
  return (
    defaultWalkMin != null &&
    Number.isFinite(defaultWalkMin) &&
    Math.round(nextWalkMin) === Math.round(defaultWalkMin)
  );
}

export function isTransferWalkPending(
  tn: Pick<TransferNode, 'min_transfer_min' | 'is_user_override'>,
  overrideWalkMin: number | null | undefined,
  isLoading: boolean
): boolean {
  if (overrideWalkMin != null) {
    return overrideWalkMin !== tn.min_transfer_min || (!tn.is_user_override && isLoading);
  }
  return Boolean(tn.is_user_override && isLoading);
}

export function legTrackChanged(
  lg?: {
    track_changed?: boolean;
    dep_track_changed?: boolean;
    arr_track_changed?: boolean;
  } | null
): { dep: boolean; arr: boolean } {
  if (!lg) return { dep: false, arr: false };
  const dep = Boolean(lg.dep_track_changed ?? (lg.track_changed && !lg.arr_track_changed));
  const arr = Boolean(lg.arr_track_changed ?? (lg.track_changed && !lg.dep_track_changed));
  return { dep, arr };
}

export function isItineraryCanceled(it: {
  is_canceled?: boolean;
  legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
}): boolean {
  if (it.is_canceled) return true;
  return Boolean((it.legs || []).some((l) => l.live_canceled || l.is_canceled));
}

export function canceledTimeFlags(it: {
  is_canceled?: boolean;
  legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
}): { strikeDep: boolean; strikeArr: boolean } {
  if (!isItineraryCanceled(it)) {
    return { strikeDep: false, strikeArr: false };
  }
  const legs = it.legs || [];
  const firstLeg = legs[0];
  const strikeDep = legs.length === 0 || Boolean(firstLeg?.live_canceled || firstLeg?.is_canceled);
  return { strikeDep, strikeArr: true };
}

export function compareItinerariesByTime(
  a: Pick<ResilientItinerary, 'dep_min' | 'scheduled_arr_min' | 'is_canceled' | 'id'> & {
    legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
  },
  b: Pick<ResilientItinerary, 'dep_min' | 'scheduled_arr_min' | 'is_canceled' | 'id'> & {
    legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
  }
): number {
  return (
    a.dep_min - b.dep_min ||
    (isItineraryCanceled(a) ? 1 : 0) - (isItineraryCanceled(b) ? 1 : 0) ||
    a.scheduled_arr_min - b.scheduled_arr_min ||
    (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  );
}

export function compareItinerariesByBest<
  T extends Pick<ResilientItinerary, 'dep_min' | 'scheduled_arr_min' | 'is_canceled' | 'id'> & {
    transfers?: number;
    legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
    metrics?: { prob_no_missed_transfer?: number | null } | null;
  }
>(
  a: T,
  b: T,
  opts: {
    isPast: (it: T) => boolean;
    isInProgress?: (it: T) => boolean;
    isLate?: (it: T) => boolean;
    arrivalDominatedBy: { has(id: string): boolean };
    winScore: (it: T) => number;
  }
): number {
  // Canceled itineraries (including leg-canceled) must ALWAYS sit strictly after all viable options.
  const aCancel = isItineraryCanceled(a) ? 1 : 0;
  const bCancel = isItineraryCanceled(b) ? 1 : 0;
  if (aCancel !== bCancel) return aCancel - bCancel;
  if (opts.isLate) {
    const aLate = opts.isLate(a) ? 1 : 0;
    const bLate = opts.isLate(b) ? 1 : 0;
    if (aLate !== bLate) return aLate - bLate;
  }
  const aPast = opts.isPast(a) ? 1 : 0;
  const bPast = opts.isPast(b) ? 1 : 0;
  if (aPast !== bPast) return aPast - bPast;
  if (opts.isInProgress) {
    const aIp = opts.isInProgress(a) ? 1 : 0;
    const bIp = opts.isInProgress(b) ? 1 : 0;
    if (aIp !== bIp) return aIp - bIp;
  }
  const unviableDiff =
    (isUnviableMultiTransfer(a) ? 1 : 0) - (isUnviableMultiTransfer(b) ? 1 : 0);
  if (unviableDiff !== 0) return unviableDiff;
  const domDiff = (opts.arrivalDominatedBy.has(a.id) ? 1 : 0) - (opts.arrivalDominatedBy.has(b.id) ? 1 : 0);
  if (domDiff !== 0) return domDiff;
  const scoreDiff = opts.winScore(a) - opts.winScore(b);
  if (scoreDiff !== 0) return scoreDiff;
  return (
    (a.transfers ?? 0) - (b.transfers ?? 0) ||
    a.dep_min - b.dep_min ||
    a.scheduled_arr_min - b.scheduled_arr_min ||
    (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  );
}

/**
 * Applies Sort: Best ordering guards while ensuring connections loaded via "Earlier connections"
 * (`prependedIds`) are placed at the **top** of the list in chronological order (preserving batch
 * precedence across repeated clicks) rather than sunk to the bottom by `compareItinerariesByBest`
 * (past/in-progress/score order) or by frozen-order fallback rank `99999` when scrolled.
 */
export function applyFrozenAndPrependedOrder<
  T extends Pick<ResilientItinerary, 'dep_min' | 'scheduled_arr_min' | 'is_canceled' | 'id'> & {
    legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
  }
>(
  freshOrdered: T[],
  opts: {
    frozenIds?: readonly string[];
    freezeExisting?: boolean;
    prependedIds?: readonly string[];
  } = {}
): { ordered: T[]; rankingsPendingResort: boolean } {
  const { frozenIds = [], freezeExisting = false, prependedIds = [] } = opts;
  const hasFrozen = freezeExisting && frozenIds.length > 0;
  const hasPrepended = prependedIds.length > 0;
  if (!hasFrozen && !hasPrepended) {
    return { ordered: freshOrdered, rankingsPendingResort: false };
  }

  const freshIds = freshOrdered.map((r) => r.id);
  let ordered: T[];
  if (hasPrepended) {
    const prependedSet = new Set(prependedIds);
    const prependedRank = new Map(prependedIds.map((id, i) => [id, i]));
    const prependedRows = freshOrdered
      .filter((r) => prependedSet.has(r.id))
      .sort(
        (a, b) =>
          (prependedRank.get(a.id) ?? 99999) - (prependedRank.get(b.id) ?? 99999) ||
          compareItinerariesByTime(a, b)
      );
    const restRows = freshOrdered.filter((r) => !prependedSet.has(r.id));
    if (hasFrozen) {
      const rankMap = new Map(frozenIds.map((id, i) => [id, i]));
      restRows.sort((a, b) => (rankMap.get(a.id) ?? 99999) - (rankMap.get(b.id) ?? 99999));
    }
    ordered = [...prependedRows, ...restRows];
  } else {
    const rankMap = new Map(frozenIds.map((id, i) => [id, i]));
    ordered = [...freshOrdered].sort(
      (a, b) => (rankMap.get(a.id) ?? 99999) - (rankMap.get(b.id) ?? 99999)
    );
  }

  let rankingsPendingResort = false;
  if (hasFrozen) {
    // Ignore explicit pagination (newly appended/prepended IDs) or expired IDs; only flag real rank swaps
    // within the non-prepended main pool (matches mobile PlannerDomain.orderPlannerItineraries).
    const prependedSet = hasPrepended ? new Set(prependedIds) : null;
    const baseFrozenIds = prependedSet ? frozenIds.filter((id) => !prependedSet.has(id)) : frozenIds;
    const baseFreshIds = prependedSet ? freshIds.filter((id) => !prependedSet.has(id)) : freshIds;
    const frozenSet = new Set(baseFrozenIds);
    const freshSet = new Set(baseFreshIds);
    const commonFresh = baseFreshIds.filter((id) => frozenSet.has(id));
    const commonFrozen = baseFrozenIds.filter((id) => freshSet.has(id));
    rankingsPendingResort =
      commonFresh.length !== commonFrozen.length ||
      commonFresh.some((id, i) => commonFrozen[i] !== id);
  }

  return { ordered, rankingsPendingResort };
}

export type DeadlineBannerKind = 'none' | 'ok' | 'no_forecast' | 'impossible';

export function deadlineBannerState(
  deadlineMin: number | null | undefined,
  itins: Array<
    Pick<ResilientItinerary, 'is_canceled' | 'effective_arr_min' | 'scheduled_arr_min'> & {
      legs?: Array<{ live_canceled?: boolean; is_canceled?: boolean }>;
      metrics?: { prob_arrive_by_deadline?: number | null } | null;
    }
  >
): { kind: DeadlineBannerKind; cutoffMin: number | null } {
  if (deadlineMin == null) return { kind: 'none', cutoffMin: null };
  if (!itins.length) return { kind: 'ok', cutoffMin: deadlineMin };
  const withProb = itins.filter((x) => x.metrics?.prob_arrive_by_deadline != null);
  if (withProb.length === 0) {
    // Missing forecasts across the whole window: never claim impossibility; keep the deadline divider.
    return { kind: 'no_forecast', cutoffMin: deadlineMin };
  }
  if (withProb.every((x) => (x.metrics!.prob_arrive_by_deadline ?? 0) < 0.05)) {
    const hasUnforecastedOnTime = itins.some(
      (x) =>
        x.metrics?.prob_arrive_by_deadline == null &&
        !isItineraryCanceled(x) &&
        (x.effective_arr_min ?? x.scheduled_arr_min) <= deadlineMin
    );
    if (hasUnforecastedOnTime) {
      return { kind: 'no_forecast', cutoffMin: deadlineMin };
    }
    return { kind: 'impossible', cutoffMin: null };
  }
  return { kind: 'ok', cutoffMin: deadlineMin };
}

export type LiveBadgeKind = 'sim' | 'stale' | 'live' | 'forecast_only' | 'scheduled' | 'offline';

export interface LiveBadgeState {
  kind: LiveBadgeKind;
  fullLabel: string;
  shortLabel: string;
  popoverSummary: string;
  isStale: boolean;
}

export function liveBadgeState(input: {
  live: LiveOverlay | null;
  routeDate?: string | null;
  searchDate?: string | null;
  hasForecast?: boolean;
  sims: number;
  nowMs: number;
  todayISO: string;
  ageTxt?: string;
  sourceLabel?: string;
}): LiveBadgeState {
  const { live, routeDate, searchDate, hasForecast, sims, nowMs, todayISO, ageTxt = '', sourceLabel = '' } = input;
  const viewDate = searchDate || routeDate;
  const targetDate = viewDate || live?.date_str || todayISO;
  const liveMatchesView = !viewDate || !live?.date_str || live.date_str === viewDate;
  const matched = liveMatchesView ? live?.matched_trips || 0 : 0;
  const delayed = liveMatchesView ? live?.delayed_trips || 0 : 0;
  const effAgeTxt = liveMatchesView ? ageTxt : '';
  const effSourceLabel = liveMatchesView ? sourceLabel : '';
  const stale = matched > 0 && sims === 0 && isFeedStale(live?.feed_timestamp, nowMs, 120);
  const isNonTodayDate = Boolean(targetDate && targetDate !== todayISO);
  const isPastDate = Boolean(targetDate && targetDate < todayISO);
  const isNoneSource = !liveMatchesView || !live?.last_refresh_source || live.last_refresh_source === 'none';

  if (sims > 0) {
    return {
      kind: 'sim',
      fullLabel: `Sim (${sims})`,
      shortLabel: `Sim ${sims}`,
      popoverSummary: `${matched.toLocaleString()} trips · ${delayed.toLocaleString()} delayed${effAgeTxt ? ` · ${effAgeTxt}` : ''}${effSourceLabel ? ` · ${effSourceLabel}` : ''}`,
      isStale: false,
    };
  }
  if (stale) {
    return {
      kind: 'stale',
      fullLabel: `Stale · ${ageTxt || 'check feed'}`,
      shortLabel: 'Stale',
      popoverSummary: `Stale feed · ${matched.toLocaleString()} trips · ${delayed.toLocaleString()} delayed${ageTxt ? ` · ${ageTxt}` : ''}${sourceLabel ? ` · ${sourceLabel}` : ''}`,
      isStale: true,
    };
  }
  if (matched > 0) {
    return {
      kind: 'live',
      fullLabel: `${delayed.toLocaleString()} delayed`,
      shortLabel: 'Live',
      popoverSummary: `${matched.toLocaleString()} trips · ${delayed.toLocaleString()} delayed${ageTxt ? ` · ${ageTxt}` : ''}${sourceLabel ? ` · ${sourceLabel}` : ''}`,
      isStale: false,
    };
  }
  if (isNonTodayDate && isNoneSource) {
    if (hasForecast) {
      return {
        kind: 'forecast_only',
        fullLabel: 'Forecast only',
        shortLabel: 'Forecast',
        popoverSummary: `Forecasts available for ${targetDate} · live DB feeds only cover today.`,
        isStale: false,
      };
    }
    return {
      kind: 'scheduled',
      fullLabel: 'Scheduled',
      shortLabel: 'Scheduled',
      popoverSummary: isPastDate
        ? `Past schedule for ${targetDate} · live DB feeds only cover today.`
        : `Scheduled timetable for ${targetDate} · live DB feeds only cover today.`,
      isStale: false,
    };
  }
  return {
    kind: 'offline',
    fullLabel: 'Offline',
    shortLabel: 'Offline',
    popoverSummary: `${matched.toLocaleString()} trips · ${delayed.toLocaleString()} delayed${ageTxt ? ` · ${ageTxt}` : ''}${sourceLabel ? ` · ${sourceLabel}` : ''}`,
    isStale: false,
  };
}

export type DelayTone = 'good' | 'mid' | 'bad';

export function delayTone(delayMin: number): DelayTone {
  const m = Math.max(0, Math.round(delayMin));
  if (m >= 10) return 'bad';
  if (m >= 1) return 'mid';
  return 'good';
}

export function legEstDepDelay(lg: LegInfo): number {
  if (lg.live_canceled) return 0;
  return Math.round(lg.expected_dep_delay_min ?? lg.live_dep_delay_min ?? lg.live_delay_min ?? 0) || 0;
}

export function legEstArrDelay(lg: LegInfo): number {
  if (lg.live_canceled) return 0;
  return Math.round(lg.expected_arr_delay_min || 0) || 0;
}

export function simulatedLegDelayMin(
  lg: Pick<LegInfo, 'trip_id' | 'live_canceled' | 'live_arr_delay_min' | 'live_delay_min'>,
  simOverrides?: Record<string, { delayMin: number; canceled: boolean }>,
  simulatedTripIds?: string[]
): number | null {
  if (lg.live_canceled) return null;
  const ov = simOverrides?.[lg.trip_id];
  if (ov) {
    return ov.canceled ? null : ov.delayMin;
  }
  if (simulatedTripIds?.includes(lg.trip_id)) {
    const dbArr = lg.live_arr_delay_min ?? lg.live_delay_min;
    return dbArr != null && Number.isFinite(dbArr) ? Math.round(dbArr) : null;
  }
  return null;
}

/**
 * Display-ready estimated arrival delay for a leg: preserves real (non-simulated) forecasts,
 * floors simulated trips at their active what-if delay so Est never contradicts simulated DB time,
 * and keeps single-leg direct itineraries aligned with the hero's MC expected arrival.
 */
export function displayLegEstArrDelay(
  lg: LegInfo,
  opts?: {
    simDelayMin?: number | null;
    isSingleDirectNoDb?: boolean;
    heroExpectedArrMin?: number | null;
  }
): number {
  if (lg.live_canceled) return 0;
  const base =
    opts?.isSingleDirectNoDb && opts?.heroExpectedArrMin != null
      ? Math.max(0, Math.round(opts.heroExpectedArrMin - lg.arr_min))
      : legEstArrDelay(lg);
  if (opts?.simDelayMin != null && Number.isFinite(opts.simDelayMin) && opts.simDelayMin > 0) {
    return Math.max(base, Math.round(opts.simDelayMin));
  }
  return base;
}

export function legEstDepMin(lg: LegInfo): number {
  return lg.dep_min + legEstDepDelay(lg);
}

export function legEstArrMin(lg: LegInfo): number {
  return lg.arr_min + legEstArrDelay(lg);
}

export function legDbArrDelay(lg: LegInfo): number | null {
  if (lg.live_canceled || lg.is_telemetry_missing || lg.live_delay_min == null) return null;
  return Math.round(lg.live_delay_min) || 0;
}

export function legDbDepDelay(lg: LegInfo): number | null {
  if (lg.live_canceled || lg.is_telemetry_missing || lg.live_dep_delay_min == null) return null;
  return Math.round(lg.live_dep_delay_min) || 0;
}

export function legDbDiffers(lg: LegInfo): boolean {
  const db = legDbArrDelay(lg);
  return db != null && Math.abs(legEstArrDelay(lg) - db) >= 2;
}

export function legDbAgrees(lg: LegInfo): boolean {
  const db = legDbArrDelay(lg);
  return db != null && Math.abs(legEstArrDelay(lg) - db) < 2;
}

export function fmtDbStatus(delayMin: number): string {
  const m = Math.round(delayMin);
  if (m < 0) return `${m}m`;
  if (m === 0) return 'on time';
  return `+${m}m`;
}

export function isFeedStale(
  feedTimestamp?: number | null,
  nowMs: number = Date.now(),
  maxAgeSec = 120
): boolean {
  if (!feedTimestamp || !Number.isFinite(feedTimestamp) || feedTimestamp < 1_000_000_000) {
    return false;
  }
  const ageSec = Math.max(0, Math.round(nowMs / 1000 - feedTimestamp));
  return ageSec > maxAgeSec;
}

export function fmtFeedFreshness(
  feedTimestamp?: number | null,
  nowMs: number = Date.now()
): string | null {
  if (!feedTimestamp || !Number.isFinite(feedTimestamp) || feedTimestamp < 1_000_000_000) {
    return null;
  }
  const ageSec = Math.max(0, Math.round(nowMs / 1000 - feedTimestamp));
  const prefix = ageSec > 120 ? 'Stale' : 'Live';
  if (ageSec < 45) return `${prefix} · just now`;
  const ageMin = Math.max(1, Math.round(ageSec / 60));
  if (ageMin < 60) return `${prefix} · ${ageMin}m ago`;
  return `${prefix} · ${Math.floor(ageMin / 60)}h ago`;
}

export function itinEstDepMin(it: ResilientItinerary): number {
  const legs = it.legs || [];
  return legs.length ? legEstDepMin(legs[0]) : itinEffDep(it);
}

export function itinEstArrMin(it: ResilientItinerary): number {
  const legs = it.legs || [];
  return legs.length ? legEstArrMin(legs[legs.length - 1]) : itinEffArr(it);
}

export function itinTopDbDivergence(
  it: ResilientItinerary
): { route: string; dbArrD: number; estArrD: number } | null {
  let best: { route: string; dbArrD: number; estArrD: number; gap: number } | null = null;
  for (const lg of it.legs || []) {
    const dbArrD = legDbArrDelay(lg);
    if (dbArrD == null) continue;
    const estArrD = legEstArrDelay(lg);
    const gap = Math.abs(estArrD - dbArrD);
    if (gap < 2) continue;
    if (!best || gap > best.gap || (gap === best.gap && estArrD > best.estArrD)) {
      best = { route: formatTrainLabel(lg.route_short, lg.train_cat), dbArrD, estArrD, gap };
    }
  }
  return best ? { route: best.route, dbArrD: best.dbArrD, estArrD: best.estArrD } : null;
}

export type TopFallback = FallbackOption & {
  splitArr: number;
  incTripId?: string;
  transferIdx?: number;
};

export interface PartitionedAlternatives {
  matchedFallbackAlt: ResilientItinerary | null;
  extraAlternatives: ResilientItinerary[];
}

export interface MiniCascadeLegItem {
  label: string;
  trainCat: string;
}

export interface MiniCascadeBranch {
  key: string;
  splitIdx: number;
  stayOnBoard: boolean;
  waitText: string;
  sharedPrefixLegs: MiniCascadeLegItem[];
  legItems: MiniCascadeLegItem[];
  arrMin: number;
  slipMin: number | null;
  jointProb: number | null;
  triggerProb: number | null;
  cumProb: number | null;
  ownOkProb: number | null;
  ownTransfers: number | null;
  isDirect: boolean;
  isCanceled: boolean;
  isTopFallback: boolean;
  isMatchedFallback: boolean;
  isDifferentFirstTrain: boolean;
  openDepId: string | null;
  fallbackOption: FallbackOption | null;
  altItinerary: ResilientItinerary | null;
}

export interface MiniCascadeModel {
  branches: MiniCascadeBranch[];
  collapsedBranchIndex: number;
  extraBranchCount: number;
  trunkSplitIdx: number;
  isHotRisk: boolean;
  okProb: number | null;
  planSchedArr: number;
  matchedTopFallbackAlt: ResilientItinerary | null;
}

export function topFallbackOf(it: ResilientItinerary): TopFallback | null {
  let best: TopFallback | null = null;
  let bestMass = 0.03;
  (it.transfer_nodes || []).forEach((tn, idx) => {
    const leg = it.legs?.[idx];
    if (!leg) return;
    for (const fb of tn?.fallbacks || []) {
      const mass = fb.joint_prob ?? fb.trigger_prob ?? 0;
      if (mass > bestMass) {
        bestMass = mass;
        best = { ...fb, splitArr: legEffArr(leg), incTripId: leg.trip_id, transferIdx: idx };
      }
    }
  });
  return best;
}

export function resolveTopFallbackIndex(it: ResilientItinerary, topFallback: TopFallback): number {
  const legs = it.legs || [];
  const tns = it.transfer_nodes || [];
  const incId = topFallback.incTripId;
  if (
    topFallback.transferIdx != null &&
    topFallback.transferIdx >= 0 &&
    topFallback.transferIdx < legs.length &&
    topFallback.transferIdx < tns.length
  ) {
    const idxLegId = legs[topFallback.transferIdx].trip_id;
    if (!incId || idxLegId === incId) {
      return topFallback.transferIdx;
    }
  }
  if (incId) {
    const idx = legs.findIndex((lg) => lg.trip_id === incId);
    if (idx >= 0 && idx < tns.length) return idx;
  }
  const byArr = legs.findIndex((lg) => legEffArr(lg) === topFallback.splitArr);
  return byArr >= 0 && byArr < tns.length ? byArr : -1;
}

export function hasMiniCascadeFor(it: ResilientItinerary): boolean {
  if (isItineraryCanceled(it) || !(it.legs || []).length) return false;
  const fb = topFallbackOf(it);
  return fb != null && resolveTopFallbackIndex(it, fb) >= 0;
}

function matchesFallbackOption(
  primary: ResilientItinerary,
  splitIdx: number,
  fb: FallbackOption,
  alt: ResilientItinerary
): boolean {
  if (isItineraryCanceled(alt)) return false;
  const primaryLegs = primary.legs || [];
  const incLeg = primaryLegs[splitIdx];
  if (!incLeg) return false;
  const stayOnBoard = isStayOnBoardFallback(incLeg, fb);
  const fbSchedArr = fb.scheduled_final_arr_min ?? Math.round(fb.expected_final_arr_min);
  const fbLegs = fb.fallback_legs || [];
  const altLegs = alt.legs || [];
  const prefixEnd = stayOnBoard ? splitIdx : splitIdx + 1;
  if (altLegs.length <= prefixEnd) return false;
  for (let j = 0; j < prefixEnd; j++) {
    const pTid = primaryLegs[j]?.trip_id;
    if (!pTid || altLegs[j]?.trip_id !== pTid) return false;
  }
  const altTail = altLegs.slice(prefixEnd);
  if (fbLegs.length > 0) {
    if (altTail.length !== fbLegs.length) return false;
    for (let i = 0; i < altTail.length; i++) {
      const fTid = fbLegs[i]?.trip_id;
      if (!fTid || altTail[i]?.trip_id !== fTid) return false;
    }
    return true;
  }
  return (
    Boolean(fb.next_trip_id) &&
    altTail[0]?.trip_id === fb.next_trip_id &&
    (altTail.length === 1 || Math.abs(alt.scheduled_arr_min - fbSchedArr) <= 2)
  );
}

export function partitionAlternativesForFallback(
  primary: ResilientItinerary,
  alternatives: readonly ResilientItinerary[],
  topFallback: TopFallback | null
): PartitionedAlternatives {
  if (!topFallback || alternatives.length === 0 || isItineraryCanceled(primary)) {
    return { matchedFallbackAlt: null, extraAlternatives: [...alternatives] };
  }
  const splitIdx = resolveTopFallbackIndex(primary, topFallback);
  if (splitIdx < 0) {
    return { matchedFallbackAlt: null, extraAlternatives: [...alternatives] };
  }

  let matched: ResilientItinerary | null = null;
  let matchedTripIds: string[] | null = null;
  const extras: ResilientItinerary[] = [];
  for (const alt of alternatives) {
    if (matchesFallbackOption(primary, splitIdx, topFallback, alt)) {
      const altTripIds = (alt.legs || []).map((lg) => lg.trip_id);
      if (matched == null) {
        matched = alt;
        matchedTripIds = altTripIds;
      } else if (
        !matchedTripIds ||
        altTripIds.length !== matchedTripIds.length ||
        altTripIds.some((tid, i) => tid !== matchedTripIds![i])
      ) {
        // Do not silently drop a distinct itinerary matched only via empty-fallback_legs heuristic.
        extras.push(alt);
      }
    } else {
      extras.push(alt);
    }
  }
  return { matchedFallbackAlt: matched, extraAlternatives: extras };
}

function buildFallbackWaitText(
  primary: ResilientItinerary,
  splitIdx: number,
  fb: FallbackOption,
  stayOnBoard: boolean
): string {
  if (stayOnBoard) return 'stay';
  const missedLeg = (primary.legs || [])[splitIdx + 1];
  const fbEffDep = fb.next_eff_dep_min ?? fb.next_dep_min;
  const missedDep = fb.missed_dep_min ?? (missedLeg ? Math.round(legEffDep(missedLeg)) : null);
  const addedWaitMin =
    Number.isFinite(fb.wait_added_min) && Math.round(fb.wait_added_min) > 0
      ? Math.round(fb.wait_added_min)
      : missedDep != null
      ? Math.max(0, Math.round(fbEffDep - missedDep))
      : 0;
  return formatFallbackWaitDelta(addedWaitMin);
}

function buildFallbackLegItems(
  primary: ResilientItinerary,
  splitIdx: number,
  fb: FallbackOption,
  stayOnBoard: boolean,
  matchedAlt: ResilientItinerary | null
): MiniCascadeLegItem[] {
  const incLeg = (primary.legs || [])[splitIdx];
  const prefixEnd = stayOnBoard ? splitIdx : splitIdx + 1;
  const altLegs = matchedAlt?.legs || [];
  const tailLegs = matchedAlt && prefixEnd < altLegs.length ? altLegs.slice(prefixEnd) : [];
  const fallbackFirstCat =
    tailLegs[0]?.train_cat || (stayOnBoard ? incLeg?.train_cat || '' : '');
  const fLegs = fb.fallback_legs || [];
  if (fLegs.length > 0) {
    const paired = fLegs
      .map((fl, idx) => {
        const cat = tailLegs[idx]?.train_cat || (idx === 0 ? fallbackFirstCat : '');
        const lbl = formatTrainLabel(fl.route_short, cat);
        return lbl ? { label: lbl, trainCat: cat } : null;
      })
      .filter((x): x is MiniCascadeLegItem => x != null);
    if (paired.length > 0) return paired;
  }
  if (tailLegs.length > 0) {
    const fromAlt = tailLegs
      .map((lg) => {
        const lbl = formatTrainLabel(lg.route_short, lg.train_cat);
        return lbl ? { label: lbl, trainCat: lg.train_cat || '' } : null;
      })
      .filter((x): x is MiniCascadeLegItem => x != null);
    if (fromAlt.length > 0) return fromAlt;
  }
  const lbl = formatTrainLabel(fb.next_route_short, fallbackFirstCat);
  return [{ label: lbl || 'Alt', trainCat: fallbackFirstCat }];
}

export function buildMiniCascadeBranches(
  primary: ResilientItinerary,
  alternatives: readonly ResilientItinerary[],
  topFallback: TopFallback | null
): MiniCascadeModel | null {
  const primaryLegs = primary.legs || [];
  if (isItineraryCanceled(primary) || primaryLegs.length === 0) return null;
  const topFbSplitIdx = topFallback ? resolveTopFallbackIndex(primary, topFallback) : -1;
  const hasTopFb = Boolean(topFallback && topFbSplitIdx >= 0);
  if (!hasTopFb && alternatives.length === 0) return null;

  const effArr = itinEffArr(primary);
  const planSchedArr = primary.has_delayed_earlier_catch
    ? Math.round(effArr)
    : primary.scheduled_arr_min;
  const okProb = primary.transfers === 0 ? 1.0 : primary.metrics?.prob_no_missed_transfer ?? null;

  const draftBranches: MiniCascadeBranch[] = [];
  const consumedAltIds = new Set<string>();
  const seenFallbackTripKeys = new Set<string>();
  let matchedTopAlt: ResilientItinerary | null = null;
  let isHotRisk = false;

  if (hasTopFb && topFallback) {
    const partitioned = partitionAlternativesForFallback(primary, alternatives, topFallback);
    matchedTopAlt = partitioned.matchedFallbackAlt;
    const extraSet = new Set(partitioned.extraAlternatives.map((a) => a.id));
    for (const alt of alternatives) {
      if (!extraSet.has(alt.id)) consumedAltIds.add(alt.id);
    }
    if (
      matchedTopAlt &&
      (matchedTopAlt.legs || []).length > 0 &&
      (matchedTopAlt.legs || []).every((lg) => Boolean(lg.trip_id))
    ) {
      seenFallbackTripKeys.add(matchedTopAlt.legs.map((lg) => lg.trip_id).join('|'));
    }
    const stayOnBoard = isStayOnBoardFallback(primaryLegs[topFbSplitIdx], topFallback);
    const fbSchedArr =
      matchedTopAlt?.scheduled_arr_min ??
      topFallback.scheduled_final_arr_min ??
      Math.round(topFallback.expected_final_arr_min);
    const slip = fbSchedArr - planSchedArr;
    const jp = topFallback.joint_prob ?? topFallback.trigger_prob ?? 0;
    const fbDominates =
      okProb != null &&
      topFallback.joint_prob != null &&
      Number.isFinite(topFallback.joint_prob) &&
      topFallback.joint_prob > okProb;
    isHotRisk = fbDominates || (jp >= 0.25 && slip >= 50) || hasUnabsorbedChronicTrain(primary);

    draftBranches.push({
      key: `top:${topFbSplitIdx}:${topFallback.next_trip_id}:${fbSchedArr}`,
      splitIdx: topFbSplitIdx,
      stayOnBoard,
      waitText: buildFallbackWaitText(primary, topFbSplitIdx, topFallback, stayOnBoard),
      sharedPrefixLegs: [],
      legItems: buildFallbackLegItems(primary, topFbSplitIdx, topFallback, stayOnBoard, matchedTopAlt),
      arrMin: fbSchedArr,
      slipMin: slip,
      jointProb:
        topFallback.joint_prob != null && Number.isFinite(topFallback.joint_prob)
          ? topFallback.joint_prob
          : null,
      triggerProb:
        topFallback.trigger_prob != null && Number.isFinite(topFallback.trigger_prob)
          ? topFallback.trigger_prob
          : null,
      cumProb: null,
      ownOkProb: matchedTopAlt
        ? matchedTopAlt.transfers === 0
          ? 1.0
          : matchedTopAlt.metrics?.prob_no_missed_transfer ?? null
        : null,
      ownTransfers: matchedTopAlt?.transfers ?? null,
      isDirect: matchedTopAlt?.transfers === 0,
      isCanceled: false,
      isTopFallback: true,
      isMatchedFallback: true,
      isDifferentFirstTrain: false,
      openDepId: matchedTopAlt?.id ?? null,
      fallbackOption: topFallback,
      altItinerary: matchedTopAlt,
    });
  }

  for (const alt of alternatives) {
    if (consumedAltIds.has(alt.id)) continue;
    const altLegs = alt.legs || [];
    const altTripKey =
      altLegs.length > 0 && altLegs.every((lg) => Boolean(lg.trip_id))
        ? altLegs.map((lg) => lg.trip_id).join('|')
        : null;

    let bestMatchIdx = -1;
    let bestMatchFb: FallbackOption | null = null;
    let bestMatchMass = -1;
    if (!isItineraryCanceled(alt)) {
      (primary.transfer_nodes || []).forEach((tn, idx) => {
        if (idx >= primaryLegs.length) return;
        for (const fb of tn?.fallbacks || []) {
          if (
            hasTopFb &&
            topFallback &&
            idx === topFbSplitIdx &&
            fb.next_trip_id === topFallback.next_trip_id &&
            fb.next_dep_min === topFallback.next_dep_min &&
            fb.scheduled_final_arr_min === topFallback.scheduled_final_arr_min
          ) {
            continue;
          }
          if (matchesFallbackOption(primary, idx, fb, alt)) {
            const mass = fb.joint_prob ?? fb.trigger_prob ?? 0;
            if (mass > bestMatchMass) {
              bestMatchMass = mass;
              bestMatchIdx = idx;
              bestMatchFb = fb;
            }
          }
        }
      });
    }

    if (bestMatchFb != null && bestMatchIdx >= 0) {
      if (altTripKey != null) {
        if (seenFallbackTripKeys.has(altTripKey)) continue;
        seenFallbackTripKeys.add(altTripKey);
      }
      const fb = bestMatchFb as FallbackOption;
      const stayOnBoard = isStayOnBoardFallback(primaryLegs[bestMatchIdx], fb);
      const arrMin = alt.scheduled_arr_min;
      draftBranches.push({
        key: `alt:${alt.id}`,
        splitIdx: bestMatchIdx,
        stayOnBoard,
        waitText: buildFallbackWaitText(primary, bestMatchIdx, fb, stayOnBoard),
        sharedPrefixLegs: [],
        legItems: buildFallbackLegItems(primary, bestMatchIdx, fb, stayOnBoard, alt),
        arrMin,
        slipMin: arrMin - planSchedArr,
        jointProb:
          fb.joint_prob != null && Number.isFinite(fb.joint_prob) ? fb.joint_prob : null,
        triggerProb:
          fb.trigger_prob != null && Number.isFinite(fb.trigger_prob) ? fb.trigger_prob : null,
        cumProb: null,
        ownOkProb: alt.transfers === 0 ? 1.0 : alt.metrics?.prob_no_missed_transfer ?? null,
        ownTransfers: alt.transfers,
        isDirect: alt.transfers === 0,
        isCanceled: false,
        isTopFallback: false,
        isMatchedFallback: true,
        isDifferentFirstTrain: false,
        openDepId: alt.id,
        fallbackOption: fb,
        altItinerary: alt,
      });
    } else {
      let prefix = 0;
      const maxPrefix = Math.min(primaryLegs.length, altLegs.length);
      while (prefix < maxPrefix) {
        const pTid = primaryLegs[prefix]?.trip_id;
        const aTid = altLegs[prefix]?.trip_id;
        if (!pTid || !aTid || pTid !== aTid) break;
        prefix++;
      }
      const altCanc = isItineraryCanceled(alt);
      let splitIdx = -1;
      let tailLegs = altLegs;
      let waitText = '';
      if (prefix >= 1 && prefix < altLegs.length) {
        splitIdx = prefix - 1;
        tailLegs = altLegs.slice(prefix);
        const missedLeg = primaryLegs[prefix];
        const waitMin = missedLeg
          ? Math.max(0, Math.round(legEffDep(tailLegs[0]) - legEffDep(missedLeg)))
          : 0;
        waitText = formatFallbackWaitDelta(waitMin);
      }
      const legItemsRaw = tailLegs
        .map((lg) => {
          const lbl = formatTrainLabel(lg.route_short, lg.train_cat);
          return lbl ? { label: lbl, trainCat: lg.train_cat || '' } : null;
        })
        .filter((x): x is MiniCascadeLegItem => x != null);
      const legItems = legItemsRaw.length > 0 ? legItemsRaw : [{ label: 'Alt', trainCat: '' }];
      const arrMin = altCanc ? alt.scheduled_arr_min : Math.round(itinEffArr(alt));
      draftBranches.push({
        key: `alt:${alt.id}`,
        splitIdx,
        stayOnBoard: false,
        waitText,
        sharedPrefixLegs: [],
        legItems,
        arrMin,
        slipMin: arrMin - planSchedArr,
        jointProb: null,
        triggerProb: null,
        cumProb: null,
        ownOkProb: altCanc
          ? null
          : alt.transfers === 0
          ? 1.0
          : alt.metrics?.prob_no_missed_transfer ?? null,
        ownTransfers: alt.transfers,
        isDirect: !altCanc && alt.transfers === 0,
        isCanceled: altCanc,
        isTopFallback: false,
        isMatchedFallback: false,
        isDifferentFirstTrain: splitIdx < 0,
        openDepId: alt.id,
        fallbackOption: null,
        altItinerary: alt,
      });
    }
  }

  if (draftBranches.length === 0) return null;

  const sortedBranches = draftBranches
    .map((b, i) => ({ b, i }))
    .sort(
      (a, b) =>
        a.b.arrMin - b.b.arrMin ||
        (a.b.isMatchedFallback ? 0 : 1) - (b.b.isMatchedFallback ? 0 : 1) ||
        (a.b.isTopFallback ? 0 : 1) - (b.b.isTopFallback ? 0 : 1) ||
        (b.b.jointProb ?? -1) - (a.b.jointProb ?? -1) ||
        a.i - b.i
    )
    .map(({ b }) => b);

  const cumProbs =
    okProb != null && Number.isFinite(okProb)
      ? cumulativeProbsByArrival([
          { arrMin: planSchedArr, prob: okProb, isPrimary: true },
          ...sortedBranches.map((b) => ({
            arrMin: b.arrMin,
            prob:
              b.isMatchedFallback && b.jointProb != null && Number.isFinite(b.jointProb)
                ? b.jointProb
                : null,
            isPrimary: false,
          })),
        ])
      : [];

  const finalBranches = sortedBranches.map((b, idx) => ({
    ...b,
    cumProb: cumProbs[idx + 1] ?? null,
  }));

  const firstCumIdx = finalBranches.findIndex((b) => b.cumProb != null);
  const firstTopIdx = finalBranches.findIndex((b) => b.isTopFallback);
  const collapsedBranchIndex =
    firstCumIdx >= 0 ? firstCumIdx : firstTopIdx >= 0 ? firstTopIdx : 0;

  const nonNegSplits = finalBranches.filter((b) => b.splitIdx >= 0).map((b) => b.splitIdx);
  const trunkSplitIdx = nonNegSplits.length > 0 ? Math.min(...nonNegSplits) : -1;

  const resolvedBranches =
    trunkSplitIdx >= 0
      ? finalBranches.map((b) => {
          if (b.splitIdx > trunkSplitIdx) {
            const prefixEnd = b.stayOnBoard ? b.splitIdx : b.splitIdx + 1;
            const startIdx = trunkSplitIdx + 1;
            const shared: MiniCascadeLegItem[] = [];
            if (startIdx < prefixEnd && prefixEnd <= primaryLegs.length) {
              for (let i = startIdx; i < prefixEnd; i++) {
                const lg = primaryLegs[i];
                const lbl = formatTrainLabel(lg.route_short, lg.train_cat);
                if (lbl) shared.push({ label: lbl, trainCat: lg.train_cat || '' });
              }
            }
            return { ...b, sharedPrefixLegs: shared };
          }
          return b;
        })
      : finalBranches;

  return {
    branches: resolvedBranches,
    collapsedBranchIndex,
    extraBranchCount: Math.max(0, resolvedBranches.length - 1),
    trunkSplitIdx,
    isHotRisk,
    okProb,
    planSchedArr,
    matchedTopFallbackAlt: matchedTopAlt,
  };
}

export const MINI_CASCADE_GAP_MIN = 6;
export const MINI_CASCADE_GAP_MAX = 46;

/**
 * Capped transfer connector width (in logical px/dp) for Option C ("Ride-scaled + capped gaps").
 * Keeps short transfers visually compact (`6px` min) and prevents long waits from dominating (`46px` max).
 */
export function miniCascadeGapWidth(bufferMin: number): number {
  if (!Number.isFinite(bufferMin)) return 10;
  return Math.max(MINI_CASCADE_GAP_MIN, Math.min(MINI_CASCADE_GAP_MAX, Math.round(bufferMin)));
}

/**
 * Shows a compact inline minute label above a MiniCascade transfer dash only at the extremes:
 * tight transfers (`buf <= 10m`) and long waits (`buf >= 30m`).
 */
export function shouldShowMiniCascadeGapLabel(bufferMin: number): boolean {
  if (!Number.isFinite(bufferMin)) return false;
  return bufferMin <= 10 || bufferMin >= 30;
}

export interface MiniCascadeRowLayout {
  legWidths: number[];
  gapWidths: number[];
}

/**
 * Option C ("Ride-scaled + capped gaps") row allocator for MiniCascade Plan A.
 *
 * - Train leg pills scale proportionally by effective ride duration (water-fill with legible min widths).
 * - Transfer connectors use a fixed capped scale (`6..46` logical px/dp) with zero stretching across slack.
 * - On narrow viewports where `sum(legMinWidths) + sum(desiredGaps) > chainWidth`, gaps compress
 *   first toward `minGapFloor` (preserving relative ordering), then legs squeeze via water-fill.
 */
export function computeMiniCascadeRowLayout(params: {
  chainWidth: number;
  legDurations: readonly number[];
  legMinWidths: readonly number[];
  gapBuffers: readonly number[];
  scale?: number;
  minGapFloor?: number;
}): MiniCascadeRowLayout {
  const {
    chainWidth,
    legDurations,
    legMinWidths,
    gapBuffers,
    scale = 1,
    minGapFloor = MINI_CASCADE_GAP_MIN,
  } = params;
  const nLegs = legDurations.length;
  if (nLegs === 0) return { legWidths: [], gapWidths: [] };
  const safeScale = Number.isFinite(scale) && scale > 0 ? scale : 1;
  const safeMinGapFloor = Number.isFinite(minGapFloor) && minGapFloor > 0 ? minGapFloor : MINI_CASCADE_GAP_MIN;
  const safeChainW = Number.isFinite(chainWidth) ? Math.floor(chainWidth) : nLegs;
  const totalW = Math.max(nLegs, safeChainW);
  const nGaps = nLegs - 1;

  if (nLegs === 1) {
    return { legWidths: [totalW], gapWidths: [] };
  }

  const minWs = legMinWidths
    .slice(0, nLegs)
    .map((w) => Math.max(1, Math.min(totalW, Number.isFinite(w) ? Math.round(w) : Math.round(24 * safeScale))));
  while (minWs.length < nLegs) {
    minWs.push(Math.max(1, Math.min(totalW, Math.round(24 * safeScale))));
  }
  const durs = legDurations.slice(0, nLegs).map((d) => (Number.isFinite(d) && d > 0 ? d : 1));
  const desiredGaps = Array.from({ length: nGaps }, (_, i) => {
    const buf = i < gapBuffers.length ? gapBuffers[i] : 10;
    return Math.round(miniCascadeGapWidth(buf) * safeScale);
  });

  const minLegSum = minWs.reduce((a, b) => a + b, 0);
  const desiredGapSum = desiredGaps.reduce((a, b) => a + b, 0);

  // Compress gaps first if min pills + capped gaps would overflow the row.
  const baseFloor = Math.max(1, Math.round(safeMinGapFloor * safeScale));
  const maxAllowedGapSum = Math.max(0, totalW - nLegs);
  const gapFloor = Math.min(
    baseFloor,
    Math.floor(maxAllowedGapSum / Math.max(1, nGaps)),
    Math.max(1, Math.floor(totalW / Math.max(1, nLegs * 6)))
  );
  const gapWidths = desiredGaps.slice();

  if (minLegSum + desiredGapSum > totalW) {
    const maxGapBudget = Math.min(maxAllowedGapSum, Math.max(nGaps * gapFloor, totalW - minLegSum));
    if (desiredGapSum > maxGapBudget) {
      const effFloors = desiredGaps.map((g) => Math.min(g, gapFloor));
      const floorSum = effFloors.reduce((a, b) => a + b, 0);
      const excessSum = desiredGaps.reduce((a, g, i) => a + (g - effFloors[i]), 0);
      const availExcess = Math.max(0, maxGapBudget - floorSum);
      if (excessSum <= 0 || availExcess <= 0) {
        for (let i = 0; i < nGaps; i++) gapWidths[i] = effFloors[i];
      } else {
        // Largest-remainder (Hamilton) distribution capped at desiredGaps[i] so tight gaps
        // are never stretched above their cap and relative gap ordering is strictly preserved.
        const ratio = Math.min(1, availExcess / excessSum);
        const rems: Array<{ i: number; frac: number; excess: number }> = [];
        let usedGap = 0;
        for (let i = 0; i < nGaps; i++) {
          const excess = desiredGaps[i] - effFloors[i];
          const exact = excess * ratio;
          const floored = Math.floor(exact);
          const g = Math.min(desiredGaps[i], effFloors[i] + floored);
          gapWidths[i] = g;
          usedGap += g;
          if (g < desiredGaps[i]) {
            rems.push({ i, frac: exact - floored, excess });
          }
        }
        let rem = maxGapBudget - usedGap;
        if (rem > 0 && rems.length > 0) {
          rems.sort((a, b) => b.frac - a.frac || b.excess - a.excess || a.i - b.i);
          for (let k = 0; k < rems.length && rem > 0; k++) {
            const idx = rems[k].i;
            gapWidths[idx] += 1;
            rem -= 1;
          }
        }
      }
    }
  }

  let totalGapW = gapWidths.reduce((a, b) => a + b, 0);
  if (totalGapW > maxAllowedGapSum) {
    let over = totalGapW - maxAllowedGapSum;
    for (let i = nGaps - 1; i >= 0 && over > 0; i--) {
      const take = Math.min(gapWidths[i], over);
      gapWidths[i] -= take;
      over -= take;
    }
    totalGapW = gapWidths.reduce((a, b) => a + b, 0);
  }

  const availForLegs = Math.max(nLegs, totalW - totalGapW);
  const legWidths = new Array<number>(nLegs).fill(0);

  if (minLegSum <= availForLegs) {
    // Water-fill proportional to ride duration with legible min floors.
    const floatWs = new Array<number>(nLegs).fill(0);
    const locked = new Array<boolean>(nLegs).fill(false);
    let remainingW = availForLegs;
    let remainingDur = durs.reduce((a, b) => a + b, 0);

    for (let iter = 0; iter < nLegs; iter++) {
      let lockedAny = false;
      for (let i = 0; i < nLegs; i++) {
        if (locked[i]) continue;
        const share =
          remainingDur > 0 ? (durs[i] / remainingDur) * remainingW : remainingW / Math.max(1, nLegs);
        if (share < minWs[i]) {
          floatWs[i] = minWs[i];
          remainingW -= minWs[i];
          remainingDur -= durs[i];
          locked[i] = true;
          lockedAny = true;
        }
      }
      if (!lockedAny) break;
    }

    const freeIdxs: number[] = [];
    for (let i = 0; i < nLegs; i++) {
      if (!locked[i]) freeIdxs.push(i);
    }
    if (freeIdxs.length === 0) {
      for (let i = 0; i < nLegs; i++) legWidths[i] = Math.round(floatWs[i]);
    } else {
      const freeDurSum = freeIdxs.reduce((a, i) => a + durs[i], 0);
      let used = 0;
      for (let i = 0; i < nLegs; i++) {
        if (locked[i]) {
          legWidths[i] = Math.round(floatWs[i]);
          used += legWidths[i];
        }
      }
      let freeUsed = 0;
      for (let k = 0; k < freeIdxs.length; k++) {
        const idx = freeIdxs[k];
        const w =
          k === freeIdxs.length - 1
            ? Math.max(minWs[idx], availForLegs - used - freeUsed)
            : Math.max(
                minWs[idx],
                Math.round((durs[idx] / Math.max(1e-6, freeDurSum)) * Math.max(0, availForLegs - used))
              );
        legWidths[idx] = w;
        freeUsed += w;
      }
    }
  } else {
    // Extreme narrow squeeze: short pills keep natural width, long pills share the squeeze.
    const active = new Array<boolean>(nLegs).fill(true);
    let remaining = availForLegs;
    while (true) {
      const activeIdxs: number[] = [];
      for (let i = 0; i < nLegs; i++) if (active[i]) activeIdxs.push(i);
      if (activeIdxs.length === 0) break;
      const fairShare = Math.max(1, Math.floor(remaining / activeIdxs.length));
      let lockedAny = false;
      for (const idx of activeIdxs) {
        if (minWs[idx] <= fairShare) {
          legWidths[idx] = minWs[idx];
          remaining = Math.max(0, remaining - minWs[idx]);
          active[idx] = false;
          lockedAny = true;
        }
      }
      if (!lockedAny) {
        const activeSum = Math.max(1, activeIdxs.reduce((a, idx) => a + minWs[idx], 0));
        let used = 0;
        for (let k = 0; k < activeIdxs.length; k++) {
          const idx = activeIdxs[k];
          const share =
            k === activeIdxs.length - 1
              ? Math.max(1, remaining - used)
              : Math.max(1, Math.floor((minWs[idx] * remaining) / activeSum));
          legWidths[idx] = share;
          used += share;
        }
        break;
      }
    }
  }

  // Final rounding guard: ensure sum(legWidths) + sum(gapWidths) === totalW without
  // cutting below minWs when slack remains on any leg.
  const sumLegs = legWidths.reduce((a, b) => a + b, 0);
  const diff = totalW - totalGapW - sumLegs;
  if (diff > 0) {
    let widestIdx = 0;
    for (let i = 1; i < nLegs; i++) {
      if (legWidths[i] > legWidths[widestIdx]) widestIdx = i;
    }
    legWidths[widestIdx] += diff;
  } else if (diff < 0) {
    let excess = -diff;
    while (excess > 0) {
      let pickIdx = -1;
      let maxSlack = 0;
      for (let i = 0; i < nLegs; i++) {
        const slack = legWidths[i] - minWs[i];
        if (slack > maxSlack) {
          maxSlack = slack;
          pickIdx = i;
        }
      }
      if (pickIdx < 0) break;
      const take = Math.min(maxSlack, excess);
      legWidths[pickIdx] -= take;
      excess -= take;
    }
    while (excess > 0) {
      let widestIdx = 0;
      for (let i = 1; i < nLegs; i++) {
        if (legWidths[i] > legWidths[widestIdx]) widestIdx = i;
      }
      const avail = Math.max(0, legWidths[widestIdx] - 1);
      if (avail === 0) break;
      const take = Math.min(avail, excess);
      legWidths[widestIdx] -= take;
      excess -= take;
    }
  }

  return { legWidths, gapWidths };
}

export function formatFallbackWaitDelta(minutes: number): string {
  if (!Number.isFinite(minutes) || minutes <= 0) return '';
  const m = Math.round(minutes);
  if (m <= 0) return '';
  return m >= 120 ? `+${fmtOpensIn(m)}` : `+${m}m`;
}

export function cumulativeFallbackProb(
  okProb: number | null | undefined,
  fallbackProb: number | null | undefined
): number | null {
  if (okProb == null || !Number.isFinite(okProb) || fallbackProb == null || !Number.isFinite(fallbackProb)) {
    return null;
  }
  return Math.min(1, Math.max(0, Math.max(0, okProb) + Math.max(0, fallbackProb)));
}

export function fmtScenarioProb(prob: number | null | undefined, known = true): string {
  if (!known || prob == null || !Number.isFinite(prob)) return '—';
  if (prob > 0 && prob < 0.005) return '<1%';
  return pct(prob);
}

export interface TimedProbability {
  arrMin: number;
  prob: number | null | undefined;
  isPrimary?: boolean;
}

/**
 * Computes arrival-ordered cumulative probability (clamped to `[0, 1]`) for each item in
 * original index order. Items with null/non-finite probabilities yield `null`.
 */
export function cumulativeProbsByArrival(items: TimedProbability[]): Array<number | null> {
  if (!items.length) return [];
  const out: Array<number | null> = new Array(items.length).fill(null);
  const knownIndices = items
    .map((item, i) => ({ item, i }))
    .filter(({ item }) => item.prob != null && Number.isFinite(item.prob))
    .sort(
      (a, b) =>
        a.item.arrMin - b.item.arrMin ||
        (a.item.isPrimary ? 0 : 1) - (b.item.isPrimary ? 0 : 1) ||
        a.i - b.i
    )
    .map(({ i }) => i);

  let running = 0;
  for (const idx of knownIndices) {
    running = Math.min(1, Math.max(0, running + Math.max(0, items[idx].prob ?? 0)));
    out[idx] = running;
  }
  return out;
}

export function formatCascadeProbLabel(sc: CascadeScenario, compact = false): string {
  if (sc.cumProb == null) return sc.prob;
  if (sc.id === 'A' && sc.cumProb === sc.prob) return sc.prob;
  return compact ? sc.cumProb : `${sc.cumProb} (+${sc.prob})`;
}

export function formatCascadeChipSub(sc: CascadeScenario): string {
  const time = fmtTime(sc.arrMin);
  const hasCumExtra = sc.cumProb != null && !(sc.id === 'A' && sc.cumProb === sc.prob);
  if (!hasCumExtra) return `${time} · ${sc.delta}`;
  const shortDelta = sc.delta.replace(/ later$/, '');
  return `${time} · ${shortDelta} (+${sc.prob})`;
}

export function ledgerColumnLabels(
  hasAnyLive: boolean,
  hasSimulated = false
): {
  leftCol: 'DB' | 'Sched' | 'Sim' | 'DB/Sim';
  keyHint: 'DB left · Est if ≠' | 'Sched left · Est if ≠' | 'What-if · Est if ≠' | 'DB/Sim left · Est if ≠';
} {
  if (!hasAnyLive && hasSimulated) {
    return { leftCol: 'Sim', keyHint: 'What-if · Est if ≠' };
  }
  if (hasAnyLive && hasSimulated) {
    return { leftCol: 'DB/Sim', keyHint: 'DB/Sim left · Est if ≠' };
  }
  return hasAnyLive
    ? { leftCol: 'DB', keyHint: 'DB left · Est if ≠' }
    : { leftCol: 'Sched', keyHint: 'Sched left · Est if ≠' };
}

export interface DetailVerdict {
  cls: 'badge-brand' | 'badge-good' | 'badge-mid';
  kind: 'best' | 'good' | 'warn';
  text: string;
}

export function detailVerdict(
  it: ResilientItinerary | null,
  routeData: Pick<RouteApiResponse, 'itineraries' | 'best_tradeoff_id'> | null,
  dlImpossible: boolean,
  dlStr: string,
  opts?: { isPast?: boolean; isInProgress?: boolean }
): DetailVerdict | null {
  if (!it || !routeData || isItineraryCanceled(it)) return null;
  if (dlImpossible) {
    return { cls: 'badge-mid', kind: 'warn', text: `Cannot arrive by ${dlStr}` };
  }
  if (opts?.isPast || opts?.isInProgress) return null;
  // Never crown a single re-fetched row against itself.
  if ((routeData.itineraries || []).length <= 1) return null;
  if (it.id === routeData.best_tradeoff_id) {
    const deltaTxt = fmtDelta(it.metrics.delta_vs_fastest_min);
    return {
      cls: 'badge-brand',
      kind: 'best',
      text: `Best trade-off · ${deltaTxt === 'Fastest' ? 'fastest overall' : `${deltaTxt} vs fastest`}`,
    };
  }
  const reliableEnough = it.transfers === 0 || (it.metrics.prob_no_missed_transfer ?? 0) >= 0.75;
  if (it.metrics.is_pareto_optimal && !it.metrics.is_fsd_dominated && reliableEnough) {
    return { cls: 'badge-good', kind: 'good', text: 'Top trade-off' };
  }
  return null;
}

export function legExpectedOverrun(lg: LegInfo): number {
  const exp = lg.expected_arr_delay_min ?? 0;
  const raw = lg.live_delay_min != null ? Math.max(lg.live_delay_min, exp) : exp;
  return Math.max(0, Math.round(raw || 0));
}

export function legResidualOverrun(lg: LegInfo): number {
  const full = legExpectedOverrun(lg);
  // Live arrival delay (or departure shift on delayed earlier catch) is already baked into
  // `effective_buffer_min`; subtract it so it is never double-counted against `effective_buffer_min`.
  const liveShift = Math.max(
    0,
    lg.live_delay_min ?? (lg.is_delayed_earlier_catch ? lg.live_dep_delay_min ?? 0 : 0)
  );
  return Math.max(0, full - liveShift);
}

export function legShadowOverrun(lg: LegInfo): number {
  const full = legExpectedOverrun(lg);
  const shownShift = Math.max(0, legEffArr(lg) - lg.arr_min);
  return Math.max(0, full - shownShift);
}

export function hasUnabsorbedChronicTrain(it: ResilientItinerary): boolean {
  const tns = it.transfer_nodes || [];
  return (it.legs || []).some((lg, i) => {
    if (i >= tns.length) return false;
    const tn = tns[i];
    if (!tn || tn.is_delayed_earlier_catch) return false;
    if (tn.catch_prob != null && tn.catch_prob >= 0.8) return false;
    const expDelay = legResidualOverrun(lg);
    const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
    const puf = buf - tn.min_transfer_min;
    return expDelay >= 12 && expDelay > puf - 1;
  });
}

export function transferRiskAssessment(
  it: ResilientItinerary,
  tn: TransferNode,
  idx: number,
  simulatedTripIds?: string[]
) {
  const leg = it.legs?.[idx];
  const nextLeg = it.legs?.[idx + 1];
  if (nextLeg?.live_canceled) {
    return { level: 'bad' as const, reason: 'Canceled onward train' };
  }
  if (leg?.live_canceled) {
    return { level: 'bad' as const, reason: 'Canceled incoming train' };
  }
  const cp = tn.catch_prob;
  const fb0 = tn.fallbacks?.[0];
  // One definition everywhere: the next catchable train after a missed transfer, measured by
  // how much later than Plan A's scheduled arrival you get there.
  const planSchedArr = it.has_delayed_earlier_catch ? itinEffArr(it) : it.scheduled_arr_min;
  const fbLater = fb0 ? fbLaterMin(fb0, planSchedArr) : null;
  const fbPenalty = fbLater != null ? Math.max(0, fbLater) : null;
  const withFallback = (base: string) =>
    fbPenalty != null && fbPenalty >= 20 ? `${base} · fallback ${fmtLater(fbPenalty)}` : base;

  if (tn.is_delayed_earlier_catch) {
    const recMiss = tn.recovery_miss_prob ?? 0;
    if (recMiss >= 0.15) {
      return {
        level: cp != null && cp < 0.7 ? ('bad' as const) : ('mid' as const),
        reason: `${pct(recMiss)} miss risk if ${formatTrainLabel(nextLeg?.route_short, nextLeg?.train_cat) || 'train'} recovers early`,
      };
    }
    if (cp != null && cp < 0.35) {
      return { level: 'bad' as const, reason: withFallback('likely miss') };
    }
    if (cp != null && cp < 0.5) {
      return { level: 'bad' as const, reason: withFallback('high miss risk') };
    }
    if (cp != null && cp < 0.72) {
      return { level: 'mid' as const, reason: 'delayed earlier catch' };
    }
    return {
      level: 'good' as const,
      reason: `catches delayed ${formatTrainLabel(nextLeg?.route_short, nextLeg?.train_cat) || 'train'}`,
    };
  }
  const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
  const puf = buf - tn.min_transfer_min;
  const schedBuf = tn.scheduled_buffer_min ?? buf;
  const schedPuf = schedBuf - tn.min_transfer_min;
  const liveArrDelay = (leg?.live_delay_min ?? 0) > 0 ? leg!.live_delay_min! : 0;
  const nextLiveDep = (nextLeg?.live_dep_delay_min ?? 0) > 0 ? nextLeg!.live_dep_delay_min! : 0;
  const netLiveOverrun = liveArrDelay - nextLiveDep;
  const expDelay = leg ? legResidualOverrun(leg) : 0;
  const telemMissing = Boolean(leg?.is_telemetry_missing);
  const isLiveDriven = Boolean(
    leg && !telemMissing && leg.live_delay_min != null && leg.live_delay_min >= 12 && expDelay <= liveArrDelay + 1
  );
  const hasTelemetry = Boolean(
    leg &&
      !telemMissing &&
      (leg.is_ml_forecast ||
        leg.live_delay_min != null ||
        leg.live_dep_delay_min != null ||
        leg.live_upstream_delay_min != null)
  );
  const isIncomingSim = Boolean(leg && simulatedTripIds?.includes(leg.trip_id));
  const srcTag = isIncomingSim ? 'sim' : 'live';
  const delayTag = isIncomingSim
    ? 'sim'
    : telemMissing
    ? 'no live feed · hist. avg'
    : isLiveDriven
    ? 'live'
    : hasTelemetry
    ? 'est.'
    : 'hist. avg';
  // Only escalate to 'bad' via point-estimate heuristics when no MC forecast exists or MC catch_prob < 0.72.
  const allowHeuristicBad = cp == null || cp < 0.72;
  if (allowHeuristicBad && liveArrDelay > 0 && netLiveOverrun > schedPuf) {
    return {
      level: 'bad' as const,
      reason: `Likely miss · ${formatTrainLabel(leg?.route_short, leg?.train_cat) || 'train'} ${srcTag} +${liveArrDelay}m breaks ${schedBuf}m gap`,
    };
  }
  if (allowHeuristicBad && expDelay >= 12 && expDelay > puf - 1) {
    return {
      level: 'bad' as const,
      reason: `${formatTrainLabel(leg?.route_short, leg?.train_cat) || 'train'} ${delayTag} +${expDelay}m breaks ${buf}m gap`,
    };
  }
  if (cp == null) {
    // No forecast: neither good nor bad (never rendered as a green "all clear").
    return { level: 'none' as const, reason: '' };
  }
  if (cp < 0.35) {
    return { level: 'bad' as const, reason: withFallback('likely miss') };
  }
  if (cp < 0.5) {
    return { level: 'bad' as const, reason: withFallback('high miss risk') };
  }
  if (cp < 0.72 && (fbPenalty == null || fbPenalty >= 45)) {
    return {
      level: 'bad' as const,
      reason: fbPenalty != null ? `tight · fallback ${fmtLater(fbPenalty)}` : 'tight · no fallback',
    };
  }
  if (cp < 0.72) {
    return {
      level: 'mid' as const,
      reason: fbPenalty != null && fbPenalty > 0 ? `fallback ${fmtLater(fbPenalty)}` : 'tight transfer',
    };
  }
  if (cp < 0.85) {
    return {
      level: 'mid' as const,
      reason: fbPenalty != null && fbPenalty >= 45 ? `fallback ${fmtLater(fbPenalty)}` : 'moderate risk',
    };
  }
  if (expDelay >= 12 && expDelay <= puf) {
    return {
      level: 'good' as const,
      reason: `${buf}m gap absorbs ${formatTrainLabel(leg?.route_short, leg?.train_cat) || 'train'} ${isIncomingSim ? 'sim' : telemMissing ? 'hist. avg' : isLiveDriven ? 'live' : hasTelemetry ? 'est.' : 'avg'} +${expDelay}m`,
    };
  }
  return { level: 'good' as const, reason: '' };
}

export function connectionOkColor(it: ResilientItinerary): string {
  const ok = it.transfers === 0 ? 1 : it.metrics?.prob_no_missed_transfer;
  if (ok == null) {
    const worstRisk = (it.transfer_nodes || []).some((tn, i) => transferRiskAssessment(it, tn, i).level === 'bad');
    return worstRisk ? 'var(--bad)' : 'var(--muted)';
  }
  if (ok >= 0.8) return 'var(--good)';
  const worstRisk = (it.transfer_nodes || []).some((tn, i) => transferRiskAssessment(it, tn, i).level === 'bad');
  if (worstRisk || ok < 0.5) return 'var(--bad)';
  return 'var(--mid)';
}

/** Tonal pill class for a colour returned by [`connectionOkColor`]. */
export function okToneClass(color: string): 'tone-bad' | 'tone-mid' | 'tone-good' | 'tone-neutral' {
  return color === 'var(--bad)'
    ? 'tone-bad'
    : color === 'var(--mid)'
    ? 'tone-mid'
    : color === 'var(--muted)'
    ? 'tone-neutral'
    : 'tone-good';
}

function isUnviableMultiTransfer(x: {
  transfers?: number;
  metrics?: { prob_no_missed_transfer?: number | null } | null;
}): boolean {
  return (x.transfers ?? 0) > 0 && x.metrics?.prob_no_missed_transfer != null && x.metrics.prob_no_missed_transfer < 0.05;
}

export function computeWindowRanking(
  shown: ResilientItinerary[],
  wActive: boolean,
  isPastFn?: (it: ResilientItinerary) => boolean,
  isInProgressFn?: (it: ResilientItinerary) => boolean
) {
  const active = shown.filter((x) => !isItineraryCanceled(x) && !(isPastFn && isPastFn(x)));
  if (!active.length) {
    return {
      winScore: () => 0,
      arrivalDominatedBy: new Map<string, ResilientItinerary>(),
      bestInWinId: null as string | null,
    };
  }
  const expDurOf = (x: ResilientItinerary) => x.metrics?.expected_duration_min ?? itinEffDur(x);
  const cvarDurOf = (x: ResilientItinerary) => x.metrics?.cvar90_duration_min ?? expDurOf(x);
  const expArrOf = (x: ResilientItinerary) => x.metrics?.expected_arr_min ?? itinEffArr(x);
  const cvarArrOf = (x: ResilientItinerary) => x.metrics?.cvar90_arr_min ?? expArrOf(x);
  const forecastedActive = active.filter((r) => Boolean(r.metrics?.has_forecast));
  const winMinExp = Math.min(
    ...(forecastedActive.length ? forecastedActive : active).map((x) => expDurOf(x))
  );
  const reliableOkOf = (x: ResilientItinerary): number | null => {
    if (x.transfers === 0) return 1;
    const p = x.metrics?.prob_no_missed_transfer;
    return p != null && Number.isFinite(p) ? Math.max(0, Math.min(1, p)) : null;
  };
  const winScore = (r: ResilientItinerary) => {
    const exp = expDurOf(r);
    const cvar = cvarDurOf(r);
    const speedExcess = Math.max(0, exp - (winMinExp + 18));
    const ok = reliableOkOf(r);
    // Real-world friction of missing Plan A and scrambling onto a fallback (~4m at 0% on-plan).
    const missPenalty = r.transfers > 0 && ok != null ? 4 * (1 - ok) : 0;
    return exp + 0.16 * (cvar - exp) + 0.8 * speedExcess + missPenalty;
  };
  const arrivalDominatedBy = new Map<string, ResilientItinerary>();
  if (wActive) {
    for (const r of active) {
      const rIp = Boolean(isInProgressFn && isInProgressFn(r));
      const rOk = reliableOkOf(r);
      let bestDom: ResilientItinerary | null = null;
      for (const a of active) {
        const aIp = Boolean(isInProgressFn && isInProgressFn(a));
        if (aIp && !rIp) continue;
        if (!a.metrics?.has_forecast && r.metrics?.has_forecast) continue;
        if (isUnviableMultiTransfer(a) && !isUnviableMultiTransfer(r)) continue;
        const aOk = reliableOkOf(a);
        if (aOk != null && rOk != null && aOk < 0.5 && rOk >= 0.5) continue;
        if (
          a.dep_min < r.dep_min &&
          expArrOf(a) <= expArrOf(r) &&
          cvarArrOf(a) <= cvarArrOf(r) + 5 &&
          expDurOf(a) <= expDurOf(r) + 30
        ) {
          if (!bestDom || a.dep_min < bestDom.dep_min) bestDom = a;
        }
      }
      if (bestDom) arrivalDominatedBy.set(r.id, bestDom);
    }
  }
  const forecastedNonDom = forecastedActive.filter((r) => !arrivalDominatedBy.has(r.id));
  const pool = forecastedNonDom.length ? forecastedNonDom : forecastedActive;
  const bestInWinId =
    [...pool].sort(
      (a, b) =>
        Number(Boolean(isInProgressFn && isInProgressFn(a))) -
          Number(Boolean(isInProgressFn && isInProgressFn(b))) ||
        Number(isUnviableMultiTransfer(a)) - Number(isUnviableMultiTransfer(b)) ||
        winScore(a) - winScore(b) ||
        (a.transfers ?? 0) - (b.transfers ?? 0) ||
        a.dep_min - b.dep_min
    )[0]?.id || null;
  return { winScore, arrivalDominatedBy, bestInWinId };
}

export function effectiveStyleParams(s: PlannerSearch) {
  const style: StylePreset = s.style || 'balanced';
  const preset = STYLE_PARAMS[style] || STYLE_PARAMS.balanced;
  return {
    style,
    theta: s.theta != null && Number.isFinite(s.theta) ? s.theta : preset.theta,
    miss: s.miss != null && Number.isFinite(s.miss) ? s.miss : preset.miss,
  };
}

export function collapsePmf10(pmf15?: number[]): number[] | null {
  if (!pmf15 || pmf15.length < 15) return null;
  return HIST10_GROUPS.map((idxs) => idxs.reduce((acc, idx) => acc + (pmf15[idx] || 0), 0));
}

export function hist10Zone(tn: TransferNode, centerMin: number) {
  const maxCatch = tn.max_catch_delay_min ?? Math.max(0, tn.scheduled_buffer_min - tn.min_transfer_min);
  if (centerMin <= maxCatch) return { outcomeIdx: 0, tone: 'var(--good)' };
  const fbs = tn.fallbacks || [];
  for (let fi = 0; fi < fbs.length; fi++) {
    const maxD = fbs[fi].max_trigger_delay_min ?? 999;
    if (centerMin <= maxD || fi === fbs.length - 1) {
      return { outcomeIdx: fi + 1, tone: fi === 0 ? 'var(--mid)' : 'var(--bad)' };
    }
  }
  return { outcomeIdx: 1, tone: 'var(--bad)' };
}

export function matchPeakIdx(peaks: ArrivalPeak[], tn: TransferNode | null, outcomeIdx: number): number {
  if (!peaks.length) return 0;
  if (outcomeIdx === 0) {
    const idx = peaks.findIndex((p) => p.is_plan_a);
    return idx >= 0 ? idx : 0;
  }
  const fb = tn?.fallbacks?.[outcomeIdx - 1];
  if (!fb) return 0;
  let bestIdx = 0;
  let bestDiff = Infinity;
  peaks.forEach((p, pi) => {
    const diff = Math.abs(p.arr_min - fb.expected_final_arr_min);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = pi;
    }
  });
  return bestIdx;
}

export interface CascadeSeg {
  a: number;
  b: number;
  l: number;
  t: string;
  dim?: boolean;
  overrun?: number;
}

export interface CascadeWait {
  a: number;
  b: number;
  txt: string;
  err?: boolean;
  dim?: boolean;
}

export interface CascadeScenario {
  id: string;
  title: string;
  sub: string;
  probVal: number;
  prob: string;
  cumProbVal?: number | null;
  cumProb?: string | null;
  arrMin: number;
  expArrMin?: number;
  totalDurMin: number;
  delta: string;
  isRare: boolean;
  impact: string;
  branchMin?: number;
  keepPrefix?: number;
  segs: CascadeSeg[];
  waits: CascadeWait[];
  delayExt?: { a: number; b: number; minDelay: number; missedCuts: number[] };
}

export function buildCascadeScenarios(it: ResilientItinerary): CascadeScenario[] {
  const legs = it.legs || [];
  const tns = it.transfer_nodes || [];
  const planEffDep = itinEffDep(it);
  const planEffArr = itinEffArr(it);
  const planSchedArr = it.has_delayed_earlier_catch ? planEffArr : it.scheduled_arr_min;
  // Plan A's own expected arrival: what you get if every transfer is caught (the itinerary-level
  // Monte-Carlo mean already blends in the fallback outcomes and would double count them).
  // For a single-leg direct itinerary without live DB arrival, align Plan A with the hero's MC mean.
  const isSingleDirectNoDb =
    it.transfers === 0 &&
    legs.length === 1 &&
    !legs[0].live_canceled &&
    legDbArrDelay(legs[0]) == null;
  const planExpArr =
    isSingleDirectNoDb && it.metrics?.expected_arr_min != null
      ? Math.round(it.metrics.expected_arr_min)
      : Math.round(itinEstArrMin(it));
  const planEffDur = itinEffDur(it);
  const hasItinForecast =
    it.metrics?.has_forecast === true ||
    it.metrics?.prob_no_missed_transfer != null;
  const hasCancelForecast =
    it.metrics?.has_forecast === true ||
    (it.legs?.[0]?.p_cancel != null &&
      it.forecast_status !== 'beyond_horizon' &&
      it.forecast_status !== 'completed');
  const probNoMiss = !hasItinForecast
    ? null
    : it.transfers === 0
    ? (it.metrics?.prob_no_missed_transfer ?? 1.0)
    : it.metrics?.prob_no_missed_transfer;
  const scens: CascadeScenario[] = [
    {
      id: 'A',
      title: 'Plan A',
      sub: it.has_delayed_earlier_catch ? 'Live catch' : 'On schedule',
      probVal: probNoMiss ?? 0,
      prob: probNoMiss != null ? pct(probNoMiss) : '—',
      arrMin: planSchedArr,
      expArrMin: Math.abs(planExpArr - planSchedArr) >= 2 ? planExpArr : undefined,
      totalDurMin: Math.max(1, planEffDur),
      delta: it.has_delayed_earlier_catch ? 'Live plan' : 'On plan',
      isRare: false,
      impact: it.transfers
        ? `Holds if you catch ${tns.map((t) => shortHubName(t.station_name)).join(' and ')}`
        : 'Direct train to destination',
      keepPrefix: legs.length,
      segs: legs.map((lg, i) => ({
        a: legEffDep(lg),
        b: legEffArr(lg),
        l: i,
        t: formatTrainLabel(lg.route_short, lg.train_cat),
        overrun: legShadowOverrun(lg),
      })),
      waits: tns.flatMap((tn, i) => {
        if (!legs[i] || !legs[i + 1]) return [];
        const risk = transferRiskAssessment(it, tn, i);
        const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
        return [{
          a: legEffArr(legs[i]),
          b: legEffDep(legs[i + 1]),
          txt: `${buf}m`,
          err: risk.level === 'bad',
        }];
      }),
    },
  ];

  const ocf = it.origin_cancel_fallbacks?.[0];
  if (ocf) {
    const jp = ocf.joint_prob ?? ocf.trigger_prob ?? 0;
    const fSegs: CascadeSeg[] = (ocf.fallback_legs || []).map((fl, k) => ({
      a: fl.dep_min,
      b: fl.arr_min,
      t: formatTrainLabel(fl.route_short),
      l: Math.min(3, k),
    }));
    if (fSegs.length) {
      const schedArrM =
        ocf.scheduled_final_arr_min ??
        (fSegs.length ? fSegs[fSegs.length - 1].b : Math.round(ocf.expected_final_arr_min));
      const expArrM = Math.round(ocf.expected_final_arr_min);
      const slip = fbLaterMin(ocf, planSchedArr) ?? schedArrM - planSchedArr;
      const slipTxt = fmtLater(slip);
      const fWaits: CascadeWait[] = [{ a: planEffDep, b: fSegs[0].a, txt: `${Math.max(0, fSegs[0].a - planEffDep)}m wait`, err: true }];
      for (let j = 0; j + 1 < fSegs.length; j++) {
        fWaits.push({ a: fSegs[j].b, b: fSegs[j + 1].a, txt: `${Math.max(0, fSegs[j + 1].a - fSegs[j].b)}m` });
      }
      scens.push({
        id: 'C0',
        title: `${formatTrainLabel(ocf.next_route_short)} ${fmtTime(ocf.next_dep_min)}`,
        sub: 'If cancelled',
        probVal: jp,
        prob: fmtScenarioProb(jp, hasCancelForecast && (ocf.joint_prob != null || ocf.trigger_prob != null)),
        arrMin: schedArrM,
        expArrMin: Math.abs(expArrM - schedArrM) >= 2 ? expArrM : undefined,
        totalDurMin: Math.max(1, schedArrM - planEffDep),
        delta: slipTxt,
        isRare: hasCancelForecast && jp < 0.05,
        impact: ocf.trigger_label,
        branchMin: planEffDep,
        keepPrefix: 0,
        segs: fSegs,
        waits: fWaits,
      });
    }
  }

  (it.transfer_nodes || []).forEach((tn, ti) => {
    const incLeg = legs[ti];
    const missedLeg = legs[ti + 1];
    if (!incLeg) return;
    const sortedFbs = (tn.fallbacks || [])
      .map((fb, origFi) => ({ fb, origFi }))
      .sort(
        (a, b) =>
          (a.fb.next_eff_dep_min ?? a.fb.next_dep_min) -
          (b.fb.next_eff_dep_min ?? b.fb.next_dep_min)
      );
    const missTrainDep = fbFirstDep(sortedFbs[0]?.fb.missed_dep_min, missedLeg ? legEffDep(missedLeg) : undefined);

    sortedFbs.forEach(({ fb, origFi }, fi) => {
      if (!fb.fallback_legs?.length) return;
      const condP = fb.trigger_prob ?? 0;
      const jp = fb.joint_prob ?? condP;
      const fbEffDep = fb.next_eff_dep_min ?? fb.next_dep_min;
      const prevArr = legEffArr(incLeg);
      const maxCatchTn = tn.max_catch_delay_min ?? Math.max(0, tn.scheduled_buffer_min - tn.min_transfer_min);
      const isCancelFb =
        !fb.is_recovery_fallback &&
        Boolean(fb.is_delayed_earlier_catch) &&
        fb.max_trigger_delay_min != null &&
        fb.max_trigger_delay_min <= maxCatchTn;
      const minD = fb.min_trigger_delay_min ?? Math.max(1, (missTrainDep - prevArr - tn.min_transfer_min) + 1);
      const prefixSegs: CascadeSeg[] = it.legs.slice(0, ti + 1).map((lg, k) => ({
        a: legEffDep(lg),
        b: legEffArr(lg),
        l: k,
        t: formatTrainLabel(lg.route_short, lg.train_cat),
        dim: true,
      }));
      let prevTailB = prevArr;
      const tailSegs: CascadeSeg[] = fb.fallback_legs.map((fl, k) => {
        const isLiveLaterStep = k > 0 && (fl.live_dep_delay_min ?? 0) > 0 && fl.dep_min < prevTailB;
        const shiftLive = (k === 0 && fb.is_delayed_earlier_catch) || isLiveLaterStep;
        const shiftDep = shiftLive ? Math.max(0, fl.live_dep_delay_min ?? 0) : 0;
        const shiftArr = shiftLive ? Math.max(0, fl.live_arr_delay_min ?? fl.live_dep_delay_min ?? 0) : 0;
        const segA = k === 0 && fb.is_delayed_earlier_catch ? fbEffDep : fl.dep_min + shiftDep;
        const segB = fl.arr_min + shiftArr;
        prevTailB = segB;
        return {
          a: segA,
          b: segB,
          l: Math.min(3, ti + 1 + k),
          t: formatTrainLabel(fl.route_short),
        };
      });

      const waits: CascadeWait[] = [];
      for (let k = 0; k < ti; k++) {
        const bufK = it.transfer_nodes[k].effective_buffer_min ?? it.transfer_nodes[k].scheduled_buffer_min;
        waits.push({ a: legEffArr(it.legs[k]), b: legEffDep(it.legs[k + 1]), txt: `${bufK}m`, dim: true });
      }
      const trigArr =
        fb.is_recovery_fallback || isCancelFb
          ? prevArr
          : Math.max(prevArr + minD, fb.expected_trigger_arr_min ?? prevArr + minD);
      const minTr = tn.min_transfer_min || 6;
      const waitFromTrigger = Math.max(0, tailSegs[0].a - trigArr);
      waits.push({
        a: trigArr,
        b: tailSegs[0].a,
        txt: waitFromTrigger >= 8 ? `${waitFromTrigger}m wait` : '',
      });

      const missedCuts = [Math.max(prevArr, missTrainDep - minTr + 1)];
      for (let pk = 0; pk < fi; pk++) {
        const pkDep = sortedFbs[pk].fb.next_eff_dep_min ?? sortedFbs[pk].fb.next_dep_min;
        missedCuts.push(Math.max(prevArr, pkDep - minTr + 1));
      }
      for (let j = 0; j + 1 < tailSegs.length; j++) {
        const w = Math.max(0, tailSegs[j + 1].a - tailSegs[j].b);
        waits.push({ a: tailSegs[j].b, b: tailSegs[j + 1].a, txt: w >= 25 ? `${w}m wait` : `${w}m` });
      }

      const schedArrM =
        fb.scheduled_final_arr_min ??
        (tailSegs.length ? tailSegs[tailSegs.length - 1].b : Math.round(fb.expected_final_arr_min));
      const expArrM = Math.round(fb.expected_final_arr_min);
      const slip = fbLaterMin(fb, planSchedArr) ?? schedArrM - planSchedArr;
      const slipTxt = fmtLater(slip);
      const headway = Math.max(0, fbEffDep - missTrainDep);
      const baseSub = fb.is_recovery_fallback
        ? `If ${fmtTime(fb.missed_dep_min ?? missTrainDep)} recovers`
        : isCancelFb
        ? 'If plan canceled'
        : minD >= 10
        ? `If ≥+${minD}m late`
        : `departs ${headway}m after ${formatTrainLabel(fb.missed_route_short) || 'the missed train'}`;
      const subTxt = fb.is_crowded_fallback ? `${baseSub} · Crowded fallback risk` : baseSub;
      const stayOnBoard = isStayOnBoardFallback(incLeg, fb);
      const expNote = Math.abs(expArrM - schedArrM) >= 2 ? `, ~${fmtTime(expArrM)} exp.` : '';
      const tailSummary = tailSegs.map((s) => `${s.t} ${fmtTime(s.a)}`).join(' → ');
      const actionTxt = stayOnBoard ? `stay on board ${tailSummary}` : `→ ${tailSummary}`;
      scens.push({
        id: `T${ti}F${origFi}`,
        title: formatFallbackTitle(fb, false, stayOnBoard),
        sub: subTxt,
        probVal: jp,
        prob: fmtScenarioProb(jp, hasItinForecast && (tn.catch_prob != null || jp > 0)),
        arrMin: schedArrM,
        expArrMin: Math.abs(expArrM - schedArrM) >= 2 ? expArrM : undefined,
        totalDurMin: Math.max(1, schedArrM - planEffDep),
        delta: slipTxt,
        isRare: hasItinForecast && jp < 0.05,
        branchMin: prevArr,
        keepPrefix: ti + 1,
        impact: `${
          hasItinForecast
            ? `${fmtScenarioProb(jp)} overall${
                Math.abs(jp - condP) >= 0.005
                  ? ` · ${pct(condP)} if aboard ${formatTrainLabel(incLeg.route_short, incLeg.train_cat)}`
                  : ''
              }: `
            : 'If missed (forecast unavailable): '
        }${
          fb.is_recovery_fallback
            ? `if ${formatTrainLabel(fb.missed_route_short) || 'plan'} ${fmtTime(fb.missed_dep_min ?? missTrainDep)} recovers`
            : isCancelFb
            ? `if ${formatTrainLabel(fb.missed_route_short) || 'plan'} ${fmtTime(fb.missed_dep_min ?? missTrainDep)} canceled`
            : `miss ${formatTrainLabel(fb.missed_route_short) || 'plan'} ${fmtTime(fb.missed_dep_min ?? missTrainDep)}`
        } at ${shortHubName(tn.station_name)} ${actionTxt} (${fmtTime(schedArrM)}${expNote})`,
        segs: [...prefixSegs, ...tailSegs],
        waits,
        delayExt: fb.is_recovery_fallback || isCancelFb ? undefined : { a: prevArr, b: trigArr, minDelay: minD, missedCuts },
      });
    });
  });

  const cumValues = cumulativeProbsByArrival(
    scens.map((sc) => ({
      arrMin: sc.arrMin,
      prob: sc.prob === '—' ? null : sc.probVal,
      isPrimary: sc.id === 'A',
    }))
  );
  return scens.map((sc, idx) => {
    const cumVal = cumValues[idx] ?? null;
    const cumStr = cumVal != null ? fmtScenarioProb(cumVal, true) : null;
    let updatedImpact = sc.impact;
    if (sc.id !== 'A' && sc.id !== 'C0' && hasItinForecast && cumStr != null && sc.prob !== '—') {
      const colonIdx = sc.impact.indexOf(': ');
      if (colonIdx > 0) {
        const prefix = sc.impact.slice(0, colonIdx);
        const condIdx = prefix.indexOf(' · ');
        const condFull = condIdx >= 0 ? prefix.slice(condIdx) : '';
        updatedImpact = `${cumStr} by ${fmtTime(sc.arrMin)} (+${sc.prob}${condFull})${sc.impact.slice(colonIdx)}`;
      }
    }
    return {
      ...sc,
      cumProbVal: cumVal,
      cumProb: cumStr,
      impact: updatedImpact,
    };
  });
}

function fbFirstDep(a?: number, b?: number): number {
  return a ?? b ?? 0;
}

export interface PruneWitness {
  witness: ResilientItinerary;
  reason: 'overtaken' | 'slower';
}

/**
 * Deduplicate stop-skipping canceled itinerary variants that collide on the same ID
 * (and drop canceled variants whose ID matches an active runnable itinerary).
 */
export function deduplicateItineraries(itins: ResilientItinerary[]): ResilientItinerary[] {
  if (itins.length <= 1) return itins;
  const activeIds = new Set<string>();
  for (const it of itins) {
    if (!it.is_canceled) activeIds.add(it.id);
  }
  const seenActive = new Set<string>();
  const seenCanceled = new Set<string>();
  const out: ResilientItinerary[] = [];
  for (const it of itins) {
    if (!it.is_canceled) {
      if (!seenActive.has(it.id)) {
        seenActive.add(it.id);
        out.push(it);
      }
    } else if (!activeIds.has(it.id) && !seenCanceled.has(it.id)) {
      seenCanceled.add(it.id);
      out.push(it);
    }
  }
  return out;
}

export function pruneSlowerConnections(
  allItins: ResilientItinerary[],
  opts: { bestTradeoffId?: string | null; deadlineMin?: number | null } = {}
): { kept: ResilientItinerary[]; hiddenBy: Map<string, PruneWitness> } {
  const hiddenBy = new Map<string, PruneWitness>();
  if (!allItins.length) return { kept: [], hiddenBy };

  const activeItins = allItins.filter((x) => !x.is_canceled);
  const canceledItins = allItins.filter((x) => x.is_canceled);

  // Collapse dead duplicate itineraries sharing the exact same canceled first leg
  // (dep_min, leg0.trip_id). Keep the single best representative per canceled departure;
  // rows whose first leg still runs (downstream cancellation) are never collapsed.
  const cancByOrigin = new Map<string, ResilientItinerary[]>();
  for (const it of canceledItins) {
    const l0 = it.legs?.[0];
    if (l0?.live_canceled && l0.trip_id) {
      const key = `${it.dep_min}|${l0.trip_id}`;
      const grp = cancByOrigin.get(key);
      if (grp) grp.push(it);
      else cancByOrigin.set(key, [it]);
    }
  }
  for (const grp of cancByOrigin.values()) {
    if (grp.length < 2) continue;
    grp.sort(
      (a, b) =>
        Number(b.id === opts.bestTradeoffId) - Number(a.id === opts.bestTradeoffId) ||
        a.transfers - b.transfers ||
        a.scheduled_arr_min - b.scheduled_arr_min ||
        String(a.id || '').localeCompare(String(b.id || ''))
    );
    const winner = grp[0];
    for (let i = 1; i < grp.length; i++) {
      hiddenBy.set(grp[i].id, { witness: winner, reason: 'overtaken' });
    }
  }
  const keptCanceled = canceledItins.filter((x) => !hiddenBy.has(x.id));
  if (!activeItins.length) {
    return { kept: keptCanceled, hiddenBy };
  }

  const dlActive =
    opts.deadlineMin != null && activeItins.some((x) => (x.metrics?.prob_arrive_by_deadline ?? 0) >= 0.05);

  const okProb = (x: ResilientItinerary) => (x.transfers === 0 ? 1.0 : (x.metrics?.prob_no_missed_transfer ?? 0));
  const expArrOf = (x: ResilientItinerary) => x.metrics?.expected_arr_min ?? itinEffArr(x);
  const cvarArrOf = (x: ResilientItinerary) => x.metrics?.cvar90_arr_min ?? expArrOf(x);
  const expDurOf = (x: ResilientItinerary) => x.metrics?.expected_duration_min ?? itinEffDur(x);

  // Reverse chronological order guarantees every pruned candidate has an already-kept witness departing at or after it
  const desc = [...activeItins].sort(
    (a, b) =>
      b.dep_min - a.dep_min ||
      Number(isUnviableMultiTransfer(a)) - Number(isUnviableMultiTransfer(b)) ||
      a.transfers - b.transfers ||
      expArrOf(a) - expArrOf(b) ||
      cvarArrOf(a) - cvarArrOf(b) ||
      okProb(b) - okProb(a) ||
      a.scheduled_arr_min - b.scheduled_arr_min ||
      String(a.id || '').localeCompare(String(b.id || ''))
  );

  const keptDesc: ResilientItinerary[] = [];

  const sameMinDominatedBy = (a: ResilientItinerary, b: ResilientItinerary): boolean => {
    if (a.dep_min !== b.dep_min) return false;
    const pDlA = a.metrics?.prob_arrive_by_deadline ?? 0;
    if (dlActive && pDlA >= 0.1 && pDlA - (b.metrics?.prob_arrive_by_deadline ?? 0) >= 0.05) {
      return false;
    }
    const bIsLateCatchOverNormal = Boolean(
      b.has_delayed_earlier_catch && !a.has_delayed_earlier_catch
    );
    if (bIsLateCatchOverNormal) return false;
    const arrSchedDiff = itinEffArr(b) - itinEffArr(a);
    const arrExpDiff = expArrOf(b) - expArrOf(a);
    const arrCvarDiff = cvarArrOf(b) - cvarArrOf(a);
    const pOkA = okProb(a);
    const pOkB = okProb(b);
    const okGain = pOkA - pOkB;

    const sameMinDup =
      (isUnviableMultiTransfer(a) || a.transfers >= b.transfers) &&
      arrSchedDiff <= 2 &&
      arrExpDiff <= 2 &&
      arrCvarDiff <= 5 &&
      okGain < 0.1;
    const expDomTol = isUnviableMultiTransfer(a) ? 5 : 0;
    const sameMinStrictDom =
      arrSchedDiff <= 0 &&
      arrExpDiff <= expDomTol &&
      okGain <= 0 &&
      a.transfers >= b.transfers &&
      (pOkA < 0.05 || arrCvarDiff <= 15);
    // Same-minute stochastic dominance including fallbacks: a sibling `b` departing
    // at the same minute with a later *scheduled* arrival still dominates `a` if its
    // full recourse distribution (expected arrival, CVaR90 tail, reliability, and
    // transfer count) is at least as good.
    const aHasFc =
      a.metrics?.expected_arr_min != null ||
      (a.transfers > 0 && a.metrics?.prob_no_missed_transfer != null);
    const bHasFc =
      b.metrics?.expected_arr_min != null &&
      (b.metrics?.cvar90_arr_min != null || a.metrics?.cvar90_arr_min == null) &&
      (b.transfers === 0 || b.metrics?.prob_no_missed_transfer != null);
    const unviableGhostTol =
      isUnviableMultiTransfer(a) && !isUnviableMultiTransfer(b) ? 3 : 0.5;
    const sameMinStochDom =
      !isUnviableMultiTransfer(b) &&
      (!aHasFc || bHasFc) &&
      a.transfers >= b.transfers &&
      arrExpDiff <= unviableGhostTol &&
      arrCvarDiff <= 0.5 &&
      okGain <= 0 &&
      (arrExpDiff < -0.5 ||
        arrCvarDiff < -0.5 ||
        okGain < -0.05 ||
        a.transfers > b.transfers ||
        (isUnviableMultiTransfer(a) && !isUnviableMultiTransfer(b)));
    // Exact structural fallback dominance (mirrors Rust `planner_views::prune_slower_connections`):
    // if `a` shares `dep_min` and identical leg prefix `0..=k` with viable sibling `b`
    // (`b.transfers <= a.transfers`, `b.eff_arr_min <= a.eff_arr_min`), and `a` has 0% catch
    // at transfer `k` whose highest-probability fallback IS `b.legs[k + 1]`, then `a` is
    // strictly dominated by `b` regardless of deterministic fallback vs MC estimator gap.
    const aTns = a.transfer_nodes || [];
    const aLegs = a.legs || [];
    const bLegs = b.legs || [];
    const sameMinFbDom =
      !isUnviableMultiTransfer(b) &&
      arrSchedDiff <= 0 &&
      okGain <= 0 &&
      a.transfers >= b.transfers &&
      aTns.some((tn, k) => {
        if (tn.catch_prob == null || tn.catch_prob > 0) return false;
        let topFb: { next_trip_id: string; joint_prob: number; trigger_prob: number } | null = null;
        for (const fb of tn.fallbacks || []) {
          if (!((fb.joint_prob ?? 0) > 0 || (fb.trigger_prob ?? 0) > 0)) continue;
          if (
            !topFb ||
            (fb.joint_prob ?? 0) > (topFb.joint_prob ?? 0) ||
            ((fb.joint_prob ?? 0) === (topFb.joint_prob ?? 0) &&
              (fb.trigger_prob ?? 0) > (topFb.trigger_prob ?? 0))
          ) {
            topFb = fb;
          }
        }
        const fbTid = topFb?.next_trip_id;
        if (!fbTid || aLegs.length <= k + 1 || bLegs.length <= k + 1) return false;
        for (let j = 0; j <= k; j++) {
          const la = aLegs[j];
          const lb = bLegs[j];
          if (!la?.trip_id || la.trip_id !== lb?.trip_id) return false;
        }
        return bLegs[k + 1]?.trip_id === fbTid;
      });

    return sameMinDup || sameMinStrictDom || sameMinStochDom || sameMinFbDom;
  };

  // When a strictly more reliable same-minute sibling (`okProb(winner) - okProb(prev) >= 0.10`)
  // is evaluated later because of minor MC expected-arrival jitter (<=2m), retroactively prune
  // any earlier-kept noisy sibling it dominates and redirect dangling witness links to `winner`.
  const backPruneSameMin = (winner: ResilientItinerary): void => {
    const pOkW = okProb(winner);
    const evictedIds = new Set<string>();
    let writeIdx = 0;
    for (let i = 0; i < keptDesc.length; i++) {
      const prev = keptDesc[i];
      if (
        prev.dep_min === winner.dep_min &&
        prev.transfers >= winner.transfers &&
        prev.id !== opts.bestTradeoffId &&
        pOkW - okProb(prev) >= 0.1 &&
        sameMinDominatedBy(prev, winner)
      ) {
        evictedIds.add(prev.id);
      } else {
        keptDesc[writeIdx++] = prev;
      }
    }
    keptDesc.length = writeIdx;
    if (evictedIds.size > 0) {
      for (const evId of evictedIds) {
        hiddenBy.set(evId, { witness: winner, reason: 'overtaken' });
      }
      for (const [k, w] of hiddenBy.entries()) {
        if (evictedIds.has(w.witness.id)) {
          hiddenBy.set(k, { witness: winner, reason: w.reason });
        }
      }
    }
  };

  for (const a of desc) {
    // Never prune the global best trade-off (including Check 1 sameMinDup /
    // stochOvertake), so `best_tradeoff_id` always points to a visible itinerary.
    if (a.id === opts.bestTradeoffId) {
      backPruneSameMin(a);
      keptDesc.push(a);
      continue;
    }
    let pruned: PruneWitness | null = null;
    const pOkA = okProb(a);
    const pDlA = a.metrics?.prob_arrive_by_deadline ?? 0;
    const aTns = a.transfer_nodes || [];
    const aLegs = a.legs || [];
    const aCatchable =
      pOkA >= 0.05 ||
      (aTns.length > 0 &&
        !aLegs.some((l) => l.live_canceled || (l.p_cancel ?? 0) >= 0.95) &&
        aTns.every((tn, idx) => {
          const leg = aLegs[idx];
          const effBuf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
          const floorWalk = tn.floor_walk_min ?? tn.min_transfer_min;
          const liveD = Math.max(0, leg?.live_delay_min ?? 0);
          const extraShift = Math.max(0, (leg?.expected_arr_delay_min ?? 0) - liveD);
          return effBuf >= floorWalk && effBuf - extraShift >= -3;
        }));

    for (const b of keptDesc) {
      const depDiff = b.dep_min - a.dep_min;
      if (depDiff < 0) continue;

      const arrSchedDiff = itinEffArr(b) - itinEffArr(a);
      const arrExpDiff = expArrOf(b) - expArrOf(a);
      const arrCvarDiff = cvarArrOf(b) - cvarArrOf(a);
      const pOkB = okProb(b);
      const okGain = pOkA - pOkB;
      const durSchedExtra = itinEffDur(a) - itinEffDur(b);

      // Guard 0: Arrive-by deadline protection
      if (dlActive && pDlA >= 0.1 && pDlA - (b.metrics?.prob_arrive_by_deadline ?? 0) >= 0.05) {
        continue;
      }

      // Check 1: Strict / Stochastic overtake (no backup exemption)
      const bIsLateCatchOverNormal = Boolean(
        b.has_delayed_earlier_catch && !a.has_delayed_earlier_catch
      );
      const blockStochOvertake =
        (arrSchedDiff >= 15 && aCatchable) || bIsLateCatchOverNormal;
      const stochOvertake =
        !blockStochOvertake &&
        depDiff > 0 &&
        arrExpDiff <= 2 &&
        arrCvarDiff <= 5 &&
        okGain <= 0.03;
      if (sameMinDominatedBy(a, b) || stochOvertake) {
        pruned = { witness: b, reason: 'overtaken' };
        break;
      }

      const maxBackupLead = Math.min(45, Math.max(30, 0.25 * expDurOf(b)));
      const maxMassiveLead = Math.min(120, Math.max(60, 0.5 * expDurOf(b)));
      const isDirectAdvantage = a.transfers === 0 && b.transfers >= 1 && depDiff <= 20;
      const massiveStochasticAdvantage =
        !isUnviableMultiTransfer(a) &&
        depDiff <= maxMassiveLead &&
        (arrCvarDiff >= 30 ||
          arrExpDiff >= 20 ||
          (okGain >= 0.15 && (arrExpDiff >= 5 || arrCvarDiff >= 15)));
      const isResilientBackup =
        massiveStochasticAdvantage ||
        (depDiff <= maxBackupLead &&
          (okGain >= 0.15 ||
            arrCvarDiff >= 15 ||
            arrExpDiff >= 10 ||
            isDirectAdvantage ||
            bIsLateCatchOverNormal ||
            (okGain >= 0.05 && arrExpDiff >= 3) ||
            (b.has_delayed_earlier_catch && (okGain >= 0.05 || arrExpDiff >= 5))));

      // Check 2: Scheduled arrival-wave overtake
      const nearArrTol = depDiff >= 15 ? 5 : 0;
      if (depDiff > 0 && arrSchedDiff <= nearArrTol && !isResilientBackup) {
        pruned = { witness: b, reason: 'overtaken' };
        break;
      }

      // Check 3: Excessively slow non-overtaken detour
      const minSlowExtra = Math.max(25, Math.min(45, 0.2 * itinEffDur(b)));
      const maxSmallArrGain = Math.min(30, 0.35 * depDiff);
      if (
        depDiff > 0 &&
        arrSchedDiff > nearArrTol &&
        durSchedExtra >= minSlowExtra &&
        arrSchedDiff <= maxSmallArrGain &&
        arrExpDiff <= maxSmallArrGain &&
        !isResilientBackup
      ) {
        pruned = { witness: b, reason: 'slower' };
        break;
      }
    }

    if (pruned) {
      hiddenBy.set(a.id, pruned);
    } else {
      backPruneSameMin(a);
      keptDesc.push(a);
    }
  }

  const kept = [...keptDesc.reverse(), ...keptCanceled].sort(
    (a, b) =>
      a.dep_min - b.dep_min ||
      Number(Boolean(a.is_canceled)) - Number(Boolean(b.is_canceled)) ||
      a.scheduled_arr_min - b.scheduled_arr_min
  );
  return { kept, hiddenBy };
}

export interface CondensedRowGroup {
  primary: ResilientItinerary;
  alternatives: readonly ResilientItinerary[];
}

const EMPTY_CONDENSED_ALTS: readonly ResilientItinerary[] = Object.freeze([]);

/**
 * Condenses surviving same-departure alternatives into the first/primary card for that
 * departure slot (when `enabled` is true, i.e. "Show only fastest" mode), preserving
 * canceled rows, deadline boundaries, and past/in-progress states as separate entries.
 */
export function condenseSameDepartureRows(
  ordered: ResilientItinerary[],
  opts: {
    enabled: boolean;
    isPast: (it: ResilientItinerary) => boolean;
    isInProgress?: (it: ResilientItinerary) => boolean;
    isAfterDeadline: (it: ResilientItinerary) => boolean;
  }
): CondensedRowGroup[] {
  if (!opts.enabled || ordered.length <= 1) {
    return ordered.map((primary) => ({ primary, alternatives: EMPTY_CONDENSED_ALTS }));
  }
  const groups: Array<{ primary: ResilientItinerary; alternatives: ResilientItinerary[] | null }> = [];
  const byKey = new Map<string, { primary: ResilientItinerary; alternatives: ResilientItinerary[] | null }>();
  for (const it of ordered) {
    if (isItineraryCanceled(it)) {
      groups.push({ primary: it, alternatives: null });
      continue;
    }
    const key = `${it.dep_min}|${opts.isAfterDeadline(it) ? 1 : 0}|${opts.isPast(it) ? 1 : 0}|${opts.isInProgress?.(it) ? 1 : 0}`;
    const existing = byKey.get(key);
    if (existing) {
      if (!existing.alternatives) existing.alternatives = [it];
      else existing.alternatives.push(it);
    } else {
      const grp = { primary: it, alternatives: null };
      byKey.set(key, grp);
      groups.push(grp);
    }
  }
  return groups.map((g) => ({
    primary: g.primary,
    alternatives: g.alternatives ?? EMPTY_CONDENSED_ALTS,
  }));
}

/**
 * Formats the collapsed disclosure summary for condensed same-departure alternatives
 * attached to a primary list card (e.g. `1 slower alternative · 16:41 (98%)`).
 */
export function formatCondensedAlternativesSummary(
  primary: ResilientItinerary,
  alternatives: readonly ResilientItinerary[],
  opts: { bestTradeoffId?: string | null; bestInWinId?: string | null; otherPrefix?: boolean } = {}
): string {
  const n = alternatives.length;
  if (n === 0) return '';
  const primaryEffArr = Math.round(itinEffArr(primary));
  const effArr = (it: ResilientItinerary): number => Math.round(itinEffArr(it));
  const allSlower = alternatives.every((a) => effArr(a) > primaryEffArr);
  const allFaster = alternatives.every((a) => effArr(a) < primaryEffArr);
  const qualifier = allSlower ? 'slower ' : allFaster ? 'faster ' : '';
  const otherPrefix = Boolean(opts.otherPrefix);
  const lead = otherPrefix ? 'other ' : '';
  const noun = otherPrefix
    ? n === 1
      ? 'alt'
      : 'alts'
    : n === 1
    ? 'alternative'
    : 'alternatives';
  const hasBest = alternatives.some(
    (a) => a.id === opts.bestTradeoffId || a.id === opts.bestInWinId
  );
  const bestSuffix = hasBest ? ' · Best' : '';

  const okLabel = (it: ResilientItinerary): string => {
    if (it.transfers === 0) return 'Direct';
    if (it.metrics?.prob_no_missed_transfer != null) return pct(it.metrics.prob_no_missed_transfer);
    return `${it.transfers} chg`;
  };

  if (n === 1) {
    const alt = alternatives[0];
    return `1 ${lead}${qualifier}${noun} · ${fmtTime(effArr(alt))} (${okLabel(alt)}${bestSuffix})`;
  }

  let minArr = effArr(alternatives[0]);
  let maxArr = minArr;
  let bestOk: number | null = null;
  let anyDirect = false;
  for (const a of alternatives) {
    const aArr = effArr(a);
    if (aArr < minArr) minArr = aArr;
    if (aArr > maxArr) maxArr = aArr;
    if (a.transfers === 0) {
      anyDirect = true;
      bestOk = 1.0;
    } else if (a.metrics?.prob_no_missed_transfer != null) {
      bestOk = bestOk == null ? a.metrics.prob_no_missed_transfer : Math.max(bestOk, a.metrics.prob_no_missed_transfer);
    }
  }
  const arrRange = minArr === maxArr ? fmtTime(minArr) : `${fmtTime(minArr)}–${fmtTime(maxArr)}`;
  const relPart = anyDirect ? 'Direct' : bestOk != null ? `up to ${pct(bestOk)}` : '';
  const paren = relPart ? ` (${relPart}${bestSuffix})` : bestSuffix ? ` (${bestSuffix.slice(3)})` : '';
  return `${n} ${lead}${qualifier}${noun} · ${arrRange}${paren}`;
}

export interface CurvePoint {
  x: number;
  y: number; // normalized 0..1
}

export interface ArrivalLobeZone {
  peakIdx: number;
  peak: ArrivalPeak;
  startMin: number;
  endMin: number;
  crestMin: number;
  crestY: number; // normalized 0..1
  tone: string;
  outOfRange: boolean;
}

export interface ArrivalDensityCurve {
  xMin: number;
  xMax: number;
  points: CurvePoint[];
  lobes: ArrivalLobeZone[];
  ticks: number[];
  tailProb: number;
}

/**
 * Build a smooth continuous multimodal density curve on a true linear clock-time axis
 * using boundary-reflected Gaussian KDE over the 2-minute Monte Carlo arrival_density bins.
 */
export function buildArrivalDensityCurve(
  density: ArrivalDensity | undefined,
  peaks: ArrivalPeak[],
  scheduledArrMin: number,
  p90ArrMin: number,
  deadlineMin?: number | null
): ArrivalDensityCurve | null {
  const hasBins = Boolean(density && density.bins && density.bins.length > 0 && density.step_min > 0);
  if (!hasBins && !peaks.length) return null;

  let loBound: number;
  let dataEnd: number;
  let tailProb = 0;

  if (hasBins && density) {
    loBound = Math.min(density.start_min, scheduledArrMin);
    let lastNz = 0;
    for (let i = density.bins.length - 1; i >= 0; i--) {
      if (density.bins[i] > 0) {
        lastNz = i;
        break;
      }
    }
    dataEnd = density.start_min + (lastNz + 1) * density.step_min;
    tailProb = density.tail_prob || 0;
  } else {
    loBound = Math.min(scheduledArrMin, ...peaks.map((p) => p.min_arr_min ?? p.arr_min));
    dataEnd = Math.max(scheduledArrMin + 12, ...peaks.map((p) => p.max_arr_min ?? p.arr_min + 8));
  }

  const xMin = loBound;
  let xMax = Math.max(xMin + 24, dataEnd + 6, Math.min(dataEnd + 36, p90ArrMin + 4));
  if (deadlineMin != null && deadlineMin >= xMin - 6 && deadlineMin <= dataEnd + 45) {
    xMax = Math.max(xMax, deadlineMin + 4);
  }
  const span = Math.max(24, xMax - xMin);
  const h = Math.max(1.8, Math.min(4.2, span * 0.032));
  const inv2h2 = 1 / (2 * h * h);

  const nSamples = 96;
  const xs: number[] = [];
  const rawYs: number[] = [];

  for (let i = 0; i <= nSamples; i++) {
    const t = xMin + (span * i) / nSamples;
    xs.push(t);
    let val = 0;
    if (hasBins && density) {
      const bins = density.bins;
      const step = density.step_min;
      const start = density.start_min;
      for (let k = 0; k < bins.length; k++) {
        const cnt = bins[k];
        if (cnt <= 0) continue;
        const c = start + (k + 0.5) * step;
        const d1 = t - c;
        const d2 = t - (2 * loBound - c);
        val += cnt * (Math.exp(-d1 * d1 * inv2h2) + Math.exp(-d2 * d2 * inv2h2));
      }
    } else {
      for (const pk of peaks) {
        const c = pk.arr_min;
        const d1 = t - c;
        const d2 = t - (2 * loBound - c);
        val += pk.prob * (Math.exp(-d1 * d1 * inv2h2) + Math.exp(-d2 * d2 * inv2h2));
      }
    }
    rawYs.push(val);
  }

  const maxY = Math.max(1e-9, ...rawYs);
  const points: CurvePoint[] = xs.map((x, i) => ({ x, y: rawYs[i] / maxY }));

  const evalIdx = (t: number) => Math.max(0, Math.min(nSamples, Math.round(((t - xMin) / span) * nSamples)));

  // Partition visible peaks into contiguous non-overlapping clip zones separated at natural density valleys
  const visibleEntries: Array<{ peakIdx: number; peak: ArrivalPeak }> = [];
  const outOfRangeEntries: Array<{ peakIdx: number; peak: ArrivalPeak }> = [];
  peaks.forEach((pk, pi) => {
    const pkStart = pk.min_arr_min ?? pk.arr_min;
    if (pk.is_tail && pkStart >= xMax - 1 && pk.arr_min > xMax) {
      outOfRangeEntries.push({ peakIdx: pi, peak: pk });
    } else {
      visibleEntries.push({ peakIdx: pi, peak: pk });
    }
  });
  visibleEntries.sort((a, b) => a.peak.arr_min - b.peak.arr_min);

  const splits: number[] = [];
  for (let i = 0; i + 1 < visibleEntries.length; i++) {
    const a = visibleEntries[i].peak;
    const b = visibleEntries[i + 1].peak;
    const loS = Math.max(xMin, Math.min(a.arr_min, b.arr_min));
    const hiS = Math.min(xMax, Math.max(a.arr_min, b.arr_min));
    if (hiS - loS <= 2) {
      splits.push((loS + hiS) / 2);
      continue;
    }
    // Prefer searching for the density valley near the gap between a.max_arr_min and b.min_arr_min
    const gapLo = Math.max(loS + 1, Math.min(hiS - 1, (a.max_arr_min ?? a.arr_min) - 3));
    const gapHi = Math.min(hiS - 1, Math.max(gapLo, (b.min_arr_min ?? b.arr_min) + 3));
    const i0 = evalIdx(gapLo);
    const i1 = evalIdx(gapHi);
    let minIdx = Math.floor((i0 + i1) / 2);
    let minVal = Infinity;
    for (let idx = i0; idx <= i1; idx++) {
      if (points[idx].y < minVal) {
        minVal = points[idx].y;
        minIdx = idx;
      }
    }
    splits.push(points[minIdx].x);
  }

  const lobes: ArrivalLobeZone[] = visibleEntries.map(({ peakIdx, peak }, vi) => {
    const startMin = vi === 0 ? xMin : splits[vi - 1];
    const endMin = vi === visibleEntries.length - 1 ? xMax : splits[vi];
    const i0 = evalIdx(startMin);
    const i1 = Math.max(i0, evalIdx(endMin));
    // Prefer a genuine interior local maximum (or left chart boundary for the first lobe)
    // so a lobe on the rising shoulder of a larger neighbor places its callout over its own center
    // rather than piling onto the shared valley/border.
    let crestIdx = -1;
    let crestY = -1;
    for (let idx = i0; idx <= i1; idx++) {
      const y = points[idx].y;
      const isLeftOk = idx === 0 || y >= points[idx - 1].y - 1e-6;
      const isRightOk = idx === nSamples || y >= points[idx + 1].y - 1e-6;
      const isInteriorPeak = idx > i0 && idx < i1 && isLeftOk && isRightOk;
      const isOuterEdgePeak = (vi === 0 && idx === i0 && isRightOk) || (vi === visibleEntries.length - 1 && idx === i1 && isLeftOk);
      if ((isInteriorPeak || isOuterEdgePeak) && y > crestY) {
        crestY = y;
        crestIdx = idx;
      }
    }
    if (crestIdx < 0) {
      const margin = (endMin - startMin) * 0.2;
      const clampedArr = Math.max(startMin + margin, Math.min(endMin - margin, peak.arr_min));
      crestIdx = Math.max(i0, Math.min(i1, evalIdx(clampedArr)));
      crestY = points[crestIdx]?.y ?? 0;
    }
    const tone = peak.is_plan_a ? 'var(--good)' : peak.is_tail || vi >= 2 ? 'var(--bad)' : 'var(--mid)';
    return {
      peakIdx,
      peak,
      startMin,
      endMin,
      crestMin: points[crestIdx].x,
      crestY: Math.max(0, crestY),
      tone,
      outOfRange: false,
    };
  });

  outOfRangeEntries.forEach(({ peakIdx, peak }) => {
    lobes.push({
      peakIdx,
      peak,
      startMin: xMax,
      endMin: xMax,
      crestMin: xMax,
      crestY: 0,
      tone: 'var(--bad)',
      outOfRange: true,
    });
  });

  // Clean linear clock-time ticks (4-5 ticks)
  const tickStep = span <= 35 ? 10 : span <= 65 ? 15 : span <= 95 ? 20 : span <= 150 ? 30 : 60;
  const firstTick = Math.ceil(xMin / tickStep) * tickStep;
  const ticks: number[] = [];
  for (let t = firstTick; t <= xMax + 0.01; t += tickStep) {
    ticks.push(t);
  }
  if (!ticks.length || ticks[0] - xMin > tickStep * 0.65) {
    ticks.unshift(Math.round(xMin));
  }

  return { xMin, xMax, points, lobes, ticks, tailProb };
}

export interface DelayPdfZone {
  outcomeIdx: number;
  startMin: number;
  endMin: number;
  tone: string;
}

export interface DelayPdfCurve {
  maxX: number;
  points: CurvePoint[];
  zones: DelayPdfZone[];
  ticks: number[];
  tailProb: number;
}

const DEFAULT_DELAY_BIN_UPPER = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 95, 130, 10000];

/**
 * Reconstruct a smooth, non-negative continuous delay PDF from the 15-bin empirical PMF
 * via Fritsch-Carlson monotone cubic Hermite (PCHIP) spline differentiation of the CDF.
 */
export function buildDelayPdfCurve(
  pmf15: number[] | undefined,
  binUpper: number[] | undefined,
  maxCatch: number,
  fallbacks: FallbackOption[] = [],
  liveObs?: number | null
): DelayPdfCurve | null {
  if (!pmf15 || pmf15.length < 15) return null;
  const upper = binUpper && binUpper.length >= 15 ? binUpper : DEFAULT_DELAY_BIN_UPPER;

  // Build 16 empirical CDF knots: bin 0 (<=0m) collects censored early/on-time mass (-inf, 0.5].
  // When bin 0 is an on-time mode (>=25% mass), give it a realistic 2-min on-time band [-1.5, 0.5].
  // When bin 0 is merely the left-censored tail of a delayed train (<25% mass), match the
  // adjacent bin-1 density so PCHIP never produces an artificial upturn/spike at x = 0.
  const p0 = Math.max(0, pmf15[0] || 0);
  const p1 = Math.max(0, pmf15[1] || 0);
  const bin0Width =
    p0 > 1e-6 && p0 < 0.25 && p1 > 1e-6 ? Math.max(2.0, Math.min(12.0, p0 / p1)) : 2.0;
  const xs: number[] = [upper[0] + 0.5 - bin0Width];
  for (let i = 0; i < 14; i++) {
    xs.push(upper[i] + 0.5);
  }
  xs.push(190);

  const rawCdf: number[] = [0];
  let acc = 0;
  for (let i = 0; i < 15; i++) {
    acc += Math.max(0, pmf15[i] || 0);
    rawCdf.push(acc);
  }
  const total = rawCdf[15] > 1e-9 ? rawCdf[15] : 1;
  const Fs = rawCdf.map((v) => Math.min(1, v / total));
  Fs[15] = 1;

  // Fritsch-Carlson / Fritsch-Butland monotone PCHIP derivatives d[0..15]
  const m = xs.length; // 16
  const h: number[] = [];
  const delta: number[] = [];
  for (let k = 0; k < m - 1; k++) {
    const hk = xs[k + 1] - xs[k];
    h.push(hk);
    delta.push(Math.max(0, (Fs[k + 1] - Fs[k]) / hk));
  }

  const d: number[] = new Array(m).fill(0);
  for (let k = 1; k < m - 1; k++) {
    if (delta[k - 1] <= 1e-12 || delta[k] <= 1e-12) {
      d[k] = 0;
    } else {
      const w1 = 2 * h[k] + h[k - 1];
      const w2 = h[k] + 2 * h[k - 1];
      d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
    }
  }
  // Flat left endpoint slope (no 3-point overshoot on left-censored <=0m bin)
  d[0] = delta[0];
  if (delta[m - 2] > 1e-12) {
    const dn = ((2 * h[m - 2] + h[m - 3]) * delta[m - 2] - h[m - 2] * delta[m - 3]) / (h[m - 2] + h[m - 3]);
    d[m - 1] = Math.max(0, Math.min(3 * delta[m - 2], dn));
  }

  const evalPdfAndCdf = (x: number): { pdf: number; cdf: number } => {
    if (x <= xs[0]) return { pdf: 0, cdf: 0 };
    if (x >= xs[m - 1]) return { pdf: 0, cdf: 1 };
    let k = 0;
    while (k + 1 < m - 1 && x > xs[k + 1]) k++;
    const hk = h[k];
    const t = Math.max(0, Math.min(1, (x - xs[k]) / hk));
    const t2 = t * t;
    const t3 = t2 * t;
    const pdf = Math.max(
      0,
      6 * t * (1 - t) * delta[k] + (3 * t2 - 4 * t + 1) * d[k] + (3 * t2 - 2 * t) * d[k + 1]
    );
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    const cdf = Math.max(0, Math.min(1, h00 * Fs[k] + h10 * hk * d[k] + h01 * Fs[k + 1] + h11 * hk * d[k + 1]));
    return { pdf, cdf };
  };

  // Estimate 50th and 96th percentile delays to pick a well-proportioned linear x-axis maxX
  let q50 = 0;
  let q96 = 25;
  for (let k = 0; k < m - 1; k++) {
    if (Fs[k + 1] >= 0.5 && q50 === 0) {
      const frac = Fs[k + 1] > Fs[k] ? (0.5 - Fs[k]) / (Fs[k + 1] - Fs[k]) : 0;
      q50 = Math.max(0, xs[k] + frac * h[k]);
    }
    if (Fs[k + 1] >= 0.96) {
      const frac = Fs[k + 1] > Fs[k] ? (0.96 - Fs[k]) / (Fs[k + 1] - Fs[k]) : 0;
      q96 = Math.max(0, xs[k] + frac * h[k]);
      break;
    }
  }
  const fb0Max = fallbacks[0]?.max_trigger_delay_min;
  const allowWideAxis = q50 > 45 || (liveObs != null && liveObs > 60) || maxCatch > 75;
  const capLim = allowWideAxis ? 145 : 82;
  let rawMax = Math.max(20, maxCatch + 10, Math.min(q96 + 8, capLim));
  if (allowWideAxis && liveObs != null && liveObs > 0) {
    rawMax = Math.max(rawMax, Math.min(liveObs + 15, 145));
  }
  if (fb0Max != null && fb0Max > maxCatch && fb0Max < 75) {
    rawMax = Math.max(rawMax, Math.min(fb0Max + 8, capLim));
  }
  const niceCaps = allowWideAxis ? [20, 30, 40, 45, 60, 75, 90, 120, 150] : [20, 30, 40, 45, 60, 75, 90];
  const maxX = niceCaps.find((c) => c >= rawMax) ?? niceCaps[niceCaps.length - 1];

  const nSamples = 96;
  const rawPoints: Array<{ x: number; y: number }> = [];
  for (let i = 0; i <= nSamples; i++) {
    const x = (maxX * i) / nSamples;
    rawPoints.push({ x, y: evalPdfAndCdf(x).pdf });
  }
  const maxY = Math.max(1e-9, ...rawPoints.map((p) => p.y));
  const points: CurvePoint[] = rawPoints.map((p) => ({ x: p.x, y: p.y / maxY }));
  const tailProb = Math.max(0, 1 - evalPdfAndCdf(maxX).cdf);

  // Build exact cutoff clip zones aligned with Puf +Xm and non-recovery fallback max_trigger_delay_min
  const zones: DelayPdfZone[] = [];
  const cut0 = Math.min(maxX, maxCatch <= 0 ? 0.5 : maxCatch);
  zones.push({ outcomeIdx: 0, startMin: 0, endMin: cut0, tone: 'var(--good)' });

  const spatialFbs = fallbacks
    .map((fb, fi) => ({ fb, fi }))
    .filter(({ fb }) => fb.max_trigger_delay_min == null || fb.max_trigger_delay_min > cut0);
  let cursor = cut0;
  if (spatialFbs.length > 0) {
    spatialFbs.forEach(({ fb, fi }, sIdx) => {
      if (cursor >= maxX) return;
      const isLast = sIdx === spatialFbs.length - 1;
      const fbUpper = fb.max_trigger_delay_min != null ? Math.min(maxX, fb.max_trigger_delay_min) : maxX;
      const zEnd = isLast ? maxX : Math.max(cursor, fbUpper);
      if (zEnd > cursor) {
        zones.push({
          outcomeIdx: fi + 1,
          startMin: cursor,
          endMin: zEnd,
          tone: sIdx === 0 ? 'var(--mid)' : 'var(--bad)',
        });
        cursor = zEnd;
      }
    });
  }
  if (cursor < maxX) {
    zones.push({
      outcomeIdx: Math.max(1, fallbacks.length),
      startMin: cursor,
      endMin: maxX,
      tone: spatialFbs.length <= 1 ? 'var(--mid)' : 'var(--bad)',
    });
  }

  const tickStep = maxX <= 20 ? 5 : maxX <= 40 ? 10 : maxX <= 60 ? 15 : maxX <= 90 ? 20 : 30;
  const ticks: number[] = [];
  for (let t = 0; t <= maxX; t += tickStep) {
    ticks.push(t);
  }
  if (ticks[ticks.length - 1] !== maxX && maxX - ticks[ticks.length - 1] >= tickStep * 0.6) {
    ticks.push(maxX);
  }

  return { maxX, points, zones, ticks, tailProb };
}

/** Shallow equality for PlannerSearch objects (treating omitted keys and `undefined` as equal). */
export function shallowSearchEqual(a: PlannerSearch, b: PlannerSearch): boolean {
  if (a === b) return true;
  const aRec = a as Record<string, unknown>;
  const bRec = b as Record<string, unknown>;
  const keys = new Set([...Object.keys(aRec), ...Object.keys(bRec)]);
  for (const k of keys) {
    if (aRec[k] !== bRec[k]) return false;
  }
  return true;
}

/**
 * Reset date/time/window fields to live departures right now while preserving corridor,
 * ticket/walk/style preferences, chart/sort toggles, and active simulation overrides.
 */
export function resetSearchToNow(prev: PlannerSearch): PlannerSearch {
  const next: PlannerSearch = { ...prev };
  delete next.date;
  delete next.time;
  delete next.timeMode;
  delete next.winStart;
  delete next.winSpan;
  return next;
}

export function formatBoardingBucket(bucket: BoardingBucket): string {
  switch (bucket) {
    case 'front':
      return 'Board front';
    case 'middle':
      return 'Board middle';
    case 'back':
      return 'Board back';
  }
}

export function formatBoardingLabel(
  suggestion: Pick<BoardingPositionSuggestion, 'bucket' | 'sector_range' | 'coach_range'>
): string {
  const parts: string[] = [formatBoardingBucket(suggestion.bucket)];
  const sector = typeof suggestion.sector_range === 'string' ? suggestion.sector_range.trim() : '';
  const coach = typeof suggestion.coach_range === 'string' ? suggestion.coach_range.trim() : '';
  if (sector) parts.push(`Sectors ${sector}`);
  if (coach) parts.push(`Coaches ${coach}`);
  return parts.join(' · ');
}

export function formatBoardingSavings(
  suggestion: Pick<BoardingPositionSuggestion, 'estimated_savings_m' | 'estimated_savings_sec'>
): string {
  const distM = Number.isFinite(suggestion.estimated_savings_m)
    ? Math.max(0, Math.round(suggestion.estimated_savings_m))
    : 0;
  const sec = Number.isFinite(suggestion.estimated_savings_sec)
    ? Math.max(0, Math.round(suggestion.estimated_savings_sec))
    : 0;
  if (sec >= 60) {
    const mins = Math.max(1, Math.round(sec / 60));
    return `saves ~${distM} m (~${mins} min)`;
  }
  return `saves ~${distM} m (~${sec} s)`;
}

const BOARDING_EXIT_PATTERNS: Array<[string, RegExp]> = [
  'central underpass',
  'head concourse',
  'underpass',
  'overpass',
  'escalator',
  'elevator',
  'stairs',
  'ramp',
  'exit',
].map((label) => [label, new RegExp(`\\b${label}\\b`)]);

export function boardingExitLabel(rationale?: string | null): string {
  const lower = (rationale || '').toLowerCase();
  for (const [label, pattern] of BOARDING_EXIT_PATTERNS) {
    if (pattern.test(lower)) return label;
  }
  return 'exit';
}

export function formatBoardingCloser(
  suggestion: Pick<BoardingPositionSuggestion, 'estimated_savings_m' | 'estimated_savings_sec' | 'rationale'>
): string {
  const distM = Number.isFinite(suggestion.estimated_savings_m)
    ? Math.max(0, Math.round(suggestion.estimated_savings_m))
    : 0;
  const sec = Number.isFinite(suggestion.estimated_savings_sec)
    ? Math.max(0, Math.round(suggestion.estimated_savings_sec))
    : 0;
  const timeTxt = sec >= 60 ? `~${Math.max(1, Math.round(sec / 60))} min` : `~${sec}s`;
  const exitLabel = boardingExitLabel(suggestion.rationale);
  return `${distM}m closer to ${exitLabel} (${timeTxt})`;
}

export function isTightTransfer(
  it: ResilientItinerary,
  tn: TransferNode | null | undefined,
  idx: number,
  activeWalkMin?: number | null,
  simulatedTripIds?: string[]
): boolean {
  if (!tn) return false;
  const effBuf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
  const walk = activeWalkMin ?? tn.min_transfer_min;
  if (walk > effBuf) return true;
  const cp = tn.catch_prob;
  if (cp != null && cp < 0.72) return true;
  const risk = transferRiskAssessment(it, tn, idx, simulatedTripIds);
  if (risk.level === 'bad') return true;
  if (tn.is_delayed_earlier_catch && (tn.recovery_miss_prob ?? 0) >= 0.15) return true;
  if (cp == null && effBuf - walk <= 2) return true;
  return false;
}

export function shouldShowBoardingBadgeOnLeg(
  it: ResilientItinerary,
  legIdx: number,
  boardingSuggestion: BoardingPositionSuggestion | null | undefined,
  activeWalkMin?: number | null,
  simulatedTripIds?: string[]
): boolean {
  if (!boardingSuggestion) return false;
  const tn = it.transfer_nodes?.[legIdx];
  if (!tn) return false;
  return isTightTransfer(it, tn, legIdx, activeWalkMin, simulatedTripIds);
}

export function boardingTierLabel(tier: BoardingTier): string {
  switch (tier) {
    case 'tier_a':
      return 'Live formation';
    case 'tier_b':
      return 'Stopping rule';
    case 'tier_c':
      return 'Layout prior';
  }
}

export function legPortionWarningText(
  lg: Pick<LegInfo, 'live_canceled' | 'boarding_suggestion' | 'portion_warning'>,
  boardingTipsShown = true
): string | null {
  if (lg.live_canceled) return null;
  if (boardingTipsShown && lg.boarding_suggestion != null) return null;
  const note =
    !boardingTipsShown && lg.boarding_suggestion?.portion_note
      ? lg.boarding_suggestion.portion_note.trim()
      : '';
  if (note) return note;
  const text = typeof lg.portion_warning === 'string' ? lg.portion_warning.trim() : '';
  return text ? text : null;
}

export function shouldShowGuidedCatchHint(
  tn: Pick<TransferNode, 'is_user_override' | 'guided_catch_prob' | 'catch_prob' | 'boarding_suggestion'>
): boolean {
  if (tn.is_user_override) return false;
  if (tn.boarding_suggestion == null) return false;
  if (tn.guided_catch_prob == null || !Number.isFinite(tn.guided_catch_prob)) return false;
  if (tn.catch_prob == null || !Number.isFinite(tn.catch_prob)) return false;
  return tn.guided_catch_prob > tn.catch_prob + 0.01;
}

/**
 * True when a transfer fallback boards the exact same trip the rider is already aboard
 * (e.g. a dwelling RE96/ICE 26 staying in the station past the missed onward connection).
 */
export function isStayOnBoardFallback(
  incLeg: Pick<LegInfo, 'trip_id'> | undefined,
  fb: Pick<FallbackOption, 'next_trip_id' | 'fallback_legs'> | undefined
): boolean {
  const incId = incLeg?.trip_id;
  if (!incId || !fb) return false;
  const firstFbTid = fb.fallback_legs?.[0]?.trip_id || fb.next_trip_id;
  return firstFbTid === incId;
}

/**
 * Formats a fallback train label with its effective departure time whenever live delay
 * shifts it away from schedule (keeping trigger-ordered rows monotonic).
 */
export function formatFallbackTitle(
  fb: Pick<FallbackOption, 'next_route_short' | 'next_dep_min' | 'next_eff_dep_min' | 'is_delayed_earlier_catch'>,
  includeSched = false,
  stayOnBoard = false
): string {
  const train = formatTrainLabel(fb.next_route_short);
  const fbEffDep = fb.next_eff_dep_min ?? fb.next_dep_min;
  const shifted = Boolean(fb.is_delayed_earlier_catch) || Math.round(fbEffDep) !== Math.round(fb.next_dep_min);
  const body = !shifted
    ? `${train} ${fmtTime(fb.next_dep_min)}`
    : includeSched
    ? `${train} ~${fmtTime(fbEffDep)} (sched. ${fmtTime(fb.next_dep_min)})`
    : `${train} ~${fmtTime(fbEffDep)}`;
  return stayOnBoard ? `Stay on board ${body}` : body;
}

/**
 * Formats the OverviewTimeline fallback label using the same scheduled `fbLaterMin` delta as
 * transfer cards, appending `· exp. ~HH:MM` when the expected arrival diverges from schedule.
 */
export function formatOverviewFallbackLabel(
  it: Pick<ResilientItinerary, 'has_delayed_earlier_catch' | 'scheduled_arr_min'>,
  effArr: number,
  effDep: number,
  fb: Pick<FallbackOption, 'scheduled_final_arr_min' | 'expected_final_arr_min' | 'later_than_plan_min' | 'next_route_short'>,
  jp: number,
  prefixFallback = false,
  stayOnBoard = false
): string {
  const planSchedArr = it.has_delayed_earlier_catch ? effArr : it.scheduled_arr_min;
  const fbSchedArr = fb.scheduled_final_arr_min ?? Math.round(fb.expected_final_arr_min);
  const fbExpArr = Math.round(fb.expected_final_arr_min);
  const fbDur = Math.max(1, fbSchedArr - effDep);
  const slip = fbLaterMin(fb, planSchedArr);
  const slipNote = slip != null && slip !== 0 ? `, ${fmtLater(slip)}` : '';
  const hasExpDiff =
    fb.scheduled_final_arr_min != null && Math.abs(fbExpArr - fbSchedArr) >= 2;
  const expNote = hasExpDiff ? ` · exp. ~${fmtTime(fbExpArr)}` : '';
  const lead = prefixFallback ? 'Fallback: ' : '';
  const rawTrain = formatTrainLabel(fb.next_route_short);
  const train = stayOnBoard ? `stay on board ${rawTrain}` : rawTrain;
  return `${lead}${pct(jp)} → ${fmtDur(fbDur)} (${fmtTime(fbSchedArr)}, ${train}${slipNote})${expNote}`;
}

/**
 * Optimistically overlays active what-if leg cancellations onto an itinerary while the
 * server refetch is still in flight (or if a stale response lags), keeping headline, leg
 * state, transfer risk, and boarding tips mutually consistent from the first frame.
 */
export function applyOptimisticSimCancel(
  it: ResilientItinerary,
  simOverrides?: Readonly<Record<string, { canceled?: boolean }>>
): ResilientItinerary {
  if (!simOverrides) return it;
  const legs = it.legs || [];
  const hasUncanceledSimLeg = legs.some(
    (lg) => Boolean(simOverrides[lg.trip_id]?.canceled) && !lg.live_canceled
  );
  if (!hasUncanceledSimLeg && !(it.is_canceled && legs.some((lg) => lg.boarding_suggestion != null))) {
    return it;
  }
  const anyLegCanceled = legs.some(
    (lg) => lg.live_canceled || Boolean(simOverrides[lg.trip_id]?.canceled)
  );
  if (!anyLegCanceled) return it;
  return {
    ...it,
    is_canceled: true,
    canceled_reason: it.is_canceled
      ? it.canceled_reason
      : 'Canceled in your what-if simulation.',
    legs: legs.map((lg) => {
      const simCancel = Boolean(simOverrides[lg.trip_id]?.canceled);
      if (simCancel && !lg.live_canceled) {
        return {
          ...lg,
          live_canceled: true,
          live_delay_min: null,
          live_dep_delay_min: null,
          live_arr_delay_min: null,
          boarding_suggestion: null,
        };
      }
      if (lg.boarding_suggestion != null) {
        return { ...lg, boarding_suggestion: null };
      }
      return lg;
    }),
  };
}

/**
 * Classifies why a previously loaded itinerary is missing from the latest `/api/route` response.
 * Ensures a simulated delay that breaks a transfer invalidates stale pre-simulation KPIs instead
 * of falling through to the benign "No longer in live schedule" banner.
 */
export function detailDroppedItineraryState(opts: {
  foundIt: boolean;
  loading: boolean;
  hasSameKeyCache: boolean;
  hasCustomWalks: boolean;
  hasSimCancel: boolean;
  hasSimDelay: boolean;
}): 'none' | 'sim_delay_dropped' | 'infeasible_custom_walk' | 'departed_from_live' {
  if (opts.foundIt || opts.loading || !opts.hasSameKeyCache || opts.hasSimCancel) {
    return 'none';
  }
  if (opts.hasSimDelay) return 'sim_delay_dropped';
  if (opts.hasCustomWalks) return 'infeasible_custom_walk';
  return 'departed_from_live';
}

/**
 * Returns the boarding-position suggestion to display on `legs[legIdx]`, suppressing it when
 * tips are disabled or when any leg in the itinerary is canceled (live or via what-if simulation).
 */
export function effectiveLegBoardingSuggestion(
  legs: ReadonlyArray<Pick<LegInfo, 'trip_id' | 'live_canceled' | 'boarding_suggestion'>>,
  legIdx: number,
  showBoardingTips: boolean,
  simOverrides?: Readonly<Record<string, { canceled?: boolean }>>
): BoardingPositionSuggestion | null {
  if (!showBoardingTips) return null;
  const lg = legs[legIdx];
  if (!lg || !lg.boarding_suggestion) return null;
  if (legs.some((l) => l.live_canceled || simOverrides?.[l.trip_id]?.canceled)) return null;
  return lg.boarding_suggestion;
}

/**
 * Truthful cancellation copy for Planner cards: uses what-if simulation copy when the
 * itinerary is canceled exclusively by active `simOverrides` rather than a live feed cancellation.
 */
export function canceledReasonCopy(
  it: Pick<ResilientItinerary, 'canceled_reason' | 'legs'>,
  simOverrides?: Readonly<Record<string, { canceled?: boolean }>>
): { label: string; title: string } {
  const legs = it.legs || [];
  const anySimCanceled = Boolean(simOverrides && legs.some((lg) => simOverrides[lg.trip_id]?.canceled));
  const anyLiveOnlyCanceled = legs.some((lg) => lg.live_canceled && !simOverrides?.[lg.trip_id]?.canceled);
  if (anySimCanceled && !anyLiveOnlyCanceled) {
    return {
      label: 'Canceled in what-if simulation',
      title: 'Canceled in what-if simulation',
    };
  }
  return {
    label: it.canceled_reason || 'Does not run as scheduled',
    title: it.canceled_reason || 'Canceled in live feeds',
  };
}

/**
 * Computes the effective transfer gap (minutes) under an active what-if delay on a dropped
 * itinerary, using raw signed `nextDepMin - prevArrMin` so "Late catch" transfers (where the
 * server clamps `scheduled_buffer_min` to `0`) report the true negative gap instead of adding
 * the outgoing train's live delay onto `0`.
 */
export function simulatedTransferGapMin(params: {
  isSimDelayDropped: boolean;
  scheduledBufferMin: number;
  prevArrMin?: number | null;
  nextDepMin?: number | null;
  prevDbArrDelayMin?: number | null;
  nextDbDepDelayMin?: number | null;
  prevSimDelayMin?: number | null;
  nextSimDelayMin?: number | null;
}): number | null {
  const {
    isSimDelayDropped,
    scheduledBufferMin,
    prevArrMin,
    nextDepMin,
    prevDbArrDelayMin,
    nextDbDepDelayMin,
    prevSimDelayMin,
    nextSimDelayMin,
  } = params;
  if (!isSimDelayDropped) return null;
  const hasSim =
    (prevSimDelayMin != null && prevSimDelayMin !== 0) ||
    (nextSimDelayMin != null && nextSimDelayMin !== 0);
  if (!hasSim) return null;
  const inDelay = Math.round(
    prevSimDelayMin != null && prevSimDelayMin > 0
      ? Math.max(prevDbArrDelayMin ?? 0, prevSimDelayMin)
      : prevDbArrDelayMin ?? 0
  );
  const outDelay = Math.round(
    nextSimDelayMin != null && nextSimDelayMin > 0
      ? Math.max(nextDbDepDelayMin ?? 0, nextSimDelayMin)
      : nextDbDepDelayMin ?? 0
  );
  const rawSchedGap =
    prevArrMin != null && nextDepMin != null
      ? Math.round(nextDepMin - prevArrMin) || 0
      : scheduledBufferMin;
  return rawSchedGap + outDelay - inDelay;
}

/**
 * Computes the coverage target (`dep_min`) up to which `executeFetch` should paginate.
 * Arrive-by deadline queries (`timeMode === 'arr'`) are always single-page capped slices;
 * paginating on `refreshCoverTarget` when a silent refresh shifts the 40-row cap cutoff
 * pulls in extra evening departures beyond `total_candidates` and doubles card counts.
 */
export function computeRouteCoverTarget(params: {
  timeMode: 'dep' | 'arr';
  winBaseMin: number;
  winSpan?: number | null;
  serviceDayEndMin: number;
  fresh: boolean;
  sameDataKey: boolean;
  hasExistingData: boolean;
  loadedThroughMin: number | null;
}): number | null {
  const {
    timeMode,
    winBaseMin,
    winSpan,
    serviceDayEndMin,
    fresh,
    sameDataKey,
    hasExistingData,
    loadedThroughMin,
  } = params;
  if (timeMode === 'arr') return null;
  const urlCoverTarget =
    winSpan != null && winSpan > 180
      ? Math.min(serviceDayEndMin, Math.max(0, winBaseMin) + winSpan)
      : null;
  const refreshCoverTarget =
    !fresh && sameDataKey && hasExistingData ? loadedThroughMin : null;
  if (refreshCoverTarget != null && urlCoverTarget != null) {
    return Math.max(refreshCoverTarget, urlCoverTarget);
  }
  return refreshCoverTarget ?? urlCoverTarget;
}
