// Pure helpers (no React / DOM) for forecast-availability copy and the fallback vocabulary.
// Kept dependency-free so they can be unit-tested with plain `node --experimental-strip-types`
// (see `web-app/tests/forecast.test.mjs`).
import type { FallbackOption, ForecastStatus, LegInfo, ResilientItinerary } from './types';

/** `5d 2h` / `14h 52m` / `35m` for a minute count (never negative). */
export function fmtOpensIn(min: number): string {
  const m = Math.max(0, Math.round(min));
  if (m < 60) return `${m}m`;
  if (m >= 2880) {
    const d = Math.floor(m / 1440);
    const h = Math.floor((m % 1440) / 60);
    return h === 0 ? `${d}d` : `${d}d ${h}h`;
  }
  const h = Math.floor(m / 60);
  const r = m % 60;
  return r === 0 ? `${h}h` : `${h}h ${r}m`;
}

export interface ForecastLabel {
  status: ForecastStatus | 'unknown';
  /** True when the itinerary carries Monte-Carlo metrics (full ML forecast). */
  hasMetrics: boolean;
  /** Short, neutral pill text (replaces the unexplained "No forecast"). */
  short: string;
  /** One-sentence explanation for tooltips / the detail banner. */
  long: string;
}

type ForecastLabelInput = Pick<ResilientItinerary, 'forecast_status' | 'forecast_opens_in_min'> & {
  metrics?: { has_forecast?: boolean } | null;
  legs?: Array<Pick<LegInfo, 'is_telemetry_missing'>> | null;
};

function fullForecastLong(it: ForecastLabelInput): string {
  const legs = it.legs;
  if (legs && legs.length > 0 && legs.every((l) => l.is_telemetry_missing === true)) {
    return 'ML forecast available (schedule-based; no live telemetry yet).';
  }
  return 'Live forecast available.';
}

export function forecastLabel(it: ForecastLabelInput): ForecastLabel {
  if (it.metrics?.has_forecast === true) {
    return { status: 'full', hasMetrics: true, short: 'Forecast', long: fullForecastLong(it) };
  }
  const status = it.forecast_status;
  switch (status) {
    case 'full':
      return { status, hasMetrics: true, short: 'Forecast', long: fullForecastLong(it) };
    case 'completed':
      return {
        status,
        hasMetrics: false,
        short: 'Already ran',
        long: 'This connection has already run. Forecasts are only kept for running and upcoming trains, so there are no odds to show.',
      };
    case 'beyond_horizon': {
      const opens = it.forecast_opens_in_min != null ? fmtOpensIn(it.forecast_opens_in_min) : null;
      return {
        status,
        hasMetrics: false,
        short: opens ? `Forecast in ${opens}` : 'Too early',
        long: opens
          ? `Too early for a forecast: it opens in about ${opens} (live forecasts only cover the next hours).`
          : 'Too early for a forecast: live forecasts only cover the next hours.',
      };
    }
    case 'in_progress':
      return {
        status,
        hasMetrics: false,
        short: 'Running · no forecast',
        long: 'This trip is already under way but the latest forecast pass did not cover it.',
      };
    case 'not_covered':
      return {
        status,
        hasMetrics: false,
        short: 'Forecast pending',
        long: 'Not covered by the latest forecast pass yet; it normally appears within a few minutes.',
      };
    case 'warming':
      return {
        status,
        hasMetrics: false,
        short: 'Warming up',
        long: 'Server just started — forecasts for later trips are still computing.',
      };
    case 'partial':
      return {
        status,
        hasMetrics: false,
        short: 'Partial forecast',
        long: 'Only some trains of this connection have a forecast, so combined odds are not shown.',
      };
    case 'model_unavailable':
      return {
        status,
        hasMetrics: false,
        short: 'Forecast offline',
        long: 'The forecast model is unavailable or stale right now.',
      };
    default:
      return {
        status: 'unknown',
        hasMetrics: Boolean(it.metrics?.has_forecast),
        short: 'No forecast',
        long: 'No forecast available.',
      };
  }
}

/** Replaces the old "No live · on time avg" text, which claimed an average for legs without a forecast. */
export function legNoLiveText(lg: Pick<LegInfo, 'is_ml_forecast' | 'forecast_reason'>, arrEstDelay: number): string {
  if (lg.is_ml_forecast) {
    return `No live · ${arrEstDelay === 0 ? 'on time avg' : `+${arrEstDelay}m avg`}`;
  }
  switch (lg.forecast_reason) {
    case 'completed':
      return 'No live · already ran';
    case 'beyond_horizon':
      return 'No live · forecast opens later';
    case 'not_covered':
      return 'No live · no forecast yet';
    case 'warming':
      return 'No live · forecast warming up';
    case 'model_unavailable':
      return 'No live · forecast offline';
    default:
      return 'No live data';
  }
}

/**
 * How much later than Plan A a fallback arrives: scheduled fallback arrival minus scheduled
 * Plan A arrival. This is the single "+Nm later" definition used by the transfer node text, the
 * scenario cards and the outcome list.
 */
export function fbLaterMin(fb: Pick<FallbackOption, 'scheduled_final_arr_min' | 'later_than_plan_min'>, planSchedArr: number): number | null {
  if (fb.scheduled_final_arr_min != null) return fb.scheduled_final_arr_min - planSchedArr;
  return fb.later_than_plan_min ?? null;
}

export function fmtLater(slip: number): string {
  return slip < 0 ? `${Math.abs(slip)}m earlier` : slip === 0 ? 'Same arrival' : `+${slip}m later`;
}

/** Copy for the planner-level horizon notice banner when visible rows are outside the forecast window. */
export function horizonNoticeText(input: {
  orderedCount: number;
  beyondHorizonCount: number;
  partialCount: number;
  minOpensInMin: number | null;
  maxOpensInMin: number | null;
}): string | null {
  const { orderedCount, beyondHorizonCount, partialCount, minOpensInMin, maxOpensInMin } = input;
  if (orderedCount <= 0 || (beyondHorizonCount <= 0 && partialCount <= 0)) return null;
  if (beyondHorizonCount === orderedCount) {
    if (minOpensInMin != null) {
      const opensTxt = fmtOpensIn(minOpensInMin);
      const varies = maxOpensInMin != null && Math.round(maxOpensInMin) > Math.round(minOpensInMin);
      return varies
        ? `Forecast opens in ~${opensTxt} for the earliest covered departure — live odds only cover the next hours.`
        : `Forecast opens in ~${opensTxt} — live odds only cover the next hours.`;
    }
    return 'Too early for live forecasts on these departures — showing scheduled times.';
  }
  if (partialCount > 0 && beyondHorizonCount > 0) {
    return 'Some trains are outside the forecast horizon — combined odds are hidden for partial or future rows.';
  }
  if (beyondHorizonCount > 0) {
    return `${beyondHorizonCount} ${beyondHorizonCount === 1 ? 'departure is' : 'departures are'} outside the live forecast window.`;
  }
  return 'Partial forecast: some trains lack live odds, so combined probabilities are hidden for those rows.';
}

/** Subtle info banner copy when `/api/route` reports `forecast_warming: true`. */
export const FORECAST_WARMING_BANNER =
  'Warming up forecasts for later today & tomorrow — refresh in ~1 min.';

/** Share of probability mass NOT covered by the listed scenarios (cancellations / rounding), or 0. */
export function uncoveredMass(probs: number[]): number {
  const covered = probs.reduce((a, p) => a + (Number.isFinite(p) ? Math.max(0, p) : 0), 0);
  return Math.max(0, 1 - covered);
}
