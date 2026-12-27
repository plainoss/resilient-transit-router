const BERLIN_DATE_FMT = new Intl.DateTimeFormat('en-CA', {
  timeZone: 'Europe/Berlin',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
});

const BERLIN_TIME_FMT = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Europe/Berlin',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
});

/** Current calendar date (`YYYY-MM-DD`) in `Europe/Berlin` (eliminates browser local-TZ drift). */
export function berlinTodayISO(nowMs: number = Date.now()): string {
  const parts = BERLIN_DATE_FMT.formatToParts(new Date(nowMs));
  const y = parts.find((p) => p.type === 'year')?.value;
  const m = parts.find((p) => p.type === 'month')?.value;
  const d = parts.find((p) => p.type === 'day')?.value;
  if (y && m && d) return `${y}-${m}-${d}`;
  const fallback = new Date(nowMs);
  return `${fallback.getFullYear()}-${String(fallback.getMonth() + 1).padStart(2, '0')}-${String(fallback.getDate()).padStart(2, '0')}`;
}

/** Current minutes since midnight (`0..=1439`) in `Europe/Berlin`. */
export function berlinCurrentMin(nowMs: number = Date.now()): number {
  const parts = BERLIN_TIME_FMT.formatToParts(new Date(nowMs));
  const hh = Number(parts.find((p) => p.type === 'hour')?.value ?? NaN);
  const mm = Number(parts.find((p) => p.type === 'minute')?.value ?? NaN);
  if (Number.isFinite(hh) && Number.isFinite(mm)) {
    return (hh % 24) * 60 + mm;
  }
  const fallback = new Date(nowMs);
  return fallback.getHours() * 60 + fallback.getMinutes();
}

export function todayLocalISO(): string {
  return berlinTodayISO();
}

/** Shifts a `YYYY-MM-DD` calendar date by `days` (timezone-independent). */
export function addDaysISO(iso: string, days: number): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!m) return iso;
  const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]) + days));
  return d.toISOString().slice(0, 10);
}

/** Short weekday label for a `YYYY-MM-DD` date, e.g. "Thu 24 Dec". */
export function fmtDayLabel(iso: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!m) return iso;
  const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])));
  return d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
}

export function currentLocalMin(): number {
  return berlinCurrentMin();
}

export function parseHHMM(s?: string): number | null {
  if (!s) return null;
  const m = /^(\d{1,2}):(\d{2})$/.exec(s.trim());
  if (!m) return null;
  const hh = Number(m[1]);
  const mm = Number(m[2]);
  if (hh < 0 || hh > 23 || mm < 0 || mm > 59) return null;
  return hh * 60 + mm;
}

export function fmtTime(mins: number): string {
  if (!Number.isFinite(mins)) return '—';
  const m = Math.round(mins);
  const dayDelta = Math.floor(m / 1440);
  const dayPrefix = dayDelta !== 0 ? `${dayDelta > 0 ? '+' : ''}${dayDelta}d ` : '';
  const mm = ((m % 1440) + 1440) % 1440;
  return `${dayPrefix}${String(Math.floor(mm / 60)).padStart(2, '0')}:${String(mm % 60).padStart(2, '0')}`;
}

export function fmtShortTime(mins: number): string {
  if (!Number.isFinite(mins)) return '—';
  const m = Math.round(mins);
  const mm = ((m % 1440) + 1440) % 1440;
  return `${String(Math.floor(mm / 60)).padStart(2, '0')}:${String(mm % 60).padStart(2, '0')}`;
}

export function fmtDur(mins: number): string {
  if (!Number.isFinite(mins)) return '—';
  const m = Math.max(0, Math.round(mins));
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
}

/**
 * Format a transfer wait or margin span: keep short waits as compact minutes (`6m`, `95m`),
 * and render long/overnight layovers (`>= 120m`) in hours + minutes (`10h 58m`, `-2h 30m`).
 */
export function fmtTransferSpan(mins: number): string {
  if (!Number.isFinite(mins)) return '—';
  const m = Math.round(mins);
  if (Math.abs(m) < 120) return `${m}m`;
  return `${m < 0 ? '-' : ''}${fmtDur(Math.abs(m))}`;
}

export function fmtDelta(deltaMin: number | null | undefined): string {
  if (deltaMin == null || !Number.isFinite(deltaMin)) return '—';
  const m = Math.round(deltaMin);
  return m <= 0 ? 'Fastest' : `+${m}m`;
}

/** Compute clean, non-overlapping duration axis ticks (works smoothly from 2h up to 52h+ spans). */
export function computeTimelineTicks(maxRelSpan: number, compact = false): number[] {
  const span = Math.max(60, maxRelSpan);
  const targetMaxTicks = compact ? 5 : 7;
  const candidates = [30, 60, 120, 180, 240, 360, 480, 720, 960, 1440];
  let step = candidates[candidates.length - 1];
  for (const c of candidates) {
    if (span / c <= targetMaxTicks) {
      step = c;
      break;
    }
  }
  const ticks: number[] = [];
  for (let d = 0; d <= span; d += step) ticks.push(d);
  return ticks;
}

/** Compute summary header departure range using true min/max across any sort order. */
export function computeTimeRangeLabel(itins: Array<{ dep_min: number }>, fallbackStartMin: number): string {
  if (!itins.length) return fmtShortTime(fallbackStartMin);
  let minD = Infinity;
  let maxD = -Infinity;
  for (const it of itins) {
    if (Number.isFinite(it.dep_min)) {
      if (it.dep_min < minD) minD = it.dep_min;
      if (it.dep_min > maxD) maxD = it.dep_min;
    }
  }
  if (!Number.isFinite(minD) || !Number.isFinite(maxD)) return fmtShortTime(fallbackStartMin);
  const a = fmtTime(minD);
  const b = fmtTime(maxD);
  return a === b ? a : `${a}–${b}`;
}
