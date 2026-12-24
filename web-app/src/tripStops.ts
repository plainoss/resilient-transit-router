import type { TripStopInfo } from './types';

/** Stable cache key for `/api/trip` responses — ignores leg endpoints and `sim`. */
export function tripCacheKey(tripId: string, date: string): string {
  return `${tripId}|${date}`;
}

function stopIdMatches(stopId: string, filter: string): boolean {
  if (!stopId || !filter) return false;
  if (stopId === filter) return true;
  // Handle station/EVA/cluster prefix matching conservatively (e.g. "de:08111:6115:0:1" vs "de:08111:6115")
  const s = stopId.trim();
  const f = filter.trim();
  if (s === f) return true;
  if (f.includes(':') && s.startsWith(`${f}:`)) return true;
  if (s.includes(':') && f.startsWith(`${s}:`)) return true;
  // Handle EVA codes inside composite ids
  const sBase = s.split(':')[0];
  const fBase = f.split(':')[0];
  if (sBase && fBase && /^\d{6,9}$/.test(sBase) && sBase === fBase) return true;
  return false;
}

export interface SegmentedTripStops {
  upstream: TripStopInfo[];
  ridden: TripStopInfo[];
  mid: TripStopInfo[];
  onward: TripStopInfo[];
  boardIdx: number;
  alightIdx: number;
}

/**
 * Splits a full `/api/trip` stop sequence into upstream / ridden / mid / onward
 * strictly on the client using leg `from_id`/`to_id` so one cached `/api/trip`
 * entry serves both inline stops and Trip Trajectory without double-fetching.
 */
export function sliceTripStopsBySegment(
  stops: TripStopInfo[],
  fromId?: string | null,
  toId?: string | null,
): SegmentedTripStops {
  if (!stops.length) {
    return { upstream: [], ridden: [], mid: [], onward: [], boardIdx: 0, alightIdx: 0 };
  }

  const f = fromId?.trim() || '';
  const t = toId?.trim() || '';
  let boardIdx = -1;
  let alightIdx = -1;

  if (f) {
    boardIdx = stops.findIndex((s) => stopIdMatches(s.station_id, f));
  }
  if (t) {
    for (let i = stops.length - 1; i >= 0; i--) {
      if (stopIdMatches(stops[i].station_id, t)) {
        alightIdx = i;
        break;
      }
    }
  }

  if (boardIdx < 0 && alightIdx < 0) {
    // Fall back to server-provided segment tags if leg endpoints aren't loaded yet.
    const up = stops.filter((s) => s.segment === 'upstream');
    const rid = stops.filter((s) => s.segment === 'ridden');
    const onw = stops.filter((s) => s.segment === 'onward');
    if (rid.length > 0) {
      return {
        upstream: up,
        ridden: rid,
        mid: rid.length > 2 ? rid.slice(1, -1) : [],
        onward: onw,
        boardIdx: up.length,
        alightIdx: up.length + rid.length - 1,
      };
    }
    return {
      upstream: [],
      ridden: stops,
      mid: stops.length > 2 ? stops.slice(1, -1) : [],
      onward: [],
      boardIdx: 0,
      alightIdx: stops.length - 1,
    };
  }

  if (boardIdx < 0) boardIdx = 0;
  if (alightIdx < 0) alightIdx = stops.length - 1;
  if (boardIdx > alightIdx) {
    boardIdx = 0;
    alightIdx = stops.length - 1;
  }

  const upstream = stops.slice(0, boardIdx);
  const ridden = stops.slice(boardIdx, alightIdx + 1);
  const mid = ridden.length > 2 ? ridden.slice(1, -1) : [];
  const onward = stops.slice(alightIdx + 1);
  return { upstream, ridden, mid, onward, boardIdx, alightIdx };
}
