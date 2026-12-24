import { useCallback, useEffect, useSyncExternalStore } from 'react';
import type { TripTrajectoryResponse } from './types';
import { tripCacheKey } from './tripStops';

export interface TripCacheEntry {
  key: string;
  tripId: string;
  date: string;
  data: TripTrajectoryResponse | null;
  etag: string | null;
  isRevalidating: boolean;
  error: string | null;
  fetchedAt: number;
  bootId: string | null;
  tripDataHash: string | null;
  checkedOverlayGen: number | null;
}

const MAX_TRIP_CACHE_ENTRIES = 50;

class SharedTripCache {
  private entries = new Map<string, TripCacheEntry>(); // insertion order = LRU order
  private inflight = new Map<string, Promise<TripCacheEntry>>();
  private aborts = new Map<string, AbortController>();
  private listeners = new Map<string, Set<() => void>>();
  private currentBootId: string | null = null;

  private touch(key: string, entry: TripCacheEntry) {
    this.entries.delete(key);
    this.entries.set(key, entry);
    while (this.entries.size > MAX_TRIP_CACHE_ENTRIES) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) break;
      this.entries.delete(oldestKey);
      this.notify(oldestKey);
    }
  }

  private notify(key: string) {
    const subs = this.listeners.get(key);
    if (!subs) return;
    for (const fn of subs) fn();
  }

  subscribe(key: string, listener: () => void): () => void {
    let set = this.listeners.get(key);
    if (!set) {
      set = new Set();
      this.listeners.set(key, set);
    }
    set.add(listener);
    return () => {
      set?.delete(listener);
      if (set && set.size === 0) this.listeners.delete(key);
    };
  }

  get(tripId: string, date: string): TripCacheEntry | undefined {
    const key = tripCacheKey(tripId, date);
    return this.entries.get(key);
  }

  /** Flushes ETags and cached trip entries when the server restarts (`boot_id` changes). */
  setBootId(bootId: string) {
    if (!bootId) return;
    if (this.currentBootId && this.currentBootId !== bootId) {
      for (const ac of this.aborts.values()) ac.abort();
      this.aborts.clear();
      this.inflight.clear();
      const keys = Array.from(this.entries.keys());
      this.entries.clear();
      for (const k of keys) this.notify(k);
    }
    this.currentBootId = bootId;
  }

  /**
   * Fetches or revalidates `/api/trip?trip_id=...&date=...`.
   * Sends `If-None-Match` when an ETag is cached; `304` preserves `entry.data`
   * with zero JSON parse and zero object churn.
   * Never clears existing `entry.data` on revalidate or error.
   */
  fetchTrip(
    tripId: string,
    date: string,
    force = false,
    overlayGen?: number | null
  ): Promise<TripCacheEntry> {
    const key = tripCacheKey(tripId, date);
    const existing = this.entries.get(key);
    const pending = this.inflight.get(key);
    if (pending && !force) return pending;
    if (force && pending) {
      this.aborts.get(key)?.abort();
      this.inflight.delete(key);
    }

    const reqOverlayGen =
      overlayGen != null
        ? Math.max(overlayGen, existing?.checkedOverlayGen ?? 0)
        : (existing?.checkedOverlayGen ?? null);

    const baseEntry: TripCacheEntry = existing
      ? { ...existing, isRevalidating: true, error: null }
      : {
          key,
          tripId,
          date,
          data: null,
          etag: null,
          isRevalidating: true,
          error: null,
          fetchedAt: 0,
          bootId: this.currentBootId,
          tripDataHash: null,
          checkedOverlayGen: null,
        };
    this.touch(key, baseEntry);
    this.notify(key);

    const ac = new AbortController();
    this.aborts.set(key, ac);

    const qs = new URLSearchParams({ trip_id: tripId, date });
    const headers: HeadersInit = {};
    if (existing?.etag) {
      headers['If-None-Match'] = existing.etag;
    }

    const promise = fetch(`/api/trip?${qs.toString()}`, { signal: ac.signal, headers })
      .then(async (res): Promise<TripCacheEntry> => {
        if (ac.signal.aborted || this.aborts.get(key) !== ac) {
          return this.entries.get(key) ?? baseEntry;
        }
        if (res.status === 304 && existing?.data) {
          const updated: TripCacheEntry = {
            ...existing,
            isRevalidating: false,
            error: null,
            fetchedAt: Date.now(),
            etag: res.headers.get('ETag') || existing.etag,
            checkedOverlayGen: reqOverlayGen ?? existing.checkedOverlayGen,
          };
          this.touch(key, updated);
          this.notify(key);
          return updated;
        }
        if (!res.ok) throw new Error('load_failed');
        const data = (await res.json()) as TripTrajectoryResponse;
        if (ac.signal.aborted || this.aborts.get(key) !== ac) {
          return this.entries.get(key) ?? baseEntry;
        }
        const etag = res.headers.get('ETag') || null;
        const unchangedHash =
          existing?.data &&
          existing.tripDataHash &&
          data.trip_data_hash &&
          existing.tripDataHash === data.trip_data_hash;
        const respOv = data.generations?.overlay;
        const checkedOverlayGen =
          respOv != null || reqOverlayGen != null
            ? Math.max(respOv ?? 0, reqOverlayGen ?? 0)
            : null;
        const updated: TripCacheEntry = {
          key,
          tripId,
          date,
          data: unchangedHash ? existing.data : data,
          etag,
          isRevalidating: false,
          error: null,
          fetchedAt: Date.now(),
          bootId: this.currentBootId,
          tripDataHash: data.trip_data_hash ?? null,
          checkedOverlayGen,
        };
        this.touch(key, updated);
        this.notify(key);
        return updated;
      })
      .catch((): TripCacheEntry => {
        if (ac.signal.aborted || this.aborts.get(key) !== ac) {
          // Do not clobber a newer request or resurrect a flushed entry after boot_id change.
          return this.entries.get(key) ?? baseEntry;
        }
        const cur = this.entries.get(key) ?? baseEntry;
        const failed: TripCacheEntry = {
          ...cur,
          isRevalidating: false,
          error: cur.data ? "Couldn't refresh stops." : "Couldn't load stop sequence.",
        };
        this.touch(key, failed);
        this.notify(key);
        return failed;
      })
      .finally(() => {
        if (this.aborts.get(key) === ac) this.aborts.delete(key);
        if (this.inflight.get(key) === promise) this.inflight.delete(key);
      });

    this.inflight.set(key, promise);
    return promise;
  }

  /** Revalidates only the given keys (e.g. currently mounted inline/detail trips). */
  revalidateKeys(keys: Iterable<string>, overlayGen?: number | null) {
    for (const key of keys) {
      const sep = key.lastIndexOf('|');
      if (sep <= 0) continue;
      const tripId = key.slice(0, sep);
      const date = key.slice(sep + 1);
      if (tripId && date) {
        void this.fetchTrip(tripId, date, false, overlayGen);
      }
    }
  }
}

export const sharedTripCache = new SharedTripCache();

const getServerSnapshot = () => undefined;

export function useTripCacheEntry(tripId: string | null, date: string | null): TripCacheEntry | undefined {
  const key = tripId && date ? tripCacheKey(tripId, date) : '';
  const subscribe = useCallback(
    (onStoreChange: () => void) => (key ? sharedTripCache.subscribe(key, onStoreChange) : () => {}),
    [key]
  );
  const getSnapshot = useCallback(
    () => (tripId && date ? sharedTripCache.get(tripId, date) : undefined),
    [tripId, date]
  );
  return useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
}

/**
 * Ensures a trip entry is loaded in `sharedTripCache` and never retry-loops on error.
 * Revalidates via ETag when `expectedOverlayGen` advances past what this entry last checked.
 */
export function useEnsureTripLoaded(
  tripId: string | null,
  date: string | null,
  enabled = true,
  expectedOverlayGen?: number | null
) {
  const entry = useTripCacheEntry(tripId, date);
  useEffect(() => {
    if (!enabled || !tripId || !date) return;
    if (!entry || (!entry.data && !entry.isRevalidating && !entry.error)) {
      void sharedTripCache.fetchTrip(tripId, date, false, expectedOverlayGen);
      return;
    }
    if (entry.data && !entry.isRevalidating && !entry.error && expectedOverlayGen != null) {
      const seenOv = Math.max(entry.checkedOverlayGen ?? -1, entry.data.generations?.overlay ?? -1);
      if (seenOv < expectedOverlayGen) {
        void sharedTripCache.fetchTrip(tripId, date, false, expectedOverlayGen);
      }
    }
  }, [enabled, tripId, date, entry, expectedOverlayGen]);
  return entry;
}
