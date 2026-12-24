import type { RouteApiResponse } from '../types';

export const MAX_ROUTE_CACHE_ENTRIES = 12;

export interface CachedRouteEntry {
  data: RouteApiResponse;
  minDepMin: number | null;
  laterExhausted: boolean;
  committedAtMs: number;
}

export interface RouteDataState {
  routeData: RouteApiResponse | null;
  loading: boolean;
  isRevalidating: boolean;
  hasDeferredLiveUpdate: boolean;
  error: string | null;
  loadedMinDepMin: number | null;
  laterExhausted: boolean;
  loadedDataKey: string | null;
  rtRefreshSeq: number;
  queryCache: Record<string, CachedRouteEntry>;
  queryCacheOrder: string[];
}

export const INITIAL_ROUTE_DATA_STATE: RouteDataState = {
  routeData: null,
  loading: false,
  isRevalidating: false,
  hasDeferredLiveUpdate: false,
  error: null,
  loadedMinDepMin: null,
  laterExhausted: false,
  loadedDataKey: null,
  rtRefreshSeq: 0,
  queryCache: {},
  queryCacheOrder: [],
};

export type RouteDataAction =
  | { type: 'set_route_data'; value: RouteApiResponse | null | ((prev: RouteApiResponse | null) => RouteApiResponse | null) }
  | { type: 'set_loading'; value: boolean }
  | { type: 'set_revalidating'; value: boolean }
  | { type: 'set_deferred_live_update'; value: boolean }
  | { type: 'set_error'; value: string | null }
  | { type: 'set_loaded_min_dep'; value: number | null }
  | { type: 'set_later_exhausted'; value: boolean }
  | { type: 'set_data_key'; value: string | null }
  | { type: 'bump_rt_refresh_seq' }
  | { type: 'set_rt_refresh_seq'; value: number }
  | { type: 'put_cache'; key: string; entry: CachedRouteEntry }
  | { type: 'hydrate_from_cache'; key: string };

export function routeDataReducer(state: RouteDataState, action: RouteDataAction): RouteDataState {
  switch (action.type) {
    case 'set_route_data': {
      const next = typeof action.value === 'function' ? action.value(state.routeData) : action.value;
      return next === state.routeData ? state : { ...state, routeData: next };
    }
    case 'set_loading':
      return action.value === state.loading ? state : { ...state, loading: action.value };
    case 'set_revalidating':
      return action.value === state.isRevalidating ? state : { ...state, isRevalidating: action.value };
    case 'set_deferred_live_update':
      return action.value === state.hasDeferredLiveUpdate
        ? state
        : { ...state, hasDeferredLiveUpdate: action.value };
    case 'set_error':
      return action.value === state.error ? state : { ...state, error: action.value };
    case 'set_loaded_min_dep':
      return action.value === state.loadedMinDepMin ? state : { ...state, loadedMinDepMin: action.value };
    case 'set_later_exhausted':
      return action.value === state.laterExhausted ? state : { ...state, laterExhausted: action.value };
    case 'set_data_key':
      return action.value === state.loadedDataKey ? state : { ...state, loadedDataKey: action.value };
    case 'bump_rt_refresh_seq':
      return { ...state, rtRefreshSeq: state.rtRefreshSeq + 1 };
    case 'set_rt_refresh_seq':
      return action.value === state.rtRefreshSeq ? state : { ...state, rtRefreshSeq: action.value };
    case 'put_cache': {
      const nextCache: Record<string, CachedRouteEntry> = { ...state.queryCache, [action.key]: action.entry };
      const filtered = state.queryCacheOrder.filter((k) => k !== action.key);
      filtered.push(action.key);
      while (filtered.length > MAX_ROUTE_CACHE_ENTRIES) {
        const evicted = filtered.shift();
        if (evicted !== undefined) delete nextCache[evicted];
      }
      return { ...state, queryCache: nextCache, queryCacheOrder: filtered };
    }
    case 'hydrate_from_cache': {
      const hit = state.queryCache[action.key];
      if (!hit) return state;
      return {
        ...state,
        routeData: hit.data,
        loadedMinDepMin: hit.minDepMin,
        laterExhausted: hit.laterExhausted,
        loadedDataKey: action.key,
        error: null,
      };
    }
  }
}
