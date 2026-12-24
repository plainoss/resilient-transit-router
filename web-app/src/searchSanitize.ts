import type { PlannerSearch } from './types';

const VALID_TIME_MODES = new Set(['dep', 'arr']);
const VALID_TICKET_MODES = new Set(['flex', 'sparpreis', 'regional']);
const VALID_WALK_PACES = new Set(['fast', 'normal', 'relaxed3', 'relaxed5']);
const VALID_STYLE_PRESETS = new Set(['fast', 'balanced', 'safe']);
const VALID_SORT_MODES = new Set(['time', 'best']);

export function sanitizeStoredSearch(raw: unknown): PlannerSearch | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  const from = typeof obj.from === 'string' && obj.from.trim() ? obj.from : undefined;
  const to = typeof obj.to === 'string' && obj.to.trim() ? obj.to : undefined;
  if (!from && !to) return null;
  const out: PlannerSearch = {};
  if (from) out.from = from;
  if (to) out.to = to;
  if (typeof obj.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(obj.date)) out.date = obj.date;
  if (typeof obj.time === 'string' && /^\d{1,2}:\d{2}$/.test(obj.time)) out.time = obj.time;
  if (typeof obj.timeMode === 'string' && VALID_TIME_MODES.has(obj.timeMode)) {
    out.timeMode = obj.timeMode as PlannerSearch['timeMode'];
  }
  if (typeof obj.mode === 'string' && VALID_TICKET_MODES.has(obj.mode)) {
    out.mode = obj.mode as PlannerSearch['mode'];
  }
  if (typeof obj.transfers === 'number' && Number.isFinite(obj.transfers)) {
    out.transfers = obj.transfers;
  }
  if (typeof obj.walk === 'number' && Number.isFinite(obj.walk)) out.walk = obj.walk;
  if (typeof obj.pace === 'string' && VALID_WALK_PACES.has(obj.pace)) {
    out.pace = obj.pace as PlannerSearch['pace'];
  }
  if (typeof obj.style === 'string' && VALID_STYLE_PRESETS.has(obj.style)) {
    out.style = obj.style as PlannerSearch['style'];
  }
  if (typeof obj.theta === 'number' && Number.isFinite(obj.theta)) out.theta = obj.theta;
  if (typeof obj.miss === 'number' && Number.isFinite(obj.miss)) out.miss = obj.miss;
  if (typeof obj.sort === 'string' && VALID_SORT_MODES.has(obj.sort)) {
    out.sort = obj.sort as PlannerSearch['sort'];
  }
  if (typeof obj.pareto === 'boolean') out.pareto = obj.pareto;
  if (typeof obj.fastest === 'boolean') out.fastest = obj.fastest;
  if (typeof obj.chart === 'boolean') out.chart = obj.chart;
  if (typeof obj.shadows === 'boolean') out.shadows = obj.shadows;
  if (typeof obj.winStart === 'number' && Number.isFinite(obj.winStart)) out.winStart = obj.winStart;
  if (typeof obj.winSpan === 'number' && Number.isFinite(obj.winSpan)) out.winSpan = obj.winSpan;
  if (typeof obj.sim === 'string') out.sim = obj.sim;
  return out;
}
