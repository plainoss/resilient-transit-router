import { useState } from 'react';
import type { ResilientItinerary, RouteApiResponse } from '../types';
import { forecastLabel } from '../forecast';
import { fmtDur, fmtTime, isItineraryCanceled, isTopTier, itinEffDur, targetColor, targetProb } from '../utils';
import { IconCheck, IconChevronRight } from './Icons';

interface ResilienceChartProps {
  data: RouteApiResponse;
  compact: boolean;
  onSelectDep: (id: string) => void;
}

export function ResilienceChart({ data, compact, onSelectDep }: ResilienceChartProps) {
  const [allWhiskers, setAllWhiskers] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(data.best_tradeoff_id || null);
  const itins = (data.itineraries || []).filter((it) => !isItineraryCanceled(it));
  if (!itins.length) return null;

  const dlMode = data.deadline_min != null;
  const dlStr = dlMode && data.deadline_min != null ? fmtTime(data.deadline_min) : '';
  const hasAnyForecast = itins.some(
    (it) =>
      it.metrics?.has_forecast === true ||
      it.metrics?.expected_duration_min != null ||
      it.metrics?.cvar90_duration_min != null
  );
  const topTierCount = itins.filter((it) => isTopTier(it)).length;
  const rawParetoCount = itins.filter((it) => Boolean(it.metrics?.is_pareto_optimal)).length;
  const paretoCount = hasAnyForecast ? topTierCount || rawParetoCount : 0;

  const rawMin = Math.max(
    0,
    Math.min(...itins.map((i) => itinEffDur(i)), data.fastest_expected_duration_min || 9999) - 10
  );
  const sortedCvars = itins.map((i) => i.metrics?.cvar90_duration_min ?? itinEffDur(i)).sort((a, b) => a - b);
  const p85Cvar = sortedCvars[Math.min(sortedCvars.length - 1, Math.floor(sortedCvars.length * 0.85))];
  const rawMax = sortedCvars[sortedCvars.length - 1];
  const smartCap = Math.max((data.fastest_expected_duration_min || rawMin) + 135, p85Cvar + 20);
  const targetMax = Math.min(rawMax + 10, smartCap);
  const span = Math.max(45, targetMax - rawMin);
  // Choose step so Y-axis always shows ~4-7 clean, non-overlapping ticks even on 24h-52h spans
  const yCandidates = [15, 30, 60, 120, 180, 240, 360, 480, 720, 960];
  let step = yCandidates[yCandidates.length - 1];
  for (const c of yCandidates) {
    if (span / c <= (compact ? 5 : 7)) {
      step = c;
      break;
    }
  }
  const minDur = Math.max(0, Math.floor(rawMin / step) * step);
  const maxDur = Math.max(minDur + step * 2, Math.ceil(targetMax / step) * step);

  const maxYLabelLen = Math.max(
    ...Array.from({ length: Math.floor((maxDur - minDur) / step) + 1 }, (_, i) => fmtDur(minDur + i * step).length)
  );
  const W = compact ? 340 : 960;
  const H = compact ? 200 : 250;
  const pad = compact
    ? { top: 18, right: 10, bottom: 26, left: Math.max(54, Math.min(72, maxYLabelLen * 6.8 + 10)) }
    : { top: 22, right: 22, bottom: 32, left: Math.max(66, Math.min(86, maxYLabelLen * 7.2 + 12)) };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const firstDep = Math.min(...itins.map((i) => i.dep_min));
  const lastDep = Math.max(...itins.map((i) => i.dep_min));
  const minDep = firstDep > 360 ? Math.max(300, Math.floor((firstDep - 15) / 30) * 30) : Math.min(firstDep, 300);
  const maxDep = Math.max(lastDep + 15, minDep + 60);

  const xOf = (d: number) => pad.left + ((d - minDep) / Math.max(1, maxDep - minDep)) * pw;
  const yOf = (dur: number) => pad.top + ph - ((dur - minDur) / Math.max(1, maxDur - minDur)) * ph;

  const yTicks: number[] = [];
  for (let dur = minDur; dur <= maxDur; dur += step) yTicks.push(dur);

  const spanMin = maxDep - minDep;
  const tickStep =
    spanMin <= 240 ? (compact ? 60 : 30) : spanMin <= 480 ? (compact ? 120 : 60) : spanMin <= 960 ? (compact ? 240 : 120) : 240;
  const xTicks: number[] = [];
  for (let m = Math.ceil(minDep / tickStep) * tickStep; m <= maxDep; m += tickStep) xTicks.push(m);

  const activeIt: ResilientItinerary | null =
    (selectedId ? itins.find((x) => x.id === selectedId) : null) ||
    (data.best_tradeoff_id ? itins.find((x) => x.id === data.best_tradeoff_id) : null) ||
    itins[0] ||
    null;

  const pickNearestAtClientX = (svgEl: SVGSVGElement, clientX: number): ResilientItinerary | null => {
    const r = svgEl.getBoundingClientRect();
    if (!r.width) return null;
    const svgX = ((clientX - r.left) / r.width) * W;
    let best: ResilientItinerary | null = null;
    let bestDist = Infinity;
    for (const it of itins) {
      const dist = Math.abs(xOf(it.dep_min) - svgX);
      if (dist < bestDist) {
        bestDist = dist;
        best = it;
      }
    }
    return best;
  };

  return (
    <section className="card chart-card" aria-label="24-hour departure reliability profile">
      <div className="card-head">
        <div>
          <h2>24h reliability profile</h2>
          <p className="muted">
            {dlMode
              ? `Deadline ≤ ${dlStr}`
              : data.fastest_expected_duration_min != null
              ? `Fast target ≤ ${fmtDur(data.fastest_expected_duration_min + 20)}`
              : 'Scheduled duration'}{' '}
            · {hasAnyForecast ? `${paretoCount}/${itins.length} frontier` : `${itins.length} scheduled`}
          </p>
        </div>
        <button
          type="button"
          className="win-btn md-filter-chip"
          aria-pressed={allWhiskers && hasAnyForecast}
          disabled={!hasAnyForecast}
          onClick={() => setAllWhiskers((v) => !v)}
        >
          {allWhiskers && hasAnyForecast && <IconCheck size={16} />}
          <span>All whiskers</span>
        </button>
      </div>

      <div className="chart-wrap">
        <svg
          className="chart-svg"
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label="24-hour departure resilience chart"
          onClick={(e) => {
            if (!compact) return;
            const nearest = pickNearestAtClientX(e.currentTarget, e.clientX);
            if (nearest) {
              if (nearest.id === activeIt?.id) {
                onSelectDep(nearest.id);
              } else {
                setSelectedId(nearest.id);
              }
            }
          }}
        >
          {!dlMode && data.fastest_expected_duration_min != null && data.fastest_expected_duration_min > 0 && (() => {
            const yTop = yOf(Math.min(maxDur, data.fastest_expected_duration_min + 20));
            const yBot = yOf(Math.max(minDur, data.fastest_expected_duration_min));
            return (
              <g>
                <rect x={pad.left} y={yTop} width={pw} height={Math.max(4, yBot - yTop)} fill="var(--good)" fillOpacity="0.1" />
                <line x1={pad.left} y1={yTop} x2={W - pad.right} y2={yTop} stroke="var(--good)" strokeWidth="1.2" strokeDasharray="4 4" strokeOpacity="0.7" />
              </g>
            );
          })()}

          {yTicks.map((dur) => (
            <g key={`y-${dur}`}>
              <line x1={pad.left} y1={yOf(dur)} x2={W - pad.right} y2={yOf(dur)} stroke="currentColor" strokeOpacity="0.1" />
              <text
                x={pad.left - 6}
                y={yOf(dur) + 4}
                textAnchor="end"
                fontSize={compact ? 10 : 11}
                fill="currentColor"
                opacity="0.68"
              >
                {fmtDur(dur)}
              </text>
            </g>
          ))}

          {xTicks.map((m) => {
            const x = xOf(m);
            if (x < pad.left + 12 || x > W - pad.right - 12) return null;
            return (
              <g key={`x-${m}`}>
                <line x1={x} y1={pad.top} x2={x} y2={H - pad.bottom} stroke="currentColor" strokeOpacity="0.08" />
                <text
                  x={x}
                  y={H - 8}
                  textAnchor="middle"
                  fontSize={compact ? 11 : 11.5}
                  fill="currentColor"
                  opacity="0.68"
                >
                  {fmtTime(m).replace('+1d ', '')}
                </text>
              </g>
            );
          })}

          {itins.map((it) => {
            const isBest = it.id === data.best_tradeoff_id;
            const isTop = isTopTier(it);
            const isSel = it.id === activeIt?.id;
            const showW = allWhiskers || isBest || isTop || isSel;
            const x = xOf(it.dep_min);
            const effDur = itinEffDur(it);
            const yExp = yOf(Math.min(maxDur, Math.max(minDur, it.metrics?.expected_duration_min ?? effDur)));
            const y10 = yOf(Math.min(maxDur, Math.max(minDur, it.metrics?.p10_duration_min ?? effDur)));
            const yCvar = yOf(Math.min(maxDur, it.metrics?.cvar90_duration_min ?? effDur));
            const ySched = yOf(Math.min(maxDur, Math.max(minDur, effDur)));
            const col = targetColor(targetProb(it, data));
            return (
              <g
                key={it.id}
                className="chart-pt"
                style={{ cursor: 'pointer' }}
                onClick={(e) => {
                  if (compact) return;
                  e.stopPropagation();
                  onSelectDep(it.id);
                }}
                onMouseEnter={() => setSelectedId(it.id)}
              >
                {showW && (
                  <>
                    <line x1={x} y1={yCvar} x2={x} y2={y10} stroke={col} strokeWidth={isBest || isSel ? 2.4 : 1.6} strokeOpacity="0.72" />
                    <line x1={x - 3.5} y1={yCvar} x2={x + 3.5} y2={yCvar} stroke={col} strokeWidth="1.8" />
                    <circle cx={x} cy={ySched} r="2.6" fill="var(--surface)" stroke="var(--muted)" strokeWidth="1.2" />
                  </>
                )}
                <circle
                  cx={x}
                  cy={yExp}
                  r={isSel ? 5.8 : isBest ? 5.5 : isTop ? 4.4 : 2.8}
                  fill={col}
                  fillOpacity={showW ? 1 : 0.45}
                  stroke={isSel || isBest ? 'var(--brand-text)' : isTop ? 'var(--surface)' : 'none'}
                  strokeWidth={isSel || isBest ? 2.2 : 1.4}
                />
                {!compact && <rect x={x - 8} y={pad.top} width="16" height={ph} fill="transparent" />}
              </g>
            );
          })}
        </svg>

        <div className="chart-legend muted">
          <span>● Mean</span>
          <span>○ Plan</span>
          <span>⊤ Worst 10%</span>
          <span>░ Fast band</span>
        </div>

        {activeIt && (
          <div className="chart-inspector">
            <div className="chart-inspector-meta">
              <strong>
                {fmtTime(activeIt.dep_min)} →{' '}
                {fmtTime(activeIt.metrics?.expected_arr_min ?? activeIt.scheduled_arr_min)}
              </strong>
              <span className="muted">
                {activeIt.metrics?.expected_duration_min != null
                  ? `${fmtDur(activeIt.metrics.expected_duration_min)} exp.`
                  : `${fmtDur(itinEffDur(activeIt))} sched.`}{' '}
                · Worst 10%{' '}
                {activeIt.metrics?.cvar90_duration_min != null
                  ? fmtDur(activeIt.metrics.cvar90_duration_min)
                  : '—'}{' '}
                ·{' '}
                {activeIt.transfers === 0
                  ? 'Direct'
                  : activeIt.metrics?.prob_no_missed_transfer != null
                  ? `${Math.round(activeIt.metrics.prob_no_missed_transfer * 100)}% on plan`
                  : forecastLabel(activeIt).short}
              </span>
            </div>
            <button type="button" className="btn btn-tonal btn-sm" onClick={() => onSelectDep(activeIt.id)}>
              <span>Inspect</span>
              <IconChevronRight size={16} />
            </button>
          </div>
        )}
      </div>
    </section>
  );
}
