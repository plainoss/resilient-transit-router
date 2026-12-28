import { memo, useId } from 'react';
import type { ResilientItinerary, RouteApiResponse } from '../types';
import {
  buildArrivalDensityCurve,
  buildDelayPdfCurve,
  cumulativeProbsByArrival,
  fmtDur,
  fmtScenarioProb,
  fmtTime,
  fmtTransferSpan,
  formatFallbackTitle,
  formatTrainLabel,
  isStayOnBoardFallback,
  itinEffArr,
  legEffDep,
  matchPeakIdx,
  pct,
  shortHubName,
  transferRiskAssessment,
} from '../utils';
import type { CurvePoint } from '../utils';
import { fbLaterMin, fmtLater } from '../forecast';
import { IconCheck } from './Icons';

interface UnifiedHistogramsProps {
  it: ResilientItinerary;
  data: RouteApiResponse;
  transferIdx: number;
  outcomeIdx: number;
  compact: boolean;
  activeTab: 'arrival' | 'transfer';
  onTabChange: (tab: 'arrival' | 'transfer') => void;
  onSelectTransfer: (hi: number) => void;
  onSelectOutcome: (outcomeIdx: number, syncCaseId: string) => void;
  onSelectPeak: (peakIdx: number) => void;
}

function buildLinePath(pts: CurvePoint[], xOf: (x: number) => number, yOf: (y: number) => number): string {
  if (!pts.length) return '';
  return pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(p.x).toFixed(1)} ${yOf(p.y).toFixed(1)}`)
    .join(' ');
}

function buildAreaPath(
  pts: CurvePoint[],
  xOf: (x: number) => number,
  yOf: (y: number) => number,
  baseY: number
): string {
  if (!pts.length) return '';
  const line = buildLinePath(pts, xOf, yOf);
  const lastX = xOf(pts[pts.length - 1].x).toFixed(1);
  const firstX = xOf(pts[0].x).toFixed(1);
  return `${line} L ${lastX} ${baseY.toFixed(1)} L ${firstX} ${baseY.toFixed(1)} Z`;
}

export const UnifiedHistograms = memo(function UnifiedHistograms({
  it,
  data,
  transferIdx,
  outcomeIdx,
  compact,
  activeTab,
  onTabChange,
  onSelectTransfer,
  onSelectOutcome,
  onSelectPeak,
}: UnifiedHistogramsProps) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const peaks = it.metrics?.arrival_peaks || [];
  const peakCumProbs = cumulativeProbsByArrival(
    peaks.map((pk) => ({
      arrMin: pk.arr_min,
      prob: pk.prob,
      isPrimary: pk.is_plan_a,
    }))
  );
  const tns = it.transfer_nodes || [];
  if (!peaks.length && !tns.length) return null;

  const hi = Math.min(transferIdx, Math.max(0, tns.length - 1));
  const tn = tns[hi] || null;
  const maxOut = tn ? 1 + (tn.fallbacks?.length || 0) : 1;
  const activeOut = Math.min(Math.max(0, outcomeIdx), Math.max(0, maxOut - 1));
  const activePeak = matchPeakIdx(peaks, tn, activeOut);
  const selPk = peaks[activePeak] || peaks[0];

  const hasBoth = peaks.length > 0 && tn != null;
  const worstRiskLevel = tns.some((n, i) => transferRiskAssessment(it, n, i).level === 'bad')
    ? 'var(--bad)'
    : tns.some((n, i) => transferRiskAssessment(it, n, i).level === 'mid')
    ? 'var(--mid)'
    : 'var(--good)';

  const maxCatch = tn
    ? tn.max_catch_delay_min ?? Math.max(0, tn.scheduled_buffer_min - tn.min_transfer_min)
    : 0;

  // Panel 1: Continuous boundary-aware KDE arrival density
  const effArr = itinEffArr(it);
  // Plan A arrival all "+Nm later" numbers are measured against (same as the scenario cards).
  const planSchedArr = it.has_delayed_earlier_catch ? effArr : it.scheduled_arr_min;
  const arrCurve = buildArrivalDensityCurve(
    it.metrics?.arrival_density,
    peaks,
    effArr,
    it.metrics?.p90_arr_min ?? effArr,
    data.deadline_min
  );

  // Panel 2: Continuous PCHIP spline derivative delay PDF
  const incLeg = tn ? it.legs?.[hi] : null;
  const liveObsDelay =
    incLeg?.live_delay_min != null && incLeg.live_delay_min > 0 ? incLeg.live_delay_min : null;
  const delayCurve = tn
    ? buildDelayPdfCurve(incLeg?.arr_delay_pmf, data.delay_bin_upper, maxCatch, tn.fallbacks || [], liveObsDelay)
    : null;

  // Shared SVG plot frame (widen viewBox when rendering a single desktop panel so text stays crisp)
  const isSinglePanel = !compact && (!arrCurve || !delayCurve);
  const W = isSinglePanel ? 680 : 360;
  const H = isSinglePanel ? 156 : 144;
  const pad = { top: 28, bot: 26, x: 12 };
  const pw = W - pad.x * 2;
  const ph = H - pad.top - pad.bot;
  const baseY = pad.top + ph;

  return (
    <section className="detail-section-card hist-card" aria-label="Probability analysis">
      <div className="section-head">
        <h4>Probability analysis</h4>
        {!compact && <span className="muted">Click any curve zone to cross-highlight cascades</span>}
      </div>

      {compact && hasBoth && (
        <div className="hist-tabs" role="tablist" aria-label="Probability views">
          <button
            type="button"
            role="tab"
            className="hist-tab-btn"
            aria-selected={activeTab === 'arrival'}
            onClick={() => onTabChange('arrival')}
          >
            {activeTab === 'arrival' && <IconCheck size={16} />}
            <span>Arrival odds</span>
          </button>
          <button
            type="button"
            role="tab"
            className="hist-tab-btn"
            aria-selected={activeTab === 'transfer'}
            onClick={() => onTabChange('transfer')}
          >
            {activeTab === 'transfer' ? (
              <IconCheck size={16} />
            ) : (
              <span className="hist-tab-dot" style={{ background: worstRiskLevel }} aria-hidden="true" />
            )}
            <span>Transfer risk</span>
          </button>
        </div>
      )}

      <div className="hist-split">
        {arrCurve && (!compact || !hasBoth || activeTab === 'arrival') && (() => {
          const span = Math.max(1, arrCurve.xMax - arrCurve.xMin);
          const xOf = (m: number) => pad.x + ((m - arrCurve.xMin) / span) * pw;
          const yOf = (v: number) => baseY - Math.max(0, Math.min(1, v)) * (ph - 8);
          const areaD = buildAreaPath(arrCurve.points, xOf, yOf, baseY);
          const lineD = buildLinePath(arrCurve.points, xOf, yOf);

          const p90Min = it.metrics?.p90_arr_min;
          const showP90 = p90Min != null && p90Min >= arrCurve.xMin && p90Min <= arrCurve.xMax;
          const p90X = showP90 ? xOf(p90Min) : 0;

          const dlMin = data.deadline_min;
          const showDl = dlMin != null && dlMin >= arrCurve.xMin && dlMin <= arrCurve.xMax;
          const dlX = showDl ? xOf(dlMin!) : 0;

          const inRangeLobes = arrCurve.lobes.filter((l) => !l.outOfRange);
          const outTailLobe = arrCurve.lobes.find((l) => l.outOfRange) || null;
          const tailBadgeProb = outTailLobe ? outTailLobe.peak.prob : arrCurve.tailProb;
          const hasTailChip = tailBadgeProb >= 0.005;

          const localCurveMaxY = (centerPx: number, halfPx: number): number => {
            let m = 0;
            for (const p of arrCurve.points) {
              const px = xOf(p.x);
              if (px >= centerPx - halfPx && px <= centerPx + halfPx && p.y > m) {
                m = p.y;
              }
            }
            return m;
          };

          // Place callouts in priority order (largest probability first) with gentle horizontal nudging
          // so major fallback modes are never dropped by a smaller neighbor, and never sit on top of the curve.
          const callouts: Array<{
            peakIdx: number;
            x: number;
            y: number;
            w: number;
            pctTxt: string;
            timeTxt: string;
            tone: string;
            lit: boolean;
          }> = [];
          const sortedForPlacement = [...inRangeLobes].sort(
            (a, b) =>
              b.peak.prob + (activePeak === b.peakIdx ? 0.02 : 0) -
              (a.peak.prob + (activePeak === a.peakIdx ? 0.02 : 0))
          );
          for (const lobe of sortedForPlacement) {
            if (lobe.peak.prob < 0.015 && inRangeLobes.length > 2) continue;
            const pctTxt = lobe.peak.prob > 0 && lobe.peak.prob < 0.005 ? '<1%' : pct(lobe.peak.prob);
            const timeTxt = lobe.peak.is_tail ? `${fmtTime(lobe.peak.arr_min)}+` : fmtTime(lobe.peak.arr_min);
            const labelW = Math.max(pctTxt.length * 7 + 8, 32);
            const halfW = labelW / 2;
            const minX = pad.x + halfW;
            const maxXLim = W - pad.x - halfW;
            const rawX = Math.max(minX, Math.min(maxXLim, xOf(lobe.crestMin)));
            const lobeLo = Math.max(minX, xOf(lobe.startMin));
            const lobeHi = Math.min(maxXLim, xOf(lobe.endMin));

            const offsets = [0, -10, 10, -18, 18, -26, 26];
            let chosenX: number | null = null;
            let chosenY = 13;
            for (const off of offsets) {
              const candX = Math.max(minX, Math.min(maxXLim, rawX + off));
              if (off !== 0 && (candX < lobeLo - 8 || candX > lobeHi + 8)) continue;
              const topCurveY = localCurveMaxY(candX, halfW * 0.7);
              const candY = Math.max(13, Math.min(baseY - 16, yOf(Math.max(lobe.crestY, topCurveY)) - 6));
              const hitsTail = hasTailChip && candX + halfW > W - pad.x - 60 && candY < 24;
              if (hitsTail) continue;
              const hitsExisting = callouts.some(
                (c) => Math.abs(c.x - candX) < (c.w + labelW) / 2 + 4 && Math.abs(c.y - candY) < 16
              );
              if (!hitsExisting) {
                chosenX = candX;
                chosenY = candY;
                break;
              }
            }
            if (chosenX == null) continue;
            callouts.push({
              peakIdx: lobe.peakIdx,
              x: chosenX,
              y: chosenY,
              w: labelW,
              pctTxt,
              timeTxt,
              tone: lobe.tone,
              lit: activePeak === lobe.peakIdx,
            });
          }
          callouts.sort((a, b) => a.x - b.x);

          // Check whether P90 / Due labels collide with any callout, tail chip, or each other
          const dlLblX = Math.max(pad.x + 28, Math.min(W - pad.x - (hasTailChip ? 84 : 28), dlX));
          const p90LblX = Math.max(pad.x + 18, Math.min(W - pad.x - 18, p90X));
          const p90CollidesCallout =
            callouts.some((c) => Math.abs(c.x - p90LblX) < c.w / 2 + 16 && c.y < 26) ||
            (hasTailChip && p90LblX > W - pad.x - 72) ||
            (showDl && Math.abs(dlLblX - p90LblX) < 46);

          let lastTickRight = -99;

          return (
            <div className="hist-panel">
              <div className="hist-head">
                <span>Arrival at {shortHubName(data.dest_name || 'Dest')}</span>
                {p90Min != null && (
                  <span className="muted">P90 {fmtTime(p90Min)}</span>
                )}
              </div>

              <svg className="hist-svg" viewBox={`0 0 ${W} ${H}`} aria-label="Destination arrival probability density">
                <defs>
                  {inRangeLobes.map((lobe) => {
                    const lx1 = Math.max(pad.x, xOf(lobe.startMin));
                    const lx2 = Math.min(W - pad.x, xOf(lobe.endMin));
                    return (
                      <clipPath key={`ac-${lobe.peakIdx}`} id={`arr-clip-${uid}-${lobe.peakIdx}`}>
                        <rect
                          x={lx1.toFixed(1)}
                          y={pad.top - 4}
                          width={Math.max(0.5, lx2 - lx1).toFixed(1)}
                          height={ph + 8}
                        />
                      </clipPath>
                    );
                  })}
                </defs>

                {/* Subtle 50% reference gridline + baseline */}
                <line
                  x1={pad.x}
                  y1={(pad.top + ph * 0.5).toFixed(1)}
                  x2={W - pad.x}
                  y2={(pad.top + ph * 0.5).toFixed(1)}
                  stroke="var(--border)"
                  strokeWidth="0.7"
                  strokeDasharray="2 3"
                  opacity="0.55"
                />
                <line x1={pad.x} y1={baseY} x2={W - pad.x} y2={baseY} stroke="var(--border)" strokeWidth="1" />

                {/* Sliced smooth continuous KDE lobes */}
                {inRangeLobes.map((lobe) => {
                  const lit = activePeak === lobe.peakIdx;
                  const lx1 = Math.max(pad.x, xOf(lobe.startMin));
                  const lx2 = Math.min(W - pad.x, xOf(lobe.endMin));
                  return (
                    <g
                      key={`lobe-${lobe.peakIdx}`}
                      className="hist-svg-interactive"
                      data-hist-peak={lobe.peakIdx}
                      role="button"
                      tabIndex={0}
                      aria-pressed={lit}
                      aria-label={`${lobe.peak.is_plan_a ? 'Plan A' : 'Fallback'} arrival around ${fmtTime(lobe.peak.arr_min)}: ${pct(lobe.peak.prob)}`}
                      style={{ cursor: 'pointer' }}
                      onClick={() => onSelectPeak(lobe.peakIdx)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectPeak(lobe.peakIdx);
                        }
                      }}
                    >
                      <g clipPath={`url(#arr-clip-${uid}-${lobe.peakIdx})`}>
                        <path d={areaD} fill={lobe.tone} fillOpacity={lit ? 0.42 : 0.14} />
                        <path
                          d={lineD}
                          fill="none"
                          stroke={lobe.tone}
                          strokeWidth={lit ? 2.2 : 1.3}
                          strokeOpacity={lit ? 1 : 0.55}
                          strokeLinejoin="round"
                        />
                      </g>
                      <rect
                        x={lx1.toFixed(1)}
                        y={pad.top - 10}
                        width={Math.max(8, lx2 - lx1).toFixed(1)}
                        height={ph + 24}
                        fill="transparent"
                      />
                    </g>
                  );
                })}

                {/* Baseline train-arrival ticks (Plan A + fallback arrival instants) */}
                {inRangeLobes.map((lobe) => {
                  const tx = xOf(Math.max(arrCurve.xMin, Math.min(arrCurve.xMax, lobe.peak.arr_min)));
                  const lit = activePeak === lobe.peakIdx;
                  return (
                    <g key={`atick-${lobe.peakIdx}`} aria-hidden="true">
                      <line
                        x1={tx.toFixed(1)}
                        y1={baseY - 2}
                        x2={tx.toFixed(1)}
                        y2={baseY + 5}
                        stroke={lobe.tone}
                        strokeWidth={lit ? 2.2 : 1.5}
                      />
                      <circle cx={tx.toFixed(1)} cy={baseY} r={lit ? 3 : 2.2} fill={lobe.tone} />
                    </g>
                  );
                })}

                {/* P90 vertical marker */}
                {showP90 && (
                  <g aria-hidden="true">
                    <line
                      x1={p90X.toFixed(1)}
                      y1={pad.top - 4}
                      x2={p90X.toFixed(1)}
                      y2={baseY + 2}
                      stroke="var(--muted)"
                      strokeWidth="1.2"
                      strokeDasharray="3 2"
                    />
                    {!p90CollidesCallout && (
                      <text
                        x={p90LblX.toFixed(1)}
                        y={pad.top - 8}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="600"
                        fill="var(--muted)"
                      >
                        P90
                      </text>
                    )}
                  </g>
                )}

                {/* Deadline marker */}
                {showDl && (
                  <g aria-hidden="true">
                    <line
                      x1={dlX.toFixed(1)}
                      y1={pad.top - 6}
                      x2={dlX.toFixed(1)}
                      y2={baseY + 2}
                      stroke="var(--brand-text)"
                      strokeWidth="1.6"
                      strokeDasharray="4 2"
                    />
                    <text
                      x={dlLblX.toFixed(1)}
                      y="12"
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--brand-text)"
                    >
                      Due {fmtTime(dlMin!)}
                    </text>
                  </g>
                )}

                {/* Clickable lobe probability callouts */}
                {callouts.map((c) => (
                  <g
                    key={`co-${c.peakIdx}`}
                    aria-hidden="true"
                    style={{ cursor: 'pointer' }}
                    onClick={() => onSelectPeak(c.peakIdx)}
                  >
                    <text
                      x={c.x.toFixed(1)}
                      y={c.y.toFixed(1)}
                      textAnchor="middle"
                      fontSize="11.5"
                      fontWeight={c.lit ? 700 : 600}
                      fill={c.lit ? 'var(--text)' : 'var(--muted)'}
                    >
                      {c.pctTxt}
                    </text>
                  </g>
                ))}

                {/* Out-of-range tail chip */}
                {tailBadgeProb >= 0.005 && (
                  <g
                    className={outTailLobe ? 'hist-svg-interactive' : undefined}
                    data-hist-peak={outTailLobe ? outTailLobe.peakIdx : undefined}
                    role={outTailLobe ? 'button' : undefined}
                    tabIndex={outTailLobe ? 0 : undefined}
                    aria-pressed={outTailLobe ? activePeak === outTailLobe.peakIdx : undefined}
                    aria-label={outTailLobe ? `Severe delay tail: ${pct(tailBadgeProb)} chance` : undefined}
                    style={{ cursor: outTailLobe ? 'pointer' : 'default' }}
                    onClick={() => outTailLobe && onSelectPeak(outTailLobe.peakIdx)}
                    onKeyDown={(e) => {
                      if (outTailLobe && (e.key === 'Enter' || e.key === ' ')) {
                        e.preventDefault();
                        onSelectPeak(outTailLobe.peakIdx);
                      }
                    }}
                  >
                    <rect
                      x={(W - pad.x - 56).toFixed(1)}
                      y="4"
                      width="56"
                      height="16"
                      rx="4"
                      fill="var(--md-sys-color-bad-container)"
                      opacity={outTailLobe && activePeak === outTailLobe.peakIdx ? 1 : 0.8}
                    />
                    <text
                      x={(W - pad.x - 28).toFixed(1)}
                      y="15"
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="700"
                      fill="var(--md-sys-color-on-bad-container)"
                    >
                      +{pct(tailBadgeProb)} tail
                    </text>
                  </g>
                )}

                {/* True linear clock-time x-axis labels */}
                {arrCurve.ticks.map((t) => {
                  const tx = xOf(t);
                  const label = fmtTime(t);
                  const labelW = label.length * 5.8;
                  const anchor = tx < pad.x + 28 ? 'start' : tx > W - pad.x - 28 ? 'end' : 'middle';
                  const leftEdge = anchor === 'start' ? tx : anchor === 'end' ? tx - labelW : tx - labelW / 2;
                  if (leftEdge < lastTickRight + 8) return null;
                  lastTickRight = leftEdge + labelW;
                  return (
                    <g key={`xt-${t}`}>
                      <line x1={tx.toFixed(1)} y1={baseY} x2={tx.toFixed(1)} y2={baseY + 3} stroke="var(--border)" strokeWidth="1" />
                      <text
                        x={tx.toFixed(1)}
                        y={H - 6}
                        textAnchor={anchor}
                        fontSize="11"
                        fill="var(--muted)"
                      >
                        {label}
                      </text>
                    </g>
                  );
                })}
              </svg>

              {selPk && (() => {
                const selCumP = peakCumProbs[activePeak] ?? null;
                const showPeakCum = selCumP != null && selCumP - selPk.prob >= 0.005;
                return (
                  <div className="hist-readout muted">
                    {selPk.is_plan_a ? 'Plan A window' : selPk.is_tail ? 'Severe fallback tail' : 'Fallback arrival'}:{' '}
                    <strong>{pct(selPk.prob)}</strong> arrive ~{fmtTime(selPk.arr_min)}
                    {showPeakCum ? ` · ${fmtScenarioProb(selCumP)} by here` : ''} ({fmtDur(selPk.dur_min)})
                  </div>
                );
              })()}
            </div>
          );
        })()}

        {tn && (!compact || !hasBoth || activeTab === 'transfer') && (
          <div className="hist-panel">
            <div className="hist-head">
              <span>
                {shortHubName(tn.station_name)}: {formatTrainLabel(incLeg?.route_short, incLeg?.train_cat)} arrival delay
              </span>
              <span className="muted">
                {tn.walk_min_bound != null && tn.walk_max_bound != null
                  ? `walk ${tn.walk_min_bound.toFixed(0)}–${tn.walk_max_bound.toFixed(0)}m · `
                  : ''}
                max +{fmtTransferSpan(maxCatch)} buffer
              </span>
            </div>

            {tns.length > 1 && (
              <div className="hist-subtabs">
                {tns.map((n, idx) => (
                  <button
                    key={n.station_id + idx}
                    type="button"
                    className="win-btn md-filter-chip"
                    data-tr-idx={idx}
                    aria-pressed={idx === hi}
                    onClick={() => onSelectTransfer(idx)}
                  >
                    {idx === hi && <IconCheck size={15} />}
                    <span>
                      {shortHubName(n.station_name)}
                      {n.catch_prob != null ? ` ${pct(n.catch_prob)}` : ''}
                    </span>
                  </button>
                ))}
              </div>
            )}

            {delayCurve && (() => {
              const xOf = (m: number) => pad.x + (Math.max(0, Math.min(delayCurve.maxX, m)) / delayCurve.maxX) * pw;
              const yOf = (v: number) => baseY - Math.max(0, Math.min(1, v)) * (ph - 8);
              const areaD = buildAreaPath(delayCurve.points, xOf, yOf, baseY);
              const lineD = buildLinePath(delayCurve.points, xOf, yOf);

              const pufCut = maxCatch <= 0 ? 0.5 : maxCatch;
              const pufX = xOf(pufCut);
              const pufPad = maxCatch >= 120 ? 52 : 32;
              const pufLblX = Math.min(W - pad.x - pufPad, Math.max(pad.x + pufPad, pufX));

              // Walk-spread uncertainty band around Puf +Xm from asymmetric Triangular(w_min, w_mode, w_max)
              const hasWalkBounds = tn.walk_min_bound != null && tn.walk_max_bound != null;
              const bandLoMin = hasWalkBounds
                ? Math.max(0, maxCatch - (tn.walk_max_bound! - tn.min_transfer_min))
                : maxCatch;
              const bandHiMin = hasWalkBounds
                ? Math.min(delayCurve.maxX, Math.max(0, maxCatch + (tn.min_transfer_min - tn.walk_min_bound!)))
                : maxCatch;
              const showWalkBand = hasWalkBounds && bandHiMin - bandLoMin >= 0.4;
              const bandX1 = xOf(bandLoMin);
              const bandX2 = xOf(bandHiMin);

              const fbCuts = (tn.fallbacks || [])
                .filter((fb) => fb.max_trigger_delay_min == null || fb.max_trigger_delay_min > pufCut)
                .slice(0, -1)
                .map((fb) => fb.max_trigger_delay_min)
                .filter((m): m is number => m != null && m > pufCut && m < delayCurve.maxX - 2);

              const liveObs = liveObsDelay;
              const showLivePin = liveObs != null && liveObs <= delayCurve.maxX;
              const liveX = showLivePin ? xOf(liveObs!) : 0;
              const liveLblX = Math.max(pad.x + 28, Math.min(W - pad.x - 28, liveX));
              const liveLblOk =
                showLivePin && Math.abs(liveLblX - pufLblX) >= (maxCatch >= 120 ? 82 : 62);

              return (
                <svg
                  className="hist-svg"
                  viewBox={`0 0 ${W} ${H}`}
                  aria-label={`${tn.station_name} incoming arrival delay probability density`}
                >
                  <defs>
                    {delayCurve.zones.map((z, zi) => {
                      const zx1 = xOf(z.startMin);
                      const zx2 = xOf(z.endMin);
                      return (
                        <clipPath key={`dc-${zi}`} id={`del-clip-${uid}-${zi}`}>
                          <rect
                            x={zx1.toFixed(1)}
                            y={pad.top - 4}
                            width={Math.max(0.5, zx2 - zx1).toFixed(1)}
                            height={ph + 8}
                          />
                        </clipPath>
                      );
                    })}
                  </defs>

                  {/* Soft background zone bands */}
                  {delayCurve.zones.map((z, zi) => {
                    const zx1 = xOf(z.startMin);
                    const zx2 = xOf(z.endMin);
                    return (
                      <rect
                        key={`zbg-${zi}`}
                        x={zx1.toFixed(1)}
                        y={pad.top}
                        width={Math.max(0, zx2 - zx1).toFixed(1)}
                        height={ph}
                        fill={z.tone}
                        fillOpacity="0.06"
                      />
                    );
                  })}

                  {/* Subtle 50% gridline + baseline */}
                  <line
                    x1={pad.x}
                    y1={(pad.top + ph * 0.5).toFixed(1)}
                    x2={W - pad.x}
                    y2={(pad.top + ph * 0.5).toFixed(1)}
                    stroke="var(--border)"
                    strokeWidth="0.7"
                    strokeDasharray="2 3"
                    opacity="0.55"
                  />
                  <line x1={pad.x} y1={baseY} x2={W - pad.x} y2={baseY} stroke="var(--border)" strokeWidth="1" />

                  {/* Smooth PCHIP PDF sliced cleanly via clipPath at exact cutoff minutes */}
                  {delayCurve.zones.map((z, zi) => {
                    const lit = activeOut === z.outcomeIdx;
                    const zx1 = xOf(z.startMin);
                    const zx2 = xOf(z.endMin);
                    const syncCase = z.outcomeIdx === 0 ? 'A' : `T${hi}F${z.outcomeIdx - 1}`;
                    return (
                      <g
                        key={`dz-${zi}`}
                        className="hist-svg-interactive"
                        data-hist-zone={z.outcomeIdx}
                        role="button"
                        tabIndex={0}
                        aria-pressed={lit}
                        aria-label={
                          z.outcomeIdx === 0
                            ? `Catch plan A if delay ≤+${fmtTransferSpan(maxCatch)}`
                            : `Fallback scenario ${z.outcomeIdx}`
                        }
                        style={{ cursor: 'pointer' }}
                        onClick={() => onSelectOutcome(z.outcomeIdx, syncCase)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            onSelectOutcome(z.outcomeIdx, syncCase);
                          }
                        }}
                      >
                        <g clipPath={`url(#del-clip-${uid}-${zi})`}>
                          <path d={areaD} fill={z.tone} fillOpacity={lit ? 0.42 : 0.14} />
                          <path
                            d={lineD}
                            fill="none"
                            stroke={z.tone}
                            strokeWidth={lit ? 2.2 : 1.3}
                            strokeOpacity={lit ? 1 : 0.55}
                            strokeLinejoin="round"
                          />
                        </g>
                        <rect
                          x={zx1.toFixed(1)}
                          y={pad.top - 10}
                          width={Math.max(8, zx2 - zx1).toFixed(1)}
                          height={ph + 24}
                          fill="transparent"
                        />
                      </g>
                    );
                  })}

                  {/* Shaded stochastic walk-spread band around Puf +Xm */}
                  {showWalkBand && bandX2 > bandX1 + 1 && (
                    <g aria-hidden="true">
                      <rect
                        x={bandX1.toFixed(1)}
                        y={pad.top - 2}
                        width={(bandX2 - bandX1).toFixed(1)}
                        height={ph + 4}
                        fill="var(--mid)"
                        fillOpacity="0.16"
                      />
                      <line
                        x1={bandX1.toFixed(1)}
                        y1={pad.top - 2}
                        x2={bandX1.toFixed(1)}
                        y2={baseY + 2}
                        stroke="var(--mid)"
                        strokeWidth="0.9"
                        strokeDasharray="2 2"
                        opacity="0.7"
                      />
                      <line
                        x1={bandX2.toFixed(1)}
                        y1={pad.top - 2}
                        x2={bandX2.toFixed(1)}
                        y2={baseY + 2}
                        stroke="var(--mid)"
                        strokeWidth="0.9"
                        strokeDasharray="2 2"
                        opacity="0.7"
                      />
                    </g>
                  )}

                  {/* Exact Buffer +Xm cutoff line */}
                  <line
                    x1={pufX.toFixed(1)}
                    y1="18"
                    x2={pufX.toFixed(1)}
                    y2={baseY + 2}
                    stroke="var(--text)"
                    strokeWidth="1.6"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={pufLblX.toFixed(1)}
                    y="14"
                    textAnchor="middle"
                    fontSize="11.5"
                    fontWeight="700"
                    fill="var(--text)"
                  >
                    Buffer +{fmtTransferSpan(maxCatch)}
                  </text>

                  {/* Fallback cutoff dividers */}
                  {fbCuts.map((cm, ci) => {
                    const fx = xOf(cm);
                    if (Math.abs(fx - pufX) < 16) return null;
                    return (
                      <line
                        key={`fbc-${ci}`}
                        x1={fx.toFixed(1)}
                        y1={pad.top - 2}
                        x2={fx.toFixed(1)}
                        y2={baseY + 2}
                        stroke="var(--muted)"
                        strokeWidth="1.2"
                        strokeDasharray="2 3"
                      />
                    );
                  })}

                  {/* Live observed delay marker on baseline */}
                  {showLivePin && (
                    <g aria-hidden="true">
                      <line
                        x1={liveX.toFixed(1)}
                        y1={pad.top}
                        x2={liveX.toFixed(1)}
                        y2={baseY + 2}
                        stroke={liveObs! >= 10 ? 'var(--bad)' : 'var(--mid)'}
                        strokeWidth="1.3"
                        strokeDasharray="2 2"
                        opacity="0.85"
                      />
                      <circle
                        cx={liveX.toFixed(1)}
                        cy={baseY}
                        r="3.2"
                        fill={liveObs! >= 10 ? 'var(--bad)' : 'var(--mid)'}
                      />
                      {liveLblOk && (
                        <text
                          x={liveLblX.toFixed(1)}
                          y="14"
                          textAnchor="middle"
                          fontSize="10.5"
                          fontWeight="700"
                          fill={liveObs! >= 10 ? 'var(--bad)' : 'var(--mid)'}
                        >
                          LIVE +{liveObs}m
                        </text>
                      )}
                    </g>
                  )}

                  {/* Tail mass badge when > maxX has >= 1% */}
                  {delayCurve.tailProb >= 0.01 && (
                    <text
                      x={(W - pad.x).toFixed(1)}
                      y={pad.top + 10}
                      textAnchor="end"
                      fontSize="10"
                      fontWeight="600"
                      fill="var(--muted)"
                    >
                      +{pct(delayCurve.tailProb)} &gt;{delayCurve.maxX}m
                    </text>
                  )}

                  {/* True linear minute x-axis ticks */}
                  {delayCurve.ticks.map((t, ti) => {
                    const tx = xOf(t);
                    const anchor = ti === 0 ? 'start' : ti === delayCurve.ticks.length - 1 ? 'end' : 'middle';
                    return (
                      <g key={`dt-${t}`}>
                        <line x1={tx.toFixed(1)} y1={baseY} x2={tx.toFixed(1)} y2={baseY + 3} stroke="var(--border)" strokeWidth="1" />
                        <text x={tx.toFixed(1)} y={H - 6} textAnchor={anchor} fontSize="11" fill="var(--muted)">
                          {t === 0 ? '0m' : `+${t}m`}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              );
            })()}

            {(() => {
              const nextLeg = (it.legs || [])[hi + 1];
              return (
                <>
                  {tn.is_delayed_earlier_catch && nextLeg && (
                    <div className="hist-readout muted" style={{ marginBottom: 8 }}>
                      Outgoing {formatTrainLabel(nextLeg.route_short, nextLeg.train_cat)} (sched. {fmtTime(nextLeg.dep_min)}) is running late (~
                      {fmtTime(legEffDep(nextLeg))}) — miss risk includes early train recovery.
                    </div>
                  )}

                  <div className="outcome-caption muted">
                    {`If you reach ${shortHubName(tn.station_name)}: cumulative % by arrival (+X% = option alone) · → arrival, vs Plan A ${fmtTime(
                      planSchedArr
                    )}${it.has_delayed_earlier_catch ? ' (live)' : ' (sched.)'}`}
                  </div>
                  {(() => {
                    const hasTnForecastGlobal =
                      it.metrics?.has_forecast === true ||
                      it.metrics?.prob_no_missed_transfer != null ||
                      tn.catch_prob != null;
                    const cumCondProbs =
                      hasTnForecastGlobal && tn.catch_prob != null
                        ? cumulativeProbsByArrival([
                            { arrMin: planSchedArr, prob: tn.catch_prob, isPrimary: true },
                            ...(tn.fallbacks || []).map((fb) => ({
                              arrMin: fb.scheduled_final_arr_min ?? fb.expected_final_arr_min,
                              prob: fb.trigger_prob,
                            })),
                          ])
                        : [];
                    const planACum = cumCondProbs[0] ?? null;
                    const planACumTxt =
                      planACum != null && tn.catch_prob != null && planACum - tn.catch_prob >= 0.005
                        ? `${fmtScenarioProb(planACum)} (+${pct(tn.catch_prob)})`
                        : tn.catch_prob != null
                        ? pct(tn.catch_prob)
                        : '—';
                    return (
                  <div className="outcome-list" role="group" aria-label="Next train outcomes">
                    <button
                      type="button"
                      className="outcome-row"
                      data-hist-outcome="0"
                      aria-pressed={activeOut === 0}
                      onClick={() => onSelectOutcome(0, 'A')}
                    >
                      <span className="outcome-dot" style={{ background: 'var(--good)' }} aria-hidden="true" />
                      <div className="outcome-left">
                        <strong>
                          {formatTrainLabel(nextLeg?.route_short, nextLeg?.train_cat) || 'Next'}{' '}
                          {nextLeg?.is_delayed_earlier_catch
                            ? `~${fmtTime(legEffDep(nextLeg))} (sched. ${fmtTime(nextLeg.dep_min)})`
                            : fmtTime(nextLeg?.dep_min || 0)}
                        </strong>
                  <span className="muted">
                    {tn.fallbacks?.[0]?.min_trigger_delay_min === 0 &&
                    !tn.fallbacks[0].is_recovery_fallback &&
                    (tn.catch_prob == null || tn.catch_prob < 0.01)
                      ? 'Plan A · missed even at +0m'
                      : `Plan A · if ≤+${fmtTransferSpan(maxCatch)}`}
                  </span>
                </div>
                <div className="outcome-right">
                  <strong style={{ color: 'var(--good)' }}>{planACumTxt}</strong>
                  <span className="muted">→ {fmtTime(effArr)} · on plan</span>
                </div>
              </button>

              {(tn.fallbacks || []).map((fb, fi) => {
                const oid = fi + 1;
                const cProb = fb.catch_prob ?? 1.0;
                const hasTnForecast = hasTnForecastGlobal;
                const condShare = fb.trigger_prob ?? 0;
                const jProb = fb.joint_prob ?? condShare;
                const jTxt = fmtScenarioProb(jProb, hasTnForecast);
                const condTxt = fmtScenarioProb(condShare, hasTnForecast);
                const cumCond = cumCondProbs[oid] ?? null;
                const cumCondTxt = cumCond != null ? fmtScenarioProb(cumCond, true) : null;
                // Show the overall (all-transfer) probability only when it differs from the share at
                // this transfer (earlier transfers / cancellations), so the two are never confused.
                const showOverall = hasTnForecast && Math.abs(jProb - condShare) >= 0.005;
                const later = fbLaterMin(fb, planSchedArr);
                const clr = !hasTnForecast
                  ? 'var(--muted)'
                  : condShare >= 0.5
                  ? 'var(--bad)'
                  : condShare >= 0.15
                  ? 'var(--mid)'
                  : 'var(--muted)';
                const zMatch = delayCurve?.zones.find((z) => z.outcomeIdx === oid);
                const zoneClr = zMatch?.tone ?? (fi === 0 ? 'var(--mid)' : 'var(--bad)');
                const isCancelFb =
                  !fb.is_recovery_fallback &&
                  Boolean(fb.is_delayed_earlier_catch) &&
                  fb.max_trigger_delay_min != null &&
                  fb.max_trigger_delay_min <= maxCatch;
                const rngTxt = fb.is_recovery_fallback
                  ? fb.max_trigger_delay_min != null && fb.max_trigger_delay_min > maxCatch
                    ? `If ${fmtTime(fb.missed_dep_min)} recovers or ≥+${maxCatch + 1}m`
                    : `If ${fmtTime(fb.missed_dep_min)} recovers`
                  : isCancelFb
                  ? `If ${formatTrainLabel(fb.missed_route_short) || 'plan'} canceled`
                  : fb.max_trigger_delay_min != null && fb.max_trigger_delay_min < 200 && fi < tn.fallbacks.length - 1
                  ? `+${fb.min_trigger_delay_min}..${fb.max_trigger_delay_min}m`
                  : `≥+${fb.min_trigger_delay_min}m`;
                return (
                  <button
                    key={fb.next_trip_id + fi}
                    type="button"
                    className="outcome-row"
                    data-hist-outcome={oid}
                    aria-pressed={activeOut === oid}
                    onClick={() => onSelectOutcome(oid, `T${hi}F${fi}`)}
                  >
                    <span className="outcome-dot" style={{ background: zoneClr }} aria-hidden="true" />
                    <div className="outcome-left">
                      <strong>{formatFallbackTitle(fb, true, isStayOnBoardFallback(it.legs?.[hi], fb))}</strong>
                      <span className="muted">
                        {rngTxt}
                        {showOverall ? ` · ${jTxt} overall` : ''}
                        {fb.is_crowded_fallback && (
                          <span className="itin-crowd-badge">Crowded fallback risk</span>
                        )}
                      </span>
                    </div>
                    <div className="outcome-right">
                      <strong style={{ color: clr }}>
                        {cumCondTxt ? (
                          <>
                            {cumCondTxt}{' '}
                            <span className="muted" style={{ fontWeight: 500 }}>
                              (+{condTxt})
                            </span>
                          </>
                        ) : (
                          condTxt
                        )}
                      </strong>
                      <span className="muted">
                        → {fmtTime(fb.scheduled_final_arr_min ?? fb.expected_final_arr_min)}
                        {later != null ? ` (${fmtLater(later)})` : ''}
                        {cProb < 0.995 ? ` · ${pct(cProb)} onward catch` : ''}
                      </span>
                    </div>
                  </button>
                );
              })}
                  </div>
                    );
                  })()}
                </>
              );
            })()}
          </div>
        )}
      </div>
    </section>
  );
});
