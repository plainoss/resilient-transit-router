import { memo, useState } from 'react';
import type { ResilientItinerary } from '../types';
import {
  classifyTransitProduct,
  fmtTime,
  formatCascadeChipSub,
  formatCascadeProbLabel,
  itinEffArr,
  itinEffDep,
  legEffDep,
  pct,
  productColors,
} from '../utils';
import type { CascadeScenario, CascadeSeg } from '../utils';
import { uncoveredMass } from '../forecast';
import { IconCheck } from './Icons';

interface CascadeSectionProps {
  it: ResilientItinerary;
  scenarios: CascadeScenario[];
  selectedCaseId: string;
  onSelectCase: (id: string) => void;
  showRare: boolean;
  onToggleRare: () => void;
  showDelayShadows: boolean;
  compact: boolean;
}

interface WarpSegment {
  a: number;
  b: number;
  wt: number;
  x1: number;
  x2: number;
}

function buildWarpMapper(
  vis: CascadeScenario[],
  vbW: number,
  pad: number,
  baseMarks: number[]
): { xFn: (m: number) => number; warpZones: number[]; maxT: number } {
  const knots: number[] = [...baseMarks];
  vis.forEach((sc) => {
    if (sc.branchMin != null) knots.push(sc.branchMin);
    sc.segs.forEach((s) => {
      if (!s.dim) {
        knots.push(s.a, s.b);
      }
    });
  });

  const uniq = Array.from(new Set(knots.filter((n) => Number.isFinite(n)))).sort((a, b) => a - b);
  if (uniq.length < 2) {
    const t0 = uniq[0] ?? 0;
    return {
      xFn: () => pad,
      warpZones: [],
      maxT: t0 + 30,
    };
  }

  const segs: WarpSegment[] = [];
  const warpZones: number[] = [];
  for (let i = 0; i + 1 < uniq.length; i++) {
    const a = uniq[i];
    const b = uniq[i + 1];
    const dt = b - a;
    if (dt <= 0) continue;
    const isWaitOnly = !vis.some((sc) => sc.segs.some((s) => !s.dim && s.a <= a && s.b >= b));
    let wt = dt;
    if (isWaitOnly && dt >= 40) {
      wt = 11 + Math.sqrt(dt);
      warpZones.push((a + b) / 2);
    } else if (dt <= 16) {
      wt = Math.max(dt, 14);
    }
    segs.push({ a, b, wt, x1: 0, x2: 0 });
  }

  const totW = segs.reduce((acc, s) => acc + s.wt, 0) || 1;
  const usW = Math.max(40, vbW - pad * 2);
  let cx = pad;
  segs.forEach((s) => {
    s.x1 = cx;
    s.x2 = cx + (s.wt / totW) * usW;
    cx = s.x2;
  });

  const xFn = (m: number): number => {
    if (m <= segs[0].a) return pad;
    for (const s of segs) {
      if (m <= s.b) {
        return s.x1 + ((m - s.a) / Math.max(0.01, s.b - s.a)) * (s.x2 - s.x1);
      }
    }
    return vbW - pad;
  };

  return { xFn, warpZones, maxT: uniq[uniq.length - 1] };
}

interface DrawSeg extends CascadeSeg {
  x1: number;
  x2: number;
  sw: number;
}

export const CascadeSection = memo(function CascadeSection({
  it,
  scenarios,
  selectedCaseId,
  onSelectCase,
  showRare,
  onToggleRare,
  showDelayShadows,
  compact,
}: CascadeSectionProps) {
  const [hoveredCaseId, setHoveredCaseId] = useState<string | null>(null);

  const nonRare = scenarios.filter((s) => !s.isRare);
  const rareScens = scenarios.filter((s) => s.isRare);
  if (nonRare.length <= 1 && rareScens.length > 0) {
    nonRare.push(rareScens.shift()!);
  }
  const rareSum = rareScens.reduce((a, s) => a + (s.probVal || 0), 0);
  const rareSelected = rareScens.some((s) => s.id === selectedCaseId);
  const visible = showRare || rareSelected ? scenarios : nonRare;

  // Hide entire fallback cascade card on simple single-scenario direct routes
  if (scenarios.length <= 1 || (visible.length <= 1 && rareScens.length === 0)) {
    return null;
  }

  const activeSc = visible.find((s) => s.id === selectedCaseId) || visible[0];
  const previewSc = (hoveredCaseId && visible.find((s) => s.id === hoveredCaseId)) || activeSc;

  const effDep = itinEffDep(it);
  const effArr = itinEffArr(it);
  const planSchedArr = it.has_delayed_earlier_catch ? effArr : it.scheduled_arr_min;

  const vbW = compact ? 320 : 640;
  const padX = 8;

  const legMarks = (it.legs || []).map((lg) => legEffDep(lg));
  const { xFn, warpZones, maxT } = buildWarpMapper(visible, vbW, padX, [
    effDep,
    ...legMarks,
    planSchedArr,
  ]);

  const rawTicks = Array.from(
    new Set([
      effDep,
      ...legMarks,
      planSchedArr,
      ...visible.filter((s) => s.id !== 'A').map((s) => s.arrMin),
    ])
  )
    .filter((t) => t <= maxT + 5)
    .sort((a, b) => a - b);

  const guides = Array.from(new Set([effDep, ...legMarks, planSchedArr]))
    .filter((t) => t <= maxT + 2)
    .sort((a, b) => a - b);

  const planASegsLen = visible[0]?.segs.length ?? it.legs.length;
  const trunkPrefix =
    previewSc.id === 'A' ? planASegsLen : previewSc.keepPrefix ?? -1;

  // Compute non-overlapping ruler ticks ahead of render with edge-aware textAnchor
  const rulerTicks: Array<{ t: number; x: number; anchor: 'start' | 'middle' | 'end'; clr: string }> = [];
  let lastTickRight = -99;
  rawTicks.forEach((t) => {
    const x = Math.min(vbW - 4, Math.max(4, xFn(t)));
    const anchor: 'start' | 'middle' | 'end' = x > vbW - 36 ? 'end' : x < 36 ? 'start' : 'middle';
    const estW = fmtTime(t).length * 5.8;
    const leftEdge = anchor === 'start' ? x : anchor === 'end' ? x - estW : x - estW / 2;
    const rightEdge = leftEdge + estW;
    if (leftEdge < lastTickRight + 6) return;
    lastTickRight = rightEdge;
    const clr =
      t === effDep
        ? 'var(--good)'
        : t === planSchedArr
        ? 'var(--md-sys-color-primary)'
        : 'var(--md-sys-color-on-surface-variant)';
    rulerTicks.push({ t, x, anchor, clr });
  });

  const cy = 23;
  const pillH = 21;
  const pillR = 6.5;
  const svgH = 40;

  return (
    <section id="cascade-section" className="detail-section-card cascade-card" aria-label="Fallback cascade scenarios">
      <div className="section-head">
        <h4>Fallback scenarios</h4>
        {rareScens.length > 0 && (
          <button type="button" className="link-toggle-btn cascade-rare-btn" onClick={onToggleRare}>
            {showRare || rareSelected
              ? `Hide ${rareScens.length} rare`
              : rareSum === 0
                ? `+${rareScens.length} rare`
                : `+${rareScens.length} rare (${rareSum < 0.005 ? '<1%' : pct(rareSum)})`}
          </button>
        )}
      </div>

      <div className="cascade-note muted">
        {(() => {
          const hasAnyProb =
            it.metrics?.has_forecast === true ||
            it.metrics?.prob_no_missed_transfer != null;
          if (!hasAnyProb) {
            return 'Forecast unavailable — fallback odds are not shown.';
          }
          const rest = uncoveredMass(scenarios.map((s) => s.probVal || 0));
          const over = scenarios.reduce((a, s) => a + (s.probVal || 0), 0) - 1;
          const base = 'Cumulative % = chance of arriving by that option (+X% = that option alone); "later" = scheduled arrival minus Plan A\'s';
          if (over > 0.03) return `${base} (scenarios overlap slightly: rounding or correlated delays).`;
          return rest >= 0.02 ? `${base} · other outcomes (cancellations etc.) ${pct(rest)}.` : `${base}.`;
        })()}
      </div>

      {/* Card chip parity for quick jumping & histogram cross-highlighting */}
      <div className="cascade-pills" role="group" aria-label="Choose scenario">
        {visible.map((sc) => {
          const isSel = activeSc.id === sc.id;
          return (
            <button
              key={sc.id}
              type="button"
              className="cascade-pill"
              data-case={sc.id}
              aria-pressed={isSel}
              onMouseEnter={() => setHoveredCaseId(sc.id)}
              onMouseLeave={() => setHoveredCaseId((cur) => (cur === sc.id ? null : cur))}
              onClick={() => onSelectCase(sc.id)}
            >
              <div className="cascade-pill-top">
                <strong className="cascade-pill-title">
                  {isSel && <IconCheck size={14} />}
                  <span>{sc.title}</span>
                </strong>
                <span className="cascade-pill-prob">{formatCascadeProbLabel(sc, true)}</span>
              </div>
              <div className="cascade-pill-sub muted">
                {formatCascadeChipSub(sc)}
              </div>
            </button>
          );
        })}
      </div>

      {/* Option C3 Single-Trunk Branch Tree on Shared Warp Axis */}
      <div className="cascade-lane-wrap">
        <svg
          className="cascade-ruler-svg"
          viewBox={`0 0 ${vbW} 18`}
          aria-hidden="true"
        >
          {rulerTicks.map((tk) => (
            <text
              key={`tk-${tk.t}`}
              x={tk.x.toFixed(1)}
              y="12"
              textAnchor={tk.anchor}
              fontSize={compact ? 9.5 : 10}
              fontWeight={tk.t === effDep || tk.t === planSchedArr ? 600 : 500}
              fill={tk.clr}
            >
              {fmtTime(tk.t)}
            </text>
          ))}
          {warpZones.map((wm, wi) => (
            <text
              key={`wz-${wi}`}
              x={xFn(wm).toFixed(1)}
              y="12"
              textAnchor="middle"
              fontSize={compact ? 9.5 : 10}
              fontWeight="700"
              fill="var(--mid)"
            >
              //
            </text>
          ))}
        </svg>

        {visible.map((sc) => {
          const isSel = activeSc.id === sc.id;
          const isTrunk = sc.id === 'A';
          const isGreenArr =
            isTrunk || sc.delta === 'On plan' || sc.delta === 'Same arrival' || sc.delta.includes('earlier');

          const segsSrc = isTrunk ? sc.segs : sc.segs.filter((s) => !s.dim);
          const drawSegs: DrawSeg[] = segsSrc.map((s) => {
            const x1 = xFn(s.a);
            const x2 = Math.min(vbW - 2, Math.max(x1 + (s.dim ? 18 : 26), xFn(s.b)));
            return { ...s, x1, x2, sw: x2 - x1 };
          });
          for (let i = 0; i + 1 < drawSegs.length; i++) {
            if (drawSegs[i].x2 > drawSegs[i + 1].x1 - 2) {
              drawSegs[i].x2 = Math.max(drawSegs[i].x1 + 18, drawSegs[i + 1].x1 - 2);
              drawSegs[i].sw = drawSegs[i].x2 - drawSegs[i].x1;
            }
          }

          const branchX = !isTrunk && sc.branchMin != null ? xFn(sc.branchMin) : null;
          const firstActive = drawSegs[0];
          const branchWaits = isTrunk ? sc.waits : sc.waits.filter((w) => !w.dim);

          return (
            <button
              key={sc.id}
              type="button"
              className={`cascade-sc-card ${isTrunk ? 'is-trunk' : ''}`}
              data-case-lane={sc.id}
              aria-pressed={isSel}
              onMouseEnter={() => setHoveredCaseId(sc.id)}
              onMouseLeave={() => setHoveredCaseId((cur) => (cur === sc.id ? null : cur))}
              onFocus={() => setHoveredCaseId(sc.id)}
              onBlur={() => setHoveredCaseId((cur) => (cur === sc.id ? null : cur))}
              onClick={() => onSelectCase(sc.id)}
            >
              <div className="cascade-sc-top">
                <span className="cascade-sc-title">
                  {isSel && <IconCheck size={13} />}
                  <span>
                    {sc.title} · {formatCascadeProbLabel(sc)}
                  </span>
                </span>
                <span className={`cascade-sc-arr ${isGreenArr ? 'is-good' : ''}`}>
                  <span>
                    {fmtTime(sc.arrMin)} · {sc.delta}
                  </span>
                  {sc.expArrMin != null && (
                    <span className="cascade-sc-exp">~{fmtTime(sc.expArrMin)} exp.</span>
                  )}
                </span>
              </div>

              <svg
                className="cascade-pill-svg"
                viewBox={`0 0 ${vbW} ${svgH}`}
                aria-hidden="true"
              >
                {guides.map((gm, gi) => {
                  const gx = xFn(gm);
                  return (
                    <line
                      key={`g-${gi}`}
                      x1={gx.toFixed(1)}
                      y1="0"
                      x2={gx.toFixed(1)}
                      y2={svgH}
                      stroke="var(--md-sys-color-outline-variant)"
                      strokeWidth="1"
                      strokeDasharray="2 2"
                      opacity="0.7"
                    />
                  );
                })}

                {branchX != null && firstActive && (
                  <path
                    d={`M ${branchX.toFixed(1)} 1 L ${branchX.toFixed(1)} ${cy} L ${firstActive.x1.toFixed(1)} ${cy}`}
                    fill="none"
                    stroke="var(--md-sys-color-primary)"
                    strokeWidth="1.4"
                    strokeDasharray="3 2"
                    opacity="0.85"
                  />
                )}

                {branchWaits.map((w, wi) => {
                  const prev = drawSegs.find((s) => Math.abs(s.b - w.a) < 1);
                  const x1 = prev ? prev.x2 : xFn(w.a);
                  const x2 = xFn(w.b);
                  const mx = (x1 + x2) / 2;
                  const clr = w.err ? 'var(--bad)' : 'var(--muted)';
                  if (x2 <= x1 + 4) return null;
                  return (
                    <g key={`bw-${wi}`}>
                      <line
                        x1={x1.toFixed(1)}
                        y1={cy}
                        x2={x2.toFixed(1)}
                        y2={cy}
                        stroke={clr}
                        strokeWidth="1.4"
                        strokeDasharray="2 2"
                      />
                      {w.txt && x2 - x1 >= 26 && (
                        <text
                          x={mx.toFixed(1)}
                          y={(cy - pillH / 2 - 4).toFixed(1)}
                          textAnchor="middle"
                          fontSize={compact ? 9 : 9.5}
                          fill={clr}
                          style={{
                            paintOrder: 'stroke',
                            stroke: isSel
                              ? 'color-mix(in srgb, var(--md-sys-color-secondary-container) 55%, var(--md-sys-color-surface-container-lowest))'
                              : 'var(--md-sys-color-surface-container-lowest)',
                            strokeWidth: 4,
                            strokeLinejoin: 'round',
                          }}
                        >
                          {w.txt}
                        </text>
                      )}
                    </g>
                  );
                })}

                {drawSegs.map((s, idx) => {
                  const prod = productColors(classifyTransitProduct(s.t));
                  const hl =
                    isTrunk && trunkPrefix >= 0 ? (idx < trunkPrefix ? 1 : 0.35) : s.dim ? 0.35 : 1;
                  const compactTxt = (s.t || '').replace(/\s+/g, '');
                  const lbl = s.sw >= 44 ? s.t : compactTxt;
                  const showLbl = s.sw >= (lbl.length <= 2 ? 18 : 24);
                  const ov = isTrunk && showDelayShadows ? s.overrun || 0 : 0;
                  const ovEnd = ov >= 4 ? Math.min(vbW - 2, s.x2 + Math.min(18, ov)) : 0;

                  return (
                    <g key={`pill-${idx}`}>
                      <rect
                        x={s.x1.toFixed(1)}
                        y={cy - pillH / 2}
                        width={s.sw.toFixed(1)}
                        height={pillH}
                        rx={pillR}
                        fill={prod.bg}
                        opacity={hl}
                      />
                      {ov >= 4 && ovEnd > s.x2 && (
                        <line
                          x1={s.x2.toFixed(1)}
                          y1={cy + pillH / 2 + 2.5}
                          x2={ovEnd.toFixed(1)}
                          y2={cy + pillH / 2 + 2.5}
                          stroke={ov >= 12 ? 'var(--bad)' : 'var(--mid)'}
                          strokeWidth="2.3"
                          strokeLinecap="round"
                        />
                      )}
                      {showLbl && (
                        <text
                          x={(s.x1 + s.sw / 2).toFixed(1)}
                          y={cy + 3.5}
                          textAnchor="middle"
                          fontSize={s.sw < 24 ? 9 : 10}
                          fontWeight="700"
                          fill={prod.fg}
                          opacity={hl < 1 ? 0.72 : 1}
                        >
                          {lbl}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            </button>
          );
        })}
      </div>

      <div className="cascade-impact-note muted">{activeSc.impact}</div>
    </section>
  );
});
