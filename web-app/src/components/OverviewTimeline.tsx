import { Fragment, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { IconExpandLess, IconExpandMore } from './Icons';
import type { LegInfo, ResilientItinerary } from '../types';
import {
  classifyTransitProduct,
  cumulativeFallbackProb,
  fmtTime,
  formatFallbackWaitDelta,
  formatTrainLabel,
  hasUnabsorbedChronicTrain,
  isItineraryCanceled,
  isStayOnBoardFallback,
  itinEffArr,
  itinEffDep,
  legDbAgrees,
  legEffArr,
  legEffDep,
  legEstArrDelay,
  legShadowOverrun,
  pct,
  productColors,
  resolveTopFallbackIndex,
  topFallbackOf,
  transferRiskAssessment,
} from '../utils';
import type { TopFallback } from '../utils';

interface OverviewTimelineProps {
  it: ResilientItinerary;
  xFn: (m: number) => number;
  showDelayShadows: boolean;
  vbW: number;
  endCap: number;
  compact?: boolean;
  fbExpanded?: boolean;
  onToggleFb?: () => void;
  fbDrawerId?: string;
  fbTrainCat?: string;
  fbTrainCats?: readonly string[];
}

function estTextWidth(text: string, fontSize: number): number {
  let units = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === ' ') units += 0.32;
    else if (ch >= 'A' && ch <= 'Z') units += ch === 'I' ? 0.34 : ch === 'W' || ch === 'M' ? 0.86 : 0.66;
    else if (ch >= '0' && ch <= '9') units += 0.58;
    else units += 0.52;
  }
  return units * fontSize;
}

function legEstIndicator(lg: LegInfo): { text: string; isCanceled: boolean; severe: boolean; agreed: boolean } | null {
  if (lg.live_canceled) {
    return { text: 'CANCEL', isCanceled: true, severe: true, agreed: false };
  }
  const d = legEstArrDelay(lg);
  if (d >= 1) {
    const agreed = legDbAgrees(lg);
    return { text: agreed ? `+${d}` : `~+${d}`, isCanceled: false, severe: d >= 10, agreed };
  }
  return null;
}

function buildCompactTimeMapper(
  it: ResilientItinerary,
  showDelayShadows: boolean,
  padX: number,
  endCap: number,
  whEnd: number
): { xFn: (m: number) => number; isTailWarped: boolean } {
  const legs = it.legs || [];
  const effDep = itinEffDep(it);
  const effArr = itinEffArr(it);
  const maxOverrunEnd = legs.reduce((mx, lg) => {
    const live = legEstIndicator(lg);
    const ov = showDelayShadows && !live?.isCanceled ? legShadowOverrun(lg) : 0;
    return Math.max(mx, legEffArr(lg) + ov);
  }, effArr);
  const baseEnd = Math.max(effDep + 15, effArr, maxOverrunEnd);
  const planSpan = Math.max(15, effArr - effDep);
  const tailExtra = Math.max(0, whEnd - baseEnd);
  const cappedTail = Math.min(tailExtra, Math.max(18, planSpan * 0.25));
  const isTailWarped = tailExtra > cappedTail + 10;
  const connEnd = baseEnd + cappedTail;
  const plotW = Math.max(100, endCap - padX);

  type Interval = { a: number; b: number; minW: number; w: number; x1: number; x2: number };
  const intervals: Interval[] = [];
  let cursor = effDep;

  legs.forEach((lg) => {
    const dep = Math.max(cursor, legEffDep(lg));
    const arr = Math.max(dep + 1, legEffArr(lg));
    if (dep > cursor) {
      intervals.push({ a: cursor, b: dep, minW: 5, w: 0, x1: 0, x2: 0 });
    }
    const minLegW = Math.min(54, Math.max(24, estTextWidth(formatTrainLabel(lg.route_short, lg.train_cat), 10) + 8));
    intervals.push({ a: dep, b: arr, minW: minLegW, w: 0, x1: 0, x2: 0 });
    cursor = arr;
  });

  if (connEnd > cursor) {
    intervals.push({ a: cursor, b: connEnd, minW: 8, w: 0, x1: 0, x2: 0 });
  }

  if (!intervals.length) {
    return { xFn: () => padX, isTailWarped: false };
  }

  const totalDur = Math.max(1, intervals.reduce((acc, iv) => acc + (iv.b - iv.a), 0));
  const rawMinSum = intervals.reduce((acc, iv) => acc + iv.minW, 0);
  const budget = plotW * 0.88;
  if (rawMinSum > budget) {
    const floors = intervals.map((iv) => (iv.minW >= 20 ? 18 : Math.min(iv.minW, 3.5)));
    const floorSum = floors.reduce((a, b) => a + b, 0);
    if (floorSum <= budget) {
      const excessSum = Math.max(1, rawMinSum - floorSum);
      const excessScale = (budget - floorSum) / excessSum;
      for (let i = 0; i < intervals.length; i++) {
        intervals[i].minW = floors[i] + (intervals[i].minW - floors[i]) * excessScale;
      }
    } else {
      const scale = budget / floorSum;
      for (let i = 0; i < intervals.length; i++) {
        intervals[i].minW = floors[i] * scale;
      }
    }
  }

  for (const iv of intervals) {
    iv.w = ((iv.b - iv.a) / totalDur) * plotW;
  }

  for (let pass = 0; pass < 4; pass++) {
    let deficit = 0;
    let surplus = 0;
    for (const iv of intervals) {
      if (iv.w < iv.minW) {
        deficit += iv.minW - iv.w;
        iv.w = iv.minW;
      } else {
        surplus += iv.w - iv.minW;
      }
    }
    if (deficit <= 0.01 || surplus <= 0.01) break;
    const takeRatio = Math.min(1, deficit / surplus);
    for (const iv of intervals) {
      if (iv.w > iv.minW) {
        iv.w -= (iv.w - iv.minW) * takeRatio;
      }
    }
  }

  let xCursor = padX;
  for (const iv of intervals) {
    iv.x1 = xCursor;
    iv.x2 = xCursor + iv.w;
    xCursor = iv.x2;
  }

  const xFn = (m: number) => {
    if (m <= intervals[0].a) return padX;
    for (const iv of intervals) {
      if (m <= iv.b) {
        const frac = (m - iv.a) / Math.max(0.001, iv.b - iv.a);
        return Math.min(endCap, iv.x1 + frac * (iv.x2 - iv.x1));
      }
    }
    return endCap;
  };
  return { xFn, isTailWarped };
}

interface ElbowGeom {
  w: number;
  h: number;
  path: string;
  fbBtnMarginLeft: number;
  fbContentOffset: number;
  visibleFbCount: number;
  useCompactLabels: boolean;
}

function MiniCascadeTimeline({
  it,
  topFallback,
  splitIdx,
  showDelayShadows,
  fbExpanded,
  onToggleFb,
  fbDrawerId,
  fbTrainCat,
  fbTrainCats,
}: {
  it: ResilientItinerary;
  topFallback: TopFallback;
  splitIdx: number;
  showDelayShadows: boolean;
  fbExpanded: boolean;
  onToggleFb?: () => void;
  fbDrawerId?: string;
  fbTrainCat?: string;
  fbTrainCats?: readonly string[];
}) {
  const boxRef = useRef<HTMLDivElement>(null);
  const splitPillRef = useRef<HTMLSpanElement>(null);
  const rowARef = useRef<HTMLDivElement>(null);
  const fbRowRef = useRef<HTMLElement>(null);
  const fbContentRef = useRef<HTMLSpanElement>(null);
  const fbRightRef = useRef<HTMLSpanElement>(null);
  const fbMeasureRef = useRef<HTMLDivElement>(null);

  const legs = it.legs || [];
  const tns = it.transfer_nodes || [];
  const incLeg = legs[splitIdx];
  const missedLeg = legs[splitIdx + 1];
  const stayOnBoard = isStayOnBoardFallback(incLeg, topFallback);

  const effArr = itinEffArr(it);
  const planSchedArr = it.has_delayed_earlier_catch ? Math.round(effArr) : it.scheduled_arr_min;
  const fbSchedArr = topFallback.scheduled_final_arr_min ?? Math.round(topFallback.expected_final_arr_min);
  const slip = fbSchedArr - planSchedArr;
  const fbJointProb = topFallback.joint_prob;
  const jp = fbJointProb ?? topFallback.trigger_prob ?? 0;
  const okProb = it.transfers === 0 ? 1.0 : it.metrics?.prob_no_missed_transfer ?? null;
  const cumulProb = cumulativeFallbackProb(okProb, fbJointProb);
  const fbDominates =
    okProb != null && fbJointProb != null && Number.isFinite(fbJointProb) && fbJointProb > okProb;
  const isHotRisk =
    fbDominates || (jp >= 0.25 && slip >= 50) || hasUnabsorbedChronicTrain(it);

  const okPctTxt =
    it.transfers === 0 ? 'Direct' : okProb != null ? pct(okProb) : '—';
  const fbPctTxt = cumulProb != null ? pct(cumulProb) : '—';

  const fbEffDep = topFallback.next_eff_dep_min ?? topFallback.next_dep_min;
  const missedDep = topFallback.missed_dep_min ?? (missedLeg ? Math.round(legEffDep(missedLeg)) : null);
  const addedWaitMin =
    Number.isFinite(topFallback.wait_added_min) && Math.round(topFallback.wait_added_min) > 0
      ? Math.round(topFallback.wait_added_min)
      : missedDep != null
      ? Math.max(0, Math.round(fbEffDep - missedDep))
      : 0;
  const waitText = stayOnBoard
    ? 'stay'
    : addedWaitMin > 0
    ? formatFallbackWaitDelta(addedWaitMin)
    : '';

  const fbLegItems = useMemo(() => {
    const fallbackFirstCat = fbTrainCat || (stayOnBoard ? incLeg?.train_cat || '' : '');
    const fLegs = topFallback.fallback_legs || [];
    if (fLegs.length > 0) {
      const paired = fLegs
        .map((fl, idx) => {
          const cat = fbTrainCats?.[idx] || (idx === 0 ? fallbackFirstCat : '');
          const lbl = formatTrainLabel(fl.route_short, cat);
          return lbl ? { label: lbl, trainCat: cat } : null;
        })
        .filter((x): x is { label: string; trainCat: string } => x != null);
      if (paired.length > 0) return paired;
    }
    const lbl = formatTrainLabel(topFallback.next_route_short, fallbackFirstCat);
    return [{ label: lbl || 'Alt', trainCat: fallbackFirstCat }];
  }, [topFallback, fbTrainCat, fbTrainCats, stayOnBoard, incLeg?.train_cat]);

  const legOverruns = useMemo(
    () =>
      legs.map((lg) =>
        showDelayShadows && !lg.live_canceled ? legShadowOverrun(lg) : 0
      ),
    [legs, showDelayShadows]
  );
  const hasAnyOverrun = legOverruns.some((ov) => ov >= 4);

  const isInteractive = Boolean(onToggleFb);
  const legA11y = useMemo(() => {
    const chain = legs
      .map((lg) => {
        const lbl = formatTrainLabel(lg.route_short, lg.train_cat);
        const d = legEstArrDelay(lg);
        return d > 0 ? `${lbl} +${d}m` : lbl;
      })
      .join(', ');
    return `Plan A: ${chain}, ${okPctTxt} on plan.`;
  }, [legs, okPctTxt]);

  const fbA11y = useMemo(() => {
    const waitPart = waitText ? `${waitText} wait, ` : '';
    const chainPart = fbLegItems.map((x) => x.label).join(', ');
    const probPart =
      fbJointProb != null && cumulProb != null
        ? `, ${pct(fbJointProb)} chance, ${pct(cumulProb)} cumulative`
        : fbJointProb != null
        ? `, ${pct(fbJointProb)} chance`
        : topFallback.trigger_prob != null
        ? `, ${pct(topFallback.trigger_prob)} chance if reached`
        : '';
    const actPart = !isInteractive
      ? ''
      : fbExpanded
      ? ' Hide Plan B details.'
      : ' Show Plan B details.';
    return `Plan B fallback: ${waitPart}${chainPart}${probPart}, arrives ${fmtTime(fbSchedArr)}.${actPart}`;
  }, [fbJointProb, cumulProb, topFallback.trigger_prob, waitText, fbLegItems, fbSchedArr, fbExpanded, isInteractive]);

  const [geom, setGeom] = useState<ElbowGeom>({
    w: 0,
    h: 0,
    path: '',
    fbBtnMarginLeft: 0,
    fbContentOffset: 0,
    visibleFbCount: fbLegItems.length,
    useCompactLabels: legs.length >= 4,
  });

  const compactChain = legs.length >= 4;
  const useCompactLabels = compactChain || geom.useCompactLabels;
  const displayFbLegItems = useMemo(
    () =>
      useCompactLabels
        ? fbLegItems.map((item) => ({ ...item, label: item.label.replace(/\s+/g, '') }))
        : fbLegItems,
    [fbLegItems, useCompactLabels]
  );

  const splitHasOverrun = (legOverruns[splitIdx] ?? 0) >= 4;
  const legLabelKey = legs.map((lg) => `${lg.route_short}|${lg.train_cat || ''}|${lg.live_canceled ? 1 : 0}`).join(',');

  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!box) return;

    const recompute = () => {
      const boxRect = box.getBoundingClientRect();
      const splitEl = splitPillRef.current;
      const rowAEl = rowARef.current;
      const fbRowEl = fbRowRef.current;
      const fbContentEl = fbContentRef.current;
      const fbRightEl = fbRightRef.current;
      const measureEl = fbMeasureRef.current;
      if (!splitEl || !rowAEl || !fbRowEl || box.clientWidth <= 0) return;

      // Measure everything relative to .mc-box's padding box so .mc-elbow-svg (inset: 0) aligns pixel-for-pixel.
      const originLeft = boxRect.left + box.clientLeft;
      const originTop = boxRect.top + box.clientTop;
      const svgW = box.clientWidth;
      const svgH = box.clientHeight;

      const nextCompactLabels = legs.length >= 4 || (legs.length >= 3 && svgW < 310);

      const splitRect = splitEl.getBoundingClientRect();
      const rowARect = rowAEl.getBoundingClientRect();
      const fbRowRect = fbRowEl.getBoundingClientRect();
      const rightW = Math.ceil(fbRightEl ? fbRightEl.getBoundingClientRect().width : 40);

      const sidePad = 8;
      const pctGap = 8;
      const minElbowGap = 8;
      const minElbowW = 8;
      const maxElbowW = 12;
      const minElbowX = sidePad + 2;
      const chainRight = Math.max(
        minElbowX + minElbowW + minElbowGap + 24,
        svgW - sidePad - rightW - pctGap
      );
      const maxFbContentW = Math.max(24, chainRight - minElbowX - minElbowW - minElbowGap);

      // Measure natural widths of wait text + each fallback pill + "+N" badge to compact if tight
      let visibleCount = displayFbLegItems.length;
      let fbContentW = 0;
      if (measureEl) {
        const waitNode = measureEl.querySelector<HTMLElement>('[data-mc-m="wait"]');
        const waitW = waitNode ? Math.ceil(waitNode.getBoundingClientRect().width) + 4 : 0;
        const pillNodes = Array.from(measureEl.querySelectorAll<HTMLElement>('[data-mc-m="pill"]'));
        const pillWs = pillNodes.map((n) => Math.ceil(n.getBoundingClientRect().width));
        const dashW = 8; // Exact: .mc-fb-content has gap: 0 and .mc-fb-dash is 8px wide.
        const badgeGap = 4;
        const badgeEst = (hidden: number) => 16 + String(hidden).length * 6;

        visibleCount = 1;
        fbContentW = Math.min(
          maxFbContentW,
          waitW +
            (pillWs[0] ?? 24) +
            (displayFbLegItems.length > 1 ? badgeGap + badgeEst(displayFbLegItems.length - 1) : 0) +
            1
        );
        for (let cand = displayFbLegItems.length; cand >= 1; cand--) {
          let needed = waitW;
          for (let i = 0; i < cand; i++) needed += pillWs[i] ?? 24;
          needed += Math.max(0, cand - 1) * dashW;
          if (cand < displayFbLegItems.length) needed += badgeGap + badgeEst(displayFbLegItems.length - cand);
          needed += 1; // Guard against subpixel clipping inside overflow: hidden
          if (needed <= maxFbContentW) {
            visibleCount = cand;
            fbContentW = needed;
            break;
          }
        }
      }

      const splitLeft = splitRect.left - originLeft;
      const splitRight = splitRect.right - originLeft;
      const idealAnchorX = Math.max(splitLeft + 6, splitRight - 6);
      const availForElbow = chainRight - fbContentW - idealAnchorX - minElbowGap;
      const elbowW =
        availForElbow >= maxElbowW
          ? maxElbowW
          : availForElbow >= minElbowW
          ? availForElbow
          : minElbowW;
      const maxElbowX = Math.max(minElbowX, chainRight - elbowW - minElbowGap - fbContentW);
      const elbowX = Math.min(idealAnchorX, maxElbowX);
      const fbBtnLeftInBox = Math.max(sidePad, Math.floor(elbowX - 4));
      const fbBtnMarginLeft = Math.max(0, fbBtnLeftInBox - sidePad);
      const fbContentAbsX = Math.ceil(elbowX + elbowW + minElbowGap);
      const fbContentOffset = Math.max(0, fbContentAbsX - fbBtnLeftInBox);

      const eyStart = Math.max(0, splitRect.bottom - originTop + (splitHasOverrun ? 6 : 0));
      const row1Bottom = rowARect.bottom - originTop;
      const eyEnd = fbContentEl
        ? fbContentEl.getBoundingClientRect().top - originTop + fbContentEl.getBoundingClientRect().height / 2
        : fbRowRect.top - originTop + fbRowRect.height / 2;
      const targetX = fbContentAbsX - 4.5;

      let path = '';
      if (idealAnchorX > elbowX + 2) {
        const yMid = Math.max(
          eyStart + 2,
          Math.min(eyEnd - 4, row1Bottom + (hasAnyOverrun ? 7 : 3.5))
        );
        const r1 = Math.max(1, Math.min(3, (yMid - eyStart) * 0.5, (idealAnchorX - elbowX) * 0.5));
        const r2 = Math.max(1, Math.min(4, (eyEnd - yMid) * 0.5, (idealAnchorX - elbowX) * 0.5));
        const r3 = Math.max(1, Math.min(5, (eyEnd - yMid - r2) * 0.5, (targetX - elbowX) * 0.5));
        path =
          `M ${idealAnchorX.toFixed(1)} ${eyStart.toFixed(1)} ` +
          `L ${idealAnchorX.toFixed(1)} ${(yMid - r1).toFixed(1)} ` +
          `Q ${idealAnchorX.toFixed(1)} ${yMid.toFixed(1)} ${(idealAnchorX - r1).toFixed(1)} ${yMid.toFixed(1)} ` +
          `L ${(elbowX + r2).toFixed(1)} ${yMid.toFixed(1)} ` +
          `Q ${elbowX.toFixed(1)} ${yMid.toFixed(1)} ${elbowX.toFixed(1)} ${(yMid + r2).toFixed(1)} ` +
          `L ${elbowX.toFixed(1)} ${(eyEnd - r3).toFixed(1)} ` +
          `Q ${elbowX.toFixed(1)} ${eyEnd.toFixed(1)} ${(elbowX + r3).toFixed(1)} ${eyEnd.toFixed(1)} ` +
          `L ${targetX.toFixed(1)} ${eyEnd.toFixed(1)}`;
      } else {
        const r = Math.max(1, Math.min(5, (eyEnd - eyStart) * 0.5, (targetX - elbowX) * 0.5));
        path =
          `M ${elbowX.toFixed(1)} ${eyStart.toFixed(1)} ` +
          `L ${elbowX.toFixed(1)} ${(eyEnd - r).toFixed(1)} ` +
          `Q ${elbowX.toFixed(1)} ${eyEnd.toFixed(1)} ${(elbowX + r).toFixed(1)} ${eyEnd.toFixed(1)} ` +
          `L ${targetX.toFixed(1)} ${eyEnd.toFixed(1)}`;
      }

      setGeom((prev) =>
        prev.path === path &&
        prev.fbBtnMarginLeft === fbBtnMarginLeft &&
        prev.fbContentOffset === fbContentOffset &&
        prev.visibleFbCount === visibleCount &&
        prev.useCompactLabels === nextCompactLabels &&
        prev.w === svgW &&
        prev.h === svgH
          ? prev
          : {
              w: svgW,
              h: svgH,
              path,
              fbBtnMarginLeft,
              fbContentOffset,
              visibleFbCount: visibleCount,
              useCompactLabels: nextCompactLabels,
            }
      );
    };

    recompute();
    let cancelled = false;
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => recompute()) : null;
    if (ro) {
      ro.observe(box);
      if (rowARef.current) ro.observe(rowARef.current);
      if (splitPillRef.current) ro.observe(splitPillRef.current);
    }
    if (typeof document !== 'undefined' && 'fonts' in document) {
      document.fonts.ready.then(() => {
        if (!cancelled) recompute();
      });
    }
    return () => {
      cancelled = true;
      ro?.disconnect();
    };
  }, [displayFbLegItems, hasAnyOverrun, splitHasOverrun, splitIdx, legs.length, legLabelKey, okPctTxt, fbPctTxt, waitText, isInteractive]);

  const visibleFbItems = displayFbLegItems.slice(0, Math.max(1, geom.visibleFbCount));
  const hiddenFbCount = Math.max(0, displayFbLegItems.length - visibleFbItems.length);

  const fbInner = (
    <>
      <span
        ref={fbContentRef}
        className="mc-fb-content"
        style={{ marginLeft: `${geom.fbContentOffset.toFixed(1)}px` }}
      >
        {waitText && <span className="mc-wait">{waitText}</span>}
        {visibleFbItems.map((item, idx) => {
          const prod = classifyTransitProduct(item.label, item.trainCat);
          const clr = productColors(prod);
          return (
            <span key={`${item.label}-${idx}`} className="mc-fb-leg-seg">
              {idx > 0 && <span className="mc-fb-dash" aria-hidden="true" />}
              <span
                className={`mc-pill${compactChain ? ' is-compact' : ''}`}
                style={{ background: clr.bg, color: clr.fg }}
              >
                {item.label}
              </span>
            </span>
          );
        })}
        {hiddenFbCount > 0 && (
          <span className="mc-more-badge">+{hiddenFbCount}</span>
        )}
      </span>
      <span
        ref={fbRightRef}
        className={`mc-fb-right${isHotRisk ? ' is-hot' : ''}`}
      >
        <span className="mc-pct">{fbPctTxt}</span>
        {isInteractive &&
          (fbExpanded ? (
            <IconExpandLess size={14} className="mc-chev is-open" />
          ) : (
            <IconExpandMore size={14} className="mc-chev" />
          ))}
      </span>
    </>
  );

  return (
    <div className="overview-tl-wrap">
      <div
        ref={boxRef}
        className={`mc-box${hasAnyOverrun ? ' has-overrun' : ''}`}
        data-testid="mini-cascade"
      >
        {/* Offscreen natural-width ruler for fallback pill compaction */}
        <div ref={fbMeasureRef} className="mc-measure" aria-hidden="true">
          {waitText && (
            <span data-mc-m="wait" className="mc-wait">
              {waitText}
            </span>
          )}
          {displayFbLegItems.map((item, idx) => (
            <span
              key={`m-${idx}`}
              data-mc-m="pill"
              className={`mc-pill${compactChain ? ' is-compact' : ''}`}
            >
              {item.label}
            </span>
          ))}
        </div>

        {geom.path && geom.w > 0 && geom.h > 0 && (
          <svg
            className="mc-elbow-svg"
            viewBox={`0 0 ${geom.w.toFixed(1)} ${geom.h.toFixed(1)}`}
            aria-hidden="true"
          >
            <path
              d={geom.path}
              fill="none"
              stroke={isHotRisk ? 'var(--bad)' : 'var(--md-sys-color-outline)'}
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeDasharray="3 2"
              opacity={isHotRisk ? 0.85 : 1}
            />
          </svg>
        )}

        <div ref={rowARef} className="mc-row-a" aria-label={legA11y}>
          <div className="mc-chain">
            {legs.map((lg, i) => {
              const rawLabel = formatTrainLabel(lg.route_short, lg.train_cat);
              const label = useCompactLabels ? rawLabel.replace(/\s+/g, '') : rawLabel;
              const clr = productColors(classifyTransitProduct(rawLabel, lg.train_cat));
              const ov = legOverruns[i] ?? 0;
              const tn = tns[i];
              const risk = i < tns.length && tn ? transferRiskAssessment(it, tn, i) : null;
              const buf = tn ? tn.effective_buffer_min ?? tn.scheduled_buffer_min : 10;
              const dashWeight = Math.min(32, Math.max(6, buf));
              const isSplit = i === splitIdx;
              const isDashed = Boolean(lg.live_canceled || lg.is_delayed_earlier_catch);
              const dashBorderClr = lg.live_canceled ? 'var(--bad)' : 'var(--mid)';
              const ovW = Math.min(24, Math.max(6, Math.round(ov * 0.9)));
              return (
                <Fragment key={`leg-${lg.trip_id}-${i}`}>
                  <span
                    ref={isSplit ? splitPillRef : undefined}
                    className="mc-pill-wrap"
                  >
                    <span
                      className={`mc-pill${compactChain ? ' is-compact' : ''}${isDashed ? ' is-dashed' : ''}`}
                      style={{
                        background: clr.bg,
                        color: clr.fg,
                        opacity: lg.live_canceled ? 0.85 : 1,
                        borderColor: isDashed ? dashBorderClr : undefined,
                      }}
                    >
                      {label}
                    </span>
                    {ov >= 4 && (
                      <span
                        className={`mc-overrun${ov >= 12 ? ' is-bad' : ''}`}
                        style={{ width: `${ovW}px` }}
                        aria-hidden="true"
                      />
                    )}
                  </span>
                  {i < legs.length - 1 && (
                    <span
                      className={`mc-dash${
                        risk?.level === 'bad'
                          ? ' is-bad'
                          : risk?.level === 'mid'
                          ? ' is-mid'
                          : ''
                      }`}
                      style={{ flexGrow: dashWeight }}
                      aria-hidden="true"
                    />
                  )}
                </Fragment>
              );
            })}
          </div>
          <span className={`mc-pct mc-pct-a${isInteractive ? ' has-chev-pad' : ''}`}>
            {okPctTxt}
          </span>
        </div>

        {isInteractive ? (
          <button
            ref={(el) => {
              fbRowRef.current = el;
            }}
            type="button"
            className={`mc-fb-btn${fbExpanded ? ' is-open' : ''}`}
            style={{ marginLeft: `${geom.fbBtnMarginLeft.toFixed(1)}px` }}
            data-testid="itinerary-fb-toggle"
            aria-expanded={fbExpanded}
            aria-controls={fbExpanded ? fbDrawerId : undefined}
            aria-label={fbA11y}
            onClick={onToggleFb}
          >
            {fbInner}
          </button>
        ) : (
          <div
            ref={(el) => {
              fbRowRef.current = el;
            }}
            className="mc-fb-static"
            style={{ marginLeft: `${geom.fbBtnMarginLeft.toFixed(1)}px` }}
            aria-label={fbA11y}
          >
            {fbInner}
          </div>
        )}
      </div>
    </div>
  );
}

export function OverviewTimeline({
  it,
  xFn,
  showDelayShadows,
  vbW,
  endCap,
  compact: compactProp,
  fbExpanded = false,
  onToggleFb,
  fbDrawerId,
  fbTrainCat,
  fbTrainCats,
}: OverviewTimelineProps) {
  const isCanceled = isItineraryCanceled(it);
  const topFb = isCanceled ? null : topFallbackOf(it);
  const splitIdx = topFb ? resolveTopFallbackIndex(it, topFb) : -1;
  if (topFb && splitIdx >= 0 && (it.legs || []).length > 0) {
    return (
      <MiniCascadeTimeline
        it={it}
        topFallback={topFb}
        splitIdx={splitIdx}
        showDelayShadows={showDelayShadows}
        fbExpanded={fbExpanded}
        onToggleFb={onToggleFb}
        fbDrawerId={fbDrawerId}
        fbTrainCat={fbTrainCat}
        fbTrainCats={fbTrainCats}
      />
    );
  }

  const compact = compactProp ?? vbW <= 400;
  const compactMapper = compact ? buildCompactTimeMapper(it, showDelayShadows, 2, endCap, 0) : null;
  const activeXFn = compactMapper ? compactMapper.xFn : xFn;

  // Bold 26px DB product-colored SVG pills; keep all delay badges either inline OR above consistently per row
  const legGeom = (it.legs || []).map((lg, i) => {
    const x1 = activeXFn(legEffDep(lg));
    const x2 = activeXFn(legEffArr(lg));
    const rawW = x2 - x1;
    const nextStart = i < (it.legs || []).length - 1 ? activeXFn(legEffDep(it.legs[i + 1])) - (compact ? 1.5 : 2) : vbW;
    const maxAvail = i < (it.legs || []).length - 1 ? Math.max(8, nextStart - x1) : vbW - x1;
    const label = formatTrainLabel(lg.route_short, lg.train_cat);
    const compactRoute = label.replace(/\s+/g, '');
    const minLabelW = estTextWidth(compactRoute, 8.5) + 5;
    const drawW = compact
      ? Math.max(Math.min(20, maxAvail), Math.min(rawW, maxAvail))
      : Math.max(Math.min(minLabelW, maxAvail), Math.min(rawW, maxAvail));
    const live = legEstIndicator(lg);
    const dotW = live?.agreed ? (compact ? 8 : 9) : 0;
    const badgeBoxW = live ? Math.max(compact ? 24 : 26, live.text.length * (compact ? 5.9 : 6.2) + (compact ? 8 : 10)) : 0;
    const badgeW = badgeBoxW + dotW;
    const routeW = compact ? estTextWidth(label, 11.5) : label.length * 6.6;
    const canFitInline = Boolean(live && drawW >= routeW + badgeW + (compact ? 11 : 14));
    const idealAboveX = Math.max(2, Math.min(vbW - badgeW - 2, x1 + drawW / 2 - badgeW / 2));
    return {
      lg,
      label,
      x1,
      x2,
      drawW,
      live,
      dotW,
      badgeBoxW,
      badgeW,
      routeW,
      compactRoute,
      canFitInline,
      liveInline: false,
      liveAbove: false,
      aboveBadgeX: idealAboveX,
    };
  });
  const anyBadgeNeedsAbove = legGeom.some((g) => Boolean(g.live) && !g.canFitInline);
  for (const g of legGeom) {
    g.liveInline = Boolean(g.live && !anyBadgeNeedsAbove);
    g.liveAbove = Boolean(g.live && anyBadgeNeedsAbove);
  }

  // Pairwise horizontal de-overlap for ALL above-bar elements (liveAbove badges + tiny unbadged route labels)
  const aboveItems: { idx: number; left: number; w: number; setLeft: (v: number) => void }[] = [];
  legGeom.forEach((g, idx) => {
    if (g.liveAbove) {
      aboveItems.push({
        idx,
        left: g.aboveBadgeX,
        w: g.badgeW,
        setLeft: (v) => {
          g.aboveBadgeX = v;
        },
      });
    } else {
      const fitsLarge = compact ? g.drawW >= g.routeW + 7 : g.drawW >= g.routeW + 8;
      const fitsSmall =
        !fitsLarge &&
        (compact ? g.drawW >= estTextWidth(g.label, 10) + 5 : g.drawW >= g.label.length * 5.2 + 4);
      const fitsTiny = !fitsLarge && !fitsSmall && g.drawW >= estTextWidth(g.compactRoute, 8.5) + 3;
      if (!fitsLarge && !fitsSmall && !fitsTiny) {
        const tw = estTextWidth(g.compactRoute, 9.5) + 4;
        const left = Math.max(2, Math.min(vbW - tw - 2, g.x1 + g.drawW / 2 - tw / 2));
        aboveItems.push({
          idx,
          left,
          w: tw,
          setLeft: () => {
            /* stored below in tinyAboveX map */
          },
        });
      }
    }
  });
  const tinyAboveX = new Map<number, number>();
  const badgeGap = 3;
  for (let k = 1; k < aboveItems.length; k++) {
    const prev = aboveItems[k - 1];
    const cur = aboveItems[k];
    const minLeft = prev.left + prev.w + badgeGap;
    if (cur.left < minLeft) {
      cur.left = minLeft;
      cur.setLeft(cur.left);
    }
  }
  if (aboveItems.length > 0) {
    const last = aboveItems[aboveItems.length - 1];
    const overflow = last.left + last.w - (vbW - 2);
    if (overflow > 0) {
      last.left = Math.max(2, last.left - overflow);
      last.setLeft(last.left);
      for (let k = aboveItems.length - 2; k >= 0; k--) {
        const cur = aboveItems[k];
        const nxt = aboveItems[k + 1];
        const maxLeft = nxt.left - cur.w - badgeGap;
        if (cur.left > maxLeft) {
          cur.left = Math.max(2, maxLeft);
          cur.setLeft(cur.left);
        }
      }
    }
    for (const item of aboveItems) {
      if (!legGeom[item.idx].liveAbove) {
        tinyAboveX.set(item.idx, item.left + item.w / 2);
      }
    }
  }

  let lane0End = -Infinity;
  let lane1End = -Infinity;
  const overrunMeta = legGeom.map(({ lg, x1, x2, drawW, live }) => {
    const overrun = showDelayShadows && !live?.isCanceled ? legShadowOverrun(lg) : 0;
    if (overrun < 2) return { overrun: 0, sx2: 0, barW: 0, lane: 0 };
    const pillEnd = x1 + drawW;
    const rawSx2 = activeXFn(legEffArr(lg) + overrun);
    const sx2 = Math.min(endCap, compact ? pillEnd + Math.max(0, rawSx2 - x2) : rawSx2);
    const barW = Math.max(compact ? 4 : 3, sx2 - pillEnd);
    const barEnd = pillEnd + barW;
    let lane = 0;
    if (compact) {
      if (pillEnd >= lane0End + 1.5) {
        lane = 0;
        lane0End = barEnd;
      } else if (pillEnd >= lane1End + 1.5) {
        lane = 1;
        lane1End = barEnd;
      } else if (lane0End <= lane1End) {
        lane = 0;
        lane0End = barEnd;
      } else {
        lane = 1;
        lane1End = barEnd;
      }
    }
    return { overrun, sx2, barW, lane };
  });

  const anyTinyLabelAbove = legGeom.some((g) => {
    const fitsLarge = compact ? g.drawW >= g.routeW + 7 : g.drawW >= g.routeW + 8;
    const fitsSmall = !fitsLarge && (compact ? g.drawW >= estTextWidth(g.label, 10) + 5 : g.drawW >= g.label.length * 5.2 + 4);
    const fitsTiny = !fitsLarge && !fitsSmall && g.drawW >= estTextWidth(g.compactRoute, 8.5) + 3;
    return !fitsLarge && !fitsSmall && !fitsTiny && !g.liveAbove;
  });
  const anyAboveBadge = legGeom.some((g) => g.liveAbove) || anyTinyLabelAbove;
  const hasAnyOverrun = overrunMeta.some((o) => o.overrun >= 2);
  const hasSecondOverrunLane = overrunMeta.some((o) => o.overrun >= 2 && o.lane === 1);
  const barY = anyAboveBadge ? 18 : compact ? 3 : 4;
  const barH = 26;
  const svgH = barY + barH + (compact ? (hasSecondOverrunLane ? 13.5 : hasAnyOverrun ? 9 : 4) : 8);

  return (
    <div className="overview-tl-wrap">
      <svg className="overview-svg" viewBox={`0 0 ${vbW} ${svgH}`} aria-hidden="true">
        {(it.transfer_nodes || []).map((tn, i) => {
          if (!legGeom[i] || !legGeom[i + 1] || !it.legs?.[i] || !it.legs?.[i + 1]) return null;
          const a = compact ? legGeom[i].x1 + legGeom[i].drawW : activeXFn(legEffArr(it.legs[i]));
          const b = compact ? legGeom[i + 1].x1 : activeXFn(legEffDep(it.legs[i + 1]));
          if (compact && b - a < 1) return null;
          const risk = transferRiskAssessment(it, tn, i);
          const clr = risk.level === 'bad' ? 'var(--bad)' : risk.level === 'mid' ? 'var(--mid)' : 'var(--muted)';
          const w = risk.level === 'bad' ? 2.4 : 1.6;
          return (
            <line
              key={`br-${i}`}
              className="overview-tr-connector"
              x1={a.toFixed(1)}
              y1={barY + barH / 2}
              x2={b.toFixed(1)}
              y2={barY + barH / 2}
              stroke={clr}
              strokeWidth={w}
              strokeDasharray="3 2"
            />
          );
        })}

        {legGeom.map(({ lg, label, x1, drawW, live, dotW, badgeBoxW, badgeW, routeW, compactRoute, liveInline, liveAbove, aboveBadgeX }, i) => {
          const clr = productColors(classifyTransitProduct(label, lg.train_cat));
          const { overrun, barW, lane } = overrunMeta[i];
          const shClr = overrun >= 12 ? 'var(--bad)' : 'var(--mid)';
          const fitsLarge = compact
            ? drawW >= routeW + 7
            : drawW >= routeW + 8;
          const fitsSmall = !fitsLarge && (compact
            ? drawW >= estTextWidth(label, 10) + 5
            : drawW >= label.length * 5.2 + 4);
          const fitsTiny = !fitsLarge && !fitsSmall && drawW >= estTextWidth(compactRoute, 8.5) + 3;
          const fitsMicro =
            !fitsLarge && !fitsSmall && !fitsTiny && liveAbove && drawW >= estTextWidth(compactRoute, 7.5) + 1;
          const badgeFill = live?.severe
            ? 'var(--md-sys-color-bad-container)'
            : live?.agreed
            ? 'var(--md-sys-color-good-container)'
            : 'var(--md-sys-color-warn-container)';
          const badgeFg = live?.severe
            ? 'var(--md-sys-color-on-bad-container)'
            : live?.agreed
            ? 'var(--md-sys-color-on-good-container)'
            : 'var(--md-sys-color-on-warn-container)';

          // Inline layout: center [route_short  badge] inside the pill
          const inlineGap = compact ? 4 : 5;
          const inlineTotalW = routeW + inlineGap + badgeW;
          const inlineStartX = x1 + (drawW - inlineTotalW) / 2;
          const inlineRouteX = inlineStartX + routeW / 2;
          const inlineBadgeX = inlineStartX + routeW + inlineGap;
          const legCenterX = x1 + drawW / 2;
          const badgeCenterX = aboveBadgeX + badgeW / 2;
          const showLeader = liveAbove && Math.abs(badgeCenterX - legCenterX) >= 6;
          const pillEnd = x1 + drawW;

          return (
            <g key={`lg-${i}`}>
              <title>{label}</title>
              <rect
                className="overview-leg-pill"
                x={x1.toFixed(1)}
                y={barY}
                width={drawW.toFixed(1)}
                height={barH}
                rx="7"
                fill={clr.bg}
                fillOpacity={live?.isCanceled ? 0.85 : 1}
                stroke={live?.isCanceled ? 'var(--bad)' : lg.is_delayed_earlier_catch ? 'var(--mid)' : 'none'}
                strokeWidth={live?.isCanceled || lg.is_delayed_earlier_catch ? 1.6 : 0}
                strokeDasharray={live?.isCanceled || lg.is_delayed_earlier_catch ? '3 2' : undefined}
              />

              {liveInline && live ? (
                <>
                  <text
                    x={inlineRouteX.toFixed(1)}
                    y={(barY + 17.5).toFixed(1)}
                    textAnchor="middle"
                    fontSize={compact ? '11.5' : '12'}
                    fontWeight="700"
                    fill={clr.fg}
                    textDecoration={live.isCanceled ? 'line-through' : undefined}
                  >
                    {label}
                  </text>
                  {live.agreed && (
                    <circle
                      cx={(inlineBadgeX + 3.5).toFixed(1)}
                      cy={(barY + 13).toFixed(1)}
                      r="3.2"
                      fill="#22c55e"
                      stroke="#072711"
                      strokeWidth="1"
                    />
                  )}
                  <rect
                    x={(inlineBadgeX + dotW).toFixed(1)}
                    y={(barY + 5).toFixed(1)}
                    width={badgeBoxW.toFixed(1)}
                    height="16"
                    rx="4"
                    fill={badgeFill}
                  />
                  <text
                    x={(inlineBadgeX + dotW + badgeBoxW / 2).toFixed(1)}
                    y={(barY + 16.5).toFixed(1)}
                    textAnchor="middle"
                    fontSize={compact ? '10' : '10.5'}
                    fontWeight="700"
                    fill={badgeFg}
                  >
                    {live.text}
                  </text>
                </>
              ) : (
                <>
                  {(fitsLarge || fitsSmall || fitsTiny || fitsMicro) ? (
                    <text
                      x={(x1 + drawW / 2).toFixed(1)}
                      y={(barY + (fitsLarge ? 17.5 : fitsSmall ? 17 : fitsTiny ? 16 : 15.5)).toFixed(1)}
                      textAnchor="middle"
                      fontSize={
                        fitsLarge
                          ? compact
                            ? '11.5'
                            : '12'
                          : fitsSmall
                          ? compact
                            ? '10'
                            : '10.5'
                          : fitsTiny
                          ? '8.5'
                          : '7.5'
                      }
                      fontWeight="700"
                      fill={clr.fg}
                      textDecoration={live?.isCanceled ? 'line-through' : undefined}
                    >
                      {fitsTiny || fitsMicro ? compactRoute : label}
                    </text>
                  ) : !liveAbove ? (
                    <text
                      x={(tinyAboveX.get(i) ?? Math.max(12, Math.min(vbW - 12, x1 + drawW / 2))).toFixed(1)}
                      y="12"
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="600"
                      fill="var(--muted)"
                    >
                      {compactRoute}
                    </text>
                  ) : null}
                  {liveAbove && live && (
                    <g>
                      {showLeader && (
                        <line
                          x1={legCenterX.toFixed(1)}
                          y1={barY}
                          x2={Math.max(aboveBadgeX + dotW + 4, Math.min(aboveBadgeX + badgeW - 4, legCenterX)).toFixed(1)}
                          y2="16"
                          stroke={badgeFill}
                          strokeWidth="1.4"
                        />
                      )}
                      {live.agreed && (
                        <circle
                          cx={(aboveBadgeX + 3).toFixed(1)}
                          cy="8.5"
                          r="3"
                          fill="var(--good)"
                        />
                      )}
                      <rect
                        x={(aboveBadgeX + dotW).toFixed(1)}
                        y="1"
                        width={badgeBoxW.toFixed(1)}
                        height="15"
                        rx="4"
                        fill={badgeFill}
                      />
                      <text
                        x={(aboveBadgeX + dotW + badgeBoxW / 2).toFixed(1)}
                        y="12"
                        textAnchor="middle"
                        fontSize="10"
                        fontWeight="700"
                        fill={badgeFg}
                      >
                        {live.text}
                      </text>
                    </g>
                  )}
                </>
              )}

              {overrun >= 2 && (
                <rect
                  className="overview-overrun-bar"
                  x={pillEnd.toFixed(1)}
                  y={(barY + barH + (compact ? 2.4 + lane * 4.5 : 2)).toFixed(1)}
                  width={barW.toFixed(1)}
                  height={compact ? '3.2' : '3'}
                  rx={compact ? '1.6' : '1.5'}
                  fill={shClr}
                  fillOpacity={overrun >= 12 ? 0.92 : 0.7}
                />
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
