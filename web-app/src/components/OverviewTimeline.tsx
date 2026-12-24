import type { LegInfo, ResilientItinerary } from '../types';
import {
  classifyTransitProduct,
  formatOverviewFallbackLabel,
  formatTrainLabel,
  hasUnabsorbedChronicTrain,
  isStayOnBoardFallback,
  itinEffArr,
  itinEffDep,
  legDbAgrees,
  legEffArr,
  legEffDep,
  legEstArrDelay,
  legShadowOverrun,
  productColors,
  topFallbackOf,
  transferRiskAssessment,
} from '../utils';

interface OverviewTimelineProps {
  it: ResilientItinerary;
  xFn: (m: number) => number;
  showDelayShadows: boolean;
  vbW: number;
  endCap: number;
  compact?: boolean;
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

export function OverviewTimeline({
  it,
  xFn,
  showDelayShadows,
  vbW,
  endCap,
  compact: compactProp,
}: OverviewTimelineProps) {
  const compact = compactProp ?? vbW <= 400;
  const effDep = itinEffDep(it);
  const effArr = itinEffArr(it);
  const fb = it.is_canceled ? null : topFallbackOf(it);
  const fbStayOnBoard = fb ? isStayOnBoardFallback({ trip_id: fb.incTripId ?? '' }, fb) : false;
  const whEnd = fb ? Math.round(fb.expected_final_arr_min) : 0;
  const compactMapper = compact ? buildCompactTimeMapper(it, showDelayShadows, 2, endCap, whEnd) : null;
  const activeXFn = compactMapper ? compactMapper.xFn : xFn;
  const slip = fb ? whEnd - effArr : 0;
  const jp = fb ? fb.joint_prob ?? fb.trigger_prob ?? 0 : 0;
  const isHotRisk = (jp >= 0.25 && slip >= 50) || hasUnabsorbedChronicTrain(it);
  const whClr = isHotRisk ? 'var(--bad)' : 'var(--muted)';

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

  const fbLegIdx = fb
    ? it.legs.findIndex((lg, i) => i < (it.transfer_nodes?.length || 0) && legEffArr(lg) === fb.splitArr)
    : -1;
  const sx = fb
    ? compact && fbLegIdx >= 0
      ? Math.min(endCap, Math.max(activeXFn(fb.splitArr), legGeom[fbLegIdx].x1 + legGeom[fbLegIdx].drawW))
      : activeXFn(fb.splitArr)
    : 0;
  const rawEx = fb ? activeXFn(whEnd) : 0;
  const maxDesktopWhiskerX = !compact ? Math.min(endCap, Math.max(activeXFn(effArr) + 56, sx + 90)) : endCap;
  const isWhiskerWarped = Boolean(
    fb && ((compactMapper && compactMapper.isTailWarped) || (!compact && rawEx > maxDesktopWhiskerX + 4))
  );
  const ex = fb
    ? compact
      ? Math.min(endCap, Math.max(sx + 6, rawEx))
      : Math.min(maxDesktopWhiskerX, Math.max(sx + 10, rawEx))
    : 0;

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
  const whiskerY = barY + barH + (compact ? (hasSecondOverrunLane ? 19.5 : 15) : 16);
  const svgH = fb
    ? whiskerY + (compact ? 6 : 10)
    : barY + barH + (compact ? (hasSecondOverrunLane ? 13.5 : hasAnyOverrun ? 9 : 4) : 8);
  const desktopLabel = !compact && fb
    ? formatOverviewFallbackLabel(it, effArr, effDep, fb, jp, false, fbStayOnBoard)
    : '';
  const desktopEstW = desktopLabel.length * 6.0;
  const fitsDesktopRight = Boolean(!compact && desktopLabel && ex + 6 + desktopEstW < vbW - 4);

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

        {fb ? (
          <g className="overview-fb-branch">
            <path
              d={`M ${sx.toFixed(1)} ${barY + barH} L ${sx.toFixed(1)} ${whiskerY} L ${ex.toFixed(1)} ${whiskerY}`}
              fill="none"
              stroke={whClr}
              strokeWidth="1.5"
              strokeDasharray="3 2"
            />
            {isWhiskerWarped && ex - sx >= 28 && (
              <g aria-hidden="true">
                <rect
                  x={((sx + ex) / 2 - 7).toFixed(1)}
                  y={whiskerY - 5}
                  width="14"
                  height="10"
                  rx="2"
                  fill="var(--surface)"
                />
                <text
                  x={((sx + ex) / 2).toFixed(1)}
                  y={whiskerY + 3.5}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="700"
                  fill={whClr}
                >
                  //
                </text>
              </g>
            )}
            <circle cx={ex.toFixed(1)} cy={whiskerY} r="3" fill={whClr} />
            {fitsDesktopRight && (
              <text x={(ex + 6).toFixed(1)} y={whiskerY + 4} fontSize="11.5" fill={whClr}>
                {desktopLabel}
              </text>
            )}
          </g>
        ) : null}
      </svg>

      {fb && (compact || !fitsDesktopRight) && (
        <div className="overview-fb-note" style={{ color: whClr }}>
          {formatOverviewFallbackLabel(it, effArr, effDep, fb, jp, true, fbStayOnBoard)}
        </div>
      )}
    </div>
  );
}
