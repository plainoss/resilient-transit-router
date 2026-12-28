import { Fragment, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { IconChevronRight } from './Icons';
import type { LegInfo, ResilientItinerary } from '../types';
import {
  buildMiniCascadeBranches,
  classifyTransitProduct,
  computeMiniCascadeRowLayout,
  fmtDur,
  fmtScenarioProb,
  fmtTime,
  formatTrainLabel,
  isItineraryCanceled,
  itinEffArr,
  itinEffDep,
  legDbAgrees,
  legEffArr,
  legEffDep,
  legEstArrDelay,
  legShadowOverrun,
  miniCascadeGapWidth,
  pct,
  productColors,
  shortHubName,
  shouldShowMiniCascadeGapLabel,
  topFallbackOf,
  transferRiskAssessment,
} from '../utils';
import type { MiniCascadeBranch, MiniCascadeModel } from '../utils';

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
  miniCascade?: MiniCascadeModel | null;
  onOpenBranch?: (depId: string) => void;
  bestTradeoffId?: string | null;
  bestInWinId?: string | null;
  isPast?: boolean;
  loading?: boolean;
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

interface MultiElbowGeom {
  w: number;
  h: number;
  paths: string[];
  fbBtnMarginLeft: number;
  fbContentOffset: number;
  visibleCounts: number[];
  useCompactLabels: boolean;
  hideMarg: boolean;
  legWidths: number[];
  gapWidths: number[];
  gapLabelLefts: Array<number | null>;
  gapTopPad: number;
}

function buildStaticFallbackSubline(
  primary: ResilientItinerary,
  branch: MiniCascadeBranch
): string {
  const fb = branch.fallbackOption;
  if (!fb) return '';
  const effDep = itinEffDep(primary);
  const durText = fmtDur(Math.max(1, Math.round(branch.arrMin - effDep)));
  const fbExpArr = Math.round(fb.expected_final_arr_min);
  const showExp = Math.abs(fbExpArr - branch.arrMin) >= 2;
  const splitTn = primary.transfer_nodes?.[branch.splitIdx];
  let hubNote = '';
  if (splitTn) {
    const hub = shortHubName(splitTn.station_name);
    if (branch.stayOnBoard) {
      hubNote = `stay at ${hub}`;
    } else {
      const walk = fb.walk_min ?? splitTn.min_transfer_min;
      hubNote = walk > 0 ? `${hub} ${walk}m walk` : hub;
    }
  }
  const parts = [durText];
  if (showExp) parts.push(`exp ~${fmtTime(fbExpArr)}`);
  if (hubNote) parts.push(hubNote);
  return parts.join(' · ');
}

function MiniCascadeTimeline({
  it,
  model,
  showDelayShadows,
  fbExpanded,
  fbDrawerId,
  onOpenBranch,
  isPast = false,
  loading = false,
}: {
  it: ResilientItinerary;
  model: MiniCascadeModel;
  showDelayShadows: boolean;
  fbExpanded: boolean;
  fbDrawerId?: string;
  onOpenBranch?: (depId: string) => void;
  isPast?: boolean;
  loading?: boolean;
}) {
  const boxRef = useRef<HTMLDivElement>(null);
  const chainRef = useRef<HTMLDivElement>(null);
  const splitPillRef = useRef<HTMLSpanElement>(null);
  const rowARef = useRef<HTMLDivElement>(null);
  const branchRowRefs = useRef<Array<HTMLElement | null>>([]);
  const branchContentRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const branchRightRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const fbMeasureRef = useRef<HTMLDivElement>(null);

  const legs = it.legs || [];
  const tns = it.transfer_nodes || [];
  const okProb = model.okProb;
  const trunkSplitIdx = model.trunkSplitIdx;
  const okPctTxt =
    it.transfers === 0 ? 'Direct' : okProb != null ? pct(okProb) : '—';

  const displayBranches = useMemo(
    () =>
      fbExpanded
        ? model.branches
        : [model.branches[Math.min(Math.max(0, model.collapsedBranchIndex), model.branches.length - 1)]],
    [model, fbExpanded]
  );
  const showPlusBadge = !fbExpanded && model.extraBranchCount > 0;
  const hasAnyBranchChevron =
    fbExpanded && displayBranches.some((b) => b.openDepId != null && Boolean(onOpenBranch));

  const legOverruns = useMemo(
    () =>
      legs.map((lg) =>
        showDelayShadows && !lg.live_canceled ? legShadowOverrun(lg) : 0
      ),
    [legs, showDelayShadows]
  );
  const hasAnyOverrun = legOverruns.some((ov) => ov >= 4);
  const legIndicators = useMemo(() => legs.map((lg) => legEstIndicator(lg)), [legs]);
  const hasAnyDelayBadge = legIndicators.some(Boolean);

  const legDurations = useMemo(
    () => legs.map((lg) => Math.max(1, legEffArr(lg) - legEffDep(lg))),
    [legs]
  );
  const gapMetas = useMemo(
    () =>
      legs.slice(0, Math.max(0, legs.length - 1)).map((_, i) => {
        const tn = tns[i];
        const buf = tn ? tn.effective_buffer_min ?? tn.scheduled_buffer_min : null;
        const showLabel = buf != null && shouldShowMiniCascadeGapLabel(buf);
        const label = showLabel
          ? tn?.is_delayed_earlier_catch
            ? `~${buf}m`
            : `${buf}m`
          : '';
        const risk = tn ? transferRiskAssessment(it, tn, i) : null;
        return {
          buf: buf ?? 10,
          showLabel,
          label,
          level: risk?.level === 'bad' ? 'bad' : risk?.level === 'mid' ? 'mid' : 'ok',
        };
      }),
    [it, legs, tns]
  );
  const hasAnyGapLabel = gapMetas.some((g) => g.showLabel);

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

  const [geom, setGeom] = useState<MultiElbowGeom>({
    w: 0,
    h: 0,
    paths: [],
    fbBtnMarginLeft: 0,
    fbContentOffset: 0,
    visibleCounts: displayBranches.map((b) => b.legItems.length),
    useCompactLabels: legs.length >= 4,
    hideMarg: false,
    legWidths: [],
    gapWidths: [],
    gapLabelLefts: [],
    gapTopPad: 16,
  });

  const compactChain = legs.length >= 4;
  const useCompactLabels = compactChain || geom.useCompactLabels;
  const displayItemsPerBranch = useMemo(
    () =>
      displayBranches.map((b) => {
        const prefix = useCompactLabels
          ? b.sharedPrefixLegs.map((item) => ({ ...item, label: item.label.replace(/\s+/g, '') }))
          : b.sharedPrefixLegs;
        const legs = useCompactLabels
          ? b.legItems.map((item) => ({ ...item, label: item.label.replace(/\s+/g, '') }))
          : b.legItems;
        return { prefix, legs };
      }),
    [displayBranches, useCompactLabels]
  );

  const legDurKey = legDurations.map((d) => Math.round(d)).join(',');
  const gapBufKey = gapMetas.map((g) => `${g.buf}:${g.showLabel ? g.label : ''}`).join(',');
  const legWidthsKey = geom.legWidths.join(',');
  const gapWidthsKey = geom.gapWidths.join(',');

  const splitHasOverrun = trunkSplitIdx >= 0 && (legOverruns[trunkSplitIdx] ?? 0) >= 4;
  const legLabelKey = legs
    .map((lg) => `${lg.route_short}|${lg.train_cat || ''}|${lg.live_canceled ? 1 : 0}`)
    .join(',');
  const branchKey = displayBranches
    .map(
      (b) =>
        `${b.key}:${b.arrMin}:${b.cumProb ?? ''}:${b.jointProb ?? ''}:${b.isCanceled ? 1 : 0}:${
          b.isDifferentFirstTrain ? 1 : 0
        }:${b.waitText}:${b.sharedPrefixLegs.map((x) => x.label).join(',')}:${b.legItems
          .map((x) => x.label)
          .join(',')}`
    )
    .join('|');

  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!box) return;

    const recompute = () => {
      const boxRect = box.getBoundingClientRect();
      const splitEl = splitPillRef.current;
      const rowAEl = rowARef.current;
      const measureEl = fbMeasureRef.current;
      if (!splitEl || !rowAEl || box.clientWidth <= 0) return;

      const originLeft = boxRect.left + box.clientLeft;
      const originTop = boxRect.top + box.clientTop;
      const svgW = box.clientWidth;
      const svgH = box.clientHeight;

      const nextCompactLabels = legs.length >= 4 || (legs.length >= 3 && svgW < 310);
      const nextHideMarg = fbExpanded && svgW < 280;

      // Measure Plan A natural pill widths & compute Option C ("Ride-scaled + capped gaps") widths.
      const chainEl = chainRef.current;
      const chainW = chainEl ? Math.floor(chainEl.clientWidth) : 0;
      let nextLegWidths: number[] = [];
      let nextGapWidths: number[] = [];
      let nextGapLabelLefts: Array<number | null> = [];
      let nextGapTopPad = 16;
      if (chainW > 0 && legs.length > 0) {
        const aPillNodes = measureEl
          ? Array.from(measureEl.querySelectorAll<HTMLElement>('[data-mc-m="a-pill"]'))
          : [];
        const legMinWidths = legs.map((lg, i) => {
          const measured = aPillNodes[i] ? Math.ceil(aPillNodes[i].getBoundingClientRect().width) : 0;
          if (measured > 0) return measured;
          const rawLabel = formatTrainLabel(lg.route_short, lg.train_cat);
          const lbl = nextCompactLabels ? rawLabel.replace(/\s+/g, '') : rawLabel;
          return Math.ceil(estTextWidth(lbl, compactChain ? 9.5 : 11.5) + (compactChain ? 11 : 16));
        });
        const allocated = computeMiniCascadeRowLayout({
          chainWidth: chainW,
          legDurations,
          legMinWidths,
          gapBuffers: gapMetas.map((g) => g.buf),
        });
        nextLegWidths = allocated.legWidths;
        nextGapWidths = allocated.gapWidths;

        // Compute centered, clamped, non-overlapping positions for visible gap labels (buf <= 10 || buf >= 30).
        nextGapLabelLefts = gapMetas.map(() => null);
        if (hasAnyGapLabel && nextGapWidths.length > 0) {
          const gapLabelNodes = measureEl
            ? Array.from(measureEl.querySelectorAll<HTMLElement>('[data-mc-m="gap-lbl"]'))
            : [];
          const items: Array<{ i: number; left: number; w: number }> = [];
          let maxGapLblH = 0;
          let xCur = 0;
          for (let i = 0; i < nextGapWidths.length; i++) {
            xCur += nextLegWidths[i] ?? 0;
            const gw = nextGapWidths[i];
            const gm = gapMetas[i];
            if (gm.showLabel) {
              const node = gapLabelNodes[i];
              const rect = node ? node.getBoundingClientRect() : null;
              const measuredW = rect ? Math.ceil(rect.width) : 0;
              if (rect && rect.height > maxGapLblH) maxGapLblH = rect.height;
              const lw = measuredW > 0 ? measuredW : Math.ceil(estTextWidth(gm.label, 9) + 2);
              const center = xCur + gw / 2;
              const left = Math.max(0, Math.min(Math.max(0, chainW - lw), center - lw / 2));
              items.push({ i, left, w: lw });
            }
            xCur += gw;
          }
          if (maxGapLblH > 0) {
            // 1.5px offset above .mc-chain + 4px breathing room below top border
            nextGapTopPad = Math.max(16, Math.ceil(maxGapLblH + 5.5));
          }
          const lblGap = 3;
          for (let k = 1; k < items.length; k++) {
            const minLeft = items[k - 1].left + items[k - 1].w + lblGap;
            if (items[k].left < minLeft) items[k].left = minLeft;
          }
          if (items.length > 0) {
            const last = items[items.length - 1];
            const overflow = last.left + last.w - chainW;
            if (overflow > 0) {
              last.left = Math.max(0, last.left - overflow);
              for (let k = items.length - 2; k >= 0; k--) {
                const maxLeft = items[k + 1].left - items[k].w - lblGap;
                if (items[k].left > maxLeft) items[k].left = Math.max(0, maxLeft);
              }
            }
          }
          for (const item of items) {
            nextGapLabelLefts[item.i] = Math.round(item.left * 10) / 10;
          }
        }
      }

      const splitRect = splitEl.getBoundingClientRect();
      const rowARect = rowAEl.getBoundingClientRect();

      let maxRightW = 40;
      for (let i = 0; i < displayBranches.length; i++) {
        const rEl = branchRightRefs.current[i];
        if (rEl) {
          maxRightW = Math.max(maxRightW, Math.ceil(rEl.getBoundingClientRect().width));
        }
      }

      const sidePad = 8;
      const pctGap = 8;
      const minElbowGap = 8;
      const minElbowW = 8;
      const maxElbowW = 12;
      const minElbowX = sidePad + 2;
      const chainRight = Math.max(
        minElbowX + minElbowW + minElbowGap + 24,
        svgW - sidePad - maxRightW - pctGap
      );
      const hasAnyTrunkBranch = displayBranches.some((b) => !b.isDifferentFirstTrain && b.splitIdx >= 0);
      const maxFbContentW = hasAnyTrunkBranch
        ? Math.max(24, chainRight - minElbowX - minElbowW - minElbowGap)
        : Math.max(24, chainRight - sidePad);

      const visibleCounts: number[] = [];
      let maxFbContentWNeeded = 0;
      const dashW = 8;
      const badgeGap = 4;
      const arrGap = 5;
      const badgeEst = (hidden: number) => 16 + String(hidden).length * 6;

      for (let bi = 0; bi < displayItemsPerBranch.length; bi++) {
        const { prefix, legs: items } = displayItemsPerBranch[bi];
        const b = displayBranches[bi];
        const isDiffFirst = b.isDifferentFirstTrain || b.splitIdx < 0;
        let vis = items.length;
        let neededW = 36;
        if (measureEl) {
          const bMeasure = measureEl.querySelector<HTMLElement>(`[data-mc-b="${bi}"]`);
          if (bMeasure) {
            const altNode = bMeasure.querySelector<HTMLElement>('[data-mc-m="alt"]');
            const waitNode = bMeasure.querySelector<HTMLElement>('[data-mc-m="wait"]');
            const arrNode = bMeasure.querySelector<HTMLElement>('[data-mc-m="arr"]');
            const altW = altNode ? Math.ceil(altNode.getBoundingClientRect().width) + 4 : 0;
            const waitW = waitNode ? Math.ceil(waitNode.getBoundingClientRect().width) + 4 : 0;
            const arrW = arrNode ? Math.ceil(arrNode.getBoundingClientRect().width) + arrGap : 0;
            const prefixNodes = Array.from(bMeasure.querySelectorAll<HTMLElement>('[data-mc-m="prefix-pill"]'));
            const prefixWs = prefixNodes.map((n) => Math.ceil(n.getBoundingClientRect().width));
            const prefixTotalW =
              prefixWs.reduce((acc, w) => acc + w, 0) +
              (prefixWs.length > 0 ? Math.max(0, prefixWs.length - 1) * dashW + (waitW > 0 ? 4 : dashW) : 0);
            const pillNodes = Array.from(bMeasure.querySelectorAll<HTMLElement>('[data-mc-m="pill"]'));
            const pillWs = pillNodes.map((n) => Math.ceil(n.getBoundingClientRect().width));
            const fixedW = altW + prefixTotalW + waitW + arrW;

            vis = 1;
            neededW = Math.min(
              maxFbContentW,
              fixedW +
                (pillWs[0] ?? 24) +
                (items.length > 1 ? badgeGap + badgeEst(items.length - 1) : 0) +
                1
            );
            for (let cand = items.length; cand >= 1; cand--) {
              let needed = fixedW;
              for (let j = 0; j < cand; j++) needed += pillWs[j] ?? 24;
              needed += Math.max(0, cand - 1) * dashW;
              if (cand < items.length) needed += badgeGap + badgeEst(items.length - cand);
              needed += 1;
              if (needed <= maxFbContentW) {
                vis = cand;
                neededW = needed;
                break;
              }
            }
          }
        }
        visibleCounts.push(vis);
        if (!isDiffFirst) {
          maxFbContentWNeeded = Math.max(maxFbContentWNeeded, neededW);
        }
      }

      const splitLeft = splitRect.left - originLeft;
      const splitRight = splitRect.right - originLeft;
      const idealAnchorX =
        trunkSplitIdx >= 0 ? Math.max(splitLeft + 6, splitRight - 6) : splitLeft + 6;
      let fbBtnMarginLeft = 0;
      let fbContentOffset = 0;
      const paths: string[] = [];

      if (hasAnyTrunkBranch) {
        const availForElbow = chainRight - maxFbContentWNeeded - idealAnchorX - minElbowGap;
        const elbowW =
          availForElbow >= maxElbowW
            ? maxElbowW
            : availForElbow >= minElbowW
            ? availForElbow
            : minElbowW;
        const maxElbowX = Math.max(minElbowX, chainRight - elbowW - minElbowGap - maxFbContentWNeeded);
        const elbowX = Math.min(idealAnchorX, maxElbowX);
        const fbBtnLeftInBox = Math.max(sidePad, Math.floor(elbowX - 4));
        fbBtnMarginLeft = Math.max(0, fbBtnLeftInBox - sidePad);
        const fbContentAbsX = Math.ceil(elbowX + elbowW + minElbowGap);
        fbContentOffset = Math.max(0, fbContentAbsX - fbBtnLeftInBox);

        const eyStart = Math.max(0, splitRect.bottom - originTop + (splitHasOverrun ? 6 : 0));
        const row1Bottom = rowARect.bottom - originTop;
        const trunkBranchMids: number[] = [];
        for (let i = 0; i < displayBranches.length; i++) {
          const b = displayBranches[i];
          if (b.isDifferentFirstTrain || b.splitIdx < 0) continue;
          const cEl = branchContentRefs.current[i];
          const rEl = branchRowRefs.current[i];
          if (cEl) {
            const cr = cEl.getBoundingClientRect();
            trunkBranchMids.push(cr.top - originTop + cr.height / 2);
          } else if (rEl) {
            const rr = rEl.getBoundingClientRect();
            trunkBranchMids.push(rr.top - originTop + rr.height / 2);
          }
        }

        if (trunkBranchMids.length > 0) {
          const firstEy = trunkBranchMids[0];
          const lastEy = trunkBranchMids[trunkBranchMids.length - 1];
          const targetX = fbContentAbsX - 4.5;
          const cornerR = 5;

          if (idealAnchorX > elbowX + 2) {
            const yMid = Math.max(
              eyStart + 2,
              Math.min(firstEy - 4, row1Bottom + (hasAnyOverrun ? 7 : 3.5))
            );
            const r1 = Math.max(1, Math.min(3, (yMid - eyStart) * 0.5, (idealAnchorX - elbowX) * 0.5));
            const r2 = Math.max(1, Math.min(4, (firstEy - yMid) * 0.5, (idealAnchorX - elbowX) * 0.5));
            const trunkEnd = Math.max(yMid + r2, lastEy - cornerR);
            paths.push(
              `M ${idealAnchorX.toFixed(1)} ${eyStart.toFixed(1)} ` +
                `L ${idealAnchorX.toFixed(1)} ${(yMid - r1).toFixed(1)} ` +
                `Q ${idealAnchorX.toFixed(1)} ${yMid.toFixed(1)} ${(idealAnchorX - r1).toFixed(1)} ${yMid.toFixed(1)} ` +
                `L ${(elbowX + r2).toFixed(1)} ${yMid.toFixed(1)} ` +
                `Q ${elbowX.toFixed(1)} ${yMid.toFixed(1)} ${elbowX.toFixed(1)} ${(yMid + r2).toFixed(1)} ` +
                `L ${elbowX.toFixed(1)} ${trunkEnd.toFixed(1)}`
            );
          } else {
            const trunkEnd = Math.max(eyStart, lastEy - cornerR);
            paths.push(
              `M ${elbowX.toFixed(1)} ${eyStart.toFixed(1)} L ${elbowX.toFixed(1)} ${trunkEnd.toFixed(1)}`
            );
          }

          for (const ey of trunkBranchMids) {
            const r = Math.max(1, Math.min(cornerR, (targetX - elbowX) * 0.5));
            paths.push(
              `M ${elbowX.toFixed(1)} ${(ey - r).toFixed(1)} ` +
                `Q ${elbowX.toFixed(1)} ${ey.toFixed(1)} ${(elbowX + r).toFixed(1)} ${ey.toFixed(1)} ` +
                `L ${targetX.toFixed(1)} ${ey.toFixed(1)}`
            );
          }
        }
      }

      setGeom((prev) =>
        prev.w === svgW &&
        prev.h === svgH &&
        prev.fbBtnMarginLeft === fbBtnMarginLeft &&
        prev.fbContentOffset === fbContentOffset &&
        prev.useCompactLabels === nextCompactLabels &&
        prev.hideMarg === nextHideMarg &&
        prev.paths.length === paths.length &&
        prev.paths.every((p, i) => p === paths[i]) &&
        prev.visibleCounts.length === visibleCounts.length &&
        prev.visibleCounts.every((v, i) => v === visibleCounts[i]) &&
        prev.legWidths.length === nextLegWidths.length &&
        prev.legWidths.every((v, i) => v === nextLegWidths[i]) &&
        prev.gapWidths.length === nextGapWidths.length &&
        prev.gapWidths.every((v, i) => v === nextGapWidths[i]) &&
        prev.gapLabelLefts.length === nextGapLabelLefts.length &&
        prev.gapLabelLefts.every((v, i) => v === nextGapLabelLefts[i]) &&
        prev.gapTopPad === nextGapTopPad
          ? prev
          : {
              w: svgW,
              h: svgH,
              paths,
              fbBtnMarginLeft,
              fbContentOffset,
              visibleCounts,
              useCompactLabels: nextCompactLabels,
              hideMarg: nextHideMarg,
              legWidths: nextLegWidths,
              gapWidths: nextGapWidths,
              gapLabelLefts: nextGapLabelLefts,
              gapTopPad: nextGapTopPad,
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
  }, [
    displayBranches,
    displayItemsPerBranch,
    fbExpanded,
    geom.hideMarg,
    hasAnyOverrun,
    splitHasOverrun,
    trunkSplitIdx,
    legs.length,
    legLabelKey,
    legDurKey,
    gapBufKey,
    legWidthsKey,
    gapWidthsKey,
    geom.gapTopPad,
    hasAnyGapLabel,
    compactChain,
    branchKey,
    okPctTxt,
    hasAnyBranchChevron,
    showPlusBadge,
  ]);

  const elbowStroke = model.isHotRisk
    ? 'var(--bad)'
    : fbExpanded
    ? 'var(--md-sys-color-primary)'
    : 'var(--md-sys-color-outline)';

  return (
    <div className="overview-tl-wrap">
      <div
        ref={boxRef}
        className={`mc-box${hasAnyOverrun ? ' has-overrun' : ''}${hasAnyGapLabel ? ' has-gap-labels' : ''}${hasAnyDelayBadge ? ' has-delay-badges' : ''}${fbExpanded ? ' is-open' : ''}`}
        style={
          hasAnyDelayBadge
            ? { paddingTop: `${Math.max(20, geom.gapTopPad)}px` }
            : hasAnyGapLabel && geom.gapTopPad > 16
            ? { paddingTop: `${geom.gapTopPad}px` }
            : undefined
        }
        data-testid="mini-cascade"
      >
        {/* Offscreen natural-width ruler for Plan A & fallback pill compaction */}
        <div ref={fbMeasureRef} className="mc-measure" aria-hidden="true">
          {legs.map((lg, i) => {
            const rawLabel = formatTrainLabel(lg.route_short, lg.train_cat);
            const label = useCompactLabels ? rawLabel.replace(/\s+/g, '') : rawLabel;
            return (
              <span
                key={`ap-${lg.trip_id}-${i}`}
                data-mc-m="a-pill"
                className={`mc-pill${compactChain ? ' is-compact' : ''}`}
              >
                {label}
              </span>
            );
          })}
          {gapMetas.map((gm, i) => (
            <span key={`gl-${i}`} data-mc-m="gap-lbl" className="mc-gap-lbl is-measure">
              {gm.showLabel ? gm.label : ''}
            </span>
          ))}
          {displayItemsPerBranch.map(({ prefix, legs: items }, bi) => {
            const b = displayBranches[bi];
            const isDiffFirst = b.isDifferentFirstTrain || b.splitIdx < 0;
            return (
              <div key={`bm-${bi}`} data-mc-b={bi} style={{ display: 'inline-flex', alignItems: 'center' }}>
                {isDiffFirst && (
                  <span data-mc-m="alt" className="mc-alt-tag">
                    Alt
                  </span>
                )}
                {prefix.map((item, idx) => (
                  <span
                    key={`mp-${bi}-${idx}`}
                    data-mc-m="prefix-pill"
                    className={`mc-pill${compactChain ? ' is-compact' : ''}`}
                  >
                    {item.label}
                  </span>
                ))}
                {b.waitText && (
                  <span data-mc-m="wait" className="mc-wait">
                    {b.waitText}
                  </span>
                )}
                {items.map((item, idx) => (
                  <span
                    key={`m-${bi}-${idx}`}
                    data-mc-m="pill"
                    className={`mc-pill${compactChain ? ' is-compact' : ''}`}
                  >
                    {item.label}
                  </span>
                ))}
                {fbExpanded && (
                  <span data-mc-m="arr" className="mc-arr">
                    {fmtTime(b.arrMin)}
                  </span>
                )}
              </div>
            );
          })}
        </div>

        {geom.paths.length > 0 && geom.w > 0 && geom.h > 0 && (
          <svg
            className={`mc-elbow-svg${fbExpanded ? ' is-expanded' : ''}`}
            viewBox={`0 0 ${geom.w.toFixed(1)} ${geom.h.toFixed(1)}`}
            aria-hidden="true"
          >
            {geom.paths.map((d, i) => (
              <path
                key={i}
                d={d}
                fill="none"
                stroke={elbowStroke}
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeDasharray="3 2"
                opacity={model.isHotRisk ? 0.85 : 1}
              />
            ))}
          </svg>
        )}

        <div ref={rowARef} className="mc-row-a" aria-label={legA11y}>
          <div ref={chainRef} className="mc-chain">
            {legs.map((lg, i) => {
              const rawLabel = formatTrainLabel(lg.route_short, lg.train_cat);
              const label = useCompactLabels ? rawLabel.replace(/\s+/g, '') : rawLabel;
              const clr = productColors(classifyTransitProduct(rawLabel, lg.train_cat));
              const ov = legOverruns[i] ?? 0;
              const gm = gapMetas[i];
              const isSplit = trunkSplitIdx >= 0 ? i === trunkSplitIdx : i === 0;
              const isDashed = Boolean(lg.live_canceled || lg.is_delayed_earlier_catch);
              const dashBorderClr = lg.live_canceled ? 'var(--bad)' : 'var(--mid)';
              const ovW = Math.min(24, Math.max(6, Math.round(ov * 0.9)));
              const hasAllocated = geom.legWidths.length === legs.length;
              const estMinW = Math.ceil(
                estTextWidth(label, compactChain ? 9.5 : 11.5) + (compactChain ? 11 : 16)
              );
              const legWrapStyle = hasAllocated
                ? { flex: `0 0 ${geom.legWidths[i]}px`, width: `${geom.legWidths[i]}px` }
                : { flex: `${Math.round(legDurations[i] ?? 1)} 1 ${estMinW}px`, minWidth: `${estMinW}px` };
              const gapW =
                i < legs.length - 1
                  ? hasAllocated && geom.gapWidths.length === legs.length - 1
                    ? geom.gapWidths[i]
                    : miniCascadeGapWidth(gm?.buf ?? 10)
                  : 0;
              const dashStyle = hasAllocated
                ? { flex: `0 0 ${gapW}px`, width: `${gapW}px` }
                : { flex: `0 1 ${gapW}px`, width: `${gapW}px` };
              const ind = legIndicators[i] ?? null;
              return (
                <Fragment key={`leg-${lg.trip_id}-${i}`}>
                  <span
                    ref={isSplit ? splitPillRef : undefined}
                    className="mc-pill-wrap"
                    style={legWrapStyle}
                  >
                    {ind && (
                      <span
                        className={`mc-delay-badge${ind.isCanceled || ind.severe ? ' is-bad' : ' is-mid'}${ind.agreed && !ind.isCanceled ? ' is-live' : ''}`}
                        aria-hidden="true"
                      >
                        {ind.isCanceled ? 'Canc' : ind.text}
                      </span>
                    )}
                    <span
                      className={`mc-pill is-plan-a${compactChain ? ' is-compact' : ''}${isDashed ? ' is-dashed' : ''}`}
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
                        gm?.level === 'bad'
                          ? ' is-bad'
                          : gm?.level === 'mid'
                          ? ' is-mid'
                          : ''
                      }`}
                      style={dashStyle}
                      data-testid="mc-dash"
                      data-gap-min={gm?.buf ?? 10}
                      aria-hidden="true"
                    />
                  )}
                </Fragment>
              );
            })}
            {hasAnyGapLabel &&
              gapMetas.map((gm, i) => {
                if (!gm.showLabel) return null;
                const left = geom.gapLabelLefts[i];
                if (left == null) return null;
                return (
                  <span
                    key={`gl-${i}`}
                    className={`mc-gap-lbl${
                      gm.level === 'bad' ? ' is-bad' : gm.level === 'mid' ? ' is-mid' : ''
                    }`}
                    style={{ left: `${left.toFixed(1)}px` }}
                    aria-hidden="true"
                  >
                    {gm.label}
                  </span>
                );
              })}
          </div>
          <span className={`mc-pct mc-pct-a${hasAnyBranchChevron ? ' has-chev-pad' : ''}`}>
            {okPctTxt}
          </span>
        </div>

        <div
          id={fbExpanded && fbDrawerId ? fbDrawerId : undefined}
          className={fbExpanded ? 'mc-branches' : undefined}
          role={fbExpanded ? 'region' : undefined}
          aria-label={fbExpanded ? 'Fallback and alternative connections' : undefined}
        >
          {displayBranches
            .map((b, bi) => ({ b, bi }))
            .sort((x, y) => {
              const xDiff = x.b.isDifferentFirstTrain || x.b.splitIdx < 0 ? 1 : 0;
              const yDiff = y.b.isDifferentFirstTrain || y.b.splitIdx < 0 ? 1 : 0;
              return xDiff - yDiff || x.bi - y.bi;
            })
            .map(({ b, bi }, renderIdx, arr) => {
              const prevDiff =
                renderIdx > 0 &&
                (arr[renderIdx - 1].b.isDifferentFirstTrain || arr[renderIdx - 1].b.splitIdx < 0);
              const curDiff = b.isDifferentFirstTrain || b.splitIdx < 0;
              const showAltSep = fbExpanded && curDiff && !prevDiff && renderIdx > 0;
              const { prefix: prefixItems, legs: items } = displayItemsPerBranch[bi];
              const isDiffFirst = curDiff;
            const visCount = Math.max(1, geom.visibleCounts[bi] ?? items.length);
            const visibleItems = items.slice(0, visCount);
            const hiddenCount = Math.max(0, items.length - visibleItems.length);
            const pctTxt = b.isCanceled
              ? 'Canc'
              : b.cumProb != null
              ? pct(b.cumProb)
              : b.isDirect
              ? 'Direct'
              : b.ownOkProb != null
              ? pct(b.ownOkProb)
              : b.ownTransfers != null
              ? `${b.ownTransfers} chg`
              : '—';
            const staticSub =
              fbExpanded && b.openDepId == null ? buildStaticFallbackSubline(it, b) : '';
            const canOpen = fbExpanded && b.openDepId != null && Boolean(onOpenBranch) && !loading;
            const showChevron = fbExpanded && b.openDepId != null && Boolean(onOpenBranch);
            const viaPart =
              b.sharedPrefixLegs.length > 0
                ? `via ${b.sharedPrefixLegs.map((x) => x.label).join(', ')}, `
                : '';
            const waitPart = b.waitText ? `${b.waitText} wait, ` : '';
            const chainPart = b.legItems.map((x) => x.label).join(', ');
            const probPart = b.isCanceled
              ? ', canceled'
              : b.cumProb != null && b.jointProb != null
              ? `, ${fmtScenarioProb(b.jointProb)} chance, ${pct(b.cumProb)} cumulative`
              : b.triggerProb != null && b.openDepId == null
              ? `, ${pct(b.triggerProb)} chance if reached`
              : b.isDirect
              ? ', direct'
              : b.ownOkProb != null
              ? `, ${pct(b.ownOkProb)} on plan`
              : '';
            const actPart = canOpen ? ' Open details.' : '';
            const a11y = `${b.isTopFallback ? 'Plan B fallback' : 'Alternative'}: ${viaPart}${waitPart}${chainPart}${probPart}, arrives ${fmtTime(b.arrMin)}.${actPart}`;

            const pctCls = `mc-pct${b.isCanceled ? ' is-bad' : !isPast && b.isDirect && !fbExpanded ? ' is-good' : ''}`;
            const rowMarginLeft = isDiffFirst ? -4 : geom.fbBtnMarginLeft;
            const contentOffset = isDiffFirst ? 0 : geom.fbContentOffset;
            const inner = (
              <>
                <span
                  ref={(el) => {
                    branchContentRefs.current[bi] = el;
                  }}
                  className="mc-fb-content"
                  style={{ marginLeft: `${contentOffset.toFixed(1)}px` }}
                >
                  {isDiffFirst && <span className="mc-alt-tag">Alt</span>}
                  {prefixItems.map((item, idx) => {
                    const prod = classifyTransitProduct(item.label, item.trainCat);
                    const clr = productColors(prod);
                    return (
                      <span key={`p-${item.label}-${idx}`} className="mc-fb-leg-seg">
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
                  {prefixItems.length > 0 && !b.waitText && (
                    <span className="mc-fb-dash" aria-hidden="true" />
                  )}
                  {b.waitText && (
                    <span className={`mc-wait${prefixItems.length > 0 ? ' is-after-prefix' : ''}`}>
                      {b.waitText}
                    </span>
                  )}
                  {visibleItems.map((item, idx) => {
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
                  {hiddenCount > 0 && <span className="mc-more-badge">+{hiddenCount}</span>}
                  {fbExpanded && (
                    <span className={`mc-arr${b.isCanceled ? ' is-bad' : ''}`}>
                      {fmtTime(b.arrMin)}
                    </span>
                  )}
                </span>
                <span
                  ref={(el) => {
                    branchRightRefs.current[bi] = el;
                  }}
                  className={`mc-fb-right${fbExpanded || (b.cumProb != null && model.isHotRisk) ? ' is-hot' : ''}`}
                  title={
                    b.cumProb != null ? `${pct(b.cumProb)} cumulative` : undefined
                  }
                >
                  <span className={pctCls}>{pctTxt}</span>
                  {showPlusBadge && (
                    <span className="mc-plus-badge">+{model.extraBranchCount}</span>
                  )}
                  {showChevron ? (
                    <IconChevronRight size={14} className="mc-chev" />
                  ) : hasAnyBranchChevron ? (
                    <span className="mc-chev-spacer" aria-hidden="true" />
                  ) : null}
                </span>
              </>
            );

            const branchNode =
              fbExpanded && b.openDepId != null && onOpenBranch ? (
                <button
                  key={b.key}
                  ref={(el) => {
                    branchRowRefs.current[bi] = el;
                  }}
                  type="button"
                  disabled={loading}
                  className={`mc-fb-btn is-branch${isDiffFirst ? ' is-diff-first' : ''}`}
                  style={{ marginLeft: `${rowMarginLeft.toFixed(1)}px` }}
                  data-testid="mini-cascade-branch"
                  data-dep-id={b.openDepId}
                  aria-label={a11y}
                  onClick={() => {
                    if (!loading && b.openDepId) onOpenBranch(b.openDepId);
                  }}
                >
                  {inner}
                </button>
              ) : (
                <div
                  key={b.key}
                  ref={(el) => {
                    branchRowRefs.current[bi] = el;
                  }}
                  className={`mc-fb-static${fbExpanded ? ' is-branch' : ''}${staticSub ? ' has-sub' : ''}${isDiffFirst ? ' is-diff-first' : ''}`}
                  style={{ marginLeft: `${rowMarginLeft.toFixed(1)}px` }}
                  data-testid={fbExpanded ? 'mini-cascade-branch-static' : undefined}
                  aria-label={fbExpanded ? a11y : undefined}
                >
                  <div className="mc-fb-static-row">{inner}</div>
                  {staticSub && (
                    <div
                      className="mc-branch-sub"
                      style={{ marginLeft: `${contentOffset.toFixed(1)}px` }}
                    >
                      {staticSub}
                    </div>
                  )}
                </div>
              );
            return showAltSep ? (
              <Fragment key={`altsep-${b.key}`}>
                <div className="mc-alt-sep" aria-hidden="true" />
                {branchNode}
              </Fragment>
            ) : (
              branchNode
            );
          })}
        </div>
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
  fbDrawerId,
  miniCascade,
  onOpenBranch,
  isPast = false,
  loading = false,
}: OverviewTimelineProps) {
  const isCanceled = isItineraryCanceled(it);
  const resolvedModel = useMemo(() => {
    if (miniCascade != null) return miniCascade;
    if (isCanceled || !(it.legs || []).length) return null;
    const topFb = topFallbackOf(it);
    return topFb ? buildMiniCascadeBranches(it, [], topFb) : null;
  }, [it, miniCascade, isCanceled]);

  if (resolvedModel && (it.legs || []).length > 0) {
    return (
      <MiniCascadeTimeline
        it={it}
        model={resolvedModel}
        showDelayShadows={showDelayShadows}
        fbExpanded={fbExpanded}
        fbDrawerId={fbDrawerId}
        onOpenBranch={onOpenBranch}
        isPast={isPast}
        loading={loading}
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
