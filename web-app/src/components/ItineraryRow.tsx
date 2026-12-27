import { memo, useCallback, useId, useMemo, useState } from 'react';
import { IconChevronRight, IconExpandLess, IconExpandMore, IconSparkle } from './Icons';
import { OverviewTimeline } from './OverviewTimeline';
import { fbLaterMin, forecastLabel } from '../forecast';
import { rtFlashClass, useLiveFlashMap } from '../rtFlash';
import type { ResilientItinerary } from '../types';
import type { SimMap } from '../context/RouteDataContext';
import {
  canceledReasonCopy,
  canceledTimeFlags,
  connectionOkColor,
  delayTone,
  fmtDur,
  fmtTime,
  fmtTransferSpan,
  formatCondensedAlternativesSummary,
  formatTrainLabel,
  isItineraryCanceled,
  isStayOnBoardFallback,
  itinEffArr,
  itinEffDep,
  itinPlanDur,
  legDbArrDelay,
  legDbDepDelay,
  legEstArrDelay,
  legEstDepDelay,
  okToneClass,
  partitionAlternativesForFallback,
  pct,
  resolveTopFallbackIndex,
  shortHubName,
  topFallbackOf,
  transferRiskAssessment,
} from '../utils';
import type { TopFallback } from '../utils';

export interface ItineraryRowProps {
  r: ResilientItinerary;
  alternatives?: readonly ResilientItinerary[];
  dataKey?: string | null;
  bestTradeoffId?: string | null;
  bestInWinId?: string | null;
  loading: boolean;
  isPast: boolean;
  isInProgress?: boolean;
  afterDeadline: boolean;
  showDeadlineDivider: boolean;
  dlCutoffMin: number | null;
  isGlobalBest: boolean;
  isWinBest: boolean;
  prunedReason: 'overtaken' | 'slower' | null;
  prunedWitnessLabel: string | null;
  fastestOnly: boolean;
  showDelayShadows: boolean;
  vbW: number;
  plotW: number;
  endCap: number;
  maxRelSpan: number;
  compact: boolean;
  simOverrides: SimMap;
  onOpen: (depId: string) => void;
  flashChanged?: boolean;
}

const EMPTY_ALTS: readonly ResilientItinerary[] = [];

export const ItineraryRow = memo(function ItineraryRow({
  r,
  alternatives = EMPTY_ALTS,
  dataKey,
  bestTradeoffId = null,
  bestInWinId = null,
  loading,
  isPast,
  isInProgress = false,
  afterDeadline,
  showDeadlineDivider,
  dlCutoffMin,
  isGlobalBest,
  isWinBest,
  prunedReason,
  prunedWitnessLabel,
  fastestOnly,
  showDelayShadows,
  vbW,
  plotW,
  endCap,
  maxRelSpan,
  compact,
  simOverrides,
  onOpen,
  flashChanged = false,
}: ItineraryRowProps) {
  const isCanceled = isItineraryCanceled(r);
  const cancelFlags = canceledTimeFlags(r);
  const dom = isCanceled || isPast || afterDeadline || (!isGlobalBest && r.metrics.is_fsd_dominated) || Boolean(prunedReason);

  const badge = isCanceled ? null : isPast ? (
    <span className="badge badge-neutral">Already ran</span>
  ) : afterDeadline && dlCutoffMin != null ? (
    <span className="badge badge-mid">After {fmtTime(dlCutoffMin)} deadline</span>
  ) : isInProgress ? (
    <span className="badge badge-neutral">In progress</span>
  ) : isGlobalBest ? (
    <span className="badge badge-brand">
      <IconSparkle size={12} />
      <span>Best</span>
    </span>
  ) : isWinBest ? (
    <span className="badge badge-brand">Window best</span>
  ) : !fastestOnly && prunedReason ? (
    <span className="badge badge-neutral" title={prunedWitnessLabel ?? undefined}>
      {prunedReason === 'overtaken' ? 'Overtaken' : 'Slower'}
    </span>
  ) : null;

  const okClr = isCanceled
    ? 'var(--bad)'
    : isPast
    ? 'var(--muted)'
    : r.transfers === 0
    ? 'var(--good)'
    : connectionOkColor(r);
  const okTone = okToneClass(okClr);

  const firstLeg = (r.legs || [])[0];
  const lastLeg = (r.legs || [])[(r.legs || []).length - 1];
  const firstLegDbDepD = firstLeg && !firstLeg.live_canceled ? legDbDepDelay(firstLeg) : null;
  const dbDepD = !isCanceled ? firstLegDbDepD : null;
  const dbArrD = !isCanceled && lastLeg ? legDbArrDelay(lastLeg) : null;
  const estDepD = !isCanceled && firstLeg ? legEstDepDelay(firstLeg) : 0;
  const estArrD = !isCanceled && lastLeg ? legEstArrDelay(lastLeg) : 0;
  const depHasDb = dbDepD != null;
  const arrHasDb = dbArrD != null;
  const upstreamLeg = !isCanceled
    ? (r.legs || []).find((lg) => lg.live_upstream_delay_min != null && lg.live_dep_delay_min == null && lg.live_delay_min == null)
    : undefined;
  const hasLive = !isCanceled && (depHasDb || arrHasDb || Boolean(upstreamLeg));
  const bothHaveDb = depHasDb && arrHasDb;
  const depAgrees = depHasDb ? Math.abs(estDepD - dbDepD) < 2 : estDepD < 2;
  const arrAgrees = arrHasDb ? Math.abs(estArrD - dbArrD) < 2 : estArrD < 2;
  const needEstRow = !isCanceled && !(depAgrees && arrAgrees);

  const effDep = itinEffDep(r);
  const schedDepMin = Number.isFinite(r.dep_min) ? r.dep_min : (r.scheduled_dep_min ?? effDep);
  const schedArrMin = r.scheduled_arr_min;
  const planDur = Math.round(itinPlanDur(r));
  const hasExpDur = r.metrics?.expected_duration_min != null && Number.isFinite(r.metrics.expected_duration_min);
  const expDur = hasExpDur ? Math.round(r.metrics.expected_duration_min!) : planDur;
  const durExcess = !isCanceled && hasExpDur ? expDur - planDur : 0;
  const showDualDur = !isCanceled && hasExpDur && Math.abs(durExcess) >= 1;
  const durTone = durExcess >= 30 ? 'is-bad' : durExcess >= 4 ? 'is-mid' : '';

  const rowSimKey = useMemo(() => {
    const parts: string[] = [];
    for (const lg of r.legs || []) {
      const ov = simOverrides[lg.trip_id];
      if (ov) parts.push(`${lg.trip_id}:${ov.canceled ? 'X' : ov.delayMin}`);
    }
    return parts.join(',');
  }, [r.legs, simOverrides]);

  const okPillVal = isCanceled
    ? 'X'
    : r.transfers === 0
    ? 'DIR'
    : r.metrics?.prob_no_missed_transfer != null
    ? pct(r.metrics.prob_no_missed_transfer)
    : `${r.transfers}c`;

  const flashValues = useMemo(() => {
    const map: Record<string, string> = {
      dbDep: isCanceled ? `X|${firstLegDbDepD ?? ''}` : `${dbDepD ?? ''}`,
      dbArr: isCanceled ? 'X' : `${dbArrD ?? ''}`,
      estDep: isCanceled ? 'X' : `${Math.round(estDepD)}`,
      estArr: isCanceled ? 'X' : `${Math.round(estArrD)}`,
      durEst: isCanceled ? `X|${planDur}` : `${showDualDur ? expDur : planDur}`,
      okPill: okPillVal,
      upstream: upstreamLeg?.live_upstream_delay_min != null ? `${Math.round(upstreamLeg.live_upstream_delay_min)}` : '',
    };
    (r.transfer_nodes || []).forEach((tn, idx) => {
      const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
      const cp = tn.catch_prob != null ? pct(tn.catch_prob) : '';
      map[`tr:${idx}`] = `${buf}|${cp}`;
    });
    return map;
  }, [
    isCanceled,
    firstLegDbDepD,
    dbDepD,
    dbArrD,
    estDepD,
    estArrD,
    showDualDur,
    expDur,
    planDur,
    okPillVal,
    upstreamLeg?.live_upstream_delay_min,
    r.transfer_nodes,
  ]);

  const flashMap = useLiveFlashMap(`${r.id}|${rowSimKey}`, flashValues);
  const fCls = (key: string) => rtFlashClass(flashMap[key] || flashChanged);

  const ovX = useCallback(
    (m: number) => Math.min(endCap, 4 + (Math.max(0, m - effDep) / maxRelSpan) * plotW),
    [endCap, effDep, maxRelSpan, plotW]
  );

  const dbDepEl =
    dbDepD != null ? (
      <span className={`u4b-sub is-${delayTone(dbDepD)}${fCls('dbDep')}`}>{fmtTime(schedDepMin + dbDepD)}</span>
    ) : Number.isFinite(schedDepMin) ? (
      <span className={`u4b-sub is-muted${fCls('dbDep')}`} title="No live DB departure telemetry (showing scheduled)">
        {fmtTime(schedDepMin)}
        <span className="sr-only"> (scheduled)</span>
      </span>
    ) : (
      <span className={`u4b-sub is-muted${fCls('dbDep')}`} title="No live DB departure telemetry">
        —
      </span>
    );
  const dbArrEl =
    dbArrD != null ? (
      <span className={`u4b-sub is-${delayTone(dbArrD)}${fCls('dbArr')}`}>{fmtTime(schedArrMin + dbArrD)}</span>
    ) : Number.isFinite(schedArrMin) ? (
      <span className={`u4b-sub is-muted${fCls('dbArr')}`} title="No live DB arrival telemetry (showing scheduled)">
        {fmtTime(schedArrMin)}
        <span className="sr-only"> (scheduled)</span>
      </span>
    ) : (
      <span className={`u4b-sub is-muted${fCls('dbArr')}`} title="No live DB arrival telemetry">
        —
      </span>
    );
  const depDotLabel = depHasDb ? 'Our Est agrees with DB live' : 'Our Est matches schedule';
  const arrDotLabel = arrHasDb ? 'Our Est agrees with DB live' : 'Our Est matches schedule';
  const summaryDotLabel = bothHaveDb
    ? 'Our Est agrees with DB live'
    : hasLive
    ? 'Our Est matches available live and planned schedule'
    : 'Our Est matches schedule';

  const fbDrawerId = useId();
  const altsListId = useId();
  const fbResetKey = `${dataKey ?? ''}|${r.id}`;
  const [fbExpanded, setFbExpanded] = useState(false);
  const [prevFbResetKey, setPrevFbResetKey] = useState(fbResetKey);
  if (prevFbResetKey !== fbResetKey) {
    setPrevFbResetKey(fbResetKey);
    if (fbExpanded) setFbExpanded(false);
  }
  const expandResetKey = `${dataKey ?? ''}|${fastestOnly ? '1' : '0'}`;
  const [altsExpanded, setAltsExpanded] = useState(false);
  const [prevExpandResetKey, setPrevExpandResetKey] = useState(expandResetKey);
  if (prevExpandResetKey !== expandResetKey) {
    setPrevExpandResetKey(expandResetKey);
    if (altsExpanded) setAltsExpanded(false);
  }

  const topFallback = useMemo(
    () => (isCanceled ? null : topFallbackOf(r)),
    [r, isCanceled]
  );
  const topFbSplitIdx = useMemo(
    () => (topFallback ? resolveTopFallbackIndex(r, topFallback) : -1),
    [r, topFallback]
  );
  const hasMiniCascade = Boolean(topFallback && topFbSplitIdx >= 0 && (r.legs || []).length > 0);
  const { matchedFallbackAlt, extraAlternatives } = useMemo(
    () => partitionAlternativesForFallback(r, alternatives, topFallback),
    [r, alternatives, topFallback]
  );
  const fbStayOnBoard = Boolean(
    topFallback && topFbSplitIdx >= 0 && isStayOnBoardFallback(r.legs?.[topFbSplitIdx], topFallback)
  );
  const fbTrainCats = useMemo<string[]>(() => {
    if (topFbSplitIdx < 0) return [];
    if (matchedFallbackAlt) {
      const prefixEnd = fbStayOnBoard ? topFbSplitIdx : topFbSplitIdx + 1;
      const altLegs = matchedFallbackAlt.legs || [];
      if (prefixEnd < altLegs.length) {
        return altLegs.slice(prefixEnd).map((lg) => lg.train_cat || '');
      }
      return [];
    }
    if (fbStayOnBoard) {
      const cat = r.legs?.[topFbSplitIdx]?.train_cat;
      return cat ? [cat] : [];
    }
    return [];
  }, [r.legs, topFbSplitIdx, matchedFallbackAlt, fbStayOnBoard]);
  const fbTrainCat = fbTrainCats[0];

  const allowAltBest = !isPast && !isInProgress && !afterDeadline;
  const effBestTradeoffId = allowAltBest ? bestTradeoffId : null;
  const effBestInWinId = allowAltBest ? bestInWinId : null;
  const fbIsGlobalBest = Boolean(
    matchedFallbackAlt && allowAltBest && matchedFallbackAlt.id === bestTradeoffId && !isGlobalBest
  );
  const fbIsWinBest = Boolean(
    matchedFallbackAlt && allowAltBest && matchedFallbackAlt.id === bestInWinId && !isWinBest && !isGlobalBest
  );
  const primaryEffArrMin = Math.round(itinEffArr(r));
  const altsSummary = useMemo(
    () =>
      extraAlternatives.length > 0
        ? formatCondensedAlternativesSummary(r, extraAlternatives, {
            bestTradeoffId: effBestTradeoffId,
            bestInWinId: effBestInWinId,
            otherPrefix: hasMiniCascade,
          })
        : '',
    [r, extraAlternatives, effBestTradeoffId, effBestInWinId, hasMiniCascade]
  );

  const rowClassName = `u-rowbtn ${dom ? 'row-dominated' : ''} ${isCanceled ? 'row-canceled' : ''} ${isGlobalBest || isWinBest ? 'u-row-best' : ''}${hasMiniCascade ? ' has-mini-cascade' : ''}`;

  const timeSummaryContent = isCanceled ? (
    cancelFlags.strikeDep ? (
      <span className="u4b-sched u-times-canceled">
        {fmtTime(schedDepMin)} – {fmtTime(schedArrMin)}
      </span>
    ) : (
      <span className="u4b-sched">
        {fmtTime(schedDepMin)}
        {firstLegDbDepD != null && firstLegDbDepD !== 0 && (
          <>
            {' '}
            <span className={`u4b-sub is-${delayTone(firstLegDbDepD)}${fCls('dbDep')}`}>
              ({fmtTime(schedDepMin + firstLegDbDepD)})
            </span>
          </>
        )}
        {' – '}
        <span className="u-times-canceled">{fmtTime(schedArrMin)}</span>
      </span>
    )
  ) : needEstRow ? (
    <div className="u4b-time-grid with-prefix">
      <span className="u4b-prefix">
        <span className="sr-only">Plan</span>
      </span>
      <span className="u4b-sched">{fmtTime(schedDepMin)}</span>
      <span className="u4b-dash">–</span>
      <span className="u4b-sched">{fmtTime(schedArrMin)}</span>

      {hasLive && (
        <>
          <span className="u4b-prefix">DB</span>
          {dbDepEl}
          <span className="u4b-sub is-dash">–</span>
          {dbArrEl}
        </>
      )}

      <span className="u4b-prefix is-est">Est</span>
      {depAgrees ? (
        <span className={`u4b-sub is-est is-muted${fCls('estDep')}`} title={depDotLabel}>
          {fmtTime(schedDepMin + (dbDepD ?? 0))}
        </span>
      ) : (
        <span className={`u4b-sub is-est is-${delayTone(estDepD)}${fCls('estDep')}`}>
          ~{fmtTime(schedDepMin + estDepD)}
        </span>
      )}
      <span className="u4b-sub is-dash">–</span>
      {arrAgrees ? (
        <span className={`u4b-sub is-est is-muted${fCls('estArr')}`} title={arrDotLabel}>
          {fmtTime(schedArrMin + (dbArrD ?? 0))}
        </span>
      ) : (
        <span className={`u4b-sub is-est is-${delayTone(estArrD)}${fCls('estArr')}`}>
          ~{fmtTime(schedArrMin + estArrD)}
        </span>
      )}
    </div>
  ) : (
    <div className={`u4b-time-grid${hasLive && !bothHaveDb ? ' with-prefix' : ''}`}>
      {hasLive && !bothHaveDb && (
        <span className="u4b-prefix">
          <span className="sr-only">Plan</span>
        </span>
      )}
      <span className="u4b-sched">
        {fmtTime(schedDepMin)}
        <span className="sr-only"> {summaryDotLabel}</span>
      </span>
      <span className="u4b-dash">–</span>
      <span className="u4b-sched">{fmtTime(schedArrMin)}</span>

      {hasLive && (
        <>
          {!bothHaveDb ? (
            <>
              <span className="u4b-prefix">DB</span>
              {dbDepEl}
            </>
          ) : (
            <span style={{ display: 'inline' }}>
              <span className="sr-only">DB live </span>
              {dbDepEl}
            </span>
          )}
          <span className="u4b-sub is-dash">–</span>
          {dbArrEl}
        </>
      )}
    </div>
  );

  const headContent = (
    <div className="u4b-head">
      {hasMiniCascade ? (
        <button
          type="button"
          className="u-row-open-btn"
          disabled={loading}
          aria-disabled={loading}
          onClick={() => {
            if (!loading) onOpen(r.id);
          }}
        >
          {timeSummaryContent}
          <span className="sr-only">
            {`, ${
              isCanceled
                ? 'Canceled'
                : `${fmtDur(showDualDur ? expDur : planDur)}${
                    showDualDur ? ' estimated' : ''
                  }, ${
                    r.transfers === 0
                      ? 'Direct train'
                      : r.metrics?.prob_no_missed_transfer != null
                      ? `${pct(r.metrics.prob_no_missed_transfer)} on plan`
                      : `${r.transfers} ${r.transfers === 1 ? 'change' : 'changes'}`
                  }`
            }`}
          </span>
        </button>
      ) : (
        timeSummaryContent
      )}

      <div className="u4b-right-stack">
        <div className="u4b-right-top">
          {isCanceled ? (
            <>
              <strong className="u4b-dur-est is-muted">{fmtDur(planDur)}</strong>
              <span
                className={`u-ok-pill tone-bad${fCls('okPill')}`}
                title={canceledReasonCopy(r, simOverrides).title}
              >
                Canceled
              </span>
            </>
          ) : (
            <>
              <strong className={`u4b-dur-est ${durTone}${fCls('durEst')}`}>
                {showDualDur ? `${fmtDur(expDur)} est` : fmtDur(planDur)}
              </strong>
              <span
                className={`u-ok-pill ${okTone}${fCls('okPill')}`}
                title={
                  r.transfers === 0
                    ? 'Direct train'
                    : r.metrics?.prob_no_missed_transfer != null
                    ? `${pct(r.metrics.prob_no_missed_transfer)} on plan`
                    : forecastLabel(r).long
                }
              >
                {r.transfers === 0
                  ? 'Direct'
                  : r.metrics?.prob_no_missed_transfer != null
                  ? pct(r.metrics.prob_no_missed_transfer)
                  : `${r.transfers} chg`}
                <span className="sr-only">
                  {r.transfers === 0
                    ? ' train'
                    : r.metrics?.prob_no_missed_transfer != null
                    ? ' on plan'
                    : ' transfers'}
                </span>
              </span>
            </>
          )}
        </div>
        {showDualDur && (
          <span className="u4b-dur-plan">
            {fmtDur(planDur)} {r.has_delayed_earlier_catch ? 'live plan' : 'plan'}
          </span>
        )}
      </div>
    </div>
  );

  const timelineContent = (
    <OverviewTimeline
      it={r}
      xFn={ovX}
      showDelayShadows={showDelayShadows}
      vbW={vbW}
      endCap={endCap}
      compact={compact}
      fbExpanded={fbExpanded}
      onToggleFb={hasMiniCascade ? () => setFbExpanded((v) => !v) : undefined}
      fbDrawerId={fbDrawerId}
      fbTrainCat={fbTrainCat}
      fbTrainCats={fbTrainCats}
    />
  );

  const trsContent = (
    <div className="u-trs">
      {isCanceled ? (
        <span className="u-cancel-reason">
          {canceledReasonCopy(r, simOverrides).label}
        </span>
      ) : (
        <>
          {badge}
          {fbIsGlobalBest ? (
            <span className="badge badge-brand">
              <IconSparkle size={11} />
              <span>Plan B · Best</span>
            </span>
          ) : fbIsWinBest ? (
            <span className="badge badge-brand">Plan B · Window best</span>
          ) : null}
          {r.has_delayed_earlier_catch && (
            <span
              className="badge badge-mid"
              title="Catches an earlier-scheduled train currently running late"
            >
              Late catch
            </span>
          )}
          {!depHasDb && !arrHasDb && upstreamLeg && upstreamLeg.live_upstream_delay_min != null && (
            <span
              className={`u4b-track is-${delayTone(Math.round(upstreamLeg.live_upstream_delay_min))}${fCls('upstream')}`}
              title={`Last live DB report at ${upstreamLeg.live_upstream_station || 'upstream stop'}`}
            >
              {formatTrainLabel(upstreamLeg.route_short, upstreamLeg.train_cat)}{' '}
              {Math.round(upstreamLeg.live_upstream_delay_min) === 0
                ? 'on time'
                : `${Math.round(upstreamLeg.live_upstream_delay_min) > 0 ? '+' : ''}${Math.round(upstreamLeg.live_upstream_delay_min)}m`}{' '}
              live
            </span>
          )}
          {r.transfers === 0 ? (
            <span>Direct · no changes</span>
          ) : (
            (r.transfer_nodes || []).map((tn, idx) => {
              const risk = transferRiskAssessment(r, tn, idx);
              const color =
                risk.level === 'bad' ? 'var(--bad)' : risk.level === 'mid' ? 'var(--mid)' : undefined;
              const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
              return (
                <span
                  key={tn.station_id + idx}
                  className={fCls(`tr:${idx}`).trim() || undefined}
                  style={color ? { color, fontWeight: 600 } : undefined}
                >
                  {shortHubName(tn.station_name)}{' '}
                  {tn.is_delayed_earlier_catch ? `~${buf}m*` : `${buf}m`}
                  {tn.catch_prob != null ? ` (${pct(tn.catch_prob)})` : ''}
                </span>
              );
            })
          )}
        </>
      )}
    </div>
  );

  return (
    <div className={`u-item${extraAlternatives.length > 0 ? ' u-item-has-alts' : ''}`}>
      {showDeadlineDivider && dlCutoffMin != null && (
        <div className="deadline-divider" role="separator">
          After {fmtTime(dlCutoffMin)} deadline
        </div>
      )}
      {hasMiniCascade ? (
        <div
          className={rowClassName}
          data-testid="itinerary-row"
          data-dep-id={r.id}
        >
          {headContent}
          {timelineContent}
          {trsContent}
        </div>
      ) : (
        <button
          type="button"
          disabled={loading}
          aria-disabled={loading}
          className={rowClassName}
          data-testid="itinerary-row"
          data-dep-id={r.id}
          onClick={() => {
            if (!loading) onOpen(r.id);
          }}
        >
          {headContent}
          {timelineContent}
          {trsContent}
        </button>
      )}
      {hasMiniCascade && fbExpanded && topFallback && topFbSplitIdx >= 0 && (
        <PlanBFallbackDrawer
          id={fbDrawerId}
          primary={r}
          topFallback={topFallback}
          splitIdx={topFbSplitIdx}
          matchedAlt={matchedFallbackAlt}
          isPast={isPast}
          isBest={Boolean(
            matchedFallbackAlt &&
              allowAltBest &&
              (matchedFallbackAlt.id === bestTradeoffId || matchedFallbackAlt.id === bestInWinId)
          )}
          isGlobalBest={Boolean(matchedFallbackAlt && matchedFallbackAlt.id === bestTradeoffId)}
          loading={loading}
          onOpen={onOpen}
        />
      )}
      {extraAlternatives.length > 0 && (
        <div className="u-alts-wrap">
          <button
            type="button"
            className="u-alts-toggle"
            data-testid="itinerary-alts-toggle"
            aria-expanded={altsExpanded}
            aria-controls={altsExpanded ? altsListId : undefined}
            onClick={() => setAltsExpanded((v) => !v)}
          >
            <span className="u-alts-toggle-label">{altsSummary}</span>
            {altsExpanded ? <IconExpandLess size={16} /> : <IconExpandMore size={16} />}
          </button>
          {altsExpanded && (
            <div
              id={altsListId}
              className="u-alts-list"
              role="region"
              aria-label={`Alternative connections departing ${fmtTime(schedDepMin)}`}
            >
              {extraAlternatives.map((alt) => {
                const altPlanDur = Math.round(itinPlanDur(alt));
                const altHasExp =
                  alt.metrics?.expected_duration_min != null &&
                  Number.isFinite(alt.metrics.expected_duration_min);
                const altExpDur = altHasExp ? Math.round(alt.metrics.expected_duration_min!) : altPlanDur;
                const altDualDur = altHasExp && Math.abs(altExpDur - altPlanDur) >= 1;
                const altOkClr = isPast
                  ? 'var(--muted)'
                  : alt.transfers === 0
                  ? 'var(--good)'
                  : connectionOkColor(alt);
                const altOkTone = okToneClass(altOkClr);
                const altEffArrMin = Math.round(itinEffArr(alt));
                const altArrDelay = altEffArrMin - alt.scheduled_arr_min;
                const altArrDelta = altEffArrMin - primaryEffArrMin;
                const altArrDeltaTxt =
                  altArrDelta > 0 ? `+${altArrDelta}m` : altArrDelta < 0 ? `${altArrDelta}m` : 'same arr';
                const altIsBest =
                  allowAltBest &&
                  (alt.id === bestTradeoffId || alt.id === bestInWinId);
                const altTrainChain = (alt.legs || [])
                  .map((lg) => formatTrainLabel(lg.route_short, lg.train_cat))
                  .filter(Boolean)
                  .join(' → ');
                return (
                  <button
                    key={alt.id}
                    type="button"
                    disabled={loading}
                    className="u-alt-row"
                    data-testid="itinerary-alt-row"
                    data-dep-id={alt.id}
                    onClick={() => {
                      if (!loading) onOpen(alt.id);
                    }}
                  >
                    <div className="u-alt-top">
                      <span className="u-alt-times">
                        <strong>
                          {fmtTime(alt.dep_min)} – {fmtTime(altEffArrMin)}
                        </strong>
                        {altArrDelay !== 0 && (
                          <span className={`u-alt-delay is-${delayTone(altArrDelay)}`}>
                            {altArrDelay > 0 ? `+${altArrDelay}m` : `${altArrDelay}m`}
                          </span>
                        )}
                        <span className="u-alt-delta">({altArrDeltaTxt})</span>
                      </span>
                      <span className="u-alt-right">
                        <span className={`u-ok-pill ${altOkTone}`}>
                          {alt.transfers === 0
                            ? 'Direct'
                            : alt.metrics?.prob_no_missed_transfer != null
                            ? pct(alt.metrics.prob_no_missed_transfer)
                            : `${alt.transfers} chg`}
                        </span>
                        <IconChevronRight size={16} />
                      </span>
                    </div>
                    <div className="u-alt-meta">
                      {altIsBest && (
                        <span className="badge badge-brand">
                          {alt.id === bestTradeoffId && <IconSparkle size={11} />}
                          <span>{alt.id === bestTradeoffId ? 'Best' : 'Window best'}</span>
                        </span>
                      )}
                      <span className="u-alt-dur">
                        {altDualDur ? `${fmtDur(altExpDur)} est` : fmtDur(altPlanDur)}
                      </span>
                      {altTrainChain && <span className="u-alt-chain">{altTrainChain}</span>}
                    </div>
                    {alt.transfers === 0 ? (
                      <span className="u-alt-trs">Direct · no changes</span>
                    ) : (
                      <span className="u-alt-trs">
                        {(alt.transfer_nodes || []).map((tn, idx) => {
                          const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
                          return (
                            <span key={tn.station_id + idx}>
                              {idx > 0 ? ' · ' : ''}
                              {shortHubName(tn.station_name)}{' '}
                              {tn.is_delayed_earlier_catch ? `~${fmtTransferSpan(buf)}*` : fmtTransferSpan(buf)}
                              {tn.catch_prob != null ? ` (${pct(tn.catch_prob)})` : ''}
                            </span>
                          );
                        })}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
});

function PlanBFallbackDrawer({
  id,
  primary,
  topFallback,
  splitIdx,
  matchedAlt,
  isPast,
  isBest,
  isGlobalBest,
  loading,
  onOpen,
}: {
  id: string;
  primary: ResilientItinerary;
  topFallback: TopFallback;
  splitIdx: number;
  matchedAlt: ResilientItinerary | null;
  isPast: boolean;
  isBest: boolean;
  isGlobalBest: boolean;
  loading: boolean;
  onOpen: (depId: string) => void;
}) {
  const effDep = itinEffDep(primary);
  const effArr = itinEffArr(primary);
  const planSchedArr = primary.has_delayed_earlier_catch
    ? Math.round(effArr)
    : primary.scheduled_arr_min;
  const incLeg = primary.legs?.[splitIdx];
  const stayOnBoard = isStayOnBoardFallback(incLeg, topFallback);
  const fbFirstLeg = topFallback.fallback_legs?.[0];
  const fbTrainRaw =
    (fbFirstLeg ? formatTrainLabel(fbFirstLeg.route_short) : '') ||
    formatTrainLabel(topFallback.next_route_short) ||
    'Fallback';
  const fbTitleTrain = stayOnBoard ? `stay on board ${fbTrainRaw}` : fbTrainRaw;

  const fbSchedArr =
    matchedAlt?.scheduled_arr_min ??
    topFallback.scheduled_final_arr_min ??
    Math.round(topFallback.expected_final_arr_min);
  const fbExpArr =
    matchedAlt?.metrics?.expected_arr_min != null
      ? Math.round(matchedAlt.metrics.expected_arr_min)
      : Math.round(topFallback.expected_final_arr_min);
  const slip = fbLaterMin(
    {
      scheduled_final_arr_min: fbSchedArr,
      later_than_plan_min: topFallback.later_than_plan_min,
    },
    planSchedArr
  );
  const slipPart =
    slip == null || slip === 0 ? '' : slip > 0 ? `, +${slip}m` : `, ${slip}m`;
  const showExpNote = Math.abs(fbExpArr - fbSchedArr) >= 2;

  const pillClr = isPast
    ? 'var(--muted)'
    : matchedAlt
    ? matchedAlt.transfers === 0
      ? 'var(--good)'
      : connectionOkColor(matchedAlt)
    : topFallback.catch_prob >= 0.8
    ? 'var(--good)'
    : topFallback.catch_prob >= 0.5
    ? 'var(--mid)'
    : 'var(--bad)';
  const pillTone = okToneClass(pillClr);
  const pillText = matchedAlt
    ? matchedAlt.transfers === 0
      ? 'Direct'
      : matchedAlt.metrics?.prob_no_missed_transfer != null
      ? `${pct(matchedAlt.metrics.prob_no_missed_transfer)} full`
      : `${matchedAlt.transfers} chg`
    : `${pct(topFallback.catch_prob)} catch`;

  const durText = matchedAlt
    ? fmtDur(Math.max(1, Math.round(itinPlanDur(matchedAlt))))
    : fmtDur(Math.max(1, Math.round(fbSchedArr - effDep)));

  const legChain = matchedAlt
    ? (matchedAlt.legs || [])
        .map((lg) => formatTrainLabel(lg.route_short, lg.train_cat))
        .filter(Boolean)
        .join(' → ')
    : (() => {
        const prefixEnd = Math.max(0, Math.min((primary.legs || []).length, stayOnBoard ? splitIdx : splitIdx + 1));
        const prefixNames = (primary.legs || [])
          .slice(0, prefixEnd)
          .map((lg) => formatTrainLabel(lg.route_short, lg.train_cat));
        const tailNames =
          topFallback.fallback_legs && topFallback.fallback_legs.length > 0
            ? topFallback.fallback_legs.map((fl) => formatTrainLabel(fl.route_short))
            : [fbTrainRaw];
        return [...prefixNames, ...tailNames].filter(Boolean).join(' → ');
      })();

  const detailParts: string[] = [durText];
  if (showExpNote) detailParts.push(`exp ~${fmtTime(fbExpArr)}`);
  if (legChain) detailParts.push(legChain);
  if (matchedAlt) {
    if ((matchedAlt.transfer_nodes || []).length > 0) {
      const xfers = matchedAlt.transfer_nodes
        .map((tn) => {
          const buf = tn.effective_buffer_min ?? tn.scheduled_buffer_min;
          const bufTxt = tn.is_delayed_earlier_catch ? `~${buf}m*` : `${buf}m`;
          const cpTxt = tn.catch_prob != null ? ` (${pct(tn.catch_prob)})` : '';
          return `${shortHubName(tn.station_name)} ${bufTxt}${cpTxt}`;
        })
        .join(' · ');
      detailParts.push(xfers);
    }
  } else {
    const splitTn = primary.transfer_nodes?.[splitIdx];
    if (splitTn) {
      const hub = shortHubName(splitTn.station_name);
      if (stayOnBoard) {
        detailParts.push(`stay on board at ${hub}`);
      } else {
        const walk = topFallback.walk_min ?? splitTn.min_transfer_min;
        detailParts.push(walk > 0 ? `${hub} ${walk}m walk` : hub);
      }
    }
  }
  const detailTail = detailParts.join(' · ');

  const content = (
    <>
      <div className="u-fb-drawer-top">
        <span className="u-fb-drawer-title">
          <strong>
            Plan B · {fbTitleTrain} ({fmtTime(fbSchedArr)}
            {slipPart})
          </strong>
          {isBest && (
            <span className="badge badge-brand">
              {isGlobalBest && <IconSparkle size={11} />}
              <span>{isGlobalBest ? 'Best' : 'Window best'}</span>
            </span>
          )}
        </span>
        <span className="u-fb-drawer-right">
          <span className={`u-ok-pill ${pillTone}`}>{pillText}</span>
          {matchedAlt && <IconChevronRight size={16} />}
        </span>
      </div>
      <div className="u-fb-drawer-tail">{detailTail}</div>
    </>
  );

  return (
    <div id={id} className="u-fb-drawer" role="region" aria-label="Plan B fallback details">
      {matchedAlt ? (
        <button
          type="button"
          className="u-fb-drawer-btn"
          data-testid="itinerary-fb-drawer-open"
          data-dep-id={matchedAlt.id}
          disabled={loading}
          onClick={() => {
            if (!loading) onOpen(matchedAlt.id);
          }}
        >
          {content}
        </button>
      ) : (
        <div className="u-fb-drawer-static" data-testid="itinerary-fb-drawer-static">
          {content}
        </div>
      )}
    </div>
  );
}
