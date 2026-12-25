import { rtFlashClass } from '../rtFlash';
import { delayTone, fmtTime } from '../utils';

interface LedgerTimeCellsProps {
  kind?: 'arr' | 'dep';
  schedMin: number;
  estDelayRaw: number;
  dbDelayRaw: number | null;
  canceled?: boolean;
  isSimulated?: boolean;
  flash?: boolean | number;
  flashDb?: boolean | number;
  flashEst?: boolean | number;
}

/** Shared DB (Sched + DB live) and Est columns for Panel 2 ledger rows. */
export function LedgerTimeCells({
  kind,
  schedMin,
  estDelayRaw,
  dbDelayRaw,
  canceled = false,
  isSimulated = false,
  flash = false,
  flashDb,
  flashEst,
}: LedgerTimeCellsProps) {
  const dbFlashCls = rtFlashClass(flashDb ?? flash);
  const estFlashCls = rtFlashClass(flashEst ?? flash);
  if (canceled) {
    return (
      <>
        <div className={`ledger-db-cell${dbFlashCls}`}>
          {kind && <span className="ledger-ev-kind">{kind}</span>}
          <div className="ledger-db-stack">
            <s className="ledger-time-sched">{fmtTime(schedMin)}</s>
            <span className="ledger-slot-spacer" aria-hidden="true">&nbsp;</span>
          </div>
        </div>
        <div className={`ledger-est-cell${estFlashCls}`}>
          <span className="ledger-est-delta is-bad">skip</span>
        </div>
      </>
    );
  }

  const dbD = dbDelayRaw != null ? Math.round(dbDelayRaw) || 0 : null;
  const estD = Math.round(estDelayRaw) || 0;
  const estT = delayTone(estD);
  const agrees = dbD != null && Math.abs(estD - dbD) < 2;

  return (
    <>
      <div className={`ledger-db-cell${dbFlashCls}`}>
        {kind && <span className="ledger-ev-kind">{kind}</span>}
        <div className="ledger-db-stack">
          <span className="ledger-time-sched">{fmtTime(schedMin)}</span>
          {dbD != null ? (
            <strong className={`ledger-time-db is-${delayTone(dbD)}`}>
              {fmtTime(schedMin + dbD)}
            </strong>
          ) : (
            <span className="ledger-slot-spacer" aria-hidden="true">&nbsp;</span>
          )}
        </div>
      </div>
      <div className={`ledger-est-cell${estFlashCls}`}>
        {agrees ? (
          <span className="sr-only">
            {isSimulated ? 'Our Est agrees with simulated delay' : 'Our Est agrees with DB live'}
          </span>
        ) : dbD == null && estD === 0 ? (
          <span className="ledger-time-nodata" aria-label="Matches schedule">—</span>
        ) : (
          <>
            <strong className={`ledger-est-time is-${estT}`}>
              ~{fmtTime(schedMin + estD)}
            </strong>
            <span className={`ledger-est-delta is-${estT}`}>
              {estD === 0 ? '0m' : estD < 0 ? `${estD}m` : `+${estD}m`}
            </span>
          </>
        )}
      </div>
    </>
  );
}
