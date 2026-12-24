import { delayTone, fmtTime } from '../utils';

interface LedgerTimeCellsProps {
  kind?: 'arr' | 'dep';
  schedMin: number;
  estDelayRaw: number;
  dbDelayRaw: number | null;
  canceled?: boolean;
  isSimulated?: boolean;
}

/** Shared DB (Sched + DB live) and Est columns for Panel 2 ledger rows. */
export function LedgerTimeCells({
  kind,
  schedMin,
  estDelayRaw,
  dbDelayRaw,
  canceled = false,
  isSimulated = false,
}: LedgerTimeCellsProps) {
  if (canceled) {
    return (
      <>
        <div className="ledger-db-cell">
          {kind && <span className="ledger-ev-kind">{kind}</span>}
          <div className="ledger-db-stack">
            <s className="ledger-time-sched">{fmtTime(schedMin)}</s>
          </div>
        </div>
        <div className="ledger-est-cell">
          <span className="ledger-est-delta is-bad">skip</span>
        </div>
      </>
    );
  }

  const dbD = dbDelayRaw != null ? Math.max(0, Math.round(dbDelayRaw)) : null;
  const estD = Math.max(0, Math.round(estDelayRaw));
  const estT = delayTone(estD);
  const agrees = dbD != null && Math.abs(estD - dbD) < 2;

  return (
    <>
      <div className="ledger-db-cell">
        {kind && <span className="ledger-ev-kind">{kind}</span>}
        <div className="ledger-db-stack">
          <span className="ledger-time-sched">{fmtTime(schedMin)}</span>
          {dbD != null && (
            <strong className={`ledger-time-db is-${delayTone(dbD)}`}>
              {fmtTime(schedMin + dbD)}
            </strong>
          )}
        </div>
      </div>
      <div className="ledger-est-cell">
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
              {estD === 0 ? '0m' : `+${estD}m`}
            </span>
          </>
        )}
      </div>
    </>
  );
}
