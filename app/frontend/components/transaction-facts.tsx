import { decimal, modelName, timestamp } from "../lib/format";
import type { TransactionDetail } from "../lib/types";
import { AccountLink, Label, Risk, Status } from "./ui";

export function TransactionFacts({ transaction: tx }: { transaction: TransactionDetail }) {
  return (
    <>
      <dl className="detail-facts">
        <div><dt>From</dt><dd><AccountLink id={`${tx.from_bank}:${tx.from_acct}`} copy /></dd></div>
        <div><dt>To</dt><dd><AccountLink id={`${tx.to_bank}:${tx.to_acct}`} copy /></dd></div>
        <div><dt>Time (UTC)</dt><dd className="mono">{timestamp(tx.ts)}</dd></div>
        <div><dt>Paid</dt><dd><span className="mono">{decimal(tx.amount_paid)}</span> {tx.pay_cur}</dd></div>
        <div><dt>Received</dt><dd><span className="mono">{decimal(tx.amount_recv)}</span> {tx.recv_cur}</dd></div>
        <div><dt>Format</dt><dd>{tx.pay_format}</dd></div>
        <div><dt>Label</dt><dd><Label value={tx.is_laundering} /></dd></div>
        <div><dt>Test window</dt><dd>{tx.split === "test" ? (tx.in_tail ? "Tail" : "Before tail cutoff") : "Outside test window"}</dd></div>
      </dl>
      <h3>Model scores</h3>
      {tx.scores.length ? (
        <ul className="score-list">
          {tx.scores.map((score) => (
            <li key={score.model}>
              <div><strong>{modelName(score.model)}</strong><Risk value={score.prob} /></div>
              <small>{[score.flagged && "Threshold", score.flagged_b01 && "Top 0.1%"].filter(Boolean).join(" · ") || "Unflagged"}</small>
            </li>
          ))}
        </ul>
      ) : <Status>No model scores for this transaction.</Status>}
    </>
  );
}
