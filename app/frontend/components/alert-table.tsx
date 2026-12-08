"use client";

import { useEffect, useRef, useState } from "react";
import { decimal, modelName, timestamp } from "../lib/format";
import { useApi, useCursorList } from "../lib/use-api";
import { AlertFilters } from "./alert-filters";
import { Pagination } from "./pagination";
import { AccountLink, Label, Risk, Status, Table, TableTimestamp } from "./ui";

function TransactionPanel({ id, close }: { id: number; close: () => void }) {
  const { result, retry } = useApi(`/transactions/${id}` as const);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), [id]);
  const tx = result?.ok ? result.data : null;

  return (
    <aside
      className="glow-panel light-coral panel transaction-panel"
      aria-labelledby="transaction-heading"
      onKeyDown={(event) => { if (event.key === "Escape") close(); }}
    >
      <div className="section-heading panel-heading">
        <h2 ref={heading} tabIndex={-1} id="transaction-heading">Transaction <span className="mono">{id}</span></h2>
        <button type="button" onClick={close}>Close</button>
      </div>
      {!result ? <Status kind="loading">Loading transaction…</Status> : !result.ok ? (
        <Status kind="error" retry={retry}>{result.message}</Status>
      ) : tx && (
        <>
          <dl className="detail-facts">
            <div><dt>From</dt><dd><AccountLink id={`${tx.from_bank}:${tx.from_acct}`} /></dd></div>
            <div><dt>To</dt><dd><AccountLink id={`${tx.to_bank}:${tx.to_acct}`} /></dd></div>
            <div><dt>Time (UTC)</dt><dd className="mono">{timestamp(tx.ts)}</dd></div>
            <div><dt>Paid</dt><dd><span className="mono">{decimal(tx.amount_paid)}</span> {tx.pay_cur}</dd></div>
            <div><dt>Received</dt><dd><span className="mono">{decimal(tx.amount_recv)}</span> {tx.recv_cur}</dd></div>
            <div><dt>Format</dt><dd>{tx.pay_format}</dd></div>
            <div><dt>Label</dt><dd><Label value={tx.is_laundering} /></dd></div>
            <div><dt>Test window</dt><dd>{tx.in_tail ? "Tail" : "Before tail cutoff"}</dd></div>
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
      )}
    </aside>
  );
}

export function AlertTable({
  models, defaultModel, formats,
}: { models: string[]; defaultModel: string; formats: string[] }) {
  const { result, retry, pagination, updateFilters } = useCursorList("/transactions", {
    model: defaultModel, flagged: "threshold", sort: "prob",
  });
  const [selected, setSelected] = useState<number | null>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const items = result?.ok ? result.data.items : [];

  function close() {
    setSelected(null);
    trigger.current?.focus();
  }

  return (
    <div className="glow-panel light-coral panel">
      <AlertFilters models={models} defaultModel={defaultModel} formats={formats} onApply={(filters) => {
        setSelected(null);
        updateFilters(filters);
      }} />
      <div className={`table-layout${selected !== null ? " with-panel" : ""}`}>
        <div className="results">
          {!result ? <Status kind="loading">Loading alerts…</Status> : !result.ok ? (
            <Status kind="error" retry={retry}>{result.message}</Status>
          ) : !items.length ? <Status>No flagged transactions match these filters.</Status> : (
            <Table label="Flagged transactions">
              <thead><tr>
                <th scope="col">Transaction</th><th scope="col" className="numeric">Probability</th><th scope="col">Time (UTC)</th>
                <th scope="col">From</th><th scope="col">To</th><th scope="col" className="numeric">Amount paid</th>
                <th scope="col">Format</th><th scope="col">Label</th>
              </tr></thead>
              <tbody>{items.map((tx) => (
                <tr key={tx.edge_id} className={selected === tx.edge_id ? "selected-row" : undefined}>
                  <th scope="row"><button
                    type="button" className="text-button mono" aria-label={`Transaction ${tx.edge_id}`}
                    aria-pressed={selected === tx.edge_id}
                    onClick={(event) => { trigger.current = event.currentTarget; setSelected(tx.edge_id); }}
                  >{tx.edge_id}</button></th>
                  <td className="numeric"><Risk value={tx.prob} /></td>
                  <td><TableTimestamp value={tx.ts} /></td>
                  <td><AccountLink id={`${tx.from_bank}:${tx.from_acct}`} /></td>
                  <td><AccountLink id={`${tx.to_bank}:${tx.to_acct}`} /></td>
                  <td className="numeric nowrap">{decimal(tx.amount_paid)} <span className="unit">{tx.pay_cur}</span></td>
                  <td>{tx.pay_format}</td><td><Label value={tx.is_laundering} /></td>
                </tr>
              ))}</tbody>
            </Table>
          )}
          <Pagination
            {...pagination} size={result?.ok ? items.length : undefined}
            previous={() => { setSelected(null); pagination.previous(); }}
            next={() => { setSelected(null); pagination.next(); }}
          />
        </div>
        {selected !== null && <TransactionPanel id={selected} close={close} />}
      </div>
    </div>
  );
}
