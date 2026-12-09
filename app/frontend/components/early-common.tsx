import Link from "next/link";
import { statusLabel } from "../lib/early";
import type { CaseStatus } from "../lib/types";
import { Status } from "./ui";

export function EarlyUnavailable() {
  return (
    <Status>
      Early-warning artifacts have not been built. Run <code className="mono">python -m ml.early.build &lt;artifacts&gt; &lt;data dir&gt;</code>.
    </Status>
  );
}

export function CaseStatusPill({ status }: { status: CaseStatus }) {
  return <span className="badge case-status" data-status={status}><i aria-hidden="true" />{statusLabel(status)}</span>;
}

export function EarlyRingLink({ id }: { id: number }) {
  return <Link className="nowrap" href={`/early/${id}`}>Ring <span className="mono">{id}</span></Link>;
}
