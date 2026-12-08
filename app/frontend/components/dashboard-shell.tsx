"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  createContext, useContext, useEffect, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode,
} from "react";
import { getApi } from "../lib/api";
import { count, modelName, timestamp } from "../lib/format";
import type { Metrics, SearchMatch } from "../lib/types";
import { Navigation } from "./navigation";

const DashboardContext = createContext<{
  model: string;
  confirmModel: (model: string) => void;
  meta: string | null;
  selectModel: (model: string) => void;
  models: string[];
} | null>(null);

export const useDashboard = () => useContext(DashboardContext);

const modelOrder = ["multi_pna_eu", "mega_pna", "mega_pna_ens", "gbt_baseline"];
const shortModel = (model: string) => model === "mega_pna_ens" ? "Ensemble" : modelName(model);

// Cards pick up a light that follows the pointer and tilt toward it. Wide cards tilt less, so a full-width
// table only leans slightly; the ring graph card stays flat because its canvas maps clicks by position.
function followPointer(event: PointerEvent<HTMLElement>, last: { current: HTMLElement | null }) {
  const panel = (event.target as Element).closest<HTMLElement>(".glow-panel");
  if (last.current && last.current !== panel) settle(last.current);
  last.current = panel;
  if (!panel || event.pointerType !== "mouse") return;
  const box = panel.getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width;
  const y = (event.clientY - box.top) / box.height;
  panel.style.setProperty("--mx", `${x * 100}%`);
  panel.style.setProperty("--my", `${y * 100}%`);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || panel.querySelector(".graph-frame")) return;
  clearTimeout(flatten.get(panel));
  panel.classList.add("tilting");
  panel.style.setProperty("--ry", `${(x - .5) * 9 * Math.min(1, 340 / box.width)}deg`);
  panel.style.setProperty("--rx", `${(.5 - y) * 7 * Math.min(1, 300 / box.height)}deg`);
}

// After the card has eased back to level, drop the 3D layer so its text renders crisp again.
const flatten = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();

function settle(panel: HTMLElement) {
  panel.style.setProperty("--rx", "0deg");
  panel.style.setProperty("--ry", "0deg");
  clearTimeout(flatten.get(panel));
  flatten.set(panel, setTimeout(() => panel.classList.remove("tilting"), 560));
}

export function DashboardShell({ children, metrics, start, end }: {
  children: ReactNode;
  metrics: Metrics | null;
  start: number | null;
  end: number | null;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const defaultModel = metrics?.default_model ?? "";
  const [model, setModel] = useState(defaultModel);
  const [toast, setToast] = useState<{ model: string; id: number } | null>(null);
  const pending = useRef<string | null>(null);
  const toastId = useRef(0);
  const lastPanel = useRef<HTMLElement | null>(null);
  const modelRuns = metrics?.models[defaultModel]?.runs;
  const runs = defaultModel === "mega_pna_ens" && !modelRuns?.length ? metrics?.models.mega_pna?.runs : modelRuns;
  const complete = runs?.filter((run) => run.status === "complete").length ?? 0;
  const truncated = runs?.filter((run) => run.status === "truncated").length ?? 0;
  const window = start === null || end === null ? null : `Test window ${timestamp(start).slice(0, 10)} – ${timestamp(end).slice(0, 10)}`;
  const meta = metrics ? [window, `default ${modelName(defaultModel)}`].filter(Boolean).join(" · ") : window;

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), 3000);
    return () => clearTimeout(timer);
  }, [toast]);

  function selectModel(next: string) {
    if (next !== model) {
      pending.current = next;
      setModel(next);
    }
    if (pathname !== "/") router.push("/");
  }

  function confirmModel(loaded: string) {
    if (pending.current !== loaded) return;
    pending.current = null;
    setToast({ model: loaded, id: ++toastId.current });
  }

  return (
    <DashboardContext.Provider value={{
      model, confirmModel, meta, selectModel, models: modelOrder.filter((id) => metrics?.models[id]),
    }}>
      <div className="shell">
        <Navigation>
          <div className="rail-bottom">
            {metrics && (
              <div className="rail-footer">
                <span>Default model</span><strong>{modelName(defaultModel)}</strong>
                {runs && runs.length > 0 ? <>
                  <span>{count(complete)} of {count(runs.length)} seeds complete</span>
                  {truncated > 0 && <span>{count(truncated)} stopped at the time limit</span>}
                  <progress aria-label="Complete seeds" max={runs.length} value={complete} />
                </> : <span>No runs recorded</span>}
              </div>
            )}
            <div className="rail-profile">
              <span className="avatar" aria-hidden="true">HI</span>
              <span><strong>AMLworld HI-Small</strong><small>Test window</small></span>
            </div>
          </div>
        </Navigation>
        <main id="main" className="workspace" tabIndex={-1}
          onPointerMove={(event) => followPointer(event, lastPanel)}
          onPointerLeave={() => { if (lastPanel.current) settle(lastPanel.current); lastPanel.current = null; }}>
          {children}
        </main>
      </div>
      <div className="toast-region" role="status">
        {toast && <div className="model-toast" key={toast.id}>
          <svg aria-hidden="true" viewBox="0 0 20 20"><circle cx="10" cy="10" r="7" /><circle cx="10" cy="10" r="7" pathLength="1" /></svg>
          Showing {modelName(toast.model)}
        </div>}
      </div>
    </DashboardContext.Provider>
  );
}

export function HeaderControls() {
  const dashboard = useDashboard();
  if (!dashboard) return null;
  const { models, model, selectModel } = dashboard;
  const pill = { "--active": Math.max(0, models.indexOf(model)), "--options": models.length } as CSSProperties;
  return (
    <div className="header-controls">
      <Link className="header-model" href="/model">
        <svg aria-hidden="true" viewBox="0 0 16 16"><rect x="3" y="3" width="10" height="10" rx="2" /><path d="M6 1v4m4 6v4M1 6h4m6 4h4" /></svg>
        Model card
      </Link>
      <DashboardSearch />
      {models.length > 0 && (
        <div className="model-switch" role="group" aria-label="Overview model" style={pill}>
          <span className="model-pill" aria-hidden="true" />
          {models.map((id) => (
            <button type="button" key={id} aria-pressed={id === model} onClick={() => selectModel(id)}>
              {shortModel(id)}
            </button>
          ))}
        </div>
      )}
      <span className="avatar header-avatar" aria-hidden="true">MN</span>
    </div>
  );
}

function matchHref(match: SearchMatch) {
  return `/${match.kind === "account" ? "accounts" : "transactions"}/${encodeURIComponent(match.id)}`;
}

function DashboardSearch() {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [response, setResponse] = useState<{ term: string; matches: SearchMatch[]; error?: string }>();
  const input = useRef<HTMLInputElement>(null);
  const options = useRef<HTMLUListElement>(null);
  const term = query.trim();
  const result = response?.term === term ? response : undefined;
  const matches = result?.matches ?? [];

  useEffect(() => {
    if (!open || !term) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      const result = await getApi("/search", new URLSearchParams({ q: term }).toString(), controller.signal);
      if (!controller.signal.aborted) setResponse(result.ok
        ? { term, matches: result.data }
        : { term, matches: [], error: result.message });
    }, 180);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [open, term]);

  function close() {
    setOpen(false);
    setQuery("");
    setResponse(undefined);
  }

  return (
    <form
      className="dashboard-search" role="search" aria-label="Find an account or transaction"
      onSubmit={(event) => {
        event.preventDefault();
        if (open && matches[0]) {
          router.push(matchHref(matches[0]));
          close();
        }
      }}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          input.current?.focus();
          setOpen(false);
        }
        if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
        const links = Array.from(options.current?.querySelectorAll("a") ?? []);
        if (!links.length) return;
        event.preventDefault();
        const index = links.indexOf(document.activeElement as HTMLAnchorElement);
        const next = event.key === "ArrowDown" ? index + 1 : index - 1;
        if (next >= 0 && next < links.length) links[next].focus();
        else if (event.key === "ArrowUp") input.current?.focus();
      }}
    >
      <svg aria-hidden="true" viewBox="0 0 16 16"><circle cx="7" cy="7" r="4" /><path d="m10 10 3 3" /></svg>
      <input ref={input} value={query} type="search" maxLength={128} autoComplete="off"
        aria-label="Search accounts or transactions" placeholder="Search accounts or IDs…"
        onFocus={() => setOpen(true)} onChange={(event) => { setOpen(true); setQuery(event.target.value); }} />
      {open && term && <div className="search-results" key={term}>
        <div role="status" className={result && !matches.length ? "search-hint" : "sr-only"}>
          {!result ? "Searching…" : result.error ?? (matches.length
            ? `${matches.length} ${matches.length === 1 ? "match" : "matches"}`
            : "No account or transaction matches")}
        </div>
        {matches.length > 0 && <ul ref={options} aria-label="Search results">
          {matches.map((match) => (
            <li key={`${match.kind}:${match.id}`}>
              <Link href={matchHref(match)} onClick={close}>
                <span>{match.kind === "account" ? "Account" : "Transaction"}</span><strong className="mono">{match.id}</strong>
              </Link>
            </li>
          ))}
        </ul>}
      </div>}
    </form>
  );
}
