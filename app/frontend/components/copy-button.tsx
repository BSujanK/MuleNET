"use client";

import { useEffect, useRef, useState } from "react";

export function CopyButton({ value, kind }: { value: string | number; kind: "account" | "transaction" | "narrative" }) {
  const [feedback, setFeedback] = useState<"Copied" | "Copy failed" | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);

  async function copy() {
    clearTimeout(timer.current);
    try {
      await navigator.clipboard.writeText(String(value));
      setFeedback("Copied");
    } catch {
      setFeedback("Copy failed");
    }
    timer.current = setTimeout(() => setFeedback(null), 1500);
  }

  return (
    <span className="copy-wrap">
      <button className="copy-button" type="button" onClick={copy} aria-label={kind === "narrative" ? "Copy draft narrative" : `Copy ${kind} ${value}`}>
        <svg aria-hidden="true" viewBox="0 0 16 16">
          {feedback === "Copied" ? <path className="draw-tick" pathLength="1" d="m3 8 3 3 7-7" /> : (
            <><rect x="5" y="5" width="8" height="8" rx="1.5" /><path d="M3 10V4a1 1 0 0 1 1-1h6" /></>
          )}
        </svg>
      </button>
      <span className="copy-feedback" role="status">{feedback && <span>{feedback}</span>}</span>
    </span>
  );
}
