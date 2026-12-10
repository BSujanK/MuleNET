"use client";

import { useLayoutEffect, useRef } from "react";

const sized = new WeakMap<HTMLSelectElement, string>();
let context: CanvasRenderingContext2D | null | undefined;
let fontsLoaded = false;

function fit(select: HTMLSelectElement) {
  const options = [...select.options].map((option) => option.text.trim());
  const key = options.join("\n");
  if (sized.get(select) === key) return;
  context ??= document.createElement("canvas").getContext("2d");
  if (!context) return;
  sized.set(select, key);
  const style = getComputedStyle(select);
  context.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
  const text = (value: string) => context!.measureText(value).width;
  const { width, maxWidth } = select.style;
  select.style.minWidth = "";
  select.style.width = "max-content";
  select.style.maxWidth = "none";
  const chrome = select.getBoundingClientRect().width - text(select.selectedOptions[0]?.text.trim() ?? "");
  select.style.width = width;
  select.style.maxWidth = maxWidth;
  select.style.minWidth = `${Math.ceil(chrome + Math.max(0, ...options.map(text)))}px`;
}

/**
 * A customizable select (`appearance: base-select`) sizes itself to the chosen option, so picking a shorter one
 * would shift the controls beside it. Attach the returned ref to the element that holds the selects: after each
 * render (and so only after hydration) every select inside gets a minimum width that fits its longest option.
 */
export function useFitSelects<T extends HTMLElement>() {
  const root = useRef<T>(null);
  useLayoutEffect(() => {
    const element = root.current;
    if (!element || !globalThis.CSS?.supports("appearance", "base-select")) return;
    const fitAll = () => element.querySelectorAll("select").forEach(fit);
    fitAll();
    if (fontsLoaded) return;
    let live = true;
    void document.fonts.ready.then(() => {
      fontsLoaded = true;
      if (!live) return;
      element.querySelectorAll("select").forEach((select) => sized.delete(select));
      fitAll();
    });
    return () => { live = false; };
  });
  return root;
}
