// Typesets formulas. KaTeX is 350 KB with its fonts, so it is fetched the first time a formula is
// actually on the screen. Until then, and if it never arrives, the formula's source is shown.

import { h } from "./ui.js";

let loading = null;

function load() {
  return (loading ??= new Promise((done, fail) => {
    document.head.append(h("link", { rel: "stylesheet", href: "vendor/katex/katex.min.css" }));
    document.head.append(h("script", { src: "vendor/katex/katex.min.js", onload: done, onerror: () => { loading = null; fail(new Error("KaTeX")); } }));
  }));
}

function draw(el) {
  const source = el.dataset.tex;
  // KaTeX refuses an equation number inside a line of text, so there it becomes plain brackets.
  const tex = el.dataset.display === "1" ? source : source.replace(/\\tag\*?\{([^{}]*)\}/g, "\\quad (\\text{$1})");
  try {
    // trust: false refuses \href, \includegraphics and raw HTML; the limits stop a runaway macro.
    window.katex.render(tex, el, {
      displayMode: el.dataset.display === "1", throwOnError: true, trust: false, strict: "ignore",
      maxSize: 20, maxExpand: 200, output: "htmlAndMathml",
    });
    el.classList.add("set");
  } catch {
    // Models do write broken LaTeX. Showing what it wrote is more honest than an error message.
    el.textContent = el.dataset.raw ?? source;
    el.classList.add("unset");
  }
}

export function typeset(root) {
  const waiting = root.querySelectorAll(".tex:not(.set):not(.unset)");
  if (!waiting.length) return;
  if (window.katex) waiting.forEach(draw);
  else load().then(() => waiting.forEach((el) => { if (!el.classList.contains("set")) draw(el); }), () => {});
}
