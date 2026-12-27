// Draws a reading. The text comes from a model looking at a stranger's picture, so it is untrusted:
// every piece becomes a text node or one of a fixed set of elements made here. HTML in the reading is
// never passed on; an HTML table is taken apart and only its rows, cells and spans are rebuilt.

import { h } from "./ui.js";
import { fold, tokens } from "./search.js";
import { mathParts } from "./mathline.js";

const ENVIRONMENT = "(?:equation|align|aligned|gather|gathered|cases|array|split|[a-zA-Z]*matrix)\\*?";
const DISPLAY = new RegExp(`\\$\\$([\\s\\S]{1,4000}?)\\$\\$|\\\\\\[([\\s\\S]{1,4000}?)\\\\\\]|(\\\\begin\\{(${ENVIRONMENT})\\}[\\s\\S]{1,4000}?\\\\end\\{\\4\\})`, "g");
const HTML_TABLE = /<table\b[\s\S]*?(?:<\/table>|$)/gi;
// Only real tag names with well-formed attributes, because "a<b and c>d" is mathematics. Whatever this
// misses is shown as text, which is ugly but harmless.
const TAGS = /<\/?(?:p|div|span|b|i|u|em|strong|center|font|small|big|figure|figcaption|img|a|table|thead|tbody|tr|td|th|ul|ol|li|h[1-6]|hr|script|style|iframe|svg|object|embed|form|input|button|video|audio|link|meta|html|body|head|page_number|watermark|header|footer|signature|stamp|caption|col|colgroup|section|article)(?:\s+[\w:-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))*\s*\/?>/gi;
const ENTITIES = { amp: "&", lt: "<", gt: ">", quot: '"', nbsp: " ", "#39": "'" };

const clean = (s) => s
  .replace(/<(script|style)\b[\s\S]*?<\/\1>/gi, "")
  .replace(TAGS, "")
  .replace(/&(amp|lt|gt|quot|nbsp|#39);/g, (_, name) => ENTITIES[name]);

// A formula starts life as its own source and is typeset by math.js when KaTeX has loaded.
const tex = (source, display) =>
  h("span", { class: display ? "tex display" : "tex", "data-tex": source.trim(), "data-display": display ? "1" : null }, source.trim());

const INLINE = /\$\$([^$]{1,2000}?)\$\$|\\\[([\s\S]{1,2000}?)\\\]|\\\(([\s\S]{1,2000}?)\\\)|\$((?:\\.|[^$\\\n]){1,1000}?)\$(?!\d)|\*\*([^\n]{1,1000}?)\*\*|\*([^\s*][^*\n]{0,500}?)\*|`([^`\n]{1,500})`|(\[(?:unclear|illegible)\])|!\[([^\]\n]{0,300})\]\([^)\n]*\)|\[([^\]\n]{1,300})\]\([^)\n]*\)|<br\s*\/?>|\\([*_#$%&`~\[\](){}|.\-+!])/gi;

function inline(text, into, breaks = true) {
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > last) into.append(clean(text.slice(last, m.index)));
    last = m.index + m[0].length;
    const [whole, d1, d2, p, d, strong, em, code, unclear, alt, link, escaped] = m;
    if (d1 || d2) into.append(tex(d1 || d2, false));
    else if (p || d) into.append(tex(p || d, false));
    else if (strong) into.append(inline(strong, h("strong")));
    else if (em) into.append(inline(em, h("em")));
    else if (code) into.append(h("code", null, code));
    else if (unclear) into.append(h("span", { class: "unclear" }, unclear));
    else if (alt) into.append(clean(alt));          // a described picture keeps its description
    else if (link) into.append(clean(link));        // addresses in a reading are not followed
    else if (escaped) into.append(escaped);
    else if (/^<br/i.test(whole)) into.append(breaks ? h("br") : " ");
  }
  if (last < text.length) into.append(clean(text.slice(last)));
  return into;
}

function tableFrom(rows) {
  if (!rows.length) return null;
  const line = (row) => h("tr", null, row.map((c) =>
    inline(c.text, h(c.head ? "th" : "td", { colspan: c.colspan > 1 ? c.colspan : null, rowspan: c.rowspan > 1 ? c.rowspan : null }))));
  // Focusable, so a table wider than the phone can be scrolled from the keyboard.
  return h("div", { class: "table", tabindex: "0", role: "group" }, h("table", null, h("tbody", null, rows.map(line))));
}

function htmlTableRows(source) {
  // DOMParser builds an inert document: nothing in it runs or loads.
  const doc = new DOMParser().parseFromString(source, "text/html");
  doc.querySelectorAll("script, style, template").forEach((el) => el.remove()); // their text is not writing
  const span = (cell, name) => Math.min(20, Math.max(1, parseInt(cell.getAttribute(name), 10) || 1));
  return [...doc.querySelectorAll("tr")].slice(0, 200).map((tr) => [...tr.children]
    .filter((c) => c.tagName === "TD" || c.tagName === "TH").slice(0, 40)
    .map((c) => ({ text: c.textContent.trim(), head: c.tagName === "TH", colspan: span(c, "colspan"), rowspan: span(c, "rowspan") })))
    .filter((r) => r.length);
}

const isRow = (line) => /^\s*\|.*\|\s*$/.test(line);
const isRule = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);

function pipeCells(line) {
  // A bar inside a formula, as in $P(A|B)$, does not end the cell.
  const cells = [];
  let cell = "", math = false;
  const body = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  for (let i = 0; i < body.length; i++) {
    if (body[i] === "\\" && i + 1 < body.length) { cell += body[i] + body[++i]; continue; }
    if (body[i] === "$") math = !math;
    if (body[i] === "|" && !math) { cells.push(cell); cell = ""; } else cell += body[i];
  }
  return [...cells, cell].map((c) => c.trim());
}

// Splits a reading into simple blocks. Both the full page and the short excerpt are drawn from these.
function blocks(md) {
  const out = [];
  const kept = [];
  const keep = (block) => `\n\u0001${kept.push(block) - 1}\u0001\n`;
  const source = md.replace(/\r\n?/g, "\n").replace(/\u0001/g, "")
    .replace(/^```[^\n]*\n([\s\S]*?)^```\s*$/gm, (_, body) => keep({ kind: "code", text: body.replace(/\n$/, "") }))
    .replace(HTML_TABLE, (t) => keep({ kind: "table", rows: htmlTableRows(t) }))
    .replace(DISPLAY, (whole, a, b, c, _env, at, all) => {
      // $$x$$ in the middle of a table row or a sentence stays where it is.
      const before = all.slice(all.lastIndexOf("\n", at - 1) + 1, at).trim();
      return before && !c ? whole : keep({ kind: "math", text: a || b || c });
    });

  const lines = source.split("\n");
  let paragraph = [];
  const flush = () => { if (paragraph.length) out.push({ kind: "text", lines: paragraph }); paragraph = []; };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    let m;
    if ((m = /^\u0001(\d+)\u0001$/.exec(line.trim()))) { flush(); out.push(kept[+m[1]]); }
    else if (!line.trim()) flush();
    else if ((m = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*$/.exec(line))) { flush(); out.push({ kind: "heading", level: m[1].length, text: m[2] }); }
    else if (isRow(line)) {
      flush();
      const rows = [];
      let head = -1;
      for (; i < lines.length && isRow(lines[i]); i++) {
        if (isRule(lines[i])) head = rows.length - 1;
        else rows.push(pipeCells(lines[i]));
      }
      i--;
      out.push({ kind: "table", rows: rows.map((r, n) => r.map((text) => ({ text, head: n <= head, colspan: 1, rowspan: 1 }))) });
    }
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); out.push({ kind: "rule" }); }
    else if ((m = /^(\s*)([-*+•]|\d{1,3}[.)])\s+(.*)$/.exec(line))) {
      flush();
      const ordered = /\d/.test(m[2]);
      const items = [];
      let start = parseInt(m[2], 10) || 1;
      for (; i < lines.length; i++) {
        const item = /^(\s*)([-*+•]|\d{1,3}[.)])\s+(.*)$/.exec(lines[i]);
        if (item) items.push({ depth: Math.min(4, Math.floor(item[1].length / 2)), text: item[3] });
        else if (items.length && /^\s+\S/.test(lines[i])) items[items.length - 1].text += " " + lines[i].trim();
        else break;
      }
      i--;
      out.push({ kind: "list", ordered, start, items });
    }
    else paragraph.push(line.trim());
  }
  flush();
  return out;
}

export function render(md) {
  const root = h("div", { class: "reading" });
  for (const b of blocks(md)) {
    // The page already has its own h1 and h2, so a board's headings start at h3.
    if (b.kind === "heading") root.append(inline(b.text, h(b.level <= 2 ? "h3" : "h4")));
    else if (b.kind === "math") root.append(h("div", { class: "math", tabindex: "0" }, tex(b.text, true)));
    else if (b.kind === "code") root.append(h("pre", { tabindex: "0" }, b.text));
    else if (b.kind === "rule") root.append(h("hr"));
    else if (b.kind === "table") { const table = tableFrom(b.rows); if (table) root.append(table); }
    else if (b.kind === "list") root.append(h(b.ordered ? "ol" : "ul", { start: b.ordered && b.start !== 1 ? b.start : null },
      b.items.map((i) => inline(i.text, h("li", i.depth ? { style: { "margin-left": `${i.depth * 1.2}em` } } : null)))));
    else {
      const p = h("p");
      // A new line on the board is a new line here.
      b.lines.forEach((line, n) => { if (n) p.append(h("br")); inline(line, p); });
      root.append(p);
    }
  }
  return root;
}

// A line the checker copied. It may hold LaTeX between marks, bare LaTeX, or mathematics as people type it.
export function copiedLine(text) {
  const root = h("mark");
  text.split("\n").forEach((line, n) => {
    if (n) root.append("\n");
    if (/\$[^$]+\$|\\\(|\\\[/.test(line)) inline(line, root);
    else for (const p of mathParts(line)) {
      if ("text" in p) { root.append(p.text); continue; }
      const el = tex(p.tex, false);
      el.dataset.raw = el.textContent = p.raw;
      root.append(el);
    }
  });
  return root;
}

// The same reading as one run of text, for the two or three lines of an index entry.
export function flow(md, into = h("span")) {
  let first = true;
  const part = (draw) => { if (!first) into.append(h("span", { class: "gap" }, " ")); first = false; draw(); };
  for (const b of blocks(md)) {
    if (b.kind === "math") part(() => into.append(tex(b.text, false)));
    else if (b.kind === "code") part(() => into.append(b.text));
    else if (b.kind === "heading") part(() => inline(b.text, into, false));
    else if (b.kind === "list") b.items.forEach((i) => part(() => inline(i.text, into, false)));
    else if (b.kind === "table") b.rows.forEach((r) => part(() => r.filter((c) => c.text).forEach((c, n) => { if (n) into.append(" | "); inline(c.text, into, false); })));
    else if (b.kind === "text") part(() => b.lines.forEach((l, n) => { if (n) into.append(" "); inline(l, into, false); }));
  }
  return into;
}

const SIGNS = { neq: "≠", ne: "≠", leq: "≤", geq: "≥", times: "×", cdot: "·", infty: "∞", int: "∫", sum: "∑", mid: "|", to: "→",
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", theta: "θ", lambda: "λ", mu: "μ", pi: "π", rho: "ρ", sigma: "σ", tau: "τ", phi: "φ", omega: "ω", Delta: "Δ", Lambda: "Λ", Sigma: "Σ", Omega: "Ω" };
const PLAIN = { frac: "", left: "", right: "", quad: "", qquad: "", text: "", mathrm: "", mathbf: "", mathbb: "", begin: "", end: "" };

// First line of a reading as bare words, for labels and alt text.
export function firstLine(md, limit = 80) {
  const line = md.split("\n").map((l) => clean(l.replace(/<[^>]*>/g, " "))
    .replace(/^[\s#>*+•|-]+/, "").replace(/\\([a-zA-Z]+)\*?/g, (_, c) => ` ${SIGNS[c] ?? PLAIN[c] ?? c} `).replace(/\\[,;:! ]/g, " ").replace(/[$*`{}|\\]/g, " ").replace(/\s+/g, " ").trim())
    .find((l) => /[\p{L}\p{N}]/u.test(l)) || "";
  return line.length > limit ? line.slice(0, line.lastIndexOf(" ", limit) > 20 ? line.lastIndexOf(" ", limit) : limit) + "…" : line;
}

// Puts the marker on matched words. `hits` are folded words, already widened to full words.
export function mark(root, hits) {
  if (!hits.size) return;
  const long = [...hits].filter((w) => w.length > 1 || /[^a-z]/.test(w));
  const words = new Set(long);
  // A formula is marked whole: its letters are drawn by KaTeX and cannot be marked one at a time.
  for (const el of root.querySelectorAll(".tex")) {
    const inside = new Set(tokens(el.dataset.tex));
    if (long.length ? long.some((w) => inside.has(w)) : [...hits].every((w) => inside.has(w))) el.classList.add("hit");
  }
  if (!words.size) return;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.parentElement.closest(".tex, mark") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  });
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const text = node.data, parts = [];
    let last = 0;
    for (const m of text.matchAll(/\d+(?:\.\d+)?|[\p{L}\p{M}\u200c\u200d]+/gu)) {
      if (!words.has(fold(m[0]))) continue;
      parts.push(text.slice(last, m.index), h("mark", null, m[0]));
      last = m.index + m[0].length;
    }
    if (parts.length) node.replaceWith(...parts, text.slice(last));
  }
}
