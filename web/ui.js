// Small helpers shared by every screen.

import { t } from "./strings.js";

// Builds a DOM element. Text always goes in as text nodes, never as HTML: the readings are model
// output, so nothing on this site is ever assigned to innerHTML.
export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "style") for (const [p, v] of Object.entries(value)) el.style.setProperty(p, v);
    else el.setAttribute(key, value === true ? "" : value);
  }
  add(el, children);
  return el;
}

function add(el, children) {
  for (const child of children) {
    if (Array.isArray(child)) add(el, child);
    else if (child !== null && child !== undefined && child !== false) el.append(child);
  }
}

// One line of the index: a term, a row of dots, a place.
export const line = (term, place, extra = "") => h("span", { class: `line ${extra}`.trim() },
  h("span", { class: "words" }, term), h("span", { class: "cite" }, h("span", { class: "place" }, place)));

// Whose lecture it is. The catalogue explains one institute in brackets; the lecture's page has it whole.
export const credit = (l) => joinNames([l.lec_id.startsWith("fx-") ? "" : "NPTEL", l.professor, (l.institute || "").replace(/ \(.*$/, "")].filter(Boolean));

export const youtubeAt = (l, seconds) => `https://www.youtube.com/watch?v=${encodeURIComponent(l.youtube_id)}&t=${Math.floor(seconds)}s`;

// A message a student can send to a friend: which lecture, which minute, and the video at that second.
export const shareLink = (l, seconds) => l.own || !l.youtube_id ? null : h("a", {
  class: "share", target: "_blank", rel: "noopener noreferrer", "aria-label": `${t("shareLabel")}: ${l.title}, ${clock(seconds)}`,
  href: `https://wa.me/?text=${encodeURIComponent(`${l.title} (NPTEL, ${l.course}), ${clock(seconds)}\n${youtubeAt(l, seconds)}`)}`,
}, t("share"));

const two = (n) => String(n).padStart(2, "0");

// 31:42, or 1:02:09 past the hour, the way the video player writes it.
export function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(s / 3600), minutes = Math.floor((s % 3600) / 60);
  return hours ? `${hours}:${two(minutes)}:${two(s % 60)}` : `${two(minutes)}:${two(s % 60)}`;
}

export function bytes(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} KB`;
}

// Names for the reader values the pipeline writes. An unknown value is shown exactly as it is, so a
// new or a placeholder reader can never be mistaken for one of these.
const READERS = { "patram-1.5": "Patram 1.5", tesseract: "Tesseract", captions: () => t("captions") };
export function readerName(reader) {
  const known = READERS[reader];
  return typeof known === "function" ? known() : known || reader;
}

export function joinNames(names) {
  return names.join(", ");
}

export function setTitle(text) {
  document.title = text ? `${text} · Shyampatt` : "Shyampatt";
}
