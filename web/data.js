// The collection, and the one place that talks to the server.

import { WordIndex, boardKey, isFormula, sameQuestion } from "./search.js";
import { firstLine } from "./markdown.js";

export const store = {
  corpus: null,          // {lectures, stats, examples}
  lectures: new Map(),   // lec id -> lecture, with .n, its place in the collection
  moments: new Map(),    // moment id -> moment
  boards: new Map(),     // "lec:kf" -> every board moment that can be read on that keyframe, in order
  notes: new Map(),      // "lec:kf" -> the same moments, each under one keyframe only (its fullest)
  spoken: new Map(),     // lec id -> spoken moments in time order
  checked: new Map(),    // question -> what the second look answered, for the few looked at in advance
  tests: [],             // the same as a list
  checker: "",           // the model that did the looking
  index: new WordIndex(),
  ready: null,           // resolves when the moments are searchable
  indexed: false,
};

async function json(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function register(m) {
  store.moments.set(m.id, m);
  if (m.source === "speech") {
    if (!store.spoken.has(m.lec)) store.spoken.set(m.lec, []);
    store.spoken.get(m.lec).push(m);
  } else {
    // A line stays on the board while more is written under it: `kfs` lists every keyframe that shows it.
    for (const kf of new Set([...(m.kfs || []), m.kf])) push(store.boards, boardKey(m.lec, kf), m);
    push(store.notes, boardKey(m.lec, m.kf), m);
  }
}
function push(map, key, m) { if (map.has(key)) map.get(key).push(m); else map.set(key, [m]); }

// Slides that build up are separate states that all last until the slide changes, so their times
// overlap. `end` is when the next state takes over; the wall and the captions use it.
function settle(lecture) {
  lecture.states.forEach((s, i, all) => {
    const next = all[i + 1]?.t0 ?? lecture.duration_s;
    s.end = Math.max(s.t0 + 0.5, Math.min(s.t1, next));
  });
}

// The corpus (small) draws the page; the moments (large) arrive behind it.
export async function loadCorpus() {
  const moments = json("data/moments.json");
  moments.catch(() => {});  // reported through store.ready, not as an unhandled error
  // Without this file nothing is ever shown as checked; the search itself does not need it.
  const checked = json("data/checked.json").catch(() => ({ questions: [] }));
  store.corpus = await json("data/corpus.json");
  const { questions, checker, key_checked_by_a_person } = await checked;
  store.checker = checker || "";
  store.keyChecked = key_checked_by_a_person;
  store.tests = questions;
  for (const q of questions) store.checked.set(sameQuestion(q.question), q);
  store.corpus.lectures.forEach((l, i) => {
    settle(l);
    // The lecture's number in its own course; its place in this collection only if that is unknown.
    store.lectures.set(l.lec_id, Object.assign(l, { n: l.no || i + 1 }));
  });
  store.ready = moments.then(async (list) => {
    list.forEach(register);
    await store.index.addAll(list);
    store.indexed = true;
  });
  store.ready.catch(() => {});
}

export const lectureCode = (l) => `L${String(l.n).padStart(2, "0")}`;
export const frameUrl = (lec, state) => state.url || `frames/${lec}/${state.file}`;
// Spoken passages carry no keyframe; they belong to the board that was up when they began.
export const stateOf = (lecture, m) => m.kf == null
  ? lecture.states.findLast((s) => s.t0 <= m.t0) || lecture.states[0]
  : lecture.states.find((s) => s.kf === m.kf);

// The line a board is known by: its heading if one was read, else its first line.
export function headline(lec, kf) {
  const blocks = store.boards.get(boardKey(lec, kf)) || [];
  const m = blocks.find((b) => b.kind === "heading") || blocks[0];
  return m ? firstLine(m.md) : "";
}

export const formulasOn = (lec, kf) => (store.boards.get(boardKey(lec, kf)) || []).filter(isFormula);

// ---------------------------------------------------------------- server

export const API = String(window.SHYAMPATT_API || "").replace(/\/+$/, "");

async function call(path, options = {}, timeout = 8000) {
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), timeout);
  options.signal?.addEventListener("abort", () => stop.abort());
  try {
    const r = await fetch(API + path, { ...options, signal: stop.signal });
    const got = await r.json().catch(() => ({}));
    // The server says why it refused ("reader_asleep", "daily_cap", "rate_limited"); screens show it.
    if (!r.ok) throw Object.assign(new Error(String(r.status)), { reason: got.status || "failed" });
    return got;
  } finally { clearTimeout(timer); }
}

export const api = {
  search: (q, signal) => call(`/api/search?q=${encodeURIComponent(q)}&k=10`, { signal }),
  // Reading a frame again takes seconds, and longer when the GPU has just woken.
  ask: (q, ids) => call("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ q, moment_ids: ids.slice(0, 4) }) }, 120000),
  read: (file) => { const body = new FormData(); body.append("image", file); return call("/api/read", { method: "POST", body }, 300000); },
  // {reader: "awake" | "waking" | "asleep", ...}
  health: () => call("/api/health", {}, 6000),
};

// ---------------------------------------------------------------- the visitor's own pictures

// Kept in memory only: they join the search as a lecture of their own and go when the tab closes.
let added = 0;
export function addPicture(url, size, reading) {
  const lec = "you";
  let lecture = store.lectures.get(lec);
  if (!lecture) {
    lecture = { lec_id: lec, own: true, title: "", course: "", professor: "", states: [], duration_s: 0 };
    store.lectures.set(lec, lecture);
  }
  const kf = added++;
  lecture.states.push({ kf, t: 0, t0: 0, t1: 0, end: 0, url, size });
  const m = { id: `${lec}:${kf}:0`, lec, kf, t0: 0, t1: 0, source: "board", reader: reading.reader, prompt: "", kind: "text", md: reading.md, plain: reading.md };
  register(m);
  store.index.add(m);
  return m;
}
