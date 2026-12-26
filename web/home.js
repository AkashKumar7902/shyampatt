// Search: the ruled line, the index under it, and the wall.

import { h, line, clock, readerName, setTitle, credit, shareLink } from "./ui.js";
import { t } from "./strings.js";
import { store, api, API, lectureCode, frameUrl, stateOf, headline, formulasOn } from "./data.js";
import { boardKey, fold, tokens, sameQuestion } from "./search.js";
import { flow, firstLine, mark, copiedLine } from "./markdown.js";
import { typeset } from "./math.js";
import { createWall } from "./wall.js";

const SHOWN = 8;           // entries before "Show more"; the wall must stay within reach below them
const SPOKEN = 3;          // what was said is a pointer, not the main answer
const PAUSE = 250;         // ms without typing before the server is asked

export function statsLine() {
  const s = store.corpus.stats;
  const minutes = Math.round(s.duration_s / 60);
  const nptel = !store.corpus.lectures.some((l) => l.lec_id.startsWith("fx-"));
  return [t(nptel ? "lectureCount" : "lectureCountPlain", s.lectures), t("hours", Math.floor(minutes / 60), minutes % 60),
    ...Object.entries(s.boards_by_reader).map(([reader, n]) => t("boardsRead", n, readerName(reader)))].join(" · ");
}

// Example queries are chosen by a person (data/examples.json, carried in corpus.json). Without that
// file, real headings from the readings stand in, so the page never offers a query with no answer.
function examples() {
  const chosen = store.corpus.examples;
  if (chosen?.queries?.length) return { queries: chosen.queries, placeholders: chosen.placeholders || chosen.queries };
  const seen = new Map();
  for (const [, blocks] of store.boards) {
    const line = firstLine((blocks.find((b) => b.kind === "heading") || blocks[0]).md, 40);
    // Lines in capitals are title cards; the same goes for a line that keeps coming back.
    if (/^[\p{L} '-]{6,34}$/u.test(line) && line !== line.toUpperCase()) seen.set(line, (seen.get(line) || 0) + 1);
  }
  const found = [...seen].filter(([, n]) => n < 6).map(([line]) => line);
  const step = Math.max(1, Math.floor(found.length / 4));
  const queries = found.filter((_, i) => i % step === 0).slice(0, 4);
  return { queries, placeholders: queries };
}

const queryHash = (q, only) => (q ? `#/?q=${encodeURIComponent(q)}${only ? "&formulas=1" : ""}` : "#/");

export function home(main, params) {
  setTitle("");
  const input = h("input", {
    type: "search", id: "q", class: "query", name: "q", autocomplete: "off", autocapitalize: "off", spellcheck: "false",
    enterkeyhint: "search", "aria-label": t("searchLabel"), "aria-describedby": "note",
  });
  const form = h("form", { class: "ask", role: "search" }, input);
  const only = h("input", { type: "checkbox", id: "formulas" });
  const filter = h("p", { class: "filter" }, h("label", null, only, " ", t("formulasOnly")));
  const tries = h("p", { class: "tries" });
  const note = h("p", { class: "note", id: "note" });
  const status = h("p", { class: "visually-hidden", role: "status" });
  const index = h("div", { class: "index" });
  const lit = h("p", { class: "mono lit-count" });
  const wall = createWall(store.corpus.lectures);
  const root = h("div", { class: "home" },
    h("h1", { class: "thesis" }, t("thesis")),
    h("p", { class: "mono stats" }, statsLine()),
    form, filter, tries, advance(), note, status, index,
    h("section", { class: "wall-part", "aria-label": t("wall") }, lit, wall.el));
  main.replaceChildren(root);

  // ---- examples and placeholder
  let cycle = null;
  const showExamples = () => {
    const { queries, placeholders } = examples();
    tries.replaceChildren(...(queries.length ? [h("span", null, t("tryThese")), ...queries.map((q) => h("a", { href: queryHash(q) }, q))] : []));
    if (!placeholders.length) return;
    let at = 0;
    input.placeholder = placeholders[0];
    // Text that changes by itself distracts; it stops for good once the field has been used.
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      cycle = setInterval(() => { if (!input.value && document.activeElement !== input) input.placeholder = placeholders[++at % placeholders.length]; }, 4000);
    }
  };
  if (store.corpus.examples?.queries?.length || store.indexed) showExamples();
  else store.ready.then(showExamples, () => {});

  // ---- searching
  const looks = new Map(); // the same for checked boards
  const rows = new Map();  // entry key -> {el, signature}; kept so frames do not reload while typing
  let expanded = false, server = "idle", answer = null, timer = 0, asking = null, settled = true, nearOpen = false, matchesOpen = false;

  function run(immediate) {
    const q = input.value.trim();
    history.replaceState(null, "", queryHash(q, only.checked));
    clearTimeout(timer);
    asking?.abort();
    asking = answer = null;
    expanded = false;
    settled = !q;
    server = q && API ? "waiting" : "idle";
    draw(!immediate);
    if (!q) return;
    timer = setTimeout(async () => {
      settled = true;
      if (!API) return draw();
      const mine = (asking = new AbortController());
      try {
        const got = await api.search(q, mine.signal);
        if (mine !== asking) return;
        answer = got;
        server = "answered";
      } catch {
        if (mine !== asking) return;
        server = "down";
      }
      draw();
    }, immediate ? 0 : PAUSE);
  }

  function gather(local) {
    const boards = [], near = [], spoken = [], seen = new Set();
    const put = (list, g) => { if (!seen.has(g.key)) { seen.add(g.key); list.push(g); } };
    const fromServer = (r) => {
      const m = store.moments.get(r.moment.id) || r.moment;
      const key = m.source === "speech" ? m.id : boardKey(m.lec, m.kf);
      const own = [...local.boards, ...local.near, ...local.spoken].find((g) => g.key === key);
      return { key, moment: m, kfs: own?.kfs, hits: new Set([...(r.hits || []).flatMap((w) => tokens(w).map(fold)), ...(own?.hits || [])]) };
    };
    // The server ranks by words and by meaning, so its order stands. Its verdict stands too: when it
    // says not found, word matches are only "closest boards".
    const denied = answer?.status === "not_found";
    for (const r of answer?.results || []) if (store.lectures.has(r.moment.lec)) put(denied ? near : boards, fromServer(r));
    for (const r of answer?.spoken || []) if (store.lectures.has(r.moment.lec)) put(spoken, fromServer(r));
    for (const g of local.boards) put(denied ? near : boards, g);
    for (const g of local.near) put(near, g);
    for (const g of local.spoken) put(spoken, g);
    return { boards, near: near.slice(0, 5), spoken: spoken.slice(0, SPOKEN), denied };
  }

  // While someone is typing (`later`), the wall answers in this frame and the list, which costs more
  // to draw, follows in the next. On a slow phone the difference can be seen.
  let pass = 0;
  function draw(later = false) {
    const mine = ++pass;
    const q = input.value.trim();
    root.classList.toggle("asked", !!q);
    if (!q) {
      index.replaceChildren(); note.textContent = ""; status.textContent = ""; lit.textContent = "";
      rows.clear();
      wall.light(null);
      return;
    }
    const local = store.index.search(input.value);
    const found = gather(local);
    found.checked = store.checked.get(sameQuestion(q));
    if (only.checked) {
      const holds = (g) => formulasOn(g.moment.lec, g.moment.kf).length;
      found.hidden = found.boards.length + found.near.length + found.spoken.length;
      found.boards = found.boards.filter(holds);
      found.near = found.near.filter(holds);
      found.hidden -= found.boards.length + found.near.length;
      found.spoken = [];
    }
    // A matched line lights every state of the board it stood on.
    const keys = found.checked ? new Set(found.checked.results.map((r) => boardKey(r.lec, r.kf))) : new Set(found.boards.filter((g) => !store.lectures.get(g.moment.lec).own)
      .flatMap((g) => [...(g.kfs || g.moment.kfs || [g.moment.kf])].map((kf) => boardKey(g.moment.lec, kf))));
    wall.light(keys);
    const inLectures = new Set([...keys].map((k) => k.slice(0, k.lastIndexOf(":")))).size;
    lit.textContent = keys.size ? t("lit", keys.size, inLectures) : "";
    if (later) requestAnimationFrame(() => setTimeout(() => { if (mine === pass && root.isConnected) list(found); }));
    else list(found);
  }

  function list(found) {
    const waiting = !store.indexed || !settled || server === "waiting";
    note.textContent = server === "down" ? t("serverDown") : "";
    nearOpen = !!index.querySelector("details.near")?.open;
    matchesOpen = !!index.querySelector("details.matches")?.open;

    // Rebuilding the list drops focus, so an entry that had it gets it back.
    const focused = document.activeElement?.closest?.(".entry > a");
    const parts = [], used = new Set();
    // Three answers that must never be taken for one another: a line that was checked, a question that
    // was looked into and not found, and a plain search nobody has checked.
    const c = found.checked;
    if (!c && !waiting) parts.push(state("unchecked", t("unchecked"), found.boards.length || found.spoken.length ? t(API ? "uncheckedServer" : "uncheckedHow") : t(found.hidden ? "noFormulas" : "uncheckedNone")));
    const entries = (list, limit) => list.slice(0, limit).map((g) => { used.add(g.key); return entry(g); });
    if (found.boards.length) {
      const limit = expanded ? 100 : SHOWN;
      parts.push(group("written", found.boards.length, entries(found.boards, limit)));
      const left = Math.min(100, found.boards.length) - limit;
      if (left > 0) parts.push(h("button", { type: "button", class: "text", onclick: () => { expanded = true; draw(); focusEntry(SHOWN); } }, t("more", left)));
    } else if (waiting && !c) {
      parts.push(pending());
    }
    if (found.spoken.length) parts.push(group("said", found.spoken.length, entries(found.spoken, SPOKEN)));
    if (!found.boards.length && !waiting && found.near.length) {
      const d = h("details", { class: "near" },
        h("summary", null, t("closest")), h("ol", { class: "entries" }, entries(found.near, 5)));
      d.open = nearOpen;
      parts.push(d);
    }
    if (c) {
      const matches = parts.length ? h("details", { class: "matches" }, h("summary", null, t("unchecked")), parts.splice(0)) : null;
      if (matches) matches.open = matchesOpen;
      if (c.status === "found") {
        parts.push(state("found", t(!c.right ? "checkedWrong" : c.results.some((r) => r.line) ? "checkedFound" : "checkedNoLine"), t(c.right && c.results.some((r) => r.line) ? "checkedHow" : "checkedYes", store.checker), c.question), ...judged(c),
          h("ol", { class: "entries" }, c.results.map((r) => checkedEntry(r, c))));
      } else {
        parts.push(state("not-found", t("notFound"), t("lookedAt", store.checker, c.looked.length), c.question), ...judged(c),
          h("section", { class: "looked" }, h("h2", null, t("looked"), " ", h("span", { class: "mono" }, c.looked.length)),
            h("ol", { class: "entries" }, c.looked.map((r) => checkedEntry(r, c)))));
      }
      if (matches) parts.push(matches);
    }
    index.replaceChildren(...parts);
    if (focused?.isConnected) focused.focus();
    index.classList.toggle("waiting", waiting && !c);
    for (const key of [...rows.keys()]) if (!used.has(key)) rows.delete(key);
    typeset(index);
    // Announced only when typing has paused; a count on every key would be noise.
    if (c) status.textContent = index.querySelector(".state-of h2").textContent;
    else if (!waiting) status.textContent = `${t("unchecked")}. ${found.boards.length ? t("resultCount", found.boards.length, found.spoken.length) : index.querySelector(".state-of p").textContent}`;
  }

  // The field cuts a long question short on a phone, so a checked answer repeats the one it belongs to.
  const state = (kind, title, how, question) => h("div", { class: `state-of ${kind}` },
    question ? h("p", { class: "question" }, question) : null, h("h2", null, title), h("p", null, how));

  // These are test questions, so it is known whether the answer was right, and the page says so.
  function judged(c) { return verdict(c).filter(Boolean); }
  function verdict(c) {
    const without = (c.without || []).map((l) => store.lectures.get(l)).filter(Boolean).map((l) => `${l.course} ${lectureCode(l)}`).join(", ");
    const note = without ? h("p", { class: "judged" }, t("without", without)) : null;
    if (c.right) return [h("p", { class: "judged" }, t(c.status === "found" ? "rightFound" : "rightNone")), note];
    if (!c.answer) return [h("p", { class: "judged wrong" }, t("wrongNone")), note];
    const l = store.lectures.get(c.answer.lec), place = `${lectureCode(l)} ${clock(c.answer.t)}`;
    const id = `#/m/${encodeURIComponent(boardKey(c.answer.lec, c.answer.kf))}?t=${Math.floor(c.answer.t)}`;
    return [h("p", { class: "judged wrong" }, t("wrong"), " ", h("a", { href: id }, t("answerAt", place)), ` (${l.course})`), note];
  }

  // A board the second look was given: with the line it copied, or, when it found none, as what was looked at.
  function checkedEntry(r, c) {
    const id = `${c.question}|${r.lec}:${r.kf}`;
    if (looks.has(id)) return looks.get(id);
    const lecture = store.lectures.get(r.lec), at = stateOf(lecture, r);
    const first = store.boards.get(boardKey(r.lec, r.kf))?.[0];
    const formula = first?.kind === "formula" && first.md.length <= 160 ? first.md : "";
    const name = r.line ? h("span", { class: "term copied" }, copiedLine(r.line)) : h("span", { class: "term" }, formula ? flow(formula) : headline(r.lec, r.kf) || t("board"));
    const el = entryOf(lecture, r.t, `#/m/${encodeURIComponent(boardKey(r.lec, r.kf))}?t=${Math.floor(r.t)}`, name, at,
      [h("span", { class: "by" }, credit(lecture)), r.line ? h("span", { class: "by" }, t("copiedBy", store.checker)) : c.status === "found" ? h("span", { class: "by" }, t("noLine", store.checker)) : null], r.line ? "copied-line" : c.status === "found" ? "" : "looked");
    // The board's name comes from the readings; an entry drawn before they arrived is drawn again.
    if (store.indexed) looks.set(id, el);
    return el;
  }

  const group = (name, count, items) => h("section", { class: name },
    h("h2", null, t(name), " ", h("span", { class: "mono" }, count)), h("ol", { class: "entries" }, items));

  // The shape of three entries with nothing in them yet: only the leaders move.
  const pending = () => h("ol", { class: "entries pending", "aria-hidden": "true" }, [38, 52, 30].map((w) =>
    h("li", { class: "entry" }, line(h("span", { class: "term", style: { "padding-right": `${w}%` } }, "\u00a0"), ""))));

  function entry(g) {
    const signature = `${only.checked}|${g.moment.id}|${[...g.hits].sort().join(" ")}`;
    const old = rows.get(g.key);
    if (old?.signature === signature) return old.el;
    const el = g.moment.source === "speech" ? spokenEntry(g) : boardEntry(g);
    // Swipe the marker when words are marked, not again when only the order changed.
    if (old) el.classList.add("quiet");
    rows.set(g.key, { el, signature });
    return el;
  }

  const cite = (lecture, seconds) => lecture.own ? t("yourPicture")
    : [h("span", { class: "course" }, lecture.course, " · "), h("span", { class: "mono" }, `${lectureCode(lecture)} · ${clock(seconds)}`)];
  // On a phone the course does not fit after the dots, so it opens the last line instead.
  const by = (lecture, text) => h("span", { class: "by" }, lecture.own ? null : h("span", { class: "course" }, lecture.course, " · "), text);

  function boardEntry(g) {
    const m = g.moment, lecture = store.lectures.get(m.lec), state = stateOf(lecture, m);
    const { title, formula, rest } = only.checked ? formulaFirst(g) : summarise(g);
    const term = h("span", { class: "term" }, flow(title));
    if (formula) term.append(h("span", { class: "gap" }, " "), flow(formula, h("span", { class: formula.length <= 60 ? "whole" : null })));
    const excerpt = h("span", { class: "excerpt" }, rest ? flow(rest) : null);
    mark(term, g.hits);
    mark(excerpt, g.hits);
    return entryOf(lecture, m.t0, `#/m/${encodeURIComponent(m.id)}`, term, state,
      [excerpt, by(lecture, t("readBy", readerName(m.reader))), lecture.own ? null : h("span", { class: "by" }, credit(lecture))]);
  }

  function entryOf(lecture, seconds, href, term, state, rest, kind = "") {
    return h("li", { class: `entry on-board ${kind}` },
      h("a", { href }, line(term, cite(lecture, seconds)),
        state && h("img", { class: "thumb", src: frameUrl(lecture.lec_id, state), alt: headline(lecture.lec_id, state.kf) || t("board"), width: 132, height: 74, loading: "lazy", decoding: "async" }),
        h("span", { class: "rest" }, rest),
        state && !lecture.own ? resultStrip(lecture, state, kind !== "looked") : null),
      kind === "looked" ? null : h("p", { class: "after" }, shareLink(lecture, seconds)));
  }

  function spokenEntry(g) {
    const m = g.moment;
    const term = h("span", { class: "term" }, "\u201c", h("span", null, aroundHit(m.md, g.hits)));
    mark(term, g.hits);
    return h("li", { class: "entry spoken" }, h("a", { href: `#/m/${encodeURIComponent(m.id)}` },
      line(term, cite(store.lectures.get(m.lec), m.t0)),
      by(store.lectures.get(m.lec), t("from", readerName(m.reader))), h("span", { class: "by" }, credit(store.lectures.get(m.lec)))),
      h("p", { class: "after" }, shareLink(store.lectures.get(m.lec), m.t0)));
  }

  // ---- keyboard
  const links = () => [...index.querySelectorAll(".entry > a")].filter((a) => a.getClientRects().length);
  const focusEntry = (n) => links()[n]?.focus();
  root.addEventListener("keydown", (e) => {
    const inIndex = e.target.closest?.(".entry > a");
    if (e.key === "Escape" && (inIndex || e.target === input)) {
      if (e.target === input && input.value) { input.value = ""; run(); }
      input.focus();
      e.preventDefault();
    } else if ((e.key === "ArrowDown" || e.key === "ArrowUp") && (inIndex || (e.target === input && e.key === "ArrowDown"))) {
      const all = links(), next = (inIndex ? all.indexOf(inIndex) : -1) + (e.key === "ArrowDown" ? 1 : -1);
      if (next < 0) input.focus(); else all[next]?.focus();
      e.preventDefault();
    }
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    run(true);
    // On a phone this puts the keyboard away; with a real keyboard the first entry takes over.
    if (matchMedia("(pointer: coarse)").matches) input.blur(); else focusEntry(0);
  });
  input.addEventListener("input", () => run());
  only.addEventListener("change", () => { if (input.value) run(true); });

  only.checked = params.get("formulas") === "1";
  input.value = params.get("q") || "";
  if (input.value) run(true);
  if (!store.indexed) {
    store.ready.then(() => { if (input.value) draw(); },
      () => { note.textContent = t("loadFailed"); note.classList.add("failed"); });
  }
  return () => { clearInterval(cycle); clearTimeout(timer); asking?.abort(); };
}

// On a phone the wall is too small to read, so each result carries its own lecture as a short strip:
// the board that was up at even steps through the hour, with this one in its place, lit.
const STEPS = 6;
function resultStrip(lecture, state, match) {
  const columns = Math.min(lecture.strip_columns || lecture.states.length, lecture.states.length), rows = Math.ceil(lecture.states.length / columns);
  const mine = Math.min(STEPS - 1, Math.floor((state.t0 / lecture.duration_s) * STEPS));
  return h("span", { class: `result-strip${match ? "" : " no-match"}`, "aria-hidden": "true" }, Array.from({ length: STEPS }, (_, i) => {
    const at = lecture.duration_s * (i + .5) / STEPS;
    const shown = i === mine ? state : lecture.states.findLast((s) => s.t0 <= at) || lecture.states[0];
    const n = lecture.states.indexOf(shown), x = n % columns, y = Math.floor(n / columns);
    return h("i", { class: i === mine ? "lit" : null, style: { "background-image": `url("${lecture.strip}")`, "background-size": `${columns * 100}% ${rows * 100}%`,
      "background-position": `${columns > 1 ? (x / (columns - 1)) * 100 : 0}% ${rows > 1 ? (y / (rows - 1)) * 100 : 0}%` } });
  }));
}

// Every test question, grouped by how it went, the wrong ones first. The counts are counted here.
function advance() {
  if (!store.tests.length) return null;
  const pick = (answerable, right, status) => store.tests.filter((q) => q.answerable === answerable && q.right === right && q.status === status);
  const wrongBoard = pick(true, false, "found"), missed = pick(true, false, "not_found"), loud = pick(false, false, "found");
  const right = pick(true, true, "found"), quiet = pick(false, true, "not_found");
  const group = (name, list) => (list.length ? h("details", null, h("summary", null, t(name), " ", h("span", { class: "mono" }, list.length)),
    h("ul", null, list.map((q) => h("li", { lang: q.lang === "hi" ? "hi" : null }, h("a", { href: queryHash(q.question) }, q.question))))) : null);
  return h("details", { class: "advance" }, h("summary", null, t("advance", store.tests.length)),
    h("p", null, t("scoreYes", right.length + wrongBoard.length + missed.length, right.length, wrongBoard.length, missed.length)),
    h("p", null, t("scoreNo", quiet.length + loud.length, quiet.length, loud.length)),
    h("p", { class: "by" }, t("advanceHow"), store.keyChecked === 0 ? ` ${t("keyUnchecked")}` : ""),
    group("groupWrong", wrongBoard), group("groupMissed", missed), group("groupLoud", loud), group("groupRight", right), group("groupQuiet", quiet));
}

function formulaFirst(g) {
  const all = formulasOn(g.moment.lec, g.moment.kf), hit = all.find((m) => m.id === g.moment.id);
  const formula = (hit || all[0]).md, name = headline(g.moment.lec, g.moment.kf);
  return { title: /\$|\\/.test(name) ? formula : name, formula: "", rest: /\$|\\/.test(name) ? "" : formula };
}

// What an entry says: the board's heading, the formula beside it when it is short, then the lines
// around the match.
function summarise(g) {
  const all = store.boards.get(boardKey(g.moment.lec, g.moment.kf)) || [g.moment];
  const at = Math.max(0, all.findIndex((m) => m.id === g.moment.id));
  let head = -1;
  for (let i = at; i >= 0; i--) if (all[i].kind === "heading") { head = i; break; }
  if (head >= 0) {
    let blocks = at === head ? all.slice(head + 1) : all.slice(at);
    const formula = blocks[0]?.kind === "formula" && blocks[0].md.length <= 90 ? blocks[0].md : "";
    if (formula) blocks = blocks.slice(1);
    // Too little left to read: take what stands before the match as well.
    if (!blocks.length && at > head + 1) blocks = all.slice(head + 1, at);
    return { title: all[head].md, formula, rest: cut(blocks.map((m) => m.md).join("\n\n")) };
  }
  // No heading was read. A formula stands for itself; else the first line that holds the match does.
  if (all[at].kind === "formula" && all[at].md.length <= 160) return { title: all[at].md, formula: "", rest: cut(all.slice(at + 1).map((m) => m.md).join("\n\n")) };
  const lines = all.slice(at).map((m) => m.md).join("\n").split("\n").filter((l) => /[\p{L}\p{N}]/u.test(l) && !/^\s*\$\$\s*$/.test(l));
  if (/\$\$|\\\[|<table|\\begin/.test(all[at].md)) return { title: firstLine(all[0].md, 90), formula: "", rest: cut(all.slice(at).map((m) => m.md).join("\n\n")) };
  const hit = Math.max(0, lines.findIndex((l) => tokens(l).some((w) => g.hits.has(w))));
  return { title: firstLine(lines[hit] || "", 90), formula: "", rest: cut(lines.slice(hit + 1).join("\n") || lines.slice(0, hit).join("\n")) };
}

// Long enough for three lines. Cuts between blocks or lines so a formula is never halved.
function cut(md, limit = 420) {
  if (md.length <= limit) return md;
  let out = "";
  for (const part of md.split(/\n\n+/)) {
    if (out && out.length + part.length > limit) break;
    out += (out ? "\n\n" : "") + part;
  }
  return out.length <= limit * 3 || /\$|\\|</.test(out) ? out : out.slice(0, out.lastIndexOf(" ", limit)) + "…";
}

function aroundHit(text, hits, limit = 130) {
  if (text.length <= limit) return text;
  let from = 0;
  for (const m of text.matchAll(/[\p{L}\p{M}\p{N}]+/gu)) if (hits.has(fold(m[0]))) { from = m.index; break; }
  let start = Math.max(0, from - 40);
  if (start) start = text.indexOf(" ", start) + 1;
  let end = Math.min(text.length, start + limit);
  if (end < text.length) end = text.lastIndexOf(" ", end);
  return (start ? "… " : "") + text.slice(start, end) + (end < text.length ? " …" : "");
}
