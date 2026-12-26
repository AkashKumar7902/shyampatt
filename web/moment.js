// One board: the frame, the reading, what was said over it, and a question to the reader.

import { h, line, clock, readerName, setTitle, joinNames, credit, shareLink, youtubeAt } from "./ui.js";
import { t } from "./strings.js";
import { store, api, API, lectureCode, frameUrl, stateOf, headline } from "./data.js";
import { boardKey } from "./search.js";
import { render } from "./markdown.js";
import { typeset } from "./math.js";
import { createWall } from "./wall.js";

const momentHash = (lec, kf) => `#/m/${encodeURIComponent(store.boards.get(boardKey(lec, kf))?.[0].id || boardKey(lec, kf))}`;

// The reading with its toggle. Also used for a visitor's own picture.
export function readingPart(blocks) {
  const md = blocks.map((m) => m.md).join("\n\n");
  const readers = [...new Set(blocks.map((m) => readerName(m.reader)))];
  const drawn = render(md), source = h("pre", { class: "source", hidden: true, tabindex: "0" }, md);
  const toggle = h("button", { type: "button", class: "text", "aria-pressed": "false", onclick: () => {
    source.hidden = !source.hidden;
    drawn.hidden = !source.hidden;
    toggle.setAttribute("aria-pressed", String(!source.hidden));
    toggle.textContent = t(source.hidden ? "showSource" : "showRendered");
  } }, t("showSource"));
  return h("section", { class: "as-read" }, h("h2", null, t("asReadBy", joinNames(readers))), drawn, source, h("p", null, toggle));
}

export function moment(main, id, at = 0) {
  // The id is a moment, or "lec:kf" for a board nothing was read from.
  const m = store.moments.get(id);
  const cutAt = id.lastIndexOf(":");
  const lecture = store.lectures.get(m ? m.lec : id.slice(0, cutAt));
  const state = lecture && stateOf(lecture, m || { kf: Number(id.slice(cutAt + 1)) });
  if (!state) return false;
  const lec = lecture.lec_id, key = boardKey(lec, state.kf), blocks = store.boards.get(key) || [];
  const title = headline(lec, state.kf) || (lecture.own ? t("yourPicture") : `${lectureCode(lecture)} · ${clock(state.t)}`);
  setTitle(title);
  // Start where the words were written or said, not at the frame that was photographed later.
  // A checked line is known to be there at `at`.
  const start = Math.floor(at >= state.t0 && at <= state.t1 ? at : m ? m.t0 : state.t0);

  const [w, hgt] = state.size || lecture.frame_size;
  const stage = h("div", { class: "stage", style: { "aspect-ratio": `${w} / ${hgt}` } },
    h("img", { src: frameUrl(lec, state), alt: title, width: w, height: hgt }));
  const caption = h("figcaption");
  if (!lecture.own) {
    caption.append(h("p", { class: "mono" }, t("caption", clock(start), clock(Math.min(start, state.t0)), clock(state.t1))));
    if (lecture.youtube_id) {
      const play = h("button", { type: "button", class: "text strong", onclick: () => {
        // The first request to YouTube happens here, because the visitor asked for it.
        stage.replaceChildren(h("iframe", {
          src: `https://www.youtube-nocookie.com/embed/${encodeURIComponent(lecture.youtube_id)}?start=${start}&autoplay=1&rel=0`,
          title: t("playerTitle", lecture.title), allow: "autoplay; encrypted-media; picture-in-picture", allowfullscreen: true,
        }));
        play.remove();
        stage.firstChild.focus();
      } }, t("play"));
      const video = () => h("a", { href: youtubeAt(lecture, start), rel: "noreferrer" }, t("watch"));
      caption.append(h("p", { class: "actions" }, play, video(), shareLink(lecture, start)));
    }
  }

  const said = (store.spoken.get(lec) || []).filter((s) => s === m || (s.t0 < state.end && s.t1 > state.t0));
  const right = h("div", { class: "right" },
    blocks.length ? readingPart(blocks) : h("p", { class: "quiet-note" }, t("nothingRead")),
    said.length ? h("section", { class: "said-while" }, h("h2", null, t("saidWhile")),
      said.map((s) => h("p", { class: s === m ? "here" : null }, h("span", { class: "mono" }, clock(s.t0)), h("q", null, s.md))),
      h("p", { class: "by" }, t("from", joinNames([...new Set(said.map((s) => readerName(s.reader)))])))) : null);

  let head = null;
  if (!lecture.own) {
    const at = lecture.states.indexOf(state);
    const step = (other, word, side) => other ? h("a", { href: momentHash(lec, other.kf), class: side, rel: side },
      h("span", { class: "way" }, t(word)), h("span", { class: "mono" }, clock(other.t0)), h("span", { class: "name" }, headline(lec, other.kf))) : h("span");
    const wall = createWall([lecture], { mode: "timeline", labels: false });
    wall.current(key);
    head = h("div", { class: "where" },
      h("p", { class: "from-lecture" }, h("span", { class: "mono" }, lectureCode(lecture)), " ", h("a", { href: `#/l/${lec}` }, lecture.title), h("span", { class: "who" }, credit(lecture), lecture.licence ? `. ${t("licenceNptel", lecture.licence)}` : "")),
      wall.el,
      h("nav", { class: "steps", "aria-label": t("neighbours") }, step(lecture.states[at - 1], "previous", "prev"), step(lecture.states[at + 1], "next", "next")));
  }

  main.replaceChildren(h("article", { class: "moment" }, head,
    h("h1", { class: "visually-hidden" }, title),
    h("div", { class: "columns" }, h("section", { class: "left" }, h("h2", null, t("board")), h("figure", null, stage, caption)), right),
    lecture.own ? null : askPart(blocks[0]?.id || key)));
  typeset(main);
  return () => {};
}

function askPart(id) {
  const out = h("div", { class: "answer", role: "status" });
  const part = h("section", { class: "ask-board" }, h("h2", null, h("label", { for: "question" }, t("ask"))));
  if (!API) { part.append(h("p", { class: "quiet-note" }, t("askNoServer"))); return part; }
  const input = h("input", { id: "question", class: "query small", autocomplete: "off", placeholder: t("askPlaceholder"), required: true });
  const button = h("button", { class: "text strong" }, t("askSend"));
  const form = h("form", { class: "ask with-button" }, input, button);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || button.disabled) return;
    button.disabled = true;
    out.replaceChildren(waitingLine(t("answering")));
    let got;
    try { got = await api.ask(q, [id]); } catch (e) { got = { status: e.reason || "failed" }; }
    button.disabled = false;
    const time = Number.isFinite(got.seconds) ? h("p", { class: "mono" }, t("answered", got.seconds.toFixed(1))) : null;
    if (got.status === "answered") out.replaceChildren(render(String(got.answer || "")), time || "");
    else if (got.status === "not_found") out.replaceChildren(h("p", { class: "not-found small" }, t("askNotFound")), got.answer ? h("blockquote", null, render(String(got.answer))) : "", time || "");
    else if (got.status === "reader_asleep") out.replaceChildren(h("p", { class: "quiet-note" }, t("asleep")));
    else if (got.status === "daily_cap" || got.status === "rate_limited") out.replaceChildren(h("p", { class: "quiet-note" }, t(got.status)));
    else out.replaceChildren(h("p", { class: "failed" }, t("askFailed")), h("p", null, h("button", { type: "button", class: "text", onclick: () => form.requestSubmit() }, t("tryAgain"))));
    typeset(out);
  });
  part.append(form, out);
  return part;
}

// Waiting looks the same everywhere: a line of the index whose dots are still being set.
export const waitingLine = (text) => h("p", null, line(h("span", { class: "term" }, text), "", "waiting-line"));
