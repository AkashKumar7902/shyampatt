// The wall: every lecture as a strip of its own boards.
//
// Each cell shows its keyframe out of one sprite per lecture. Two arrangements of the same cells:
//   timeline  a cell is as wide as the time its board stayed up; a board that stayed long repeats
//             its picture like frames on a film strip, because stretching would blur it
//   sheet     equal cells that wrap, like a contact sheet

import { h, clock } from "./ui.js";
import { t } from "./strings.js";
import { store, lectureCode, headline, frameUrl } from "./data.js";
import { boardKey } from "./search.js";
import { flow } from "./markdown.js";
import { typeset } from "./math.js";

export function wallMode() {
  return new URLSearchParams(location.search).get("wall") === "sheet" ? "sheet" : "timeline";
}

export const openBoard = (lec, kf) => {
  const blocks = store.boards.get(boardKey(lec, kf));
  location.hash = `#/m/${encodeURIComponent(blocks ? blocks[0].id : boardKey(lec, kf))}`;
};

export function createWall(lectures, { mode = wallMode(), labels = true } = {}) {
  const root = h("div", { class: `wall ${mode}`, role: "group", "aria-label": t("wall") });
  const cells = new Map(); // "lec:kf" -> button
  const strips = [];
  const preview = createPreview(root);

  for (const lecture of lectures) {
    const [w, hgt] = lecture.strip_cell, columns = lecture.strip_columns || lecture.states.length;
    const rows = Math.ceil(lecture.states.length / columns);
    const strip = h("div", {
      class: "strip", role: "group", "aria-label": `${lectureCode(lecture)} ${lecture.title}`,
      style: { "--sprite": `url("${lecture.strip}")`, "--cw": w, "--ch": hgt, "--cols": Math.min(columns, lecture.states.length), "--rows": rows },
    });
    lecture.states.forEach((state, i) => {
      const cell = h("button", { type: "button", class: "cell", tabindex: i ? "-1" : "0" });
      cell.style.setProperty("--x", i % columns);
      cell.style.setProperty("--y", Math.floor(i / columns));
      if (mode === "timeline") {
        cell.style.left = `${(state.t0 / lecture.duration_s) * 100}%`;
        cell.style.width = `${((state.end - state.t0) / lecture.duration_s) * 100}%`;
      }
      cell.append(h("i"));
      cell.info = { lecture, state };
      cells.set(boardKey(lecture.lec_id, state.kf), cell);
      strip.append(cell);
    });
    strips.push(strip);
    root.append(h("div", { class: "row" },
      labels && h("a", { class: "label", href: `#/l/${lecture.lec_id}` },
        h("span", { class: "code" }, lectureCode(lecture)),
        h("span", { class: "names" }, h("span", { class: "course" }, lecture.course), h("span", { class: "prof" }, lecture.professor))),
      strip));
  }
  root.append(preview.el);

  // Labels need the readings, which arrive after the wall is drawn.
  const nameCells = () => {
    for (const cell of cells.values()) {
      const { lecture, state } = cell.info;
      cell.setAttribute("aria-label", t("cell", lecture.n, clock(state.t), headline(lecture.lec_id, state.kf)));
    }
  };
  nameCells();
  if (!store.indexed) store.ready?.then(nameCells, () => {});

  // One tab stop per strip; arrows move inside it and between strips. Seven hundred tab stops would
  // put the footer of the page out of reach.
  root.addEventListener("keydown", (e) => {
    const cell = e.target.closest?.(".cell");
    if (!cell) return;
    const strip = cell.parentElement, at = strips.indexOf(strip);
    let to = null;
    if (e.key === "ArrowRight") to = cell.nextElementSibling;
    else if (e.key === "ArrowLeft") to = cell.previousElementSibling;
    else if (e.key === "Home") to = strip.firstElementChild;
    else if (e.key === "End") to = strip.lastElementChild;
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const other = strips[at + (e.key === "ArrowDown" ? 1 : -1)];
      if (other) to = nearest(other, cell.info.state.t0 / cell.info.lecture.duration_s);
    } else if (e.key === "Escape") return preview.hide();
    else return;
    e.preventDefault();
    if (to) focusCell(to);
  });
  const nearest = (strip, share) => [...strip.children].reduce((best, c) =>
    Math.abs(c.info.state.t0 / c.info.lecture.duration_s - share) < Math.abs(best.info.state.t0 / best.info.lecture.duration_s - share) ? c : best);
  const focusCell = (cell) => {
    for (const c of cell.parentElement.children) c.tabIndex = c === cell ? 0 : -1;
    cell.focus();
  };

  // A finger is wider than most cells, so a touch opens the preview and the preview opens the board.
  let touch = false;
  root.addEventListener("pointerdown", (e) => { touch = e.pointerType === "touch"; });
  root.addEventListener("click", (e) => {
    const cell = e.target.closest(".cell");
    if (!cell) return;
    if (touch && e.detail) { e.stopPropagation(); preview.show(cell); return; }
    openBoard(cell.info.lecture.lec_id, cell.info.state.kf);
  });
  root.addEventListener("pointerover", (e) => {
    const cell = e.target.closest(".cell");
    if (cell && e.pointerType === "mouse") preview.show(cell);
  });
  root.addEventListener("pointerout", (e) => {
    if (e.pointerType === "mouse" && !e.relatedTarget?.closest?.(".cell")) preview.hide();
  });
  root.addEventListener("focusin", (e) => {
    const cell = e.target.closest(".cell");
    if (cell?.matches(":focus-visible")) preview.show(cell);
  });
  root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) preview.hide(); });

  if (mode === "timeline") {
    // Repeat the picture to fill a wide cell. Depends on the drawn width, so it follows resizes.
    let drawn = 0;
    new ResizeObserver(([entry]) => {
      const width = strips[0]?.clientWidth || 0;
      if (!entry.contentRect.width || width === drawn) return;
      drawn = width;
      for (const cell of cells.values()) {
        const { lecture, state } = cell.info, shown = lecture.strip_cell[0] * (strips[0].clientHeight - 6) / lecture.strip_cell[1];
        const wanted = Math.min(40, Math.max(1, Math.ceil(((state.end - state.t0) / lecture.duration_s) * width / shown)));
        cell.classList.toggle("long", wanted > 1);
        while (cell.childElementCount > wanted) cell.lastChild.remove();
        while (cell.childElementCount < wanted) cell.append(h("i"));
      }
    }).observe(root);
  }

  let on = new Set();
  return {
    el: root,
    // keys: a Set of "lec:kf" to light, or null to put the wall back to rest.
    light(keys) {
      root.classList.toggle("answering", !!keys);
      const next = keys || new Set();
      for (const key of on) if (!next.has(key)) cells.get(key)?.classList.remove("lit");
      for (const key of next) if (!on.has(key)) cells.get(key)?.classList.add("lit");
      on = next;
    },
    current(key) {
      const cell = cells.get(key);
      if (!cell) return;
      cell.setAttribute("aria-current", "true");
      for (const c of cell.parentElement.children) c.tabIndex = c === cell ? 0 : -1;
      this.light(new Set([key]));
    },
  };
}

function createPreview(root) {
  const picture = h("img", { alt: "", width: 320, height: 180 });
  const lines = h("span", { class: "lines" });
  const time = h("span", { class: "mono" });
  const el = h("a", { class: "preview", hidden: true, tabindex: "-1", "aria-hidden": "true" }, picture, time, lines);
  let shown = null;
  document.addEventListener("click", (e) => { if (shown && !root.contains(e.target)) hide(); });
  function hide() { el.hidden = true; shown = null; }
  function show(cell) {
    if (shown === cell) return;
    shown = cell;
    const { lecture, state } = cell.info;
    const blocks = store.boards.get(boardKey(lecture.lec_id, state.kf)) || [];
    picture.removeAttribute("src"); // never the last board's picture beside this board's words
    picture.src = frameUrl(lecture.lec_id, state);
    time.textContent = `${lectureCode(lecture)} · ${clock(state.t)}`;
    lines.replaceChildren(flow(blocks.slice(0, 3).map((b) => b.md).join("\n\n").slice(0, 400)));
    lines.lang = "en";
    el.href = `#/m/${encodeURIComponent(blocks[0]?.id || boardKey(lecture.lec_id, state.kf))}`;
    el.hidden = false;
    typeset(lines);
    const box = root.getBoundingClientRect(), c = cell.getBoundingClientRect();
    const left = Math.min(Math.max(0, c.left + c.width / 2 - box.left - el.offsetWidth / 2), box.width - el.offsetWidth);
    // Above the strip when there is no room under it.
    const under = c.bottom + el.offsetHeight + 12 < innerHeight || c.top < el.offsetHeight + 12;
    el.style.left = `${left}px`;
    el.style.top = `${under ? c.bottom - box.top + 6 : c.top - box.top - el.offsetHeight - 6}px`;
  }
  return { el, show, hide };
}
