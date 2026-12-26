// The list of lectures, and one lecture's boards written out as a page of notes.

import { h, line, clock, bytes, readerName, setTitle, joinNames, credit } from "./ui.js";
import { t } from "./strings.js";
import { store, lectureCode, frameUrl } from "./data.js";
import { boardKey } from "./search.js";
import { render, firstLine } from "./markdown.js";
import { typeset } from "./math.js";
import { statsLine } from "./home.js";

export function lectures(main) {
  setTitle(t("lectures"));
  main.replaceChildren(h("article", { class: "lectures" }, h("h1", null, t("allLectures")), h("p", { class: "mono stats" }, statsLine()),
    h("ol", { class: "entries" }, store.corpus.lectures.map((l) => h("li", { class: "entry" }, h("a", { href: `#/l/${l.lec_id}` },
      line(h("span", { class: "term" }, l.title), h("span", { class: "mono" }, `${lectureCode(l)} · ${clock(l.duration_s)}`)),
      h("span", { class: "by" }, joinNames([l.course, credit(l)].filter(Boolean)), l.licence ? `. ${t("licenceNptel", l.licence)}` : "")),
      l.url ? h("p", { class: "by" }, h("a", { href: /^https:\/\//.test(l.url) ? l.url : null, rel: "noreferrer" }, t("watch"))) : null)))));
}

export function lecture(main, lec) {
  const l = store.lectures.get(lec);
  if (!l || l.own) return false;
  setTitle(l.title);
  const parts = l.states.map((state) => ({ state, blocks: store.notes.get(boardKey(lec, state.kf)) || [] }))
    // A board nothing new was read from is a repeat of its neighbour, so it has no section.
    .filter((p) => p.blocks.length).sort((a, b) => written(a.blocks) - written(b.blocks));
  const readers = [...new Set(parts.flatMap((p) => p.blocks.map((b) => readerName(b.reader))))];
  const md = markdownFile(l, parts, readers);
  const size = new Blob([md]).size;

  const download = h("a", { class: "text strong", download: `${lec}-board-notes.md`, href: URL.createObjectURL(new Blob([md], { type: "text/markdown" })) }, t("download"));
  main.replaceChildren(h("article", { class: "notes" },
    h("header", null,
      h("p", { class: "mono" }, `${lectureCode(l)} · ${clock(l.duration_s)}`),
      h("h1", null, l.title),
      h("p", { class: "who" }, joinNames([l.course, l.lec_id.startsWith("fx-") ? "" : "NPTEL", l.professor, l.institute].filter(Boolean))),
      h("p", { class: "licence" }, l.licence ? `${t("licenceNptel", l.licence)}. ` : null, l.youtube_licence ? `${t("youtubeLicence", l.youtube_licence)}.` : null, l.url ? [" ", h("a", { href: /^https:\/\//.test(l.url) ? l.url : null, rel: "noreferrer" }, t("watch"))] : null),
      readers.length ? h("p", { class: "by" }, t("readBy", joinNames(readers))) : null,
      // Shown only when the size of the video was measured by the exporter.
      h("p", { class: "mono comparison" }, l.video_bytes ? t("comparison", bytes(l.video_bytes), bytes(size)) : t("notesSize", bytes(size))),
      h("p", { class: "actions" }, download, h("button", { type: "button", class: "text strong", onclick: () => print() }, t("print")))),
    parts.map(({ state, blocks }) => {
      const [w, hgt] = l.frame_size;
      const button = h("button", { type: "button", class: "enlarge", "aria-expanded": "false", "aria-label": t("openFrame"), onclick: () => {
        const open = section.classList.toggle("open");
        button.setAttribute("aria-expanded", String(open));
        button.setAttribute("aria-label", t(open ? "closeFrame" : "openFrame"));
      } }, h("img", { src: frameUrl(lec, state), alt: firstLine(blocks[0].md), width: w, height: hgt, loading: "lazy", decoding: "async" }));
      const section = h("section", { class: "state" },
        h("a", { class: "mono at", href: `#/m/${encodeURIComponent(blocks[0].id)}` }, clock(written(blocks))),
        h("figure", null, button),
        render(blocks.map((b) => b.md).join("\n\n")));
      return section;
    })));

  // Formulas are set as their section comes near: a long lecture holds hundreds.
  const seen = new IntersectionObserver((entries) => entries.forEach((e) => { if (e.isIntersecting) { seen.unobserve(e.target); typeset(e.target); } }), { rootMargin: "800px" });
  main.querySelectorAll(".state").forEach((s) => seen.observe(s));
  const all = () => typeset(main);
  // Printing needs every formula, seen or not.
  addEventListener("beforeprint", all);
  return () => { seen.disconnect(); removeEventListener("beforeprint", all); URL.revokeObjectURL(download.href); };
}

// A board is shown by its fullest picture but timed by its first line, where the visitor wants to start.
const written = (blocks) => Math.min(...blocks.map((b) => b.t0));

function markdownFile(l, parts, readers) {
  const head = [`# ${l.title}`, "", [l.course, credit(l)].filter(Boolean).join(", "), l.url || "",
    l.licence ? `Licence: ${l.licence} (as stated on nptel.ac.in)` : "", l.youtube_licence ? `YouTube licence field: ${l.youtube_licence}` : "",
    `Board text read by ${joinNames(readers) || "nobody yet"}. Collected by Shyampatt, which is not affiliated with NPTEL.`, ""].join("\n");
  return head + parts.map(({ blocks }) =>
    `\n---\n\n**${clock(written(blocks))}**\n\n${blocks.map((b) => b.md).join("\n\n")}\n`).join("");
}
