// GATE answers: the final answer read from a tutor's handwriting, beside the official one.
//
// data/gate.json is written by scripts/export_web.py with the rule in eval/score_gate.py. The page never
// shows the text of a question (the papers are all rights reserved) and never says who is wrong when a
// reading and the official answer differ.

import { h, clock, setTitle, youtubeAt } from "./ui.js";
import { t } from "./strings.js";
import { icon } from "./icons.js";

const PAPERS = "https://gate2027.iitm.ac.in/download";
const STATES = ["match", "differ", "review"];
const SIGN = { match: "check", differ: "cross", review: "person" };
const SHOWN = 20;
// The names the exam uses for its papers.
const BRANCH = {
  AE: "Aerospace Engineering", AG: "Agricultural Engineering", BM: "Biomedical Engineering", BT: "Biotechnology", CE: "Civil Engineering",
  CH: "Chemical Engineering", CS: "Computer Science", CY: "Chemistry", DA: "Data Science and AI", EC: "Electronics and Communication",
  EE: "Electrical Engineering", ES: "Environmental Science", IN: "Instrumentation Engineering", MA: "Mathematics", ME: "Mechanical Engineering",
  MN: "Mining Engineering", MT: "Metallurgical Engineering", PH: "Physics", PI: "Production and Industrial Engineering", ST: "Statistics",
  TF: "Textile Engineering", XE: "Engineering Sciences", XL: "Life Sciences",
};

let loaded = null;
const load = () => (loaded ??= fetch("data/gate.json").then((r) => (r.ok ? r.json() : null)).catch(() => { loaded = null; return null; }));

const official = (ranges) => ranges.map(([lo, hi]) => (lo === hi ? String(lo) : t("gateRange", lo, hi))).join(t("gateOr"));

export async function gatePage() {
  const data = await load();
  return (main, params) => draw(main, data, params);
}

function draw(main, data, params) {
  setTitle(t("gate"));
  const page = h("article", { class: "gate" }, h("h1", null, t("gate")));
  main.replaceChildren(page);
  if (!data) { page.append(h("p", { class: "quiet-note" }, t("gateNone"))); return; }

  const all = data.questions, count = (list, state) => list.filter((q) => q.state === state).length;

  const known = (value, list) => (list.includes(value) ? value : "");
  const branches = [...new Set(all.map((q) => q.branch))].sort(), years = [...new Set(all.map((q) => String(q.year)))].sort().reverse();
  const now = { branch: known(params.get("branch"), branches), year: known(params.get("year"), years), state: known(params.get("state"), STATES) };
  let limit = SHOWN;

  const choice = (name, values, label) => {
    const el = h("select", { id: `gate-${name}`, onchange: () => { now[name] = el.value; again(); } },
      h("option", { value: "" }, t("gateAll")), values.map((v) => h("option", { value: v }, label(v))));
    el.value = now[name];
    return h("label", null, h("span", null, t(name === "branch" ? "gateBranch" : "gateYear")), el);
  };
  const states = h("fieldset", { class: "states" }, h("legend", { class: "visually-hidden" }, t("gateState")));
  const status = h("p", { class: "visually-hidden", role: "status" });
  const list = h("ol", { class: "entries gate-list" }), more = h("p");
  page.append(h("div", { class: "choices" }, choice("branch", branches, (b) => (BRANCH[b] ? `${b} · ${BRANCH[b]}` : b)), choice("year", years, (y) => y)), states, status, list, more,
    h("p", { class: "papers" }, h("a", { href: PAPERS, rel: "noreferrer" }, icon("external"), " ", t("gatePapersLink"))));

  function again() {
    const q = new URLSearchParams(Object.entries(now).filter(([, v]) => v)).toString();
    history.replaceState(null, "", `#/gate${q ? `?${q}` : ""}`);
    limit = SHOWN;
    fill();
  }

  function fill() {
    const here = all.filter((q) => (!now.branch || q.branch === now.branch) && (!now.year || String(q.year) === now.year));
    const focused = document.activeElement?.name === "gate-state" ? document.activeElement.value : null;
    states.replaceChildren(states.firstChild, ...["", ...STATES].map((s) => h("label", null,
      h("input", { type: "radio", name: "gate-state", value: s, checked: s === now.state, onchange: () => { now.state = s; again(); } }),
      h("span", null, s ? [icon(SIGN[s]), " "] : null, s ? t(`gate_${s}`) : t("gateAll"), " ", h("span", { class: "mono" }, s ? count(here, s) : here.length)))));
    if (focused !== null) states.querySelector(`input[value="${focused}"]`)?.focus();
    const rows = here.filter((q) => !now.state || q.state === now.state);
    list.replaceChildren(...rows.slice(0, limit).map(row));
    const left = rows.length - limit;
    more.replaceChildren(...(left > 0 ? [h("button", { type: "button", class: "text", onclick: () => {
      const at = limit;
      limit += SHOWN;
      fill();
      list.children[at]?.querySelector("a")?.focus();
    } }, t("more", Math.min(SHOWN, left)))] : []));
    if (!rows.length) list.replaceChildren(h("li", { class: "quiet-note" }, t("gateEmpty")));
    status.textContent = t("gateShown", rows.length);
  }
  fill();
}

function row(q) {
  const video = youtubeAt({ youtube_id: q.id }, q.t), name = `${q.section} ${q.year} · Q${q.number}`;
  return h("li", { class: `entry gate-row ${q.state}` },
    h("a", { class: "gate-frame", href: video, rel: "noreferrer", "aria-label": t("gateOpen", name, clock(q.t)) },
      q.size ? h("img", { src: `gate/${q.id}.webp`, alt: "", width: q.size[0], height: q.size[1], loading: "lazy", decoding: "async" })
        : h("span", { class: "no-picture", title: t("gateNoPicture") }, icon("noImage"))),
    h("div", null,
      h("h2", null, h("span", { class: "mono" }, name), " ", h("span", { class: "topic" }, q.topic)),
      h("p", { class: "verdict" }, icon(SIGN[q.state]), " ", t(`gate_${q.state}`)),
      h("dl", null, q.state === "review" ? null : [h("dt", null, t("gateTutor")), h("dd", null, q.patram)],
        h("dt", null, t("gateOfficial")), h("dd", null, official(q.official), q.front ? h("span", { class: "by" }, ` · ${t("gateFront")}`) : null)),
      h("p", { class: "by" }, h("a", { href: video, rel: "noreferrer", "aria-label": t("gateOpen", name, clock(q.t)) }, icon("play"), " ", clock(q.t)))));
}
