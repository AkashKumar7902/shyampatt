// Evidence: every number the entry claims, drawn from web/data/evidence.json.
//
// Shape of that file. eval/run.py --web writes it; until it has, the page says so and shows no figure.
//
//   {
//     "generated_at": "2026-12-27T10:00:00+0530",   shown as a date
//     "commit": "abc1234", "split": "dev" | "heldout" | "all", "live": false,
//     "tables": [
//       {
//         "id": "E1", "title": "...", "note": "how it was scored",
//         "command": "python eval/run.py",          the command that prints this table
//         "rows": [
//           {"type": "rate",  "label": "...", "n": 0, "m": 0, "low": 0.0, "high": 0.0, "note": ""},
//           {"type": "diff",  "label": "...", "diff": 0.0, "m": 0, "low": 0.0, "high": 0.0, "note": ""},
//           {"type": "value", "label": "...", "value": "...", "unit": "...", "note": ""},
//           {"type": "not_run", "label": "...", "note": "why"}
//         ]
//       }
//     ]
//   }
//
// low and high are the 95% range as shares from 0 to 1 (a diff: from -1 to 1). A row without a type
// is a rate. Any title, label or note may be a string or {"en": "...", "hi": "..."}.
//
// The page computes only n/m. It draws rows in the order given and styles them all alike, so the
// worst row looks like the best one and neither file decides what to stress.

import { h, setTitle } from "./ui.js";
import { t, lang } from "./strings.js";

const say = (v) => (v && typeof v === "object" ? v[lang] || v.en || "" : v || "");
// Small rates keep a decimal: 8.5% against a 5% limit must not read as 9%.
const percent = (share) => `${share < 0.1 ? +(share * 100).toFixed(1) : Math.round(share * 100)}%`;

async function load() {
  const r = await fetch("data/evidence.json").catch(() => null);
  return r?.ok ? r.json() : null;
}

export async function evidence(main) {
  setTitle(t("evidence"));
  const page = h("article", { class: "evidence" }, h("h1", null, t("evidence")), h("p", { class: "intro" }, t("evidenceIntro")));
  main.replaceChildren(page);
  const data = await load().catch(() => null);
  if (!data) { page.append(h("p", { class: "quiet-note" }, t("evidenceNone"))); return; }
  page.append(h("p", { class: "mono run" }, [
    data.generated_at && t("evidenceDate", String(data.generated_at).slice(0, 10)), t("split")[data.split], data.commit && t("commit", data.commit),
  ].filter(Boolean).join(" · ")));
  for (const table of data.tables || []) {
    page.append(h("section", { id: `table-${table.id}` },
      h("h2", null, say(table.title)),
      say(table.note) ? h("p", { class: "about" }, say(table.note)) : null,
      h("table", { class: "tally" },
        h("thead", null, h("tr", null, h("th", { scope: "col" }, h("span", { class: "visually-hidden" }, say(table.title))),
          h("th", { scope: "col" }, t("count")), h("th", { scope: "col" }, t("rate")), h("th", { scope: "col" }, t("range")))),
        h("tbody", null, (table.rows || []).map(row))),
      table.command ? h("p", { class: "command" }, `${t("printedBy")} `, h("code", null, table.command)) : null));
  }
}

const signed = (share) => `${share < 0 ? "\u2212" : "+"}${Math.abs(share * 100).toFixed(1)}`;

function row(r) {
  const name = h("th", { scope: "row" }, say(r.label), say(r.note) ? h("span", { class: "row-note" }, say(r.note)) : null);
  if (r.type === "not_run") return h("tr", null, name, h("td", { colspan: 3 }, t("notRun")));
  if (r.type === "value") return h("tr", null, name, h("td", { colspan: 3 }, `${r.value} ${r.unit || ""}`.trim()));
  if (r.type === "diff") {
    return h("tr", null, name, h("td", null, t("questions", r.m)), h("td", null, r.diff == null ? "–" : signed(r.diff)),
      h("td", { class: "range" }, r.diff == null ? "–" : t("points", `${signed(r.low)} – ${signed(r.high)}`)));
  }
  const known = r.m > 0;
  return h("tr", null, name,
    h("td", null, t("of", r.n, r.m)),
    h("td", null, known ? percent(r.n / r.m) : "–"),
    // The range is drawn as well as printed: a line from low to high on a rule that runs 0 to 100%.
    h("td", { class: "range" }, known && r.low != null ? [h("span", null, `${percent(r.low)}–${percent(r.high)}`),
      h("span", { class: "span", "aria-hidden": "true", style: { "--low": r.low, "--high": r.high, "--at": r.n / r.m } }, h("i"), h("b"))] : "–"));
}
