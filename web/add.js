// Add your own: a picture goes to the reader, and its reading joins the search for this visit.

import { h, setTitle } from "./ui.js";
import { t } from "./strings.js";
import { api, API, addPicture, headline } from "./data.js";
import { readingPart, waitingLine } from "./moment.js";
import { typeset } from "./math.js";

export function add(main) {
  setTitle(t("add"));
  let gone = false, busy = false, poll = 0;
  const state = h("p", { class: "health", role: "status" });
  const input = h("input", { type: "file", id: "picture", accept: "image/jpeg,image/png,image/webp", class: "visually-hidden" });
  const drop = h("label", { class: "drop", for: "picture" }, h("span", { class: "choose" }, t("choose")), h("span", { class: "or-drop" }, ` ${t("orDrop")}`));
  const out = h("div", { class: "result", "aria-live": "polite" });
  main.replaceChildren(h("article", { class: "add" }, h("h1", null, t("add")), h("p", { class: "intro" }, t("addIntro")), state, input, drop,
    API ? h("p", { class: "by" }, t("addPrivacy")) : null, out));

  const setHealth = (name) => {
    state.textContent = t("health")[name];
    state.className = name === "down" ? "health failed" : "health";
    // With no reader there is nobody to send a picture to, so the control says so by being off.
    const off = name === "none" || name === "down";
    input.disabled = off;
    drop.classList.toggle("off", off);
  };
  async function check() {
    let name = "down";
    try { const got = await api.health(); name = ["awake", "waking", "asleep"].includes(got.reader) ? got.reader : "asleep"; } catch { /* stays "down" */ }
    if (gone) return;
    setHealth(name);
    if (name !== "awake") poll = setTimeout(check, 15000);
  }
  if (API) { setHealth("checking"); check(); } else setHealth("none");

  async function take(file) {
    if (!file || busy || input.disabled) return;
    if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return out.replaceChildren(h("p", { class: "failed" }, t("notPicture")));
    if (file.size > 10 * 1024 * 1024) return out.replaceChildren(h("p", { class: "failed" }, t("tooLarge")));
    busy = true;
    const url = URL.createObjectURL(file);
    const picture = h("img", { src: url, alt: t("yourPicture") });
    const right = h("div", { class: "right" }, waitingLine(t("reading")));
    out.replaceChildren(h("div", { class: "columns" }, h("section", { class: "left" }, h("h2", null, t("yourPicture")), h("figure", null, picture)), right));
    try {
      const got = await api.read(file);
      if (typeof got.md !== "string" || !got.reader) throw new Error("no reading");
      await picture.decode().catch(() => {});
      const m = addPicture(url, [picture.naturalWidth || 4, picture.naturalHeight || 3], got);
      const part = readingPart([m]);
      const words = headline(m.lec, m.kf);
      if (got.cut_off) part.append(h("p", { class: "failed" }, t("cutOff")));
      part.append(h("p", { class: "mono" }, Number.isFinite(got.seconds) ? t("readIn", got.seconds.toFixed(1)) : ""),
        h("p", { class: "quiet-note" }, t("searchable"), " ", h("a", { href: words ? `#/?q=${encodeURIComponent(words)}` : "#/" }, t("searchIt"))));
      right.replaceChildren(part);
      typeset(right);
    } catch (e) {
      const why = { reader_asleep: t("health").asleep, daily_cap: t("daily_cap"), rate_limited: t("rate_limited") }[e.reason];
      if (why) right.replaceChildren(h("p", { class: "quiet-note" }, why), h("p", null, h("button", { type: "button", class: "text", onclick: () => take(file) }, t("tryAgain"))));
      else right.replaceChildren(h("p", { class: "failed" }, t("readFailed")), h("p", null, h("button", { type: "button", class: "text", onclick: () => take(file) }, t("tryAgain"))));
    }
    busy = false;
  }
  input.addEventListener("change", () => { take(input.files[0]); input.value = ""; });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); take(e.dataTransfer.files[0]); });
  return () => { gone = true; clearTimeout(poll); };
}
