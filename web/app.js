// Starts the page: top bar, routes, language.

import { h, joinNames } from "./ui.js";
import { t, lang, setLang } from "./strings.js";
import { store, loadCorpus } from "./data.js";
import { home } from "./home.js";

const main = document.getElementById("main");
let leave = null;      // clean-up of the screen being left
let visit = 0;         // guards against a slow screen drawing over a newer one
const scrolled = new Map(); // where the visitor was in each list of results, for the way back
history.scrollRestoration = "manual";

function route() {
  const [path, query] = location.hash.replace(/^#/, "").split("?");
  const [, name = "", ...rest] = path.split("/");
  let arg = rest.join("/");
  try { arg = decodeURIComponent(arg); } catch { /* a mangled link falls through to "no such page" */ }
  return { name, arg, params: new URLSearchParams(query) };
}

function topBar(current) {
  const link = (name, word) => h("a", { href: `#/${name}`, "aria-current": current === name ? "page" : null }, t(word));
  document.getElementById("top").replaceChildren(
    h("a", { class: "wordmark", href: "#/" }, h("span", { lang: "hi" }, "श्यामपट्ट"), " Shyampatt"),
    h("nav", { "aria-label": t("nav") }, link("l", "lectures"), link("gate", "gate"), link("evidence", "evidence"), link("add", "add")),
    h("button", { type: "button", class: "text lang", lang: lang === "en" ? "hi" : "en", "aria-label": t("otherLangName"), onclick: () => {
      setLang(lang === "en" ? "hi" : "en");
      show();
      document.querySelector(".lang").focus();
    } }, t("otherLang")));
  document.getElementById("skip").textContent = t("skip");
  document.documentElement.lang = lang;
}

// Whose lectures these are, under every screen. Names and licence come from the data.
function footer() {
  const real = (store.corpus?.lectures || []).filter((l) => !l.lec_id.startsWith("fx-"));
  const each = (key) => [...new Set(real.map((l) => l[key]).filter(Boolean))];
  document.getElementById("foot").replaceChildren(...(real.length ? [
    h("p", null, t("credits", joinNames([...new Set(real.map((l) => l.institute.replace(/ \(.*$/, "")))])), " ", each("licence").length ? t("licenceNptel", joinNames(each("licence"))) + ". " : "",
      h("a", { href: "#/l" }, t("creditsEach")))] : []),
    h("p", null, t("notAffiliated")));
}

async function show() {
  const mine = ++visit;
  const { name, arg, params } = route();
  leave?.();
  leave = null;
  topBar(name);
  document.body.dataset.screen = name || "home";
  footer();

  let result;
  if (name === "evidence" || name === "gate") {
    if (name === "gate") { const page = await (await import("./gate.js")).gatePage(); result = (el) => page(el, params); }
    else result = (await import("./evidence.js")).evidence;
    if (!store.corpus) loadCorpus().then(footer, () => {}); // the footer names the lecturers' institutes here too
  } else {
    if (!store.corpus) {
      main.replaceChildren(h("p", { class: "quiet-note loading" }, t("loading")));
      try { await loadCorpus(); footer(); } catch {
        if (mine === visit) main.replaceChildren(h("p", { class: "failed" }, t("loadFailed")));
        return;
      }
    }
    // Search can start without the readings; the other screens are made of them.
    if (name === "m" || (name === "l" && arg)) {
      try { await store.ready; } catch {
        if (mine === visit) main.replaceChildren(h("p", { class: "failed" }, t("loadFailed")));
        return;
      }
    }
    if (name === "") result = (el) => home(el, params);
    else if (name === "m") { const s = await import("./moment.js"); result = (el) => s.moment(el, arg, Number(params.get("t"))); }
    else if (name === "l") { const s = await import("./lecture.js"); result = (el) => (arg ? s.lecture(el, arg) : s.lectures(el)); }
    else if (name === "add") result = (await import("./add.js")).add;
  }
  if (mine !== visit) return;
  const done = result ? result(main) : false;
  if (done === false) main.replaceChildren(h("p", { class: "quiet-note" }, t("noRoute")), h("p", null, h("a", { href: "#/" }, t("backToSearch"))));
  if (typeof done === "function") leave = done;
}

let here = location.hash;
addEventListener("scroll", () => scrolled.set(here, scrollY), { passive: true });
addEventListener("hashchange", async () => {
  const back = scrolled.get(location.hash) || 0;
  here = null; // the old page scrolling as it is torn down is not the visitor scrolling
  await show();
  here = location.hash;
  // Screen readers and the Tab key start from the new page, not from where the old link was.
  if (route().name) main.focus({ preventScroll: true });
  scrollTo(0, route().name ? 0 : back);
});

addEventListener("keydown", (e) => {
  if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, textarea")) return;
  e.preventDefault();
  const field = document.getElementById("q");
  if (field) { field.focus(); field.select(); }
  else { location.hash = "#/"; addEventListener("hashchange", () => setTimeout(() => document.getElementById("q")?.focus(), 50), { once: true }); }
});

show();
