// Run by tests/test_web.py (or: node tests/web_search.mjs). Checks the word search the browser does.
import assert from "node:assert/strict";
import { WordIndex, sounds, sameQuestion, isFormula } from "../web/search.js";
import { mathParts } from "../web/mathline.js";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const same = (a, b) => assert.ok(sounds(a).some((k) => sounds(b).includes(k)), `${a} ${sounds(a)} / ${b} ${sounds(b)}`);
const differ = (a, b) => assert.ok(!sounds(a).some((k) => sounds(b).includes(k)), `${a} and ${b} must stay apart`);

// One word in Hinglish, in Devanagari, and in the usual misspellings.
same("samikaran", "समीकरण"); same("sameekaran", "समीकरण"); same("sambandh", "संबंध"); same("vidyut", "विद्युत");
same("siddhant", "सिद्धांत"); same("ganit", "गणित"); same("tapmaan", "तापमान");
// English terms as a Hindi-medium student types them.
for (const [en, hi] of [["capacitor", "कैपेसिटर"], ["matrix", "मैट्रिक्स"], ["polynomial", "पॉलिनोमियल"], ["equation", "इक्वेशन"],
  ["temperature", "टेम्परेचर"], ["function", "फंक्शन"], ["voltage", "वोल्टेज"], ["circuit", "सर्किट"], ["feasibility", "फीजिबिलिटी"],
  ["current", "करंट"], ["theorem", "थ्योरम"], ["software", "सॉफ्टवेयर"], ["waterfall", "वाटरफॉल"]]) same(en, hi);
differ("capacitor", "मैट्रिक्स"); differ("samikaran", "संबंध"); differ("voltage", "current");
assert.deepEqual(sounds("लूप"), [], "too short to tell apart");
assert.deepEqual(sounds("x1"), []);

const index = new WordIndex();
[["a", "समीकरण हल कीजिए"], ["b", "RC circuit: capacitor voltage"], ["c", "Feasibility study"]].forEach(([id, plain], kf) =>
  index.add({ id, lec: "l", kf, source: "board", plain, md: plain }));
const ids = (q) => index.search(q).boards.map((g) => g.moment.id);
assert.deepEqual(ids("samikaran"), ["a"]);
assert.deepEqual(ids("समीकरण"), ["a"]);
assert.deepEqual(ids("कैपेसिटर वोल्टेज"), ["b"]);
assert.deepEqual(ids("फीजिबिलिटी"), ["c"]);
assert.ok(index.search("कैपेसिटर ").boards[0].hits.has("capacitor"), "the word on the board is what gets marked");
assert.deepEqual(ids("eigenvalue"), []);
index.add({ id: "e", lec: "l", kf: 8, source: "board", plain: "samikaran model", md: "" });
assert.ok(ids("sameekaran").includes("e"), "a long vowel written either way");
assert.deepEqual(ids("middle "), [], "English words that share consonants stay apart");
// A word the collection does hold is never widened to its sound-alikes.
index.add({ id: "d", lec: "l", kf: 9, source: "board", plain: "capcitor", md: "" });
assert.deepEqual(ids("capacitor "), ["b"]);

assert.equal(sameQuestion("  What is  X? "), sameQuestion("what is x"));
assert.notEqual(sameQuestion("what is x"), sameQuestion("what is y"));
assert.ok(isFormula({ kind: "formula", md: "$$ a = b $$" }));
assert.ok(!isFormula({ kind: "formula", md: "$F$" }));
assert.ok(!isFormula({ kind: "text", md: "a = b" }));

// ---- mathematics in a copied line
const tex = (line) => mathParts(line).filter((p) => p.tex).map((p) => p.tex);
assert.deepEqual(tex("Such that F(a_i) = G(a_i) for all i=1, then F=G."), ["F(a_i) = G(a_i)", "i=1", "F=G"]);
assert.deepEqual(tex("Maintenance phase consumes maximum effort."), []);
assert.deepEqual(tex("A stands for Physiography"), []);
assert.deepEqual(tex("s.f.c=\\frac{\\dot{m}_{f}}{F_{n}}"), ["s.f.c=\\frac{\\dot{m}_{f}}{F_{n}}"]);
assert.deepEqual(tex("s.t. g x g⁻¹ = y"), ["g x g^{-1} = y"]);
assert.deepEqual(tex("so exe⁻¹ = x"), ["exe^{-1} = x"]);
assert.deepEqual(tex("sum of δ(vk) + 1 = 2"), ["δ(vk) + 1 = 2"]);
assert.deepEqual(tex("S = {0,1,2}"), ["S = \\{0,1,2\\}"], "a set keeps its braces");
assert.deepEqual(tex("p = (1 3 7)(2 5)"), ["p = (1\\; 3\\; 7)(2\\; 5)"], "spaces between numbers are kept");
// Every line on the site: nothing is lost on the way, and KaTeX takes nearly all of it.
const katex = createRequire(import.meta.url)("../web/vendor/katex/katex.min.js");
const lines = JSON.parse(readFileSync(new URL("../web/data/checked.json", import.meta.url))).questions.flatMap((q) => q.results).map((r) => r.line).filter(Boolean);
let set = 0; const refused = [];
for (const line of lines.flatMap((l) => l.split("\n"))) {
  const parts = mathParts(line);
  assert.equal(parts.map((p) => p.text ?? p.raw).join(""), line);
  for (const p of parts) if (p.tex) try { katex.renderToString(p.tex, { throwOnError: true, strict: "ignore" }); set++; } catch (e) { refused.push(p.tex); }
}
if (process.argv.includes("-v")) console.log(set, "set; refused:", refused);
assert.ok(set > 0 && refused.length < set / 10, `refused ${refused}`);
console.log("ok");
