// Word search, entirely in the browser: a small BM25 index over the moments.
//
// It answers on every keystroke, before any server does, and it is all there is when the server is
// away. It only knows words. Meaning and other languages are the server's part.

// Greek letters are written as letters by some readings and as commands by others.
const GREEK = {
  α: "alpha", β: "beta", γ: "gamma", δ: "delta", ε: "epsilon", ϵ: "epsilon", ζ: "zeta", η: "eta", θ: "theta",
  ι: "iota", κ: "kappa", λ: "lambda", μ: "mu", ν: "nu", ξ: "xi", π: "pi", ρ: "rho", σ: "sigma", ς: "sigma",
  τ: "tau", υ: "upsilon", φ: "phi", ϕ: "phi", χ: "chi", ψ: "psi", ω: "omega", "∑": "sum", "∫": "int", "∞": "infty",
};

// LaTeX that only arranges the page. Left in, "left" and "text" would match ordinary words.
const LAYOUT = /\\(?:left|right|begin|end|text\w*|math(?:rm|bf|bb|cal|sf|it)|operatorname|quad|qquad|displaystyle|limits|hline|big\w*)\b\*?(?:\{(?:[a-z]*matrix|array|aligned?|cases|equation|gathered|split)\*?\})?/gi;

const WORD = /\d+(?:\.\d+)?|[\p{L}\p{M}\u200c\u200d]+|[∑∫∞]/gu;

// Words that carry no topic. Without this list "what is the formula" would light the whole wall.
const STOP = new Set((
  "a an the of in on at to for from by with and or is are was were be been do does did can could will would should " +
  "what which who whom whose when where why how it its this that these those there i we you he she they me my our your " +
  "as if than then so not no about into over between any some all give show tell find explain define " +
  "kya hai hain ka ki ke ko se mein par aur kaise kyon kyun kyu kab kahan kaun kitna kitne hota hoti hote tha thi the ye yeh woh wo bhi " +
  "lagta lagti lagte lekar karna karta karti karte sakta sakti sakte wala wali wale tarika tarike baad alawa hue hone jab " +
  "लगता लगती लगते लेकर करना करता करती करते सकता सकती सकते वाला वाली वाले तरीका तरीके बाद अलावा हुए होने जब " +
  "क्या है हैं का की के को से में मे पर और कैसे क्यों कब कहाँ कहां कौन कितना कितने कितनी होता होती होते था थी थे यह ये वह वो भी बताओ बताइए लिखा किस किसी एक ने तो"
).split(" ").map((w) => w.normalize("NFKC").replace(/ँ/g, "ं")));

// One spelling for one word: lower case, one nasal sign in Hindi, plain English plurals dropped.
export function fold(word) {
  let w = word.normalize("NFKC").toLowerCase().replace(/[\u200c\u200d]/g, "").replace(/ँ/g, "ं");
  if (GREEK[w]) return GREEK[w];
  if (w.length > 3 && /^[a-z]+$/.test(w)) {
    if (w === "matrices") return "matrix";
    if (w === "vertices") return "vertex";
    if (w.endsWith("ies") && w.length > 4 && w !== "series") return w.slice(0, -3) + "y";
    if (/(?:ss|x|ch|sh)es$/.test(w)) return w.slice(0, -2);
    if (w.endsWith("s") && !/(?:ss|us|is|as|series)$/.test(w)) return w.slice(0, -1);
  }
  return w;
}

export function tokens(text) {
  const found = text.replace(LAYOUT, " ").match(WORD);
  return found ? found.map(fold) : [];
}

// ---- the same word in two scripts
//
// "samikaran" and "समीकरण" are one word, and so are "capacitor" and "कैपेसिटर". Both spellings are cut
// down to the consonants one hears, because vowels are where the spellings disagree. This is rough
// on purpose, and is asked only when a word itself is nowhere in the collection.
const NAGARI = {
  क: "k", ख: "k", ग: "g", घ: "g", च: "c", छ: "c", ज: "j", झ: "j", ट: "t", ठ: "t", ड: "d", ढ: "d", त: "t", थ: "t", द: "d", ध: "d",
  ङ: "n", ञ: "n", ण: "n", न: "n", "ं": "n", प: "p", फ: "f", ब: "b", भ: "b", म: "m", र: "r", "ृ": "r", ऋ: "r", ल: "l", ळ: "l", व: "v",
  श: "s", ष: "s", स: "s", ह: "h",
};
const LATIN = [
  [/gy(?=a)/g, "g"], [/[ts]ion/g, "sn"], [/ture/g, "Cr"], [/ph/g, "f"], [/ck/g, "k"], [/qu/g, "kv"], [/x/g, "ks"], [/[cs]h/g, (m) => (m === "ch" ? "C" : "s")],
  [/c(?=[eiy])/g, "s"], [/c/g, "k"], [/C/g, "c"], [/g(?=e(?!t)|y)/g, "j"], [/([tdbkgj])h/g, "$1"], [/w/g, "v"], [/z/g, "j"], [/q/g, "k"], [/(?!^)y/g, ""],
];

export function sounds(word) {
  const w = word.normalize("NFKC").toLowerCase().replace(/ँ/g, "ं");
  let key;
  if (/^[a-z]+$/.test(w)) key = LATIN.reduce((s, [from, to]) => s.replace(from, to), w).replace(/(?!^)[aeiou]/g, "").replace(/^[aeiou]/, "a");
  else if (/^[\u0900-\u097f]+$/.test(w)) {
    key = [...w.replace(/ज्ञ/g, "ग")].map((c, i) => NAGARI[c] || (i ? "" : /[अ-औ]/.test(c) ? "a" : c === "य" ? "y" : "")).join("");
  } else return [];
  key = key.replace(/n(?=[pb])/g, "m").replace(/(.)\1+/g, "$1");
  if (key.length < 3) return []; // too little left to tell words apart
  // Hindi writes the s of "phase" and "feasible" as it sounds, with ज.
  return key.includes("j") ? [key, key.replace(/j/g, "s")] : [key];
}

export function parseQuery(text) {
  // Someone typing "P(A|B)" means the letters; someone typing "what is a matrix" does not.
  const symbolic = /[=()|^_\\+*/<>]/.test(text);
  const words = tokens(text);
  const seen = new Set(), terms = [];
  words.forEach((word, i) => {
    const single = word.length === 1 && /[a-z]/.test(word);
    if (seen.has(word) || (single ? !symbolic : STOP.has(word))) return;
    seen.add(word);
    // The last word may still be half typed, so it also matches words that begin with it.
    terms.push({ word, prefix: i === words.length - 1 && word.length >= 2 && !/\s$/.test(text) });
  });
  return terms.slice(0, 24); // one bit per term in a 32-bit mask
}

const K1 = 1.3, B = 0.6;
// How much of the question's weight a board must hold to count as a match. Rare words weigh more, so
// for "bayes theorem" a board with only "theorem" stays dark.
const ENOUGH = 0.6;

export class WordIndex {
  constructor() {
    this.docs = [];        // moments, in order
    this.lengths = [];
    this.postings = new Map(); // word -> [doc, count, doc, count, ...]
    this.total = 0;
    this.sorted = null;
    this.heard = null;     // sound -> words, built the first time it is needed
  }

  add(moment) {
    const id = this.docs.push(moment) - 1;
    const words = tokens(moment.plain || moment.md);
    const counts = new Map();
    for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
    for (const [w, n] of counts) {
      let list = this.postings.get(w);
      if (!list) this.postings.set(w, (list = []));
      list.push(id, n);
    }
    this.lengths.push(words.length);
    this.total += words.length;
    this.sorted = this.heard = null;
  }

  // Adding thousands of moments at once would freeze a cheap phone, so the work is cut into slices.
  async addAll(moments) {
    let start = performance.now();
    for (const m of moments) {
      this.add(m);
      if (performance.now() - start > 12) {
        await new Promise((done) => setTimeout(done));
        start = performance.now();
      }
    }
    this.vocabulary();
  }

  vocabulary() {
    return (this.sorted ??= [...this.postings.keys()].sort());
  }

  // Words of the collection that sound like this one, in either script.
  alike(word) {
    if (!this.heard) {
      this.heard = new Map();
      for (const w of this.postings.keys()) {
        const [key] = sounds(w);
        if (key) push(this.heard, key, w);
      }
    }
    const found = [...new Set(sounds(word).flatMap((key) => this.heard.get(key) || []))];
    // Between two words in Latin letters the consonants are not enough ("middle", "model"): there only
    // the length of a vowel may differ, as in "sameekaran" and "samikaran".
    const latin = (w) => /^[a-z]/.test(w), short = (w) => w.replace(/ee/g, "i").replace(/oo/g, "u").replace(/(.)\1/g, "$1");
    return latin(word) ? found.filter((w) => !latin(w) || short(w) === short(word)) : found;
  }

  expand(word) {
    const all = this.vocabulary();
    let lo = 0, hi = all.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (all[mid] < word) lo = mid + 1; else hi = mid; }
    const out = [];
    while (lo < all.length && all[lo].startsWith(word) && out.length < 200) out.push(all[lo++]);
    return out;
  }

  // -> { terms, boards, near, spoken }. Boards are grouped: several blocks of one board are one entry.
  search(text, { lec } = {}) {
    const terms = parseQuery(text);
    const empty = { terms, boards: [], near: [], spoken: [] };
    if (!terms.length || !this.docs.length) return empty;
    const N = this.docs.length, average = this.total / N || 1;
    const score = new Float32Array(N), mask = new Uint32Array(N), touched = [], words = new Map();
    const weights = [];
    terms.forEach((term, bit) => {
      let forms = term.prefix ? this.expand(term.word) : this.postings.has(term.word) ? [term.word] : [];
      if (!forms.length) forms = this.alike(term.word);
      const counts = new Map();
      for (const form of forms) {
        const list = this.postings.get(form);
        for (let i = 0; i < list.length; i += 2) {
          const doc = list[i];
          // A whole-word match outranks a longer word that merely starts the same way.
          counts.set(doc, (counts.get(doc) || 0) + list[i + 1] * (form === term.word ? 1 : 0.6));
          if (!words.has(doc)) words.set(doc, new Set());
          words.get(doc).add(form);
        }
      }
      const idf = Math.log(1 + (N - counts.size + 0.5) / (counts.size + 0.5));
      weights.push(idf);
      for (const [doc, tf] of counts) {
        if (!mask[doc]) touched.push(doc);
        mask[doc] |= 1 << bit;
        score[doc] += idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * this.lengths[doc] / average));
      }
    });
    const whole = weights.reduce((a, b) => a + b, 0) || 1;
    const covered = (bits) => weights.reduce((sum, w, i) => sum + ((bits >>> i) & 1 ? w : 0), 0) / whole;

    const groups = new Map();
    for (const doc of touched) {
      const m = this.docs[doc];
      if (lec && m.lec !== lec) continue;
      const key = m.source === "speech" ? m.id : boardKey(m.lec, m.kf);
      const g = groups.get(key);
      if (!g) groups.set(key, { key, moment: m, score: score[doc], best: score[doc], bits: mask[doc], kfs: new Set(m.kfs || [m.kf]), hits: new Set(words.get(doc)) });
      else {
        g.bits |= mask[doc];
        for (const kf of m.kfs || [m.kf]) g.kfs.add(kf);
        g.score += score[doc] * 0.3;
        for (const w of words.get(doc)) g.hits.add(w);
        if (score[doc] > g.best) { g.best = score[doc]; g.moment = m; }
      }
    }
    const out = empty;
    for (const g of groups.values()) {
      g.coverage = covered(g.bits >>> 0);
      g.score *= g.coverage;
      const good = g.coverage >= ENOUGH;
      if (g.moment.source === "speech") { if (good) out.spoken.push(g); }
      else (good ? out.boards : out.near).push(g);
    }
    for (const list of [out.boards, out.near, out.spoken]) list.sort((a, b) => b.score - a.score);
    return out;
  }
}

function push(map, key, value) { if (map.has(key)) map.get(key).push(value); else map.set(key, [value]); }

// A question is looked up in checked.json by its words; case, spacing and the question mark do not matter.
export const sameQuestion = (text) => text.normalize("NFKC").toLowerCase().replace(/[?？।.\s]+$/u, "").replace(/\s+/g, " ").trim();

// A formula worth filtering for says something: a lone "$F$" beside a drawing does not count.
export const isFormula = (m) => m.kind === "formula" && /[=<>]|\\(?:d?frac|int|sum|prod|partial|leq?|geq?|neq?|in|to|mapsto|rightarrow|Rightarrow)(?![a-zA-Z])/.test(m.md);

export const boardKey = (lec, kf) => `${lec}:${kf}`;
