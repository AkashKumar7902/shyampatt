// Finds the mathematics in a line the checker copied off a board, so that KaTeX can set it.
//
// The line comes as people type it: "Such that F(a_i) = G(a_i) for all i, then F=G." Words stay words;
// what stands between them is mathematics if it holds a sign that says so. Nothing is guessed: a piece
// KaTeX refuses is shown as it was copied (math.js).

const SIGN = /[=_^\\∈∃∀∑∫∏√≤≥≠≡≈⊕⊙∪∩→⇒<>]|[α-ωΓΔΘΛΣΦΨΩ∅]/;
// One LaTeX command, one word of prose (two letters or more), a run of spaces, or one character.
const PIECE = /\\[a-zA-Z]+|\\.|s\.t\.|i\.e\.|[A-Za-z]{2,}(?![A-Za-z_^⁻⁰¹²³⁴-⁹₀-₉])|\s+|[\s\S]/gu;
const RAISED = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", LOWERED = "₀₁₂₃₄₅₆₇₈₉₊₋", PLAIN = "0123456789+-";
const FUNCTION = /^(?:sin|cos|tan|log|ln|exp|lim|max|min|det|deg|dim|ker|sup|inf)$/;

// -> [{text}] and [{tex, raw}] in reading order; the raws and texts joined give the line back.
export function mathParts(line) {
  const parts = [];
  let run = "", depth = 0;
  const say = (text) => { if (!text) return; const last = parts.at(-1); if (last && "text" in last) last.text += text; else parts.push({ text }); };
  const close = () => {
    const [, before, raw, after] = /^([\s,;:.)•|–-]*)([\s\S]*?)([\s,;:.(•|]*)$/.exec(run);
    if (raw && SIGN.test(raw)) { say(before); parts.push({ tex: toTex(raw), raw }); say(after); } else say(run);
    run = "";
  };
  for (const [piece] of line.matchAll(PIECE)) {
    const word = /^(?:[A-Za-z]{2,}|s\.t\.|i\.e\.)$/.test(piece) && !FUNCTION.test(piece);
    // "vk" in "δ(vk)" is the argument of a function, not a word.
    const argument = /[a-zA-Zα-ω]\($/.test(run) && piece.length === 2;
    if (word && !depth && !argument) { close(); say(piece); continue; }
    if (piece === "{") depth++; else if (piece === "}") depth = Math.max(0, depth - 1);
    run += piece;
  }
  close();
  return parts;
}

function toTex(raw) {
  const s = raw
    .replace(new RegExp(`[${RAISED}]+`, "g"), (m) => `^{${[...m].map((c) => PLAIN[RAISED.indexOf(c)]).join("")}}`)
    .replace(new RegExp(`[${LOWERED}]+`, "g"), (m) => `_{${[...m].map((c) => PLAIN[LOWERED.indexOf(c)]).join("")}}`)
    .replace(/\^\(([^()]*)\)/g, "^{$1}")
    .replace(/=>/g, "\\Rightarrow ").replace(/->/g, "\\to ")
    .replace(/(^|[^\\])([%&#])/g, "$1\\$2")
    // KaTeX drops spaces, and "(1 2 3)" is not "(123)".
    .replace(/([\d)]) +(?=[\d(])/g, "$1\\; ")
    .replace(/(^|[^\\a-zA-Z])(sin|cos|tan|log|ln|exp|lim|max|min|det|deg|dim|ker|sup|inf)(?![a-zA-Z])/g, "$1\\$2 ");
  // A brace groups only after _, ^ or a command. Any other is a set, and must be seen.
  let out = "";
  const open = [];
  let closed = false; // the last character closed a group, so the next brace is a second argument
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "\\" && i + 1 < s.length && !/[a-zA-Z]/.test(s[i + 1])) { out += c + s[++i]; closed = false; continue; }
    if (c === "{") { const group = closed || /(?:[_^]|\\[a-zA-Z]+)$/.test(out); open.push(group); out += group ? "{" : "\\{"; closed = false; }
    else if (c === "}") { const group = open.pop() ?? false; out += group ? "}" : "\\}"; closed = group && /\\(?:d|t)?frac$/.test(out.slice(0, out.lastIndexOf("{", out.length - 2)).replace(/\{[^{}]*$/, "")) || (group && /\\(?:d|t)?frac\{(?:[^{}]|\{[^{}]*\})*\}$/.test(out)); }
    else { out += c; closed = false; }
  }
  return out;
}
