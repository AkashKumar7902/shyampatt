// Records the demo film from the real site, the slides and a real notebook run: screenshots with a
// burned-in caption, joined by ffmpeg.
//
//   (cd web && python3 -m http.server 8137 --bind 127.0.0.1 &)
//   PW=/path/to/node_modules/playwright-core CHROME=/path/to/chrome-headless-shell node scripts/film.mjs
//
// Every search must show what its caption says, or the recording stops: the film cannot claim a result
// the site does not give. Writes build/film/shyampatt.mp4.
import { mkdirSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const { chromium } = createRequire(import.meta.url)(process.env.PW ?? 'playwright-core');
const BASE = process.env.BASE ?? 'http://127.0.0.1:8137/';
const OUT = ROOT + 'build/film/';
rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT + 'frames', { recursive: true });

const browser = await chromium.launch({ executablePath: process.env.CHROME });
const page = await (await browser.newContext({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 4 / 3 })).newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));

const shots = [];   // [file, seconds]
let caption = '', total = 0;
const nap = (ms) => page.waitForTimeout(ms);

async function frame(seconds) {
  await page.evaluate((text) => {
    let c = document.getElementById('film-caption');
    if (!c) {
      c = document.createElement('div');
      c.id = 'film-caption';
      c.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:2147483647;background:#171712;color:#fff;'
        + 'font:600 22px/1.35 system-ui,"Noto Sans","Noto Sans Devanagari",sans-serif;padding:11px 30px;text-align:center';
      document.documentElement.appendChild(c);
    }
    c.textContent = text;
    c.style.display = text ? 'block' : 'none';
  }, caption);
  const file = `frames/${String(shots.length).padStart(4, '0')}.png`;
  await page.screenshot({ path: OUT + file });
  shots.push([file, seconds]);
  total += seconds;
}
const open = async (hash) => { await page.goto('about:blank'); await page.goto(BASE + hash, { waitUntil: 'networkidle' }); await nap(500); };
const shows = async (selector) => page.locator(selector).first().waitFor({ timeout: 15000 });
const scrollY = async (y) => { await page.evaluate((v) => window.scrollTo(0, v), y); await nap(250); };
const toElement = async (selector, pad = 70) => {
  await page.locator(selector).first().evaluate((el, p) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - p), pad);
  await nap(250);
};

// Type the question the way a person would, a couple of characters per frame. Returns the time used.
async function ask(text) {
  await page.locator('#q').fill('');
  await toElement('#q', 24);  // keep the answer above the caption
  const chars = [...text], per = 3, seconds = per / 22;
  for (let i = 0; i < chars.length; i += per) {
    await page.locator('#q').focus();
    await page.keyboard.insertText(chars.slice(i, i + per).join(''));
    await frame(seconds);
  }
  await nap(900);
  return Math.ceil(chars.length / per) * seconds;
}

// 1. The product, at once
await open('#/');
caption = 'Shyampatt: search what the teacher wrote on the board.';
await frame(4);

// A question, then the board it was found on
caption = 'Ask a question. It shows the handwritten line that answers it.';
let used = await ask('when are two elements of a group called conjugate');
await shows('.entries.answer .copied');
await frame(9 - used);
await page.locator('main a[href^="#/m/phys-group-theory"]').first().click();
await nap(900);
await page.mouse.move(2, 2);  // or the strip under the pointer pops a preview over the board
await nap(300);
caption = 'Patram 1.5 reads every board. Here is this one, its text and its minute.';
await frame(7);

// Hinglish, Hindi
await open('#/');
caption = 'Ask in Hinglish about an English lecture, and get the formula.';
used = await ask('specific fuel consumption ka formula aur unit kya hai');
await shows('.entries.answer .copied');
await frame(9 - used);
caption = 'Or ask in Hindi.';
used = await ask('पहली और दूसरी हरित क्रांति में क्या अंतर है');
await shows('.entries.answer .copied');
await toElement('#q', 24);
await frame(8 - used);

// Not found
caption = 'These lectures do not answer this one, and it says so.';
used = await ask('why use twin spool instead of single spool in turbojet engine');
await shows('.state-of.not-found');
await frame(Math.max(4, 9 - used));

// What a typed question gets on the site
caption = 'On the website these answers were worked out ahead. A new question gets search matches.';
await ask('negative cycle');
await shows('section.written');
await frame(6);

// GATE
await open('#/gate');
caption = 'A harder test: tutors solve GATE questions by hand, and GATE publishes the answers.';
await frame(8);
for (const [hash, text] of [
  ['#/gate?branch=MA&year=2025&state=match', 'Two readers see the same number, and it matches the official one.'],
  ['#/gate?branch=CE&year=2022&state=differ', 'Both read the same number, but the official one differs. We count this as wrong.'],
  ['#/gate?branch=AE&year=2022&state=review', 'The two readings disagree. No answer is given; a person looks.'],
]) {
  await open(hash); await page.reload({ waitUntil: 'networkidle' }); await toElement('.gate-row', 16);
  caption = text;
  await frame(8);
}

// The results, from the slides
const slide = async (n) => {
  await page.goto('about:blank');
  await page.goto('file://' + ROOT + 'docs/deck.html', { waitUntil: 'networkidle' });
  await page.addStyleTag({ content: 'html{zoom:.75}' });
  await nap(400);
  await page.locator('section').nth(n - 1).evaluate((el) => el.scrollIntoView());
  await nap(300);
};
await slide(5);
caption = '316 held-back videos: 214 right, 20 wrong, 82 left to a person.';
await frame(8);

// The target we missed, in the write-up's own words
await page.goto('file://' + ROOT + 'docs/writeup.html');
await page.addStyleTag({ content: 'html{background:#fff}body{zoom:1.45;margin:0 auto;padding:0 6mm}' });
await nap(500);
await page.getByRole('heading', { name: 'Failures' }).evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 40));
caption = 'We missed our own target: 8.5% of accepted answers are wrong. The limit was 5%.';
await frame(10);

await slide(4);
caption = 'Finding the board: right board first for 134 of 204 questions with Patram, 117 of 204 with ordinary OCR.';
await frame(8);
caption = 'A lead of 8.3 points. The range is −0.5 to +17.7: likely better, not proven.';
await frame(7);
caption = 'Handwriting on paper: Patram 1.5 read 514 of 593 symbols. Ordinary OCR read 99.';
await frame(7);
await slide(6);
caption = 'It misses often: of 204 questions the lectures answer, 73 got “not found”, 19 a wrong board.';
await frame(8);

// 18. A judge's own pages: the lines the real Kaggle run printed, unchanged
const log = JSON.parse(readFileSync(ROOT + 'build/kaggle/try/out/shyampatt-try.log', 'utf8')).map((e) => e.data).join('');
const from = log.indexOf('===== Your questions ====='), to = log.indexOf('===== The final number');
if (from < 0 || to < 0) throw new Error('the notebook run is not where expected');
await page.setContent('<body style="margin:0;background:#fff;font:15px/1.45 \'Noto Sans Mono\',monospace;padding:18px 26px">'
  + '<div style="color:#666;font:13px system-ui;margin-bottom:8px">Output of kaggle/try_your_own.ipynb, run on Kaggle (2 × T4)</div>'
  + '<pre id="o" style="white-space:pre-wrap;margin:0;font:inherit"></pre></body>');
await page.locator('#o').evaluate((el, t) => { el.textContent = t; }, log.slice(from, to).trim());
caption = 'Your own pages: a free Kaggle notebook runs the same reading, search and check.';
await frame(5);
caption = 'It answers from your page, or says not found.';
await frame(7);

// 19. Where it is
await open('#/');
caption = 'Try it: akashkumar7902.github.io/shyampatt · Code: github.com/AkashKumar7902/shyampatt';
await frame(6);

await browser.close();
if (errors.length) throw new Error('page errors: ' + errors.join('; '));
writeFileSync(OUT + 'list.txt', shots.map(([f, s]) => `file '${f}'\nduration ${s.toFixed(3)}`).join('\n') + `\nfile '${shots.at(-1)[0]}'\n`);
execFileSync('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', OUT + 'list.txt', '-vf', 'fps=30,format=yuv420p',
  '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-threads', '4', '-t', total.toFixed(3), '-movflags', '+faststart', OUT + 'shyampatt.mp4']);
console.log(`${shots.length} frames, ${total.toFixed(1)} s`);
