// Records the demo film from the real site: screenshots with a burned-in caption, joined by ffmpeg.
//
//   (cd web && python3 -m http.server 8137 --bind 127.0.0.1 &)
//   PW=/path/to/node_modules/playwright-core CHROME=/path/to/chrome-headless-shell node scripts/film.mjs
//
// Every search must show the heading named for it, or the recording stops: the film cannot claim
// a result the site does not give. Writes build/film/shyampatt.mp4.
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
const heading = async (text) => page.getByRole('heading', { name: text }).first().waitFor({ timeout: 15000 });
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

// 2-3. A question, then the board it was found on
caption = 'Ask a question. It finds the handwritten line that answers it.';
let used = await ask('when are two elements of a group called conjugate');
await heading('Checked: the line is on this board');
await frame(9 - used);
await page.locator('main a[href^="#/m/phys-group-theory"]').first().click();
await nap(900);
caption = 'The board itself, and what Patram 1.5 read from the handwriting.';
await frame(7);

// 4. Hinglish
await open('#/');
caption = 'A Hinglish question, an English lecture. It returns the formula.';
used = await ask('specific fuel consumption ka formula aur unit kya hai');
await heading('Checked: the line is on this board');
await frame(9 - used);

// 5. Hindi
caption = 'A Hindi question finds the lines on an English slide.';
used = await ask('पहली और दूसरी हरित क्रांति में क्या अंतर है');
await heading('Checked: the line is on this board');
await toElement('#q', 24);
await frame(9 - used);

// 6. Not found
caption = 'These lectures do not answer this. It says so, and shows the boards it checked.';
used = await ask('why use twin spool instead of single spool in turbojet engine');
await heading('Not found in these lectures');
await frame(Math.max(3, 8 - used));
await toElement('main h2 >> text=Not found', 20);
await frame(3.5);

// 7. A question nobody checked
caption = 'Those were test questions, checked in advance. A new one is only searched.';
await ask('negative cycle');
await heading('Search matches, not checked');
await frame(5.5);

// 8-11. GATE
await open('#/gate');
caption = 'A harder test: tutors solve GATE questions by hand. The official key is the judge.';
await frame(8);
for (const [hash, text] of [
  ['#/gate?branch=MA&year=2025&state=match', 'Patram and a second model read the same number. It matches the key.'],
  ['#/gate?branch=CE&year=2022&state=differ', 'Both read the same number, but the key differs. This counts as wrong.'],
  ['#/gate?branch=AE&year=2022&state=review', 'The two readings disagree. No answer is given; a person looks.'],
]) {
  await open(hash); await page.reload({ waitUntil: 'networkidle' }); await toElement('.gate-row', 16);
  caption = text;
  await frame(8);
}

// 12. The held-back totals
await open('#/evidence'); await toElement('#table-E8', 8);
caption = '316 held-back videos: 214 right, 20 wrong, 82 left to a person.';
await frame(8);

// 13. The target we missed, in the write-up's own words
await page.goto('file://' + ROOT + 'docs/writeup.html');
await page.addStyleTag({ content: 'html{background:#fff}body{zoom:1.45;margin:0 auto;padding:0 6mm}' });
await nap(500);
await page.getByRole('heading', { name: 'Failures' }).evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 40));
caption = 'We missed our own target: 8.5% of accepted answers are wrong. The limit was 5%.';
await frame(10);

// 14-16. Finding the board
await open('#/evidence');
await page.getByText('Tesseract boards + captions: right board first after the second look', { exact: true }).first()
  .evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 120));
await nap(250);
caption = 'Finding the board, 204 questions: right board first for 134 with Patram, 117 with Tesseract.';
await frame(8);
await toElement('#table-E0b', 40);
caption = 'A lead of 8.3 points. The range is −0.5 to +17.7: likely better, not proven.';
await frame(7);
await open('#/');
await page.getByText('All 334 test questions, right and wrong').click();
await toElement('details.advance', 150);
caption = 'It misses often: 112 of 204 got the right board, 19 a wrong one.';
await frame(7);

// 17. Handwriting
await open('#/evidence');
const paper = page.locator('#table-H-heldout-paper');
caption = 'Handwriting on paper: Patram 1.5 read 514 of 593 symbols. Ordinary OCR read 99.';
for (const [row, seconds] of [['Tesseract: symbols recall', 3.5], ['Patram 1.5 (strict prompt): symbols recall', 4.5]]) {
  await paper.getByText(row).first().evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 300));
  await nap(250);
  await frame(seconds);
}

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
caption = 'Shyampatt. Code, data and every number: github.com/AkashKumar7902/shyampatt';
await frame(6);

await browser.close();
if (errors.length) throw new Error('page errors: ' + errors.join('; '));
writeFileSync(OUT + 'list.txt', shots.map(([f, s]) => `file '${f}'\nduration ${s.toFixed(3)}`).join('\n') + `\nfile '${shots.at(-1)[0]}'\n`);
execFileSync('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', OUT + 'list.txt', '-vf', 'fps=30,format=yuv420p',
  '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-threads', '4', '-t', total.toFixed(3), '-movflags', '+faststart', OUT + 'shyampatt.mp4']);
console.log(`${shots.length} frames, ${total.toFixed(1)} s`);
