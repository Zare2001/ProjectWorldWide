// Checks the one-screen claim of the dashboard: at common screen sizes, how much of the board is above the fold,
// the smallest text on the page, and that the gauge rewrites every figure. Writes shots to .shots/dash/.
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';

const base = process.argv[2] || 'http://127.0.0.1:4410';
const run = process.argv[3] || '3c2nq5i4';
const out = '.shots/dash';
mkdirSync(out, { recursive: true });
const browser = await launch();
const notes = {};
const errors = [];

async function open(w, h, path, opts = {}) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: opts.dpr || 1, hasTouch: !!opts.touch, reducedMotion: 'reduce' });
  const p = await ctx.newPage();
  p.on('console', (m) => { if (m.type() === 'error') errors.push(`${path} ${w}: ${m.text()}`); });
  p.on('pageerror', (e) => errors.push(`${path} ${w}: ${e.message}`));
  await p.goto(base + path, { waitUntil: 'networkidle' });
  await p.waitForTimeout(400);
  return p;
}

const measure = (p) => p.evaluate(() => {
  const vh = innerHeight, q = (s) => document.querySelector(s), bottom = (s) => { const e = q(s); return e ? Math.round(e.getBoundingClientRect().bottom) : null; };
  const sizes = {};
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode());) {
    if (!n.nodeValue.trim()) continue;
    const el = n.parentElement, cs = getComputedStyle(el), r = el.getBoundingClientRect();
    if (!r.width || cs.visibility === 'hidden' || el.closest('.vh')) continue;
    const k = Math.round(parseFloat(cs.fontSize) * 10) / 10;
    sizes[k] = (sizes[k] || 0) + n.nodeValue.trim().length;
  }
  const figs = [...document.querySelectorAll('[data-k]')];
  return {
    viewport: [innerWidth, vh], page: document.documentElement.scrollHeight, overflow: document.documentElement.scrollWidth > innerWidth,
    bottoms: { h1: bottom('.dh1'), kpis: bottom('.kpis'), charts: bottom('.dmain'), sites: bottom('.dsites table'), board: bottom('.dgrid') },
    figures: figs.length, figuresAboveFold: figs.filter((e) => e.getBoundingClientRect().bottom <= vh).length,
    textSizes: sizes,
  };
});

const read = (p) => p.evaluate(() => ({
  sentence: document.querySelector('[data-r=sentence]').textContent,
  stamp: document.querySelector('[data-r=stamp]').textContent,
  cells: Object.fromEntries([...document.querySelectorAll('[data-k]')].map((e) => [e.dataset.k, e.querySelector('.v').textContent.trim() + ' ' + e.querySelector('.u').textContent.trim()])),
}));

for (const [w, h] of [[1920, 1080], [1440, 900], [1366, 768], [1280, 720]]) {
  const p = await open(w, h, `/runs/${run}/`);
  notes[`${w}x${h}`] = await measure(p);
  await p.screenshot({ path: `${out}/board-${w}x${h}.png` });
  if (w === 1440) {
    await p.screenshot({ path: `${out}/board-1440-full.png`, fullPage: true });
    notes.latest = await read(p);
    const fig = p.locator('.fig');
    await fig.focus();
    for (let i = 0; i < 40; i++) await p.keyboard.press('ArrowLeft');
    await p.waitForTimeout(200);
    notes.older = await read(p);
    await p.screenshot({ path: `${out}/board-1440-older.png` });
    const b = await fig.boundingBox();
    await p.mouse.move(b.x + b.width * 0.3, b.y + b.height * 0.5);
    await p.mouse.move(b.x + b.width * 0.5, b.y + b.height * 0.5, { steps: 6 });
    await p.waitForTimeout(200);
    notes.mid = await read(p);
    await p.screenshot({ path: `${out}/board-1440-mid.png` });
  }
  await p.context().close();
}
for (const path of ['/', '/runs/']) {
  const p = await open(1440, 900, path);
  const name = path === '/' ? 'home' : 'runs';
  notes[name] = await measure(p);
  await p.screenshot({ path: `${out}/${name}-1440.png` });
  await p.screenshot({ path: `${out}/${name}-1440-full.png`, fullPage: true });
  await p.context().close();
}
for (const path of ['/', `/runs/${run}/`, '/runs/']) {
  const p = await open(390, 844, path, { dpr: 2, touch: true });
  const name = path === '/' ? 'home' : path === '/runs/' ? 'runs' : 'board';
  notes[`phone-${name}`] = await measure(p);
  await p.screenshot({ path: `${out}/phone-${name}.png` });
  await p.screenshot({ path: `${out}/phone-${name}-full.png`, fullPage: true });
  await p.context().close();
}
notes.errors = errors;
writeFileSync(`${out}/notes.json`, JSON.stringify(notes, null, 1));
for (const k of ['1920x1080', '1440x900', '1366x768', '1280x720', 'home', 'runs', 'phone-board', 'phone-home', 'phone-runs']) {
  const n = notes[k];
  console.log(k.padEnd(12), 'page', n.page, 'fold', n.viewport[1], 'bottoms', JSON.stringify(n.bottoms), `figures ${n.figuresAboveFold}/${n.figures}`, n.overflow ? 'OVERFLOW' : '', 'sizes', Object.keys(n.textSizes).join(','));
}
console.log('errors', errors.length, errors.slice(0, 5));
await browser.close();
