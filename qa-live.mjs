// Live-path check against a simulated running run (never served publicly).
//   node qa-live.mjs   expects: python3 serve.py --port 4401 --bind 127.0.0.1 --dir stage-live
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';

const ROOT = path.dirname(new URL(import.meta.url).pathname);
const SRC = process.env.PWW_SRC || path.join(ROOT, 'data'), SIM = path.join(ROOT, 'data-sim');
const now = () => Math.floor(Date.now() / 1000);

/** Copy the real data, then present the three-site run as running, cut at round `upto`, ending `ago` seconds ago. */
function simulate(upto, ago) {
  fs.rmSync(SIM, { recursive: true, force: true });
  fs.cpSync(SRC, SIM, { recursive: true });
  const ix = JSON.parse(fs.readFileSync(path.join(SIM, 'index.json'), 'utf8'));
  const f = path.join(SIM, 'runs', '3c2nq5i4.json');
  const d = JSON.parse(fs.readFileSync(f, 'utf8'));
  const cut = (a) => a.slice(0, upto);
  const shift = now() - ago - d.ts[upto - 1];
  for (const k of ['round', 'loss', 'evl', 'tput', 'cum', 'step', 'secs', 'total', 'gbs', 'gbt', 'lr', 'steps']) d[k] = cut(d[k]);
  d.ts = cut(d.ts).map((t) => t + shift);
  for (const s of Object.values(d.sites)) for (const k of Object.keys(s)) s[k] = cut(s[k]);
  d.state = 'running';
  fs.writeFileSync(f, JSON.stringify(d));
  ix.runs.find((r) => r.id === '3c2nq5i4').state = 'running';
  fs.writeFileSync(path.join(SIM, 'index.json'), JSON.stringify(ix));
  fs.writeFileSync(path.join(SIM, 'feed.json'), JSON.stringify({ read_at: now() - 12, tried_at: now() - 12, ok: true }));
  execFileSync('node', ['build.mjs'], { cwd: ROOT, env: { ...process.env, PWW_DATA: 'data-sim', PWW_OUT: 'stage-live' } });
}

simulate(180, 240);
const b = await launch();
const pg = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
const errs = []; pg.on('pageerror', (e) => errs.push(String(e))); pg.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
let loads = 0; pg.on('load', () => loads++);
const read = () => pg.evaluate(() => ({
  status: document.querySelector('.runstate').textContent.trim(), stamp: document.querySelector('[data-r=stamp]').textContent,
  h1: document.querySelector('h1').textContent, feed: document.querySelector('[data-feed]').textContent,
  dashes: document.querySelectorAll('.cur').length, cls: document.documentElement.className, staleDim: getComputedStyle(document.querySelector('[data-panel]')).opacity,
}));
await pg.goto('http://127.0.0.1:4401/', { waitUntil: 'load' }); await pg.waitForTimeout(2600);
console.log('1 live home      ', JSON.stringify(await read()));
await pg.screenshot({ path: '.look/live-home.png' });

// a new round arrives: the open page must move on by itself, without the entrance animation
simulate(181, 5);
await pg.waitForTimeout(24000);
console.log('2 after new round', JSON.stringify(await read()), 'loads', loads);
await pg.screenshot({ path: '.look/live-after.png' });

// a reader holding an older round is not interrupted
const box = await pg.locator('.fig').boundingBox();
await pg.mouse.move(box.x + 400, box.y + 100); await pg.mouse.move(box.x + box.width * 0.3, box.y + 100); await pg.mouse.down(); await pg.mouse.up();
const before = loads;
simulate(182, 5);
await pg.waitForTimeout(24000);
console.log('3 while holding  ', JSON.stringify(await read()), 'reloaded', loads > before);
await pg.keyboard.press('Escape'); await pg.locator('[data-latest]').click().catch(() => {});
await pg.waitForTimeout(24000);
console.log('4 after release  ', JSON.stringify(await read()), 'reloaded', loads > before);

// the feed stops: the page says so and dims
fs.writeFileSync(path.join(ROOT, 'stage-live', 'feed.json'), JSON.stringify({ read_at: now() - 900, tried_at: now() - 5, ok: false, error: 'simulated' }));
await pg.waitForTimeout(23000);
console.log('5 feed stopped   ', JSON.stringify(await read()));
await pg.screenshot({ path: '.look/live-stale.png' });

await pg.goto('http://127.0.0.1:4401/runs/', { waitUntil: 'load' }); await pg.waitForTimeout(2600);
console.log('6 runs list      ', await pg.evaluate(() => document.querySelector('h1').textContent + ' | ' + document.querySelector('.row.run .st').textContent.trim()));
await pg.screenshot({ path: '.look/live-runs.png' });

// the figures of the live run: the plan and the estimate of what is left
await pg.goto('http://127.0.0.1:4401/runs/3c2nq5i4/', { waitUntil: 'load' }); await pg.waitForTimeout(2600);
console.log('7 live figures   ', JSON.stringify(await pg.evaluate(() => Object.fromEntries([...document.querySelectorAll('.kpi[data-k]')].map((e) => [e.dataset.k, e.querySelector('dd').textContent.trim().replace(/\s+/g, ' ')])))));
await pg.screenshot({ path: '.look/live-board.png' });
console.log(errs.length ? errs : 'no errors');
await b.close();
fs.rmSync(SIM, { recursive: true, force: true });
