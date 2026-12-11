// Frames of a page change, to see whether one page is wiped into the next.
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const b = await launch();
const pg = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
const errs = []; pg.on('pageerror', (e) => errs.push(String(e))); pg.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
await pg.goto('http://127.0.0.1:4400/', { waitUntil: 'load' }); await pg.waitForTimeout(2200);
console.log('cross-document view transitions supported:', await pg.evaluate(() => 'onpagereveal' in window && CSS.supports('view-transition-name', 'x')));
const t0 = Date.now();
await pg.evaluate(() => { document.querySelector('.nav a[href="/lumi/"]').click(); });
for (const k of [1, 2, 3, 4]) { await pg.waitForTimeout(90); try { await pg.screenshot({ path: `.look/nav-${k}.png`, timeout: 4000 }); console.log('frame', k, 'at', Date.now() - t0, 'ms', pg.url()); } catch (e) { console.log('frame', k, 'failed', String(e).slice(0, 80)); } }
await pg.waitForTimeout(1800);
console.log('after:', pg.url(), await pg.evaluate(() => [document.documentElement.className, document.querySelector('h1').textContent, getComputedStyle(document.querySelector('.sweep')).display]));
await pg.goBack(); await pg.waitForTimeout(1500);
console.log('back:', pg.url(), await pg.evaluate(() => [document.documentElement.className, document.querySelector('h1').textContent]));
console.log(errs.length ? errs : 'no errors');
await b.close();
