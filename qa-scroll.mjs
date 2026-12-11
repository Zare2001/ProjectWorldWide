// node qa-scroll.mjs <path> <prefix> [width] [height]: viewport frames down the page, as a visitor scrolls
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const [p = '/', pre = '.look/s', w = '1440', h = '900'] = process.argv.slice(2);
const b = await launch();
const pg = await (await b.newContext({ viewport: { width: +w, height: +h }, deviceScaleFactor: 1, hasTouch: +w < 500 })).newPage();
const errs = []; pg.on('console', (m) => m.type() === 'error' && errs.push(m.text())); pg.on('pageerror', (e) => errs.push(String(e)));
await pg.goto('http://127.0.0.1:4400' + p, { waitUntil: 'load' });
await pg.waitForTimeout(2400);
const H = await pg.evaluate(() => document.documentElement.scrollHeight);
let k = 0;
for (let y = 0; y < H; y += +h - 60) { await pg.evaluate((y) => scrollTo(0, y), y); await pg.waitForTimeout(1300); await pg.screenshot({ path: `${pre}-${k++}.png` }); }
console.log(pre, k, 'frames', errs.length ? errs : 'no errors', await pg.evaluate(() => document.documentElement.scrollWidth + ' / ' + innerWidth));
await b.close();
