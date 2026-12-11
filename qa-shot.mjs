// Quick look while building: node qa-shot.mjs <path> <out.png> [width] [height] [full]
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const [p = '/', out = 'shot.png', w = '1440', h = '900', full] = process.argv.slice(2);
const b = await launch();
const pg = await (await b.newContext({ viewport: { width: +w, height: +h }, deviceScaleFactor: 1 })).newPage();
const errs = []; pg.on('console', (m) => m.type() === 'error' && errs.push(m.text())); pg.on('pageerror', (e) => errs.push(String(e)));
await pg.goto('http://127.0.0.1:4400' + p, { waitUntil: 'load' });
await pg.waitForTimeout(2600);
await pg.screenshot({ path: out, fullPage: !!full });
console.log(out, errs.length ? errs : 'no errors', await pg.evaluate(() => document.documentElement.scrollWidth + ' / ' + innerWidth));
await b.close();
