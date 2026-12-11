// Evidence the crawler cannot reach by itself: a run with three sites, its gauge on an older round and in
// a stretch without rounds, and a site page with hardware readings. Writes into .shots/extra/.
import fs from 'node:fs';
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const U = 'http://127.0.0.1:4400', OUT = '.shots/extra';
fs.mkdirSync(OUT, { recursive: true });
const b = await launch(), notes = {};
const errs = [];
async function open(w, h, p) {
  const pg = await (await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: w < 500 ? 2 : 1, hasTouch: w < 500 })).newPage();
  pg.on('pageerror', (e) => errs.push(String(e))); pg.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
  await pg.goto(U + p, { waitUntil: 'load' }); await pg.waitForTimeout(2600);
  return pg;
}
const says = (pg) => pg.evaluate(() => `${document.querySelector('h1').textContent.trim()} | ${document.querySelector('[data-r=stamp]').textContent}`);

let pg = await open(1440, 900, '/runs/3c2nq5i4/');
await pg.screenshot({ path: `${OUT}/d-three-sites-last-round.png` });
notes['d-three-sites-last-round'] = { how: 'Run 3site-http opened from the Runs list, untouched.', reads: await says(pg) };
const box = await pg.locator('.fig').boundingBox();
await pg.mouse.move(box.x + 500, box.y + 100); await pg.mouse.move(box.x + box.width * 0.2, box.y + 100); await pg.mouse.down(); await pg.mouse.up();
await pg.evaluate(() => scrollTo(0, 560)); await pg.waitForTimeout(900);
await pg.screenshot({ path: `${OUT}/d-three-sites-held-round.png` });
notes['d-three-sites-held-round'] = { how: 'Clicked the river at 20% of its width, moved nothing else, then scrolled down to the site rows.', reads: await says(pg) };
await pg.evaluate(() => scrollTo(0, 0));
await pg.mouse.move(box.x + box.width * 0.5, box.y + 100); await pg.waitForTimeout(500);
await pg.screenshot({ path: `${OUT}/d-three-sites-in-gap.png` });
notes['d-three-sites-in-gap'] = { how: 'Pointer moved into the dotted stretch.', reads: await says(pg) };
await pg.close();

pg = await open(390, 844, '/runs/3c2nq5i4/');
await pg.screenshot({ path: `${OUT}/m-three-sites.png`, fullPage: true });
notes['m-three-sites'] = { how: 'The same run at 390 px, full page.', reads: await says(pg) };
await pg.close();

pg = await open(1440, 900, '/runs/3c2nq5i4/frontier/');
await pg.screenshot({ path: `${OUT}/d-site-page-with-hardware.png`, fullPage: true });
notes['d-site-page-with-hardware'] = { how: 'Site page of Frontier in that run, full page.', reads: await says(pg) };
await pg.close();

fs.writeFileSync(`${OUT}/notes.json`, JSON.stringify(notes, null, 2));
console.log(notes, errs.length ? errs : 'no errors');
await b.close();
