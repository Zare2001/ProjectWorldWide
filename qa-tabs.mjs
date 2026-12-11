// The tabs of a run (Training, Hardware, Model): the gauge on an older round and in a stretch without
// rounds, on desktop and on a phone. Writes evidence frames and what each frame reads into .shots/tabs/.
import fs from 'node:fs';
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const U = process.env.QA_URL || 'http://127.0.0.1:4400', OUT = '.shots/tabs', RUN = process.argv[2] || '3c2nq5i4';
fs.mkdirSync(OUT, { recursive: true });
const b = await launch(), notes = {}, errs = [];
async function open(w, h, p) {
  const pg = await (await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: w < 500 ? 2 : 1, hasTouch: w < 500 })).newPage();
  pg.on('pageerror', (e) => errs.push(`${p}: ${e}`)); pg.on('console', (m) => m.type() === 'error' && errs.push(`${p}: ${m.text()}`));
  await pg.goto(U + p, { waitUntil: 'load' }); await pg.waitForTimeout(2600);
  return pg;
}
const says = (pg) => pg.evaluate(() => ({
  h1: document.querySelector('h1').textContent.trim(), stamp: document.querySelector('[data-r=stamp]')?.textContent,
  readings: [...document.querySelectorAll('[data-k]')].map((e) => `${e.dataset.k}=${e.querySelector('.v').textContent.trim()} ${e.querySelector('.u').textContent.trim()}`),
  overflow: document.documentElement.scrollWidth > innerWidth,
}));

for (const tab of ['training', 'hardware']) {
  let pg = await open(1440, 900, `/runs/${RUN}/${tab}/`);
  await pg.screenshot({ path: `${OUT}/d-${tab}-last.png`, fullPage: true });
  notes[`d-${tab}-last`] = { how: 'Opened, untouched.', ...(await says(pg)) };
  const box = await pg.locator('.fig').boundingBox();
  await pg.mouse.move(box.x + box.width * 0.25, box.y + box.height * 0.6); await pg.waitForTimeout(500);
  await pg.mouse.click(box.x + box.width * 0.25, box.y + box.height * 0.6); await pg.waitForTimeout(500);
  await pg.screenshot({ path: `${OUT}/d-${tab}-older.png`, fullPage: true });
  notes[`d-${tab}-older`] = { how: 'Pointer moved to a quarter of the way along the charts and clicked to hold.', ...(await says(pg)) };
  await pg.keyboard.press('Escape'); await pg.waitForTimeout(300);
  await pg.mouse.move(box.x + box.width * 0.52, box.y + box.height * 0.6); await pg.waitForTimeout(500);
  await pg.screenshot({ path: `${OUT}/d-${tab}-gap.png` });
  notes[`d-${tab}-gap`] = { how: 'Pointer in the middle of the run, where this run has a long stretch without rounds.', ...(await says(pg)) };
  await pg.close();
  pg = await open(390, 844, `/runs/${RUN}/${tab}/`);
  await pg.screenshot({ path: `${OUT}/m-${tab}-last.png`, fullPage: true });
  notes[`m-${tab}-last`] = { how: 'Phone width 390, untouched.', ...(await says(pg)) };
  await pg.locator('[data-step="-1"]').tap(); await pg.locator('[data-step="-1"]').tap(); await pg.waitForTimeout(400);
  notes[`m-${tab}-two-back`] = { how: 'Phone, earlier-round button tapped twice.', ...(await says(pg)) };
  await pg.close();
}
for (const [w, h, n] of [[1440, 900, 'd'], [390, 844, 'm']]) {
  for (const [path, name] of [[`/runs/${RUN}/`, 'river'], [`/runs/${RUN}/frontier/`, 'site'], ['/runs/', 'runs'], ['/', 'home']]) {
    const pg = await open(w, h, path);
    await pg.screenshot({ path: `${OUT}/${n}-${name}.png`, fullPage: true });
    notes[`${n}-${name}`] = { how: `Width ${w}, untouched.`, h1: (await pg.locator('h1').textContent()).trim(), overflow: await pg.evaluate(() => document.documentElement.scrollWidth > innerWidth) };
    await pg.close();
  }
  const pg = await open(w, h, `/runs/${RUN}/training/`);
  notes[`${n}-settings`] = { how: `Width ${w}: the settings section that closes Training.`, facts: await pg.locator('.fact').count(), gone: (await pg.request.get(`${U}/runs/${RUN}/model/`)).status() };
  await pg.close();
}
notes.errors = errs;
fs.writeFileSync(`${OUT}/notes.json`, JSON.stringify(notes, null, 1));
console.log(JSON.stringify(notes, null, 1));
await b.close();
