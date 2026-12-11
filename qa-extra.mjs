// Extra evidence frames for interactions the crawl cannot drive: touch drag, arrow keys, the gap, step buttons.
import fs from 'node:fs';
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const U = 'http://127.0.0.1:4400', out = '.shots/home', b = await launch(), notes = {};
const read = (pg) => pg.evaluate(() => ({ h1: document.querySelector('h1').textContent, stamp: document.querySelector('[data-r=stamp]').textContent, slider: [document.querySelector('.fig').getAttribute('role'), document.querySelector('.fig').getAttribute('aria-label'), document.querySelector('.fig').getAttribute('aria-valuetext')] }));
{
  const ctx = await b.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
  const pg = await ctx.newPage(); await pg.goto(U + '/', { waitUntil: 'load' }); await pg.waitForTimeout(2400);
  await pg.evaluate(() => scrollTo(0, document.querySelector('.figure').getBoundingClientRect().top + scrollY - 330));
  const box = await pg.locator('.fig').boundingBox(), cdp = await ctx.newCDPSession(pg), y = box.y + 60;
  const touch = (type, x) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
  await touch('touchStart', box.x + box.width * 0.9);
  for (let f = 0.9; f >= 0.2; f -= 0.05) { await touch('touchMove', box.x + box.width * f); await pg.waitForTimeout(16); }
  await touch('touchEnd'); await pg.waitForTimeout(400);
  await pg.screenshot({ path: `${out}/m-90-touch-drag.png` }); notes['m-90-touch-drag'] = { how: 'phone 390, one finger dragged along the river from 90% to 20% of its width, then lifted', page: await read(pg) };
  await pg.locator('[data-step="1"]').tap(); await pg.locator('[data-step="1"]').tap(); await pg.waitForTimeout(300);
  await pg.screenshot({ path: `${out}/m-91-step-buttons.png` }); notes['m-91-step-buttons'] = { how: 'then the "Later round" button tapped twice', page: await read(pg) };
  await ctx.close();
}
{
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 } });
  const pg = await ctx.newPage(); await pg.goto(U + '/', { waitUntil: 'load' }); await pg.waitForTimeout(2400);
  await pg.locator('.fig').focus(); for (let k = 0; k < 20; k++) await pg.keyboard.press('ArrowLeft'); await pg.waitForTimeout(200);
  await pg.screenshot({ path: `${out}/k-90-arrow-keys.png` }); notes['k-90-arrow-keys'] = { how: 'desktop, river focused by keyboard, ArrowLeft pressed 20 times', page: await read(pg) };
  const box = await pg.locator('.fig').boundingBox();
  await pg.mouse.move(box.x + box.width * 0.3, box.y + 120); await pg.mouse.move(box.x + box.width * 0.52, box.y + 120); await pg.waitForTimeout(200);
  await pg.screenshot({ path: `${out}/d-80-pointer-in-gap.png` }); notes['d-80-pointer-in-gap'] = { how: 'desktop, pointer moved into the stretch without rounds', page: await read(pg) };
  await pg.mouse.move(box.x + box.width * 0.2, box.y + 120); await pg.waitForTimeout(200);
  await pg.screenshot({ path: `${out}/d-81-pointer-on-round.png` }); notes['d-81-pointer-on-round'] = { how: 'desktop, pointer moved to 20% of the river', page: await read(pg) };
  await pg.mouse.move(box.x + box.width * 0.2, box.y - 150); await pg.waitForTimeout(1000);
  await pg.screenshot({ path: `${out}/d-82-pointer-left-river.png` }); notes['d-82-pointer-left-river'] = { how: 'desktop, pointer then moved off the river, nothing clicked', page: await read(pg) };
  await pg.mouse.move(2, 450); await pg.waitForTimeout(900); await pg.mouse.wheel(0, 500); await pg.waitForTimeout(900);
  notes['scroll-under-resting-pointer'] = { how: 'pointer parked at the left edge, page wheel-scrolled 500 px; no screenshot', page: await read(pg) };
  await ctx.close();
}
fs.writeFileSync(`${out}/extra-interactions.json`, JSON.stringify(notes, null, 2));
console.log(JSON.stringify(notes, null, 1));
await b.close();
