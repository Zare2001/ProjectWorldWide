import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const b = await launch();
const pg = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
const errs = []; pg.on('pageerror', (e) => errs.push(String(e)));
for (const p of ['/', '/snellius/']) {
  await pg.goto('http://127.0.0.1:4400' + p, { waitUntil: 'load' }); await pg.waitForTimeout(2500);
  const read = () => pg.evaluate(() => [...document.querySelectorAll('.cur')].map((c) => [c.getAttribute('class'), getComputedStyle(c).display, c.style.strokeDashoffset]).slice(0, 12));
  const a = await read(); await pg.waitForTimeout(300); const c = await read();
  console.log(p, JSON.stringify(a), '\n  ->', JSON.stringify(c));
}
// scrub: move the pointer along the river on the overview and read what the page says
await pg.goto('http://127.0.0.1:4400/', { waitUntil: 'load' }); await pg.waitForTimeout(2500);
const box = await pg.locator('.fig').boundingBox();
const say = () => pg.evaluate(() => ({ h1: document.querySelector('h1').textContent, stamp: document.querySelector('[data-r=stamp]').textContent, tag: document.querySelector('[data-r=tag]').textContent,
  r: [...document.querySelectorAll('.reading')].map((e) => e.querySelector('.v').textContent + ' ' + e.querySelector('.u').textContent).join(' | '),
  rows: [...document.querySelectorAll('.row')].map((e) => e.dataset.state + ':' + e.querySelector('[data-r=label]').textContent + ' / ' + e.querySelector('[data-r=value]').textContent + ' ' + e.querySelector('[data-r=unit]').textContent).join(' | '),
  latestHidden: document.querySelector('[data-latest]').hidden, now: document.querySelector('.fig').getAttribute('aria-valuenow'), h1h: document.querySelector('h1').getBoundingClientRect().height, figTop: document.querySelector('.fig').getBoundingClientRect().top }));
console.log('rest', await say());
for (const f of [0.002, 0.2, 0.37, 0.5, 0.7, 0.9]) { await pg.mouse.move(box.x + box.width * f, box.y + box.height / 2); await pg.waitForTimeout(120); console.log(f, await say()); }
await pg.screenshot({ path: '.look/scrub.png' });
await pg.mouse.move(box.x + box.width / 2, box.y - 200); await pg.waitForTimeout(900); console.log('left', await say());
await pg.locator('.fig').focus(); await pg.keyboard.press('ArrowLeft'); await pg.keyboard.press('ArrowLeft'); console.log('keys', await say());
await pg.keyboard.press('Home'); console.log('home', (await say()).h1); await pg.keyboard.press('Escape'); await pg.waitForTimeout(900); console.log('esc', (await say()).stamp);
console.log(errs.length ? errs : 'no page errors');
await b.close();
