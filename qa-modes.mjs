// Touch scrubbing, reduced motion and no-JavaScript checks that the crawl does not cover.
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const b = await launch();
const U = 'http://127.0.0.1:4400';
// 1. touch: drag along the river on a phone
{
  const ctx = await b.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
  const pg = await ctx.newPage(); await pg.goto(U + '/', { waitUntil: 'load' }); await pg.waitForTimeout(2400);
  await pg.locator('.fig').scrollIntoViewIfNeeded();
  const box = await pg.locator('.fig').boundingBox();
  const cdp = await ctx.newCDPSession(pg);
  const touch = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
  const y = box.y + 60;
  await touch('touchStart', box.x + box.width * 0.9, y);
  for (let f = 0.9; f >= 0.2; f -= 0.05) { await touch('touchMove', box.x + box.width * f, y); await pg.waitForTimeout(16); }
  await touch('touchEnd');
  await pg.waitForTimeout(300);
  console.log('touch drag ->', await pg.evaluate(() => [document.querySelector('h1').textContent, document.querySelector('[data-r=tag]').textContent, 'latest button hidden: ' + document.querySelector('[data-latest]').hidden, 'scrollX ' + scrollX]));
  await pg.screenshot({ path: '.look/touch.png' });
  await pg.locator('[data-latest]').tap(); await pg.waitForTimeout(900);
  console.log('after tap on back-to-latest ->', await pg.evaluate(() => [document.querySelector('h1').textContent, document.querySelector('[data-latest]').hidden]));
  await ctx.close();
}
// 2. reduced motion: nothing hidden, nothing moving, navigation without curtain
{
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const pg = await ctx.newPage(); await pg.goto(U + '/', { waitUntil: 'load' }); await pg.waitForTimeout(300);
  console.log('reduced ->', await pg.evaluate(() => ({ js: document.documentElement.classList.contains('js'), clip: getComputedStyle(document.querySelector('.river svg')).clipPath,
    rule: getComputedStyle(document.querySelector('.rule')).transform, bar: getComputedStyle(document.querySelector('.bar span')).transform, gauge: getComputedStyle(document.querySelector('.gauge')).visibility,
    curOffsets: [...document.querySelectorAll('.cur')].map((c) => c.style.strokeDashoffset).join('') })));
  await pg.click('a.row[data-site=frontier]'); await pg.waitForURL('**/frontier/'); console.log('reduced nav ->', pg.url());
  await ctx.close();
}
// 3. no JavaScript: the page is complete
{
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, javaScriptEnabled: false });
  const pg = await ctx.newPage(); await pg.goto(U + '/snellius/', { waitUntil: 'load' });
  await pg.screenshot({ path: '.look/nojs.png' });
  console.log('no JS: screenshot written');
  await ctx.close();
}
await b.close();
