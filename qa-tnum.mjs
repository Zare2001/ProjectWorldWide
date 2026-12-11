import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const b = await launch(); const pg = await (await b.newContext()).newPage();
await pg.goto('http://127.0.0.1:4400/', { waitUntil: 'load' }); await pg.waitForTimeout(800);
console.log(await pg.evaluate(async () => { await document.fonts.ready; const v = document.querySelector('.reading .v'); const w = (t) => { const s = document.createElement('span'); s.className = v.className; s.style.cssText = 'position:absolute;visibility:hidden;font-size:60px'; s.textContent = t; document.body.append(s); const r = s.getBoundingClientRect().width; s.remove(); return r; };
  return { loaded: [...document.fonts].filter((f) => f.status === 'loaded').map((f) => f.family), w1: w('1111111111'), w8: w('8888888888'), w0: w('0000000000') }; }));
await b.close();
