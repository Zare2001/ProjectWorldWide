// Renders the PNG favicons from dist/favicon.svg into static/.
import fs from 'node:fs';
import { launch } from '/home/zpalanciya/.claude/skills/awwwards/scripts/browser.mjs';
const svg = fs.readFileSync('dist/favicon.svg', 'utf8');
const b = await launch();
for (const [f, s] of [['favicon-32.png', 32], ['apple-touch-icon.png', 180]]) {
  const pg = await (await b.newContext({ viewport: { width: s, height: s } })).newPage();
  await pg.setContent(`<style>html,body{margin:0}svg{display:block;width:${s}px;height:${s}px}</style>${svg}`);
  await pg.screenshot({ path: `static/${f}` });
}
await b.close();
