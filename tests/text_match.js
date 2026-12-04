const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  const p = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  p.on('pageerror', e => console.log('PAGEERROR', e.message));
  p.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text()); });
  await p.goto('file://' + require('path').resolve(__dirname, '../app/index.html'));
  await p.setInputFiles('#fileInput', process.env.IMG);
  await p.waitForSelector('#modal:not([hidden])');
  await p.click('#modalBtns button:has-text("Yes")');
  const boxes = JSON.parse(process.env.TEXTS);
  for (const t of boxes) await p.evaluate((t) => { const U = window.Unblurify; const bx = U.newBox(t.x, t.y); bx.w = t.w; bx.h = t.h; bx.text = t.text; Object.assign(bx, t.extra || {}); U.renderBoxList(); }, t);
  const t0 = Date.now();
  for (let i = 0; i < boxes.length; i++) await p.click(`#boxList .boxcard:nth-child(${i + 1}) [data-act=match]`);
  await p.waitForFunction(() => window.Unblurify.state.boxes.every(b => b.match && b.match.ok !== undefined), null, { timeout: 180000 });
  console.log('match secs', (Date.now() - t0) / 1000);
  const ms = await p.evaluate(() => window.Unblurify.state.boxes.map(b => b.match.ok ? { family: b.match.family, weight: b.match.weight, italic: b.match.italic, score: +b.match.score.toFixed(3), angle: b.match.angle, sigma: b.match.sigma, lh: b.match.lineHeight, align: b.match.align, sp: b.match.spacing, rank: b.match.ranking.map(r => r.family + " " + r.weight + (r.italic ? "i" : "") + " " + r.score.toFixed(3)).join(" | "), fg: UnblurifyText.rgbToHex(b.match.fg), bg: UnblurifyText.rgbToHex(b.match.bg), box: b.match.box } : b.match));
  console.log(JSON.stringify(ms, null, 1));
  await p.evaluate(() => window.Unblurify.state.selBox = -1);
  await p.screenshot({ path: process.env.OUTDIR + '/text_ui.png' });
  // apply onto a plain lanczos upscale to check compositing
  const S = +(process.env.SCALE || 3);
  const b64 = await p.evaluate((S) => {
    const st = window.Unblurify.state, img = st.img;
    const ow = img.w * S, oh = img.h * S;
    const up = UnblurifyResample.resampleRGB(img.rgb, img.w, img.h, ow, oh, 'lanczos3');
    for (let i = 0; i < up.length; i++) up[i] = Math.min(1, Math.max(0, up[i]));
    for (const b of st.boxes) if (b.match.ok) UnblurifyText.apply(up, ow, oh, S, b.match);
    const c = document.createElement('canvas'); c.width = ow; c.height = oh;
    const id = new ImageData(ow, oh);
    for (let i = 0; i < ow * oh; i++) { id.data[i*4] = up[i*3]*255; id.data[i*4+1] = up[i*3+1]*255; id.data[i*4+2] = up[i*3+2]*255; id.data[i*4+3] = 255; }
    c.getContext('2d').putImageData(id, 0, 0);
    return c.toDataURL('image/png').split(',')[1];
  }, S);
  fs.writeFileSync(process.env.OUTDIR + '/text_apply.png', Buffer.from(b64, 'base64'));
  await b.close();
})();
