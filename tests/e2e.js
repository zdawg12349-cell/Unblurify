// End-to-end UI test: upload -> (text?) -> scan -> choose -> upgrade -> download
const { chromium } = require('playwright');
const fs = require('fs');
const OUT = process.env.OUTDIR;
const IMG = process.env.IMG;
const TARGET = process.env.TARGET || '1080p';
const TEXTS = process.env.TEXTS ? JSON.parse(process.env.TEXTS) : null; // [{x,y,w,h,text}]
const ENGINE = process.env.ENGINE || 'auto';
(async () => {
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  const ctx = await b.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const p = await ctx.newPage();
  const errors = [];
  p.on('pageerror', e => { errors.push(e.message); console.log('PAGEERROR', e.message); });
  p.on('console', m => { if (m.type() === 'error') { errors.push(m.text()); console.log('CONSOLE', m.text()); } });
  await p.goto('file://' + require('path').resolve(__dirname, '../app/index.html'));
  await p.waitForTimeout(800);
  console.log('engine:', await p.textContent('#engineText'));
  await p.screenshot({ path: OUT + '/01_upload.png' });
  await p.setInputFiles('#fileInput', IMG);
  await p.waitForSelector('#modal:not([hidden])');
  await p.screenshot({ path: OUT + '/02_textq.png' });
  if (TEXTS) {
    await p.click('#modalBtns button:has-text("Yes")');
    for (const t of TEXTS) {
      await p.evaluate((t) => { const U = window.Unblurify; const bx = U.newBox(t.x, t.y); bx.w = t.w; bx.h = t.h; bx.text = t.text; U.renderBoxList(); }, t);
    }
    // run auto-match for each box through the UI buttons
    const n = TEXTS.length;
    for (let i = 0; i < n; i++) await p.click(`#boxList .boxcard:nth-child(${i + 1}) [data-act=match]`);
    await p.waitForFunction(() => window.Unblurify.state.boxes.every(b => b.match), null, { timeout: 120000 });
    await p.screenshot({ path: OUT + '/03_text.png' });
    const ms = await p.evaluate(() => window.Unblurify.state.boxes.map(b => b.match && (b.match.ok ? { family: b.match.family, weight: b.match.weight, italic: b.match.italic, score: b.match.score, angle: b.match.angle, sigma: b.match.sigma, fg: b.match.fg, bg: b.match.bg, box: b.match.box } : b.match)));
    console.log('matches', JSON.stringify(ms));
    await p.click('#textDoneBtn');
  } else {
    await p.click('#modalBtns button:has-text("No text")');
  }
  if (process.env.MODEL) await p.evaluate((m) => { const s = document.getElementById('modelSel'); s.value = m; s.dispatchEvent(new Event('change')); }, process.env.MODEL);
  if (ENGINE !== 'auto') await p.evaluate((e) => { const s = document.getElementById('engineSel'); s.value = e; s.dispatchEvent(new Event('change')); }, ENGINE);
  const t0 = Date.now();
  await p.click('#scanBtn');
  await p.waitForTimeout(1500);
  await p.screenshot({ path: OUT + '/04_scanning.png' });
  await p.waitForSelector('#phaseChoose.active', { timeout: 300000 });
  console.log('scan secs', (Date.now() - t0) / 1000);
  console.log('scan console:\n' + await p.innerText('#scanConsole'));
  await p.click('#mapChips [data-map=edges]');
  await p.screenshot({ path: OUT + '/05_choose.png' });
  if (await p.$eval('#mapChips', () => !!window.Unblurify.state.mapImgs.faces)) {
    await p.click('#mapChips [data-map=faces]');
    await p.screenshot({ path: OUT + '/05b_faces.png' });
  }
  await p.click('#mapChips [data-map=none]');
  const opts = await p.$$eval('#options .opt', els => els.map(e => e.innerText.replace(/\n/g, ' | ')));
  console.log('options:', opts);
  await p.click(`#options .opt:has(.res:text-is("${TARGET}"))`);
  const t1 = Date.now();
  await p.click('#upgradeBtn');
  await p.waitForTimeout(8000);
  await p.screenshot({ path: OUT + '/06_upgrading.png' });
  await p.waitForSelector('#phaseDone.active, #phaseChoose.active', { timeout: 1500000 });
  console.log('upgrade secs', (Date.now() - t1) / 1000);
  console.log('upgrade console:\n' + await p.innerText('#upConsole'));
  await p.screenshot({ path: OUT + '/07_done.png' });
  if (await p.$('#phaseDone.active')) {
    const [dl] = await Promise.all([p.waitForEvent('download'), p.click('#downloadBtn')]);
    await dl.saveAs(OUT + '/result.png');
    console.log('downloaded', dl.suggestedFilename());
    if (process.env.UNBLUR) {
      const t2 = Date.now();
      await p.click('#unblurBox .sw');
      await p.waitForTimeout(6000);
      await p.screenshot({ path: OUT + '/08_unblurring.png' });
      await p.waitForSelector('#phaseDone.active', { timeout: 1500000 });
      console.log('unblur secs', (Date.now() - t2) / 1000, 'checked', await p.$eval('#unblurChk', e => e.checked));
      console.log('unblur console:\n' + await p.innerText('#upConsole'));
      console.log('metrics:', await p.innerText('#doneMetrics'));
      await p.screenshot({ path: OUT + '/09_unblur_done.png' });
      const [dl2] = await Promise.all([p.waitForEvent('download'), p.click('#downloadBtn')]);
      await dl2.saveAs(OUT + '/result_unblur.png');
      // toggle off and back on: must be instant
      await p.click('#unblurBox .sw'); await p.waitForTimeout(300);
      console.log('off metrics:', await p.innerText('#doneMetrics'));
      await p.click('#unblurBox .sw'); await p.waitForTimeout(300);
      console.log('on again, phaseDone:', !!(await p.$('#phaseDone.active')));
    }
  }
  console.log('errors:', errors.length ? errors : 'none');
  await b.close();
})();
