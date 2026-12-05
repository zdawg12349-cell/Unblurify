const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  const ctx = await b.newContext({ viewport: { width: 1280, height: 800 }, acceptDownloads: true });
  const p = await ctx.newPage();
  p.on('pageerror', e => console.log('PAGEERROR', e.message));
  await p.goto('file://' + require('path').resolve(__dirname, '../app/index.html'));
  for (const name of process.env.NAMES.split(',')) {
    for (const variant of JSON.parse(process.env.VARIANTS)) {
      await p.evaluate(() => { document.querySelector('#modal').hidden = true; });
      await p.setInputFiles('#fileInput', `${process.env.DIR}/${name}_lr.png`);
      await p.waitForSelector('#modal:not([hidden])');
      await p.click('#modalBtns button:has-text("No text")');
      await p.evaluate(() => window.Unblurify.runScan());
      await p.waitForSelector('#phaseChoose.active', { timeout: 600000 });
      await p.evaluate((v) => {
        const st = window.Unblurify.state;
        for (const k in v) if (k !== 'tag' && k !== 'rescue' && document.getElementById(k)) document.getElementById(k).value = v[k];
        if (v.rescue) document.getElementById('rescueSel').value = v.rescue;
        st.option = { id: 'x2', title: '2x exact', scale: 2, w: st.img.w * 2, h: st.img.h * 2 };
      }, variant);
      const t0 = Date.now();
      await p.evaluate(() => window.Unblurify.runUpgrade());
      await p.waitForSelector('#phaseDone.active', { timeout: 1200000 });
      const [dl] = await Promise.all([p.waitForEvent('download'), p.click('#downloadBtn')]);
      await dl.saveAs(`${process.env.DIR}/${name}_${variant.tag}.png`);
      console.log(name, variant.tag, ((Date.now() - t0) / 1000).toFixed(1) + 's');
      await p.click('#newImageBtn2');
    }
  }
  await b.close();
})();
