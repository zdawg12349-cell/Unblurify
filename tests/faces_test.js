// Face restoration test in headless Chromium: upscale with the GPU engine, detect + restore faces, save PNGs.
// usage: OUTDIR=... IMG=... SCALE=4 node tests/faces_test.js
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const OUT = process.env.OUTDIR, IMG = process.env.IMG, SCALE = +(process.env.SCALE || 4), STRENGTH = +(process.env.STRENGTH || 0.25);
(async () => {
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  const p = await b.newPage();
  p.on('console', (m) => { if (!/GL Driver/.test(m.text())) console.log('[page]', m.text()); });
  p.on('pageerror', (e) => console.log('PAGEERROR', e.message));
  const js = ['weights.js', 'model.js', 'resample.js', 'engine-gl.js', 'analyze.js', 'nets.js', 'netdefs.js', 'netgl.js', 'netcpu.js', 'faces.js'];
  const html = '<html><body>' + js.map((f) => `<script src="file://${path.resolve(__dirname, '../app/js', f)}"></script>`).join('') + '</body></html>';
  const tmp = path.join(require('os').tmpdir(), 'faces_test.html');
  fs.writeFileSync(tmp, html);
  await p.goto('file://' + tmp);
  const dataUrl = 'data:image/jpeg;base64,' + fs.readFileSync(IMG).toString('base64');
  const res = await p.evaluate(async ({ dataUrl, SCALE, STRENGTH }) => {
    const im = new Image(); im.src = dataUrl; await im.decode();
    const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
    const cx = c.getContext('2d'); cx.drawImage(im, 0, 0);
    const d = cx.getImageData(0, 0, c.width, c.height).data;
    const w = c.width, h = c.height, rgb = new Float32Array(w * h * 3);
    for (let i = 0; i < w * h; i++) { rgb[i * 3] = d[i * 4] / 255; rgb[i * 3 + 1] = d[i * 4 + 1] / 255; rgb[i * 3 + 2] = d[i * 4 + 2] / 255; }
    const src = { data: rgb, w: w, h: h };
    const log = [];
    const t0 = performance.now();
    const eng = window.UnblurifyGL.create();
    eng.setLayers(window.UnblurifyModel.getLayers(0.4));
    const tw = Math.round(w * SCALE), th = Math.round(h * SCALE);
    const base = await eng.upscale(src, { w: tw, h: th }, {});
    log.push('sr ' + ((performance.now() - t0) / 1000).toFixed(1));
    const out = Float32Array.from(base);
    const t1 = performance.now();
    const faces = await window.UnblurifyFaces.detect(src, {});
    log.push('detect ' + ((performance.now() - t1) / 1000).toFixed(1) + ' ' + JSON.stringify(faces.map((f) => ({ box: f.box.map(Math.round), s: +f.score.toFixed(4), ed: +f.eyeDist.toFixed(1), lm: f.lm.map((q) => q.map((v) => +v.toFixed(1))) }))));
    eng.setLayers(window.UnblurifyModel.getLayers(0.3));
    const r = await window.UnblurifyFaces.restore({
      src: src, out: out, tw: tw, th: th, faces: faces, strength: STRENGTH, log: (m) => log.push(m),
      srFace: async (rgb512, size) => eng.upscale({ data: rgb512, w: 512, h: 512 }, { w: size, h: size }, {})
    });
    log.push('restore total ' + ((performance.now() - t1) / 1000).toFixed(1));
    const enc = (arr, W, H) => { const cc = document.createElement('canvas'); cc.width = W; cc.height = H; const x = cc.getContext('2d'); const id = x.createImageData(W, H);
      for (let i = 0; i < W * H; i++) { id.data[i * 4] = Math.round(arr[i * 3] * 255); id.data[i * 4 + 1] = Math.round(arr[i * 3 + 1] * 255); id.data[i * 4 + 2] = Math.round(arr[i * 3 + 2] * 255); id.data[i * 4 + 3] = 255; }
      x.putImageData(id, 0, 0); return cc.toDataURL('image/png'); };
    const pv = r.previews[0];
    return { log: log, base: enc(base, tw, th), out: enc(out, tw, th), crop: pv && enc(pv.crop, 512, 512), restored: pv && enc(pv.restored, 512, 512) };
  }, { dataUrl, SCALE, STRENGTH });
  console.log(res.log.join('\n'));
  for (const k of ['base', 'out', 'crop', 'restored']) if (res[k]) fs.writeFileSync(path.join(OUT, k + '.png'), Buffer.from(res[k].split(',')[1], 'base64'));
  await b.close();
})();
