// Runs the network graphs on the GPU executor (NetGL) in headless Chromium and compares with PyTorch references.
// usage: node tests/netgl_ref.js <refdir> <retinaface|bisenet|gfpgan> [precision 16|32]
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const REF = process.argv[2], NET = process.argv[3], PREC = +(process.argv[4] || 16);
const b64 = (n) => fs.readFileSync(path.join(REF, n + '.bin')).toString('base64');
(async () => {
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-gl=angle', '--use-angle=swiftshader'] });
  const p = await b.newPage();
  p.on('console', (m) => console.log('[page]', m.text()));
  p.on('pageerror', (e) => console.log('PAGEERROR', e.message));
  const html = `<html><body><script src="file://${path.resolve(__dirname, '../app/js/engine-gl.js')}"></script>
    <script src="file://${path.resolve(__dirname, '../app/js/nets.js')}"></script>
    <script src="file://${path.resolve(__dirname, '../app/js/netdefs.js')}"></script>
    <script src="file://${path.resolve(__dirname, '../app/js/netgl.js')}"></script></body></html>`;
  const tmp = path.join(require('os').tmpdir(), 'netgl_test.html');
  fs.writeFileSync(tmp, html);
  await p.goto('file://' + tmp);
  // nets.js finds the nets/ folder relative to its own script src
  const refs = {};
  const want = NET === 'retinaface' ? ['rf_in', 'rf_cls0', 'rf_box0', 'rf_ldm0', 'rf_cls1', 'rf_box1', 'rf_ldm1', 'rf_cls2', 'rf_box2', 'rf_ldm2']
    : NET === 'bisenet' ? ['bs_in', 'bs_logits'] : NET === 'rrdb' ? ['rr_in', 'rr_out'] : ['gf_in', 'gf_f4', 'gf_style', 'gf_out'];
  for (const n of want) refs[n] = b64(n);
  const r = await p.evaluate(async ({ refs, NET, PREC }) => {
    const dec = (s) => { const bin = atob(s); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
    const R = {}; for (const k in refs) R[k] = dec(refs[k]);
    const cmp = (name, a, b) => { let se = 0, mx = 0, rm = 0; for (let i = 0; i < b.length; i++) { const d = a[i] - b[i]; se += d * d; mx = Math.max(mx, Math.abs(d)); rm = Math.max(rm, Math.abs(b[i])); }
      return `${name}: rmse=${Math.sqrt(se / b.length).toExponential(3)} maxabs=${mx.toExponential(3)} refmax=${rm.toFixed(3)} n=${a.length}/${b.length}`; };
    const D = window.UnblurifyNetDefs;
    const T = await window.UnblurifyNets.load(NET);
    const ex = window.UnblurifyNetGL.create({ precision: PREC });
    const out = [];
    const t0 = performance.now();
    if (NET === 'retinaface') {
      ex.upload('img', { c: 3, h: 640, w: 864, data: R.rf_in });
      await ex.run(D.retinaface(T));
      for (let i = 0; i < 3; i++) for (const k of ['cls', 'box', 'ldm']) out.push(cmp(k + i, ex.download(k + i).data, R['rf_' + k + i]));
    } else if (NET === 'bisenet') {
      ex.upload('x', { c: 3, h: 512, w: 512, data: R.bs_in });
      await ex.run(D.bisenet(T));
      const L = ex.download('logits').data; out.push(cmp('logits', L, R.bs_logits));
      const P = L.length / 19; let agree = 0, face = 0, fagree = 0;
      for (let i = 0; i < P; i++) { let a = 0, b = 0; for (let c = 1; c < 19; c++) { if (L[c * P + i] > L[a * P + i]) a = c; if (R.bs_logits[c * P + i] > R.bs_logits[b * P + i]) b = c; } if (a === b) agree++; if (b !== 0) { face++; if (a === b) fagree++; } }
      out.push('label agreement ' + (agree / P * 100).toFixed(2) + '% (non-background ' + (fagree / face * 100).toFixed(2) + '%)');
    } else if (NET === 'rrdb') {
      ex.upload('x', { c: 3, h: 64, w: 64, data: R.rr_in });
      await ex.run(D.rrdb(T));
      out.push(cmp('out', ex.download('out').data, R.rr_out));
    } else {
      ex.upload('x', { c: 3, h: 512, w: 512, data: R.gf_in });
      await ex.run(D.gfpganEncoder(T));
      const f4 = ex.download('f4').data;
      out.push(cmp('f4', f4, R.gf_f4));
      const style = D.gfpganStyle(T, f4);
      out.push(cmp('style', style, R.gf_style));
      ex.upload('const', { c: 512, h: 4, w: 4, data: T['stylegan_decoder.constant_input.weight'].data() });
      const g = D.gfpganDecoder(T, style, { noise: 0 });
      await ex.run(g);
      out.push(cmp('image', ex.download(g.outputs[0]).data, R.gf_out));
    }
    out.push('secs ' + ((performance.now() - t0) / 1000).toFixed(1));
    return out;
  }, { refs, NET, PREC });
  console.log(r.join('\n'));
  await b.close();
})();
