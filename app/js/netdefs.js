/* Unblurify - network graphs (as op lists) for the face detector (RetinaFace), face parser (BiSeNet),
 * face restorer (GFPGAN v1.4 "clean" architecture) and the big upscaler (Real-ESRGAN RRDBNet x4plus).
 * Executed by UnblurifyNetGL (GPU) or UnblurifyNetCPU (CPU) - both run the same op list.
 *
 * Op reference (all tensors are C x H x W):
 *  conv  {in:[names] (concatenated along channels), out, wT|w, bT|b, inC, outC, k, stride, pad, dw,
 *         mode:'same'|'up2n'|'up2b'|'down2b' (input resampling fused into the conv),
 *         act:0 none|1 relu|2 leaky(alpha)|3 sigmoid, scale, noise:{data,weight,size}, outScale, res, resScale,
 *         resMode:'same'|'up2b', actAfter}
 *     v = acc*scale + bias + noiseW*noise;  if !actAfter v = act(v);  v = v*outScale + resScale*res;  if actAfter v = act(v)
 *  axpby {a, b, out, alpha, beta}          out = alpha*a + beta*b
 *  sft   {in, scale, shift, out}           second half of channels: x*scale + shift
 *  chop  {in, mul, add, addIn, out}        out = in*mul[c] (+ add[c]) (+ in)   (mul/add are 1x1 tensors)
 *  gap   {in, out}                         global average pool -> 1x1
 *  maxpool {in, out, k, stride, pad}
 *  up2n  {in, out}                         nearest-neighbour 2x upsampling
 */
(function () {
  'use strict';

  function convOp(T, name, inNames, out, o) {
    o = o || {};
    const W = T[name + '.weight'];
    if (!W) throw new Error('missing weight ' + name);
    const B = T[name + '.bias'] || null;
    const sh = W.shape;
    const op = {
      op: 'conv', name: name, in: inNames, out: out, wT: W, bT: B,
      outC: sh[0], inC: o.dw ? sh[0] : sh[1], k: sh[2], stride: o.stride || 1,
      pad: o.pad != null ? o.pad : (sh[2] >> 1), dw: !!o.dw, mode: o.mode || 'same',
      act: o.act || 0, alpha: o.alpha != null ? o.alpha : 0.2, scale: o.scale != null ? o.scale : 1,
      outScale: o.outScale != null ? o.outScale : 1, res: o.res || null, resScale: o.resScale != null ? o.resScale : 1,
      resMode: o.resMode || 'same', actAfter: !!o.actAfter, cacheKey: o.cacheKey
    };
    return op;
  }

  // ---------------- RetinaFace (MobileNet-0.25) ----------------
  function retinaface(T) {
    const ops = [];
    const L = { act: 2, alpha: 0.1 };
    const C = (n, i, o, x) => { ops.push(convOp(T, n, Array.isArray(i) ? i : [i], o, Object.assign({ cacheKey: 'rf:' + n }, x))); return o; };
    const dw = (p, i, o, s) => { C(p + '.0', i, o + '_d', Object.assign({ dw: true, stride: s }, L)); return C(p + '.3', o + '_d', o, L); };
    let x = C('body.stage1.0.0', 'img', 's1_0', Object.assign({ stride: 2 }, L));
    x = dw('body.stage1.1', x, 's1_1', 1); x = dw('body.stage1.2', x, 's1_2', 2); x = dw('body.stage1.3', x, 's1_3', 1);
    x = dw('body.stage1.4', x, 's1_4', 2); const a = dw('body.stage1.5', x, 'fa', 1);
    x = dw('body.stage2.0', a, 's2_0', 2);
    for (let i = 1; i < 6; i++) x = dw('body.stage2.' + i, x, 's2_' + i, 1);
    const b = x;
    x = dw('body.stage3.0', b, 's3_0', 2); const c = dw('body.stage3.1', x, 'fc', 1);
    const o1 = C('fpn.output1.0', a, 'o1', L), o2 = C('fpn.output2.0', b, 'o2', L), o3 = C('fpn.output3.0', c, 'o3', L);
    // o2 = merge2(o2 + up(o3)); o1 = merge1(o1 + up(o2))   (nearest 2x upsampling, input padded to /32)
    ops.push({ op: 'up2n', in: o3, out: 'o3u' });
    ops.push({ op: 'axpby', a: o2, b: 'o3u', out: 'o2s', alpha: 1, beta: 1 });
    const m2 = C('fpn.merge2.0', 'o2s', 'm2', L);
    ops.push({ op: 'up2n', in: m2, out: 'm2u' });
    ops.push({ op: 'axpby', a: o1, b: 'm2u', out: 'o1s', alpha: 1, beta: 1 });
    const m1 = C('fpn.merge1.0', 'o1s', 'm1', L);
    const feats = [m1, m2, o3];
    const outs = [];
    for (let i = 0; i < 3; i++) {
      const s = 'ssh' + (i + 1), f = feats[i];
      C(s + '.conv3X3.0', f, s + 'a', { act: 1 });
      C(s + '.conv5X5_1.0', f, s + 'b1', L);
      C(s + '.conv5X5_2.0', s + 'b1', s + 'b', { act: 1 });
      C(s + '.conv7X7_2.0', s + 'b1', s + 'c1', L);
      C(s + '.conv7x7_3.0', s + 'c1', s + 'c', { act: 1 });
      const cat = [s + 'a', s + 'b', s + 'c'];
      C('ClassHead.' + i + '.conv1x1', cat, 'cls' + i);
      C('BboxHead.' + i + '.conv1x1', cat, 'box' + i);
      C('LandmarkHead.' + i + '.conv1x1', cat, 'ldm' + i);
      outs.push('cls' + i, 'box' + i, 'ldm' + i);
    }
    return { ops: ops, outputs: outs };
  }

  // ---------------- BiSeNet face parsing ----------------
  function bisenet(T) {
    const ops = [];
    const C = (n, i, o, x) => { ops.push(convOp(T, n, Array.isArray(i) ? i : [i], o, Object.assign({ cacheKey: 'bs:' + n }, x))); return o; };
    const R = { act: 1 };
    let x = C('cp.resnet.conv1', 'x', 'r_c1', { stride: 2, pad: 3, act: 1 });
    ops.push({ op: 'maxpool', in: x, out: 'r_mp', k: 3, stride: 2, pad: 1 });
    x = 'r_mp';
    const block = (p, i, o, s) => {
      const r1 = C(p + '.conv1', i, o + '_r1', { stride: s, act: 1 });
      let sc = i;
      if (T[p + '.downsample.0.weight']) sc = C(p + '.downsample.0', i, o + '_sc', { stride: s });
      return C(p + '.conv2', r1, o, { res: sc, act: 1, actAfter: true });
    };
    x = block('cp.resnet.layer1.0', x, 'l1a', 1); x = block('cp.resnet.layer1.1', x, 'l1b', 1);
    x = block('cp.resnet.layer2.0', x, 'l2a', 2); const f8 = block('cp.resnet.layer2.1', x, 'f8', 1);
    x = block('cp.resnet.layer3.0', f8, 'l3a', 2); const f16 = block('cp.resnet.layer3.1', x, 'f16', 1);
    x = block('cp.resnet.layer4.0', f16, 'l4a', 2); const f32 = block('cp.resnet.layer4.1', x, 'f32', 1);
    ops.push({ op: 'gap', in: f32, out: 'g32' });
    C('cp.conv_avg.conv', 'g32', 'avg', R);
    const arm = (p, i, o) => {
      const f = C(p + '.conv.conv', i, o + '_f', R);
      ops.push({ op: 'gap', in: f, out: o + '_g' });
      C(p + '.conv_atten', o + '_g', o + '_a', { act: 3 });
      return f;
    };
    const a32f = arm('cp.arm32', f32, 'a32');
    ops.push({ op: 'chop', in: a32f, mul: 'a32_a', add: 'avg', out: 'f32s' });
    C('cp.conv_head32.conv', 'f32s', 'f32u', { mode: 'up2n', act: 1 });
    const a16f = arm('cp.arm16', f16, 'a16');
    ops.push({ op: 'chop', in: a16f, mul: 'a16_a', out: 'a16m' });
    ops.push({ op: 'axpby', a: 'a16m', b: 'f32u', out: 'f16s', alpha: 1, beta: 1 });
    C('cp.conv_head16.conv', 'f16s', 'f16u', { mode: 'up2n', act: 1 });
    // feature fusion
    C('ffm.convblk.conv', [f8, 'f16u'], 'ffm_f', R);
    ops.push({ op: 'gap', in: 'ffm_f', out: 'ffm_g' });
    C('ffm.conv1', 'ffm_g', 'ffm_a1', { act: 1 });
    C('ffm.conv2', 'ffm_a1', 'ffm_a', { act: 3 });
    ops.push({ op: 'chop', in: 'ffm_f', mul: 'ffm_a', addIn: true, out: 'ffm' });
    C('conv_out.conv.conv', 'ffm', 'co', R);
    C('conv_out.conv_out', 'co', 'logits');
    return { ops: ops, outputs: ['logits'] };
  }

  // ---------------- GFPGAN v1.4 ----------------
  const GFP_LEVELS = 7;
  /** Part 1: U-Net encoder + SFT condition maps. Output 'f4' (256x4x4, for the style code) + conditions cs*, ct*. */
  function gfpganEncoder(T) {
    const ops = [];
    const C = (n, i, o, x) => { ops.push(convOp(T, n, Array.isArray(i) ? i : [i], o, Object.assign({ cacheKey: 'gf:' + n }, x))); return o; };
    const LR = { act: 2, alpha: 0.2 };
    const resblock = (p, i, o, mode) => {
      const t = C(p + '.conv1', i, o + '_t', LR);
      const s = C(p + '.skip', i, o + '_s', { mode: mode });
      return C(p + '.conv2', t, o, { mode: mode, act: 2, alpha: 0.2, res: s });
    };
    let f = C('conv_body_first', 'x', 'e0', LR);
    const skips = [];
    for (let i = 0; i < GFP_LEVELS; i++) { f = resblock('conv_body_down.' + i, f, 'down' + i, 'down2b'); skips.push(f); }
    f = C('final_conv', f, 'f4', LR);
    for (let i = 0; i < GFP_LEVELS; i++) {
      ops.push({ op: 'axpby', a: f, b: skips[GFP_LEVELS - 1 - i], out: 'u' + i + '_in', alpha: 1, beta: 1 });
      f = resblock('conv_body_up.' + i, 'u' + i + '_in', 'up' + i, 'up2b');
      C('condition_scale.' + i + '.0', f, 'cs' + i + '_t', LR);
      C('condition_scale.' + i + '.2', 'cs' + i + '_t', 'cs' + i);
      C('condition_shift.' + i + '.0', f, 'ct' + i + '_t', LR);
      C('condition_shift.' + i + '.2', 'ct' + i + '_t', 'ct' + i);
    }
    const keep = ['f4'];
    for (let i = 0; i < GFP_LEVELS; i++) keep.push('cs' + i, 'ct' + i);
    return { ops: ops, outputs: keep };
  }

  /** Style code: final_linear(f4 flattened C,H,W) -> 16 latents of 512, computed straight from the int4 weights. */
  function gfpganStyle(T, f4) {
    const W = T['final_linear.weight'], B = T['final_linear.bias'].data();
    const out = new Float32Array(B.length);
    const nIn = W.shape[1];
    const t = W.raw, bytes = W.bytes, F16 = window.UnblurifyNets.F16;
    if (t.f === 'q4') {
      const groups = W.size / 32;
      const sc = new Uint16Array(bytes.buffer, bytes.byteOffset + t.o, groups);
      const q = new Uint8Array(bytes.buffer, bytes.byteOffset + t.o + groups * 2, W.size / 2);
      const gpr = nIn / 32;
      for (let r = 0; r < out.length; r++) {
        let acc = 0;
        for (let g = 0; g < gpr; g++) {
          const gi = r * gpr + g, s = F16[sc[gi]], qb = gi * 16, xb = g * 32;
          let a = 0;
          for (let j = 0; j < 16; j++) {
            const v = q[qb + j];
            a += ((v & 15) - 8) * f4[xb + 2 * j] + ((v >> 4) - 8) * f4[xb + 2 * j + 1];
          }
          acc += a * s;
        }
        out[r] = acc + B[r];
      }
    } else {
      const w = W.data();
      for (let r = 0; r < out.length; r++) {
        let acc = 0;
        for (let c = 0; c < nIn; c++) acc += w[r * nIn + c] * f4[c];
        out[r] = acc + B[r];
      }
    }
    return out; // 16*512
  }

  /** Modulate (+ demodulate) a StyleGAN conv weight for one style vector. */
  function modulate(T, prefix, style, demod) {
    const Wt = T[prefix + '.modulated_conv.weight'];
    const W = Wt.data();
    const MW = T[prefix + '.modulated_conv.modulation.weight'].data(), MB = T[prefix + '.modulated_conv.modulation.bias'].data();
    const [o, i, k] = [Wt.shape[0], Wt.shape[1], Wt.shape[2]];
    const kk = k * k, nsf = style.length;
    const s = new Float32Array(i);
    for (let c = 0; c < i; c++) {
      let a = MB[c];
      for (let j = 0; j < nsf; j++) a += MW[c * nsf + j] * style[j];
      s[c] = a;
    }
    for (let oc = 0; oc < o; oc++) {
      const base = oc * i * kk;
      let ss = 0;
      for (let c = 0; c < i; c++) {
        const sc = s[c];
        for (let t = 0; t < kk; t++) { const v = W[base + c * kk + t] * sc; W[base + c * kk + t] = v; ss += v * v; }
      }
      if (demod) {
        const d = 1 / Math.sqrt(ss + 1e-8);
        for (let j = 0; j < i * kk; j++) W[base + j] *= d;
      }
    }
    return { w: W, outC: o, inC: i, k: k };
  }

  /** Seeded standard-normal noise maps for the StyleGAN noise injection. */
  function gaussNoise(n, seed) {
    let s = (seed * 2654435761 + 12345) >>> 0;
    const rnd = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return (s + 0.5) / 4294967296; };
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 2) {
      const u = rnd(), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
      out[i] = r * Math.cos(2 * Math.PI * v);
      if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
    }
    return out;
  }

  /** Part 2: StyleGAN2 decoder with SFT, built for one style code. Needs tensors 'const', cs*, ct* uploaded/kept. */
  function gfpganDecoder(T, style, opts) {
    opts = opts || {};
    const ops = [];
    const lat = (j) => style.subarray(j * 512, j * 512 + 512);
    const noiseScale = opts.noise == null ? 1 : opts.noise;
    const seed = opts.seed || 1;
    let nIdx = 0;
    const styleConv = (p, i, o, j, mode) => {
      const m = modulate(T, p, lat(j), true);
      const nw = T[p + '.weight'].data()[0];
      const res = 2 ** ((nIdx + 5) >> 1);
      const noise = noiseScale && nw ? { data: gaussNoise(res * res, seed * 100 + nIdx), weight: nw * noiseScale, size: res } : null;
      nIdx++;
      ops.push({
        op: 'conv', name: p, in: [i], out: o, w: m.w, b: T[p + '.bias'].data(), outC: m.outC, inC: m.inC, k: m.k, stride: 1,
        pad: m.k >> 1, dw: false, mode: mode || 'same', act: 2, alpha: 0.2, scale: Math.SQRT2, noise: noise, outScale: 1,
        res: null, resScale: 1, resMode: 'same', actAfter: false
      });
      return o;
    };
    const toRGB = (p, i, o, j, skip) => {
      const m = modulate(T, p, lat(j), false);
      ops.push({
        op: 'conv', name: p, in: [i], out: o, w: m.w, b: T[p + '.bias'].data(), outC: 3, inC: m.inC, k: 1, stride: 1, pad: 0,
        dw: false, mode: 'same', act: 0, alpha: 0, scale: 1, outScale: 1, res: skip, resScale: 1, resMode: 'up2b', actAfter: false
      });
      return o;
    };
    const D = 'stylegan_decoder.';
    let out = styleConv(D + 'style_conv1', 'const', 'd_c1', 0);
    let skip = toRGB(D + 'to_rgb1', out, 'rgb_0', 1, null);
    let li = 1;
    for (let l = 0; l < GFP_LEVELS; l++) {
      out = styleConv(D + 'style_convs.' + (2 * l), out, 'd' + l + 'a', li, 'up2b');
      ops.push({ op: 'sft', in: out, scale: 'cs' + l, shift: 'ct' + l, out: 'd' + l + 's' });
      out = styleConv(D + 'style_convs.' + (2 * l + 1), 'd' + l + 's', 'd' + l + 'b', li + 1);
      skip = toRGB(D + 'to_rgbs.' + l, out, 'rgb_' + (l + 1), li + 2, skip);
      li += 2;
    }
    return { ops: ops, outputs: [skip] };
  }

  // ---------------- Real-ESRGAN RRDBNet (x4plus) ----------------
  function rrdb(T, nb) {
    const ops = [];
    const C = (n, i, o, x) => { ops.push(convOp(T, n, Array.isArray(i) ? i : [i], o, Object.assign({ cacheKey: 'rr:' + n }, x))); return o; };
    const LR = { act: 2, alpha: 0.2 };
    nb = nb || 23;
    const fea = C('conv_first', 'x', 'fea');
    let x = fea;
    for (let b = 0; b < nb; b++) {
      const blockIn = x;
      for (let r = 1; r <= 3; r++) {
        const p = 'body.' + b + '.rdb' + r;
        const y = 'b' + b + 'r' + r;
        const x1 = C(p + '.conv1', [x], y + 'x1', LR);
        const x2 = C(p + '.conv2', [x, x1], y + 'x2', LR);
        const x3 = C(p + '.conv3', [x, x1, x2], y + 'x3', LR);
        const x4 = C(p + '.conv4', [x, x1, x2, x3], y + 'x4', LR);
        x = C(p + '.conv5', [x, x1, x2, x3, x4], y, { outScale: 0.2, res: x });
      }
      ops.push({ op: 'axpby', a: x, b: blockIn, out: 'blk' + b, alpha: 0.2, beta: 1 });
      x = 'blk' + b;
    }
    const tr = C('conv_body', x, 'trunk', { res: fea });
    const u1 = C('conv_up1', tr, 'up1', Object.assign({ mode: 'up2n' }, LR));
    const u2 = C('conv_up2', u1, 'up2', Object.assign({ mode: 'up2n' }, LR));
    const hr = C('conv_hr', u2, 'hr', LR);
    C('conv_last', hr, 'out');
    return { ops: ops, outputs: ['out'] };
  }

  window.UnblurifyNetDefs = {
    retinaface: retinaface, bisenet: bisenet, gfpganEncoder: gfpganEncoder, gfpganStyle: gfpganStyle,
    gfpganDecoder: gfpganDecoder, rrdb: rrdb, modulate: modulate, gaussNoise: gaussNoise, GFP_LEVELS: GFP_LEVELS
  };
})();
