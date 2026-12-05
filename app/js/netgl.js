/* Unblurify - WebGL2 executor for the op graphs in netdefs.js.
 * Tensors are RGBA float texture arrays (4 channels per layer). Every convolution is a fragment-shader pass that
 * computes up to 4 output layers (16 channels) at once through multiple render targets; weights live in float
 * textures (row = output group * taps + tap, column = input group * 4 + input channel).
 * Input up/down-sampling (nearest, bilinear, 2x2 average), activations, the StyleGAN noise injection and residual
 * connections are fused into the convolution, so the big networks run with very few memory round trips.
 */
(function () {
  'use strict';
  const VS = `#version 300 es
  void main(){ vec2 p = vec2(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID & 2) * 2 - 1)); gl_Position = vec4(p, 0.0, 1.0); }`;
  const HDR = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler2D;
  `;
  const yieldNow = () => window.UnblurifyGL.yieldNow();

  // sampling helpers for one input sampler, by resample mode
  function fetchFn(i, mode) {
    const s = 'uIn' + i;
    if (mode === 'same') return `vec4 fin${i}(int l, ivec2 p){ return texelFetch(${s}, ivec3(p, l), 0); }`;
    if (mode === 'up2n') return `vec4 fin${i}(int l, ivec2 p){ return texelFetch(${s}, ivec3(p >> 1, l), 0); }`;
    if (mode === 'down2b') return `vec4 fin${i}(int l, ivec2 p){ ivec2 q = p * 2;
      return 0.25 * (texelFetch(${s}, ivec3(q, l), 0) + texelFetch(${s}, ivec3(q + ivec2(1, 0), l), 0) + texelFetch(${s}, ivec3(q + ivec2(0, 1), l), 0) + texelFetch(${s}, ivec3(q + ivec2(1, 1), l), 0)); }`;
    // up2b: bilinear 2x, align_corners = false, edge clamped
    return `vec4 fin${i}(int l, ivec2 p){
      vec2 sp = max(vec2(0.0), (vec2(p) + 0.5) * 0.5 - 0.5);
      ivec2 a = ivec2(floor(sp)); vec2 f = sp - vec2(a);
      ivec2 b = min(a + 1, uInSize - 1);
      vec4 t00 = texelFetch(${s}, ivec3(a, l), 0), t10 = texelFetch(${s}, ivec3(b.x, a.y, l), 0);
      vec4 t01 = texelFetch(${s}, ivec3(a.x, b.y, l), 0), t11 = texelFetch(${s}, ivec3(b, l), 0);
      return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y); }`;
  }

  function convSrc(cfg) {
    const { nIn, mode, k, stride, pad, dw, NO, res, resMode, noise } = cfg;
    let s = HDR;
    for (let i = 0; i < nIn; i++) s += `uniform sampler2DArray uIn${i}; uniform int uL${i};\n`;
    s += `uniform ivec2 uInSize; uniform ivec2 uEff; uniform sampler2D uW; uniform int uOg0;
    uniform vec4 uBias[${NO}]; uniform int uAct; uniform float uAlpha; uniform float uScale; uniform float uOutScale;
    uniform float uResScale; uniform int uActAfter;\n`;
    if (res) s += `uniform sampler2DArray uRes; uniform ivec2 uResSize;\n`;
    if (noise) s += `uniform sampler2D uNoise; uniform float uNoiseW;\n`;
    for (let j = 0; j < NO; j++) s += `layout(location=${j}) out vec4 o${j};\n`;
    for (let i = 0; i < nIn; i++) s += fetchFn(i, mode) + '\n';
    s += `vec4 actf(vec4 v){ if (uAct == 1) return max(v, 0.0); if (uAct == 2) return max(v, 0.0) + uAlpha * min(v, 0.0);
      if (uAct == 3) return 1.0 / (1.0 + exp(-v)); return v; }\n`;
    if (res) {
      if (resMode === 'up2b') s += `vec4 fres(int l, ivec2 p){
        vec2 sp = max(vec2(0.0), (vec2(p) + 0.5) * 0.5 - 0.5); ivec2 a = ivec2(floor(sp)); vec2 f = sp - vec2(a);
        ivec2 b = min(a + 1, uResSize - 1);
        vec4 t00 = texelFetch(uRes, ivec3(a, l), 0), t10 = texelFetch(uRes, ivec3(b.x, a.y, l), 0);
        vec4 t01 = texelFetch(uRes, ivec3(a.x, b.y, l), 0), t11 = texelFetch(uRes, ivec3(b, l), 0);
        return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y); }\n`;
      else s += `vec4 fres(int l, ivec2 p){ return texelFetch(uRes, ivec3(p, l), 0); }\n`;
    }
    s += `void main(){ ivec2 p = ivec2(gl_FragCoord.xy);\n`;
    for (let j = 0; j < NO; j++) s += `vec4 a${j} = vec4(0.0);\n`;
    s += `for (int ky = 0; ky < ${k}; ky++) { int iy = p.y * ${stride} - ${pad} + ky; if (iy < 0 || iy >= uEff.y) continue;
      for (int kx = 0; kx < ${k}; kx++) { int ix = p.x * ${stride} - ${pad} + kx; if (ix < 0 || ix >= uEff.x) continue;
        int tap = ky * ${k} + kx; ivec2 q = ivec2(ix, iy);\n`;
    if (dw) {
      // depthwise: input layer == output layer
      for (let j = 0; j < NO; j++) s += `a${j} += texelFetch(uW, ivec2(tap, uOg0 + ${j}), 0) * fin0(uOg0 + ${j}, q);\n`;
    } else {
      s += `int col = 0;\n`;
      for (let i = 0; i < nIn; i++) {
        s += `for (int l = 0; l < uL${i}; l++) { vec4 v = fin${i}(l, q);\n`;
        for (let j = 0; j < NO; j++) {
          s += `{ int r = (uOg0 + ${j}) * ${k * k} + tap;
            a${j} += mat4(texelFetch(uW, ivec2(col, r), 0), texelFetch(uW, ivec2(col + 1, r), 0), texelFetch(uW, ivec2(col + 2, r), 0), texelFetch(uW, ivec2(col + 3, r), 0)) * v; }\n`;
        }
        s += `col += 4; }\n`;
      }
    }
    s += `}}\n`;
    for (let j = 0; j < NO; j++) {
      s += `{ vec4 v = a${j} * uScale + uBias[${j}];`;
      if (noise) s += ` v += uNoiseW * texelFetch(uNoise, p, 0).r;`;
      s += ` if (uActAfter == 0) v = actf(v); v *= uOutScale;`;
      if (res) s += ` v += uResScale * fres(uOg0 + ${j}, p);`;
      s += ` if (uActAfter == 1) v = actf(v); o${j} = v; }\n`;
    }
    s += `}`;
    return s;
  }

  const SIMPLE = {
    axpby: `uniform sampler2DArray uA; uniform sampler2DArray uB; uniform int uLayer; uniform float uAl; uniform float uBe; out vec4 o;
      void main(){ ivec2 p = ivec2(gl_FragCoord.xy); o = uAl * texelFetch(uA, ivec3(p, uLayer), 0) + uBe * texelFetch(uB, ivec3(p, uLayer), 0); }`,
    sft: `uniform sampler2DArray uA; uniform sampler2DArray uS; uniform sampler2DArray uT; uniform int uLayer; uniform int uHalf; out vec4 o;
      void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 x = texelFetch(uA, ivec3(p, uLayer), 0);
        if (uLayer >= uHalf) { int l = uLayer - uHalf; x = x * texelFetch(uS, ivec3(p, l), 0) + texelFetch(uT, ivec3(p, l), 0); } o = x; }`,
    chop: `uniform sampler2DArray uA; uniform sampler2DArray uM; uniform sampler2DArray uD; uniform int uHasAdd; uniform int uAddIn; uniform int uLayer; out vec4 o;
      void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 x = texelFetch(uA, ivec3(p, uLayer), 0);
        vec4 v = x * texelFetch(uM, ivec3(0, 0, uLayer), 0); if (uHasAdd == 1) v += texelFetch(uD, ivec3(0, 0, uLayer), 0);
        if (uAddIn == 1) v += x; o = v; }`,
    gap: `uniform sampler2DArray uA; uniform ivec2 uSize; uniform int uLayer; out vec4 o;
      void main(){ vec4 s = vec4(0.0); for (int y = 0; y < uSize.y; y++) { vec4 r = vec4(0.0); for (int x = 0; x < uSize.x; x++) r += texelFetch(uA, ivec3(x, y, uLayer), 0); s += r; }
        o = s / float(uSize.x * uSize.y); }`,
    maxpool: `uniform sampler2DArray uA; uniform ivec2 uSize; uniform int uLayer; uniform int uK; uniform int uS; uniform int uP; out vec4 o;
      void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 m = vec4(-1e30);
        for (int ky = 0; ky < uK; ky++) for (int kx = 0; kx < uK; kx++) { ivec2 q = p * uS - uP + ivec2(kx, ky);
          if (q.x >= 0 && q.y >= 0 && q.x < uSize.x && q.y < uSize.y) m = max(m, texelFetch(uA, ivec3(q, uLayer), 0)); }
        o = m; }`,
    up2n: `uniform sampler2DArray uA; uniform int uLayer; out vec4 o;
      void main(){ ivec2 p = ivec2(gl_FragCoord.xy); o = texelFetch(uA, ivec3(p >> 1, uLayer), 0); }`
  };

  function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error('NetGL shader compile failed: ' + gl.getShaderInfoLog(sh));
    return sh;
  }

  function NetGL(opts) {
    opts = opts || {};
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1;
    const gl = canvas.getContext('webgl2', { antialias: false, depth: false, stencil: false, alpha: true, premultipliedAlpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 not available');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('Float render targets not supported');
    this.gl = gl;
    this.kind = 'gpu';
    this.lost = false;
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; });
    this.actFmt = opts.precision === 32 ? gl.RGBA32F : gl.RGBA16F;
    this.maxDraw = Math.min(4, gl.getParameter(gl.MAX_DRAW_BUFFERS));
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.progs = {};
    this.tensors = {};
    this.pool = {};
    this.wcache = {};
    this.vao = gl.createVertexArray();
    this.fbo = gl.createFramebuffer();
    this.bandWork = opts.bandWork || 4e8;   // MACs per draw before splitting into bands (avoids GPU watchdog resets)
  }

  NetGL.prototype._prog = function (key, fsSrc) {
    let p = this.progs[key];
    if (p) return p;
    const gl = this.gl;
    const pr = gl.createProgram();
    gl.attachShader(pr, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(pr, compile(gl, gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error('NetGL link failed: ' + gl.getProgramInfoLog(pr));
    const u = {};
    const n = gl.getProgramParameter(pr, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(pr, i);
      const nm = info.name.replace(/\[0\]$/, '');
      u[nm] = gl.getUniformLocation(pr, info.name);
    }
    p = { p: pr, u: u };
    this.progs[key] = p;
    return p;
  };

  NetGL.prototype._newTex = function (w, h, layers) {
    const gl = this.gl;
    const key = w + 'x' + h + 'x' + layers;
    const list = this.pool[key];
    if (list && list.length) return list.pop();
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, this.actFmt, w, h, layers);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    t._key = key;
    return t;
  };
  NetGL.prototype._release = function (t) { (this.pool[t._key] = this.pool[t._key] || []).push(t); };
  NetGL.prototype.free = function (name) { const t = this.tensors[name]; if (t) { this._release(t.tex); delete this.tensors[name]; } };
  NetGL.prototype.has = function (name) { return !!this.tensors[name]; };
  NetGL.prototype.clearPool = function () {
    const gl = this.gl;
    for (const k in this.pool) for (const t of this.pool[k]) gl.deleteTexture(t);
    this.pool = {};
  };
  NetGL.prototype.dispose = function () {
    const gl = this.gl;
    for (const n in this.tensors) this.free(n);
    this.clearPool();
    for (const k in this.wcache) gl.deleteTexture(this.wcache[k].tex);
    this.wcache = {};
  };

  NetGL.prototype._alloc = function (name, c, h, w) {
    if (w > this.maxTex || h > this.maxTex) throw new Error('Tensor too large for this GPU (' + w + 'x' + h + ')');
    const layers = Math.ceil(c / 4);
    const t = { tex: this._newTex(w, h, layers), c: c, h: h, w: w, layers: layers };
    if (this.tensors[name]) this.free(name);
    this.tensors[name] = t;
    return t;
  };

  /** Upload a CHW float tensor. */
  NetGL.prototype.upload = function (name, src) {
    const gl = this.gl;
    const t = this._alloc(name, src.c, src.h, src.w);
    const plane = src.h * src.w;
    const buf = new Float32Array(plane * 4);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, t.tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    for (let l = 0; l < t.layers; l++) {
      buf.fill(0);
      for (let k = 0; k < 4; k++) {
        const c = l * 4 + k;
        if (c >= src.c) break;
        const off = c * plane;
        for (let i = 0; i < plane; i++) buf[i * 4 + k] = src.data[off + i];
      }
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, l, src.w, src.h, 1, gl.RGBA, gl.FLOAT, buf);
    }
  };

  /** Download a tensor as CHW float32. */
  NetGL.prototype.download = function (name) {
    const gl = this.gl;
    const t = this.tensors[name];
    if (!t) throw new Error('NetGL: missing tensor ' + name);
    const plane = t.h * t.w;
    const out = new Float32Array(t.c * plane);
    const buf = new Float32Array(plane * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    for (let l = 0; l < t.layers; l++) {
      this._bindOut(t, l, 1);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, t.w, t.h, gl.RGBA, gl.FLOAT, buf);
      for (let k = 0; k < 4; k++) {
        const c = l * 4 + k;
        if (c >= t.c) break;
        const off = c * plane;
        for (let i = 0; i < plane; i++) out[off + i] = buf[i * 4 + k];
      }
    }
    return { c: t.c, h: t.h, w: t.w, data: out };
  };

  /** Build (or fetch from cache) the weight texture of a conv op. */
  NetGL.prototype._weights = function (op, ins) {
    const gl = this.gl;
    if (op.cacheKey && this.wcache[op.cacheKey]) return this.wcache[op.cacheKey];
    const W = op.w || op.wT.data();
    const B = op.b || (op.bT ? op.bT.data() : null);
    const k = op.k, taps = k * k, outG = Math.ceil(op.outC / 4);
    let tw, th, data;
    if (op.dw) {
      tw = taps; th = outG;
      data = new Float32Array(tw * th * 4);
      for (let oc = 0; oc < op.outC; oc++) for (let t = 0; t < taps; t++) data[((oc >> 2) * tw + t) * 4 + (oc & 3)] = W[oc * taps + t];
    } else {
      const inG = ins.reduce((s, t) => s + t.layers, 0);
      tw = inG * 4; th = outG * taps;
      data = new Float32Array(tw * th * 4);
      const inC = op.inC;
      let chBase = 0, gBase = 0;
      for (const t of ins) {
        for (let l = 0; l < t.layers; l++) for (let c = 0; c < 4; c++) {
          const lc = l * 4 + c;
          if (lc >= t.c) continue;
          const ic = chBase + lc, col = (gBase + l) * 4 + c;
          for (let oc = 0; oc < op.outC; oc++) for (let tp = 0; tp < taps; tp++) {
            const row = (oc >> 2) * taps + tp;
            data[(row * tw + col) * 4 + (oc & 3)] = W[(oc * inC + ic) * taps + tp];
          }
        }
        chBase += t.c; gBase += t.layers;
      }
    }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, tw, th);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, tw, th, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    const bias = [];
    for (let g = 0; g < outG; g++) {
      const v = [0, 0, 0, 0];
      for (let j = 0; j < 4; j++) { const oc = g * 4 + j; if (B && oc < op.outC) v[j] = B[oc]; }
      bias.push(v);
    }
    const entry = { tex: tex, bias: bias, outG: outG };
    if (op.cacheKey) this.wcache[op.cacheKey] = entry;
    return entry;
  };

  NetGL.prototype._bindOut = function (t, l0, n) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    const bufs = [];
    for (let j = 0; j < n; j++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + j, t.tex, 0, l0 + j); bufs.push(gl.COLOR_ATTACHMENT0 + j); }
    for (let j = n; j < this.maxDraw; j++) gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + j, null, 0, 0);
    gl.drawBuffers(bufs);
  };

  NetGL.prototype._conv = function (op) {
    const gl = this.gl;
    const ins = op.in.map((n) => { const t = this.tensors[n]; if (!t) throw new Error('NetGL: missing tensor ' + n); return t; });
    const h = ins[0].h, w = ins[0].w;
    const eff = op.mode === 'same' ? [w, h] : op.mode === 'down2b' ? [w >> 1, h >> 1] : [w * 2, h * 2];
    const H = Math.floor((eff[1] + 2 * op.pad - op.k) / op.stride) + 1, Wd = Math.floor((eff[0] + 2 * op.pad - op.k) / op.stride) + 1;
    const WT = this._weights(op, ins);
    const res = op.res ? this.tensors[op.res] : null;
    if (op.res && !res) throw new Error('NetGL: missing residual ' + op.res);
    const out = this._alloc(op.out, op.outC, H, Wd);
    const outG = out.layers;
    const NO = Math.min(this.maxDraw, outG);
    const cfg = { nIn: ins.length, mode: op.mode, k: op.k, stride: op.stride, pad: op.pad, dw: op.dw, NO: NO, res: !!res, resMode: op.resMode, noise: !!op.noise };
    const key = 'conv:' + JSON.stringify(cfg);
    const P = this._prog(key, convSrc(cfg));
    let Pn = null;
    gl.useProgram(P.p);
    let unit = 0;
    ins.forEach((t, i) => {
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D_ARRAY, t.tex);
      gl.uniform1i(P.u['uIn' + i], unit++); gl.uniform1i(P.u['uL' + i], t.layers);
    });
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, WT.tex); gl.uniform1i(P.u.uW, unit++);
    if (res) {
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D_ARRAY, res.tex); gl.uniform1i(P.u.uRes, unit++);
      gl.uniform2i(P.u.uResSize, res.w, res.h); gl.uniform1f(P.u.uResScale, op.resScale);
    }
    let noiseTex = null;
    if (op.noise) {
      noiseTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, noiseTex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, op.noise.size, op.noise.size);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, op.noise.size, op.noise.size, gl.RED, gl.FLOAT, op.noise.data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.uniform1i(P.u.uNoise, unit++); gl.uniform1f(P.u.uNoiseW, op.noise.weight);
    }
    gl.uniform2i(P.u.uInSize, w, h);
    gl.uniform2i(P.u.uEff, eff[0], eff[1]);
    gl.uniform1i(P.u.uAct, op.act); gl.uniform1f(P.u.uAlpha, op.alpha); gl.uniform1f(P.u.uScale, op.scale);
    gl.uniform1f(P.u.uOutScale, op.outScale); gl.uniform1i(P.u.uActAfter, op.actAfter ? 1 : 0);
    // work per pass -> split into horizontal bands if large
    const inC = op.dw ? 1 : ins.reduce((s, t) => s + t.layers * 4, 0);
    const work = Wd * H * inC * op.k * op.k * NO * 4;
    const bands = Math.max(1, Math.min(H, Math.ceil(work / this.bandWork)));
    const bandH = Math.ceil(H / bands);
    for (let og = 0; og < outG; og += NO) {
      const n = Math.min(NO, outG - og);
      if (n !== NO) {
        // last partial pass needs a program with fewer outputs
        const cfg2 = Object.assign({}, cfg, { NO: n });
        Pn = this._prog('conv:' + JSON.stringify(cfg2), convSrc(cfg2));
        this._rebind(Pn, P, ins, WT, res, op, w, h, eff, noiseTex);
      }
      const PP = n !== NO ? Pn : P;
      this._bindOut(out, og, n);
      gl.uniform1i(PP.u.uOg0, og);
      const bias = [];
      for (let j = 0; j < n; j++) bias.push.apply(bias, WT.bias[og + j]);
      gl.uniform4fv(PP.u.uBias, bias);
      for (let y0 = 0; y0 < H; y0 += bandH) {
        gl.viewport(0, y0, Wd, Math.min(bandH, H - y0));
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        if (bands > 1) gl.flush();
      }
    }
    // GL defers the actual deletion until queued draws that use these textures have finished
    if (noiseTex) gl.deleteTexture(noiseTex);
    if (!op.cacheKey) gl.deleteTexture(WT.tex);
    return work * Math.ceil(outG / NO);
  };

  NetGL.prototype._rebind = function (P, Pold, ins, WT, res, op, w, h, eff, noiseTex) {
    // same texture units as the first program; only uniforms need setting
    const gl = this.gl;
    gl.useProgram(P.p);
    let unit = 0;
    ins.forEach((t, i) => { gl.uniform1i(P.u['uIn' + i], unit++); gl.uniform1i(P.u['uL' + i], t.layers); });
    gl.uniform1i(P.u.uW, unit++);
    if (res) { gl.uniform1i(P.u.uRes, unit++); gl.uniform2i(P.u.uResSize, res.w, res.h); gl.uniform1f(P.u.uResScale, op.resScale); }
    if (noiseTex) { gl.uniform1i(P.u.uNoise, unit++); gl.uniform1f(P.u.uNoiseW, op.noise.weight); }
    gl.uniform2i(P.u.uInSize, w, h); gl.uniform2i(P.u.uEff, eff[0], eff[1]);
    gl.uniform1i(P.u.uAct, op.act); gl.uniform1f(P.u.uAlpha, op.alpha); gl.uniform1f(P.u.uScale, op.scale);
    gl.uniform1f(P.u.uOutScale, op.outScale); gl.uniform1i(P.u.uActAfter, op.actAfter ? 1 : 0);
  };

  NetGL.prototype._simple = function (op) {
    const gl = this.gl;
    const P = this._prog(op.op, HDR + SIMPLE[op.op]);
    gl.useProgram(P.p);
    const get = (n) => { const t = this.tensors[n]; if (!t) throw new Error('NetGL: missing tensor ' + n); return t; };
    const bind = (name, t, unit) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D_ARRAY, t.tex); gl.uniform1i(P.u[name], unit); };
    let out;
    if (op.op === 'axpby') {
      const a = get(op.a), b = get(op.b);
      out = this._alloc(op.out, a.c, a.h, a.w);
      bind('uA', a, 0); bind('uB', b, 1); gl.uniform1f(P.u.uAl, op.alpha); gl.uniform1f(P.u.uBe, op.beta);
    } else if (op.op === 'sft') {
      const a = get(op.in), s = get(op.scale), t = get(op.shift);
      out = this._alloc(op.out, a.c, a.h, a.w);
      bind('uA', a, 0); bind('uS', s, 1); bind('uT', t, 2); gl.uniform1i(P.u.uHalf, a.layers >> 1);
    } else if (op.op === 'chop') {
      const a = get(op.in), m = get(op.mul), d = op.add ? get(op.add) : m;
      out = this._alloc(op.out, a.c, a.h, a.w);
      bind('uA', a, 0); bind('uM', m, 1); bind('uD', d, 2);
      gl.uniform1i(P.u.uHasAdd, op.add ? 1 : 0); gl.uniform1i(P.u.uAddIn, op.addIn ? 1 : 0);
    } else if (op.op === 'gap') {
      const a = get(op.in);
      out = this._alloc(op.out, a.c, 1, 1);
      bind('uA', a, 0); gl.uniform2i(P.u.uSize, a.w, a.h);
    } else if (op.op === 'maxpool') {
      const a = get(op.in);
      const H = Math.floor((a.h + 2 * op.pad - op.k) / op.stride) + 1, W = Math.floor((a.w + 2 * op.pad - op.k) / op.stride) + 1;
      out = this._alloc(op.out, a.c, H, W);
      bind('uA', a, 0); gl.uniform2i(P.u.uSize, a.w, a.h); gl.uniform1i(P.u.uK, op.k); gl.uniform1i(P.u.uS, op.stride); gl.uniform1i(P.u.uP, op.pad);
    } else if (op.op === 'up2n') {
      const a = get(op.in);
      out = this._alloc(op.out, a.c, a.h * 2, a.w * 2);
      bind('uA', a, 0);
    } else throw new Error('NetGL: unknown op ' + op.op);
    gl.viewport(0, 0, out.w, out.h);
    for (let l = 0; l < out.layers; l++) {
      this._bindOut(out, l, 1);
      gl.uniform1i(P.u.uLayer, l);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    return out.w * out.h * out.layers * 4;
  };

  NetGL.prototype._waitGPU = async function () {
    const gl = this.gl;
    const s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    for (;;) {
      const r = gl.clientWaitSync(s, 0, 0);
      if (r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED || r === gl.WAIT_FAILED) break;
      await yieldNow();
    }
    gl.deleteSync(s);
    if (this.lost) throw new Error('The GPU reset (WebGL context lost) while running the face / detail networks.');
  };

  /** Run a graph. opts: keep (extra tensor names to keep), onProgress(frac), signal (AbortSignal), syncEvery (MACs) */
  NetGL.prototype.run = async function (graph, opts) {
    opts = opts || {};
    const gl = this.gl;
    const ops = graph.ops, keep = new Set((graph.outputs || []).concat(opts.keep || []));
    const lastUse = {};
    ops.forEach((op, i) => {
      for (const k of ['in', 'a', 'b', 'res', 'scale', 'shift', 'mul', 'add']) {
        const v = op[k];
        if (typeof v === 'string') lastUse[v] = i;
        else if (Array.isArray(v)) for (const n of v) lastUse[n] = i;
      }
    });
    const frees = {};
    for (const n in lastUse) { if (!keep.has(n)) (frees[lastUse[n]] = frees[lastUse[n]] || []).push(n); }
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST);
    let pendingWork = 0;
    const syncEvery = opts.syncEvery || 2e9;
    for (let i = 0; i < ops.length; i++) {
      if (opts.signal && opts.signal.aborted) throw new Error('Cancelled');
      const op = ops[i];
      pendingWork += op.op === 'conv' ? this._conv(op) : this._simple(op);
      if (frees[i]) for (const n of frees[i]) if (n !== op.out) this.free(n);
      if (pendingWork >= syncEvery || i === ops.length - 1) {
        await this._waitGPU();
        pendingWork = 0;
        if (opts.onProgress) opts.onProgress((i + 1) / ops.length);
      }
    }
  };

  window.UnblurifyNetGL = { create: (opts) => new NetGL(opts), convSrc: convSrc };
})();
