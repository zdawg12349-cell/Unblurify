/* Unblurify - GPU (WebGL2) neural super-resolution engine.
 * Runs every convolution of the network as a fragment-shader pass, on overlapping tiles,
 * then resamples the 4x result to the exact target size with an anti-ringing Lanczos-3 filter.
 */
(function () {
  'use strict';

  const MARGIN = 40; // > receptive field (34 px) + resampling support, so tiles are seamless

  const VS = `#version 300 es
  void main(){
    vec2 p = vec2(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID & 2) * 2 - 1));
    gl_Position = vec4(p, 0.0, 1.0);
  }`;

  function convFS(inG) {
    return `#version 300 es
    precision highp float;
    precision highp int;
    precision highp sampler2DArray;
    uniform sampler2DArray uIn;
    uniform vec4 uBias;
    uniform vec4 uAlpha;
    uniform int uAct;
    uniform ivec2 uSize;
    layout(std140) uniform W { mat4 w[${9 * inG}]; };
    out vec4 o;
    void main(){
      ivec2 p = ivec2(gl_FragCoord.xy);
      vec4 acc = uBias;
      for (int ky = 0; ky < 3; ky++) {
        int y = p.y + ky - 1;
        if (y < 0 || y >= uSize.y) continue;
        for (int kx = 0; kx < 3; kx++) {
          int x = p.x + kx - 1;
          if (x < 0 || x >= uSize.x) continue;
          int t = (ky * 3 + kx) * ${inG};
          for (int i = 0; i < ${inG}; i++) {
            acc += w[t + i] * texelFetch(uIn, ivec3(x, y, i), 0);
          }
        }
      }
      if (uAct == 1) acc = max(acc, 0.0) + uAlpha * min(acc, 0.0);
      o = acc;
    }`;
  }

  const SHUFFLE_FS = `#version 300 es
  precision highp float;
  precision highp int;
  precision highp sampler2DArray;
  uniform sampler2DArray uAct;
  uniform sampler2DArray uIn;
  out vec4 o;
  void main(){
    ivec2 P = ivec2(gl_FragCoord.xy);
    ivec2 p = P / 4;
    int sub = (P.y - p.y * 4) * 4 + (P.x - p.x * 4);
    vec3 rgb;
    for (int c = 0; c < 3; c++) {
      int idx = c * 16 + sub;
      vec4 v = texelFetch(uAct, ivec3(p, idx / 4), 0);
      rgb[c] = v[idx - (idx / 4) * 4];
    }
    rgb += texelFetch(uIn, ivec3(p, 0), 0).rgb;
    o = vec4(clamp(rgb, 0.0, 1.0), 1.0);
  }`;

  // Separable Lanczos-3 with partial anti-ringing. uDir: 0 = horizontal, 1 = vertical.
  const RESAMPLE_FS = `#version 300 es
  precision highp float;
  precision highp int;
  uniform sampler2D uSrc;
  uniform int uDir;
  uniform float uRatio;      // source px per output px
  uniform float uOut0;       // global output index of first output texel along uDir
  uniform float uSrc0;       // global source index of first source texel along uDir
  uniform int uSrcLen;       // source texels available along uDir
  uniform float uAR;         // anti-ringing strength
  out vec4 o;
  float sinc(float x){ if (abs(x) < 1e-5) return 1.0; float px = 3.14159265358979 * x; return sin(px) / px; }
  float lanczos(float x){ x = abs(x); return x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0; }
  void main(){
    ivec2 q = ivec2(gl_FragCoord.xy);
    float outIdx = float(uDir == 0 ? q.x : q.y) + uOut0;
    float center = (outIdx + 0.5) * uRatio - 0.5 - uSrc0;
    float f = max(1.0, uRatio);
    float sup = 3.0 * f;
    int j0 = int(ceil(center - sup));
    int j1 = int(floor(center + sup));
    vec4 acc = vec4(0.0); float wsum = 0.0;
    vec4 lo = vec4(1e9); vec4 hi = vec4(-1e9);
    for (int j = j0; j <= j1; j++) {
      int jj = clamp(j, 0, uSrcLen - 1);
      vec4 s = uDir == 0 ? texelFetch(uSrc, ivec2(jj, q.y), 0) : texelFetch(uSrc, ivec2(q.x, jj), 0);
      float d = (float(j) - center) / f;
      float w = lanczos(d);
      acc += w * s; wsum += w;
      if (abs(d) < 1.0) { lo = min(lo, s); hi = max(hi, s); }
    }
    vec4 r = acc / wsum;
    o = mix(r, clamp(r, lo, hi), uAR);
  }`;

  function compile(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('Shader compile failed: ' + gl.getShaderInfoLog(s));
    return s;
  }
  function program(gl, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('Program link failed: ' + gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i);
      u[info.name] = gl.getUniformLocation(p, info.name);
    }
    return { p: p, u: u };
  }

  // Yield to the event loop without timer throttling in background tabs.
  const yieldNow = (function () {
    const ch = new MessageChannel();
    const q = [];
    ch.port1.onmessage = function () { const f = q.shift(); if (f) f(); };
    return function () { return new Promise(function (r) { q.push(r); ch.port2.postMessage(0); }); };
  })();

  function GLEngine() {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1;
    const gl = canvas.getContext('webgl2', { antialias: false, depth: false, stencil: false, alpha: true, premultipliedAlpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 not available');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('Float render targets not supported');
    this.gl = gl;
    this.lost = false;
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; });
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    this.renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    this.kind = 'gpu';
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.uboAlign = gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT);
    this.prog1 = program(gl, convFS(1));
    this.prog16 = program(gl, convFS(16));
    this.progShuffle = program(gl, SHUFFLE_FS);
    this.progResample = program(gl, RESAMPLE_FS);
    for (const pr of [this.prog1, this.prog16]) {
      gl.uniformBlockBinding(pr.p, gl.getUniformBlockIndex(pr.p, 'W'), 0);
    }
    this.vao = gl.createVertexArray();
    this.fbo = gl.createFramebuffer();
    this.alloc = null;
    // sanity check: tiny render/readback
    this._selfTest();
  }

  GLEngine.prototype._selfTest = function () {
    const gl = this.gl;
    const t = this._tex2D(4, 4, gl.RGBA32F);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Float framebuffer incomplete');
    gl.clearColor(0.25, 0.5, 0.75, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const px = new Float32Array(4 * 16);
    gl.readPixels(0, 0, 4, 4, gl.RGBA, gl.FLOAT, px);
    gl.deleteTexture(t);
    if (Math.abs(px[1] - 0.5) > 1e-3) throw new Error('Float readback failed');
  };

  GLEngine.prototype._tex2D = function (w, h, fmt) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  GLEngine.prototype._texArr = function (w, h, layers, fmt) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, fmt, w, h, layers);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return t;
  };

  /** Upload network weights (from UnblurifyModel.getLayers). */
  GLEngine.prototype.setLayers = function (layers) {
    const gl = this.gl;
    if (this.convs) for (const c of this.convs) gl.deleteBuffer(c.ubo);
    const convs = [];
    for (let li = 0; li < layers.length; li++) {
      const L = layers[li];
      if (L.type !== 'conv') continue;
      const next = layers[li + 1];
      const alpha = next && next.type === 'prelu' ? next.a : null;
      const inG = Math.ceil(L.inC / 4), outG = Math.ceil(L.outC / 4);
      const mats = 9 * inG;
      const blockBytes = Math.ceil((mats * 64) / this.uboAlign) * this.uboAlign;
      const data = new Float32Array((blockBytes / 4) * outG);
      for (let og = 0; og < outG; og++) {
        const base = og * blockBytes / 4;
        for (let t = 0; t < 9; t++) {
          const ky = (t / 3) | 0, kx = t % 3;
          for (let ig = 0; ig < inG; ig++) {
            const m = base + (t * inG + ig) * 16;
            for (let col = 0; col < 4; col++) {
              const ic = ig * 4 + col;
              for (let row = 0; row < 4; row++) {
                const oc = og * 4 + row;
                let v = 0;
                if (ic < L.inC && oc < L.outC) v = L.w[((oc * L.inC + ic) * 3 + ky) * 3 + kx];
                data[m + col * 4 + row] = v;
              }
            }
          }
        }
      }
      const ubo = gl.createBuffer();
      gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
      gl.bufferData(gl.UNIFORM_BUFFER, data, gl.STATIC_DRAW);
      const bias = [], al = [];
      for (let og = 0; og < outG; og++) {
        const b4 = [0, 0, 0, 0], a4 = [0, 0, 0, 0];
        for (let k = 0; k < 4; k++) {
          const oc = og * 4 + k;
          if (oc < L.outC) { b4[k] = L.b[oc]; a4[k] = alpha ? alpha[oc] : 0; }
        }
        bias.push(b4); al.push(a4);
      }
      convs.push({ inG: inG, outG: outG, ubo: ubo, blockBytes: blockBytes, bias: bias, alpha: al, act: alpha ? 1 : 0 });
    }
    this.convs = convs;
  };

  GLEngine.prototype._ensureAlloc = function (tw, th, outCols, outRows) {
    const gl = this.gl;
    const a = this.alloc;
    if (a && a.tw >= tw && a.th >= th && a.oc >= outCols && a.or >= outRows) return a;
    if (a) {
      for (const t of [a.input, a.actA, a.actB, a.hr, a.hpass, a.vpass]) gl.deleteTexture(t);
    }
    const W = Math.max(tw, a ? a.tw : 0), H = Math.max(th, a ? a.th : 0);
    const OC = Math.max(outCols, a ? a.oc : 0), OR = Math.max(outRows, a ? a.or : 0);
    this.alloc = {
      tw: W, th: H, oc: OC, or: OR,
      input: this._texArr(W, H, 1, gl.RGBA32F),
      actA: this._texArr(W, H, 16, gl.RGBA16F),
      actB: this._texArr(W, H, 16, gl.RGBA16F),
      hr: this._tex2D(W * 4, H * 4, gl.RGBA16F),
      hpass: this._tex2D(OC, H * 4, gl.RGBA16F),
      vpass: this._tex2D(OC, OR, gl.RGBA32F)
    };
    return this.alloc;
  };

  GLEngine.prototype._waitGPU = async function () {
    const gl = this.gl;
    const s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    for (;;) {
      const r = gl.clientWaitSync(s, 0, 0);
      if (r === gl.ALREADY_SIGNALED || r === gl.CONDITION_SATISFIED) break;
      if (r === gl.WAIT_FAILED) break;
      await yieldNow();
    }
    gl.deleteSync(s);
    if (this.lost) throw new Error('The GPU reset (WebGL context lost). Try a smaller image or close other tabs.');
  };

  /** Core LR tile size for a given output scale (keeps GPU buffers bounded). */
  GLEngine.prototype.coreFor = function (scale) {
    return Math.max(96, Math.min(384, Math.floor(1024 / scale)));
  };

  /**
   * Run the whole image.
   * src: {data: Float32Array RGB (w*h*3, 0..1), w, h}
   * target: {w, h}
   * opts.onProgress(fraction, info), opts.onTile(x0, y0, w, h, Float32Array RGB) for live preview
   * Returns Float32Array RGB (tw*th*3).
   */
  GLEngine.prototype.upscale = async function (src, target, opts) {
    opts = opts || {};
    const gl = this.gl;
    const W = src.w, H = src.h;
    const sx = target.w / W, sy = target.h / H;
    const out = new Float32Array(target.w * target.h * 3);
    const core = this.coreFor(Math.max(sx, sy));
    const tiles = planTiles(W, H, core, MARGIN, sx, sy, target);
    const totalWork = tiles.reduce((s, t) => s + t.tw * t.th, 0) * (this.convs.length + 1);
    let done = 0;
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);

    for (let ti = 0; ti < tiles.length; ti++) {
      const T = tiles[ti];
      if (opts.signal && opts.signal.aborted) throw new Error('Cancelled');
      const A = this._ensureAlloc(T.tw, T.th, T.ow, T.oh);
      // upload input tile (RGBA32F)
      const inp = new Float32Array(T.tw * T.th * 4);
      for (let y = 0; y < T.th; y++) {
        for (let x = 0; x < T.tw; x++) {
          const s = ((T.ty0 + y) * W + (T.tx0 + x)) * 3, d = (y * T.tw + x) * 4;
          inp[d] = src.data[s]; inp[d + 1] = src.data[s + 1]; inp[d + 2] = src.data[s + 2]; inp[d + 3] = 0;
        }
      }
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, A.input);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, T.tw, T.th, 1, gl.RGBA, gl.FLOAT, inp);

      // convolution stack
      let srcTex = A.input, dst = A.actA;
      gl.viewport(0, 0, T.tw, T.th);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      for (let ci = 0; ci < this.convs.length; ci++) {
        const C = this.convs[ci];
        const pr = C.inG === 1 ? this.prog1 : this.prog16;
        gl.useProgram(pr.p);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, srcTex);
        gl.uniform1i(pr.u.uIn, 0);
        gl.uniform2i(pr.u.uSize, T.tw, T.th);
        gl.uniform1i(pr.u.uAct, C.act);
        for (let og = 0; og < C.outG; og++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dst, 0, og);
          gl.bindBufferRange(gl.UNIFORM_BUFFER, 0, C.ubo, og * C.blockBytes, C.blockBytes);
          gl.uniform4fv(pr.u.uBias, C.bias[og]);
          gl.uniform4fv(pr.u.uAlpha, C.alpha[og]);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        await this._waitGPU();
        done += T.tw * T.th;
        if (opts.onProgress) opts.onProgress(done / totalWork, { tile: ti, tiles: tiles.length, layer: ci + 1, layers: this.convs.length });
        // ping-pong
        srcTex = dst;
        dst = (dst === A.actA) ? A.actB : A.actA;
      }
      // pixel shuffle + residual -> HR tile
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, A.hr, 0);
      gl.viewport(0, 0, T.tw * 4, T.th * 4);
      gl.useProgram(this.progShuffle.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D_ARRAY, srcTex);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D_ARRAY, A.input);
      gl.uniform1i(this.progShuffle.u.uAct, 0);
      gl.uniform1i(this.progShuffle.u.uIn, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // horizontal resample: HR tile -> (ow x 4*th)
      const R = this.progResample;
      gl.useProgram(R.p);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(R.u.uSrc, 0);
      gl.uniform1f(R.u.uAR, opts.antiRinging == null ? 0.5 : opts.antiRinging);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, A.hpass, 0);
      gl.viewport(0, 0, T.ow, T.th * 4);
      gl.bindTexture(gl.TEXTURE_2D, A.hr);
      gl.uniform1i(R.u.uDir, 0);
      gl.uniform1f(R.u.uRatio, 4 / sx);
      gl.uniform1f(R.u.uOut0, T.ox0);
      gl.uniform1f(R.u.uSrc0, T.tx0 * 4);
      gl.uniform1i(R.u.uSrcLen, T.tw * 4);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      // vertical resample -> (ow x oh)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, A.vpass, 0);
      gl.viewport(0, 0, T.ow, T.oh);
      gl.bindTexture(gl.TEXTURE_2D, A.hpass);
      gl.uniform1i(R.u.uDir, 1);
      gl.uniform1f(R.u.uRatio, 4 / sy);
      gl.uniform1f(R.u.uOut0, T.oy0);
      gl.uniform1f(R.u.uSrc0, T.ty0 * 4);
      gl.uniform1i(R.u.uSrcLen, T.th * 4);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      await this._waitGPU();
      const px = new Float32Array(T.ow * T.oh * 4);
      gl.readPixels(0, 0, T.ow, T.oh, gl.RGBA, gl.FLOAT, px);
      const tileRGB = new Float32Array(T.ow * T.oh * 3);
      for (let y = 0; y < T.oh; y++) {
        for (let x = 0; x < T.ow; x++) {
          const s = (y * T.ow + x) * 4, d = ((T.oy0 + y) * target.w + (T.ox0 + x)) * 3, d2 = (y * T.ow + x) * 3;
          const r = Math.min(1, Math.max(0, px[s])), g = Math.min(1, Math.max(0, px[s + 1])), b = Math.min(1, Math.max(0, px[s + 2]));
          out[d] = r; out[d + 1] = g; out[d + 2] = b;
          tileRGB[d2] = r; tileRGB[d2 + 1] = g; tileRGB[d2 + 2] = b;
        }
      }
      done += T.tw * T.th;
      if (opts.onTile) opts.onTile(T.ox0, T.oy0, T.ow, T.oh, tileRGB);
      if (opts.onProgress) opts.onProgress(done / totalWork, { tile: ti + 1, tiles: tiles.length, layer: this.convs.length, layers: this.convs.length });
    }
    return out;
  };

  /** Raw 4x network output for a small RGB image (used for verification + benchmarking). */
  GLEngine.prototype.raw4x = async function (src) {
    return this.upscale(src, { w: src.w * 4, h: src.h * 4 }, { antiRinging: 0 });
  };

  /**
   * Split the image into overlapping tiles. Each tile owns a "core" block of input pixels and the
   * output pixels whose centres fall inside that core; MARGIN pixels of context are added around it.
   */
  function planTiles(W, H, core, margin, sx, sy, target) {
    const tiles = [];
    const nx = Math.ceil(W / core), ny = Math.ceil(H / core);
    const cw = Math.ceil(W / nx), ch = Math.ceil(H / ny);
    const firstOut = (c, s, n) => Math.min(n, Math.max(0, Math.ceil(c * s - 0.5)));
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const cx0 = i * cw, cx1 = Math.min(W, cx0 + cw);
        const cy0 = j * ch, cy1 = Math.min(H, cy0 + ch);
        if (cx0 >= cx1 || cy0 >= cy1) continue;
        const tx0 = Math.max(0, cx0 - margin), tx1 = Math.min(W, cx1 + margin);
        const ty0 = Math.max(0, cy0 - margin), ty1 = Math.min(H, cy1 + margin);
        const ox0 = firstOut(cx0, sx, target.w), ox1 = cx1 === W ? target.w : firstOut(cx1, sx, target.w);
        const oy0 = firstOut(cy0, sy, target.h), oy1 = cy1 === H ? target.h : firstOut(cy1, sy, target.h);
        if (ox1 <= ox0 || oy1 <= oy0) continue;
        tiles.push({ tx0: tx0, ty0: ty0, tw: tx1 - tx0, th: ty1 - ty0, ox0: ox0, oy0: oy0, ow: ox1 - ox0, oh: oy1 - oy0 });
      }
    }
    return tiles;
  }

  window.UnblurifyGL = {
    create: function () { return new GLEngine(); },
    planTiles: planTiles,
    MARGIN: MARGIN,
    yieldNow: yieldNow
  };
})();
