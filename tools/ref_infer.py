"""Numpy reference for SRVGGNetCompact x4 (used to verify the WebGL/CPU engines).
Usage: ref_infer.py model.pth in.png out.png [denoise_strength] [wdn.pth]"""
import sys, numpy as np
from PIL import Image
from loadpth import load
def params(p, q=None, s=1.0):
    a = load(p)['params']
    if q is None: return a
    b = load(q)['params']
    return {k: s*np.asarray(a[k], np.float32) + (1-s)*np.asarray(b[k], np.float32) for k in a}
def conv(x, w, b):  # x: C,H,W  w: O,C,3,3
    C, H, W = x.shape
    xp = np.pad(x, ((0,0),(1,1),(1,1)))
    out = np.zeros((w.shape[0], H, W), np.float32)
    for dy in range(3):
        for dx in range(3):
            out += np.tensordot(w[:, :, dy, dx], xp[:, dy:dy+H, dx:dx+W], axes=(1, 0))
    return out + b[:, None, None]
def prelu(x, a): return np.where(x >= 0, x, x * a[:, None, None])
def run(sd, img):
    x = img.transpose(2, 0, 1).astype(np.float32)
    h = x
    i = 0
    while f'body.{i}.weight' in sd:
        w = np.asarray(sd[f'body.{i}.weight'], np.float32)
        if w.ndim == 4:
            h = conv(h, w, np.asarray(sd[f'body.{i}.bias'], np.float32))
        else:
            h = prelu(h, w)
        i += 1
    C, H, W = h.shape  # 48
    h = h.reshape(3, 4, 4, H, W).transpose(0, 3, 1, 4, 2).reshape(3, H*4, W*4)
    h = h + np.repeat(np.repeat(x, 4, 1), 4, 2)
    return np.clip(h.transpose(1, 2, 0), 0, 1)
if __name__ == '__main__':
    s = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    sd = params(sys.argv[1], sys.argv[5] if len(sys.argv) > 5 else None, s)
    img = np.asarray(Image.open(sys.argv[2]).convert('RGB'), np.float32) / 255
    out = run(sd, img)
    Image.fromarray((out*255+0.5).astype(np.uint8)).save(sys.argv[3])
