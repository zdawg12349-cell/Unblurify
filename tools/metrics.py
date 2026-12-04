"""PSNR / SSIM / LPIPS-free sharpness comparison of upscalers against ground truth."""
import sys, numpy as np
from PIL import Image
def gauss(x, s=1.5):
    r = int(3*s); k = np.exp(-np.arange(-r, r+1)**2/(2*s*s)); k /= k.sum()
    x = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 0, x)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 1, x)
def y(im): a = np.asarray(im.convert('RGB'), np.float64); return a @ [0.299, 0.587, 0.114]
def psnr(a, b): return 10*np.log10(255**2/np.mean((a-b)**2))
def ssim(a, b):
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    ma, mb = gauss(a), gauss(b); va = gauss(a*a)-ma*ma; vb = gauss(b*b)-mb*mb; cov = gauss(a*b)-ma*mb
    return np.mean(((2*ma*mb+C1)*(2*cov+C2))/((ma*ma+mb*mb+C1)*(va+vb+C2)))
def grad(a): return np.mean(np.hypot(np.diff(a, axis=1)[:-1], np.diff(a, axis=0)[:, :-1]))
if __name__ == '__main__':
    gt = Image.open(sys.argv[1]); G = y(gt)
    print('%-28s %7s %7s %8s' % ('method', 'PSNR-Y', 'SSIM', 'detail%'))
    for f in sys.argv[2:]:
        if f.startswith('@'):
            kind, src = f[1:].split(':', 1)
            im = Image.open(src).convert('RGB').resize(gt.size, {'bicubic': Image.BICUBIC, 'lanczos': Image.LANCZOS}[kind]); name = kind
        else:
            im = Image.open(f); name = f.split('/')[-1]
        Y = y(im); b = 4
        print('%-28s %7.2f %7.4f %7.0f%%' % (name, psnr(G[b:-b, b:-b], Y[b:-b, b:-b]), ssim(G[b:-b, b:-b], Y[b:-b, b:-b]), 100*grad(Y)/grad(G)))
