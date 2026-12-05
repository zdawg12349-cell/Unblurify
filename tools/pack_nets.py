"""Pack PyTorch .pth networks into lazily-loaded JS weight files for Unblurify.

  python3 tools/pack_nets.py <name> <file.pth> <outdir> [--fold-bn] [--q8] [--q4 key1,key2] [--drop prefix1,prefix2]

Writes <outdir>/<name>.js (index + tensor table) and <outdir>/<name>.<i>.js chunks (base64).
Formats: f16 (half floats), q8 (int8, one f16 scale per output row), q4 (int4, one f16 scale per 32 values).
BatchNorm layers can be folded into the preceding convolution (--fold-bn).
Needs PyTorch (loaded with weights_only=True, i.e. no pickled code is executed)."""
import sys, json, base64, re, numpy as np, torch

CHUNK = 12 * 1024 * 1024  # binary bytes per chunk file


def load_sd(path):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    for k in ('params_ema', 'params', 'state_dict'):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    return {k: v.float().numpy() for k, v in sd.items() if hasattr(v, 'numpy')}


def conv_of(bn):
    parts = bn.split('.')
    last = parts[-1]
    if last.isdigit():
        parts[-1] = str(int(last) - 1)
    elif last == 'bn_atten':
        parts[-1] = 'conv_atten'
    elif re.fullmatch(r'bn\d*', last):
        parts[-1] = 'conv' + last[2:]
    else:
        raise ValueError(bn)
    return '.'.join(parts)


def fold_bn(sd, eps=1e-5):
    out = dict(sd)
    for k in list(sd):
        if not k.endswith('.running_mean'):
            continue
        p = k[:-len('.running_mean')]
        c = conv_of(p)
        g, b, m, v = sd[p + '.weight'], sd[p + '.bias'], sd[p + '.running_mean'], sd[p + '.running_var']
        s = g / np.sqrt(v + eps)
        w = sd[c + '.weight']
        out[c + '.weight'] = w * s.reshape(-1, *([1] * (w.ndim - 1)))
        cb = sd.get(c + '.bias', np.zeros_like(m))
        out[c + '.bias'] = (cb - m) * s + b
        for suf in ('.weight', '.bias', '.running_mean', '.running_var', '.num_batches_tracked'):
            out.pop(p + suf, None)
    return {k: v for k, v in out.items() if not k.endswith('num_batches_tracked')}


def q8(w):
    W = w.reshape(w.shape[0], -1).astype(np.float64)
    s = np.abs(W).max(1) / 127
    s[s == 0] = 1
    s16 = np.maximum(s, 6.2e-5).astype(np.float16)  # keep the scale a normal half float
    s = s16.astype(np.float64)
    q = np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8)
    return s16.tobytes() + q.tobytes()


def q4(w, g=32):
    W = w.reshape(-1, g).astype(np.float64)
    s = np.abs(W).max(1) / 7
    s[s == 0] = 1
    s16 = np.maximum(s, 6.2e-5).astype(np.float16)
    s = s16.astype(np.float64)
    q = (np.clip(np.round(W / s[:, None]), -7, 7) + 8).astype(np.uint8).reshape(-1)
    packed = (q[0::2] | (q[1::2] << 4)).astype(np.uint8)
    return s16.tobytes() + packed.tobytes()


def main():
    name, path, outdir = sys.argv[1:4]
    args = sys.argv[4:]
    sd = load_sd(path)
    if '--fold-bn' in args:
        sd = fold_bn(sd)
    drop = []
    if '--drop' in args:
        drop = args[args.index('--drop') + 1].split(',')
    q4keys = []
    if '--q4' in args:
        q4keys = args[args.index('--q4') + 1].split(',')
    use_q8 = '--q8' in args
    table, blobs, off = [], [], 0
    for k, v in sd.items():
        if any(k.startswith(d) for d in drop):
            continue
        if k in q4keys and v.size % 32 == 0:
            fmt, b = 'q4', q4(v)
        elif use_q8 and v.ndim >= 2 and v.size >= 1024:
            fmt, b = 'q8', q8(v.reshape(v.shape[1] if v.ndim == 5 and v.shape[0] == 1 else v.shape[0], -1))
        else:
            fmt, b = 'f16', v.astype('<f2').tobytes()
        shape = list(v.shape)
        if v.ndim == 5 and v.shape[0] == 1:  # StyleGAN modulated conv weight (1,o,i,k,k)
            shape = shape[1:]
        pad = (-len(b)) % 4
        table.append({'n': k, 's': shape, 'f': fmt, 'o': off, 'l': len(b)})
        blobs.append(b + b'\0' * pad)
        off += len(b) + pad
    data = b''.join(blobs)
    chunks = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
    with open(f'{outdir}/{name}.js', 'w') as f:
        f.write(f'// Unblurify network "{name}" - tensor table. Weights are in {name}.0.js ... {name}.{len(chunks) - 1}.js\n')
        f.write('(window.UNBLURIFY_NETS = window.UNBLURIFY_NETS || {})[%s] = %s;\n' % (
            json.dumps(name), json.dumps({'bytes': len(data), 'chunks': len(chunks), 'tensors': table}, separators=(',', ':'))))
    for i, c in enumerate(chunks):
        with open(f'{outdir}/{name}.{i}.js', 'w') as f:
            f.write("window.UnblurifyNets.chunk(%s,%d,'%s');\n" % (json.dumps(name), i, base64.b64encode(c).decode()))
    print(name, len(table), 'tensors', len(data) / 1e6, 'MB in', len(chunks), 'chunks')


if __name__ == '__main__':
    main()
