"""Pack Real-ESRGAN SRVGGNetCompact weights (x4v3 + wdn-x4v3) into a JS file
as base64 float16, in state-dict order. Usage: pack_weights.py x4v3.pth wdn.pth out.js"""
import sys, base64, json, numpy as np
from loadpth import load
def flat(path):
    sd = load(path)['params']
    keys = list(sd.keys())
    arrs = [np.asarray(sd[k], np.float32).ravel() for k in keys]
    shapes = [list(np.asarray(sd[k]).shape) for k in keys]
    return keys, shapes, np.concatenate(arrs)
k1, s1, a = flat(sys.argv[1]); k2, s2, b = flat(sys.argv[2])
assert k1 == k2 and s1 == s2
with open(sys.argv[3], 'w') as f:
    f.write('// Real-ESRGAN realesr-general-x4v3 + realesr-general-wdn-x4v3 weights (BSD-3-Clause, (c) Xintao Wang).\n')
    f.write('// float16, little endian, concatenated in state-dict order.\n')
    f.write('window.UNBLURIFY_MODEL = ' + json.dumps({'shapes': s1}) + ';\n')
    for name, arr in (('strong', a), ('weak', b)):
        f.write("window.UNBLURIFY_MODEL.%s = '%s';\n" % (name, base64.b64encode(arr.astype('<f2').tobytes()).decode()))
print(len(a), 'params each')
