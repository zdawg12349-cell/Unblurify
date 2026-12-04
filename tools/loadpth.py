import zipfile, pickle, numpy as np, sys
DT={'FloatStorage':np.float32,'HalfStorage':np.float16,'DoubleStorage':np.float64,'LongStorage':np.int64}
def load(path):
    z=zipfile.ZipFile(path); names=z.namelist(); root=names[0].split('/')[0]
    class U(pickle.Unpickler):
        def find_class(self,mod,name):
            if name=='_rebuild_tensor_v2':
                def rb(storage,offset,size,stride,*a):
                    arr=storage
                    if len(size)==0: return arr[offset]
                    return np.lib.stride_tricks.as_strided(arr[offset:],shape=size,strides=[s*arr.itemsize for s in stride]).copy()
                return rb
            if name in DT: return name
            if mod=='collections' and name=='OrderedDict':
                import collections; return collections.OrderedDict
            return super().find_class(mod,name)
        def persistent_load(self,pid):
            _,stype,key,loc,n=pid
            return np.frombuffer(z.read(f'{root}/data/{key}'),dtype=DT[stype])
    return U(z.open(f'{root}/data.pkl')).load()
if __name__=='__main__':
    d=load(sys.argv[1]); print(type(d), list(d.keys())[:5])
    sd=d.get('params',d)
    for k,v in list(sd.items())[:6]+list(sd.items())[-4:]: print(k,getattr(v,'shape',v))
    print(len(sd))
