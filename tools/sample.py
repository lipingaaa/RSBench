"""No network. Read local annual multiband embedding GeoTIFFs."""
from pathlib import Path
import numpy as np
import csv, argparse
import rasterio
from rasterio.warp import transform
def sample(files,rows,quant):
    lon,lat=np.array([[r['lon'],r['lat']] for r in rows],float).T
    missing=np.ones(len(rows),bool)
    X=None
    for p in files:
        with rasterio.open(p) as ds:
            if X is None:X=np.empty((len(rows),ds.count),np.float32)
            if ds.count!=X.shape[1] or not ds.crs:raise ValueError(p)
            x,y=map(np.asarray,transform('EPSG:4326',ds.crs,lon,lat))
            b=ds.bounds
            ix=np.flatnonzero(missing & (x>=b.left)&(x<b.right)&(y>b.bottom)&(y<=b.top))
            if not len(ix):continue
            data=np.ma.vstack(list(ds.sample(zip(x[ix],y[ix]),masked=True))).astype(np.float32)
            ok=~np.ma.getmaskarray(data).any(1)&np.isfinite(data.data).all(1)
            v=data.data
            if quant:
                if ds.count!=64:raise ValueError('expected 64 channels')
                ok &= (np.abs(v)<=127).all(1)&(v==np.round(v)).all(1)
                v=np.sign(v)*(v/127.5)**2
            X[ix[ok]]=v[ok]
            missing[ix[ok]]=False
            if not missing.any():break
    if missing.any():raise ValueError('missing '+str(missing.sum())+' samples, first: '+rows[np.flatnonzero(missing)[0]]['id'])
    return X

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--aef-quantized',action='store_true')
    p.add_argument('--task')
    p.add_argument('--data',type=Path,default=Path('data'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    for t in ([args.task] if args.task else sorted(p.name[:-11] for p in args.data.glob('*_inputs.csv'))):
        dst=args.out/(t+'.npz')
        if dst.exists():raise FileExistsError(dst)
        rows=list(csv.DictReader(open(args.data/(t+'_inputs.csv'))))
        groups={}
        for i,r in enumerate(rows):groups.setdefault((r['region'],r['year'],r['first_year']),[]).append(i)
        X=None
        for (reg,last,first),ix in groups.items():
            def year(y):
                folder=args.root/str(y)
                files=sorted((folder/reg).glob('*.tif'))+sorted(folder.glob('*.tif'))
                return sample(files,[rows[i] for i in ix],args.aef_quantized)
            z=year(last)
            if first!=last:
                prev=year(first)
                z=np.hstack([prev,z,z-prev,abs(z-prev)])
            if X is None:X=np.empty((len(rows),z.shape[1]),np.float32)
            X[ix]=z
        np.savez_compressed(dst,id=np.array([r['id'] for r in rows]),X=X)
        print(t,X.shape)
