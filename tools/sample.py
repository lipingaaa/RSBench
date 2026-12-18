"""No network. Read local annual multiband embedding GeoTIFFs."""
from pathlib import Path
import numpy as np
import csv, argparse, json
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
            ok=~np.ma.getmaskarray(data).any(1)&np.isfinite(data.data).all(1)&np.any(data.data!=0,axis=1)
            v=data.data
            if quant:
                if ds.count!=64:raise ValueError('expected 64 channels')
                ok &= (np.abs(v)<=127).all(1)&(v==np.round(v)).all(1)
                v=np.sign(v)*(v/127.5)**2
            X[ix[ok]]=v[ok]
            missing[ix[ok]]=False
            if not missing.any():break
    if X is not None:X[missing]=np.nan
    return X

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--aef-quantized',action='store_true')
    p.add_argument('--entry',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data'))
    args=p.parse_args()
    card=json.loads(args.entry.read_text(encoding='utf-8-sig'))
    if card['track']!='dataset':raise ValueError('dataset entry required')
    args.out.mkdir(parents=True)
    for t in sorted(p.name[:-11] for p in args.data.glob('*_inputs.csv')):
        dst=args.out/(t+'.npz')
        if dst.exists():raise FileExistsError(dst)
        rows=list(csv.DictReader(open(args.data/(t+'_inputs.csv'),encoding='utf-8-sig')))
        groups={}
        for i,r in enumerate(rows):groups.setdefault((r['region'],r['year'],r['first_year']),[]).append(i)
        X=None
        for (reg,last,first),ix in groups.items():
            def year(y):
                folder=args.root/str(y)
                files=sorted((folder/reg).glob('*.tif'))+sorted(folder.glob('*.tif'))
                return sample(files,[rows[i] for i in ix],args.aef_quantized)
            z=year(last)
            if z is None:continue
            if X is None:X=np.full((len(rows),z.shape[1]),np.nan,np.float32)
            if z.shape[1]!=X.shape[1]:raise ValueError('dimension mismatch')
            X[ix]=z
        if X is None:raise ValueError(f'{t}: no input tiles')
        np.savez_compressed(dst,id=np.array([r['id'] for r in rows]),X=X)
        print(t,X.shape)
    (args.out/'entry.json').write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding='utf8')
