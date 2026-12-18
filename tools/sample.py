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
    args=p.parse_args()
    card=json.loads(args.entry.read_text(encoding='utf-8-sig'))
    if card.get('year')!=2021:raise ValueError('year must be 2021')
    args.out.mkdir(parents=True)
    rows=list(csv.DictReader(open('data/points.csv',encoding='utf-8-sig')))
    groups={}
    for i,r in enumerate(rows):groups.setdefault(r['region'],[]).append(i)
    X=None
    coverage=[]
    for reg,ix in groups.items():
        folder=args.root/'2021'
        files=sorted((folder/reg).glob('*.tif'))+sorted(folder.glob('*.tif'))
        z=sample(files,[rows[i] for i in ix],args.aef_quantized)
        n=0
        if z is not None:
            if X is None:X=np.full((len(rows),z.shape[1]),np.nan,np.float32)
            if z.shape[1]!=X.shape[1]:raise ValueError('dimension mismatch')
            X[ix]=z
            n=int(np.isfinite(z).all(1).sum())
        coverage.append([reg,len(ix),n,len(ix)-n])
    with (args.out/'coverage.csv').open('w',newline='',encoding='utf8') as h:
        w=csv.writer(h)
        w.writerow(['region','expected','valid','missing'])
        w.writerows(coverage)
    if X is None or not np.isfinite(X).all():
        raise ValueError('incomplete coverage; see coverage.csv; no submission generated')
    np.savez_compressed(args.out/'vectors.npz',id=np.array([r['id'] for r in rows]),X=X)
    (args.out/'entry.json').write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding='utf8')
