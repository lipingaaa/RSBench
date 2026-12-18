"""Materialize sampled test units as GeoTIFF plus a coverage index."""
from pathlib import Path
import csv,json
import numpy as np
import rasterio
from rasterio.transform import Affine
d=Path('data')
gis=Path('GIS')
gis.mkdir(exist_ok=True)
def rows(p):return list(csv.DictReader(open(d/p,encoding='utf8')))
features=[]
for t in ['cover','mask','search','loss','height']:
    src={'loss':'loss','height':'dem'}.get(t,'wc')
    grouped={}
    for r in rows(t+'.csv'):grouped.setdefault(r['region'],[]).append(r)
    for reg,sub in grouped.items():
        with np.load(Path('source/tiles')/(reg+'_'+src+'.npz')) as q:
            transform=Affine(*q['transform'])
        i,j=np.array([[r['row'],r['col']] for r in sub],int).T
        v=np.array([r['label'] for r in sub],dtype='float32' if t=='height' else 'uint8')
        nodata=-9999 if t=='height' else 255
        a=np.full((i.max()-i.min()+1,j.max()-j.min()+1),nodata,dtype=v.dtype)
        a[i-i.min(),j-j.min()]=v
        assert np.sum(a!=nodata)==len(v)
        transform=transform*Affine.translation(int(j.min()),int(i.min()))
        path=gis/(t+'_'+reg+'.tif')
        with rasterio.open(path,'w',driver='GTiff',width=a.shape[1],height=a.shape[0],
            count=1,dtype=a.dtype,compress='deflate',crs='EPSG:4326',transform=transform,nodata=nodata) as ds:
            ds.write(a,1)
        with rasterio.open(path) as ds:
            left,bottom,right,top=ds.bounds
            assert np.array_equal(ds.read(1),a)
        ring=[[left,bottom],[right,bottom],[right,top],[left,top],[left,bottom]]
        features.append(dict(type='Feature',properties=dict(file=path.name,task=t,region=reg,split=sub[0]['split'],n=len(v)),
            geometry=dict(type='Polygon',coordinates=[ring])))
(gis/'inventory.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features)),encoding='utf8')
print(len(features),sum(f['properties']['n'] for f in features))
