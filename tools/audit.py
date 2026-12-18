from pathlib import Path
import numpy as np,csv,json,hashlib
from scipy.spatial import cKDTree
def load(p):return list(csv.DictReader(open(p,encoding='utf8')))
d=Path('data')
c=json.loads((d/'suite.json').read_text())
seen={}
xyz={k:[] for k in ['train','val','test']}
src=load(d/'sources.csv')
for r in src:
    p=Path('source/tiles')/(r['region']+'_'+r['source']+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['tile_sha256']
counts={}
for t in c['tasks']:
    p=d/t['manifest']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==t['sha256']
    rows=load(p)
    assert len(set(r['id'] for r in rows))==len(rows)
    assert set(r['split'] for r in rows)==set(xyz)
    counts[t['name']]=len(rows)
    for split in xyz:
        sub=[r for r in rows if r['split']==split]
        if t['kind']!='regression':
            assert set(r['label'] for r in sub)==set(r['label'] for r in rows)
        lon,lat=np.radians(np.array([[r['lon'],r['lat']] for r in sub],float)).T
        xyz[split].append(np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        for r in sub:
            assert seen.setdefault(r['region'],split)==split
    for reg in set(r['region'] for r in rows):
        sub=[r for r in rows if r['region']==reg]
        k={'height':'dem','loss':'loss'}.get(t['name'],'wc')
        with np.load(Path('source/tiles')/(reg+'_'+k+'.npz')) as tile:
            a,b,x,dd,e,y=tile['transform']
            i,j=np.array([[r['row'],r['col']] for r in sub],int).T
            z=tile['z'][i,j]
            if k=='wc':
                lut=np.full(256,-1)
                lut[[10,20,30,40,50,80]]=[0,1,1,2,3,4]
                z=lut[z]
            if k=='loss':
                assert set(z)<={0,21}
                z=z==21
            np.testing.assert_allclose(z,[float(r['label']) for r in sub],atol=.00051,rtol=0)
            for field,coord in [('lon',x+(j+.5)*a),('lat',y+(i+.5)*e)]:
                np.testing.assert_allclose(coord,[float(r[field]) for r in sub],atol=1e-9,rtol=0)
gaps={}
for u,v in [('train','val'),('train','test'),('val','test')]:
    dist=cKDTree(np.vstack(xyz[u])).query(np.vstack(xyz[v]))[0].min()
    gaps[u+'_'+v]=round(float(12742*np.arcsin(dist/2)),3)
    assert gaps[u+'_'+v]>50
report=dict(tasks=counts,rows=sum(counts.values()),regions=len(seen),windows=len(src),min_dist_km=gaps)
print(report)
(d/'audit.json').write_text(json.dumps(report,indent=2))
