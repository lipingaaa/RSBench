from pathlib import Path
import numpy as np,csv,json,hashlib
from scipy.spatial import cKDTree
def load(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
d=Path('data')
c=json.loads((d/'suite.json').read_text(encoding='utf8'))
seen={}
xyz={k:[] for k in ['train','val','test']}
src=load(d/'sources.csv')
for r in src:
    p=Path('source/tiles')/(r['region']+'_'+r['source']+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['tile_sha256']
registry=load(d/'regions.csv')
assert len(registry)==len(src)==42
assert len({i['id'] for i in registry})==42
assert len({(a['province'],a['split']) for a in registry})==len({a['province'] for a in registry})==21
assert {'HarbinNewArea','Haidian','Wuhan'}<={a['id'] for a in registry if a['split']=='test'}
for k,n,z in [('train',20,7),('val',8,4),('test',14,7)]:
    group=[a for a in registry if a['split']==k]
    assert len(group)==n and len({a['zone'] for a in group})==z
for k,h in c['files'].items():
    assert hashlib.sha256((d/k).read_bytes()).hexdigest()==h
index={i['id']:i for i in registry}
for i,a in enumerate(registry):
    for b in registry[:i]:
        assert any(float(q[side])<=float(r[other]) for q,r in [(a,b),(b,a)] for side,other in [('east','west'),('north','south')])
points=load(d/'points.csv')
lookup={p['id']:p for p in points}
assert len(lookup)==len(points)==len({(p['lon'],p['lat']) for p in points})
support=[]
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
        assert set(r['label'] for r in sub)==set(r['label'] for r in rows)
        for k in range(5):
            from collections import Counter
            areas=Counter(r['region'] for r in sub if int(r['label'])==k)
            ratio=max(areas.values())/sum(areas.values())
            assert len(areas)>=3 and sum(areas.values())>=(200 if t['name']=='mask' else 30)
            assert t['name']!='mask' or ratio<=.85
            support.append([t['name'],split,k,len(areas),sum(areas.values()),areas.most_common(1)[0][0],round(ratio*100,3)])
        lon,lat=np.radians(np.array([[r['lon'],r['lat']] for r in sub],float)).T
        xyz[split].append(np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        for r in sub:
            ref=lookup.pop(r['id'])
            assert all(ref[key]==r[key] for key in ref)
            a=index[r['region']]
            assert a['split']==split and float(a['west'])<float(r['lon'])<float(a['east']) and float(a['south'])<float(r['lat'])<float(a['north'])
            assert seen.setdefault(r['region'],split)==split
    for reg in set(r['region'] for r in rows):
        sub=[r for r in rows if r['region']==reg]
        k='wc'
        with np.load(Path('source/tiles')/(reg+'_'+k+'.npz')) as tile:
            a,b,x,dd,e,y=tile['transform']
            i,j=np.array([[r['row'],r['col']] for r in sub],int).T
            z=tile['z'][i,j]
            if k=='wc':
                lut=np.full(256,-1)
                lut[[10,20,30,40,50,80]]=[0,1,1,2,3,4]
                z=lut[z]
            np.testing.assert_allclose(z,[float(r['label']) for r in sub],atol=.00051,rtol=0)
            for field,coord in [('lon',x+(j+.5)*a),('lat',y+(i+.5)*e)]:
                np.testing.assert_allclose(coord,[float(r[field]) for r in sub],atol=1e-9,rtol=0)
assert not lookup
with (d/'class_support.csv').open('w',encoding='utf8',newline='') as h:
    w=csv.writer(h,lineterminator='\n')
    w.writerow(['task','split','class','regions','n','largest_region','largest_share_pct'])
    w.writerows(support)
gaps={}
for u,v in [('train','val'),('train','test'),('val','test')]:
    dist=cKDTree(np.vstack(xyz[u])).query(np.vstack(xyz[v]))[0].min()
    gaps[u+'_'+v]=round(float(12742*np.arcsin(dist/2)),3)
    assert gaps[u+'_'+v]>50
report=dict(no_overlap=True,unique_locations=len(points),tasks=counts,rows=sum(counts.values()),regions=len(seen),windows=len(src),min_dist_km=gaps)
print(report)
(d/'audit.json').write_text(json.dumps(report,indent=2))
