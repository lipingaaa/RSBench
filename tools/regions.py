"""Deterministic stratified regional split. No model features or predictions."""
import csv, json, hashlib
from pathlib import Path
import numpy as np

from itertools import product, combinations
INSET=64
SPLITS=['train','val','test']
TASKS=['cover','mask','search']
CLASSES=['tree','low','crop','built','water']
FIXED=['北京','湖北','黑龙江']

def allocate(anchors,records,sources,out):
    zone={a['province']:a['zone'] for a in anchors}
    provinces=sorted(zone)
    zones=sorted(set(zone.values()))
    keys=[r['name'] for r in anchors]
    assert len(set(keys))==42 and len(provinces)==21 and len(zones)==7
    for p in provinces:
        assert sorted(a['stratum'] for a in anchors if a['province']==p)==['land','urban']
    counts=np.zeros((42,3,5),dtype=int)
    for j,t in enumerate(TASKS):
        for row in records[t]:
            if row[5]>=0:counts[keys.index(row[3]),j,row[5]]+=1
    total=counts.sum(axis=0)
    freq=total/total.sum(axis=1,keepdims=True)
    choices=[]
    for z in zones:
        options=[p for p in provinces if zone[p]==z]
        choices.append([p for p in options if p in FIXED] or options)
    proposals=[]
    raw=0
    for test in product(*choices):
        other=[p for p in provinces if p not in test]
        for val in combinations(other,4):
            raw+=1
            if len({zone[p] for p in val})!=4:continue
            if len({zone[p] for p in other if p not in val})!=7:continue
            proposals.append([2 if a['province'] in test else 1 if a['province'] in val else 0 for a in anchors])
    groups=np.array(proposals,np.int8)
    N=len(groups)
    good=np.ones(N,dtype=bool)
    cost=np.zeros(N)
    for i in range(3):
        m=(groups==i).astype(int)
        n=(m@counts.reshape(42,-1)).reshape(N,3,5)
        areas=m@(counts.reshape(42,-1)>0).astype(int)
        good &= (areas.min(axis=1)>=3)&(n.min(axis=(1,2))>=30)&(n[:,1].min(axis=1)>=200)
        peak=np.max(np.where(groups[:,:,None]==i,counts[:,1],0),axis=1)
        good &= (peak<=0.85*n[:,1]).all(axis=1)
        cost+=abs(n/n.sum(axis=2,keepdims=True)-freq).sum(axis=(1,2))/18
    if not good.any():raise ValueError('no feasible split')
    best=np.argmin(np.where(good,cost,np.inf))
    split={k:SPLITS[int(i)] for k,i in zip(keys,groups[best])}
    print('valid',int(good.sum()),'chosen',best+1,round(cost[best],6))
    features=[]
    rows=[]
    for j,(a,s) in enumerate(zip(anchors,sources)):
        key=keys[j]
        assert key==s[0]
        west,north,dx,dy,w,h=s[-6:]
        east,south=west+dx*(w-INSET),north+dy*(h-INSET)
        west,north=west+dx*INSET,north+dy*INSET
        assert west-INSET*dx<=float(a['lon'])<east+INSET*dx and south+INSET*dy<float(a['lat'])<=north-INSET*dy
        with np.load('source/tiles/'+key+'_wc.npz') as d:
            b=np.bincount(d['z'][INSET:-INSET,INSET:-INSET].ravel(),minlength=101)
        c=[b[10],b[20]+b[30],b[40],b[50],b[80]]
        shares=[round(float(x)*100/((w-2*INSET)*(h-2*INSET)),3) for x in c+[(w-2*INSET)*(h-2*INSET)-sum(c)]]
        prop=dict(id=key,cn=a['cn'],province=a['province'],zone=a['zone'],stratum=a['stratum'],split=split[key],
                  anchor_lon=float(a['lon']),anchor_lat=float(a['lat']),west=west,south=south,east=east,north=north,
                  **dict(zip([k+'_pct' for k in CLASSES+['excluded']],shares)),
                  **dict(zip(TASKS,counts[j].sum(1).tolist())))
        rows.append(prop)
        ring=[[west,south],[east,south],[east,north],[west,north],[west,south]]
        features.append(dict(type='Feature',properties=prop,geometry=dict(type='Polygon',coordinates=[ring])))
    with (out/'regions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    (out/'regions.geojson').write_bytes(json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False,indent=2).encode())
    obj=dict(fixed_test=FIXED,inset=INSET,proposals=raw,geographic_candidates=N,feasible=int(good.sum()),winner=int(best+1),mean_tv=float(cost[best]),
             strata=['urban','land'],splits=SPLITS,provinces=[10,4,7],zones=[7,4,7],
             max_segmentation_share=0.85,min_regions_per_class=3,min_records_per_class=[30,200,30],tasks=TASKS)
    (out/'selection.json').write_bytes(json.dumps(obj,indent=2,ensure_ascii=False).encode())
    return split
