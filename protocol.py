"""Create a portable evaluation suite. All paths are relative to the recipe."""
from pathlib import Path
import json, argparse, csv, hashlib, math
import numpy as np
KINDS=('classification','segmentation','retrieval')
METRICS=dict(zip(KINDS,['Macro F1','mIoU','Top-1']))
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def column(r,k):
    a=np.array([i[k] for i in r])
    check(len(a)>0 and all(x.strip() for x in a),'empty field: '+k)
    return a
def match(ids,keys,x):
    idx={s:i for i,s in enumerate(keys)}
    check(len(idx)==len(keys)==len(x) and set(ids)==set(idx),'missing, extra or duplicate IDs')
    return x[[idx[s] for s in ids]]
def validate(c):
    ts=c['tasks']
    check(c['suite'].strip() and ts and len(set(t['name'] for t in ts))==len(ts),'duplicate or empty tasks')
    check(c['status'] in ('development','locked'),'invalid status')
    check(0<c['margin']<=100 and 0<c['guard']<=100,'invalid thresholds')
    weights=c['weights']
    check(set(weights)=={t['name'] for t in ts} and all(0<v<=1 for v in weights.values()) and abs(sum(weights.values())-1)<1e-10,'positive weight required per task; sum must equal 1')
    for t in ts:
        check(t['kind'] in KINDS and t['name'].isascii() and t['name'].isidentifier() and t['dataset'].strip(),'invalid task')
        check(t['scenario'] in ('region','spatial','future','joint'),'invalid scenario')
def crosscheck(r,t,seen):
    for row in r:
        for field in (['block','region'] if t['scenario'] in ('region','joint') else ['block']):
            key=(field,row[field])
            check(seen.setdefault(key,row['split'])==row['split'],'cross-task split leakage: '+str(key))
        key=('block_region',row['block'])
        check(seen.setdefault(key,row['region'])==row['region'],'ambiguous block: '+str(key))
def manifest(path,t):
    r=rows(path)
    ids,s,g,region=map(lambda k:column(r,k),['id','split','block','region'])
    year=column(r,'year').astype(int)
    check(len(set(ids))==len(ids) and set(s)=={'train','val','test'},'IDs or split invalid')
    tr,va,te=[s==k for k in ['train','val','test']]
    for v in [g]+([region] if t['scenario'] in ('region','joint') else []):
        check(len(set(zip(v,s)))==len(set(v)),'split leakage: block or region')
    check(t['scenario'] in ('spatial','region','future','joint'),'unknown scenario')
    if t['scenario'] in ('future','joint'):
        check(year[tr].max()<year[va].min() and year[va].max()<year[te].min(),'time leakage')
    y=column(r,'label').astype(float)
    check(np.isfinite(y).all(),'invalid label')
    check(np.array_equal(np.unique(y),np.arange(len(np.unique(y)))) and len(set(y))>1,'classes must be 0..K-1')
    check(all(set(y[q])==set(y) for q in [tr,va,te]),'missing class in split')
    y=y.astype(int)
    check(len(set(g[te]))>=2,'need multiple test blocks')
    return ids,tr,te,g,y
