"""Create a portable evaluation suite. All paths are relative to the recipe."""
from pathlib import Path
import json, argparse, csv, hashlib, math
import numpy as np
KINDS=('classification','segmentation','change','regression','retrieval')
METRICS=dict(zip(KINDS,['Macro F1','mIoU','正类 F1','归一化 MAE','Top-1']))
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
        if t['kind']=='regression':check(t.get('unit','').strip(),'missing unit')
def crosscheck(r,t,seen):
    for row in r:
        for field in (['block','region'] if t['scenario'] in ('region','joint') else ['block']):
            key=(field,row[field])
            check(seen.setdefault(key,row['split'])==row['split'],'cross-task split leakage: '+str(key))
        key=('block_region',row['block'])
        check(seen.setdefault(key,row['region'])==row['region'],'ambiguous block: '+str(key))
def compile_recipe(recipe,out,lock=False):
    c=json.loads(recipe.read_text(encoding='utf-8-sig'))
    c['status']='locked' if lock else 'development'
    validate(c)
    check(not out.exists(),'new output directory required')
    seen={}
    for t in c['tasks']:
        path=recipe.parent/t['manifest']
        ids,tr,te,g,y=manifest(path,t)
        r=rows(path)
        crosscheck(r,t,seen)
        if 'labels' in t:check(len(t['labels'])==len(set(y)),'class dictionary mismatch')
        print(t['name'],len(ids),int(tr.sum()),int(te.sum()))
    out.mkdir(parents=True)
    for t in c['tasks']:
        raw=recipe.parent/t['manifest']
        r=rows(raw)
        t['manifest']=t['name']+'.csv'
        p=out/t['manifest']
        p.write_bytes(raw.read_bytes())
        t['sha256']=digest(p)
        for suffix,fields,part in [('_inputs',['id','split','block','region','year','lon','lat','first_year'],r),
                                  ('_trainval',['id','split','label'],[x for x in r if x['split']!='test']),
                                  ('_submit',['id','pred'],[{'id':x['id'],'pred':''} for x in r if x['split']=='test'])]:
            with (out/(t['name']+suffix+'.csv')).open('w',encoding='utf8',newline='') as h:
                w=csv.DictWriter(h,fieldnames=fields,extrasaction='ignore')
                w.writeheader()
                for x in part:
                    if suffix=='_inputs':
                        x['first_year']=x.get('first_year') or x['year']
                    w.writerow(x)
    p=out/'suite.json'
    p.write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'suite.sha256').write_text(digest(p),encoding='ascii')
    print(p,digest(p))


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
    if t['kind']!='regression':
        check(np.array_equal(np.unique(y),np.arange(len(np.unique(y)))) and len(set(y))>1,'classes must be 0..K-1')
        check(all(set(y[q])==set(y) for q in [tr,va,te]),'missing class in split')
        if t['kind']=='change':
            check(y.max()==1,'binary change only')
        y=y.astype(int)
    else:
        check(np.ptp(y[tr])>0 and np.ptp(y[te])>0,'constant regression target')
    check(len(set(g[te]))>=2,'need multiple test blocks')
    return ids,tr,te,g,y


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('recipe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--lock',action='store_true')
    a=p.parse_args()
    compile_recipe(a.recipe,a.out,a.lock)
