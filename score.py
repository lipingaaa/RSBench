"""RSBench 3.0 | Single-model and paired evaluation on frozen public labels."""
from pathlib import Path
import csv, json, argparse, hashlib, sys, warnings
import numpy as np
import sklearn, scipy
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from protocol import *
from probes import infer,SEED
from metrics import measure,verdict
B=2000

def run(config,base,new,track,out):
    single=base is None
    if single:base=new
    check(digest(config)==config.with_suffix('.sha256').read_text().strip(),'suite changed, check version')
    check(not out.exists(),'output already exists, choose a new directory')
    c=json.loads(config.read_text(encoding='utf-8-sig'))
    ts=c['tasks']
    validate(c)
    seen={}
    code=hashlib.sha256(''.join(digest(Path(__file__).with_name(k+'.py')) for k in ('score','protocol','probes','metrics')).encode()).hexdigest()
    report=dict(suite=c['suite'],track=track,status=c['status'],config=digest(config),code=code,guard=c["guard"],margin=c["margin"],draws=B,
                versions=[sys.version,np.__version__,scipy.__version__,sklearn.__version__],
                base=str(base),candidate=str(new),tasks={})
    families={}
    eligible=c['status']=='locked'
    drop=False
    output=[]
    weights=c['weights']
    regional=[]

    contributions=[]
    for t in ts:
        name,kind=t['name'],t['kind']
        check(kind in KINDS and name.isidentifier(),'invalid kind or task name')
        path=config.parent/t['manifest']
        check(digest(path)==t['sha256'],'manifest hash mismatch: '+name)
        m=manifest(path,t)
        ids,tr,te,g,y=m
        n=len(set(g[te]))
        eligible &= n>=20
        raw=rows(path)
        crosscheck(raw,t,seen)
        regions=column(raw,'region')
        eligible &= len(set(regions[te]))>=5
        byblock=dict(zip(g,regions))
        if kind!='regression':
            eligible &= all(len(set(g[te & (y==k)]))>=10 for k in np.unique(y))
        def draw(region):
            rng=np.random.default_rng(SEED+int(hashlib.sha256(region.encode()).hexdigest()[:8],16))
            return rng.exponential(size=B)
        w=np.vstack([np.ones(n),np.column_stack([draw(byblock[k]) for k in np.unique(g[te])])])
        w[1:]/=w[1:].mean(1,keepdims=True)
        paths=[d/(name+('.csv' if track=='application' else '.npz')) for d in (base,new)]
        preds=[infer(paths[0],m,kind,track)]
        preds.append(preds[0] if single else infer(paths[1],m,kind,track))
        for area in np.unique(regions[te]):
            select=regions[te]==area
            for role,pred in zip(['base','candidate'],preds):
                if role=='base' and single:continue
                zz=y[te][select]
                val=np.mean(abs(zz-pred[select])) if kind=='regression' else np.mean(zz==pred[select])*100
                regional.append([name,area,role,len(zz),'MAE('+t.get('unit','')+')' if kind=='regression' else 'OA(%)',round(float(val),6)])
        (b,bd),(v,vd)=[measure(m,p,t,w) for p in preds]
        delta=v-b
        lo,hi=np.percentile(delta[1:],[2.5,97.5])
        local=bool(delta[0]<-c['guard'])
        if kind!='regression':
            key='IoU' if kind=='segmentation' else 'F1'
            local |= bool(np.min(np.subtract(vd[key],bd[key]))*100 < -c['guard'])
        drop |= local
        report['tasks'][name]=dict(kind=kind,title=t.get('title',name),unit=t.get('unit',''),labels=t.get('labels'),scenario=t['scenario'],n_test=int(te.sum()),blocks=n,regions=len(set(regions[te])),
            hashes=[digest(p) for p in paths],base=bd,candidate=vd,base_score=b[0],new_score=v[0],
            delta=delta[0],interval=[lo,hi],guard=local)
        families.setdefault(kind,{}).setdefault(t['dataset'],[]).append(np.array([b,v]))
        contributions.append(weights[name]*np.array([b,v]))
        output.extend(zip([name]*int(te.sum()),ids[te],y[te],*preds))
    averages={k:np.mean([np.mean(l,axis=0) for l in ds.values()],axis=0) for k,ds in families.items()}
    report['families']={k:v[:,0].tolist() for k,v in averages.items()}
    report['weights']=weights
    b,v=np.sum(contributions,axis=0)
    d=v-b
    lo,hi=np.percentile(d[1:],[2.5,97.5])
    report['summary']=dict(base=b[0],candidate=v[0],delta=d[0],interval=[lo,hi],
        decision=verdict(d[0],lo,hi,drop,eligible,c['margin']),guard=drop)
    out.mkdir(parents=True,exist_ok=False)
    if single:
        report.pop('base')
        report['summary']=dict(candidate=v[0],decision='单模型评分')
        for item in report['tasks'].values():
            for field in ('base','base_score','guard','interval','delta'):item.pop(field)
            item['hashes']=item['hashes'][1:]
        report['families']={k:l[1:] for k,l in report['families'].items()}
    from report import render
    render(report,out,single)
    with (out/'regions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['task','region','role','n','diagnostic','value'])
        writer.writerows(regional)
    (out/'protocol.json').write_bytes(config.read_bytes())
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['task','id','label']+([] if single else ['base'])+['candidate'])
        writer.writerows((row[:3]+row[4:] for row in output) if single else output)
    print(json.dumps(report['summary'],ensure_ascii=False))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('candidate','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--suite',type=Path,default=Path(__file__).resolve().parent/'data/suite.json')
    p.add_argument('--base',type=Path)
    p.add_argument('--track',choices=['linear','forest','application'],default='linear')
    a=p.parse_args()
    warnings.simplefilter('error',ConvergenceWarning)
    with threadpool_limits(limits=1):
        run(a.suite,a.base,a.candidate,a.track,a.out)
