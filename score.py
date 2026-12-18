"""RSBench 5.0 | Single-model and paired evaluation on frozen public labels."""
from pathlib import Path
import csv, json, argparse, hashlib, sys, warnings
import numpy as np
import sklearn, scipy
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from protocol import *
from probes import infer,SEED,submission
from metrics import measure,verdict
B=2000

def run(config,base,new,out):
    single=base is None
    if single:base=new
    def display(m):return m['name']+' / '+m['version']
    check(digest(config)=='3af13dd910515200e3132f22c2d5f1019d0e868cd30a82a380058fef3e1a79e7','not the official RSBench 5.0 protocol')
    check(digest(config)==config.with_suffix('.sha256').read_text().strip(),'suite changed, check version')
    check(not out.exists(),'output already exists, choose a new directory')
    c=json.loads(config.read_text(encoding='utf-8-sig'))
    ts=c['tasks']
    validate(c)
    for name,h in c['files'].items():
        check(digest(config.parent/name)==h,'frozen file changed: '+name)
    expected={r['id'] for r in rows(config.parent/'points.csv')}
    right_data=submission(new,expected)
    left_data=right_data if single else submission(base,expected)
    left,right=left_data[0],right_data[0]
    seen={}
    code=hashlib.sha256(''.join(digest(Path(__file__).with_name(k+'.py')) for k in ('score','protocol','probes','metrics')).encode()).hexdigest()
    report=dict(suite=c['suite'],status=c['status'],config=digest(config),code=code,guard=c["guard"],margin=c["margin"],draws=B,
                versions=[sys.version,np.__version__,scipy.__version__,sklearn.__version__],
                base=display(left),candidate=display(right),tasks={},vector_hashes=[right_data[3]] if single else [left_data[3],right_data[3]],
                entries=[right] if single else [left,right])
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
        eligible &= all(len(set(g[te & (y==k)]))>=10 for k in np.unique(y))
        def draw(region):
            rng=np.random.default_rng(SEED+int(hashlib.sha256(region.encode()).hexdigest()[:8],16))
            return rng.exponential(size=B)
        w=np.vstack([np.ones(n),np.column_stack([draw(byblock[k]) for k in np.unique(g[te])])])
        w[1:]/=w[1:].mean(1,keepdims=True)
        first=infer(left_data,m,kind)
        second=first if single else infer(right_data,m,kind)
        preds=[first[0],second[0]]
        for area in np.unique(regions[te]):
            select=regions[te]==area
            for role,pred in zip(['base','candidate'],preds):
                if role=='base' and single:continue
                zz=y[te][select]
                coverage=float(np.mean(pred[select]>=0))
                acc=float(np.mean(zz==pred[select]))
                regional.append([name,area,role,len(zz),round(coverage*100,5),round(acc*100,5)])
        (b,bd),(v,vd)=[measure(m,p,t,w) for p in preds]
        delta=v-b
        lo,hi=np.percentile(delta[1:],[2.5,97.5])
        local=bool(delta[0]<-c['guard'])
        key='IoU' if kind=='segmentation' else 'F1'
        local |= bool(np.min(np.subtract(vd[key],bd[key]))*100 < -c['guard'])
        drop |= local
        report['tasks'][name]=dict(kind=kind,title=t.get('title',name),unit=t.get('unit',''),labels=t.get('labels'),scenario=t['scenario'],n_test=int(te.sum()),blocks=n,regions=len(set(regions[te])),
            base=bd,candidate=vd,base_quality=first[1],quality=second[1],base_score=b[0],new_score=v[0],
            delta=delta[0],interval=[lo,hi],guard=local)
        contributions.append(weights[name]*np.array([b,v]))
        output.extend(zip([name]*int(te.sum()),ids[te],y[te],*preds))
    report['weights']=weights
    b,v=np.sum(contributions,axis=0)
    d=v-b
    lo,hi=np.percentile(d[1:],[2.5,97.5])
    report['summary']=dict(base=b[0],candidate=v[0],delta=d[0],interval=[lo,hi],
        decision=verdict(d[0],lo,hi,drop,eligible,c['margin']),guard=drop)
    out.mkdir(parents=True,exist_ok=False)
    if single:
        report.pop('base')
        report['summary']=dict(candidate=v[0],decision='单版本评分')
        for item in report['tasks'].values():
            for field in ('base_quality','base','base_score','guard','interval','delta'):item.pop(field)
    from report import render
    render(report,out,single)
    with (out/'regions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['task','region','role','n','coverage_pct','oa_pct'])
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
    suite=Path(__file__).resolve().parent/'data/suite.json'
    p.add_argument('--base',type=Path)
    a=p.parse_args()
    warnings.simplefilter('error',ConvergenceWarning)
    with threadpool_limits(limits=1):
        run(suite,a.base,a.candidate,a.out)
