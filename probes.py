"""Two evaluation objects share the same frozen readouts."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from protocol import check, match

SEED = 42

def submission(folder):
    meta = json.loads((folder/'entry.json').read_text(encoding='utf-8-sig'))
    check(meta.get('track') in ('model','dataset'), 'track must be model or dataset')
    fields = ['name','version','source']
    if meta['track']=='model':
        fields += ['input_id','checkpoint']
    else:
        fields += ['grid','encoding']
    for key in fields:
        check(isinstance(meta.get(key),str) and meta[key].strip(), 'missing metadata: '+key)
    return meta

def infer(path,m,kind,track):
    ids,tr,te,groups,y=m
    with np.load(path,allow_pickle=False) as d:
        check(d['id'].ndim==1 and d['X'].ndim==2 and d['X'].shape[1]>0,'expected id[N], X[N,D]')
        check(d['X'].dtype.kind in 'iuf','numeric embeddings required')
        x=match(ids,d['id'].astype(str),d['X']).astype(float)
    finite=np.isfinite(x).all(axis=1)
    zero=finite & ~np.any(x!=0,axis=1)
    valid=finite & ~zero
    if track=='model':
        check(valid.all(),f'{path}: frozen model must provide every finite, nonzero vector')
    train=tr & valid
    test=te & valid
    check(set(y[train])==set(y),f'{path}: missing training classes after invalid rows removed')
    q=dict(dimension=int(x.shape[1]),total=len(ids),nonfinite=int((~finite).sum()),zero=int(zero.sum()))
    for field,mask in [('train',tr),('val',~(tr|te)),('test',te)]:
        q[field]=dict(n=int(mask.sum()),valid=int(valid[mask].sum()),coverage=float(valid[mask].mean()))
    q['test_unique_ratio']=float(len(np.unique(x[test],axis=0))/test.sum()) if test.any() else None
    pred=np.full(len(ids),-1,dtype=int)
    if test.any():
        u,v=x[train],x[test]
        if kind=='retrieval':
            u=u/np.linalg.norm(u,axis=1,keepdims=True)
            v=v/np.linalg.norm(v,axis=1,keepdims=True)
            pred[test]=np.concatenate([y[train][(batch@u.T).argmax(1)] for batch in np.array_split(v,1+len(v)//256)])
        else:
            scale=StandardScaler().fit(u)
            head=LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=SEED)
            head.fit(scale.transform(u),y[train])
            pred[test]=head.predict(scale.transform(v))
    return pred[te],q
