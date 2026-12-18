"""Fixed probes on one aligned embedding dataset."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from protocol import check, digest

SEED = 42

def submission(folder,expected):
    meta=json.loads((folder/'entry.json').read_text(encoding='utf-8-sig'))
    for key in ['name','version','source','grid','encoding']:
        check(isinstance(meta.get(key),str) and meta[key].strip(),'missing field: '+key)
    check(meta.get('year')==2021,'expected a 2021 embedding product')
    check('track' not in meta,'remove obsolete track field; only embedding datasets are accepted')
    path=folder/'vectors.npz'
    with np.load(path,allow_pickle=False) as f:
        ids,x=f['id'],f['X']
    check(ids.ndim==1 and ids.dtype.kind=='U','id must be a Unicode vector')
    check(x.ndim==2 and x.shape[1]>0 and x.dtype.kind in 'iuf','expected numeric X[N,D]')
    index={key:i for i,key in enumerate(ids.tolist())}
    check(len(index)==len(ids)==len(x)==len(expected) and index.keys()==expected,'missing, extra or duplicate IDs')
    valid=np.isfinite(x).all(axis=1)&np.any(x!=0,axis=1)
    if not valid.all():
        raise ValueError(f'{folder}: {int((~valid).sum())} invalid rows. Full coverage required. First: {ids[~valid][0]}')
    return meta,index,x,digest(path)

def infer(entry,m,kind):
    ids,tr,te,groups,y=m
    _,index,matrix,_=entry
    x=matrix[[index[k] for k in ids]].astype(float)
    finite=np.isfinite(x).all(axis=1)
    zero=finite & ~np.any(x!=0,axis=1)
    valid=finite & ~zero
    train=tr & valid
    test=te & valid
    check(set(y[train])==set(y),'missing training classes')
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
