from protocol import *
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
SEED=42
def infer(path,m,kind,track):
    ids,tr,te,g,y=m
    if track=='application':
        r=rows(path)
        p=match(ids[te],column(r,'id'),column(r,'pred').astype(float))
    else:
        with np.load(path,allow_pickle=False) as d:
            x=match(ids,d['id'].astype(str),d['X']).astype(float)
        check(x.ndim==2 and x.shape[1]>0 and np.isfinite(x).all(),'invalid features')
        u,v=x[tr],x[te]
        if kind=='retrieval':
            def unit(a):
                n=np.linalg.norm(a,axis=1,keepdims=True)
                check(n.min()>0,'zero vector')
                return a/n
            u,v=unit(u),unit(v)
            p=y[tr][np.concatenate([(q@u.T).argmax(1) for q in np.array_split(v,1+len(v)//256)])]
        else:
            reg=kind=='regression'
            if track=='linear':
                scale=StandardScaler().fit(u)
                u,v=scale.transform(u),scale.transform(v)
                model=Ridge(alpha=1) if reg else LogisticRegression(C=1,class_weight='balanced',max_iter=3000)
            else:
                opts=dict(n_estimators=300,max_features='sqrt',random_state=SEED,n_jobs=1)
                model=RandomForestRegressor(**opts) if reg else RandomForestClassifier(class_weight='balanced',**opts)
            p=model.fit(u,y[tr]).predict(v)
    check(np.isfinite(p).all(),'invalid predictions')
    if kind!='regression':
        check(np.isin(p,y).all(),'invalid prediction class')
        p=p.astype(int)
    return p

