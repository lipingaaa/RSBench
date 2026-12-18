import numpy as np
def measure(m,p,t,weights):
    ids,tr,te,g,y=m
    kind=t['kind']
    z=y[te]
    _,ix=np.unique(g[te],return_inverse=True)
    n=len(set(ix))
    if kind=='regression':
        err=p-z
        scale=np.mean(abs(y[tr]-np.median(y[tr])))
        stats=np.zeros((n,2))
        np.add.at(stats,ix,np.c_[abs(err),np.ones(len(err))])
        total=weights@stats
        mae=total[:,0]/total[:,1]
        scores=100*scale/(scale+mae)
        detail=dict(MAE=mae[0],RMSE=np.sqrt(np.mean(err**2)),R2=1-err@err/np.sum((z-z.mean())**2),scale=scale)
    else:
        k=int(y.max()+1)
        cm=np.zeros((n,k,k))
        np.add.at(cm,(ix,z,p),1)
        a=(weights@cm.reshape(n,-1)).reshape(-1,k,k)
        h=a.diagonal(axis1=1,axis2=2)
        den=a.sum(1)+a.sum(2)
        f=2*h/np.maximum(den,1e-30)
        iou=h/np.maximum(den-h,1e-30)
        oa=h.sum(1)/a.sum((1,2))
        scores=100*dict(classification=f.mean(1),segmentation=iou.mean(1),change=f[:,1],retrieval=oa)[kind]
        detail=dict(OA=oa[0],F1=f[0].tolist(),IoU=iou[0].tolist(),confusion=a[0].astype(int).tolist())
    return scores,detail

def verdict(d,lo,hi,drop,eligible,margin):
    if not eligible:return '仅探索'
    if d<=-margin and hi<0:return '退步'
    if drop:return '局部退化需复核'
    if d>=margin and lo>0:return '提升'
    return '证据不足'

