"""Offline acceptance tests on the bundled reference data."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from demo import create
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from score import run, threadpool_limits, np
from protocol import match
from metrics import measure,verdict
from rank import rank

def rejects(fn,needle):
    try:fn()
    except ValueError as error:
        assert needle in str(error),error
        return
    raise AssertionError('missing validation: '+needle)

config=root/'data/suite.json'
with TemporaryDirectory() as tmp,threadpool_limits(limits=1):
    d=Path(tmp)
    v=d/'vectors'
    create(v,root/'data')
    def score(a,b,name):
        return run(config,v/a if a else None,v/b,d/name)
    model=score('constant','location','model')
    ds=score('complete','gap','dataset')
    single=score(None,'complete','single')
    assert abs(model['summary']['candidate']-single['summary']['candidate'])<1e-9
    assert ds['tasks']['cover']['quality']['test']['valid']==1356
    assert ds['tasks']['mask']['quality']['nonfinite']==4049
    assert ds['summary']['candidate']<ds['summary']['base']
    assert score('location','location','same')['summary']['interval']==[0.,0.]
    rejects(lambda:score('location','complete','mix'),'cannot compare')
    rejects(lambda:rank([d/'model',d/'dataset'],d/'bad.csv'),'不可混排')
    rejects(lambda:match(['a','b'],['a','a'],np.array([1,2])),'duplicate')
    m=(None,None,np.ones(4,bool),np.array([1,2,3,4]),np.array([0,1,0,1]))
    for kind in ('retrieval','classification','segmentation'):
        for p,target in [(m[-1],100),(np.full(4,-1),0)]:
            assert measure(m,p,dict(kind=kind),np.ones((1,4)))[0][0]==target
    assert verdict(2,1,3,True,True,1)=='局部退化需复核'
    print('PASS')
