"""Offline checks for one fixed edition, including malformed submissions."""
from pathlib import Path
import sys,csv,json
from tempfile import TemporaryDirectory
from demo import create
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score import run, threadpool_limits,np,submission
from metrics import measure,verdict

def reject(fn,message):
    try:fn()
    except ValueError as e:
        assert message in str(e),e
        return
    raise AssertionError('accepted invalid submission')

cfg=Path('data/suite.json')
with TemporaryDirectory() as tmp,threadpool_limits(limits=1):
    d=Path(tmp)
    create(d/'vec')
    a,b=d/'vec/constant',d/'vec/location'
    single=run(cfg,None,b,d/'single')
    with np.load(b/'vectors.npz') as vectors:
        x,ids=vectors['X'],vectors['id']
    expected=set(ids)
    np.savez_compressed(a/'vectors.npz',id=ids[::-1],X=x[::-1])
    same=run(cfg,a,b,d/'same')
    assert same['summary']['interval']==[0.,0.]
    assert single['summary']['candidate']==same['summary']['candidate']
    for z,y,error in [(ids[:-1],x[:-1],'missing'),(np.repeat(ids[0],len(ids)),x,'duplicate'),(ids,x*0,'invalid'),(ids,x*np.nan,'invalid')]:
        np.savez(a/'vectors.npz',id=z,X=y)
        reject(lambda:submission(a,expected),error)
    card=json.loads((b/'entry.json').read_text())
    card['year']=2020
    (b/'entry.json').write_text(json.dumps(card))
    reject(lambda:submission(b,expected),'2021')
    m=(None,None,np.ones(4,bool),np.arange(4),np.array([0,1,0,1]))
    for kind in ['classification','segmentation','retrieval']:
        for pred,target in [(m[-1],100),(1-m[-1],0)]:
            assert measure(m,pred,dict(kind=kind),np.ones((1,4)))[0][0]==target
    assert verdict(2,1,3,True,True,1)=='局部退化需复核'
    print('PASS')
