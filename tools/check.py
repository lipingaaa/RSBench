"""Read-only integration checks. Temporary outputs are removed automatically."""
import sys, tempfile, json, csv, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from score import *
config=root/'data/suite.json'
with tempfile.TemporaryDirectory(dir=root) as tmp,threadpool_limits(limits=1):
    work=Path(tmp)
    app=root/'examples/location'
    base=root/'examples/constant'
    perfect=work/'perfect'
    perfect.mkdir()
    for t in json.loads(config.read_text())['tasks']:
        a=rows(config.parent/t['manifest'])
        with (perfect/(t['name']+'.csv')).open('w',newline='') as h:
            w=csv.writer(h)
            w.writerow(['id','pred'])
            w.writerows((r['id'],r['label']) for r in reversed(a) if r['split']=='test')
    perfectscore=run(config,None,perfect,'application',work/'perfectscore')
    assert perfectscore['summary']['candidate']==100
    actual=run(config,base,app,'application',work/'actual')
    assert abs(actual['summary']['candidate']-31.31773489854787)<1e-8
    assert actual['summary']['decision']=='局部退化需复核'
    zero=run(config,app,app,'application',work/'same')
    assert zero['summary']['interval']==[0.,0.]
    for x in [['a','a'],['a','c'],['b']]:
        try:match(['a','b'],x,np.array([1,2]))
        except ValueError:continue
        raise AssertionError('accepted invalid IDs')
    assert verdict(1,.1,2,False,True,1)=='提升'
    assert verdict(1,0,2,False,True,1)=='证据不足'
    assert verdict(-1,-2,-.1,False,True,1)=='退步'
    assert verdict(2,1,3,True,True,1)=='局部退化需复核'
    print('PASS')
