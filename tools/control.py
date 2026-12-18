"""Reproduce example controls from coordinates without project files."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from score import *
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=False)
for k in ['constant','location']:(out/k).mkdir()
for t in json.loads((root/'data/suite.json').read_text())['tasks']:
    data=rows(root/'data'/(t['name']+'_inputs.csv'))
    lon,lat=np.radians(np.array([[r['lon'],r['lat']] for r in data],float)).T
    x=np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
    for k,u in [('constant',np.ones((len(x),1))),('location',x)]:
        np.savez(out/k/(t['name']+'.npz'),id=column(data,'id'),X=u)
with threadpool_limits(limits=1):
    run(root/'data/suite.json',out/'constant',out/'location','linear',out/'result')
