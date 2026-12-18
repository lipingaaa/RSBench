"""Coordinate controls on real sample locations. Neither is a trained encoder."""
from pathlib import Path
import argparse,json,sys
import numpy as np
from encode import export

def coordinates(lon,lat,year):
    u,v=np.radians(lon),np.radians(lat)
    return np.column_stack([np.cos(v)*np.cos(u),np.cos(v)*np.sin(u),np.sin(v)])

def create(out,data):
    out.mkdir(parents=True)
    for version,enc in [('constant',lambda x,y,t:np.ones((len(x),1))),('location',coordinates)]:
        export(enc,dict(track='model',name='坐标对照',version=version,source='DEMO',input_id='control-2021',checkpoint=version),data,out/version)
    for version in ['complete','gap']:
        folder=out/version
        folder.mkdir()
        card=dict(track='dataset',name='模拟产品',version=version,source='DEMO',grid='benchmark-points',encoding='float32')
        (folder/'entry.json').write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding='utf8')
        for path in (out/'location').glob('*.npz'):
            with np.load(path) as z:
                ids,x=z['id'],z['X']
                if version=='gap':x[np.char.find(ids,'_Osaka_')>=0]=np.nan
                np.savez_compressed(folder/path.name,id=ids,X=x)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    a=p.parse_args()
    create(a.out,Path('data'))
