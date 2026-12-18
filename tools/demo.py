"""Controls only. No image features or labels."""
from pathlib import Path
import csv,json,argparse
import numpy as np

def create(out):
    out.mkdir(parents=True)
    with open('data/points.csv',encoding='utf-8-sig') as f:points=list(csv.DictReader(f))
    ids=np.array([r['id'] for r in points])
    u,v=np.radians(np.asarray([[r['lon'],r['lat']] for r in points],float)).T
    coords=np.column_stack([np.cos(v)*np.cos(u),np.cos(v)*np.sin(u),np.sin(v)])
    for name,x in [('constant',np.ones((len(ids),1))),('location',coords)]:
        p=out/name
        p.mkdir()
        card=dict(name=name,version='demo',source='DEMO',year=2021,grid='reference points',encoding='float32')
        (p/'entry.json').write_text(json.dumps(card,indent=2),encoding='utf8')
        np.savez_compressed(p/'vectors.npz',id=ids,X=x.astype(np.float32))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    create(ap.parse_args().out)
