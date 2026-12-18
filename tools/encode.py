"""Extract frozen embeddings with a local Python adapter. No labels are passed."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

def export(encoder, card, data, out, batch=256):
    if batch<1:raise ValueError('batch must be positive')
    if card['track']!='model':raise ValueError('model entry required')
    out.mkdir(parents=True)
    for file in sorted(data.glob('*_inputs.csv')):
        with file.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        ids=np.array([r['id'] for r in rows])
        xs=[]
        for i in range(0,len(rows),batch):
            part=rows[i:i+batch]
            lon=np.asarray([float(r['lon']) for r in part])
            lat=np.asarray([float(r['lat']) for r in part])
            years=np.asarray([int(r['year']) for r in part])
            x=np.asarray(encoder(lon,lat,years),dtype=np.float32)
            if x.ndim!=2 or len(x)!=len(part) or not x.shape[1] or not np.isfinite(x).all() or not x.any(axis=1).all():
                raise ValueError(f'{file}: invalid vectors starting at {i}')
            xs.append(x)
        np.savez_compressed(out/(file.name[:-11]+'.npz'),id=ids,X=np.vstack(xs))
    (out/'entry.json').write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    from importlib import import_module
    p=argparse.ArgumentParser()
    p.add_argument('module',help='Python module in current directory, exposing encode(lon,lat,year)')
    p.add_argument('entry',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--data',type=Path,default=Path('data'))
    a=p.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    export(import_module(a.module).encode,json.loads(a.entry.read_text(encoding='utf-8-sig')),a.data,a.out,a.batch)
