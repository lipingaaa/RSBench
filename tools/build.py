"""Offline build from the 65 frozen windows."""
import csv,hashlib,json
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict
out=Path('data')
out.mkdir(exist_ok=True)
def save(p,header,rows):
    with (out/p).open('w',encoding='utf-8',newline='') as h:
        w=csv.writer(h,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(p):return list(csv.DictReader(open('source/'+p+'.csv')))
tasks={'cover':'classification','mask':'segmentation','search':'retrieval','loss':'change','height':'regression'}
allrows=defaultdict(list)
sources=[]
def one(r,k):
    region=r['name']
    p=Path('source/tiles')/(region+'_'+k+'.npz')
    with np.load(p) as d:
        z=d['z']
        a,b,x,dd,e,y=d['transform']
        assert a>0 and e<0 and b==dd==0 and np.isfinite(z).all()
        sources.append([region,r['split'],k,str(d['url']),int(d['start']),int(d['end']),str(d['sha256']),sha(p),x,y,a,e,z.shape[1],z.shape[0]])
    rng=np.random.default_rng(int(hashlib.sha256(p.name.encode()).hexdigest()[:8],16))
    def add(t,i,j,label,block):
        sid=f'{t}_{region}_{i}_{j}'
        allrows[t].append([sid,r['split'],region+'_'+str(block),region,2021,label,round(x+a*(j+.5),9),round(y+e*(i+.5),9),i,j,2020 if t=='loss' else 2021])
    if k=='wc':
        lut=np.full(256,-1)
        lut[[10,20,30,40,50,80]]=[0,1,1,2,3,4]
        cls=lut[z]
        # Non-overlapping subsamples: mask at centre, classification/search outside.
        for ii in range(4):
            for jj in range(4):
                bi=ii*4+jj
                i0,j0=ii*256,jj*256
                for i in range(i0+120,i0+136):
                    for j in range(j0+120,j0+136):
                        add('mask',i,j,int(cls[i,j]),bi)
                ri,rj=np.mgrid[i0+5:i0+251:8,j0+5:j0+251:8]
                valid=(abs(ri-i0-128)>24)|(abs(rj-j0-128)>24)
                for di in range(-1,2):
                    for dj in range(-1,2):valid &= cls[ri,rj]==cls[ri+di,rj+dj]
                for c in range(5):
                    idx=np.argwhere(valid&(cls[ri,rj]==c))
                    rng.shuffle(idx)
                    for n,(u,v) in enumerate(idx[:6]):
                        add('cover' if n%2==0 else 'search',int(ri[u,v]),int(rj[u,v]),c,bi)
    elif k=='loss':
        center=int((float(r['lon'])-x)/a)
        left=max(0,min(center-4096,40000-8192))
        for bi in range(32):
            col=left+bi*256
            patch=z[32:352,col+16:col+240]
            for label,mask in [(1,patch==21),(0,patch==0)]:
                ix=np.flatnonzero(mask)
                for v in rng.choice(ix,min(24,len(ix)),replace=False):
                    i,j=divmod(int(v),224)
                    add('loss',32+i,col+16+j,label,bi)
    else:
        assert z.min()>-500 and z.max()<9000
        for i in range(16,1024,32):
            for j in range(16,1024,32):
                add('height',i,j,round(float(z[i,j]),3),'dem'+str(4*(i//256)+j//256))
for r in inputs('regions')+inputs('rural'):one(r,'wc')
for r in inputs('regions'):one(r,'dem')
for r in inputs('forest'):one(r,'loss')
save('sources.csv',['region','split','source','url','range_start','range_end','range_sha256','tile_sha256','west','north','dx','dy','width','height'],sources)
suite=dict(suite='RSBench-3.0',status='locked',margin=1,guard=5,weights=dict(cover=0.20,mask=0.20,search=0.10,loss=0.30,height=0.20),tasks=[])
summary=[]
header=['id','split','block','region','year','label','lon','lat','row','col','first_year']
for t,kind in tasks.items():
    rows=allrows[t]
    if t=='mask':
        save('mask_ignore.csv',header,[r for r in rows if r[5]==-1])
        rows=[r for r in rows if r[5]!=-1]
    save(t+'.csv',header,rows)
    save(t+'_inputs.csv',header[:5]+header[6:],[r[:5]+r[6:] for r in rows])
    for split in ('train','val','test'):
        group=[r for r in rows if r[1]==split]
        counts=Counter(r[5] for r in group) if t!='height' else {}
        print(t,split,len(group),counts)
        summary.append([t,split,len(group),len(set(r[3] for r in group)),len(set(r[2] for r in group)),*[counts.get(c,'') for c in range(5)]])
    suite['tasks'].append(dict(name=t,kind=kind,scenario='region',dataset={'height':'GLO30','loss':'GFC'}.get(t,'WC2021'),manifest=t+'.csv',sha256=sha(out/(t+'.csv'))))
save('summary.csv',['task','split','n','regions','blocks','class0','class1','class2','class3','class4'],summary)
# Generic protocol compiler supplies label-free inputs and separate answer templates.
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import compile_recipe
from tempfile import TemporaryDirectory
with TemporaryDirectory(dir=out) as tmp:
    for t in suite['tasks']:
        t['manifest']='../'+t['manifest']
        t['title']=dict(cover='地物分类',mask='语义分割',search='语义检索',loss='树冠损失',height='地表高程')[t['name']]
        if t['kind']=='regression':t['unit']='米'
        else:t['labels']=['未记录损失','2021 损失'] if t['name']=='loss' else ['树木','灌草','耕地','建成区','永久水体']
    recipe=Path(tmp)/'recipe.json'
    recipe.write_text(json.dumps(suite),encoding='utf8')
    compiled=Path(tmp)/'bundle'
    compile_recipe(recipe,compiled,True)
    for p in compiled.iterdir():(out/p.name).write_bytes(p.read_bytes())
