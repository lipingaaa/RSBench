"""Offline build from the 42 frozen windows."""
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
def inputs(p):return list(csv.DictReader(open('source/'+p+'.csv',encoding='utf-8-sig')))
tasks={'cover':'classification','mask':'segmentation','search':'retrieval'}
allrows=defaultdict(list)
sources=[]
def one(r,k):
    region=r['name']
    p=Path('source/tiles')/(region+'_'+k+'.npz')
    with np.load(p) as d:
        z=d['z']
        a,b,x,dd,e,y=d['transform']
        assert a>0 and e<0 and b==dd==0 and np.isfinite(z).all()
        sources.append([region,'pending',k,str(d['url']),int(d['start']),int(d['end']),str(d['sha256']),sha(p),x,y,a,e,z.shape[1],z.shape[0]])
    rng=np.random.default_rng(int(hashlib.sha256(p.name.encode()).hexdigest()[:8],16))
    def add(t,i,j,label,block):
        sid=f'{t}_{region}_{i}_{j}'
        allrows[t].append([sid,'pending',region+'_'+str(block),region,2021,label,round(x+a*(j+.5),9),round(y+e*(i+.5),9),i,j,2021])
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
                valid &= (ri>=INSET)&(ri<1024-INSET)&(rj>=INSET)&(rj<1024-INSET)
                for di in range(-1,2):
                    for dj in range(-1,2):valid &= cls[ri,rj]==cls[ri+di,rj+dj]
                for c in range(5):
                    idx=np.argwhere(valid&(cls[ri,rj]==c))
                    rng.shuffle(idx)
                    for n,(u,v) in enumerate(idx[:6]):
                        add('cover' if n%2==0 else 'search',int(ri[u,v]),int(rj[u,v]),c,bi)
from regions import allocate,INSET
anchors=inputs('anchors')
for r in anchors:one(r,'wc')
split=allocate(anchors,allrows,sources,out)
for s in sources:s[1]=split[s[0]]
for rs in allrows.values():
    for row in rs:row[1]=split[row[3]]
save('sources.csv',['region','split','source','url','range_start','range_end','range_sha256','tile_sha256','west','north','dx','dy','width','height'],sources)
suite=dict(suite='RSBench-5.0',status='locked',margin=1,guard=5,weights=dict(cover=0.4,mask=0.3,search=0.3),tasks=[])
summary=[]
points=[]
header=['id','split','block','region','year','label','lon','lat','row','col','first_year']
for t,kind in tasks.items():
    rows=allrows[t]
    if t=='mask':
        save('mask_ignore.csv',header,[r for r in rows if r[5]==-1])
        rows=[r for r in rows if r[5]!=-1]
    points.extend([[r[0],r[3],r[4],r[6],r[7]] for r in rows])
    save(t+'.csv',header,rows)
    for split in ('train','val','test'):
        group=[r for r in rows if r[1]==split]
        counts=Counter(r[5] for r in group)
        print(t,split,len(group),counts)
        summary.append([t,split,len(group),len(set(r[3] for r in group)),len(set(r[2] for r in group)),*[counts.get(c,'') for c in range(5)]])
    suite['tasks'].append(dict(name=t,kind=kind,scenario='region',dataset='WC2021',manifest=t+'.csv',sha256=sha(out/(t+'.csv'))))
save('points.csv',['id','region','year','lon','lat'],points)
suite['files']={k:sha(out/k) for k in ['points.csv','regions.csv','regions.geojson','selection.json']}
save('summary.csv',['task','split','n','regions','blocks','class0','class1','class2','class3','class4'],summary)
for t in suite['tasks']:
    t['title']=dict(cover='地物分类',mask='语义分割',search='语义检索')[t['name']]
    t['labels']=['树木','灌草','耕地','建成区','永久水体']
p=out/'suite.json'
p.write_bytes(json.dumps(suite,ensure_ascii=False,indent=2).encode())
(out/'suite.sha256').write_text(sha(p),encoding='ascii')
print(sha(p))
