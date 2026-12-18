"""Rank one candidate per report within one fixed protocol ."""
import json, csv, argparse
from pathlib import Path
def rank(paths,out):
    table=[]
    reference=None
    for folder in paths:
        r=json.loads((folder/'report.json').read_text(encoding='utf8'))
        key=(r['config'],r['code'],r['versions'])
        if r['suite']!='RSBench-5.0':raise ValueError('仅接受 RSBench 5.0 报告')
        if reference is None:
            reference=key
            header=['排名','参评版本','套件','综合分',*r['tasks'],'来源']
        if key!=reference:raise ValueError('不同套件、代码或运行环境不可混排')
        table.append([r['candidate'],r['suite'],r['summary']['candidate'],*[x['new_score'] for x in r['tasks'].values()],str(folder)])
    table.sort(key=lambda x:-x[2])
    with out.open('x',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h)
        w.writerow(header)
        for i,row in enumerate(table):
            if i==0 or table[i-1][2]!=row[2]:place=i+1
            w.writerow([place,*row])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('reports',nargs='+',type=Path)
    a=p.parse_args()
    rank(a.reports,a.out)
