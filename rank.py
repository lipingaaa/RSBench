"""Rank one candidate per report within one fixed protocol and track."""
import json, csv, argparse
from pathlib import Path
def rank(paths,out):
    table=[]
    reference=None
    for folder in paths:
        r=json.loads((folder/'report.json').read_text(encoding='utf8'))
        key=(r['config'],r['track'],r['input_id'],r['entries'][0]['source'] if r['track']=='model' else None,r['code'],r['versions'])
        if reference is None:
            reference=key
            header=['排名','参评版本','套件','赛道','综合分',*r['tasks'],'来源']
        if key!=reference:raise ValueError('不同套件、对象、输入约定、代码或运行环境不可混排')
        table.append([r['candidate'],r['suite'],r['track'],r['summary']['candidate'],*[x['new_score'] for x in r['tasks'].values()],str(folder)])
    table.sort(key=lambda x:-x[3])
    with out.open('x',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h)
        w.writerow(header)
        for i,row in enumerate(table):
            if i==0 or table[i-1][3]!=row[3]:place=i+1
            w.writerow([place,*row])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('reports',nargs='+',type=Path)
    a=p.parse_args()
    rank(a.reports,a.out)
