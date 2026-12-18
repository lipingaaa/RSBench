from html import escape
import csv
from pathlib import Path
from protocol import METRICS
def render(r,out,single):
    s=r['summary']
    NAMES={k:d['title'] for k,d in r['tasks'].items()}
    guard=r['guard']
    def table(rows):
        return '<table>'+''.join('<tr>'+''.join('<td>'+escape(str(i))+'</td>' for i in row)+'</tr>' for row in rows)+'</table>'
    def save(name,rows):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as h:csv.writer(h).writerows(rows)
    title='单版本成绩' if single else '版本对比'
    doc="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RSBench 4.0 评分报告</title><style>body{max-width:1040px;margin:36px auto;padding:0 20px 70px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#153448}h1,b{color:#00746d}h2{margin-top:35px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td{padding:8px;border-bottom:1px solid #cedde0}tr:nth-child(even){background:#eff5f5}tr:first-child{color:white;background:#164256}section{overflow:auto}aside{background:#fff1de;padding:12px 18px;color:#733700}p{overflow-wrap:anywhere}tr{break-inside:avoid}</style>"""
    doc+=f"<p>{escape(r["suite"])}　 /　 {'冻结模型' if r['track']=='model' else '向量数据集'}　 /　 {title}</p><h1>{s['candidate']:.2f} 分　{s['decision']}</h1><p>候选　{escape(r['candidate'])}</p>"
    if r['entries'][0]['source']=='DEMO':
        doc+='<aside>流程示例，仅使用常数或坐标特征。该结果不代表真实遥感模型或产品的表现。</aside>'
    if not single:
        doc+=f"<p>基线　{escape(r['base'])}　{s['base']:.2f} 分　　净变化 <b>{s['delta']:+.2f}</b>　　95% 区间 [{s['interval'][0]:+.2f}, {s['interval'][1]:+.2f}]</p>"
    total=[['任务','主指标','测试量','权重','候选分','计入总分']+([] if single else ['基线分','分差','加权分差','差值区间'])]
    classes=[['任务','类别','真值量','预测量','精确率%','召回率%','F1分','IoU分']+([] if single else ['考核指标','类别分差'])]
    alerts=[]
    for (k,d),metric in zip(r['tasks'].items(),[METRICS[d['kind']] for d in r['tasks'].values()]):
        w=r['weights'][k]
        row=[NAMES[k],metric,d['n_test'],f'{w:.2%}',f"{d['new_score']:.4f}",f"{w*d['new_score']:.4f}"]
        if not single:
            row+=[f"{d['base_score']:.4f}",f"{d['delta']:+.4f}",f"{d['delta']*w:+.4f}",'[%+.2f, %+.2f]'%tuple(d['interval'])]
            if d['quality']['test']['valid'] < d['base_quality']['test']['valid']:
                alerts.append(NAMES[k]+'测试有效覆盖下降')
            if d['delta'] < -guard:alerts.append(f"{NAMES[k]}整体 {d['delta']:+.2f} 分")
        total.append(row)
        c=d['candidate']
        labels=d['labels'] or [str(i) for i in range(len(c['F1']))]
        for i,label in enumerate(labels):
            cm=c['confusion']
            n=sum(cm[i])
            est=sum(z[i] for z in cm)
            row=[NAMES[k],label,n,est,f'{100*cm[i][i]/est:.2f}' if est else '无预测',f'{100*cm[i][i]/n:.2f}',f"{100*c['F1'][i]:.2f}",f"{100*c['IoU'][i]:.2f}"]
            if not single:
                key='IoU' if d['kind']=='segmentation' else 'F1'
                delta=100*(c[key][i]-d['base'][key][i])
                row+=[key,f'{delta:+.2f}']
                if delta < -guard:alerts.append(f'{NAMES[k]} / {label} {key} {delta:+.2f} 分')
            classes.append(row)
    if alerts:doc+=f'<aside>以下项目下降超过 {guard} 分或测试覆盖下降<br>'+'<br>'.join(map(escape,alerts))+'</aside>'
    doc+='<h2>任务得分</h2><section>'+table(total)+'</section><p>总分使用未舍入的分数加权。类别诊断与区域诊断不另加分。</p>'
    quality=[['任务','版本','维度','训练有效率','验证有效率','测试有效率','非有限行','零向量行','测试去重比']]
    for k,d in r['tasks'].items():
        for role in (['quality'] if single else ['base_quality','quality']):
            q=d[role]
            quality.append([d['title'],'候选' if role=='quality' else '基线',q['dimension'],
                            *[format(q[s]['coverage'],'.2%') for s in ('train','val','test')],
                            q['nonfinite'],q['zero'],format(q['test_unique_ratio'],'.2%') if q['test_unique_ratio']!=None else '无有效值'])
    save('quality.csv',quality)
    doc+='<h2>向量质量</h2><section>'+table(quality)+'</section><p>测试缺测作为未命中保留。非有限行与零向量行统计全部划分。去重比为有效测试向量中不同向量的比例，仅用于诊断。</p>'
    doc+='<h2>候选模型的类别诊断</h2><section>'+table(classes)+'</section><p>区域明细见 regions.csv。公开产品标签有制图误差，评测区间只反映本次测试地区的权重变化。</p></html>'
    save('scores.csv',total)
    save('classes.csv',classes)
    (out/'index.html').write_text(doc,encoding='utf8')
