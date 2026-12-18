"""Render a local atlas from categorical source grids. Optional Pillow."""
import base64,csv,json,io,os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

rows=list(csv.DictReader(open('data/regions.csv',encoding='utf-8-sig')))
order=['train','val','test']
rows.sort(key=lambda r:order.index(r['split']))
pal=['#216b58','#95bc73','#e9c665','#ce6551','#417fbb','#d6dce3']
titles=['树木','灌草','耕地','建成区','永久水体','未计分']
names=['训练','验证','测试']
inks=['#146557','#925e13','#204f94']
land=np.full(256,5,np.uint8)
land[[10,20,30,40,50,80]]=[0,1,1,2,3,4]
def font(s,b=False):
    path=os.environ.get('RSBENCH_FONT','C:/Windows/Fonts/msyhbd.ttc' if b else 'C:/Windows/Fonts/msyh.ttc')
    return ImageFont.truetype(path,s)
im=Image.new('RGB',(1440,1658),'#f5f8fa')
draw=ImageDraw.Draw(im)
def tx(x,y,text,size,ink='#163549',bold=False):draw.text((x,y),text,font=font(size,bold),fill=ink)
tx(34,20,'固定评测区域   /   42 个样本窗口',38,bold=True)
tx(35,83,'RSBench 5.0     ·     2021 年     ·     每窗 896 × 896 像元     ·     北向上',22)
for i,label in enumerate(titles):
    x=660+i*126
    draw.rectangle((x,56,x+20,76),fill=pal[i]);tx(x+27,50,label,20)
for i,r in enumerate(rows):
    with np.load('source/tiles/'+r['id']+'_wc.npz') as d:z=d['z']
    tile=Image.fromarray(land[z[64:-64,64:-64]])
    tile.putpalette([int(c[j:j+2],16) for c in pal for j in (1,3,5)])
    buf=io.BytesIO()
    tile.resize((512,512),Image.Resampling.NEAREST).save(buf,format='PNG',optimize=True)
    r['png']=base64.b64encode(buf.getvalue()).decode()
    x=34+i%7*198;y=142+i//7*241
    k=order.index(r['split'])
    draw.rounded_rectangle((x,y,x+180,y+37),4,fill=inks[k])
    tx(x+8,y+4,names[k],19,'white',True)
    tx(x+61,y+4,r['cn'],19,'white',True)
    im.paste(tile.convert('RGB').resize((181,181),Image.Resampling.BOX),(x,y+38))
tx(35,1590,'图示为完整参考窗口的地类分布，实际评分只取冻结样本。窗口等像素显示，地面宽度随纬度变化。',21)
tx(35,1625,'ESA WorldCover 2021 v200   /   CC BY 4.0   /   Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.',16)
im.save('docs/regions.png')
html="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RSBench 5.0 · 区域图册</title>
<style>body{background:#eff3f5;color:#15354b;font:16px/1.65 'Microsoft YaHei',sans-serif;max-width:1100px;margin:auto;padding:24px}h1{font-size:29px}small{color:#00685e}select,button{border:1px solid #aabaC4;border-radius:4px;padding:9px;background:white;color:#15354b;font:inherit;margin:3px;cursor:pointer}main{display:grid;grid-template-columns:1fr 1fr;gap:26px;background:white;padding:20px;margin:20px 0}img{width:100%;image-rendering:pixelated}h2{margin:0}b{color:#00685e}i{display:inline-block;height:13px;margin-right:8px}li{list-style:none;margin:6px 0}p{overflow-wrap:anywhere}button.active{color:white;background:#18534d}a{color:#146557}@media(max-width:750px){main{grid-template-columns:1fr}}</style>
<small>RSBENCH 5.0　/　固定评测区域</small><h1>42 个窗口的地物组成与取样数量</h1>
<select id="split" aria-label="划分"><option value="">所有集合</option><option value="train">训练</option><option value="val">验证</option><option value="test">测试</option></select>
<select id="type" aria-label="场景"><option value="">所有场景</option><option value="urban">城市周边</option><option value="land">地貌与城乡</option></select>
<span id="stat"></span><main><div><img id="map" alt="地物分类缩略图"><small>北向上 · EPSG:4326 · 参考窗口缩略图</small></div><div id="info"></div></main><div id="list"></div>
<p>色条按评测窗口的像元数计算，包含未计分类别。分类和检索按类别抽样，分割只取小窗口，三者的样本比例会与图中不同。经纬度显示至小数点后六位。<a href="../data/regions.geojson">完整边界</a> · <a href="../data/points.csv">取样坐标</a></p>
<small>© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium · CC BY 4.0</small>
<script>
const [rows,pal,titles]=PAYLOAD;
const $=id=>document.getElementById(id),labels={train:'训练',test:'测试',val:'验证',urban:'城市周边',land:'地貌与城乡'};
function update(key){
 const a=rows.filter(r=>(!$('split').value||r.split===$('split').value)&&(!$('type').value||r.stratum===$('type').value));
 const r=a.find(v=>v.id===key)||a[0];
 $('stat').textContent='　'+a.length+' 区 · '+a.reduce((s,t)=>s+(+t.cover)+(+t.mask)+(+t.search),0).toLocaleString()+' 条记录';
 $('map').src='data:image/png;base64,'+r.png;
 let bar=['tree','low','crop','built','water','excluded'].map((k,i)=>{let pct=+r[k+'_pct'];return '<li><i style="background:'+pal[i]+';width:'+pct*.56+'%"></i>'+titles[i]+'　'+pct.toFixed(2)+'%</li>'}).join('');
 $('info').innerHTML='<h2>'+r.cn+' · '+r.id+'</h2><b>'+r.zone+' · '+r.province+' / '+labels[r.split]+' / '+labels[r.stratum]+'</b><p>经度 '+(+r.west).toFixed(6)+' 至 '+(+r.east).toFixed(6)+'<br>纬度 '+(+r.south).toFixed(6)+' 至 '+(+r.north).toFixed(6)+'</p>'+bar+'<p>分类 '+r.cover+'　分割 '+r.mask+'　检索 '+r.search+'</p>';
 $('list').replaceChildren(...a.map(t=>{let b=document.createElement('button');b.textContent=t.cn;b.className=t===r?'active':'';b.onclick=()=>update(t.id);return b}))
}
$('split').onchange=$('type').onchange=()=>update();update('Wuhan')
</script></html>"""
Path('docs/atlas.html').write_bytes(html.replace('PAYLOAD',json.dumps([rows,pal,titles],ensure_ascii=False)).encode('utf8'))
