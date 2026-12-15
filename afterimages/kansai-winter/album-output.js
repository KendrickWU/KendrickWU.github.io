import {pressCSS} from './printing.js'
import {position} from './prick.js'
import {stacking} from './hinge.js'
const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const num=i=>String(i).padStart(2,'0')
const span=(items,i)=>i===0?'cover':i<=items?'leaf-'+num(i):'sources'
const nav=(total,i)=>'<nav><a href="#'+span(total,i?i-1:total+1)+'">'+(i?'前一页':'出处')+'</a>'+(i?'<a href="#cover">封面</a>':'')+(i<=total?'<a href="#'+span(total,i+1)+'">'+(i===total?'出处':'往后翻')+'</a>':'')+'</nav>'
const horizon='<svg class="path" viewBox="0 0 720 202" aria-hidden="true"><circle cx="182" cy="63" r="25"/><path d="M0 136h106l60-6 53-17 17 1 18-8 19-3 7-3 16-1 12-4 29-2 14-9 25 6 20 2 63 15 19 2 35 11 43 16h164M17 151h186m49-10h83m88 6h49m81 12h80m-238 4h97m-361 12h140m130 6h55m-58-58"/></svg>'
function cover(count,blank,star){
  const pin=star?'<i class="needle" style="'+position(star)+'" title="热川银河里，留下一个小孔。"></i>':''
  return '<article class="jacket" id="cover"><div class="linen"><h1>窗外是冬天</h1><p>关西冬日手帖</p>'+horizon+'<div class="number"><span>H. W.</span><span>I</span></div>'+pin+'</div><small>'+
  (count?count+' 张取景':'')+(blank?(count?'　/　':'')+'旭川，留白一页':'')+(star?((count||blank)?'　/　':'')+'一处七月的针孔':'')+'</small>'+nav(count+(blank?1:0),0)+'</article>'
}
function credit(items,star,blank){
 return '<article class="colophon" id="sources"><h2>装订记</h2><p>底片出自交互手帖《窗外是冬天》。摄影来源或三维场景注明在每一页，读者留下的手记随页装订。纪伊海岸、车厢、站台、十三房间及雨后站舍是想象的模型和光景；部分远景使用 AI 生成素材，不是旅行实录。</p>'+
 '<p>摄影及原作：吴洪帆，<a rel="noreferrer" href="https://kendrickwu.github.io/writing/travel/izu-atagawa-summer/">伊豆热川与热海</a>、<a rel="noreferrer" href="https://kendrickwu.github.io/writing/photography/hokkaido-winter-memory/">北海道冬行</a>。原作权利保留。'+
 (star?'封面小孔的位置，是从一张七月的银河照片中选出的。':'')+
 (blank?'在旭川的穹顶下，那一刻没有按快门。':'')+'</p>'+
 (items.some(i=>i.page==='kamo')?'<p>鸭川沿岸摄影：Yiannis Theologos Michellis，CC0。城市资料：京都市<a href="https://api.plateauview.mlit.go.jp/datacatalog/plateau-datasets" rel="noreferrer">「3D 都市モデル（Project PLATEAU）京都市 2025」</a>，<a rel="noreferrer" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。截取、重投影、简化并改制纸景、人物与灯光。非京都市出品。</p>':'')+
 (items.some(i=>i.page==='nara'||i.page==='juso')?'<p>建筑、站口与远景摄影资料：Saigen Jiro、mtr_D406、NatsuTV、Sakai Yayoi，CC0。木材、织物等材质：Poly Haven，CC0。</p>':'')+
 nav(items.length+(blank?1:0),items.length+(blank?1:0)+1)+'</article>'
}
export async function compose(items,blank,star,toURL){
 const photos=stacking(items)
 const total=photos.length+(blank?1:0)
 const body=[`<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"><title>窗外是冬天 · 我的这一卷</title><style>${pressCSS}</style></head><body>`,
 cover(photos.length,blank,star)]
 for(const [i,item] of photos.entries()){
   const src=await toURL(item.blob)
   if(!/^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(src))throw Error('The album received an unsupported image.')
   body.push('<article class="photo" id="'+span(total,i+1)+'"><header><span>窗外是冬天</span><span>'+(item.chosen?'扉页　·　':'')+'底片 '+safe(num(item.num))+'</span></header><figure><img loading="eager" alt="'+safe(item.caption)+'" src="'+src+'"></figure><h2>'+safe(item.caption)+'</h2>'+
    (item.note?'<p>'+safe(String(item.note).slice(0,64))+'</p>':'')+
    '<footer><span>'+safe(item.credit)+'</span><span>'+num(i+1)+'</span></footer>'+nav(total,i+1)+'</article>')
 }
 if(blank)body.push('<article class="negative" id="'+span(total,total)+'"><small>旭川　／　未曝光</small><div class="blind"></div><h2>这张没有拍。</h2><footer><span>风把雪吹进了穹顶。</span><span>'+num(total)+'</span></footer>'+nav(total,total)+'</article>')
 body.push(credit(photos,star,blank),'</body></html>')
 return body
}
