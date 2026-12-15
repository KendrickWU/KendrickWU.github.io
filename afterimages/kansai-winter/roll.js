import { $, $$, parts, two, asset, button, label, download, picture, blobFrom, storage } from './catalog.js'
import { saveNegative } from './archive.js'
import { bindVolume } from './bind.js'
import { marked } from './prick.js'
import { compose } from './album-output.js'

function dataURL(blob){
 return new Promise((ok,bad)=>{
  const r=new FileReader()
  r.onload=()=>ok(r.result);r.onerror=()=>bad(r.error)
  r.readAsDataURL(blob)
 })
}
function splitLines(g,string,width){
 const lines=[];let text=''
 for(const c of String(string)){
  if(c==='\n'){lines.push(text);text='';continue}
  if(text&&g.measureText(text+c).width>width){lines.push(text);text=c}
  else text+=c
 }
 if(text)lines.push(text)
 return lines
}
async function printCard(item){
 const photo=await picture(item.uri)
 const w=item.w>=item.h?2200:1580,left=103,right=w-left
 const imgW=w-left*2,imgH=Math.min(2280,imgW*item.h/item.w)
 const actualW=Math.min(imgW,imgH*item.w/item.h)
 const card=document.createElement('canvas');card.width=w;card.height=Math.round(93+imgH+407)
 const q=card.getContext('2d',{alpha:false})
 q.fillStyle='#f0ede3';q.fillRect(0,0,w,card.height)
 q.imageSmoothingEnabled=true;q.imageSmoothingQuality='high'
 q.drawImage(photo,(w-actualW)*.5,93,actualW,imgH)
 const y=93+imgH
 q.textBaseline='middle';q.fillStyle='#27343a'
 await document.fonts.ready
 const han='"Winter Han","Songti SC","Noto Serif CJK SC","SimSun",serif'
 q.font='52px '+han
 q.fillText(item.caption,left,y+95,imgW-243)
 q.textAlign='right';q.font='italic 52px "Letter",Georgia';q.fillText('No. '+two(item.num),right,y+96)
 q.textAlign='left';q.font='33px '+han;q.fillStyle='#556161'
 const note=splitLines(q,(item.note||'').replace(/\s*\n+\s*/g,'　'),imgW)
 for(const [i,s] of note.slice(0,2).entries())q.fillText(s,left,y+180+i*53,imgW)
 q.strokeStyle='#9c998a';q.lineWidth=1.3;q.beginPath();q.moveTo(left,y+294);q.lineTo(right,y+294);q.stroke()
 q.fillStyle='#425456';q.font='25px '+han
 q.fillText('关西冬日手帖　／　窗外是冬天',left,y+340)
 q.textAlign='right';q.fillText(item.credit,right,y+340,Math.max(500,imgW-463))
 const out=await blobFrom(card,.972)
 download(out,'kansai-print-'+two(item.num)+'.jpg')
 card.width=card.height=0
}
async function printBook(items,missing,star){
 const markup=await compose(items,missing,star,dataURL)
 download(new Blob(markup,{type:'text/html;charset=utf-8'}),'kansai-winter-notebook.html')
}
export function mountRoll(ctx){
 const {main,book,signal}=ctx
 ctx.reader.dataset.tonal='ink'
 const back=()=>ctx.go('window')
 main.innerHTML='<section class="album reader-pad" aria-labelledby="album-title"><header class="album-head"><div><p class="issue">关西冬日手帖　／　终页</p><h1 id="album-title" tabindex="-1">留给这一卷</h1></div><div class="buttons"><button id="open-bound">翻开图册</button><a class="minor" href="#window">回车窗取景</a><button class="rule" id="bind" title="包含本机的取景和手记">下载图册'+label('download')+'</button></div></header><div class="roll-caption" role="status">正在取出底片。</div><div id="strips"></div><footer class="ledger"><p>取景和手记只存在这台设备的浏览器里。清除网站数据、退出无痕窗口或设备存储不足时，底片可能丢失。请及时下载。</p><a href="#window">从头再坐一次'+label('next','arrow')+'</a></footer></section>'
 const stack=$('#strips'),bind=$('#bind')
 const blank=()=>ctx.journey.snow??(storage('missedSnow')==='yes')
 const star=()=>marked(ctx.journey,storage)
 const volume=bindVolume(ctx,{shelf:$('.album',main),blank,edit,save})
 function draw(){
  if(signal.aborted)return
  stack.replaceChildren()
  const left=book.limit-book.photos.length
  const count=book.photos.length
  bind.hidden=!count&&!blank()&&!star()
  $('.roll-caption',main).textContent=count?count+' 张取景　／　'+(left?'还可放 '+left+' 张。':'这一卷满了。请先下载，再腾出空位。')+(blank()?'　另有一张留白。':''):''
  if(!count&&!blank()){
   if(star())$('.roll-caption',main).textContent='七月的针孔留在了封面上。这卷还没取景。'
   stack.innerHTML='<div class="empty-roll"><a class="blank-print" href="#window" aria-label="回到车窗"><img src="./images/local.webp" alt="纪伊的会车场景，一张取景示例"><span>取景示例　·　场景合成</span></a><div><h2>第一张，想拍什么？</h2><p>车上的灯比岸边早亮了一会儿。<br>等两班车错身时，试试看。</p><a class="rule" href="#window">坐到窗边'+label('next','arrow')+'</a></div></div>'
   return
  }
  const sequence=book.photos.slice().sort((a,b)=>Number(!!b.chosen)-Number(!!a.chosen))
  for(const item of sequence){
   const b=parts('button',{type:'button',class:'proof-sheet','aria-label':'第 '+two(item.num)+' 张，'+item.caption+'。看大图，写一句。'})
   const picture=parts('img',{src:item.uri,alt:item.caption,loading:'lazy',decoding:'async'})
   const image=parts('span',{class:'proof-window'},[picture])
   const line=parts('span',{class:'proof-line'},[parts('small',{text:two(item.num)}),parts('span',{text:item.caption}),parts('em',{text:item.chosen?'扉页':item.local?'':'暂存'})])
   b.append(image,line)
   if(item.note)b.append(parts('span',{class:'proof-note',text:item.note}))
   b.addEventListener('click',()=>edit(item,b))
   stack.append(b)
  }
  if(blank()){
   const b=parts('a',{href:'#snow',class:'proof-sheet snow-blank','aria-label':'旭川，回到没有拍的那一刻'})
   b.innerHTML='<span class="proof-window"><span>那天没有拍照。</span></span><span class="proof-line"><small>空</small><span>旭川的雪</span></span>'
   stack.append(b)
  }
 }
 async function edit(item,source){
  const html='<div class="negative-page"><div class="view-shot"><img alt=""></div><div class="annotate"><small>底片　'+two(item.num)+'</small><h2></h2><p class="fine credit"></p><label for="one-line">在背面写一句</label><textarea id="one-line" rows="3" maxlength="64" placeholder="你还记得什么？"></textarea><div class="annotation-buttons"><button id="write" class="rule">收好</button><button id="pin"></button></div><div class="edition-actions"><button id="print-from-here">下载原图</button><button id="card-from-here">印成明信片</button><button id="forget">移除</button></div><div id="confirm" hidden><p class="fine">从这台设备的底片里移除这一张？</p><button id="yes-remove">确认移除</button><button id="not-yet">保留</button></div></div></div>'
  ctx.leaf(html,'negative-leaf',el=>{
   const photo=$('.view-shot img',el);photo.src=item.uri;photo.alt=item.caption
   $('h2',el).textContent=item.caption
   $('.credit',el).textContent=item.credit+(item.local?'':'。此张只在本次打开时保留，请下载。')
   const note=$('#one-line',el),toggle=$('#pin',el)
   note.value=item.note||''
   toggle.textContent=item.chosen?'取消扉页':'放在扉页'
   let commit=null
   const update=()=>{if(note.value!==item.note)commit=book.change(item.id,{note:note.value});return commit}
   note.oninput=()=>update()
   $('#write',el).onclick=async()=>{await update();ctx.close()}
   $('#print-from-here',el).onclick=()=>saveNegative(item)
   $('#card-from-here',el).onclick=async ev=>{
    const b=ev.currentTarget;b.disabled=true
    try{await update();await printCard(item)}catch{ctx.toast('暂时没法印明信片，可以先下载原图。')}
    finally{b.disabled=false}
   }
   toggle.onclick=async()=>{
    toggle.disabled=true
    try{
     if(!item.chosen)for(const other of book.photos)if(other.chosen)await book.change(other.id,{chosen:false})
     await book.change(item.id,{chosen:!item.chosen})
     toggle.textContent=item.chosen?'取消扉页':'放在扉页'
    }finally{toggle.disabled=false}
   }
   $('#forget',el).onclick=()=>{$('#confirm',el).hidden=false;$('#not-yet',el).focus({preventScroll:false})}
   $('#not-yet',el).onclick=()=>{$('#confirm',el).hidden=true;$('#forget',el).focus()}
   $('#yes-remove',el).onclick=async()=>{
    try{await book.remove(item.id);ctx.close()}
    catch{$('#confirm p',el).textContent='未能删除，原图已保留。'}
   }
   $('#leaf').addEventListener('close',()=>{
     if(signal.aborted)return
     draw()
     if(volume.active){volume.refresh();source?.focus({preventScroll:true});return}
     const later=$$('.proof-sheet',stack).find(b=>b.getAttribute('aria-label')===source.getAttribute('aria-label'))
     ;(later||$('#album-title'))?.focus({preventScroll:true})
   },{once:true,signal})
  })
 }
 let printing=false
 book.ready.then(()=>{
   if(signal.aborted)return
   draw()
   if(ctx.journey.binderMode!=='shelf')volume.show()
 })
 button($('#open-bound'),volume.show,signal)
 button(bind,()=>save(bind),signal)
 async function save(trigger){
   if(printing)return
   const start=trigger.innerHTML
   printing=true;trigger.disabled=true;trigger.textContent='正在装订'
   try{
    await printBook(book.photos,blank(),star())
    ctx.toast('图册可离线打开，或在打印中另存为 A5。手记也在里面，分享前记得检查。',5800)
   }catch{ctx.toast('这卷没能装订。仍可单独下载原图和明信片。',3600)}
   finally{printing=false;trigger.disabled=false;trigger.innerHTML=start}
 }
 return {openAlbum:volume.show,key(e){if(volume.key(e))return true;if(e.key==='Escape'){back();return true}},suspend(yes){volume.suspend(yes)}}
}
