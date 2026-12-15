import { $, $$, parts, two, pageFor, urlFor, pages, asset, picture, reduced, label } from './catalog.js'
import {Album, saveNegative} from './archive.js'
import {mountTrain} from './train.js'
import {createScore} from './score.js'
import {readFolio} from './folios.js'

const reader=$('#reader'),mast=$('#mast'),windowPage=$('#window'),folio=$('#folio'),mask=$('#curtain')
const pButton=$('#pause'),map=$('#map'),leaf=$('#leaf'),print=$('#print')
const book=new Album(n=>{
 $('#number').textContent=two(n)
 $('#roll').setAttribute('aria-label','底片，已留 '+n+' 张')
 $('#cam-roll span').textContent=two(n)
})
const controller={
 score:createScore(toast),
 book,
 current:null,
 paused:reduced.matches,
 journey:{},
 active:null,
 toast,
 leaf:showLeaf,
 print:makePrint,
 pause:setPaused,
 close:closeAll,
 go(id){
  const next=pageFor(id).id
  closeAll()
  if(next!==controller.current?.id)location.hash=urlFor(next)
 },
}
let latest=0,signal=null,timer=0,toastId=0,lastPrint=null,printLocked=false
function toast(message,time=2300){
 const t=$('#toast')
 clearTimeout(toastId)
 t.textContent=message
 t.classList.add('show')
 toastId=setTimeout(()=>{t.classList.remove('show')},time)
}
const pausedByPage=()=>document.hidden||!!document.querySelector('dialog[open]')
function updateVisibility(){
 controller.active?.suspend?.(pausedByPage())
}
function setPaused(yes){
 controller.paused=!!yes
 const name=yes?'继续画面':'暂停画面'
 pButton.title=name;pButton.setAttribute('aria-label',name)
 pButton.setAttribute('aria-pressed',String(!!yes))
 $('use',pButton).setAttribute('href',yes?'#i-play':'#i-pause')
 controller.active?.pause?.(!!yes)
}
function closeAll(){
 for(const d of document.querySelectorAll('dialog[open]'))d.close()
}
function showLeaf(html,klass='',ready){
 closeAll()
 leaf.className='leaf'+(klass?' '+klass:'')
 $('#inside').innerHTML=html
 leaf.showModal();leaf.scrollTop=0
 updateVisibility();ready?.($('#inside'))
}
function openPreface(){
 const scroll='<p>想去关西住些日子。上午写东西，下午出门，到超市去，再拐到河边。最好能把一条路走熟，熟到第二次经过，认得上次没有亮灯的那扇窗。</p>'
 showLeaf('<small>关西冬日手帖　／　题记</small><h2>两种时差</h2>'+scroll+
  '<p>我常常在冬天怀念夏天，又在夏天怀念冬天。<br>这么说来，出门以前，倒像已经回来过一趟。</p>'+
  '<p class="fine">沿海的这一班车，开在想象里。擦开窗，镜子那一面是七月留在伊豆热川的照片。此后各页会标明哪些是预写，哪些是旧照。</p>'+
  '<details><summary>怎么看、怎么拍</summary><p class="fine">用指尖或鼠标在车窗上划几笔，也可以直接选「擦开车窗」。选「取景」后拖动画面，试试不同焦距。按「重播会车」可以重新看列车驶来，不会改动焦距或清空底片。「会车」会停在两车相遇的一刻。轻触画面或按 H，藏起取景框，再碰一下还原。</p>'+
  '<p class="fine">键盘：C 打开取景器，方向键移开视线，R 重播会车，空格拍照或暂停。M 看目录，Esc 收起当前画面。已拍的底片只保存在这个浏览器，请另行下载留存。</p></details>'+
  '<details><summary>潮汐手帖 · 听音乐</summary><p class="fine">手帖里有十段为各页写的小曲。按右上方的音符或 V 开关音乐。翻页时，下一段会从上一段的尾音里进来。重新打开手帖时，仍然从安静开始。</p></details>'+
  '<details><summary>怎么装订</summary><p class="fine">从目录进「留给这一卷」，拖动书页，或用左右键翻。先到「底片架」挑一张放在扉页，再把话写在相片背面。热川那一晚选的星星会在布面上留一个小孔。下载图册是单个离线网页，打印时可以选 A5。</p></details>'+
 '<details><summary>影像出处</summary>'+sourceNotes()+'</details>')
}
function sourceNotes(){
 return '<p class="fine">卷首和见老津站是以纪伊半岛海岸为灵感的虚构场景。车厢、咖啡、书、沿线设施与会车为原创三维模型，采用 Blender 光照烘焙和实时透视。远海村落为 AI 生成的想象远景，不是行车录像、实际车次或实测复原。</p>'+
 '<p class="fine">七月站台、红桥、片濑川与夜色：吴洪帆，<a href="https://kendrickwu.github.io/writing/travel/izu-atagawa-summer/" target="_blank" rel="noopener noreferrer">《第二次来热川，我才走进这个小镇》</a>。旭川记忆见 <a href="https://kendrickwu.github.io/writing/photography/hokkaido-winter-memory/" target="_blank" rel="noopener noreferrer">《在最热的时候总会回忆起冬天》</a>。网页中的预写及过场文字为本次创作，并非原文引语。</p>'+
 '<p class="fine">鸭川的两张夜景由 Yiannis Theologos Michellis 摄于 2017 年 4 月 9 日，CC0。京都折页是另作的三维纸景，改编自京都市 PLATEAU 2025，CC BY 4.0。</p>'+
 '<p class="fine">吴洪帆的摄影与原文保留作者权利。<a href="./credits.html" target="_blank" rel="noopener noreferrer">逐页影像、参考与许可</a> · <a href="./fonts/OFL.txt" target="_blank" rel="noopener noreferrer">字体</a></p>'
}
async function makePrint(canvas,details){
 if(printLocked)return
 printLocked=true
 const id=controller.current?.id
 const blink=$('.blink',windowPage)
 if(id==='window'&&!reduced.matches){
  blink.classList.remove('closed');void blink.offsetWidth;blink.classList.add('closed')
 }
 try{
  const item=await book.capture(canvas,{page:id,caption:details.caption,credit:details.credit,real:!!details.real,rail:Number.isFinite(details.rail)?details.rail:null})
  if(controller.current?.id!==id){
   if(item.full)URL.revokeObjectURL(item.uri)
   return
  }
  lastPrint=item
  const target=$('#negative')
  target.src=item.uri;target.alt=item.caption
  $('#print-title').textContent='第 '+two(item.num)+' 张　'+item.caption
  $('#negative-caption').textContent=item.full?'这卷已满。请先下载，本张未放进底片。':!item.local?'仅在这次打开时可见，请下载。':item.credit
  $('#save').onclick=()=>saveNegative(item)
  $('#reverse').hidden=id!=='window'||!Number.isFinite(item.rail)||item.rail<0||item.rail>=9.6||item.full
  print.showModal();updateVisibility()
 }catch(error){
  console.error('Print failed',error)
  toast('这一张没能保存。请收起取景器，再试一次。',3500)
 }finally{printLocked=false}
}
let swapToken=0
async function example(page){
 const token=++swapToken
 if(!map.open)return
 const el=$('#map-print'),msg=$('#map-note')
 msg.textContent=page.note
 if(!matchMedia('(min-width:801px) and (min-height:541px)').matches)return
 try{
  await picture(asset(page.cover))
  if(token!==swapToken||!map.open)return
  el.src=asset(page.cover);el.alt=page.name
  if(!reduced.matches)el.animate([{opacity:.61,transform:'scale(1.027)'},{opacity:1,transform:'none'}],{duration:477,easing:'ease-out'})
 }catch{
  if(token===swapToken)el.src=asset('local.webp')
 }
}
function openMap(){
 if(map.open)return
 const ol=$('#chapters');ol.replaceChildren()
 for(const page of pages){
  const a=parts('a',{href:urlFor(page.id)},[
   parts('small',{text:page.num}),parts('span',{text:page.name}),parts('em',{text:page.place})
  ])
  if(page.id===controller.current?.id)a.setAttribute('aria-current','page')
  a.addEventListener('pointerenter',()=>example(page))
  a.addEventListener('focus',()=>example(page))
  ol.append(parts('li',{},[a]))
 }
 map.showModal();map.scrollTop=0
 example(controller.current||pages[0]);updateVisibility()
}
document.addEventListener('visibilitychange',updateVisibility)
for(const d of $$('dialog')){
 for(const dismiss of $$('[data-dismiss]',d))dismiss.addEventListener('click',()=>d.close())
 d.addEventListener('click',ev=>{
  if(ev.target.closest('a[href^="#"]')){if(d===map&&ev.target.closest('a[href="#album"]')){
    controller.journey.binderMode='desk'
    if(controller.current?.id==='album')controller.active?.openAlbum?.()
  }
  d.close();return}
  if(ev.target!==d)return
  const r=d.getBoundingClientRect()
  if(ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom)d.close()
 })
 d.addEventListener('close',()=>{
  if(d===print&&!d.open){
    $('#negative').removeAttribute('src')
    if(lastPrint?.full)URL.revokeObjectURL(lastPrint.uri)
    lastPrint=null
  }
  if(d===leaf&&!d.open)$('#inside').replaceChildren()
  updateVisibility()
 })
}
pButton.addEventListener('click',()=>setPaused(!controller.paused))
$('#imprint').addEventListener('click',openPreface)
$('#roll').addEventListener('click',()=>{controller.journey.binderMode='shelf'})
$('a[href="#album"]',print)?.addEventListener('click',()=>{controller.journey.binderMode='shelf'})
$('#index').setAttribute('aria-label','目录')
$('#index').addEventListener('click',openMap)
$('#map-about').addEventListener('click',openPreface)
document.addEventListener('keydown',ev=>{
 if(ev.defaultPrevented||ev.ctrlKey||ev.metaKey||ev.altKey||ev.isComposing||document.querySelector('dialog[open]'))return
 if(ev.target.closest('textarea,input,select,[contenteditable]')&&ev.key!=='Escape')return
 if(ev.key===' '&&ev.target.closest('a,button'))return
 if(ev.key.toLowerCase()==='m'){ev.preventDefault();openMap();return}
 if(controller.active?.key?.(ev)){ev.preventDefault();return}
 if((ev.key.toLowerCase()==='p'||ev.key===' ')&&!pButton.hidden){
   setPaused(!controller.paused);ev.preventDefault()
 }
})
reduced.addEventListener?.('change',()=>{if(reduced.matches)setPaused(true)})
async function route(){
 const key=++latest,next=pageFor(location.hash.slice(1).toLowerCase())
 if(controller.current?.id===next.id){mask.classList.remove('turned');return}
 closeAll()
 const first=!controller.current
 if(!first&&!reduced.matches){
  mask.classList.add('turned')
  await new Promise(r=>setTimeout(r,280))
  if(key!==latest)return
 }
 signal?.abort();signal=new AbortController()
 controller.active?.destroy?.();controller.active=null
 document.body.classList.remove('finder','hush')
 controller.current=next
 if(next.id!=='window')controller.score.setScene(next.id)
 if(next.id==='window')windowPage.hidden=false
 else {windowPage.hidden=true;windowPage.classList.remove('loaded')}
 folio.replaceChildren();folio.hidden=next.id==='window'
 reader.setAttribute('data-open','');reader.dataset.chapter=next.id;reader.dataset.tonal='film';mast.removeAttribute('inert')
 pButton.hidden=false
 document.title=(next.id==='window'?'窗外是冬天':next.name)+' · 关西冬日手帖'
 const opt={...controller,signal:signal.signal,main:folio,page:next,reader,header:mast}
 try{
  controller.active=next.id==='window'?mountTrain(opt):readFolio(opt)
  pButton.hidden=typeof controller.active?.pause!=='function'
  setPaused(controller.paused);updateVisibility()
  if(!first)($('#heading',windowPage).closest('[hidden]')?$('h1,h2,[data-first]',folio):$('#heading',windowPage))?.focus({preventScroll:true})
 }catch(e){
  console.error(e)
  windowPage.hidden=true;folio.hidden=false
  folio.innerHTML='<section class="rest"><h2>这一页没能展开。</h2><button id="again">重新打开</button><a href="#window">回到车窗</a></section>'
  $('#again').onclick=()=>location.reload()
 }
 mask.classList.remove('turned')
}
window.addEventListener('hashchange',route)
window.addEventListener('pagehide',e=>{if(!e.persisted){signal?.abort();controller.active?.destroy?.();book.close()}})
route()
