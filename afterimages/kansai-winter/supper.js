import { $, $$, button, label, asset, parts, reduced } from './catalog.js'
import { clamp } from './optics.js'

const photos=[
 ['red-bridge.jpg','伊豆热川，红桥与盛夏仍冒着热气的街巷。','第二次过这座桥'],
 ['katase.jpg','片濑川的水和对岸初亮的路灯。','片濑川，天还没有黑透']
]
export function mountSupper(ctx){
 const {main,signal,reader,journey}=ctx
 let page=journey.supper||0,drag=null,offset=0,release=0
 main.innerHTML='<section id="supper" class="spread" aria-labelledby="supper-title">'+
 '<div class="supper-bed">'+
 '<div class="supper-copy">'+
  '<div class="folio-index"><em>01</em><i></i><span>伊豆热川　七月旧照</span></div>'+
  '<h1 id="supper-title" tabindex="-1"></h1><div class="supper-text"></div>'+
  '<button class="rule" id="walk-on"><span></span>'+label('next','arrow')+'</button>'+
 '</div>'+
 '<div class="supper-photographs">'+
  '<div id="pocket" aria-label="七月的照片">'+
   photos.map(([file,alt,caption],i)=>'<figure class="album-leaf" data-photo="'+i+'"><img src="'+asset(file)+'" alt="'+alt+'" draggable="false" decoding="async"><figcaption><span>'+caption+'</span><small>Wu Hongfan</small></figcaption></figure>').reverse().join('')+
   '<div class="paper-shadow"></div>'+
   '<button id="inspect" type="button" aria-label="看原片" title="看原片">'+label('focus')+'</button>'+
  '</div>'+
  '<article id="grocery" aria-label="按游记重排的购物清单" hidden>'+
   '<div class="upper-receipt">'+
    '<div class="paper-trim"></div>'+
    '<span class="receipt-title" lang="ja">買い物メモ</span><span class="receipt-town" lang="ja">伊豆熱川　／　七月</span>'+
    '<div class="dotted"></div>'+
    '<dl><dt>西瓜</dt><dd>一份</dd><dt>水</dt><dd>两大瓶</dd><dt>晚饭</dt><dd>一人份</dd><dt>明早的早饭</dt><dd>一人份</dd></dl>'+
    '<div class="dotted"></div>'+
    '<p>回旅馆，路过便利店。</p>'+
   '</div>'+
   '<div class="lower-receipt"><dl><dt>麻婆豆腐</dt><dd>又一盒</dd></dl><small>依游记重排，不是原始收据</small>'+
    '<div class="paper-trim"></div></div>'+
   '<button type="button" id="unfold" aria-expanded="false"><span>把纸展开</span><span class="fold-end" aria-hidden="true">↘</span></button>'+
  '</article>'+
 '</div>'+
 '</div>'+
 '<div class="supper-foot"><button id="walk-back">'+label('back','back')+'<span>车窗</span></button><a href="https://kendrickwu.github.io/writing/travel/izu-atagawa-summer/" target="_blank" rel="noopener noreferrer">读热川原文</a><span id="meter"></span></div>'+
 '</section>'
 const el=$('#supper'),inner=$('.supper-text',el),home=$('#pocket'),image=$('[data-photo="0"]',home)
 const note=$('#grocery'),unfold=$('#unfold'),next=$('#walk-on'),back=$('#walk-back')
 function set(n,initial=false){
  page=clamp(n,0,3);journey.supper=page
  const dark=page>0
  reader.dataset.tonal=dark?'film':'ink'
  el.dataset.page=page
  image.removeAttribute('style')
  home.removeAttribute('style')
  if(!initial&&!reduced.matches){
   $('.supper-copy',el).animate([{opacity:.12,transform:'translateY(9px)'},{opacity:1,transform:'translateY(0px)'}],{duration:603,easing:'cubic-bezier(.16,.81,.21,1)'})
  }
  const copy=[
    ['这次没订晚饭','第一次来，订了一泊两食。从车站走到旅馆，差不多就是我认识的整个热川。','第二次来，少订了两顿饭，倒是多过了一座桥。','沿海再走一段','出站'],
    ['山让开了','沿着深灰色的海走了一公里。山后面居然还有个镇子，和这么宽的一条片濑川。','岸上一个人也没有。水声却很大，让我想起了京都的鸭川。','看看买了什么','约一公里'],
    ['两大瓶水','在老超市买完西瓜和水，我才意识到，刚才那一公里，是单程。','本来这顿晚饭，到这里就算买齐了。','再往下看','回程'],
    ['还得腾出一只手','别的日式中华料理，我多半吃不惯。偏偏便利店的麻婆豆腐，很像那么回事。','至于那条河，想等到深秋，再去白白过掉一下午。','想起京都的鸭川','回程']
  ][page]
  $('#supper-title').textContent=copy[0]
  inner.replaceChildren(parts('p',{text:copy[1]}),parts('p',{text:copy[2]}))
  $('span',next).textContent=copy[3]
  $('#meter').textContent=copy[4]
  $('span',back).textContent=['车窗','红桥','片濑川','收起纸条'][page]
  note.hidden=page<2
  $('.lower-receipt',el).setAttribute('aria-hidden',String(page<3))
  for(const fig of home.querySelectorAll('figure'))fig.setAttribute('aria-hidden',String(+fig.dataset.photo!==Number(dark)))
  home.setAttribute('aria-hidden',String(page>1))
  unfold.setAttribute('aria-expanded',String(page===3))
  $('span',unfold).textContent=page===2?'把纸展开':'折起来'
  $('#inspect').hidden=page>1
 }
 function onward(){
  if(page>=3){ctx.go('kamo');return}
  set(page+1)
 }
 function previous(){
  if(page===0){ctx.go('window');return}
  set(page-1)
 }
 function show(){
  const [file,alt,caption]=photos[Number(page>0)]
  ctx.leaf('<figure><img alt="'+alt+'" src="'+asset(file)+'"><figcaption>'+caption+'　／　吴洪帆 摄</figcaption></figure>','original-photo')
 }
 button(next,onward,signal);button(back,previous,signal)
 button($('#inspect'),show,signal)
 button(unfold,()=>set(page===2?3:2),signal)
 home.addEventListener('pointerdown',e=>{
  if(e.target.closest('button')||!e.isPrimary||e.button!==0||page>1)return
  home.setPointerCapture(e.pointerId)
  drag={x:e.clientX,y:e.clientY,id:e.pointerId}
  offset=0
 },{signal})
 home.addEventListener('pointermove',e=>{
  if(drag?.id!==e.pointerId)return
  const d=e.clientX-drag.x
  if(Math.abs(d)<4)return
  offset=clamp(d/home.clientWidth,-1,1)
  if(!reduced.matches){
   if(page===0){
    const amount=Math.max(0,-offset)
    image.style.transition='none';image.style.transform='translateX('+(-95*amount)+'%) rotate('+(-2.8-7*amount)+'deg)'
    image.style.opacity=String(1-amount*.49)
   }else if(offset>0){
    image.style.transition='none';image.style.transform='translateX('+(-101+101*offset)+'%) rotate('+(-11+10*offset)+'deg)'
    image.style.opacity=String(clamp(offset*1.674))
   }
  }
 },{signal})
 const done=e=>{
  if(drag?.id!==e.pointerId)return
  drag=null;image.removeAttribute('style')
  if(e.type==='pointerup'){
   if(offset<-.17)onward()
   else if(offset>.17)previous()
   else if(Math.abs(offset)<.021)show()
  }
  offset=0
 }
 for(const type of ['pointerup','pointercancel','lostpointercapture'])home.addEventListener(type,done,{signal})
 set(page,true)
 return {key(e){
  if(['ArrowLeft','Backspace'].includes(e.key)){previous();return true}
  if(['ArrowRight',' '].includes(e.key)){onward();return true}
 }}
}
