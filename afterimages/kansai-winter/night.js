import {$,$$,label,button,asset,reduced,storage} from './catalog.js'
import {marked,closest,nextPoint,punch,cap} from './prick.js'
import {route} from './starfield.js'
import {darkroom} from './armillary.js'
const lines=[
 ['第二天坐上去热海的车。','我去看花火。'],
 ['明明在热海。','怎么又想起了小豆岛的烤鱿鱼和苹果糖。'],
 ['散场以后换了两趟车，','又回到我的乡下。'],
 ['海浪吵得很。','我随便抬了一下头。'],
 ['刚才明明只有两三颗。',''],
 ['第一次用肉眼看见银河。','很淡。比这张照片还要淡。'],
 ['想起老家那把躺椅。','原来，它也朝着这里。']
]
const verbs=['去看花火','散场，回热川','抬头看','直接看原照','在封面扎个小孔','换一颗']
const links=['去热海的车','海边的花火','回去路上的灯笼','热川的银河']
const times=['次日 · 去热海','七月 · 热海','夜里 · 热川','夜里 · 热川']
const tabNames=['去程','花火','灯笼','银河']
export function mountStars(ctx){
 const {main,signal,journey,toast}=ctx
 main.innerHTML=`<section id="nocturne" class="full">
 <div class="nocturne-inside">
   <div class="light-pad">
    <div class="plate-v" tabindex="0" role="button" aria-label="向下拖过两朵花火，或点一下回热川" aria-describedby="plate-hint">
     <div class="flight full"></div>
     <div class="ray full" aria-hidden="true" hidden>
       <i class="stamp-crop" hidden><i></i><i></i><i></i><i></i></i>
       <i class="focus-ring"></i>
       <i class="moon" hidden><img class="focus-core" alt="" src="${asset('stars.jpg')}" draggable="false"></i>
     </div>
    </div>
    <div class="souvenir">
     <span>PHOTO　/　${'吴洪帆'}</span>
     <span id="plate-hint">把画面往下拖</span>
    </div>
   </div>
   <article class="summer-lines">
    <small class="place-name"></small>
    <h1 tabindex="-1">花火<span>散场以后</span></h1>
    <div class="night-stanza" aria-live="polite"><p></p><p></p></div>
    <div class="night-action">
      <button id="journey-advance" class="rule"><span></span>${label('next','arrow')}</button>
      <span class="eye-lead" hidden><span></span></span>
      <button id="crop-field" hidden>取一角</button>
      <button id="close-field" hidden>收起取景</button>
      <a href="#album" id="night-album" class="rule" hidden>去冲印${label('next','arrow')}</a>
    </div>
    <div class="night-side">
      <a class="snow-leaf" href="#snow">还有一张没拍的</a>
      <button id="pin-undo" hidden>取下针孔</button>
    </div>
   </article>
   <nav class="night-stop" aria-label="七月旧照">
    ${route.map((_,i)=>'<button aria-label="'+links[i]+'" data-step="'+i+'"><i></i>'+tabNames[i]+'</button>').join('')}
   </nav>
 </div>
 </section>`
 const page=$('#nocturne',main),find=name=>$(name,page),jump=find('#journey-advance')
 const well=find('.plate-v'),frame=darkroom(well,signal,toast)
 const stop=$$('.night-stop button',page),stanza=$$('.night-stanza p',page),meter=find('.eye-lead')
 const cropB=find('#crop-field'),cBack=find('#close-field'),hint=find('#plate-hint')
 let chosen=marked(journey,storage),pin=chosen,aiming=false,cutout=false,whole=false
 let index=1,cursor=1,shot=null,paused=ctx.paused,dormant=false,anim=0,last=0,dark=0,phrase=-1,drag=null
 const words=()=>{
    const view=Math.round(cursor)
    const at=view<3?view:chosen?6:dark>=1?5:dark>.42?4:3
    if(at===phrase)return
    phrase=at
    stanza.forEach((p,i)=>{p.textContent=lines[at][i]||'\u00a0'})
    if(!reduced.matches&&!paused)find('.night-stanza').animate([{opacity:.23,transform:'translateY(3px)'},{opacity:1,transform:'none'}],{duration:530,easing:'ease-out'})
 }
 function controls(){
   const view=Math.round(cursor),sky=index===3&&view===3,ready=sky&&dark>=1
   page.dataset.sky=String(sky)
   page.dataset.field=String(!!cutout)
   page.dataset.bound=String(!!chosen)
   let v=view<=2?view:!ready?3:chosen?5:4
   find('.place-name').textContent=times[view]+'　／　旧影'
   stop.forEach((b,i)=>{b.setAttribute('aria-pressed',String(i===index));b.tabIndex=i===index?0:-1})
   find('#night-album').hidden=!sky||cutout
   find('.night-side').hidden=cutout
   find('#pin-undo').hidden=!sky||!marked(journey,storage)
   jump.querySelector('span').textContent=cutout?'印下这一角':v===4&&!pin?'挑一颗':verbs[v]
   jump.classList.toggle('quiet',sky&&chosen&&!cutout)
   cropB.hidden=!ready||cutout
   cBack.hidden=!cutout
   meter.hidden=!sky||ready
   if(!sky){
     hint.textContent=['看下一张','把花火往下拖','把灯笼往下拖','抬头看'][view]
     well.setAttribute('aria-label',hint.textContent+'，或点一下，'+verbs[view])
   }else{
     hint.textContent=ready?(cutout?'按住星空，换一处取景':chosen?'这颗留在了封面上':'点一颗，留给封面'):'先别开灯'
     well.setAttribute('aria-label',ready?'点亮处，或按方向键选一颗。长按放大。':'点一下，跳过明暗过渡')
   }
   frame.aim(sky?pin:null,cutout,aiming)
   words()
 }
 function adapt(t){
   const prev=dark
   dark=cap(t)
   frame.expose(dark)
   meter.firstElementChild.style.transform='scaleX('+dark+')'
   if(index===3){
      if(dark>=1&&prev<1)controls()
      else words()
   }
 }
 function draw(t){
   const previous=Math.round(cursor)
   cursor=cap(t,0,3);frame.read(cursor)
   if(Math.round(cursor)!==previous)controls()
 }
 function running(){return !signal.aborted&&!dormant&&(shot||(!paused&&index===3&&dark<1&&!drag))}
 function tick(now){
    anim=0
    const dt=last?Math.min(75,Math.max(now-last,0)):16
    last=now
    if(!running())return
    if(shot){
      shot.age+=dt
      const t=cap(shot.age/shot.ms)
      draw(shot.from+(shot.to-shot.from)*(.5-.5*Math.cos(Math.PI*t)))
      if(t>=1){shot=null;draw(index);controls()}
    }else adapt(dark+dt/11800)
    play()
 }
 function play(){if(!anim&&running())anim=requestAnimationFrame(tick)}
 function show(i,instant=false){
   if(drag){const s=drag;drag=null;if(well.hasPointerCapture(s.id))well.releasePointerCapture(s.id)}
   const a=cap(i,0,3)
   const old=index;aiming=false;cutout=false;index=a;shot=null
   if(a===3&&old!==3)adapt(reduced.matches||chosen?1:0)
   if(a!==3)adapt(0)
   if(instant||paused||reduced.matches||Math.abs(a-cursor)<.005){
     draw(a)
   }else{
     const span=Math.abs(a-cursor)
     shot={age:0,ms:cap((old===1&&a===2?1760:1140)*span,360,2390),from:cursor,to:a}
   }
   controls();play()
 }
 function select(point){
   if(!point)return
   const first=!pin
   pin=point
   if(first&&index===3)controls()
   if(chosen&&chosen.id!==point.id){chosen=null;controls()}
   frame.aim(pin,cutout,aiming)
 }
 function savePin(){
   pin=pin||closest(.485,.436)
   if(!punch(journey,storage,pin.id))toast('这次打开时会记得，离开前请保存图册。')
   chosen=pin;aiming=false;controls()
 }
 function erase(){
   const old=chosen
   chosen=null;pin=old||pin
   if(!punch(journey,storage,null))toast('仅本次打开移除了针孔。')
   controls()
 }
 function zoom(on){
   if(index!==3)return
   if(shot)show(3,true)
   adapt(1);pin=pin||chosen||closest(.481,.448)
   cutout=on;aiming=false;controls()
 }
 function print(){
   const pic=frame.still()
   if(!pic){toast('星空还没显出来，再等一下。');return}
   ctx.print(pic,{caption:'老家那把躺椅',real:true,credit:'吴洪帆 · 伊豆热川 · 七月旧照 · 银河实拍局部'})
 }
 function advance(){
    if(shot){show(index,true);return}
    if(index!==3){show(index+1);return}
    if(dark<1){adapt(1);return}
    if(cutout){print();return}
    if(chosen){erase();well.focus({preventScroll:true});return}
    if(!pin){select(closest(.485,.436));well.focus({preventScroll:true});return}
    savePin()
 }
 function isolate(on){
   whole=!!on;page.classList.toggle('uncaptioned',whole)
   document.body.classList.toggle('hush',whole)
   if(whole)well.focus({preventScroll:true})
   find('.summer-lines').inert=whole
   find('.night-stop').inert=whole
 }
 function markAt(e){
    const b=well.getBoundingClientRect()
    return closest((e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height)
 }
 well.addEventListener('pointerdown',e=>{
   if(!e.isPrimary||e.button!==0||drag)return
   e.preventDefault()
   if(whole){isolate(false);return}
   if(shot)show(index,true)
   well.setPointerCapture(e.pointerId)
   drag={id:e.pointerId,x:e.clientX,y:e.clientY,start:index,pick:index===3&&dark===1,moved:false}
   if(drag.pick){
      aiming=true;select(markAt(e))
   }
 },{signal})
 well.addEventListener('pointermove',e=>{
   if(!drag||e.pointerId!==drag.id)return
   const dx=drag.x-e.clientX,dy=e.clientY-drag.y
   if(Math.abs(dx)+Math.abs(dy)>5)drag.moved=true
   if(drag.pick){select(markAt(e));return}
   if(!drag.moved)return
   const delta=Math.abs(dx)>Math.abs(dy)?dx/(well.clientWidth*.55):dy/(well.clientHeight*.395)
   if(drag.start===3&&delta>=0){adapt(dark+Math.max(0,delta)*.035);return}
   drag.delta=cap(delta,-1,1)
   draw(drag.start+drag.delta)
 },{signal})
 function land(e){
   if(!drag||drag.id!==e.pointerId)return
   const d=drag;drag=null
   if(well.hasPointerCapture(e.pointerId))well.releasePointerCapture(e.pointerId)
   aiming=false
   if(d.pick){
     if(e.type==='pointerup')select(markAt(e))
     controls();return
   }
   if(e.type!=='pointerup'){show(d.start);return}
   if(!d.moved)advance()
   else if(d.start===3&&!d.delta)play()
   else show(d.start+(Math.abs(d.delta||0)>.29?Math.sign(d.delta):0))
 }
 for(const evt of ['pointerup','pointercancel','lostpointercapture'])well.addEventListener(evt,land,{signal})
 well.addEventListener('click',e=>{if(e.detail===0)advance()},{signal})
 stop.forEach((b,i)=>button(b,()=>show(i),signal))
 button(cropB,()=>zoom(true),signal);button(cBack,()=>zoom(false),signal)
 button(find('#pin-undo'),erase,signal);button(jump,advance,signal)
 button(find('#night-album'),()=>{journey.binderMode='desk'},signal)
 draw(index);controls()
 return {
    key(e){
      const k=e.key.toLowerCase()
      if(k==='escape'&&whole){isolate(false);return true}
      if(k==='h'){isolate(!whole);return true}
      if(whole)return false
      if(k==='escape'&&cutout){zoom(false);return true}
      if(k==='c'&&index===3){zoom(!cutout);return true}
      if(e.target===well&&(k==='enter'||k===' ')){advance();return true}
      if(k===' '&&cutout){print();return true}
      if(k.startsWith('arrow')){
        const b=stop.includes(e.target)
        if(!b&&index===3){
          if(shot)show(3,true)
          adapt(1);select(nextPoint(pin,k.slice(5)));return true
        }
        const ni=(index+(['arrowleft','arrowup'].includes(k)?3:1))%4
        show(ni)
        if(b)stop[ni].focus({preventScroll:true})
        return true
      }
      return false
    },
    pause(yes){paused=yes;if(yes&&shot)show(index,true);play()},
    suspend(yes){dormant=yes;last=0;play()},
    destroy(){cancelAnimationFrame(anim);document.body.classList.remove('hush')}
 }
}
