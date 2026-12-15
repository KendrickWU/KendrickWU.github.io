import {$,label,asset,reduced,storage,button} from './catalog.js'
import {marked} from './prick.js'
import {makeShutter,bound,phase,register} from './written-snow.js'
const text=[
 ['旭川下了很大的雪。','去天文馆的路上，有一小枝红。'],
 ['那天馆里几乎没有人。','有人专程替我打开了穹顶。'],
 ['原是来看很远的东西。','先落进来的，是一片雪。'],
 ['馆里不让拍照。','我还记得穹顶打开的声音。']
]
export function mountSnow(ctx){
 const {signal,main,journey,toast}=ctx
 const star=marked(journey,storage)
 let blank=journey.snow??(storage('missedSnow')==='yes')
 main.innerHTML=`<section class="full" id="silver">
    <div class="negative-sleeve">
     <div id="oculus">
        <img draggable="false" class="full base" alt="想象的工作桌，摊开的相框和蓝色布面图册，边上放着一小枝红果。" src="${asset('snow-warm.webp')}" fetchpriority="high">
        <img draggable="false" class="full sky" alt="" src="${asset('snow-blue.webp')}">
        <canvas id="oblate" aria-hidden="true" width="736" height="1054" hidden></canvas>
     </div>
     <div class="paper-touch" aria-hidden="true"></div>
    </div>
    <div class="side-light full" aria-hidden="true"></div>
    <article class="winter-sentence">
      <small>北海道 · 旭川　/　冬日回想</small>
      <h1 tabindex="-1">没有拍的那张</h1>
      <div class="two-lines" aria-live="polite"><p></p><p></p></div>
      <button class="rule" id="open-printer"><span>推开暗板</span>${label('next','arrow')}</button>
      <button class="rule" id="take-snow" hidden><span></span>${label('next','arrow')}</button>
      <a class="blank-no" href="#album">不留空页，去冲印</a>
    </article>
    <div class="dark-slide">
      <div class="slew"><button id="dark-min">合</button><input id="light-well" type="range" aria-label="推开相框暗板" min="0" max="1000" step="1" value="0"><button id="dark-max">开</button></div>
      <small class="oak-note">${star?'暗板上，是你选的那个小孔。':'工作桌 · 想象场景'}</small>
    </div>
    <button id="look-snow" aria-label="收起文字，单看相框">${label('frame')}<span>看相框</span></button>
 </section>`
 const page=$('#silver',main),q=s=>$(s,page)
 const desk=q('#oculus'),lens=q('#oblate'),touch=q('.paper-touch'),base=q('.base')
 const tip=q('.oak-note'),range=q('#light-well'),control=q('#open-printer'),bind=q('#take-snow'),skip=q('.blank-no'),clean=q('#look-snow')
 const plate=star?new Image():null
 if(plate)plate.src=asset('stars.jpg')
 let sub=null,mat=null,angle=0,paper=-1,elapsed=0,time0=0,hold=false,move=null,off=false,ticking=0,grip=null,tucked=false,paused=ctx.paused
 function title(){
   const i=phase(angle).page
   if(i!==paper){
     paper=i
     const group=q('.two-lines')
     group.firstElementChild.textContent=text[i][0];group.lastElementChild.textContent=text[i][1]
     if(!paused&&!reduced.matches)group.animate([{opacity:.35,transform:'translateY(2px)'},{opacity:1,transform:'none'}],{duration:520,easing:'ease-out'})
     page.dataset.step=i
   }
   const end=angle>=.997
   control.hidden=end
   bind.hidden=!end
   bind.firstElementChild.textContent=blank?'看留白的那一页':'给它留一页空白'
   control.firstElementChild.textContent=move&&move.to>angle?'停一下':angle>.001?'接着看':'推开暗板'
   skip.textContent=blank?'取消留白，去冲印':'直接去冲印'
   tip.textContent=end?'这张纸上，什么也没有。':star&&angle<.07?'暗板上，是你选的那个小孔。':angle>.07?'拖动暗板，也可以往回看。':'工作桌 · 想象场景'
 }
 function fit(){
   if(!mat||signal.aborted)return
   const r=desk.getBoundingClientRect(),m=register(mat,r.width,r.height)
   if(!m||!r.width||!r.height)return
   lens.style.transform='matrix3d('+m.join(',')+')'
   lens.hidden=false
 }
 function ready(){
   if(!mat||signal.aborted||sub||!base.naturalWidth)return
   sub=makeShutter(lens,star,plate)
   base.style.opacity='1'
   fit();show(angle)
 }
 let failed=false
 function fallback(){
   if(failed||signal.aborted)return
   failed=true
   toast('这次没能展开相框，仍可以读完这页。')
   page.classList.add('paper-error')
 }
 base.addEventListener('load',ready,{signal});base.addEventListener('error',fallback,{signal})
 fetch(asset('snow-frame.json'),{signal}).then(r=>{if(!r.ok)throw Error('No plate');return r.json()}).then(m=>{mat=m;ready()}).catch(fallback)
 const ro=new ResizeObserver(fit)
 ro.observe(desk)
 function show(t){
   angle=bound(t)
   const step=Math.round(angle*1000),f=phase(angle)
   range.value=step
   range.setAttribute('aria-valuetext',step===0?'暗板已合上':step===1000?'纸面完全露出':'已打开 '+Math.round(step/10)+'%')
   page.style.setProperty('--snow-ice',f.lamp.toFixed(5))
   page.style.setProperty('--snow-slip',(f.gap*100).toFixed(2)+'%')
   sub?.redress(angle)
   title()
 }
 function running(){return !!move&&!off&&!signal.aborted&&!hold}
 function play(){if(!ticking&&running())ticking=requestAnimationFrame(tick)}
 function tick(now){
   ticking=0
   if(!running())return
   const dt=time0?Math.min(77,Math.max(1,now-time0)):16.67
   time0=now;elapsed+=dt
   const t=bound(elapsed/move.ms),v=move.from+(move.to-move.from)*t
   if(t>=1)move=null
   show(v);play()
 }
 function jump(v){move=null;hold=false;time0=0;elapsed=0;show(v)}
 function run(to){
   if(paused||reduced.matches||!sub||Math.abs(angle-to)<.018){jump(to);return}
   move={from:angle,to,ms:Math.max(325,Math.abs(angle-to)*(to>angle?8890:2440))}
   time0=0;elapsed=0;hold=false;title();play()
 }
 function press(){
   if(move){jump(angle);return}
   if(paused||reduced.matches||failed){jump(angle>=.996?0:[.284,.694,1,1][phase(angle).page]);return}
   run(angle>=.996?0:1)
 }
 function leave(keep){
   journey.snow=keep
   if(!storage('missedSnow',keep?'yes':null)&&keep)toast('本次打开会保留空页。')
   blank=keep;journey.binderMode='desk'
   ctx.go('album')
 }
 function tuck(on){
   tucked=on;document.body.classList.toggle('hush',on)
   page.classList.toggle('only-snow',on)
   clean.setAttribute('aria-label',on?'恢复文字':'收起文字，单看相框')
   clean.lastElementChild.textContent=on?'恢复文字':'看相框'
   q('.winter-sentence').inert=on;q('.dark-slide').inert=on
   if(on)clean.focus({preventScroll:true})
 }
 button(control,press,signal);button(bind,()=>leave(true),signal)
 button(clean,()=>tuck(!tucked),signal)
 skip.addEventListener('click',e=>{e.preventDefault();leave(false)},{signal})
 button(q('#dark-min'),()=>run(0),signal);button(q('#dark-max'),()=>run(1),signal)
 range.addEventListener('input',()=>jump(Number(range.value)/1000),{signal})
 touch.addEventListener('pointerdown',e=>{
   if(!e.isPrimary||e.button!==0||grip)return
   touch.setPointerCapture(e.pointerId)
   grip={id:e.pointerId,x:e.clientX,start:angle,left:e.clientX<desk.getBoundingClientRect().left+desk.clientWidth/2,drag:false}
   hold=true;e.preventDefault()
 },{signal})
 touch.addEventListener('pointermove',e=>{
   if(!grip||grip.id!==e.pointerId)return
   const dx=e.clientX-grip.x
   if(Math.abs(dx)<3&&!grip.drag)return
   grip.drag=true
   const direction=grip.start<.012?Math.abs(dx):grip.start>.988?-Math.abs(dx):grip.left?-dx:dx
   jump(grip.start+direction/Math.max(57,desk.clientWidth*.137))
 },{signal})
 function release(e){
   if(!grip||e.pointerId!==grip.id)return
   const q=grip;grip=null
   if(touch.hasPointerCapture(e.pointerId))touch.releasePointerCapture(e.pointerId)
   hold=false
   if(!q.drag&&e.type==='pointerup')press()
   else if(q.drag&&angle>.976)jump(1)
   else play()
 }
 for(const e of ['pointerup','pointercancel','lostpointercapture'])touch.addEventListener(e,release,{signal})
 show(0)
 return {
   key(e){
     const k=e.key.toLowerCase()
     if((k==='escape'&&tucked)||k==='h'){tuck(!tucked);return true}
     if(k===' '){press();return true}
     if(k==='arrowright'||k==='arrowleft'){jump(angle+(k==='arrowright'?.035:-.035));return true}
     if(k==='home'||k==='end'){jump(k==='home'?0:1);return true}
     return false
   },
   pause(yes){paused=yes;if(yes&&move)jump(angle);title()},
   suspend(yes){off=yes;time0=0;play()},
   destroy(){ro.disconnect();cancelAnimationFrame(ticking);document.body.classList.remove('hush')}
 }
}
