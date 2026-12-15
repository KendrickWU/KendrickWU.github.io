// Two clocks. The first three views are separate photographs. The fourth is
// a five-view optical model. Keep the names, years and provenance per frame.
import { $, $$, label, reduced, button } from './catalog.js'
import { clamp } from './optics.js'
import { Hall } from './afterimage.js'
import { dial, gateNotes, dials, footnote } from './sunroom.js'
import { trace, tracing } from './old-light.js'

const arrow=label('next','arrow'),back=label('back','back')
const finder=label('frame')
const html=()=>`
<section id="nara" class="full" data-frame="0" aria-label="钟底下见，JR 奈良站东口">
 <figure id="n-stage">
   <img id="n-seed" src="./images/nara.jpg" alt="" fetchpriority="high">
   <canvas id="n-film" class="full" role="img"></canvas>
   <div class="n-edge full"></div>
   <button id="n-marker" hidden aria-label="放大表盘"><span></span></button>
   <canvas id="n-loupe" aria-hidden="true" hidden></canvas>
   <div id="n-peek" hidden><button id="n-far">${label('close')}收起放大镜</button><p>移动放大镜，看看别处</p></div>
   <div id="n-weather" hidden><button class="n-camera">${finder}取景</button><button class="n-about">曳屋记</button><p id="n-weather-credit">旧站舍　／　三维预写</p></div>
 </figure>
 <article id="n-day">
   <small id="n-location"></small>
   <h1 id="n-title" tabindex="-1">钟底下见。</h1>
   <p id="n-words"></p>
   <div class="n-actions">
     <button id="n-forward" class="rule"><span>怎么没看见你</span>${arrow}</button>
     <button id="n-dial"><i aria-hidden="true"></i><span>找找圆钟</span></button>
   </div>
   <div id="n-daymore">
    <button id="n-prev">${back}<span>鸭川</span></button>
    <button class="n-about">两座站舍</button>
    <button class="n-camera">${finder}取景</button>
   </div>
 </article>
 <aside id="n-night" hidden aria-labelledby="n-late">
    <div class="n-sheet">
     <div class="n-letter">
       <small>奈良　／　旧站舍曳屋</small>
       <h2 id="n-late" tabindex="-1">逆时针，十三度。</h2>
       <p id="n-two">二〇〇四年五月，站舍的主体<br>花了四天，往东北走了约十八米。</p>
     </div>
     <div class="n-trace">
       <button type="button" id="n-plan" aria-label="跟着旧站舍转过十三度">${tracing()}</button>
       <div class="n-data"><time>2004. 05. 11</time><i></i><time>05. 14</time></div>
     </div>
     <div id="n-control">
       <div class="n-gauge"><button id="n-step"><span>转过十三度</span>${arrow}</button><output id="n-degrees">0.0°</output></div>
       <input id="n-line" type="range" min="0" max="1800" value="0" step="1" aria-label="转动折页，十八米的示意距离">
       <div class="n-marks"><span>原址</span><span id="n-hint">拖一拖，看伞和钟</span><span>今址</span></div>
     </div>
     <div class="n-leave">
       <a class="rule" id="n-thirteen" href="#juso">再去十三站${arrow}</a>
       <a href="#stars">去看夏夜</a>
     </div>
     <div class="n-imprint"><button id="n-east">${back}回东口</button><button class="n-about">曳屋记</button><button class="n-camera">${finder}取景</button></div>
    </div>
 </aside>
 <div id="n-finder" class="full" hidden>
    <div class="n-film-top">
      <button id="n-out">${back}收起取景器</button>
      <span id="n-proof"></span>
    </div>
    <div class="n-fiducial full" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
    <div class="n-film-foot">
      <div class="n-rail-field"><label id="n-rail-label" for="n-rail">换个角度</label>
       <input type="range" id="n-rail" min="0" max="1800" value="0" step="1" aria-label="换个角度"></div>
      <div class="n-expose">
        <button id="n-hide" title="隐藏取景框" aria-label="隐藏取景框">${label('focus')}</button>
        <div class="n-dolly"><button data-n-zoom="1" aria-pressed="true">1×</button>
          <button data-n-zoom="1.38">1.4×</button><button data-n-zoom="1.89">1.9×</button>
        </div>
        <button id="n-snap" aria-label="按下快门"><i></i></button>
      </div>
    </div>
 </div>
 <div id="n-loading" role="status"><span>走出东口…</span><button id="n-retry" hidden>重试</button></div>
</section>`

export function mountNara(ctx){
 const {main,signal,reader,journey}=ctx
 main.innerHTML=html()
 const root=$('#nara'),stage=$('#n-stage'),film=new Hall(signal)
 const day=$('#n-day'),night=$('#n-night'),finder=$('#n-finder'),weather=$('#n-weather')
 const surface=$('#n-film'),seed=$('#n-seed'),buttonEye=$('#n-marker')
 const lens=dial(root,$('#n-loupe'),buttonEye)
 const loading=$('#n-loading'),note=$('span',loading),retry=$('#n-retry')
 const track=$('#n-line'),shuttle=$('#n-rail'),plan=$('#n-plan'),setPlan=trace(plan)
 const dialsAt=[$('#n-prev span'),$('#n-forward span'),$('#n-dial span')],names=['鸭川','圆钟','广场']
 const pupil={frame:0,x:.541,y:.503,t:0,zoom:1}
 let busy=false,covered=false,waiting=true,shooting=false,inside=false,quiet=false,paused=ctx.paused
 let frame=0,refine=0,anim=0,job=0,sequence=0,drag=null,slow=false
 let clip=[0,0,1,1],next=null,showEnd=false,unpark=null
 const watch=(el,n,fn,opt={})=>el.addEventListener(n,fn,{...opt,signal})
 const fire=(sel,fn)=>button($(sel,root),fn,signal)
 const available=()=>!signal.aborted&&!busy&&!covered&&!waiting&&!shooting
 const active=()=>root.dataset.frame==='3'
 const stop=()=>{cancelAnimationFrame(anim);anim=0}
 function home(){
    const j=pupil.frame
    pupil.zoom=1;pupil.x=[.541,.448,.502,.469][j];pupil.y=[.488,.416,.425,.509][j]
    if(j===3&&stage.clientWidth/stage.clientHeight<.72)pupil.y=.55
 }
 function draw(fast){
   if(signal.aborted||waiting||covered||shooting)return
   const r=stage.getBoundingClientRect()
   const w=r.width,h=r.height
   if(w<4||h<4)return
   const scale=fast?Math.min(1,Math.sqrt((active()?305000:1300000)/(w*h))):Math.min(2.25,Math.max(1.16,devicePixelRatio||1),Math.sqrt((active()?2350000:4320000)/(w*h)))
   const px=Math.max(4,Math.round(w*scale)),py=Math.max(4,Math.round(h*scale))
   const eye=lens.on&&w/h<.97&&!active()?{...pupil,x:dials[pupil.frame][0]}:pupil
   clip=film.render(surface,eye,px,py,fast,film.crop(eye,w,h))
   if(!active()&&!inside)lens.locate(pupil.frame,clip,w,h,film.photos[pupil.frame])
   if(fast){clearTimeout(refine);refine=setTimeout(()=>paint(false),113)}
 }
 function paint(fast=false){
    if(frame){slow=slow&&fast;return}
    slow=fast
    frame=requestAnimationFrame(()=>{frame=0;draw(slow)})
 }
 function degreeLabel(){
   const t=pupil.t,value=(t*13).toFixed(1)+'°'
   const raw=String(Math.round(1800*t))
   for(const input of [track,shuttle]){
      if(input.value!==raw)input.value=raw
      input.style.setProperty('--n-t',Math.round(1e3*t)*.1+'%')
      input.setAttribute('aria-valuetext',value+'，示意距离 '+(18*t).toFixed(1)+' 米')
   }
   $('#n-degrees').textContent=value;$('#n-rail-label').textContent=value
   setPlan(t)
   if(t>=.929)journey.nara=true
   if(t>=.998&&!showEnd){
     showEnd=true;$('#n-step span').textContent='再走一次'
     $('#n-late').textContent='「别动，我过来。」'
     $('#n-two').innerHTML='红伞下的人一步也没走。<br>挪了地方的是我。'
     $('#n-thirteen').firstChild.nodeValue='再去十三站'
     plan.setAttribute('aria-label','再走一次')
   }else if(t<.976&&showEnd){
     showEnd=false;$('#n-step span').textContent='转过十三度'
     $('#n-late').textContent='逆时针，十三度。'
     $('#n-two').innerHTML='二〇〇四年五月，站舍的主体<br>花了四天，往东北走了约十八米。'
     $('#n-thirteen').firstChild.nodeValue='去十三站'
     plan.setAttribute('aria-label','跟着旧站舍转过十三度')
   }
 }
 function scrub(t,moving=true){
   if(!active()||waiting||shooting)return
   pupil.t=clamp(t)
   degreeLabel();paint(moving)
 }
 function turn(){
   if(!available())return
   if(anim){stop();paint();return}
   const from=pupil.t>.97?0:pupil.t
   if(paused||reduced.matches||film.broken){scrub(pupil.t>.97?0:1,false);return}
   const start=performance.now(),duration=Math.max(1200,(1-from)*4380)
   function roll(now){
      if(!available()){stop();return}
      const t=clamp((now-start)/duration),q=t*t*(3-2*t)
      scrub(from+(1-from)*q,t<1)
      anim=t<1?requestAnimationFrame(roll):0
   }
   anim=requestAnimationFrame(roll)
 }
 function glass(on){
   if(active()||inside||(!available()&&on))return
   lens.show(on);paint(false)
   $('#n-peek').hidden=!on;buttonEye.hidden=on
   dialsAt[2].textContent=on?'收起放大镜':gateNotes[pupil.frame].zoom
   $('#n-dial').setAttribute('aria-pressed',String(on))
 }
 function hush(yes=!quiet){
   quiet=yes;root.classList.toggle('n-quiet',quiet)
   finder.inert=yes
 }
 function loupe(t){
   const btn=$('[data-n-zoom="'+t+'"]',root)
   for(const it of $$('[data-n-zoom]',root))it.setAttribute('aria-pressed',String(btn===it))
 }
 function camera(on){
   if(!available()||inside===on)return
   stop();drag=null
   if(lens.on)glass(false)
   inside=on;hush(false)
   document.body.classList.toggle('finder',on)
   finder.hidden=!on
   root.classList.toggle('n-camera-on',on)
   day.hidden=on||active();night.hidden=on||!active();weather.hidden=on||!active();buttonEye.hidden=on||active()
   if(!on){
     home()
     unpark?.focus({preventScroll:true})
   }else{
      unpark=document.activeElement
      $('.n-rail-field',finder).hidden=!active()
      $('#n-proof').textContent=active()?'旧站舍　／　三维预写':gateNotes[pupil.frame].source+'　实拍'
      if(!active()){
         // Preserve the dial in tall phone finders by biasing the optical
         // centre on entry. The broad view itself is still draggable.
         if(stage.clientWidth/stage.clientHeight<.75)
           pupil.x=dials[pupil.frame][0]
      }
      $('#n-snap').focus({preventScroll:true})
   }
   loupe(1);paint()
 }
 function magnify(r,x=.5,y=.5){
    if(!inside||!available())return
    const [u,v,a,b]=clip,zoom=clamp(r,1,active()?2.7:3.5)
    pupil.x=u+a*x+a*(.5-x)*pupil.zoom/zoom
    pupil.y=v+b*y+b*(.5-y)*pupil.zoom/zoom
    pupil.zoom=zoom
    loupe(zoom);paint()
 }
 async function snap(){
   if(!inside||!available())return
   stop();shooting=true;drag=null;clearTimeout(refine)
   const ticket=++sequence,out=document.createElement('canvas'),here={...pupil}
   const confirm=()=>!signal.aborted&&ticket===sequence&&!covered
   const current=gateNotes[here.frame],r=stage.getBoundingClientRect()
   $('#n-snap').disabled=true
   try{
     const ok=await film.shutter(out,here,r.width,r.height,confirm)
     if(!ok||!confirm())return
     const credit=here.frame===3&&film.broken?current.credit+' · 定帧版':current.credit
     await ctx.print(out,{caption:current.cap,credit,real:here.frame<3})
   }catch(e){if(!signal.aborted)ctx.toast('这张没能显影。缩小取景范围后再试。')}
   finally{
     shooting=false;out.width=out.height=1
     if(!signal.aborted){$('#n-snap').disabled=false;paint()}
   }
 }
 function fill(i,advance){
   const p=gateNotes[i]
   root.dataset.frame=String(i);pupil.frame=i
   surface.setAttribute('aria-label',p.alt)
   day.hidden=i===3;night.hidden=weather.hidden=i!==3;buttonEye.hidden=i===3
   if(i===3){
     pupil.t=0;reader.dataset.nara='night'
     $('#n-hint').textContent=film.broken?'低内存双景版':'拖一拖，看伞和钟'
     if(film.broken)$('#n-weather-credit').textContent='旧站舍　／　预写，定帧版'
     degreeLabel()
   }else{
     reader.dataset.nara='day'
     $('#n-location').textContent=p.source+'　实拍'
     $('#n-title').textContent=p.title;$('#n-words').innerHTML=p.words
     dialsAt[0].textContent=names[i];dialsAt[1].textContent=p.next;dialsAt[2].textContent=p.zoom
     buttonEye.setAttribute('aria-label','放大'+p.tag)
   }
   home();draw(false)
   surface.hidden=false;seed.hidden=true
   if(!reduced.matches&&!paused&&advance)surface.animate([{opacity:.41},{opacity:1}],{duration:420,easing:'ease-out'})
   if(advance)$(i===3?'#n-late':'#n-title').focus({preventScroll:true})
   if(i===3)journey.nara=true
 }
 async function open(i,advance=true){
   if(signal.aborted||shooting||busy||inside)return
   const token=++job
   if(lens.on)glass(false)
   stop();drag=null;next=i;busy=true
   retry.hidden=true;note.textContent=i===3?'走到红伞那边…':'走到钟底下…'
   film.progress=v=>{if(!signal.aborted&&token===job)note.textContent='雨后的广场　'+v+'／5'}
   loading.hidden=false
   root.setAttribute('aria-busy','true')
   try{
      await film.ready(i)
      if(signal.aborted||token!==job)return
      waiting=false;fill(i,advance)
      loading.hidden=true
   }catch(error){
      if(signal.aborted||token!==job)return
      console.warn('Old hall unavailable',error)
      note.textContent='这一角还没照亮。'
      retry.hidden=false
   }finally{busy=false;root.removeAttribute('aria-busy')}
 }
 function previous(i=pupil.frame){if(!i)ctx.go('kamo');else open(i-1)}
 function walk(){if(active())turn();else open(pupil.frame+1)}
 fire('#n-prev',()=>previous());fire('#n-forward',walk);fire('#n-east',()=>open(0))
 fire('#n-marker',()=>glass(!lens.on));fire('#n-dial',()=>glass(!lens.on))
 fire('#n-far',()=>glass(false));fire('#n-out',()=>camera(false))
 fire('#n-snap',snap);fire('#n-hide',()=>hush());fire('#n-step',turn);fire('#n-retry',()=>open(next))
 for(const el of $$('.n-camera',root))button(el,()=>camera(true),signal)
 for(const el of $$('.n-about',root))button(el,()=>ctx.leaf(footnote(),'n-history'),signal)
 for(const el of $$('[data-n-zoom]',root))button(el,()=>magnify(+el.dataset.nZoom),signal)
 for(const el of [track,shuttle]){
    watch(el,'input',()=>{stop();scrub(+el.value/1800)})
    watch(el,'change',()=>{stop();scrub(+el.value/1800,false)})
 }
 // Dragging the small architectural trace works in its own diagonal axis.
 let mapDrag=null,mapMoved=false
 watch(plan,'pointerdown',e=>{
   if(e.button!==0||!available())return
   stop();mapMoved=false
   mapDrag={id:e.pointerId,x:e.clientX,y:e.clientY,t:pupil.t}
   plan.setPointerCapture(e.pointerId)
 })
 watch(plan,'pointermove',e=>{
   if(!mapDrag||mapDrag.id!==e.pointerId)return
   const delta=e.clientX-mapDrag.x-(e.clientY-mapDrag.y)
   if(Math.abs(delta)>3)mapMoved=true
   if(mapMoved)scrub(mapDrag.t+delta/(.453*plan.clientWidth))
 })
 for(const ev of ['pointerup','pointercancel','lostpointercapture'])watch(plan,ev,()=>{mapDrag=null})
 button(plan,e=>{if(!e.detail||!mapMoved)turn();mapMoved=false},signal)
 watch(stage,'pointerdown',e=>{
   if(e.button!==0||!available()||e.target.closest('button,a')||drag)return
   stop();drag={id:e.pointerId,x:e.clientX,y:e.clientY,t:pupil.t,clip:clip.slice(),moved:false}
   stage.setPointerCapture(e.pointerId)
 })
 watch(stage,'pointermove',e=>{
   if(!available())return
   const r=stage.getBoundingClientRect()
   if(lens.on&&(e.pointerType==='mouse'||drag))lens.move(e.clientX-r.left,e.clientY-r.top)
   if(!drag||drag.id!==e.pointerId)return
   const x=e.clientX-drag.x,y=e.clientY-drag.y
   if(!drag.moved&&Math.hypot(x,y)<4)return
   drag.moved=true
   if(lens.on)return
   if(!inside&&active()){scrub(drag.t+x/(.64*r.width));return}
   if(!inside)return
   const [u,v,w,h]=drag.clip
   pupil.x=clamp(u+w*(.5-x/r.width));pupil.y=clamp(v+h*(.5-y/r.height));paint(true)
 })
 function release(e){
   if(!drag||drag.id!==e.pointerId)return
   const {moved}=drag;drag=null
   if(moved||e.type!=='pointerup'){paint();return}
   if(inside)hush()
   else if(lens.on)glass(false)
   else if(active())turn()
   else glass(true)
 }
 for(const n of ['pointerup','pointercancel','lostpointercapture'])watch(stage,n,release)
 watch(stage,'wheel',e=>{
    if(!inside||e.ctrlKey)return
    const r=stage.getBoundingClientRect()
    e.preventDefault();magnify(pupil.zoom*Math.exp(-e.deltaY*.00125),(e.clientX-r.x)/r.width,(e.clientY-r.y)/r.height)
 },{passive:false})
 const resize=new ResizeObserver(()=>paint())
 resize.observe(stage)
 open(0,false)
 return {
   key(e){
     if(!available())return false
     const k=e.key.toLowerCase()
     if(k==='escape'&&lens.on){glass(false);return true}
     if(k==='c'||k==='escape'&&inside){camera(!inside);return true}
     if(k==='h'&&inside){hush();return true}
     if(k===' '&&inside){snap();return true}
     if(k==='enter'&&active()&&!e.target.closest('a,button,input')){turn();return true}
     if(['-','=','+'].includes(k)){if(!inside)camera(true);magnify(pupil.zoom+(k==='-'?-.18:.18));return true}
     if(!k.startsWith('arrow'))return false
     const x=k==='arrowleft'?-1:k==='arrowright'?1:0,y=k==='arrowdown'?1:k==='arrowup'?-1:0
     if(inside){
       if(active()&&x&&pupil.zoom===1)scrub(pupil.t+x*.074)
       else {pupil.x=clamp(clip[0]+(.5+.1*x)*clip[2]);pupil.y=clamp(clip[1]+(.5+.1*y)*clip[3]);paint(true)}
     }else if(active()){stop();scrub(pupil.t+.0625*(x+y))}
     else if(x+y>0)walk()
     else previous()
     return true
   },
   suspend(b){
      covered=b
      if(b){stop();drag=mapDrag=null;sequence++}else paint()
   },
   pause(b){paused=b;if(b){stop();paint()}},
   destroy(){
      stop();sequence++;job++;cancelAnimationFrame(frame);clearTimeout(refine);resize.disconnect()
      delete reader.dataset.nara
      film.release();surface.width=surface.height=1
   }
 }
}
