import { $, $$, asset, label, button, two, reduced, parts } from './catalog.js'
import { mix, clamp, smooth } from './optics.js'
import { cameraCrop, matchingPoint, movingEye } from './shore.js'
import { StationCamera, StationStills, marks } from './station-camera.js'

// The two branches of this short story are different watches of one passing
// train. The inverse map makes a pause, a backwards scrub and a return from
// another folio reversible, including the moment the tail is visible only by
// reflection. Distances in metres; time is editorial, not a railway timetable.
const way=[[-48,0],[-19.16,3.91],[-9.14,5.96],[-4.12,7.29],[8.71,10.155],[31.68,14.51],[43,16.39],[51,18.01],[81,24.54],[105.195,27.21]]
const lerp=(x,a,b,mode)=>mix(a[1-mode],b[1-mode],clamp((x-a[mode])/(b[mode]-a[mode])))
function distance(v,k=1){
 for(let i=1;i<way.length;i++)if(v<way[i][k])return lerp(v,way[i-1],way[i],k)
 return way.at(-1)[1-k]
}
const seconds=m=>distance(m,0)
const lead=-9.14,tail=47.5
const start=way[0][0],end=way.at(-1)[0]
const nearest=v=>marks.reduce((a,b)=>Math.abs(a-v)<Math.abs(b-v)?a:b)
const canPair=item=>item?.page==='window'&&Number.isFinite(item?.rail)&&item.rail>=0&&item.rail<9.6
const fairTime=v=>v<-20?'远处的灯':v<-.5?'车头':v<40.3?'车窗':v<92?'镜中车尾':'空站台'
const prime={pan:0,lift:0,zoom:1,focus:0,step:0}
const guide=(opening=false)=>`<span>${opening?'让车驶过':'继续'}</span>${label('next','arrow')}`

const layout=`
<section id="platform" aria-labelledby="island-title">
 <div id="island-look" class="full" role="img" aria-label="见老津站，海边的双线站台。往纪伊田边的两节普通列车驶过，橙色圆镜朝着相反的方向。">
  <img id="mzd-preview" class="full" src="${asset('platform-2.webp')}" alt="">
  <canvas id="island-glass" class="full" aria-hidden="true"></canvas>
 </div>
 <div class="mzd-mask full" aria-hidden="true"></div>
 <button type="button" id="find-mirror" class="focus-signal" aria-label="凑近看圆镜" hidden></button>
 <div class="mzd-words">
  <div class="folio-index"><em>03</em><i></i><span>和歌山・見老津　冬日预写</span></div>
  <h1 tabindex="-1" id="island-title">再多看几秒</h1>
  <p id="island-line">认出来了。刚才，隔着车窗见过。</p>
 </div>
 <div class="mzd-links">
  <div class="mzd-out">
   <button type="button" id="send-train" class="rule" disabled>${guide(true)}</button>
   <button type="button" id="watch-tail" disabled>看镜子</button>
   <button type="button" id="lift-camera" disabled>${label('frame')}<span>取景</span></button>
  </div>
  <div class="mzd-afters"><a href="#juso" class="mzd-after">岔路 · 十三</a><a href="#stars" class="mzd-next">花火散场以后${label('next','arrow')}</a></div>
 </div>
 <button type="button" id="other-negative" hidden><span class="rail-print"><img alt=""></span><span id="negative-link"></span></button>
 <div class="mzd-tools" aria-label="站台取景器" hidden>
  <div class="mzd-exit">
   <button type="button" id="mzd-close">${label('back','back')}收起</button>
   <span id="exposure-hint" role="status"></span>
   <span class="mzd-gesture"><button type="button" id="mzd-step" aria-label="在安全线内挪半步">挪半步</button><button type="button" id="mzd-wider" title="全景或特写">1 ×</button></span>
  </div>
  <div class="mzd-foot">
   <div class="mzd-band">
    <button type="button" id="mzd-play" aria-label="放映">${label('play')}</button>
    <input id="mzd-time" type="range" min="-48" max="105.195" step=".015" value="-9.14" aria-label="列车的位置">
    <output id="mzd-status" for="mzd-time">车头</output>
   </div>
   <div class="mzd-buttons">
    <button type="button" id="mzd-front">看车头</button>
    <button type="button" class="mzd-shutter" id="mzd-shot" aria-label="拍下站台"><span></span></button>
    <button type="button" id="mzd-mirror">镜子里</button>
   </div>
  </div>
 </div>
 <div class="mzd-light full" aria-hidden="true"></div>
 <div class="read-status" aria-live="polite" id="mzd-loading">正在打开站台。</div>
</section>`

export function mountPlatform(ctx){
 const {main,signal,journey,book}=ctx
 main.innerHTML=layout
 const root=$('#platform'),look=$('#island-look'),cv=$('#island-glass')
 const next=$('.mzd-links'),copy=$('.mzd-words'),tools=$('.mzd-tools')
 const mast=ctx.header,print=$('#other-negative'),msg=$('#island-line'),status=$('#exposure-hint')
 const near=$('#watch-tail'),entry=$('#send-train'),finder=$('#lift-camera'),mark=$('#find-mirror')
 const bar=$('#mzd-time'),place=$('#mzd-status'),play=$('#mzd-play'),loadMessage=$('#mzd-loading')
 const foot=$('#mzd-step'),wide=$('#mzd-wider'),here=$('#mzd-front'),there=$('#mzd-mirror')
 const flash=$('.mzd-light'),title=$('#island-title')
 const s={...prime,time:0,front:lead,moving:false,light:journey.lamp==='home'?.52:0}
 const aim={...prime}
 const small=()=>Math.min(innerHeight,innerWidth)<630||navigator.deviceMemory&&navigator.deviceMemory<4
 let compact=small()
 let camera=null,ready=false,paused=ctx.paused,suspended=false,opening=true,active=false
 let auto=false,finderMode=false,stillMode=false,captured=false,rendering=false
 let prior=null,foundMatch=null,before=0,cooldown=0,progress=seconds(lead),prompt=0
 let correction=0,cost=32,buffer=compact?247000:462000
 let width=0,height=0,px=0,py=0,area=null,lastRendered=null
 let pointers=new Map(),anchor=null,moved=false,request=0,words=''
 const once=(target,type,fn,opts={})=>target.addEventListener(type,fn,{...opts,signal})
 const on=(el,fn)=>button(typeof el==='string'?$(el):el,fn,signal)
 function hint(text,ms=3000){
  clearTimeout(prompt);status.textContent=text
  if(ms)prompt=setTimeout(()=>{status.textContent=''},ms)
 }
 function measure(){
   width=Math.max(2,Math.round(look.clientWidth));height=Math.max(2,Math.round(look.clientHeight))
   if(small()!==compact){compact=small();buffer=compact?247000:462000;cost=33;correction=0}
   px=0
   if(ready&&!suspended)wake()
 }
 function sync(){
   const playing=active&&!paused,atEnd=s.front>=end-.031
   const setText=(el,t)=>{if(el.textContent!==t)el.textContent=t}
   const setLabel=(el,t)=>{if(el.getAttribute('aria-label')!==t)el.setAttribute('aria-label',t)}
   const playName=playing?'暂停列车':atEnd?'重看列车':'让车驶过'
   setLabel(play,playName)
   if(playing!==play._playing){
     $('use',play)?.setAttribute('href',playing?'#i-pause':'#i-play')
     play._playing=playing
   }
   const focus=aim.focus>.59
   const label=stillMode?'下一格':focus?'回到站台':atEnd?'再等一班':playing?'暂停列车':opening?'让车驶过':'继续看'
   const short=stillMode?'上一格':focus?s.front<92?playing?'停一下':'送它走远':'七月那面':'看镜子'
   setText($('span',entry),label)
   setText(near,short)
   setText(wide,s.zoom>1.12?s.zoom.toFixed(1)+' ×':'1 ×')
   foot.hidden=stillMode
   setText(foot,aim.step>.6?'回原处':'挪半步')
   setLabel(foot,aim.step>.6?'回到原来的位置':'在安全线内挪半步')
   setText(here,stillMode?'上一格':'看车头')
   setText(there,stillMode?'下一格':'镜子里')
   const m=wordsFor()
   if(m[0]!==words){
      root.classList.toggle('passing',m[0]==='moving')
      root.classList.toggle('across',m[0]==='pair')
      root.classList.toggle('remembered',m[0]==='mirror')
      words=m[0];setText(title,m[1]);setText(msg,m[2])
   }
   const v=fairTime(s.front)
   setText(place,v)
   bar.setAttribute('aria-valuetext',v)
   if(Math.abs(Number(bar.value)-s.front)>.021)bar.value=String(s.front)
   bar.style.setProperty('--travel',clamp((s.front-start)/(end-start))*100+'%')
   print.hidden=finderMode||(!prior&&!focus)||playing&&!focus
   if(!print.hidden){
    const source=focus?asset('mirror.jpg'):prior.uri
    const photo=$('img',print)
    if(photo.getAttribute('src')!==source)photo.setAttribute('src',source)
    setText($('#negative-link'),focus?'七月那面，方的':'对看第 '+two(prior.num)+' 张')
   }
 }
 function wordsFor(){
   if(!ready)return ['opening','再多看几秒','认出来了。刚才，隔着车窗见过。']
   if(aim.focus>.59){
     if(s.front>=92)return ['gone','现在呢？','再看一眼。七月那面，是方的。']
     if(s.front<39.7)return ['early','要再等一等。','车尾还没到镜子里。']
     if(s.front>52.6)return ['departing','渐渐地','两点红光，快分不清了。']
     return ['mirror','还在。','站台已经空了，镜子里倒还有一班车。']
   }
   if(active&&!paused)return ['moving','再多看几秒','']
   if(stillMode)return ['paper','再多看几秒','翻一翻这八格，留意站台上的圆镜。']
   if(s.front>40.2&&s.front<89)return ['tail','开走了？','往左边的圆镜里看。']
   if(s.front>=89)return ['empty','这次是真的走了。','想起了热川那面镜子，还有后来的一个夜晚。']
   if(prior&&Math.abs(foundMatch-s.front)<.126)return ['pair','换我站在外面','刚才拍下的那一节车厢，又从面前经过。']
   if(!opening)return ['held','再多看几秒','停在这里，倒有点舍不得让它开走。']
   return ['arrival','再多看几秒','认出来了。刚才，隔着车窗见过。']
 }
 function render(pixels,high=false){
   if(!camera||!width||!height)return
   const mult=high?Math.min(2.7,Math.max(1,1750/Math.max(width,height))):s.moving?1.25:Math.min(2.32,Math.max(1.24,devicePixelRatio||1))
   const scale=Math.min(mult,Math.sqrt(pixels/(width*height)),(high?2700:2380)/Math.max(width,height))
   const w=Math.max(2,Math.round(scale*width)),h=Math.max(2,Math.round(scale*height))
   const started=performance.now()
   const {area:nextArea,front}=camera.render(s,w,h)
   const duration=performance.now()-started
   if(s.moving&&w===px&&h===py&&duration<733&&!stillMode){
     cost=mix(cost,duration,.117);correction++
     if(correction>=12){
       correction=0
       if(cost>51&&buffer>182000)buffer=Math.max(178000,Math.round(buffer*.81))
       else if(cost<21&&buffer<545000)buffer=Math.min(573000,Math.round(buffer*1.134))
     }
   }
   px=w;py=h;area=nextArea;lastRendered={...s,front}
   if(s.front!==front)s.front=front
   // Real lens projection, including intentional letter crops on telephones.
   const g=camera.geo
   let u=.2424,v=.2275
   if(g){
     const eye=movingEye(g,s.step)
     const a=g.mirror.map((n,i)=>n-eye[i])
     const dot=f=>f[0]*a[0]+f[1]*a[1]+f[2]*a[2]
     u=.5+g.fx*dot(g.right)/dot(g.fwd);v=.5-g.fy*dot(g.up)/dot(g.fwd)
   }
   const x=(u-area[0])/area[2]*width,y=(v-area[1])/area[3]*height
   mark.hidden=finderMode||aim.focus>.6||x<24||x>width-25||y<60||y>height-112
   if(!mark.hidden){
    mark.style.transform='translate3d('+x.toFixed(1)+'px,'+y.toFixed(1)+'px,0) translate(-50%,-50%)'
    mark.style.width=Math.round(.169*width/area[2])+'px'
   }
   if(!captured)sync()
 }
 function wake(){
  if(!request&&!suspended&&!captured&&ready&&!signal.aborted)request=requestAnimationFrame(draw)
 }
 function step(ms){
   const dt=before?Math.min(Math.max(ms-before,2),136)/1000:0
   before=ms
   const passing=active&&!paused
   if(passing){
    progress+=dt;s.time+=dt
    s.front=distance(progress)
    if(auto&&s.front>=40.357){
      if(reduced.matches){s.front=tail;stopTrain();resetPose(1);auto=false}
      else {
       aim.focus=smooth(40.357,51.56,s.front)
       aim.step=.563*aim.focus
       if(s.front>=51.56){s.front=51.56;stopTrain();aim.focus=1;auto=false}
      }
    }
    if(progress>=way.at(-1)[1]){s.front=end;stopTrain();auto=false}
   }
   let travelling=false
   for(const key in prime){
    const d=aim[key]-s[key],snap=Math.abs(d)<.00042||reduced.matches
    if(!snap)travelling=true
    s[key]=snap?aim[key]:s[key]+d*(1-Math.exp(-Math.max(dt,.003)*(key==='focus'?6.38:14.1)))
   }
   s.moving=travelling||active&&!paused||!!pointers.size||ms<cooldown
   return s.moving
 }
 function draw(ms){
   request=0
   if(!ready||suspended||captured||signal.aborted)return
   if(!width||!height)measure()
   try{
    const fast=step(ms)
    const movingLens=!!pointers.size||Math.abs(s.step-aim.step)>.005||Math.abs(s.focus-aim.focus)>.009
    render(fast?movingLens?Math.min(buffer,compact?168000:257000):buffer:(compact?1220000:2290000))
    if(fast)wake();else before=0
   }catch(error){fallback(error)}
 }
 function rest(){
  before=0
  cooldown=performance.now()+Math.min(182,compact?160:115)
  wake()
 }
 function stopTrain(){
  const was=active
  active=false;progress=seconds(s.front);before=0
  if(was)sync()
 }
 function resetPose(focus=0){
  Object.assign(aim,prime,{focus,step:stillMode?0:focus>.59?.56:0})
  if(reduced.matches)Object.assign(s,aim)
 }
 function moveTo(n,focus=0){
  if(!ready||captured)return
  stopTrain();auto=false;opening=false
  s.front=stillMode?nearest(n):clamp(n,start,end);progress=seconds(s.front)
  resetPose(focus);sync();rest()
 }
 function nextPrint(k){
  const i=marks.indexOf(nearest(s.front))
  const j=(i+k+marks.length)%marks.length
  moveTo(marks[j],j>=6?1:0)
  hint('静帧　'+two(j+1)+' / '+two(marks.length),1500)
 }
 function go(mirror=false){
  if(!ready||captured)return
  if(stillMode){nextPrint(1);return}
  if(mirror||aim.focus>.59&&!finderMode){moveTo(mirror?tail:lead,mirror?1:0);return}
  if(active&&!paused){
    stopTrain();auto=false;opening=false;sync();rest();return
  }
  if(s.front>end-.04||aim.focus>.39){s.front=start;resetPose();progress=0}
  if(paused)ctx.pause(false)
  opening=false;auto=!finderMode&&s.front<40.353
  progress=seconds(s.front);active=true;before=0;sync();wake()
 }
 function originalPhoto(){
  ctx.leaf('<figure><img alt="伊豆热川站，七月的矩形镜子里，映着轨道和海。" src="'+asset('mirror.jpg')+'"><figcaption>那面是方的。　／　七月，伊豆热川　吴洪帆 摄</figcaption></figure>','original-photo')
 }
 function pairing(){
   if(!prior||aim.focus>.6){originalPhoto();return}
   if(!ready)return
   moveTo(foundMatch)
   Object.assign(s,aim,{moving:false})
   render(2140000)
   const second=parts('canvas',{width:cv.width,height:cv.height,'aria-label':'从站台望去，刚才经过的车厢。'})
   second.getContext('2d').drawImage(cv,0,0)
   const id=two(prior.num)
   ctx.leaf('<small>第 '+id+' 张的另一边　／　两次虚构取景</small><h2>会车</h2><div class="paired-prints"><figure><img alt="你刚才从窗里拍的第 '+id+' 张"><figcaption>窗里，刚才的快门。</figcaption></figure><figure><figcaption>窗外，同一节车厢。</figcaption></figure></div><p>也许对面的哪一扇窗里，恰好有人也拍了我。</p><button type="button" class="rule">留下一对'+label('photo')+'</button>','negative-pair',el=>{
     $('img',el).src=prior.uri
     if(prior.w>prior.h)$('img',el).setAttribute('data-wide','')
     $$('figure',el)[1].prepend(second)
     button($('button',el),()=>{ctx.close();keepPair(prior,second)},signal)
   })
 }
 async function keepPair(a,b){
   if(captured)return
   captured=true
   try{
     const photo=new Image();photo.src=a.uri
     await photo.decode()
     if(signal.aborted)return
     const vertical=(photo.width/photo.height+b.width/b.height)*.5>.98
     const card=document.createElement('canvas')
     const w=vertical?1860:1324,h=vertical?1170:1820,gap=24,rim=68
     card.width=2*rim+w*(vertical?1:2)+(vertical?0:gap)
     card.height=2*rim+h*(vertical?2:1)+(vertical?gap:0)+104
     const c=card.getContext('2d',{alpha:false})
     c.fillStyle='#efece1';c.fillRect(0,0,card.width,card.height)
     c.imageSmoothingQuality='high'
     for(const [i,img]of [photo,b].entries()){
       const z=Math.min(w/img.width,h/img.height)
       const x=rim+(vertical?0:i*(gap+w)),y=rim+(vertical?i*(gap+h):0)
       c.fillStyle='#0e1c24';c.fillRect(x,y,w,h)
       c.drawImage(img,x+(w-img.width*z)/2,y+(h-img.height*z)/2,img.width*z,img.height*z)
     }
     c.fillStyle='#2e3a3c';c.font='43px "Winter Han",serif';c.textAlign='left'
     c.fillText('会车　／　见老津',rim,card.height-rim-12)
     c.textAlign='right';c.font='30px "Winter Han",serif'
     c.fillText('关西冬日手帖　・　窗内，窗外',card.width-rim,card.height-rim-15)
     await ctx.print(card,{caption:'会车，两边的窗',credit:'一对场景取景 · Blender 与 AI 想象远景 · 非实拍',rail:a.rail})
   }catch{ctx.toast('两张照片没有放在一起，单张仍然保留。')}
   finally{captured=false;wake()}
 }
 async function shoot(){
  if(!ready||captured||signal.aborted)return
  captured=true
  const current={...s}
  try{
   if(lastRendered)Object.assign(s,lastRendered)
   s.moving=false
   if(!reduced.matches){
    flash.classList.remove('clicked');void flash.offsetWidth
    flash.classList.add('clicked')
   }
   render(compact?2110000:3320000,true)
   const credit='三维场景取景 · 见老津印象 · AI 生成远景，非实拍'
   const caption=s.focus>.62?s.front>39.7&&s.front<92?'镜子里的末尾':'空镜':s.front<-.1?'见老津，迎面而来':s.front<40?'靠窗的人':'空下来的站台'
   await ctx.print(cv,{caption,credit,rail:Math.round(s.front*1000)/1000})
  }catch{ctx.toast('请稍等片刻，再按一次快门。')}
  finally{
   Object.assign(s,current)
   captured=false;before=0;wake()
  }
 }
 function cameraMode(on,focus=true){
  finderMode=on
  if(on)auto=false
  mast.inert=on;document.body.classList.toggle('mzd-hidden',on)
  next.hidden=copy.hidden=on;tools.hidden=!on
  root.classList.toggle('frame',on)
  if(!on){stopTrain();opening=false}
  sync();wake()
  if(focus)(on?$('#mzd-shot'):finder).focus({preventScroll:true})
  if(on)hint(stillMode?'翻八格静帧，留一张。':'拖动取景，或用滑尺等车。')
 }
 function pinch(){
   const [a,b]=pointers.values()
   return b?Math.hypot(a.x-b.x,a.y-b.y):0
 }
 function grab(e){
   if(!ready||captured||e.button!==0)return
   look.setPointerCapture(e.pointerId)
   pointers.set(e.pointerId,{x:e.clientX,y:e.clientY})
   const p=pointers.values().next().value
   anchor={x:p.x,y:p.y,zoom:aim.zoom,pan:aim.pan,lift:aim.lift,step:aim.step,pinch:pinch(),area:area||cameraCrop(width,height,s)}
   moved=false
 }
 function drag(e){
   if(!anchor||!pointers.has(e.pointerId))return
   pointers.set(e.pointerId,{x:e.clientX,y:e.clientY})
   const p=pointers.values().next().value,dx=p.x-anchor.x,dy=p.y-anchor.y
   if(!moved&&Math.abs(dx)+Math.abs(dy)<5&&pointers.size<2)return
   if(!moved){moved=true;if(!finderMode)cameraMode(true,false)}
   if(pointers.size>1&&anchor.pinch>2)aim.zoom=clamp(anchor.zoom*pinch()/anchor.pinch,1,1.84)
   else{
    const a=anchor.area
    let d=dx/width*a[2]
    if(!stillMode&&anchor.zoom<1.15&&aim.focus<.24){
      aim.step=clamp(anchor.step+d/.156)
      d-=.046*(aim.step-anchor.step)
    }
    aim.pan=anchor.pan-clamp(d,a[0]+a[2]-.999,a[0]-.001)
    aim.lift=anchor.lift-clamp(dy/height*a[3],a[1]+a[3]-.999,a[1]-.001)
   }
   wake()
 }
 function release(e){
   if(!pointers.has(e.pointerId))return
   pointers.delete(e.pointerId)
   if(!pointers.size){
    anchor=null
    if(!moved&&e.type==='pointerup'){
      if(finderMode){
        if(aim.zoom>1.12)resetPose(aim.focus)
        else{aim.zoom=1.62;aim.pan=(e.clientX/width-.5)*area[2]*.435;aim.lift=(e.clientY/height-.5)*area[3]*.435}
      }else cameraMode(true)
    }
    rest()
   }else{anchor=null;moved=true}
 }
 once(look,'pointerdown',grab)
 once(look,'pointermove',drag)
 for(const k of ['pointerup','pointercancel','lostpointercapture'])once(look,k,release)
 once(look,'wheel',e=>{
   if(!ready||!finderMode||e.ctrlKey||e.metaKey)return
   e.preventDefault()
   aim.zoom=clamp(aim.zoom*Math.exp(-.00133*e.deltaY),1,1.84);wake()
 },{passive:false})
 once(bar,'input',()=>{
   const n=Number(bar.value)
   stopTrain();opening=auto=false
   s.front=stillMode?nearest(n):n
   progress=seconds(s.front);sync();rest()
 })
 on(entry,()=>go());on(near,()=>{
    if(stillMode){nextPrint(-1);return}
    if(aim.focus<=.59){go(true);return}
    if(s.front>=92){originalPhoto();return}
    if(active&&!paused){stopTrain();rest();return}
    if(paused)ctx.pause(false)
    auto=false;opening=false;progress=seconds(s.front);active=true;before=0;sync();wake()
  })
 on(mark,()=>go(true))
 on(finder,()=>cameraMode(true));on('#mzd-close',()=>cameraMode(false))
 function takeStep(n){
   if(stillMode||!ready)return
   aim.step=clamp(n);aim.pan=0;aim.lift=0
   if(reduced.matches)s.step=aim.step
   rest()
 }
 on(foot,()=>takeStep(aim.step>.6?0:1))
 on(play,()=>go());on(wide,()=>{if(aim.zoom>1.12)resetPose(aim.focus);else aim.zoom=1.62;rest()})
 on(here,()=>stillMode?nextPrint(-1):moveTo(lead))
 on(there,()=>stillMode?nextPrint(1):moveTo(tail,1))
 on(print,pairing)
 on('#mzd-shot',shoot)
 once(window,'resize',measure)
 function keyboard(e){
   if(!ready||suspended)return false
   const k=e.key.toLowerCase()
   if(k==='escape'&&finderMode){cameraMode(false);return true}
   if(k==='f'||k==='c'&&!finderMode){cameraMode(!finderMode);return true}
   if((k==='c'||k===' ')&&finderMode){shoot();return true}
   if(k===' '){go();return true}
   if(k==='arrowleft'||k==='arrowright'){
      const sign=k==='arrowleft'?-1:1
      if(stillMode)nextPrint(sign)
      else moveTo(s.front+sign*(e.shiftKey?4.2:.497),aim.focus)
      return true
   }
   if(k==='arrowup'||k==='arrowdown'){
    aim.zoom=clamp(aim.zoom+(k==='arrowup'?.18:-.18),1,1.84);rest();return true
   }
   if(k==='a'||k==='d'){takeStep(k==='a'?1:0);return true}
   if(k==='r'){go(true);return true}
   return false
 }
 function previous(){
   return book.photos.filter(canPair).at(-1)||null
 }
 function install(driver){
   if(signal.aborted){driver.destroy();return}
   camera=driver;stillMode=driver.name==='stills'
   prior=previous()
   if(prior)foundMatch=matchingPoint(prior.rail)
   const old=journey.platform
   if(old&&old.key===prior?.id){
     Object.assign(aim,old.pose);Object.assign(s,old.pose)
     s.front=old.front
   }else if(prior&&!stillMode)s.front=foundMatch
   if(stillMode){s.front=nearest(s.front);s.step=aim.step=0}
   progress=seconds(s.front);ready=true;measure()
   if(stillMode){
    play.hidden=true;bar.step='any'
    loadMessage.textContent='此设备使用八格静帧。'
   }else loadMessage.textContent='站台已打开。'
   for(const b of [entry,near,finder])b.disabled=false
   s.moving=false
   try{render(compact?1150000:1850000)}catch(e){fallback(e);return}
   root.classList.add('set')
   sync()
 }
 async function fallback(error){
   if(signal.aborted||rendering)return
   stopTrain();ready=false;rendering=true
   if(camera)camera.destroy()
   camera=null
   try{
     if(stillMode)throw error
     install(await StationStills.stock(cv,signal))
     if(!ready&&!signal.aborted)throw error
   }catch{
     if(signal.aborted)return
     root.classList.remove('set');tools.hidden=true
     document.body.classList.remove('mzd-hidden');mast.inert=false
     copy.hidden=next.hidden=false;print.hidden=mark.hidden=true
     finder.hidden=near.hidden=true
     entry.disabled=false;entry.hidden=true
     msg.textContent='这一页只冲出了一张。再往后翻，是伊豆的夜晚。'
   }finally{rendering=false}
 }
 measure()
 Promise.all([StationCamera.stock(cv,signal,compact),book.ready])
  .then(([driver])=>install(driver)).catch(fallback)
 return {
  key:keyboard,
  pause(v){paused=v;before=0;sync();wake()},
  suspend(v){suspended=v;before=0;if(!v)wake()},
  destroy(){
   cancelAnimationFrame(request);clearTimeout(prompt)
   if(ready)journey.platform={key:prior?.id,front:s.front,pose:Object.fromEntries(Object.keys(prime).map(k=>[k,s[k]]))}
   camera?.destroy();camera=null;ready=false;pointers.clear()
   document.body.classList.remove('mzd-hidden');mast.inert=false
  }
 }
}
