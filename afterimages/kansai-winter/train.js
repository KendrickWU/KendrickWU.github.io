import { $, $$, reduced, picture, label, button } from './catalog.js'
import { clamp, ease, mix, smooth, pose, framePoint, offsetPlane, inGlass } from './optics.js'
import { Paper } from './paper.js'
import { Lumen } from './lumen.js'
import { Quartz } from './quartz.js'
import { Frost } from './frost.js'
import { coat, rect } from './media.js'

const firstExposure=2.883
const terminal=9.6
// Keep the choice in memory only. A new tab or reload reassesses its compositor.
let useNativeFilm=false
const asLabel=(b,msg)=>{b.setAttribute('aria-label',msg);b.title=msg}
function setUse(el,name){$('use',el).setAttribute('href','#i-'+name)}
const initials={x:0,y:0,zoom:1,clock:0,trainSecond:-2.18,drift:0,wet:0,memory:0,wipe:null,ink:0}
export function mountTrain(ctx){
 const root=$('#window'),bed=$('#train-view'),finder=$('#camera'),play=$('#move-time'),bar=$('#time')
 const cover=$('#cover-copy'),book=$('#book'),swap=$('#wipe'),actions=$('#viewfinder')
 const portal=$('#to-crossing'),cut=$('#crossing')
 const {signal}=ctx,events={signal}
 const on=(el,type,fn,opts={})=>el.addEventListener(type,fn,{...opts,signal})
 const click=(q,fn)=>button($(q),fn,signal)
 let cv=$('#carriage'),driver=null,plates=null,view=null,lastPaint=0,tick=0,last=0,notice=0
 let meshBytes=null,stall=0,printing=false
 let ritual=null,ritualPending=null,oldFocus=null,headerPause=null
 let quality=0,driverChanging=false,moveUntil=0
 let live=false,paused=ctx.paused,stop=false,hold=false,dirty=true,pending=null
 let x=0,y=0,zoom=1,shots=0,grab=null,brushing=false,gesture=null,summer=false,flick=0
 let opened=false,clearFrame=false,wiped=null,guide=0,changed=false,inkPen=null,w=1,h=1
 const t={...initials,...ctx.journey.train}
 const head={x:0,y:0,z:1}
 const wake=()=>{dirty=true;if(!tick&&live&&!stop&&!ritual?.isOpen()&&!signal.aborted)tick=requestAnimationFrame(paint)}
 function crossingActive(yes){
  last=0
  root.classList.toggle('at-crossing',yes)
  portal.setAttribute('aria-expanded',String(yes))
  if(yes){
   cancelAnimationFrame(tick);tick=0
   headerPause=$('#pause').hidden
   $('#pause').hidden=true
  }else $('#pause').hidden=!!headerPause
  bed.toggleAttribute('inert',yes)
  cover.toggleAttribute('inert',yes||opened)
  book.toggleAttribute('inert',yes||opened)
  finder.toggleAttribute('inert',yes||clearFrame)
  portal.toggleAttribute('inert',yes)
  actions.toggleAttribute('inert',yes||opened)
  ctx.header.toggleAttribute('inert',opened&&!yes)
  document.body.classList.toggle('finder',opened&&!yes)
  if(!yes)wake()
 }
 async function enterRitual(){
  if(summer||brushing||wiped||printing||!portal||signal.aborted||ritual?.isOpen()||ritualPending)return
  oldFocus=document.activeElement
  portal.setAttribute('aria-busy','true')
  try{
   if(!ritual){
    ritualPending=import('./crossing/scene.js')
    const {ritual:create}=await ritualPending
    if(signal.aborted)return
    ritual=create(cut,{ctx,show:crossingActive,
     launchFocus(el){el.focus({preventScroll:true})},
     restoreFocus(){const el=oldFocus?.isConnected?oldFocus:portal;el?.focus({preventScroll:true})}
    })
   }
   // A cut from the viewfinder retains its rail position. The open-window
   // entrance instead leaves room to observe the incoming light and rain.
   const hold=opened||paused||reduced.matches
   const f=opened?(-17.51+Math.max(0,t.trainSecond)*4.06+.339*Math.max(0,t.trainSecond)**2):null
   const shot=f==null?undefined:clamp(2.25+(f+12.831)/10.91,0,8.30)
   await ritual.open({time:shot,play:!hold})
  }catch(e){
   console.error('Crossing:',e)
   if(!signal.aborted)ctx.toast('道口还没亮。也可以从目录看完整短片。')
  }finally{ritualPending=null;portal.removeAttribute('aria-busy')}
 }
 function placeGate(c){
   if(!portal||!c)return
   const u=mix(.588,.516,c.narrow),v=.489
   const [x,y]=framePoint(c,u,v),X=clamp(x/c.w,.29,.80),Y=clamp(y/c.h,.365,.61)
   portal.style.setProperty('--gate-x',X*100+'%');portal.style.setProperty('--gate-y',Y*100+'%')
 }
 const stage=(fn)=>{
   if(live){fn();return}
   pending=fn
   $('#wait').hidden=false
 }
 function hints(text,ms=3200){
  const h=$('#cam-hint')
  h.textContent=text;h.classList.remove('away')
  clearTimeout(guide);guide=setTimeout(()=>h.classList.add('away'),ms)
 }
 function season(isSummer){
  summer=isSummer
  ctx.score.setScene(summer?'supper':'window')
  $('#replay').hidden=summer
  root.dataset.time=summer?'summer':'winter'
  $('#heading').textContent=summer?'七月还在':'窗外是冬天'
  $('#cover-line').textContent=summer?'又到伊豆热川。这次，旅馆不包饭。':'特意带了本书。后来一路都在看海。'
  $('#folio-name').textContent=summer?'伊豆热川　站台旧照':'纪伊半岛　冬日预写'
  $('#folio-month').textContent=summer?'07':'01'
  $('#wipe span').textContent=summer?'下车，去买晚饭':'擦开车窗'
  $('#back-winter').hidden=!summer
  $('#cam-swap').textContent=summer?'回冬天':'去七月'
  $('#cam-location').textContent=summer?'伊豆 · 七月旧照':'纪伊 · 冬日预写'
  $('#exposure').hidden=summer
  book.hidden=summer||opened
  if(opened)hints(summer?'拖动画面取景，试试不同焦距。':'先选一秒，再按快门。',3130)
  bed.setAttribute('aria-label',summer?'盛夏伊豆热川的站台镜子。镜中有轨道，也有海。':'冬日纪伊海岸的想象车厢，暮光、蓝布座椅、书和一罐咖啡。擦开车窗，可以看见伊豆的旧照。')
  syncPlay()
 }
 function syncPlay(){
  const moving=!paused&&!hold&&t.trainSecond<terminal
  setUse(play,moving?'pause':'play')
  asLabel(play,moving?'暂停会车':'播放会车')
  bar.value=String(Math.round(100*clamp(t.trainSecond,0,terminal)))
  bar.style.setProperty('--position',100*Math.max(t.trainSecond,0)/terminal+'%')
  const text=t.trainSecond<2.27?'列车将至':t.trainSecond<3.63?'车头经过':t.trainSecond<7.81?'隔窗相望':'列车驶远'
  bar.setAttribute('aria-valuetext',text)
 }
 function lens(v,exact=false){
  zoom=clamp(v,1,2.13)
  for(const el of $$('#lens button'))el.setAttribute('aria-pressed',String(Math.abs(Number(el.dataset.lens)-zoom)<.04))
  if(exact||reduced.matches)t.zoom=zoom
  wake()
 }
 function cleanFrame(hidden){
  clearFrame=!!hidden
  finder.classList.toggle('quiet-frame',clearFrame)
  finder.toggleAttribute('inert',clearFrame)
  if(clearFrame&&document.activeElement!==document.body)document.activeElement?.blur?.()
 }
 function setFinder(next){
  if(next===opened)return
  cleanFrame(false)
  opened=next
  finder.hidden=!opened
  root.classList.toggle('optical',opened)
  ctx.header.toggleAttribute('inert',opened)
  cover.toggleAttribute('inert',opened)
  book.toggleAttribute('inert',opened)
  book.hidden=summer||opened
  document.body.classList.toggle('finder',opened)
  grab=gesture=null
  x=0;y=0;head.x=head.y=0;moveUntil=0
  lens(1,true)
  if(opened){
   if(!summer){
    if(t.trainSecond<2.25||t.trainSecond>7.83)t.trainSecond=firstExposure
    hold=true
   }
   hints(summer?'拖动画面取景，试试不同焦距。':'拖动时间线选一秒，轻触画面藏起取景框。',4300)
   $('#shutter').focus({preventScroll:true})
  }else{
   hold=false
   if(!paused&&t.trainSecond<0)t.trainSecond=0
   actions.focus({preventScroll:true})
  }
  syncPlay();wake()
 }
 function setTrain(time){
  t.trainSecond=clamp(time,0,terminal)
  hold=true;syncPlay();wake()
 }
 function replay(){
  // Only rewind the train. Keep the glass, head position, focal length, film,
  // and this frame's camera geometry. A second tap restarts the same lead-in.
  if(summer||wiped||brushing||printing||signal.aborted)return
  t.trainSecond=1.13
  hold=false;last=0;stall=0
  if(paused)ctx.pause(false)
  if(opened)$('#cam-hint').classList.add('away')
  syncPlay();wake()
 }
 function move(){
  if(t.trainSecond>=terminal-.02){replay();return}
  else if(hold||paused){hold=false;ctx.pause(false)}
  else hold=true
  syncPlay();wake()
 }
 const getPoint=e=>{
  const r=bed.getBoundingClientRect()
  return [clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)]
 }
 function pen(a,b){
  if(!inkPen)inkPen=new Frost()
  if(!brushing){
    inkPen.reset(cv.width,cv.height);t.wipe=inkPen.bitmap;t.wet=.61;brushing=true
  }
  inkPen.add(a,b);t.ink=inkPen.serial
  wake()
 }
 function shift(next){
  if(wiped||next===summer)return
  const u=next?1:0
  x=y=0
  if(reduced.matches){
   t.memory=u;t.wipe=null;t.wet=0;brushing=false
   t.x=t.y=0;season(next);wake();return
  }
  if(opened){lens(1,true);t.x=t.y=0}
  const c=view||pose(cv.width,cv.height,t)
  const o=framePoint(c,mix(.62,.477,c.narrow),.458)
  const centre=[clamp(o[0]/c.w,.469,.714),clamp(o[1]/c.h,.31,.63)]
  if(next&&!brushing){
    pen(centre[0]-.147,centre[1]-.059)
  }
  wiped={next,at:performance.now(),duration:next?1370:752,centre,swapped:false}
  if(!opened)root.classList.add('fading')
  wake()
 }
 function wipeStep(ms){
  if(!wiped)return false
  const {at,duration,next,centre}=wiped
  const u=clamp((ms-at)/duration)
  if(next&&inkPen){
    inkPen.stroke(u,view?.narrow||0,centre)
    t.ink=inkPen.serial
  }
  const alpha=next?smooth(.473,1,u):1-smooth(.083,.933,u)
  t.memory=alpha;t.wet=next?.986*(1-smooth(.37,.96,u)):.62*Math.sin(u*Math.PI)
  if(!wiped.swapped&&u>.596){
    season(next);wiped.swapped=true
    root.classList.remove('fading')
  }
  if(u===1){
    t.memory=next?1:0;t.wipe=null;t.wet=0
    wiped=null;brushing=false
    if(!summer&&t.trainSecond>=terminal)t.trainSecond=-1.58
    if(opened&&!summer){t.trainSecond=firstExposure;hold=true}
    syncPlay()
  }
  return true
 }
 function down(e){
  if(!live||e.button!==0||!e.isPrimary||wiped)return
  const [a,b]=getPoint(e)
  const pane=inGlass(view,a*view.w,b*view.h)
  bed.setPointerCapture(e.pointerId)
  grab={id:e.pointerId,x:a,y:b,headX:x,headY:y,pane,delta:0}
  if(pane&&!opened&&!summer)pen(a,b)
 }
 function drag(e){
  if(!live||wiped||!e.isPrimary)return
  const [a,b]=getPoint(e)
  if(grab&&grab.id===e.pointerId){
   const da=a-grab.x,db=b-grab.y
   grab.delta=Math.max(grab.delta,Math.hypot(da,db))
   if(brushing){pen(a,b);return}
   x=clamp(grab.headX-da*(opened?3.19:2.51),-1,1)
   y=clamp(grab.headY-db*3.51,-1,1)
   if(opened)$('#cam-hint').classList.add('away')
   moveUntil=performance.now()+120
   wake()
  }else if(!opened&&!brushing&&!reduced.matches&&e.pointerType==='mouse'&&driver?.label==='gl'){
   x=(a-.5)*1.07;y=(b-.5)*.84;wake()
  }
 }
 function up(e){
  if(!grab||grab.id!==e.pointerId)return
  if(brushing)shift(true)
  else if(opened&&grab.delta<.009&&!wiped)cleanFrame(!clearFrame)
  else if(!opened&&summer&&grab.pane&&grab.delta<.012)ctx.go('supper')
  grab=null
 }
 function cancel(e){
  if(!grab||e.pointerId!==grab.id)return
  grab=null
  if(brushing&&!wiped){brushing=false;t.wipe=null;t.wet=0;wake()}
 }
 function adapt(q=0){
  if(!driver)return
  if(typeof q!=="number")q=0
  quality=q
  const r=bed.getBoundingClientRect();w=Math.max(1,Math.round(r.width));h=Math.max(1,Math.round(r.height))
  const dev=Math.max(1,devicePixelRatio||1)
  const area=driver.label==='gl'?(w<650?1780000:2610000):driver.label==='quartz'?(q===2?315000:q===1?736000:w<650?1295000:1680000):974000
  const native=Math.min(dev,2.38,Math.sqrt(area/(w*h)))
  const film=driver.label==='quartz'?Math.max(area,Math.min(2430000,(320*1048576-driver.bank.p-6*1048576)/29)):driver.label==='gl'?3260000:1480000
  const scale=q===3?Math.max(native,Math.min(2260/Math.max(w,h),Math.sqrt(film/(w*h)))):native
  const cols=Math.max(1,Math.round(w*scale)),rows=Math.max(1,Math.round(h*scale))
  if(cv.width!==cols||cv.height!==rows){cv.width=cols;cv.height=rows}
  if(inkPen&&brushing&&!wiped)inkPen.reset(cols,rows)
  if(!driverChanging)wake()
 }
 function placeBook(c){
  if(opened||summer){book.hidden=true;return}
  const p=offsetPlane(c,.4576,.6786,'sill')
  const x=p[0]/c.w,y=p[1]/c.h
  const rw=Math.min(172,Math.max(60,.073*w/c.crop[2])),rh=Math.max(42,.047*h/c.crop[3])
  book.style.left=x*100+'%';book.style.top=y*100+'%'
  book.style.width=rw+'px';book.style.height=rh+'px'
  book.hidden=x<.055||x>.93||y<.11||y>.86
 }
 function freshCanvas(){
  const alt=document.createElement('canvas')
  alt.className=cv.className;alt.id=cv.id;alt.setAttribute('aria-hidden','true')
  cv.replaceWith(alt);cv.width=cv.height=1;cv=alt
 }
 function switchPaper(error){
  console.warn('Using the paper print of the same scene:',error.message||error)
  driver?.destroy?.(true)
  freshCanvas()
  driver=new Paper(cv,plates);driver.label='paper'
  cv.dataset.driver=driver.label;adapt()
 }
 async function switchNative(){
  // Some browsers mask a software GL device. Treat consecutive, independently
  // observed slow display frames, not a browser name, as the signal to move to CPU.
  const alt=document.createElement('canvas'),old=driver
  alt.className=cv.className;alt.id=cv.id;alt.setAttribute('aria-hidden','true')
  live=false
  try{
    const next=await Quartz.build(alt,plates,meshBytes,signal)
    if(signal.aborted){next.destroy();return}
    old.destroy(true);cv.replaceWith(alt)
    cv.width=cv.height=1;cv=alt;driver=next;cv.dataset.driver='quartz'
    useNativeFilm=true
  }catch(e){
    if(signal.aborted)return
    switchPaper(e)
  }
  last=0;live=true;stall=0
  adapt();pending?.();pending=null
 }
 function paint(ms){
  tick=0
  if(!live||stop||ritual?.isOpen()||signal.aborted||document.hidden||printing)return
  const d=last?clamp((ms-last)/1000,0,.23):0
  if(driver.label==='gl'&&shots>1&&last&&!hold&&!paused&&!printing&&!brushing&&!wiped&&!summer){
    stall=ms-last>111?stall+1:Math.max(0,stall-1)
    if(stall>=3){switchNative();return}
  }
  const waiting=(paused||hold||summer||brushing)&&!wiped
  const changing=Math.abs(t.x-x)+Math.abs(t.y-y)+Math.abs(t.zoom-zoom)>.0008
  const software=driver.label==='quartz'
  const goal=driver.label==='paper'?16:wiped||changing||brushing?60:railActive()?60:30
  if(!dirty&&!changing&&!wiped&&last&&ms-last<998/goal&&!(software&&quality===2)){
    if(!waiting)tick=requestAnimationFrame(paint)
    return
  }
  last=ms
  if(!paused&&!hold&&!summer&&!brushing&&!wiped){
    t.clock+=d;t.trainSecond=Math.min(terminal,t.trainSecond+d)
    if(opened)syncPlay()
  }
  if(!brushing&&!wiped){
   const amt=reduced.matches||!changed?1:1-Math.exp(-Math.min(.22,Math.max(.002,d))*(software?15.93:9.82))
   t.x=approach(t.x,x,amt);t.y=approach(t.y,y,amt)
   t.zoom=approach(t.zoom,zoom,amt)
  }
  wipeStep(ms)
  t.drift=0
  t.paused=paused||hold
  if(software&&!brushing&&!wiped){
    const mode=(changing||moveUntil>ms&&!!grab)&&!reduced.matches?2:railActive()&&!t.paused&&!summer?1:0
    if(quality!==mode){driverChanging=true;adapt(mode);driverChanging=false}
  }
  const p=driver
  try{
    view=driver.render(t)
  }catch(e){
    if(p.label!=='paper'){
     switchPaper(e);view=driver.render(t)
    }else{live=false;showRetry();return}
  }
  if(!changed||dirty||changing){placeBook(view);placeGate(view)}
  dirty=false;changed=true;shots++;lastPaint=ms
  if(shots===1)root.classList.add('loaded')
  if((!hold&&!paused&&!summer&&!brushing)||changing||wiped||software&&quality===2&&!brushing)tick=requestAnimationFrame(paint)
 }
 function approach(n,to,k){return Math.abs(to-n)<.00035?to:n+(to-n)*k}
 function railActive(){return t.trainSecond>1.84&&t.trainSecond<8.33}
 function capture(){
  if(!driver||!live||wiped||printing)return
  if(clearFrame)cleanFrame(false)
  hold=true;syncPlay()
  // Held frames at native detail. The eye, shutter time, reflection and water
  // phase are exactly those displayed. Only the sampling rate changes.
  printing=true
  driverChanging=true;adapt(3);driverChanging=false
  try{view=driver.render({...t,paused:true,print:true})}
  catch(e){
   driverChanging=true;adapt(0);driverChanging=false
   try{view=driver.render(t)}catch{printing=false;ctx.toast('暂时无法取景，请再试一次。');return}
  }
  const credit=summer?'吴洪帆原摄 · 伊豆旧照与三维车厢合成':'三维车厢与列车 · AI 生成远景 · 场景取景，非实拍'
  const caption=summer?'七月的镜子':t.trainSecond>2.159&&t.trainSecond<7.86?'会车':'靠海的座位'
  ctx.print(cv,{credit,caption,rail:summer?null:Math.round(t.trainSecond*1000)/1000}).finally(()=>{
   printing=false
   if(signal.aborted||!driver)return
   // Leave the print-resolution frame up behind the contact sheet until motion resumes.
   if(quality===3){
     if(driver.label==='quartz')quality=2
     else{driverChanging=true;adapt(0);driverChanging=false;view=driver.render(t)}
   }
   wake()
  })
 }
 function bookClose(){
  ctx.leaf('<figure class="book-plate"><img src="./images/openbook.webp" alt="暮色里的书、车票、铅笔和一罐咖啡，三维静物特写"></figure><article class="book-text"><small>夹在书里的纸条　／　冬日预写</small><h2>明天开始看</h2>'+
  '<p>靠海这一侧有个坏处，书一摊开，就要抬一次头。再低头，又得从这一段的开头看起。</p>'+
  '<p>索性拿车票当书签。回去以后，翻到这里，就知道是哪天的海。</p>'+
  '<a href="#juso" class="rule">去十三住几天'+label('next','arrow')+'</a></article>','book-leaf',el=>{
    $('#leaf').dataset.memory=summer?'summer':'winter'
  })
 }
 function showRetry(){
  root.classList.remove('loaded')
  $('#wait').hidden=true
  ctx.leaf('<small>暂时只看到封面</small><h2>有一部分影像没加载完。</h2><p class="fine">可以重试一次，或先去读伊豆那页。</p><button id="retry" class="rule">重试</button>　<a href="#supper">去伊豆</a>','',el=>{
   $('#retry',el).onclick=()=>{ctx.close();start()}
  })
 }
 async function start(){
  try{
   const bytes=fetch('./images/cabin.bin',{signal}).then(r=>r.ok?r.arrayBuffer():null).catch(()=>null)
   const images=Object.entries(coat).filter(([key])=>key!=='openbook')
   const data=await Promise.all(images.map(async([key,src])=>[key,await picture(src,['sea','compartment','opposite','sill'].includes(key)?'high':'auto',signal)]))
   const mesh=await bytes
   if(signal.aborted)return
   meshBytes=mesh
   plates={...Object.fromEntries(data),rect}
   try{
    if(!mesh)throw new Error('No mesh')
    if(useNativeFilm)throw new Error('CPU optics')
    driver=new Lumen(cv,plates,mesh)
    cv.dataset.driver=driver.label
   }catch(e){
    try{
      if(!mesh)throw e
      freshCanvas()
      driver=await Quartz.build(cv,plates,mesh,signal)
      if(signal.aborted){driver.destroy();return}
      cv.dataset.driver=driver.label
    }catch(err){
      if(signal.aborted)return
      switchPaper(err)
    }
   }
   live=true;shots=0;adapt()
   let first=performance.now()
   if(stop||document.hidden)wake();else{cancelAnimationFrame(tick);paint(first)}
   $('#wait').hidden=true
   pending?.();pending=null
  }catch(e){
   if(signal.aborted)return
   console.error('Train:',e);showRetry()
  }
 }
 function keyboard(e){
  if(ritual?.isOpen())return ritual.key(e)
  if(!live)return false
  if(opened&&(e.key.toLowerCase()==='h'||clearFrame&&['Escape','Tab'].includes(e.key))){
   cleanFrame(!clearFrame);if(!clearFrame)$('#shutter').focus({preventScroll:true});return true
  }
  if(e.key.toLowerCase()==='r'&&!summer){if(!e.repeat)replay();return true}
  if(e.key.toLowerCase()==='c'){setFinder(!opened);return true}
  if(e.key==='Escape'&&opened){setFinder(false);return true}
  if(e.key==='Escape'&&summer){shift(false);return true}
  if(e.key===' '&&opened){capture();return true}
  if(opened&&['1','2','3'].includes(e.key)){lens([1,1.49,2.13][+e.key-1]);return true}
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){x=clamp(x+(e.key==='ArrowRight'?.259:-.259),-1,1);wake();return true}
  if(e.key==='ArrowUp'||e.key==='ArrowDown'){y=clamp(y+(e.key==='ArrowDown'?.26:-.26),-1,1);wake();return true}
  return false
 }
 function suspend(v){
  stop=v;last=0
  ritual?.suspend(v)
  if(stop){cancelAnimationFrame(tick);tick=0}
  else wake()
 }
 function destroy(){
  ritual?.dispose();ritual=null
  clearTimeout(guide);cancelAnimationFrame(tick);size.disconnect()
  ctx.journey.train={clock:t.clock,trainSecond:t.trainSecond,memory:summer?1:0}
  live=false
  root.classList.remove('optical','loaded','fading')
  cleanFrame(false);finder.hidden=true;cover.removeAttribute('inert');book.removeAttribute('inert')
  driver?.destroy?.(true);inkPen?.close()
  const replacement=document.createElement('canvas')
  replacement.id='carriage';replacement.className='full';replacement.setAttribute('aria-hidden','true')
  cv.replaceWith(replacement);cv.width=cv.height=1
  driver=plates=meshBytes=null
 }
 const size=new ResizeObserver(adapt);size.observe(bed)
 season(t.memory>.5)
 click('#wipe',()=>stage(()=>summer?ctx.go('supper'):shift(true)))
 click('#back-winter',()=>shift(false))
 click('#replay',()=>stage(replay));click('#replay-frame',()=>stage(replay))
 click('#book',bookClose)
 if(portal&&cut)on(portal,'click',enterRitual)
 click('#viewfinder',()=>stage(()=>setFinder(true)))
 click('#cam-back',()=>setFinder(false))
 click('#cam-swap',()=>shift(!summer))
 click('#shutter',capture);click('#move-time',move)
 click('#meet',()=>{setTrain(firstExposure);hints('这一刻，隔壁的车也靠着海。',2190)})
 for(const el of $$('#lens button'))button(el,()=>lens(+el.dataset.lens),signal)
 on(bar,'input',()=>{setTrain(+bar.value/100);$('#cam-hint').classList.add('away')})
 on(bed,'pointerdown',down);on(bed,'pointermove',drag);on(bed,'pointerup',up)
 on(bed,'pointercancel',cancel);on(bed,'lostpointercapture',cancel)
 on(bed,'pointerleave',()=>{if(!grab&&!opened&&!wiped){x=y=0;wake()}})
 on(bed,'wheel',ev=>{
  if(!opened||ev.ctrlKey)return
  ev.preventDefault()
  const curr=zoom<1.34?0:zoom<1.79?1:2
  if(performance.now()-flick<181)return
  lens([1,1.49,2.13][clamp(curr+(ev.deltaY<0?1:-1),0,2)])
  flick=performance.now()
 },{passive:false})
 start()
 return {pause(v){if(ritual?.isOpen())ritual.pause(v);else {paused=v;syncPlay();wake()}},suspend,key:keyboard,destroy}
}
