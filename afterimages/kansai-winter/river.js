import { $, $$, button, parts, label, asset, picture, reduced, two } from './catalog.js'
import { clamp } from './optics.js'
import { RiverCamera,placeBird,aperture } from './river-camera.js'
import { Fold,projector } from './joinery.js'

const next=label('next','arrow'),back=label('back','back')
const viewFinder=label('frame'),quiet=label('focus')
const seconds=v=>two(Math.floor(Math.round(v*324)/60))+' : '+two(Math.round(v*324)%60)
const birdIcon='<svg viewBox="0 0 100 82" fill="none" aria-hidden="true"><path fill="#ddcab6" d="M0 20l9-10 22 29 5-38 17 49 42-29-32 38-22 16z"/><path fill="#e3a574" d="M30 39l11 36 11-25-10-7-10 17z"/><path fill="#f8ecdf" d="M9 10l28 33 5-1 11 8-22-11-18-19-13-1zM53 50l42-29-25 24-29 30z"/><path fill="#a98874" d="M38 35l-2-34 16 48z"/></svg>'
const html=`
<section id="kamo" class="full" data-place="front" aria-labelledby="k-head">
 <figure class="k-mat" id="k-glass" role="img" aria-label="鸭川的西岸，木房子的灯已经全亮了。">
   <img id="k-seed" alt="" src="./images/ponto.webp" fetchpriority="high" draggable="false">
   <canvas id="k-frame"></canvas>
 </figure>
 <div id="k-shade" class="full" aria-hidden="true"></div>
 <div class="k-glint" aria-hidden="true">${birdIcon}</div>
 <div id="k-front">
    <article class="k-letter">
     <button type="button" class="k-tag" id="k-camefrom">京都　鸭川　／　摄影 · Y. T. Michellis</button>
     <h1 id="k-head" tabindex="-1">五分二十四秒</h1>
     <div id="k-text">
      <p>四月，鸭川边的两张照片。</p>
      <p>相隔这么久，够我走上一小段。</p>
     </div>
     <div class="k-enter">
       <button type="button" class="rule" id="k-motion" disabled><span>去河边散步</span>${next}</button>
       <button type="button" id="k-take" disabled>拾起纸鹤</button>
     </div>
    </article>
    <div class="k-foot">
      <button type="button" id="k-camera" disabled>${viewFinder}取景</button>
      <button type="button" id="k-skip">第二张照片${next}</button>
      <a href="#platform" id="k-road">回到海边${next}</a>
    </div>
 </div>
 <div id="k-leaves" hidden>
   <div class="k-margin">
     <button id="k-info" type="button" class="k-tag">鸭川　／　三维折页</button>
     <p id="k-thought" aria-live="polite"></p>
   </div>
   <div class="k-row">
     <div class="k-position">
       <button id="k-walk" type="button">停一停</button>
       <div class="k-measure">
         <i class="k-minute" aria-hidden="true">00 : 00</i>
         <input aria-label="走过五分二十四秒" min="0" max="3240" step="1" id="k-track" value="0" type="range">
         <small>05 : 24</small>
       </div>
       <button id="k-end" class="rule" type="button">第二张照片${next}</button>
     </div>
     <div class="k-options">
       <button type="button" id="k-cross">${back}桥上</button>
       <button type="button" id="k-scale">从高处看</button>
       <button type="button" id="k-delay">慢慢走</button>
       <button type="button" id="k-matte">${viewFinder}取景</button>
     </div>
   </div>
 </div>
 <div class="k-finder full" hidden>
   <div class="k-lid"><button type="button" id="k-close">${back}收起</button>
       <button type="button" id="k-clear">${quiet}净画面</button></div>
   <div class="k-iris"><button type="button" id="k-zoom">1 ×</button>
       <button type="button" id="k-snap" aria-label="按下快门"><i></i></button>
       <button type="button" id="k-set">只看原片</button></div>
   <div id="k-tips" aria-live="polite"></div>
 </div>
 <div id="k-late" role="status" hidden>正在翻页</div>
 <div id="k-error" hidden><button type="button" id="k-try">重试</button><a href="#platform">回到海边</a></div>
</section>`
const lensText=[
  ['松原桥畔','鸭川，木楼的灯映在河畔，桥栏上有一只纸鹤。'],
  ['五条桥畔','从亮着白光的树下望去，水面已经全蓝了。'],
  ['折页 · 近','红围巾背着相机，从纸桥走到逐渐亮灯的水边。'],
  ['折页 · 远','从上面看，桥与楼之间亮着一小段路。']
]
const notes=()=>'<small>京都　／　鸭川的两张相片</small><h2>两座楼的名字，合起来有两只鹤。</h2>'+
 '<p>在第一张照片里，我认出了「鮒鶴」层叠的檐口。隔了一阵子，在第二张里，又看见了「鶴清」。我便折了一只，放在桥栏上。</p>'+
 '<p>从前写热川时，望着片濑川，会想起鸭川。这一页，反过来走一次。</p>'+
 '<p class="fine">原片由 Yiannis Theologos Michellis 拍于 2017 年 4 月 9 日。五分二十四秒来自两份相机记录之差。我们不能知道摄影者在中间做了什么，也没有把它当作实际步行时间。两处辨认依据楼形与街区位置，非摄影者说明。</p>'+
 '<p class="fine">桥栏、纸鹤及水面细微的动作是添的。取景时可切换原片。折页是按京都市三维城市数据另外建造的桌上小景，不是当年的实拍。人物与路程都出于想象。</p>'+
 '<a class="rule" href="./credits.html#kamo" target="_blank" rel="noopener noreferrer">查阅照片、城市模型与地名</a>'
const moved=()=>'<small>鸭川　／　一个地名</small><h2>「五条」往南走了一段。</h2>'+
 '<p>沿着河，从松原走到五条。起身时站的地方，过去也叫五条。</p>'+
 '<p>按京都市记下的一种说法，旧时的五条大路就在如今的松原通。后来往南另架了桥，五条的名字也跟着去了。</p>'+
 '<p>在奈良走出站，还能遇到一次搬家。那一回，挪的是老站舍留下来的主体。</p>'+
 '<a class="rule" href="#nara">去车站找钟'+next+'</a>'+
 '<p class="fine"><a href="https://ja.kyoto.travel/kiyomori/detail/073.html" target="_blank" rel="noopener noreferrer">京都市　五条大橋的沿革</a></p>'

const paper=k=>k==='walk'||k==='atlas'
const about=k=>k==='front'?0:k==='back'?1:k==='walk'?2:3
const prepareFrame=(k,w,h)=>({
    bank:k==='back'?1:0,
    x:paper(k)?0:k==='front'?(w/h<.91?.348:.414):(w/h<.91?.225:.492),
    y:paper(k)?0:k==='front'?.652:.483,
    shoulder:0,rise:0,zoom:paper(k)?k==='walk'?1.38:1.023:1,
    follow:true,way:1,lean:0,lift:0,rail:true
})
export function mountRiver(ctx){
 const {signal,main,journey}=ctx
 main.innerHTML=html
 const root=$('#kamo'),glass=$('#k-glass'),cv=$('#k-frame'),seed=$('#k-seed'),g=$('.k-glint')
 const lane=$('#k-leaves'),front=$('#k-front'),head=$('#k-head'),text=$('#k-text'),fact=$('#k-camefrom')
 const enter=$('#k-motion'),take=$('#k-take'),skip=$('#k-skip'),stop=$('#k-walk'),end=$('#k-end')
 const shutter=$('#k-snap'),close=$('#k-close'),hush=$('#k-clear'),zoom=$('#k-zoom'),scope=$('#k-set')
 const camera=$('#k-camera'),matte=$('#k-matte'),finder=$('.k-finder'),turn=$('#k-late'),oops=$('#k-error')
 const hint=$('#k-thought'),tips=$('#k-tips'),rewind=$('#k-cross'),wide=$('#k-scale'),slow=$('#k-delay')
 const slider=$('#k-track'),clock=$('.k-minute'),stamp=$('#k-info')
 const press=(el,fn)=>button(el,fn,signal)
 const listen=(el,name,fn,opt={})=>el.addEventListener(name,fn,{...opt,signal})
 const buffer=document.createElement('canvas')
 const first=journey.bank||'front'
 let lens=null,selection=0,version=0,paused=ctx.paused,hidden=false,ready=false,opening=false,exposing=false
 let shooting=false,quiet=false,flat=false,plate=null,k=first
 let v={p:journey.bankP||0,clock:1.991,taken:!!journey.crane,...prepareFrame(k,glass.clientWidth,glass.clientHeight)}
 let moving=false,long=false,prior=0,last=0,loop=0,settle=0,anim=0,feel=0,fade=0,drag=null
 let cue='!',lastPress=-501,minimum=0,again=()=>{}
 const awake=()=>!signal.aborted&&ready&&!hidden&&!opening&&!exposing
 const permitted=()=>awake()&&!shooting
 const locked=()=>ready&&!paused&&paper(k)&&moving&&v.p<1
 const ratio=()=>glass.clientWidth/Math.max(1,glass.clientHeight)
 function lightbox(){ctx.leaf(notes(),'k-right')}
 function clarity(){
    const a=glass.clientWidth,b=glass.clientHeight
    return paper(k)?projector(lens.g,lens.track,v,a,b).clip:aperture(a,b,v)
 }
 function refocus(preserve=false){
    const old=v.rail
    Object.assign(v,prepareFrame(k,glass.clientWidth,glass.clientHeight))
    if(preserve)v.rail=old
 }
 function face(){
   if(!paper(k))return
   const t=clamp(v.p)
   const secs=Math.round(324*t)
   slider.value=String(Math.round(t*3240))
   slider.style.setProperty('--done',(100*t).toFixed(3)+'%')
   const age=seconds(t)
   if(clock.textContent!==age){
     clock.textContent=age
     slider.setAttribute('aria-valuetext',Math.floor(secs/60)+'分'+secs%60+'秒')
   }
   const utter=t<.044?(v.taken?'纸鹤装进了挎包。':'桥上还有一点日光。'):
               t>.947?'这边的屋子，也有一个鹤字。':
               t>.285&&t<.381?'刚才那个人，已经走出画面了。':
               t>.515&&t<.657?'天还没黑，灯先亮了。':''
   if(cue!==utter){hint.textContent=cue=utter}
   const cap=t>=1?'再走一回':locked()?'停一停':'接着走'
   if(stop.textContent!==cap)stop.textContent=cap
   scope.textContent=locked()?'停一停':'接着走'
   journey.bankP=t
 }
 function readyState(){
   const active=paper(k),possible=!!lens&&!lens.blocked
   root.dataset.place=k
   root.classList.toggle('k-fold',active)
   lane.hidden=!active;front.hidden=active
   const [title,alt]=lensText[about(k)]
   glass.setAttribute('aria-label',k==='front'&&(flat||v.taken||!possible||!v.rail)?'鸭川，木楼的灯映在河畔。':alt)
   fact.textContent='京都　鸭川　／　摄影 · Y. T. Michellis'
   if(!active){
     const east=k==='back'
     head.textContent=east?'到对岸以后':'五分二十四秒'
     const words=east?
       [journey.seenFold?'从纸上抬起头，天已经全黑了。':'相机又响了一次。',v.taken?'第一幢楼叫鮒鶴。\n第二幢，叫鶴清。':'树下是四月的白花。\n对岸是亮着灯的鶴清。']:
       v.taken?['桥上捡到一只纸鹤。','往前走，看它还认不认得家。']:
       ['四月，鸭川边的两张照片。','相隔这么久，够我走上一小段。']
     text.replaceChildren(...words.map(a=>parts('p',{text:a})))
     $('span',enter).textContent=east?'五条，搬过的地名':v.taken?'带着它往前走':'去河边散步'
     take.textContent=east?'回到桥上':v.taken?'放回桥上':'拾起纸鹤'
     take.hidden=!east&&!possible
     skip.innerHTML=east?'再走一遍'+next:'第二张照片'+next
     scope.textContent=flat?'看预写':'只看原片'
     scope.hidden=!possible
   }else{
     stamp.textContent='鸭川　／　三维折页　'+(k==='walk'?'近':'远')
     wide.textContent=k==='walk'?'从高处看':'回到河岸'
     slow.textContent=long?'快一点':'慢慢走'
     slow.setAttribute('aria-label',long?'改为三十九秒走完':'用五分二十四秒慢慢走')
     scope.hidden=false;face()
   }
   for(const el of $$('.k-enter button,#k-camera,#k-matte,#k-leaves button,.k-finder button,#k-track',root))el.disabled=!ready||exposing||opening
   skip.disabled=opening||exposing;zoom.textContent=v.zoom.toFixed(1).replace(/\.0$/,'')+' ×'
 }
 function measure(band){
   const w=glass.clientWidth,h=glass.clientHeight
   if(w<2||h<2)return null
   const slim=innerWidth<680||!!(navigator.deviceMemory&&navigator.deviceMemory<=4)
   const area=band?paper(k)?slim?238000:487000:slim?313000:535000:slim?1250000:2730000
   const dpr=Math.min(Math.max(1,devicePixelRatio||1),Math.sqrt(area/(w*h)))
   return [Math.round(w*dpr),Math.round(h*dpr)]
 }
 function freeze(){
   ++version;cancelAnimationFrame(loop);loop=0;cancelAnimationFrame(anim);anim=0;clearTimeout(settle);prior=last=0
 }
 function report(){
   if(window.notePaint)window.notePaint(...arguments)
 }
 async function render(band=false,top=null){
   if(!awake())return false
   const ticket=++version,gate=()=>awake()&&ticket===version
   const dims=measure(band)
   if(!dims)return false
   const [w,h]=dims,t0=performance.now(),active=paper(k),view={...v,fast:band}
   try{
     // A moving reflection never reduces the detail in a stationary roof.
     const partial=top!==null&&!active&&!flat&&cv.width===w&&cv.height===h&&buffer.width===w&&buffer.height===h
     const from=partial?Math.floor(h*top):0
     const ok=flat?originalFrame(buffer,w,h,view):
       await lens.draw(buffer,w,h,view,gate,band||partial?0:74000,from,partial)
     if(!ok||!gate())return false
     if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
     cv.getContext('2d',{alpha:false}).drawImage(buffer,0,from,w,h-from,0,from,w,h-from)
     if(!seed.hidden)seed.hidden=true
     if(!turn.hidden)turn.hidden=true
     const dt=performance.now()-t0
     if(band||partial){minimum=partial?Math.max(67,Math.min(400,dt*2.65)):Math.min(131,Math.max(28,minimum*.75+dt*.25))}
     report(t0,dt,{trainSecond:view.p*324},active?(band?'Folding':'Fold still'):partial?'Water':'Kamo')
     return true
   }catch(e){if(gate()){ctx.toast('这一页没有显影。请再试一次。');console.error(e)}return false}
 }
 function originalFrame(dst,w,h,view){
    if(!plate)return false
    if(dst.width!==w||dst.height!==h){dst.width=w;dst.height=h}
    const [x,y,a,b]=aperture(w,h,view),iw=plate.naturalWidth,ih=plate.naturalHeight,c=dst.getContext('2d',{alpha:false})
    c.imageSmoothingQuality='high';c.drawImage(plate,iw*x,ih*y,iw*a,ih*b,0,0,w,h)
    return true
 }
 function stream(ms){
    loop=0
    if(!awake()||paused||flat||drag||anim||lens.blocked||paper(k)&&!locked())return
    const tick=prior?Math.max(0,ms-prior):0;prior=ms
    v.clock+=Math.min(tick,244)*.001
    if(locked()){
       v.p=clamp(v.p+tick/(long?324000:39000))
       if(v.p>=1){moving=false;v.p=1;journey.seenFold=true;face();draw();return}
    }
    if(ms-last>=minimum){
       last=ms
       if(paper(k)){if(locked()){face();render(true)}}
       else{
          const crop=aperture(1,1/ratio(),v)
          const y=clamp(((k==='front'?.54:.478)-crop[1])/crop[3])
          if(y<.99)render(false,y)
       }
    }
    loop=requestAnimationFrame(stream)
 }
 function start(){
   if(loop)cancelAnimationFrame(loop)
   prior=last=0
   if(awake()&&!paused&&!drag&&!flat&&(!paper(k)||locked()))loop=requestAnimationFrame(stream)
 }
 function draw(fast=false){
   freeze()
   if(!awake())return
   const ticket=version
   anim=requestAnimationFrame(async()=>{
     anim=0;if(ticket!==version||!awake())return
     const promise=render(fast),request=version
     if(!await promise||request!==version||!awake())return
     if(fast&&!drag&&!locked())settle=setTimeout(()=>draw(),172)
     else if(!drag)start()
   })
 }
 function advisory(str,delay=3400){
   tips.textContent=str;clearTimeout(fade);tips.hidden=false
   fade=setTimeout(()=>{tips.hidden=true},delay)
 }
 async function change(nextPlace,progress,autoplay=false){
   if(signal.aborted||exposing)return
   const old=lens,serial=++selection
   const isMap=paper(nextPlace)
   freeze();ready=false;opening=true;flat=false;plate=null
   drag=null;moving=false;minimum=isMap?40:244
   const starts=()=>serial===selection&&!signal.aborted
   readyState();oops.hidden=true
   const delay=setTimeout(()=>{if(starts())turn.hidden=false},510)
   if(old)old.release()
   const nextLens=isMap?new Fold(signal):new RiverCamera(signal)
   lens=nextLens
   try{
      if(!await(isMap?nextLens.use(nextPlace):nextLens.prepare(nextPlace==='back'?1:0))||!starts())return
      k=nextPlace;v.p=progress??v.p;refocus();root.scrollTop=0
      opening=false;ready=true;journey.bank=k
      if(isMap){
        moving=autoplay&&!paused&&!reduced.matches&&v.p<1
        journey.seenFold=true
      }
      readyState()
      if(!await render()||!starts()){if(starts())draw();return}
      if(!reduced.matches)cv.animate([{opacity:.2,filter:'blur(4px)'},{opacity:1,filter:'blur(0)'}],{duration:610,easing:'ease-out'})
      if(!signal.aborted){if(isMap)stop.focus({preventScroll:true});else if(serial>1)head.focus({preventScroll:true})}
      start()
   }catch(e){
      if(!starts())return
      ready=false;opening=false;turn.hidden=true
      oops.hidden=false;again=()=>change(nextPlace,progress,autoplay)
      readyState();console.error(e)
   }finally{clearTimeout(delay)}
 }

 function walk(){
   if(!awake()||!paper(k))return
   if(locked()){moving=false;face();draw();return}
   if(v.p>=1){v.p=0;refocus()}
   moving=true;v.way=1
   if(paused)ctx.pause(false)
   face();draw(true)
 }
 function choose(p,animate=false){
    if(!awake()||!paper(k))return
    const dest=clamp(p);v.way=dest+.001<v.p?-1:1
    v.p=dest;moving=false;face();draw(animate)
 }
 function pick(){
   if(!permitted()||k!=='front'||lens.blocked)return
   const pos=placeBird(lens.geo,v,clarity()),a=pos[0]*glass.clientWidth,b=pos[1]*glass.clientHeight
   const engage=!v.taken
   journey.crane=v.taken=engage
   journey.lamp=engage?'home':'station'
   readyState();draw()
   if(!reduced.matches&&Math.min(...pos)>0&&Math.max(...pos)<1){
     const d=take.getBoundingClientRect()
     g.style.left=a+'px';g.style.top=b+'px'
     g.getAnimations().forEach(anim=>anim.cancel())
     const shuttle=g.animate([
        {opacity:.06,transform:'translate(-50%,-50%) scale(.48) rotate(-7deg)'},
        {opacity:.94,transform:'translate(-50%,-98%) scale(.85) rotate(3deg)',offset:.16},
        {opacity:.89,transform:'translate('+((d.x-a)*.41)+'px,'+((d.y-b)*.7-44)+'px) scale(.63) rotate(-9deg)',offset:.62},
        {opacity:0,transform:'translate('+(d.x+d.width*.29-a)+'px,'+(d.y-b)+'px) scale(.2) rotate(9deg)'}
     ],{duration:1190,direction:engage?'normal':'reverse',easing:'cubic-bezier(.4,.13,.12,.99)'})
     shuttle.onfinish=()=>{g.style.left=g.style.top='0px'}
   }
 }
 function clean(){
   if(!shooting||!awake())return
   quiet=!quiet;root.classList.toggle('k-blank',quiet)
   if(quiet)tips.hidden=true
 }
 function frame(on){
   if(!awake())return
   shooting=on;quiet=false;drag=null
   ctx.header.inert=on;lane.inert=on;front.inert=on
   root.classList.toggle('k-framing',on);root.classList.remove('k-blank')
   document.body.classList.toggle('finder',on);finder.hidden=!on
   clearTimeout(feel)
   if(on)advisory(paper(k)?'挪动视线，双击拉近。':'拖动取景，双击拉近。单击藏起文字。',4420)
   else{flat=false;plate=null;refocus()}
   readyState();draw()
   ;(on?close:paper(k)?matte:camera).focus({preventScroll:true})
 }
 async function originals(){
    if(!awake()||!shooting)return
    if(paper(k)){walk();return}
    if(flat){
       flat=false;plate=null;v.shoulder=0;v.rise=0
       refocus();advisory('桥边预写　／　水面与光影')
    }else{
       scope.disabled=true
       const serial=selection
       try{
          const pic=await picture(asset(v.bank===0?'ponto.webp':'ponto2.webp'),'high',signal)
          if(serial!==selection||!shooting||!awake())return
          flat=true;plate=pic;v.shoulder=0;v.rise=0
          advisory('摄影　／　Y. T. Michellis　2017 · CC0')
       }catch(e){if(!signal.aborted)ctx.toast('原片没有传完。')}
       finally{scope.disabled=false}
    }
    readyState();draw()
 }
 function setLens(level,x=.5,y=.5){
    if(!awake()||!shooting)return
    const a=clarity()
    v.zoom=clamp(level??(v.zoom<1.45?1.82:v.zoom<2.3?2.77:1),1,paper(k)?3.42:3.6)
    if(!paper(k)){
      const b=clarity()
      v.x=clamp(a[0]+a[2]*x+(.5-x)*b[2],b[2]*.5,1-b[2]*.5)
      v.y=clamp(a[1]+a[3]*y+(.5-y)*b[3],b[3]*.5,1-b[3]*.5)
    }else if(v.zoom<=1.025){v.x=v.y=v.lean=v.lift=0}
    zoom.textContent=v.zoom.toFixed(1).replace(/\.0$/,'')+' ×'
    draw(true)
 }
 async function develop(){
    if(!awake()||!shooting)return
    exposing=true;freeze();readyState()
    const print=document.createElement('canvas')
    const active=paper(k),real=!active&&(flat||lens.blocked),frame={...v,fast:false}
    const clip=clarity()
    const r=ratio()
    const width=Math.max(4,Math.round(Math.min(2592,2592*r,Math.sqrt(4260000*r),(active?lens.g.w:2900)*clip[2])))
    const height=Math.max(4,Math.round(width/r)),tag=lensText[about(k)][0],photo='Yiannis Theologos Michellis · 京都 · 2017 · CC0'
    try{
       advisory('正在显影…',2900)
       const ok=flat?originalFrame(print,width,height,frame):await lens.draw(print,width,height,frame,()=>!signal.aborted,96000)
       if(!ok||signal.aborted)return
       const caption=active?'鸭川　'+seconds(frame.p):tag+(frame.taken&&frame.bank===0&&!real?'，少了一只纸鹤':'')
       const credit=active?'原创三维纸景 · 改编自京都市 PLATEAU 2025，CC BY 4.0 · 不是实拍':real?photo+' · 原片取景':photo+' · 局部视差与想象的水光'+(frame.bank===0?'、桥栏':'')+' · 合成'
       tips.hidden=true
       await ctx.print(print,{caption,credit,real})
    }catch(e){if(!signal.aborted){tips.hidden=true;ctx.toast('没能留住这一刻，请再拍一次。');console.error(e)}}
    finally{exposing=false;print.width=print.height=1;if(!signal.aborted){readyState();draw()}}
 }
 const foot=()=>change('walk',0,true)
 const second=()=>change('back',1,false)
 press(fact,lightbox);press(stamp,lightbox)
 press($('#k-try'),()=>again())
 press(enter,()=>k==='back'?ctx.leaf(moved(),'k-right'):foot())
 press(take,()=>k==='back'?change('front',0):pick())
 press(skip,()=>k==='back'?foot():second())
 press(end,second);press(stop,walk);press(rewind,()=>change('front',0))
 press(wide,()=>change(k==='walk'?'atlas':'walk',v.p,locked()))
 press(slow,()=>{
    long=!long;readyState()
    ctx.toast(long?'按原来的五分二十四秒走。也可以直接拨动时间。':'这一段，三十九秒走完。',2540)
    if(!locked()&&!paused&&!reduced.matches)walk()
 })
 listen(slider,'input',()=>choose(+slider.value/3240,true))
 listen(slider,'change',()=>draw())
 press(camera,()=>frame(true));press(matte,()=>frame(true));press(close,()=>frame(false))
 press(hush,clean);press(zoom,()=>setLens());press(scope,originals);press(shutter,develop)
 const fingers=new Map()
 const dist=()=>{const [a,b]=fingers.values();return Math.hypot(a.p-b.p,a.q-b.q)}
 listen(glass,'pointerdown',e=>{
    if(!awake()||e.button>0||fingers.size>=2)return
    const orig=locked()
    glass.setPointerCapture(e.pointerId)
    fingers.set(e.pointerId,{p:e.clientX,q:e.clientY})
    drag={p:e.clientX,q:e.clientY,v:{...v},clip:clarity(),orig,group:fingers.size>1,w:fingers.size>1?dist():0}
    freeze()
 })
 listen(glass,'pointermove',e=>{
    if(!awake()||!drag||!fingers.has(e.pointerId))return
    const a=drag.v
    fingers.set(e.pointerId,{p:e.clientX,q:e.clientY})
    if(fingers.size>1){
       if(shooting&&drag.w>25)setLens(a.zoom*dist()/drag.w)
       return
    }
    const dx=(e.clientX-drag.p)/glass.clientWidth,dy=(e.clientY-drag.q)/glass.clientHeight
    const [u,t,w,h]=drag.clip
    if(paper(k)){
       if(!shooting){
         if(Math.abs(dx)>.005){v.p=clamp(a.p+dx*.765);v.way=dx<0?-1:1;moving=false;face()}
         v.lift=clamp(a.lift+dy*3.2,-2.22,2.22)
       }else{
         v.x=clamp(a.x-dx*w,-.761,.761);v.y=clamp(a.y-dy*h,-.529,.529)
         v.lean=clamp(a.lean-dx*3,-1,1);v.lift=clamp(a.lift+dy*2.8,-2.2,2.2)
       }
    }else{
       if(!flat&&!lens.blocked){
          v.shoulder=clamp(a.shoulder-dx*.542,-.14,.14)
          v.rise=clamp(a.rise+dy*.141,-.032,.032)
       }
       v.x=clamp(u+w*(.5-dx),w/2,1-w/2)
       v.y=clamp(t+h*(.5-dy),h/2,1-h/2)
    }
    draw(true)
 })
 const release=e=>{
    fingers.delete(e.pointerId)
    if(!drag||!awake())return
    const single=!drag.group&&Math.hypot(e.clientX-drag.p,e.clientY-drag.q)<6&&e.type==='pointerup'
    drag=null;draw(locked())
    if(!single)return
    const time=performance.now(),r=glass.getBoundingClientRect()
    const x=e.clientX-r.x,y=e.clientY-r.y
    if(shooting){
       if(time-lastPress<286){lastPress=-550;clearTimeout(feel);setLens(null,x/r.width,y/r.height)}
       else{lastPress=time;feel=setTimeout(clean,301)}
    }else if(paper(k))walk()
    else if(k==='front'&&!lens.blocked){
       const pt=placeBird(lens.geo,v,clarity())
       if(Math.hypot(x-r.width*pt[0],y-r.height*pt[1])<Math.max(48,r.width*.064))pick()
       else frame(true)
    }else frame(true)
 }
 for(const mode of ['pointerup','pointercancel','lostpointercapture'])listen(glass,mode,release)
 listen(glass,'wheel',e=>{
    if(!shooting||!awake()||e.ctrlKey)return
    e.preventDefault()
    const r=glass.getBoundingClientRect()
    setLens(v.zoom*Math.exp(-e.deltaY*.00129),(e.clientX-r.x)/r.width,(e.clientY-r.y)/r.height)
 },{passive:false})
 const resize=new ResizeObserver(()=>{if(!ready)return;if(!shooting&&!drag&&v.zoom===1)refocus();draw()})
 resize.observe(glass)
 change(k,v.p)
 return {
   key(e){
      const p=e.key.toLowerCase()
      if(!awake())return false
      if(p==='c'||p==='escape'&&shooting){frame(!shooting);return true}
      if(p==='h'&&shooting){clean();return true}
      if(p===' '){if(shooting)develop();else if(paper(k))walk();else return false;return true}
      if(p==='+'||p==='-'||p==='='){if(!shooting)frame(true);setLens(v.zoom+(p==='-'?-.19:.19));return true}
      if(p==='b'&&k==='front'&&!shooting){pick();return true}
      if(p==='w'&&paper(k)&&!shooting){walk();return true}
      const x=(p==='arrowright'?1:p==='arrowleft'?-1:0)
      const y=(p==='arrowdown'?1:p==='arrowup'?-1:0)
      if(x||y){
         if(paper(k)&&!shooting)choose(v.p+x*.021-y*.072,true)
         else if(paper(k)){
           v.x=clamp(v.x+x*.038,-.807,.807);v.y=clamp(v.y+y*.049,-.525,.525);draw(true)
         }else{
           if(!flat){v.shoulder=clamp(v.shoulder+x*.041,-.14,.14);v.rise=clamp(v.rise-y*.013,-.032,.032)}
           const a=clarity()
           v.x=clamp(a[0]+a[2]*(.5+x*.077),a[2]/2,1-a[2]/2)
           v.y=clamp(a[1]+a[3]*(.5+y*.077),a[3]/2,1-a[3]/2);draw(true)
         }
         return true
      }
      return false
   },
   pause(value){paused=value;if(!ready)return;face();draw(locked())},
   suspend(value){hidden=value;freeze();if(!hidden&&ready)draw(locked())},
   destroy(){freeze();++selection;clearTimeout(fade);clearTimeout(feel);resize.disconnect();lens?.release();buffer.width=buffer.height=1;plate=null}
 }
}
