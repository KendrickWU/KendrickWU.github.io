import {$,button,picture,asset,reduced,storage,label,two} from './catalog.js'
import {bound,register} from './written-snow.js'
import {position,marked} from './prick.js'
import {pane,ease,pagesOf,cssSheet,pinpoint} from './hinge.js'
import {makePress} from './binding.js'
import {curl} from './curl.js'

const views=['recto','closed','open']
const deskSrc=name=>asset('after-desk-'+name+'.webp')
export function bindVolume(ctx,{shelf,blank,edit,save}){
 const {main,journey,signal,reader,book,toast}=ctx
 const master=document.createElement('section')
 master.id='binder';master.hidden=true
 master.className='full'
 master.setAttribute('aria-label','翻阅图册')
 const mark=marked(journey,storage)
 master.innerHTML=`
 <div class="work-light full" aria-hidden="true"></div>
 <div class="reading-table">
   <div class="desk-plates full"></div>
   <canvas id="bound-page" width="2" height="2" aria-hidden="true"></canvas>
   <span class="selected-star" hidden aria-hidden="true"></span>
   <div class="window-through" hidden aria-hidden="true"></div>
 </div>
 <div class="crease-cover full"></div>
 <div class="turn-surface" aria-hidden="true"></div>
 <div class="book-intro">
   <small class="edition-kind"></small>
   <h1 tabindex="-1">留给这一卷</h1>
   <p id="perforated"></p>
   <div class="open-edition"><button class="rule" id="b-open">翻开${label('next','arrow')}</button>
    <button id="b-light" aria-pressed="false" hidden>对着光看</button>
   </div>
 </div>
 <output class="edition-load" role="status">把书放到桌上…</output>
 <div class="mobile-title" hidden><h2></h2><p></p></div>
 <span class="out-loud" aria-live="polite"></span>
 <div class="book-tools">
   <div class="paper-links"><button id="b-grid">${label('film')}底片架</button>
     <button id="b-save">下载图册${label('download')}</button>
   </div>
   <div class="turner" hidden>
     <button id="b-prev" aria-label="往前翻">${label('back','back')}</button>
     <span class="counter"></span>
     <button id="b-next" aria-label="往后翻">${label('next','arrow')}</button>
   </div>
   <div class="b-side">
     <button id="b-edit">看大图 · 写一句</button>
     <a id="b-window" href="#window">回车窗取景</a>
     <button id="b-ride" hidden>把相片带上车</button>
     <button id="b-front" hidden>合上</button>
   </div>
 </div>`
 main.prepend(master)
 const q=s=>$(s,master),desk=q('.reading-table'),status=q('.edition-load')
 const stage=q('.turn-surface'),print=q('#bound-page'),sky=q('.window-through')
 const dot=q('.selected-star'),intro=q('.book-intro'),light=q('#b-light')
 const controls=q('.book-tools'),mobile=q('.mobile-title'),live=q('.out-loud')
 const editB=q('#b-edit'),turn=q('.turner'),next=q('#b-next'),saveB=q('#b-save'),view=q('#b-window'),front=q('#b-front')
 let active=false,loaded=false,suspended=false,loading=null,epoch=0,rev=0,tracker=null
 let ledger,surfaces,press,layout,index=0,items=[],demo=false,unspoiled=false
 let current=null,flight=null,raf=0,locked=false,hideType=false
 const titleFor=rec=>rec?.caption||'留给这一卷'
 if(mark){
    sky.style.cssText=position(mark)
    const img=new Image()
    img.alt='';img.draggable=false;img.fetchPriority='low';img.src=asset('stars.jpg')
    sky.append(img)
    light.hidden=false
 }
 function fit(){
   if(!loaded||!active||signal.aborted)return
   const r={width:desk.clientWidth,height:desk.clientHeight}
   if(r.width<2||r.height<2)return
   print.style.transform=cssSheet(ledger,r.width,r.height,layout)
   if(mark){
     const [x,y]=pinpoint(ledger,mark,r.width,r.height)
     dot.style.left=x+'px';dot.style.top=y+'px'
     const tr=register({p:ledger.cover},r.width,r.height,[750,1000])
     sky.style.transform='matrix3d('+tr.join(',')+')'
   }
 }
 const ro=new ResizeObserver(fit);ro.observe(desk)
 function seeLight(on){
   unspoiled=!!(mark&&on&&index===0&&!flight)
   light.setAttribute('aria-pressed',String(unspoiled))
   light.textContent=unspoiled?'放回桌上':'对着光看'
   sky.classList.toggle('uncapped',unspoiled)
   q('#perforated').textContent=unspoiled?'你扎下的那个小孔，正对着七月的热川。':mark?'夏夜留给了封面。'+(blank()?'最后一页，留给雪。':''):blank()?'有一页特意空着。':''
 }
 function hush(on){
   hideType=!!on
   document.body.classList.toggle('hush',hideType)
   master.classList.toggle('open-handed',hideType)
   intro.inert=hideType;controls.inert=hideType
 }
 function expose(){
   if(loaded&&active){
     surfaces.open.style.opacity=index?'1':'0'
     surfaces.closed.style.opacity=index?'0':'1'
     surfaces.closed.setAttribute('aria-hidden', String(index!==0))
     sky.hidden=dot.hidden=!(mark&&index===0)
     print.hidden=!index
     if(index&&current?.width){
       const x=print.getContext('2d')
       x.clearRect(0,0,print.width,print.height)
       x.drawImage(current,layout.ox-layout.leaf,layout.oy)
     }
   }
   const rec=items[index-1]
   const identity=demo?'取景样张　／　试读':book.photos.length?book.photos.length+' 张取景　／　手装本':'手装本　／　留白'
   q('.edition-kind').textContent=identity
   intro.hidden=index!==0
   front.hidden=!index
   turn.hidden=mobile.hidden=!index
   editB.hidden=!(rec&&rec.id&&!demo)
   const ride=q('#b-ride')
   ride.hidden=!!index||!items[0]?.id||!book.photos.length
   view.hidden=!editB.hidden||!ride.hidden
   view.textContent=!index&&demo?'去取景':'回车窗取景'
   saveB.hidden=demo||!book.photos.length&&!blank()&&!mark
   master.dataset.fold=index===0?'closed':'open'
   master.classList.toggle('proofs',demo)
   q('#b-open').disabled=!loaded
   if(rec){
     next.setAttribute('aria-label',index===items.length?'翻回封面':'往后翻')
     q('.counter').textContent=two(index)+'　/　'+two(items.length)
     $('h2',mobile).textContent=titleFor(rec)
     $('p',mobile).textContent=rec.note||rec.credit||''
     live.textContent='第 '+index+' 叶。'+titleFor(rec)+'。'+(rec.note||'')+' '+(rec.credit||'')
   }else{
     live.textContent='封面。'+identity
   }
   if(!index)seeLight(false)
 }
 function stop(){
    cancelAnimationFrame(raf);raf=0;flight=null;tracker=null;locked=false;epoch++
    master.classList.remove('turning')
 }
 function fallback(err){
   if(signal.aborted||err?.name==='AbortError')return
   console.warn('The bound copy could not be opened.',err)
   setShelf()
   toast('装订台暂时打不开。你仍能看底片和下载图册。',4600)
 }
 async function load(){
  if(loaded)return
  if(loading)return loading
  loading=(async()=>{
     const [d,recto,closed,open]=await Promise.all([
       fetch(asset('after-desk-register.json'),{signal}).then(r=>r.ok?r.json():Promise.reject(Error('No register'))),
       ...views.map(n=>picture(deskSrc(n),'high',signal)),document.fonts.ready
     ])
     if(signal.aborted)return
     ledger=d
     if([open,recto,closed].some(p=>p.naturalWidth!==d.w||p.naturalHeight!==d.h))throw Error('Stale plate')
     surfaces={recto,closed,open}
     for(const name of ['recto','open','closed']){
       const im=surfaces[name]
       im.className='full';im.alt='';im.draggable=false
       if(name==='closed')im.alt='蓝色布面书，封面写着窗外是冬天。桌上有铅笔、纸鹤和一杯茶。'
       q('.desk-plates').append(im)
     }
     layout=pane(window.innerWidth<600?620:window.innerWidth>1830?1112:920)
     print.width=layout.cw;print.height=layout.ch
     loaded=true
     fit()
  })()
  try{await loading}finally{loading=null}
 }
 async function rebuild(keep=false){
   const saved=keep?items[index-1]:null
   const ticket=++rev
   stop()
   const gen=epoch
   if(!loaded)status.hidden=false
   q('#b-open').disabled=true
   await load()
   if(signal.aborted||gen!==epoch||ticket!==rev||!active)return
   items=pagesOf(book.photos,blank(),mark)
   demo=!!items[0]?.demo
   let aim=0
   if(saved)aim=saved.id?items.findIndex(v=>v.id===saved.id)+1:Math.min(index,items.length)
   index=bound(aim,0,items.length)
   press?.release();press=makePress(ledger,surfaces.open,surfaces.closed,items,mark,layout,signal)
   current=await press.open(index)
   if(signal.aborted||gen!==epoch||ticket!==rev||!active)return
   fit();status.hidden=true;master.classList.add('press-ready');expose()
   if(!keep)coverFocus()
 }
 function coverFocus(){
   if(!master.hidden)q('.book-intro h1').focus({preventScroll:true})
 }
 function setShelf(){
   if(!active)return
   active=false;stop();hush(false);master.classList.remove('press-ready')
   master.hidden=true;shelf.hidden=false;reader.dataset.tonal='ink'
   journey.binderMode='shelf'
   $('#open-bound',shelf)?.focus({preventScroll:true})
 }
 function show(){
   if(active)return
   status.hidden=loaded
   master.hidden=false;shelf.hidden=true;active=true;reader.dataset.tonal='film'
   journey.binderMode='desk'
   rebuild(index>0).catch(fallback)
 }
 function paint(t){
   if(!flight||!loaded)return
   const f=flight
   f.t=bound(t)
   if(f.board){
     surfaces.closed.style.opacity=1-ease(.001,.028,f.t)
     surfaces.open.style.opacity=ease(.596,.898,f.t)
     print.hidden=f.t<=.0001
   }
   curl(print,f,ledger,layout)
 }
 function run(){
   if(!raf&&flight?.auto&&!suspended&&active)raf=requestAnimationFrame(advance)
 }
 function arrive(){
   if(!flight)return
   const f=flight
   index=f.target
   current=f.target===f.lo?f.front:f.back
   stop();expose()
 }
 function advance(now){
   raf=0
   const f=flight
   if(!f||suspended||!f.auto)return
   f.elapsed+=f.last?Math.min(now-f.last,80):16.7
   f.last=now
   const r=bound(f.elapsed/f.span)
   if(r>=1){arrive();return}
   paint(f.from+(f.to-f.from)*ease(0,1,r))
   run()
 }
 function finish(goal,fast=false){
   if(!flight)return
   const f=flight
   f.target=goal;f.from=f.t;f.to=goal===f.lo?0:1
   if(fast||reduced.matches||Math.abs(f.to-f.from)<.013){arrive();return}
   f.last=f.elapsed=0;f.span=Math.max(211,(f.board?1260:940)*Math.abs(f.to-f.from));f.auto=true
   run()
 }
 async function goto(goal,drag){
   goal=bound(goal,0,items.length)
   if(!active||!loaded||goal===index||flight||locked||!press)return
   locked=true;seeLight(false)
   const ticket=epoch
   const album=press
   try{
     const other=await album.open(goal)
     if(signal.aborted||!active||album!==press||ticket!==epoch)return
     if(Math.abs(index-goal)>1||reduced.matches&&!drag){
       index=goal;current=other;locked=false;expose();return
     }
     const ahead=goal>index,lo=Math.min(index,goal)
     flight={lo,hi:lo+1,board:!lo,t:ahead?0:1,start:index,target:goal,auto:false,
        front:ahead?current:other,back:ahead?other:current}
     master.classList.add('turning')
     dot.hidden=sky.hidden=true
     locked=false
     if(!drag)finish(goal)
     else if(drag===tracker){
       paint(ahead?drag.u:1-drag.u)
     }else if(drag.commit)finish(goal)
     else finish(index)
   }catch(e){if(ticket===epoch)fallback(e)}
 }
 const goPrev=()=>goto(index-1),goNext=()=>goto(index===items.length?0:index+1)
 button(front,()=>goto(0),signal)
 button(next,goNext,signal)
 button(q('#b-prev'),goPrev,signal)
 button(q('#b-grid'),setShelf,signal)
 button(q('#b-ride'),async e=>{
   const b=e.currentTarget
   if(locked||flight||index||!items[0]?.id||!active||b.getAttribute('aria-busy')==='true')return
   b.setAttribute('aria-busy','true')
   try{
     const {returnRide}=await import('./lastlight.js')
     if(!signal.aborted&&!index&&active&&items[0]?.id)await returnRide(ctx,items[0],b)
   }catch{if(!signal.aborted)toast('暂时没能回到车里。相片还在图册里。')}
   finally{b.removeAttribute('aria-busy')}
 },signal)
 button(q('#b-open'),goNext,signal)
 button(light,()=>seeLight(!unspoiled),signal)
 button(saveB,()=>save(saveB),signal)
 button(editB,()=>{if(!locked&&!flight&&items[index-1]?.id)edit(items[index-1],editB)},signal)
 stage.addEventListener('pointerdown',e=>{
   if(!active||!loaded||locked||flight||tracker||!e.isPrimary||e.button!==0)return
   if(hideType){hush(false);return}
   e.preventDefault();stage.setPointerCapture(e.pointerId)
   tracker={id:e.pointerId,x:e.clientX,y:e.clientY,moved:false,u:0,commit:false}
 },{signal})
 stage.addEventListener('pointermove',e=>{
   if(!tracker||tracker.id!==e.pointerId)return
   const a=tracker,dx=a.x-e.clientX
   if(!a.moved&&Math.abs(dx)<7)return
   if(!a.moved){
      a.sign=!index?1:index===items.length?-1:dx<0?-1:1
      a.moved=true
      goto(index+a.sign,a)
   }
   a.u=bound((!index?Math.abs(dx):a.sign*dx)/Math.max(90,Math.min(innerWidth*.51,desk.clientWidth*.45)))
   if(flight&&!flight.auto)paint(a.sign>0?a.u:1-a.u)
 },{signal})
 function released(e){
   if(!tracker||e.pointerId!==tracker.id)return
   const d=tracker;tracker=null
   if(stage.hasPointerCapture(e.pointerId))stage.releasePointerCapture(e.pointerId)
   if(d.moved){
      d.commit=e.type==='pointerup'&&d.u>.225
      if(flight)finish(d.commit?flight.target:index)
   }else if(e.type==='pointerup'){
      const b=stage.getBoundingClientRect()
      if(index===0||e.clientX>b.x+b.width*.49)goNext();else goPrev()
   }
 }
 for(const name of ['pointerup','pointercancel','lostpointercapture'])stage.addEventListener(name,released,{signal})
 $('#roll').addEventListener('click',e=>{if(active){e.preventDefault();setShelf()}},{signal})
 signal.addEventListener('abort',()=>{stop();ro.disconnect();press?.release();print.width=print.height=0;document.body.classList.remove('hush')},{once:true})
 return {
   show,setShelf,
   refresh(){if(active)rebuild(true).catch(fallback)},
   get active(){return active},
   suspend(yes){suspended=yes;if(flight)flight.last=0;if(!yes)run()},
   key(e){
      if(!active)return false
      const k=e.key.toLowerCase()
      if(k==='h'||k==='escape'&&hideType){hush(!hideType);return true}
      if(k==='escape'){setShelf();return true}
      if(k==='arrowleft'){goPrev();return true}
      if(k==='arrowright'||k===' '){goNext();return true}
      if(k==='home'||k==='end'){goto(k==='home'?0:items.length);return true}
      return false
   }
 }
}
