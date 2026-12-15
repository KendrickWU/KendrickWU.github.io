import {$,picture,label,asset,reduced,blobFrom,download,two,button} from './catalog.js'
import {turn,field,optics,matrix} from './railglass.js'
import {bindLight,makeImage,portraitShot} from './movingpaper.js'

let sheet
function styles(){
 if(sheet)return sheet
 return sheet=new Promise((ok,bad)=>{
   const link=document.createElement('link')
   link.rel='stylesheet';link.href=new URL('./bookmark.css',import.meta.url).href
   link.onload=ok
   link.onerror=()=>{link.remove();sheet=null;bad(Error('Print styles unavailable'))}
   document.head.append(link)
 })
}
const clip=v=>Math.max(0,Math.min(1,v))
const tag=(jpg,text)=>{
   if(jpg.type!=='image/jpeg')return jpg
   const meta=new TextEncoder().encode(text),n=meta.length+2
   return n<65534?new Blob([jpg.slice(0,2),new Uint8Array([255,254,n>>8,n&255]),meta,jpg.slice(2)],{type:'image/jpeg'}):jpg
}
export async function returnRide(ctx,record,source){
 await styles()
 if(ctx.signal.aborted||!source.isConnected||source.closest('[hidden]'))return
 const local=new AbortController(),signal=local.signal
 const modal=document.createElement('dialog')
 modal.id='last-light'
 modal.setAttribute('aria-labelledby','rr-line')
 modal.innerHTML=`
  <div class="rr-view full">
   <canvas id="rr-image" role="img"></canvas>
   <div class="rr-pane"><div class="rr-mirror rr-sheet" hidden></div></div>
   <div class="rr-grey full"></div>
   <div class="rr-edge full" aria-hidden="true"></div>
   <div class="rr-face rr-sheet" hidden>
     <div class="rr-ink" hidden><small></small><p></p><span></span></div>
   </div>
  </div>
  <div class="rr-points full" aria-hidden="true"></div>
  <div class="rr-tools">
    <button id="rr-back">${label('back','back')}回到图册</button>
    <button id="rr-score" type="button" data-score aria-pressed="false" aria-label="开启音乐" aria-keyshortcuts="V" title="开启音乐 (V)"><svg viewBox="0 0 24 24" class="icon score-mark" aria-hidden="true"><use href="#i-score"/><path class="score-slash" d="M2.9 2 22 22" stroke-width="1.8" vector-effect="non-scaling-stroke"/></svg></button>
    <button id="rr-file" hidden>存下窗影${label('download')}</button>
    <a id="rr-home" href="#window" hidden>再坐一次${label('next','arrow')}</a>
  </div>
  <div class="rr-start">
    <output role="status" id="rr-status">把扉页的相片夹进书里…</output>
    <div class="rr-type" hidden>
      <div id="rr-label"></div><h2 id="rr-line">去时，书里夹着车票。</h2>
      <p id="rr-credit" hidden></p>
    </div>
    <div class="rr-right" hidden>
     <div class="rr-light">
      <button id="rr-day">海边</button>
      <input id="rr-range" aria-label="从海边到隧道" type="range" min="0" max="1000" step="1">
      <button id="rr-night">隧道</button>
     </div>
     <button id="rr-read" class="rule" hidden>看背面</button>
     <button id="rr-take" class="rule">拿起相片</button>
    </div>
  </div>
 `
 document.body.append(modal)
 const q=(s,root=modal)=>$(s,root),slot=q('.rr-points'),image=q('#rr-image'),pane=q('.rr-pane')
 const face=q('.rr-face'),mirror=q('.rr-mirror'),shade=q('.rr-grey'),reverse=q('.rr-ink')
 const go=q('#rr-take'),read=q('#rr-read'),range=q('#rr-range'),bar=q('.rr-light'),file=q('#rr-file')
 const status=q('#rr-status'),text=q('#rr-line'),title=q('#rr-label'),credit=q('#rr-credit')
 const id=two(record.num)
 const calm=()=>reduced.matches||!!ctx.paused
 let light=null,base=null,photo,spec,portrait=false,ro,frame,rig
 let gone=false,ready=false,working=false,busy=false,phase=calm()?1:0,height=0,back=false,lastPhase='',idle=false
 let rotation=null,notice=0
 let anim=null,raf=0,drag=null,move=0,cachePhase=2,cacheH=2,cacheQuality=2
 const resize=()=>{
   if(!ready||signal.aborted)return
   frame=field(spec,modal.clientWidth,modal.clientHeight)
   if(!frame.W||!frame.H)return
   rig=optics(spec,frame,portrait)
   // Letterpress type must remain legible on a 320 px book or a landscape tablet.
   const corners=rig.position(1).front,[l,r]=corners
   const ratio=Math.hypot(l[0]-r[0],l[1]-r[1])/1524
   // Once the hand is still use the browser's native text rasterizer,
   // not a glyph texture reduced to 1/6 scale like the moving print.
   const native=Math.max(30,Math.min(76,15.8/ratio))
   const paper=[
      ['print-size',native],['table-size',native*ratio],
      ['table-x',Math.min(...corners.map(c=>c[0]))],['table-y',Math.min(...corners.map(c=>c[1]))],
      ['table-w',(portrait?1016:1524)*ratio],['table-h',(portrait?1524:1016)*ratio],
      ['edge-x',104*ratio],['edge-y',77*ratio]]
   for(const [name,v] of paper)reverse.style.setProperty('--'+name,v.toFixed(3)+'px')
   const {w,h,x,y}=frame
   for(const item of [image,pane])Object.assign(item.style,{width:w+'px',height:h+'px',left:x+'px',top:y+'px'})
   modal.classList.toggle('rr-wide',x>.5)
   modal.classList.toggle('rr-tall',y>.5)
   draw()
 }
 const halt=()=>{if(raf)cancelAnimationFrame(raf);raf=0;anim=null;rotation=null}
 const exit=()=>{
    if(gone)return
    gone=true;halt();clearTimeout(notice);if(move)cancelAnimationFrame(move);ro?.disconnect();local.abort()
    if(!ctx.signal.aborted)ctx.score.setScene('album')
    if(modal.open)modal.close()
    light?.release();light=null
    for(const c of modal.querySelectorAll('canvas'))c.width=c.height=0
    ctx.signal.removeEventListener('abort',exit)
    modal.remove()
    if(!ctx.signal.aborted&&source.isConnected)source.focus({preventScroll:true})
 }
 function showInk(on){
   back=!!on
   reverse.hidden=!back
   read.textContent=back?'看正面':'看背面'
   if(on){
      // Never copied to the glass, to the downloadable file or to public metadata.
      q('small',reverse).textContent='Nº '+id+'　／　'+record.caption
      q('p',reverse).textContent=record.note
      q('span',reverse).textContent='关西冬日手帖'
   }else q('p',reverse).textContent=''
 }
 function updateText(){
    const up=height>.62,mode=up?'hand':phase>.68?'night':'shore'
    range.value=String(Math.round(phase*1000))
    range.setAttribute('aria-valuetext',phase<.23?'海边':phase>.77?'隧道':'进隧道的路上')
    if(lastPhase===mode)return
    lastPhase=mode
    modal.classList.toggle('rr-up',up)
    text.textContent=up?record.caption:mode==='shore'?'去时，书里夹着车票。':'回来时，书厚了一点。'
    title.textContent=(up?'第 '+id+' 张':'书签　／　第 '+id+' 张')+(up?'':'　·　车窗预写')
    credit.textContent=up?record.credit:''
    credit.hidden=!up;read.hidden=!up||!record.note?.trim()
    bar.hidden=up;file.hidden=up;q('#rr-home').hidden=!up
    go.textContent=up?'放回书上':'拿起相片'
    if(!up&&back)showInk(false)
 }
 function draw(moving=false){
    if(!ready||!frame||!rig||signal.aborted)return
    const a=height,F=rig.position(a),amount=turn(a/.09)
    const quality=moving?Math.min(.715,Math.max(.4,frame.w/spec.w)):1
    if(quality!==cacheQuality||cacheH!==amount||cachePhase!==phase){
      light.draw(image,phase,amount,quality)
      cacheH=amount;cachePhase=phase;cacheQuality=quality
    }
    const dim=turn((a-.08)/.78),reverseFrame=rotation===null?null:rig.turnOver(rotation)
    shade.style.opacity=(dim*.72).toFixed(3)
    const stock=!!(back&&a===1&&!reverseFrame)
    if(stock!==reverse.classList.contains('rr-stock')){
       reverse.classList.toggle('rr-stock',stock)
       ;(stock?face.parentElement:face).append(reverse)
    }
    if(stock){face.hidden=mirror.hidden=true}
    else if(a>.00001){
      face.hidden=false
      const m=matrix(reverseFrame?.front||F.front)
      if(m)face.style.transform=m
      const edge=reverseFrame?Math.abs(reverseFrame.cos):1
      face.style.opacity=String(amount*turn(edge/.021))
      const tinted=turn(phase),gloss=.92-.12*tinted
      face.style.setProperty('--tt',String((1-dim)*(.27+.35*tinted)))
      face.style.setProperty('--power',String((gloss+(.98-gloss)*dim)*(.74+.26*edge)))
      let reflect=0
      for(const [x,y] of F.glass)reflect+=.25*light.glass(phase,(x-frame.x)/frame.w,(y-frame.y)/frame.h)
      const m2=matrix(F.glass.map(([x,y])=>[x-frame.x,y-frame.y]))
      mirror.hidden=!m2||a>.82||Math.abs(F.visible)<.015||reflect<.001
      if(!mirror.hidden){
        mirror.style.transform=m2
        mirror.style.opacity=String(amount*turn(Math.abs(F.visible)/.14)*(.51*reflect))
        mirror.firstElementChild.hidden=F.visible<0
      }
    }else face.hidden=mirror.hidden=true
    updateText()
 }
 function turnPrint(){
    if(!ready||height<=.62||!record.note?.trim()||gone||busy||working)return
    halt()
    const target=!back
    height=1
    if(calm()){showInk(target);draw();return}
    const from=performance.now()
    anim={name:'reverse',from}
    const step=t=>{
       if(anim?.name!=='reverse'||gone)return
       const k=clip((t-from)/538)
       rotation=target?turn(k):1-turn(k)
       if((rotation>=.5)!==back)showInk(!back)
       if(k>=1){rotation=null;raf=0;anim=null}
       draw()
       if(k<1)raf=requestAnimationFrame(step)
    }
    raf=requestAnimationFrame(step)
 }
 function animate(name,end,ms,wait=0){
    halt()
    const start=name==='height'?height:phase
    const hand=name==='height'
    if(hand&&back)showInk(false)
    if(calm()||Math.abs(start-end)<.001){if(hand)height=end;else phase=end;draw();return}
    const from=performance.now()+wait
    anim={from,name}
    const step=t=>{
       if(!anim||gone)return
       const k=clip((t-from)/ms),value=start+(end-start)*turn(k)
       if(hand)height=value;else phase=value
       if(k>0)draw(k<1)
       if(k<1)raf=requestAnimationFrame(step)
       else{raf=0;anim=null}
    }
    raf=requestAnimationFrame(step)
 }
 function safeAlert(s){
   status.hidden=false;status.textContent=s
   clearTimeout(notice)
   notice=setTimeout(()=>{if(ready&&!gone)status.hidden=true},2450)
 }
 function readyHand(){
   if(!base)base=light.bare(signal).then(()=>{idle=true;return true}).catch(e=>{base=null;return false})
   return base
 }
 async function lift(){
   if(!ready||working||busy)return
   halt();working=true
   const goal=height<=.62?1:0
   go.setAttribute('aria-busy','true')
   if(goal&&!idle&&!await readyHand())safeAlert('相纸暂时拿不起来，可以继续取景。')
   else if(!gone)animate('height',goal,goal?775:650)
   go.removeAttribute('aria-busy')
   working=false
 }
 // On the way down, the toolbar can be touched a fraction before a
 // print has landed. Finish the motion instead of silently eating the tap.
 function rest(){
   if(!ready||height>.62||busy||working||gone)return false
   halt()
   if(height){height=0;if(back)showInk(false);draw()}
   return true
 }
 function time(value,glide=false){
   if(!rest())return
   if(glide)animate('phase',value,1180)
   else{phase=clip(value);draw(true)}
 }
 async function save(){
   if(!rest())return
   busy=true;file.setAttribute('aria-busy','true')
   let out
   try{
      out=light.file(phase,frame,image)
      const jpeg=await blobFrom(out,.975)
      if(gone)return
      download(tag(jpeg,'Kansai Winter Notebook / Bookmark / 3D scene with AI seascape. Print '+id+': '+record.credit),'kansai-echo-'+id+'-scene.jpg')
   }catch{safeAlert('没能存下窗影，请再试。')}
   finally{if(out)out.width=out.height=0;busy=false;file.removeAttribute('aria-busy')}
 }
 function down(e){
   if(!ready||busy||working||drag||!e.isPrimary||e.button!==0)return
   halt()
   slot.setPointerCapture(e.pointerId)
   drag={id:e.pointerId,x:e.clientX,y:e.clientY,t:phase,h:height,mode:''}
 }
 function follow(e){
   if(!drag||drag.id!==e.pointerId)return
   const dx=e.clientX-drag.x,dy=e.clientY-drag.y
   if(!drag.mode){
     if(Math.hypot(dx,dy)<6)return
     drag.mode=(height>.1||Math.abs(dy)>Math.abs(dx))&&idle?'height':'phase'
   }
   if(back)showInk(false)
   if(drag.mode==='height')height=clip(drag.h-dy/Math.min(267,frame.H*.245))
   else phase=clip(drag.t+dx/(frame.W*.72))
   if(!move)move=requestAnimationFrame(()=>{move=0;draw(true)})
 }
 function up(e){
   if(!drag||drag.id!==e.pointerId)return
   const d=drag;drag=null
   if(move){cancelAnimationFrame(move);move=0}
   if(slot.hasPointerCapture(e.pointerId))slot.releasePointerCapture(e.pointerId)
   if(!d.mode&&e.type==='pointerup'){
      const f=rig.position(height),on=p=>d.x>=Math.min(...p.map(d=>d[0]))-16&&d.x<=Math.max(...p.map(d=>d[0]))+16&&d.y>=Math.min(...p.map(d=>d[1]))-16&&d.y<=Math.max(...p.map(d=>d[1]))+16
      if(height>.02||on(f.front)||on(f.glass))lift()
      else animate('phase',phase<.5?1:0,1340)
   }else if(d.mode==='height')animate('height',height>.5?1:0,320)
   else draw()
 }
 modal.addEventListener('keydown',e=>{
   if(!ready||e.isComposing||e.ctrlKey||e.metaKey||e.altKey)return
   const key=e.key.toLowerCase()
   if(key==='escape'&&height>.001){
      e.preventDefault()
      if(back){halt();showInk(false);draw()}
      else if(height<.62&&anim?.name==='height')exit()
      else animate('height',0,490)
      return
   }
   if(height===0&&e.target!==range&&(key==='arrowleft'||key==='arrowright')){
      e.preventDefault();time(key==='arrowright'?1:0,true)
   }
 },{signal})
 modal.addEventListener('close',exit,{once:true})
 ctx.signal.addEventListener('abort',exit,{once:true})
 button(q('#rr-back'),exit,signal);button(q('#rr-home'),e=>{e.preventDefault();exit();ctx.go('window')},signal)
 button(go,lift,signal);button(read,turnPrint,signal)
 button(q('#rr-day'),()=>time(0,true),signal)
 button(q('#rr-night'),()=>time(1,true),signal)
 button(file,save,signal)
 range.addEventListener('input',()=>time(Number(range.value)/1000),{signal})
 range.addEventListener('change',()=>draw(),{signal})
 slot.addEventListener('pointerdown',down,{signal});slot.addEventListener('pointermove',follow,{signal})
 for(const kind of ['pointerup','pointercancel','lostpointercapture'])slot.addEventListener(kind,up,{signal})
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&anim?.name==='phase'){halt();draw()}},{signal})
 modal.showModal()
 ctx.score.setScene('return');ctx.score.refresh()
 try{
    const load=n=>picture(asset('after-ride-'+n+'.webp'),'auto',signal)
    const ps=await Promise.all([
       fetch(asset('after-ride.json'),{signal}).then(r=>{if(!r.ok)throw Error('Missing registration');return r.json()}),
       picture(record.uri,'high',signal),load('pane'),load('shore'),load('inland')
    ])
    if(signal.aborted)return
    spec=ps[0];photo=makeImage(ps[1]);portrait=portraitShot(ps[1])
    face.prepend(photo)
    const echo=document.createElement('canvas')
    echo.width=702;echo.height=448
    echo.getContext('2d').drawImage(photo,0,0,702,448)
    mirror.append(echo)
    light=bindLight(spec,photo,ps[2],ps[3],ps[4])
    face.classList.toggle('portrait',portrait)
    image.setAttribute('aria-label','书上放着第 '+id+' 张照片《'+record.caption+'》。过隧道时，照片也映进了玻璃。车厢为三维预写，远海由 AI 生成。')
    ready=true
    ro=new ResizeObserver(resize);ro.observe(modal)
    resize();status.hidden=true
    q('.rr-type').hidden=q('.rr-right').hidden=false
    modal.classList.add('rr-ready')
    if(!calm())animate('phase',1,2670,1480)
    readyHand()
 }catch(e){
    if(signal.aborted)return
    status.textContent='车窗没能打开，原片仍在图册里。'
    status.hidden=false
 }
}
