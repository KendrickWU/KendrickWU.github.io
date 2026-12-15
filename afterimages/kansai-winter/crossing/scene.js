import {Lens,END,CATCH,reverseAt,clamp} from './lens.js'
const base=name=>new URL(name,import.meta.url).href
const art={road:[['a0',.9],['a1',2.355],['a2',CATCH],['a3',5.14],['a4',7.77]],glass:[['b0',3.203],['b1',CATCH],['b2',3.48]]}
const tag={road:['海侧 · 道口','道口','红灯还亮着。','从车窗看','海边、道口信号和经过的两节车厢'],glass:['山侧 · 车窗','车窗','相机还举着。','回到道口','雨巷和伞下举着相机的人']}
const ms=1000/30
const less=matchMedia('(prefers-reduced-motion: reduce)')
function nearest(which,t){
 return art[which].reduce((p,q)=>Math.abs(p[1]-t)<Math.abs(q[1]-t)?p:q)[0]
}
function post(which,t){return base(nearest(which,t)+'.webp')}
export function ritual(root,host){
 const $=s=>root.querySelector(s)
 const screen=$('.cross-stage'),print=$('.cross-print'),knob=$('[data-phase]'),film=$('.cross-pass')
 let canvas=$('#cross-canvas')
 const flip=$('[data-turn]'),play=$('[data-cross-play]'),listen=$('[data-rain]'),mark=$('[data-place-id]'),playIcon=play.querySelector('use')
 const title=$('.cross-title h2'),note=$('[data-cross-note]'),name=$('[data-cross-label]'),subtitle=$('[data-position-text]')
 const rail=$('#cross-rail-state'),holdout=$('[data-model-take]'),back=$('[data-back-to-window]')
 const ctx=host.ctx, signal=ctx.signal
 let open=false,revision=0,abort=null,lens=null,observer=null
 let raf=0,prior=0,lastDraw=-Number.MAX_VALUE,ds=0
 let paused=true,stop=false,angle='road',time=.7,move=0,expected=.0,scrub=null
 let sound=null,wanted=false,musicOverridden=false,soundSeq=0,zeroed=true
 let fallback=null,turning=null,timeout=0,canPlay=false,gestureFrame=false
 const put=(element,text)=>{if(element.textContent!==text)element.textContent=text}
 const section=()=>root
 const mod=(v)=>{root.dataset.mode=v}
 const show=()=>root.hidden=false
 const events={signal}
 const on=(e,kind,fn,opts={})=>e.addEventListener(kind,fn,{...events,...opts})
 const buttonText=(el,text)=>put(el.querySelector('[data-text]'),text)
 const visible=()=>open&&!stop&&!document.hidden
 const isRun=()=>visible()&&!paused
 const sw=s=>s==='road'?'glass':'road'
 function sync(){
   root.dataset.angle=angle;root.dataset.running=paused?'0':'1'
   const v=tag[angle]
   put(mark,v[0]);put(title,v[1]);put(note,angle==='road'&&time>6.94?'列车走远了。海还在。':v[2])
   flip.setAttribute('aria-label',outside()?'回到经过的那一秒，换到'+tag[sw(angle)][1]:v[3]+'，仍是这一秒')
   buttonText(flip,v[3]);holdout.setAttribute('aria-label',flip.getAttribute('aria-label'));holdout.hidden=outside()
   if(print.alt!==v[4])print.alt=v[4]
   knob.value=String(Math.round(time*1000));knob.style.setProperty('--time',100*time/END+'%')
   let p=time<1.47?'列车还没到':time<2.79?'车头经过':time<5.04?'车窗相对':time<6.72?'车尾驶过':'列车已经驶远'
   knob.setAttribute('aria-valuetext',p+'，'+time.toFixed(1)+' 秒')
   if(subtitle.textContent!==p)subtitle.textContent=p
   const b=!paused?'停在这里':time>END-.02||time<1.15||!lens&&!canPlay?'等车经过':'继续'
   buttonText(play,b);play.setAttribute('aria-label',b+(paused?'，重播或继续这一班车':'，暂停这班车'))
   playIcon.setAttribute('href',paused?'#i-play':'#i-pause')
   listen.setAttribute('aria-pressed',String(wanted))
   buttonText(listen,wanted?'关掉雨声':'听雨')
 }
 function outside(){return Math.abs(time-CATCH)>.66}
 function draw(now=performance.now(),force=false){
   if(!open||(!force&&now-lastDraw<ms-1.4))return
   lastDraw=now
   if(lens){
    try{
     lens.render(time,angle,move,ds,less.matches,!paused)
     film.hidden=true;screen.setAttribute('aria-label',tag[angle][4])
     canvas.hidden=false;print.hidden=true
     mod('model');root.dataset.time=time.toFixed(5)
    }catch(e){lose(e)}
   }else{
    const src=post(angle,time)
    if(print.getAttribute('src')!==src)print.src=src
    const visibleFilm=canPlay&&angle==='road'&&gestureFrame&&film.readyState>=2
    film.hidden=!visibleFilm;print.hidden=visibleFilm;canvas.hidden=true
    root.dataset.time=time.toFixed(5)
   }
   if(angle==='glass'){
    const a=reverseAt(time)
    const x=clamp(.5-a.x*.11,.19,.81)
    holdout.style.setProperty('--target-x',x*100+'%')
    holdout.style.setProperty('--target-y','51.5%')
   }else{
    const x=clamp(.47+(10.91*(time-2.25)-11.94)*.104,.21,.79)
    holdout.style.setProperty('--target-x',x*100+'%')
    holdout.style.setProperty('--target-y','49.2%')
   }
 }
 function tick(t){
   raf=0
   if(!visible()){prior=0;return}
   const dt=prior?Math.min((t-prior)*.001,.065):0
   prior=t;ds+=dt
   if(!paused){
    if(canPlay&&gestureFrame&&angle==='road'&&!film.paused)time=Math.min(END,film.currentTime)
    else time=Math.min(END,time+dt)
    if(time>=END){paused=true;film.pause();stopAudio();releaseMusic()}
    sync()
   }
   const change=Math.abs(expected-move)>.0003
   if(change)move=less.matches?expected:move+(expected-move)*(1-Math.exp(-16*Math.max(.003,dt)))
   if(change||!paused||time>=END&&root.dataset.time!==time.toFixed(5))draw(t)
   if(isRun()||change)raf=requestAnimationFrame(tick)
 }
 function schedule(){
   if(!raf&&visible()){prior=0;raf=requestAnimationFrame(tick)}
 }
 function releaseMusic(){
   if(!musicOverridden)return
   musicOverridden=false
   ctx.score.visibility(document.hidden)
 }
 function stopAudio(){
   soundSeq++
   sound?.pause()
 }
 function startAudio(){
   const canHear=()=>wanted&&visible()&&(angle==='glass'||!paused)
   if(!canHear())return
   const a=sound??(sound=new Audio())
   const link=base(angle==='road'?'shore-sound.mp3':'window-sound.mp3')
   if(!a.dataset.bound){
      a.dataset.bound='1'
      a.addEventListener('loadedmetadata',()=>{if(canHear()&&angle==='road')try{a.currentTime=Math.min(a.duration-.06,time)}catch{}},{signal})
      a.addEventListener('playing',()=>{root.dataset.sound='playing'},{signal})
      a.addEventListener('pause',()=>{root.dataset.sound='silent'},{signal})
   }
   if(a.getAttribute('src')!==link){a.src=link;a.preload='auto'}
   a.volume=angle==='road'?.82:.78
   a.loop=angle==='glass'
   const gen=++soundSeq
   musicOverridden=true
   ctx.score.visibility(true)
   const begin=()=>{
     if(gen!==soundSeq||!canHear())return
     if(angle==='road')try{a.currentTime=time}catch{}
     const active=a.play()
     Promise.resolve(active).then(()=>{
       if(gen!==soundSeq||!canHear())a.pause()
     }).catch(()=>{
       if(gen!==soundSeq)return
       wanted=false;releaseMusic();sync()
       ctx.toast('这次没听见雨声。再按一次试试。')
     })
   }
   const original=ctx.score.audio
   if(original&&original.state==='running')original.suspend().then(begin,()=>{wanted=false;releaseMusic();sync()})
   else begin()
 }
 function hear(){
   if(!open)return
   if(wanted){wanted=false;stopAudio();releaseMusic();sync();return}
   wanted=true
   if(angle==='road'&&paused&&less.matches)ctx.toast('播放列车时会听见雨声。')
   if(angle==='road'&&(paused||time>=END-.01)&&!less.matches){
    if(time>=END-.01)time=.49
    paused=false
   }
   sync();startPassage();startAudio();schedule()
 }
 function startPassage(){
   if(lens||angle!=='road'||!open||!isRun())return
   const first=!film.getAttribute('src')
   gestureFrame=true
   if(first)film.src=base('passage.mp4')
   film.muted=true
   try{film.currentTime=time}catch{}
   film.play()?.catch(()=>{gestureFrame=false;film.hidden=true})
 }
 function state(p,manual=false){
   if(!open)return
   paused=!!p
   if(!paused&&time>=END-.025)time=.49
   if(paused){film.pause();if(angle==='road'){stopAudio();releaseMusic()}}
   else {if(manual)startPassage();startAudio()}
   sync();draw(performance.now(),true);schedule()
 }
 function seek(t){
   if(angle==='road'){stopAudio();releaseMusic()}
   film.pause();time=clamp(t,0,END);paused=true
   if(canPlay&&angle==='road'&&gestureFrame)try{film.currentTime=time}catch{}
   sync();draw(performance.now(),true)
 }
 function turn(){
   if(!open||turning)return
   const next=sw(angle),g=revision
   stopAudio();if(next==='road'||!wanted)releaseMusic()
   film.pause();paused=true
   if(outside()||!lens)time=CATCH
   const switchAt=()=>{
     if(g!==revision||!open)return
     turning=null
     angle=next
     expected=move=0
     root.dataset.move='none';gestureFrame=false
     sync();startAudio();draw(performance.now(),true);rail.textContent=angle==='glass'?'车窗。仍是列车经过的那一秒。':'道口。车没有重开。'
   }
   if(less.matches){switchAt();return}
   root.dataset.move=angle==='road'?'to-glass':'to-road'
   turning=setTimeout(switchAt,134)
 }
 function lose(){
   lens?.dispose();lens=null
   mod('frames')
   root.classList.remove('cross-pending')
   print.hidden=false;canvas.hidden=true
   draw(performance.now(),true)
 }
 function loadFallback(s){
   // An exact rendered contact print while the transport loads.
   if(!fallback)fallback=new Map()
   for(const which of ['road','glass']){
     const literal=art[which].filter((_,i)=>i===1||i===2)
     for(const [name] of literal){
       if(fallback.has(name))continue
       const im=new Image();im.decoding='async';fallback.set(name,im);im.src=base(name+'.webp')
     }
   }
 }
 async function openScene(options={}){
   if(open)return
   const seq=++revision
   abort=new AbortController()
   const linked=abort.signal
   open=true;root.dataset.sound='silent'
   angle='road';paused=true;stop=false;canPlay=false;gestureFrame=false;time=options.time??(less.matches?CATCH:.59)
   ds=time;move=expected=0;wanted=false;zeroed=true
   show();host.show(true)
   root.setAttribute('aria-busy','true')
   mod('loading');root.classList.add('cross-pending')
   print.src=post(angle,time);canvas.hidden=true;print.hidden=false
   sync();host.launchFocus(title)
   // On constrained devices keep the same cuts, but don't claim re-rendering.
   const okay=window.WebGL2RenderingContext!==undefined&&(!navigator.connection?.saveData)
   try{
     if(!okay)throw Error('Still images requested')
     const next=await Lens.open(canvas,linked,()=>{if(open&&seq===revision)lose()})
     if(seq!==revision||!open){next.dispose();return}
     lens=next
   }catch(e){
    if(seq!==revision||!open)return
    console.info('Using the still side of the crossing:',e?.message||e)
    mod('frames');loadFallback()
    time=options.time??CATCH
   }finally{
    if(seq===revision&&open){
      root.removeAttribute('aria-busy');root.classList.remove('cross-pending')
      const playOnce=!!lens&&options.play===true&&!less.matches&&!window.matchMedia('(prefers-reduced-data: reduce)').matches
      sync();draw(performance.now(),true)
      if(playOnce){
       // Playhead starts after the window-frame movement, not while images load.
       timeout=setTimeout(()=>{if(seq===revision&&open&&!stop&&paused&&zeroed)state(false)},190)
      }
    }
   }
 }
 function end(restore=true){
   if(!open)return
   open=false;revision++;turning&&clearTimeout(turning);turning=null
   clearTimeout(timeout);cancelAnimationFrame(raf);raf=0;prior=0
   abort?.abort();abort=null
   stopAudio();wanted=false;releaseMusic()
   film.pause();film.hidden=true;if(film.hasAttribute('src')){film.removeAttribute('src');film.load()}canPlay=false;gestureFrame=false
   scrub=null
   root.dataset.move='none'
   root.removeAttribute('aria-busy');root.classList.remove('cross-pending')
   root.hidden=true;host.show(false)
   canvas.hidden=true
   // Keep the existing GPU assets for a second cut in this very chapter only.
   // They are freed if leaving the chapter, and never cache across page loads.
   if(lens){lens.dispose();lens=null}
   const fresh=canvas.cloneNode(false);fresh.width=fresh.height=1;canvas.replaceWith(fresh);canvas=fresh
   if(restore)host.restoreFocus()
 }
 function pointerDown(e){
   if(e.button!==0||!e.isPrimary||!open||!e.target.closest('.cross-stage'))return
   scrub={id:e.pointerId,start:e.clientX,startV:e.clientY,move}
 }
 function pointerDrag(e){
   if(scrub?.id!==e.pointerId||!open)return
   const x=e.clientX-scrub.start,y=e.clientY-scrub.startV
   if(!scrub.taken){
    if(Math.abs(y)>10&&Math.abs(y)>Math.abs(x)){scrub=null;return}
    if(Math.abs(x)<8)return
    scrub.taken=true;screen.setPointerCapture(e.pointerId)
   }
   expected=clamp(scrub.move+x/Math.min(334,screen.clientWidth*.61),-1,1)
   if(less.matches){move=expected;draw(performance.now(),true)}
   else schedule()
 }
 function pointerUp(e){if(scrub?.id===e.pointerId)scrub=null}
 const pauseIfPanel=(v)=>{
   if(!open)return
   stop=v
   if(v){
    cancelAnimationFrame(raf);raf=0;prior=0;film.pause();stopAudio();releaseMusic()
   }else{
    if(!paused&&gestureFrame)startPassage();startAudio();draw(performance.now(),true);schedule()
   }
 }
 on(flip,'click',()=>{zeroed=false;turn()})
 on(holdout,'click',()=>{zeroed=false;turn()})
 on(film,'loadeddata',()=>{if(!open||lens)return;canPlay=true;draw(performance.now(),true)})
 on(film,'seeked',()=>{if(open&&gestureFrame)draw(performance.now(),true)})
 on(film,'ended',()=>{if(open&&!lens&&angle==='road'){time=END;state(true)}})
 on(play,'click',()=>{
    zeroed=false
    if(paused&&(time>=END-.02||!lens&&!canPlay)){angle='road';time=.51}
    state(!paused,true)
 })
 on(back,'click',()=>end())
 on(listen,'click',()=>{zeroed=false;hear()})
 on(knob,'input',()=>{zeroed=false;seek(Number(knob.value)*.001)})
 on(screen,'pointerdown',pointerDown)
 on(screen,'pointermove',pointerDrag)
 for(const e of ['pointerup','pointercancel','lostpointercapture'])on(screen,e,pointerUp)
 on(document,'click',e=>{
   if(open&&wanted&&e.target.closest('[data-score]')){wanted=false;stopAudio();releaseMusic();sync()}
 },{capture:true})
 on(document,'keydown',e=>{
   if(open&&wanted&&e.key.toLowerCase()==='v'&&!e.metaKey&&!e.ctrlKey&&!e.altKey){wanted=false;stopAudio();releaseMusic();sync()}
 },{capture:true})
 on(less,'change',()=>{if(open&&less.matches)state(true)})
 observer=new ResizeObserver(()=>{if(open)draw(performance.now(),true)})
 observer.observe(screen)
 return {root,isOpen:()=>open,open:openScene,close:end,
  pause(v){if(open){zeroed=false;state(v)}},suspend:pauseIfPanel,
  key(e){
   if(!open)return false
   const key=e.key.toLowerCase()
   if(key==='escape'){end();return true}
   if(key==='r'&&!e.repeat){zeroed=false;angle='road';time=.49;state(false,true);return true}
   if(key==='arrowright'||key==='arrowleft'){zeroed=false;seek(time+(key==='arrowright'?.122:-.122));return true}
   if(key===' '||key==='p'){zeroed=false;state(!paused,true);return true}
   return false
  },
  dispose(){
   observer?.disconnect();end(false);stopAudio();fallback?.clear();if(sound){sound.removeAttribute('src');sound.load();sound=null}
  }
 }
}

