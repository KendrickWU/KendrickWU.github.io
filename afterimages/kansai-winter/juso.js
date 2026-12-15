import { $, $$, button, label, reduced, storage, parts } from './catalog.js'
import { clamp,ease } from './optics.js'
import { Morning, glass, thin } from './breakfast-camera.js'
import { words, plain } from './notebook.js'
const arrow=label('next','arrow'),back=label('back','back')
const days='〇一二三四五六七'
const date=n=>'第'+days[n]+'天'
const half='给明早留一句'
const essays=[
  ['一个人的分量','很少在旅行的时候，\n买一整盒鸡蛋。','站在货架前，掰着手指算了算，\n我还有几个早晨在这里。'],
  ['隔壁','第一天，被烧水的声音吵醒。','是隔壁。我的水壶还没插电。'],
  ['椅子','把椅子往左挪了一点，\n纸上就不晃眼睛了。','身后那块地板，踩上去会响。'],
  ['东口','前天从车站回来要看地图。','今天一路想的，全是\n上午没写完的那句话。'],
  ['洗衣服','把几件衬衣攒到今天一起洗。','等它脱水的工夫，\n居然又写了一页。'],
  ['天气预报','说是下午要下雨。','真好。今天有理由\n待在房里了。'],
  ['数错了','鸡蛋已经吃完了。','我又算了一遍。\n可是明天早晨，我明明还在。']
]
const orange=['还好','桌上还有两个橘子。','剥了一个。']
const read=['留个开头','有时我故意把最后一句写到一半。','好让明天的自己\n一坐下来就知道从哪里写起。']
const exit=['十三','从奈良回来，\n又碰见了这两个字。','这回是地名，念作じゅうそう。\n记住东口，别跟着人群走错了。']
const water=['隔着淀川','在对岸等绿灯时，\n想过几次要去那栋楼上看看。','等搬到河这边，倒是每天\n先在窗户里看它。']
const title={desk:'窗下，天亮以前',eggs:'一盒鸡蛋',orange:'第七天的橘子',page:'留个开头',gate:'阪急十三站东口',river:'隔着淀川看梅田'}
const credit={desk:'原创三维预写 · 窗外景物据 Sakai Yayoi，CC0 · 笔记中的照片为吴洪帆旧作',eggs:'原创三维预写 · 早餐桌，非实拍',orange:'原创三维预写 · 橘子，非实拍',page:'原创三维预写 · 左页照片为吴洪帆伊豆热川旧作',gate:'NatsuTV · 阪急十三站东口 · 2025 · CC0 · 实拍取景',river:'Sakai Yayoi · 淀川与梅田 · 2026 · CC0 · 实拍取景'}
const source={desk:'桌边　／　三维预写',eggs:'静物　／　三维预写',orange:'静物　／　三维预写',page:'手帖　／　预写与旧照',gate:'东口　／　实拍 2025',river:'淀川　／　实拍 2026'}
const hearing={desk:'窗外是天亮前的梅田。木桌上有书、咖啡和六个鸡蛋。',eggs:'蓝色亚麻布，陶杯，半打装的纸托。',orange:'褪下的橘子皮躺在瓷盘里。',page:'手帖的左页是伊豆热川站台的镜子，右页摊在冬日的阳光里。',gate:'阪急十三站东口的检票口。',river:'隔着淀川望向梅田天际线。'}
const html=`
<section id="juso" class="full" data-key="desk" aria-labelledby="j-heading">
 <div class="j-proof">
   <figure id="j-stage" aria-label="透过晨光看一张桌子" role="img">
     <img id="j-seed" src="./images/room-dawn.webp" alt="" decoding="async" draggable="false">
     <canvas id="j-emulsion" aria-hidden="true"></canvas>
     <canvas id="j-vapour" aria-hidden="true"></canvas>
     <div class="j-notch" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
   </figure>
   <div id="j-impress">
      <button type="button" id="j-origin" aria-label="影像出处"></button>
      <button type="button" id="j-finder">${label('frame')}<span>取景</span></button>
   </div>
   <div id="j-turn" hidden role="status">翻页中</div>
 </div>
 <section id="j-copy">
   <div class="j-place"><i></i><span id="j-stamp">大阪　十三</span></div>
   <div class="j-body">
    <h1 id="j-heading" tabindex="-1" aria-live="polite">一个人的分量</h1>
    <div id="j-lines"></div>
    <div class="j-deck" hidden>
      <button type="button" id="j-clock">等天亮</button>
      <span><input id="j-light" type="range" aria-label="从台灯到日光" min="0" max="1000" step="1" value="0"></span>
      <small id="j-time">日光</small>
    </div>
    <div class="j-dates" hidden role="group" aria-label="几个早晨"></div>
    <div id="j-letter" hidden>
      <form id="j-form" hidden>
        <label for="j-note">写给明天早晨</label>
        <textarea id="j-note" placeholder="从这里写起。" rows="3" maxlength="256" spellcheck="false"></textarea>
        <div id="j-measure"><small aria-live="polite" id="j-counter">0 / 44</small><button type="button" id="j-drop">取消</button><button type="submit" id="j-keep">留在桌上</button></div>
        <small id="j-private">仅保存在这个浏览器。拍下这页，字也会在照片里。</small>
      </form>
      <div id="j-out"><p></p><button type="button" id="j-erase" hidden>擦掉这行</button></div>
    </div>
    <div class="j-select">
      <button id="j-next" class="rule" type="button"><span>数数看</span>${arrow}</button>
      <button id="j-beside" type="button"></button>
    </div>
   </div>
   <div class="j-end">
     <button type="button" id="j-prev">${back}<span>十三站</span></button>
     <a href="#stars">去看花火${arrow}</a>
   </div>
 </section>
 <div id="j-camera" class="full" hidden>
  <div class="j-top">
   <button type="button" id="j-close">${back}收起</button>
   <button type="button" id="j-hush">${label('focus')}<span>净画面</span></button>
  </div>
  <div class="j-base">
    <button type="button" id="j-lens">1 ×</button>
    <button type="button" id="j-release" aria-label="拍下这一页"><i></i></button>
    <button type="button" id="j-chair">往右挪</button>
  </div>
  <div id="j-hint"></div>
 </div>
</section>`

function chapterNotes(){
 return '<small>大阪　十三　／　画外</small><h2>这张桌子不在房型图里</h2>'+
 '<p>我想找一间放得下这种桌子的房间。上午写几页，下午从东口走回来，恰好够我把这几天过熟。</p>'+
 '<p class="fine">这里的清晨、光线与房间是预写，不是酒店记录。桌上的两大瓶水来自热川的旧文，笔记本里是那年站台上的镜子。窗外借用了 Sakai Yayoi 在淀川边拍的梅田天际线，并不代表某间公寓的真实视野。</p>'+
 '<p class="fine">桌面可以左右挪动视线。六个早晨的鸡蛋，和第七天的橘子，用同一套物件分别布光拍摄。翻到东口和淀川，可以看到两张单独标明的实拍照片。</p>'+
 '<a class="rule" href="./credits.html#juso" target="_blank" rel="noopener noreferrer">看影像出处</a>'
}
export function mountJuso(ctx){
 const {main,reader,signal,journey}=ctx
 main.innerHTML=html
 const host=$('#juso'),stage=$('#j-stage'),exposure=$('#j-emulsion'),vapour=$('#j-vapour'),seed=$('#j-seed')
 const body=$('#j-copy'),impress=$('#j-impress'),heading=$('#j-heading'),lines=$('#j-lines'),stamp=$('#j-stamp')
 const pageInfo=$('#j-origin'),next=$('#j-next'),beside=$('#j-beside'),prev=$('#j-prev')
 const marker=$('.j-dates'),light=$('#j-light'),dawn=$('#j-clock'),deck=$('.j-deck')
 const letter=$('#j-letter'),form=$('#j-form'),text=$('#j-note'),measure=$('#j-counter'),reply=$('#j-out')
 const box=$('#j-camera'),trigger=$('#j-release'),lens=$('#j-lens'),chair=$('#j-chair'),tip=$('#j-hint')
 const find=$('#j-finder'),operate=$('#j-close'),busy=$('#j-turn')
 const film=new Morning(signal),buffer=document.createElement('canvas')
 const observe=(el,kind,fn,opt={})=>el.addEventListener(kind,fn,{...opt,signal})
 const press=(el,fn)=>button(el,fn,signal)
 const restore=journey.kitchen||{}
 let view={key:'desk',x:.488,y:.495,scale:1,seat:0,days:0,light:.004,elapsed:1.42,...restore,text:plain(journey.letter??storage('juso-line')??'')}
 let request=0,turn=0,ready=false,paused=ctx.paused,hidden=false,shot=false,inCamera=false,hush=false,editing=false
 let anim=0,refine=0,rise=0,breath=0,previous=0,drag=null,quiet=0
 let go=()=>{},step=()=>{},again=()=>{},backLetter='desk'
 const interactive=()=>ready&&!hidden&&!shot&&!signal.aborted
 const safe=()=>!hidden&&!signal.aborted
 function focus(k){
  const f={desk:[.49,.5],eggs:[.525,.486],orange:[.5,.5],page:[.585,.591],river:[.53,.5],gate:[.47,.5]}[k]
  view.x=f[0];view.y=f[1];view.scale=1
 }
 function keep(){
  const {key,x,y,scale,seat,days,light}=view
  journey.kitchen={key,x,y,scale,seat,days,light}
 }
 function sunlight(t){
   view.light=clamp(t)
   light.value=String(Math.round(view.light*1000))
   light.style.setProperty('--part',(100*view.light).toFixed(3)+'%')
   dawn.textContent=view.light<.52?'等天亮':'开台灯'
   light.setAttribute('aria-valuetext',view.light<.04?'台灯':view.light>.96?'日光':'日光 '+Math.round(view.light*100)+'%')
   chair.textContent=view.key==='desk'?(view.light>.5?'开台灯':'看晨光'):'复位'
 }
 function stopRise(){cancelAnimationFrame(rise);rise=0}
 function clock(){
   if(!interactive()||view.key!=='desk')return
   stopRise()
   const a=view.light,b=a>=.5?0:1,t0=performance.now()
   if(paused||reduced.matches){sunlight(b);draw();return}
   function tick(t){
     if(!interactive()){rise=0;return}
     const q=clamp((t-t0)/1840)
     sunlight(a+(b-a)*ease(q));draw(q<1)
     rise=q<1?requestAnimationFrame(tick):0
   }
   rise=requestAnimationFrame(tick)
 }
 function mist(force){
    if(!safe()||!ready||shot)return
    const a=performance.now()
    if(!force&&a-previous<70)return
    if(previous&&!paused)view.elapsed+=Math.min(134,a-previous)*.001
    previous=a
    film.drawSteam(vapour,view)
 }
 function air(){
   cancelAnimationFrame(breath);breath=0;previous=0
   if(!interactive()||!['desk','eggs'].includes(view.key))return
   mist(true)
   if(paused)return
   function drift(){
     if(!interactive()||paused){breath=0;return}
     mist(false);breath=requestAnimationFrame(drift)
   }
   breath=requestAnimationFrame(drift)
 }
 function refresh(){
    if(!interactive())return
    cancelAnimationFrame(anim);anim=0
    const {width:w,height:h}=stage.getBoundingClientRect()
    if(w<2||h<2)return
    const scale=Math.min(1.17,636/Math.max(w,h))
    vapour.width=Math.round(w*scale);vapour.height=Math.round(h*scale)
    draw(true);air()
 }
 async function expose(hurry){
   anim=0
   if(!interactive())return
   const requestId=++request,stays=()=>interactive()&&request===requestId
   const snap={...view,hurry},width=stage.clientWidth,height=stage.clientHeight
   if(width<2||height<2)return
   const g=film.data[snap.key]
   const short=snap.key==='desk'&&hurry
   const max=short?(thin()?284000:431000):(thin()?1380000:2620000)
   const q=Math.min(Math.max(1,devicePixelRatio||1),Math.sqrt(max/(width*height)),Math.max(g.w/width,g.h/height))
   const w=Math.max(4,Math.round(width*q)),h=Math.max(4,Math.round(height*q))
   try{
     const t=performance.now()
     if(!await film.record(buffer,w,h,snap,stays,!hurry&&snap.key==='desk',false)||!stays())return
     if(exposure.width!==w||exposure.height!==h){exposure.width=w;exposure.height=h}
     exposure.getContext('2d',{alpha:false}).drawImage(buffer,0,0)
     mist(true);keep()
     if(typeof window.notePaint==='function')window.notePaint(t,performance.now()-t,{trainSecond:snap.light},short?'Juso-motion':'Juso-still')
     if(!seed.hidden)seed.hidden=true
     busy.hidden=true
   }catch(e){if(stays()){busy.hidden=true;ctx.toast('这一页没能显出来。换个角度再试。');console.error(e)}}
 }
 function draw(hurry=false){
   ++request;clearTimeout(refine)
   if(!interactive())return
   if(!anim)anim=requestAnimationFrame(()=>expose(hurry))
   if(hurry)refine=setTimeout(()=>{if(!drag&&!rise&&interactive())expose(false)},156)
 }
 function tab(el,title,fn,enable=true){
   el.hidden=!title;const caption=$('span',el)||el
   caption.textContent=title||''
   el.disabled=!enable
   return fn||(()=>{})
 }
 function prose(){
   const {key,days:n}=view
   const wordsByDay=key==='desk'?essays[0]:key==='eggs'?essays[n]:key==='orange'?orange:key==='page'?read:key==='gate'?exit:water
   stamp.textContent=key==='desk'?'大阪　／　十三':key==='eggs'?(n?date(n):'六个早晨'):key==='orange'?'第七天':key==='page'?'一月　／　手帖':key==='gate'?'阪急　／　东口':'淀川　／　左岸与右岸'
   let story=key==='eggs'&&!n?['半打','一个人，一天一个。','六个，刚刚好。']:wordsByDay
   if(key==='desk'&&journey.supper>=2)story=[essays[0][0],'上次在热川，拎回去的是两大瓶水。','这回在超市犹豫了好一阵。\n一个人，买一整盒鸡蛋？']
   if(key==='gate'&&!journey.nara)story=['十三','在大阪，这个地名念作じゅうそう。','这次认一下东口，\n别跟着人群走错了。']
   heading.textContent=story[0]
   lines.replaceChildren(...story.slice(1).map(t=>parts('p',{text:t})))
   lines.hidden=key==='page'&&(editing||!!view.text)
   letter.hidden=key!=='page';form.hidden=!editing;reply.hidden=editing||!view.text
   $('p',reply).textContent=view.text;$('#j-erase').hidden=!view.text
   stage.setAttribute('aria-label',hearing[key]+(key==='eggs'?'还剩'+(6-n)+'个鸡蛋。':key==='page'&&view.text?'右页：'+view.text:''))
   deck.hidden=key!=='desk';marker.hidden=key!=='eggs'
   pageInfo.textContent=source[key];pageInfo.setAttribute('aria-label',source[key]+'，看影像出处')
   $('.j-select').hidden=editing
   if(key==='desk'){
     go=tab(next,'数数看',()=>change('eggs',0))
     step=tab(beside,view.text?'读那一句':half,()=>change('page'))
     again=tab(prev,'去东口',()=>change('gate'))
   }else if(key==='eggs'){
     go=tab(next,n===6?'还有明天':n?'又过一天':'吃一个',()=>n===6?change('orange'):consume(n+1))
     step=tab(beside,'打开手帖',()=>change('page'))
     again=tab(prev,n?'前一天':'回桌前',()=>n?consume(n-1):change('desk'))
     $$('.j-day',marker).forEach((b,i)=>{b.dataset.used=String(i<n);b.setAttribute('aria-pressed',String(n===i+1))})
   }else if(key==='orange'){
     go=tab(next,view.text?'读那一句':half,()=>change('page'))
     step=tab(beside,'到淀川去',()=>change('river'))
     again=tab(prev,'第六天',()=>change('eggs',6))
   }else if(key==='page'){
     go=tab(next,view.text?'改这一句':'写一句',()=>edit(true))
     step=tab(beside,view.text?'拍下这页':'数数鸡蛋',()=>view.text?snap():change('eggs',0))
     again=tab(prev,editing?'取消':backLetter==='orange'?'第七天':backLetter==='eggs'?'早饭':'回桌前',()=>editing?edit(false):change(backLetter))
   }else if(key==='gate'){
     go=tab(next,'走到淀川',()=>change('river'))
     step=tab(beside,'回到桌前',()=>change('desk'))
     again=tab(prev,'奈良站',()=>ctx.go('nara'))
   }else{
     go=tab(next,'回桌前',()=>change('desk'))
     step=tab(beside,'盘里的橘子',()=>change('orange'))
     again=tab(prev,'十三东口',()=>change('gate'))
   }
   for(const b of $$('button,input',host))if(!b.closest('.j-end'))b.disabled=!ready||shot
   host.dataset.key=key
   light.disabled=!ready||shot
   sunlight(view.light)
   lens.textContent=(view.scale.toFixed(1).replace(/\.0$/,''))+' ×'
 }
 async function change(key,n,first=false){
   if(signal.aborted||shot)return
   if(key==='page'&&view.key!=='page')backLetter=['eggs','orange'].includes(view.key)?view.key:'desk'
   stopRise();ready=false;editing=false;drag=null;air();++request
   const id=++turn
   const pending=setTimeout(()=>{if(!signal.aborted&&turn===id)busy.hidden=false},390)
   prose()
   try{
    await film.use(key)
    if(signal.aborted||turn!==id)return
    if(!first||key!==view.key)focus(key)
    else if(restore.key){view.scale=1;focus(key)}
    view.key=key;if(n!==undefined)view.days=n
    ready=true
    if(film.broken&&key==='desk'){view.seat=+(view.seat>=.5);if(first)ctx.toast('这台设备显示两个固定机位。')}
    prose();refresh()
    if(!first&&!reduced.matches){
      $('.j-body').animate([{opacity:.16,transform:'translateY(3px)'},{opacity:1,transform:'none'}],{duration:346,easing:'ease-out'})
    }
   }catch(e){
    if(signal.aborted||turn!==id)return
    ready=!!film.data[view.key]
    busy.hidden=true;prose()
    if(!ready){$('#j-heading').textContent='这扇窗没能打开';go=tab(next,'再试一次',()=>change(key,n));next.disabled=false}
    ctx.toast('需要的底片还没传完，请再试一次。');console.error(e)
   }finally{clearTimeout(pending)}
 }
 function consume(n){
    if(!interactive())return
    view.days=clamp(n,0,6);prose();draw()
    if(!reduced.matches)lines.animate([{opacity:.04},{opacity:1}],{duration:288})
 }
 function edit(open){
   editing=open;host.classList.toggle('editing',open)
   if(open){text.value=view.text}
   prose()
   if(open){count();text.focus({preventScroll:true});text.setSelectionRange(text.value.length,text.value.length)}
   else next.focus({preventScroll:true})
 }
 function count(){
   const n=words(text.value).length;measure.textContent=n+' / 44'
   $('#j-keep').disabled=n>44||!n
   text.setAttribute('aria-invalid',String(n>44))
 }
 function rewrite(str){
   view.text=plain(str);journey.letter=view.text
   const stored=storage('juso-line',view.text||null)
   edit(false);draw()
   ctx.toast(stored?(view.text?'留在这台设备的手帖里了。':'手帖擦干净了。已拍的照片不变。'):'这里只能暂存。离开前请拍下这一页。')
 }
 function camera(on){
    if(!interactive()||editing)return
    inCamera=on;hush=false;drag=null
    document.body.classList.toggle('finder',on)
    ctx.header.inert=on;body.inert=on;impress.inert=on
    host.classList.toggle('j-framing',on);host.classList.remove('j-hide')
    box.hidden=!on
    tip.textContent=view.key==='desk'?'横向挪动座位，双击拉近。':'拖动取景，双击拉近。'
    clearTimeout(quiet);tip.hidden=false;quiet=setTimeout(()=>{tip.hidden=true},5100)
    clearTimeout(tapper);if(!on)focus(view.key)
    prose();refresh()
    ;(on?operate:find).focus({preventScroll:true})
 }
 function clean(){
   if(!inCamera||!interactive())return
   hush=!hush;host.classList.toggle('j-hide',hush)
   if(hush)tip.hidden=true
 }
 function zoom(delta,px=.5,py=.5){
   if(!interactive()||!inCamera)return
   const w=stage.clientWidth,h=stage.clientHeight,geo=film.data[view.key],a=glass(w,h,geo,view)
   view.scale=clamp(delta??(view.scale<1.3?1.47:view.scale<1.88?2.1:1),1,2.36)
   const b=glass(w,h,geo,view)
   view.x=clamp(a[0]+px*a[2]-(px-.5)*b[2],b[2]/2,1-b[2]/2)
   view.y=clamp(a[1]+py*a[3]-(py-.5)*b[3],b[3]/2,1-b[3]/2)
   lens.textContent=view.scale.toFixed(1).replace(/\.0$/,'')+' ×';draw(true)
 }
 async function snap(){
   if(!interactive()||editing)return
   stopRise();shot=true;++request;air();prose()
   const frame={...view},g=film.data[frame.key]
   const ratio=exposure.width/exposure.height||1,crop=glass(ratio,1,g,frame)
   const width=Math.round(Math.min(2440,2440*ratio,Math.sqrt(3690000*ratio),g.w*crop[2]))
   const height=Math.round(width/ratio)
   const print=document.createElement('canvas')
   try{
     if(!await film.record(print,width,height,frame,()=>!signal.aborted,true)||signal.aborted)return
     const caption=frame.key==='eggs'?(frame.days?date(frame.days)+'，还剩'+(6-frame.days)+'个':'六个早晨'):
       frame.key==='desk'?(frame.light<.4?'天亮以前':'天亮以后'):title[frame.key]
     await ctx.print(print,{caption:'十三　'+caption,credit:credit[frame.key],real:['gate','river'].includes(frame.key)})
   }catch(e){if(!signal.aborted){ctx.toast('这一张没能冲好。');console.error(e)}}
   finally{shot=false;if(!signal.aborted){prose();air();draw()}}
 }
 for(let i=1;i<=6;i++){
  const b=parts('button',{type:'button',class:'j-day','aria-label':date(i)+'，还剩'+(6-i)+'个鸡蛋'})
  b.append(parts('i'));marker.append(b);press(b,()=>consume(i))
 }
 press(next,()=>go());press(beside,()=>step());press(prev,()=>again())
 press(pageInfo,()=>ctx.leaf(chapterNotes(),'j-credits'))
 press(find,()=>camera(true));press(operate,()=>camera(false));press(trigger,snap)
 press(dawn,clock);press(lens,()=>zoom());press($('#j-hush'),clean)
 press(chair,()=>{if(view.key==='desk')clock();else{focus(view.key);prose();draw()}})
 press($('#j-drop'),()=>edit(false));press($('#j-erase'),()=>rewrite(''))
 observe(form,'submit',e=>{e.preventDefault();const str=words(text.value);if(str.length&&str.length<=44)rewrite(text.value)})
 observe(text,'input',count)
 observe(light,'input',()=>{stopRise();sunlight(+light.value/1000);draw(true)})
 observe(light,'change',()=>draw())
 const fingers=new Map()
 const dist=()=>{const [a,b]=fingers.values();return Math.hypot(a.x-b.x,a.y-b.y)}
 observe(stage,'pointerdown',e=>{
   if(!interactive()||editing||e.button!==0||fingers.size>=2)return
   stage.setPointerCapture(e.pointerId);fingers.set(e.pointerId,{x:e.clientX,y:e.clientY})
   const clip=glass(stage.clientWidth,stage.clientHeight,film.data[view.key],view)
   drag={x:e.clientX,y:e.clientY,v:{...view},clip,d:fingers.size===2?dist():0,multi:fingers.size>1}
 })
 observe(stage,'pointermove',e=>{
   if(!drag||!interactive()||!fingers.has(e.pointerId))return
   fingers.set(e.pointerId,{x:e.clientX,y:e.clientY})
   if(fingers.size===2){
     if(drag.d>24&&inCamera)zoom(drag.v.scale*dist()/drag.d)
     return
   }
   const dx=(e.clientX-drag.x)/stage.clientWidth,dy=(e.clientY-drag.y)/stage.clientHeight
   const [x,y,w,h]=drag.clip
   if(view.key==='desk'&&view.scale<=1.006){
      view.seat=clamp(drag.v.seat-dx*2.1)
      if(film.broken)view.seat=+(view.seat>=.5)
      if(!inCamera&&Math.abs(dy)>.08){stopRise();sunlight(drag.v.light-dy*1.33)}
   }
   view.x=clamp(x+(.5-dx)*w,w/2,1-w/2)
   view.y=clamp(y+(.5-dy)*h,h/2,1-h/2);draw(true)
 })
 let firstTap=-1,tapper=0
 const release=e=>{
   fingers.delete(e.pointerId)
   if(!drag)return
   const single=!drag.multi&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5&&e.type==='pointerup'
   drag=null;draw()
   if(!single)return
   if(inCamera){
     const t=performance.now()
     if(firstTap>0&&t-firstTap<289){clearTimeout(tapper);zoom();firstTap=-1}
     else{firstTap=t;tapper=setTimeout(()=>clean(),301)}
   }else if(view.key==='eggs')go()
   else if(view.key==='desk'){
     const r=stage.getBoundingClientRect(),g=film.data.desk,a=glass(r.width,r.height,g,view)
     const x=a[0]+(e.clientX-r.left)*a[2]/r.width,y=a[1]+(e.clientY-r.top)*a[3]/r.height
     if(y>.719&&x>.244&&x<.733)change('page')
     else if(y>.597&&y<.77&&x>.47&&x<.72)change('eggs',0)
     else if(y<.482&&x<.424)clock()
     else if(y<.49&&x>=.42)change('river')
     else if(x>.681&&y>.58)change('orange')
     else clock()
   }else if(view.key==='page'&&!view.text)edit(true)
   else camera(true)
 }
 for(const name of ['pointerup','pointercancel','lostpointercapture'])observe(stage,name,release)
 observe(stage,'wheel',e=>{
   if(!inCamera||e.ctrlKey)return
   e.preventDefault();const r=stage.getBoundingClientRect()
   zoom(view.scale*Math.exp(-e.deltaY*.00125),(e.clientX-r.x)/r.width,(e.clientY-r.y)/r.height)
 },{passive:false})
 const ro=new ResizeObserver(refresh);ro.observe(stage)
 change(view.key,view.days,true)
 return {
  key(e){
   const k=e.key.toLowerCase()
   if(editing){if(k==='escape'){edit(false);return true}return false}
   if(!interactive())return false
   if(k==='c'||k==='escape'&&inCamera){camera(!inCamera);return true}
   if(k==='h'&&inCamera){clean();return true}
   if(k===' '&&inCamera){snap();return true}
   if(k==='+'||k==='='||k==='-'){if(!inCamera)camera(true);zoom(view.scale+(k==='-'?-.21:.21));return true}
   if(k==='arrowleft'||k==='arrowright'||k==='arrowup'||k==='arrowdown'){
      const right=k==='arrowright'?1:k==='arrowleft'?-1:0,down=k==='arrowdown'?1:k==='arrowup'?-1:0
      if(view.key==='desk'&&view.scale<=1.004){
        if(right)view.seat=clamp(view.seat+right*(film.broken?1:.16))
        if(down){stopRise();sunlight(view.light-.123*down)}
      }else if(inCamera){view.x=clamp(view.x+right*.052);view.y=clamp(view.y+down*.052)}
      else{if(right+down>0)go();else again();return true}
      draw(true);return true
   }
   return false
  },
  pause(b){paused=b;if(paused){stopRise();draw()}air()},
  suspend(b){hidden=b;air();if(b){stopRise();++request}else refresh()},
  destroy(){cancelAnimationFrame(anim);cancelAnimationFrame(breath);stopRise();clearTimeout(refine);clearTimeout(quiet);clearTimeout(tapper);ro.disconnect();film.close();buffer.width=buffer.height=1}
 }
}
