// 潮汐手帖. The page is silent until a deliberate press; no storage, analytics,
// prefetches, external samples or timer-based sequencing. A new visit is silent.
export const cues = Object.freeze({
 window:'开往海的那面',supper:'两大瓶水',kamo:'河里的灯',platform:'对向列车',
 juso:'半份早餐',nara:'两座钟',stars:'人散以后',snow:'白的一页',
 album:'晾相片',return:'书签'
})
const fileFor=id=>new URL('./sound/'+id+'.mp3',import.meta.url)
const level=.72
function fade(param,now,goal,length) {
 // Safari does not implement cancelAndHoldAtTime.
 if(typeof param.cancelAndHoldAtTime==='function')param.cancelAndHoldAtTime(now)
 else { const start=param.value; param.cancelScheduledValues(now);param.setValueAtTime(start,now) }
 param.linearRampToValueAtTime(goal,now+length)
}
export class Score {
 constructor({context,load,state,report}) {
   this.create=context;this.load=load;this.state=state;this.report=report
   this.sceneId='window';this.enabled=false;this.hidden=false;this.version=0
   this.audio=null;this.current=null;this.flight=null;this.retiring=new Set()
 }
 setScene(id) {
   if(!Object.hasOwn(cues,id)||id===this.sceneId)return
   this.sceneId=id
   if(this.enabled&&!this.hidden)this.queue()
   this.state(this)
 }
 // Invoke synchronously from a button or keyboard gesture, not from a route.
 toggle() {
   this.enabled=!this.enabled
   if(this.enabled){
     try{this.audio??=this.create()}catch{this.fail();return}
     if(!this.hidden)this.queue()
   }else{
     this.cancel()
     this.silence(.13)
   }
   this.state(this)
 }
 cancel(){
   this.version++
   this.flight?.abort()
   this.flight=null
 }
 retire(voice,seconds){
   if(!voice)return
   const now=this.audio.currentTime
   this.retiring.add(voice)
   fade(voice.gain.gain,now,0,seconds)
   try{voice.source.stop(now+seconds+.015)}catch{this.drop(voice)}
 }
 drop(voice){
   voice.source.onended=null
   voice.source.disconnect();voice.gain.disconnect()
   this.retiring.delete(voice)
   if(!this.enabled&&!this.current&&!this.retiring.size&&this.audio?.state==='running')this.audio.suspend?.().catch(()=>{})
 }
 silence(delay){
   // A rapid on/off during a scene dissolve must also silence the tail.
   for(const voice of [...this.retiring])this.retire(voice,delay)
   this.retire(this.current,delay);this.current=null
 }
 fail(){
   this.cancel();this.silence(.11);this.enabled=false;this.state(this)
   this.report('这一页暂时没能播放音乐。再按一次可以重试。')
 }
 async queue(){
   this.cancel()
   const mark=this.version,id=this.sceneId,a=this.audio
   const valid=()=>this.version===mark&&this.enabled&&!this.hidden
   const fetcher=this.flight=new AbortController()
   try{
     // Keep the previous voice until the replacement is decoded. A user who
     // returns while the next movement is loading keeps the same playhead.
     const resume=a.resume()
     if(this.current?.id===id){await resume;return}
     const [bytes]=await Promise.all([this.load(fileFor(id),fetcher.signal),resume])
     if(!valid())return
     const buffer=await a.decodeAudioData(bytes)
     if(!valid())return
     const now=a.currentTime,source=a.createBufferSource(),gain=a.createGain()
     source.buffer=buffer;source.loop=true
     const voice={id,source,gain}
     source.connect(gain);gain.connect(a.destination)
     source.onended=()=>this.drop(voice)
     gain.gain.setValueAtTime(0,now)
     gain.gain.linearRampToValueAtTime(level,now+(this.current?1.35:.32))
     source.start(now)
     this.retire(this.current,1.16)
     this.current=voice
   }catch{
     if(valid())this.fail()
   }finally{
     if(this.flight===fetcher){this.flight=null;this.state(this)}
   }
 }
 visibility(hidden){
   if(this.hidden===hidden)return
   this.hidden=hidden
   if(hidden){
     this.cancel()
     if(this.audio&&this.audio.state!=='closed')this.audio.suspend?.().catch(()=>{})
   }else if(this.enabled)this.queue()
 }
 close(){
   this.cancel();this.enabled=false
   if(this.current)this.drop(this.current)
   this.current=null
   for(const voice of [...this.retiring])this.drop(voice)
   if(this.audio&&this.audio.state!=='closed')this.audio.close().catch(()=>{})
 }
}
export function createScore(report) {
 const state=m=>{
   const label=m.enabled?'关闭音乐':'开启音乐'
   for(const control of document.querySelectorAll('[data-score]')){
     const text=control.querySelector('span')
     if(text)text.textContent='音乐'
     control.setAttribute('aria-pressed',String(m.enabled))
     control.setAttribute('aria-label',label)
     control.setAttribute('title',label+' · '+cues[m.sceneId]+' (V)')
     control.toggleAttribute('data-loading',!!m.flight&&m.current?.id!==m.sceneId)
   }
 }
 const score=new Score({
   state,report,context:()=>new (window.AudioContext||window.webkitAudioContext)({latencyHint:'playback'}),
   load:async(url,signal)=>{
     const r=await fetch(url,{signal,credentials:'omit',mode:'same-origin'})
     if(!r.ok)throw Error('Audio unavailable')
     return r.arrayBuffer()
   }
 })
 score.refresh=()=>state(score)
 score.refresh()
 document.addEventListener('click',e=>{
   if(e.target.closest('[data-score]'))score.toggle()
 })
 document.addEventListener('keydown',e=>{
   if(e.defaultPrevented||e.ctrlKey||e.metaKey||e.altKey||e.isComposing||e.repeat||e.key.toLowerCase()!=='v')return
   if(e.target.closest('input,textarea,select,[contenteditable]'))return
   e.preventDefault();score.toggle()
 })
 document.addEventListener('visibilitychange',()=>score.visibility(document.hidden))
 window.addEventListener('pagehide',e=>e.persisted?score.visibility(true):score.close())
 window.addEventListener('pageshow',()=>score.visibility(document.hidden))
 return score
}
