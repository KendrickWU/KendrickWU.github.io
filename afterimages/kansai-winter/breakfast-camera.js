import { asset, picture } from './catalog.js'
import { Bank, copyPlate, quartzProgram } from './quartz.js'
import { clamp } from './optics.js'
import { steam,write,lerp } from './notebook.js'

const source=key=>asset('room-'+key)
const id=key=>source(key+'.webp')
const rect=(a,b,c,d)=>[a,b,c,d]
export function glass(width,height,film,at){
 const r=(width/height)/(film.w/film.h)
 const k=(at.scale||1)
 const w=Math.min(1,r)/k,h=Math.min(1,1/r)/k
 const cx=at.x??.5,cy=at.y??.5
 return rect(clamp(cx-.5*w,0,1-w),clamp(cy-.5*h,0,1-h),w,h)
}
export function roomPass(b,geo,clip,view){
 const args=b.params
 args.set(clip);args.set(geo.eye,4)
 args.set(geo.right,7);args.set(geo.up,10);args.set(geo.fwd,13)
 args[16]=geo.fx;args[17]=geo.fy
 args.set([view.seat,geo.baseline,view.light,Number(!!view.hurry)],24)
}
const getJSON=async (key,signal)=>{
 const res=await fetch(source(key+'.json'),{signal})
 if(!res.ok)throw Error('Missing plate calibration '+key)
 const info=await res.json()
 if(!(info.w>0&&info.h>0&&info.w*info.h<7e6))throw Error('Bad calibration')
 return info
}
export const thin=()=>Boolean(navigator.deviceMemory&&navigator.deviceMemory<=4)||innerWidth<650
const pause=()=>new Promise(ok=>requestAnimationFrame(ok))
export class Morning{
 constructor(signal){
  this.signal=signal;this.items=new Map();this.photos={};this.data={};this.broken=false
 }
 use(key){
  if(this.items.has(key))return this.items.get(key)
  const item=this.#load(key).catch(e=>{this.items.delete(key);throw e})
  this.items.set(key,item)
  return item
 }
 async #load(key){
  if(key==='desk'){
    const geo=await getJSON('eyes',this.signal);this.data.desk=geo
    const names=['before-left','early-left','left-z','before-right','early-right','right-z']
    try{
     const program=await quartzProgram(this.signal),b=new Bank(program)
     const n=thin()?1550:0
     for(let k=0;k<names.length;k++){
       const image=await picture(id(names[k]),'auto',this.signal)
       if(this.signal.aborted)throw this.signal.reason
       const rg=k%3===2
       copyPlate(image,k+30,rg?0:n,undefined,b)
       if(k%3===1)await pause()
     }
     b.scanlines()
     this.bank=b
    }catch(e){
     if(this.signal.aborted)throw e
     // Without the depth evaluator only expose the two actual views.
     this.broken=true
     for(const file of names.filter(n=>!n.endsWith('-z')))this.photos[file]=await picture(id(file),'auto',this.signal)
    }
    return geo
  }
  const files=key==='eggs'?['six','mornings']:[key]
  const calibration=key==='eggs'?'tray':key==='page'?'page':null
  const [geo,images]=await Promise.all([
    calibration?getJSON(calibration,this.signal):null,
    Promise.all(files.map(t=>picture(id(t),'auto',this.signal)))
  ])
  files.forEach((t,i)=>this.photos[t]=images[i])
  this.data[key]=geo||{w:images[0].naturalWidth,h:images[0].naturalHeight}
  return this.data[key]
 }
 async desk(c,w,h,view,clip,stamp,cooperative){
   const b=this.bank,geo=this.data.desk
   if(!b){
     const e=view.seat<.5?'left':'right'
     for(const [i,key]of ['before-','early-'].entries()){
       c.globalAlpha=i?view.light:1
       this.fit(c,this.photos[key+e],clip,w,h)
     }
     c.globalAlpha=1;return true
   }
   b.resize(w,h);roomPass(b,geo,clip,view)
   const line=cooperative?Math.max(6,Math.floor(85200/w)):h
   let then=performance.now()
   for(let y=0;y<h;y+=line){
     if(!stamp())return false
     b.x.quartz_room(y,Math.min(y+line,h))
     if(cooperative&&performance.now()-then>8&&y+line<h){
       await pause();then=performance.now()
     }
   }
   if(!stamp())return false
   c.putImageData(new ImageData(b.rgba,w,h),0,0)
   return true
 }
 fit(c,p,clip,w,h) {
   const a=p.naturalWidth||p.width,b=p.naturalHeight||p.height
   c.imageSmoothingQuality='high'
   c.drawImage(p,clip[0]*a,clip[1]*b,clip[2]*a,clip[3]*b,0,0,w,h)
 }
 tray(c,v,clip,w,h){
   this.fit(c,this.photos.six,clip,w,h)
   if(v.days<=0)return
   const {crop:[x,y,tw,th],w:a,h:b}=this.data.eggs
   const j=6-Math.max(1,Math.min(6,Math.round(v.days)))
   const sx=tw*(j%2),sy=th*Math.floor(j/2)
   // The morning plates share the same physical lighting, but Cycles shot
   // noise and the cups' contact bounces differ. Let one cotton weave run
   // continuously across all six framings instead of pasting a sharp patch.
   if(this.variant!==j){
      const tile=this.tile||(this.tile=document.createElement('canvas'))
      tile.width=tw;tile.height=th
      const q=tile.getContext('2d')
      q.drawImage(this.photos.mornings,sx,sy,tw,th,0,0,tw,th)
      q.globalCompositeOperation='destination-in'
      for(const [a,b,width]of [[tw,0,47],[0,th,33]]){
        const grad=q.createLinearGradient(0,0,a,b),edge=width/(a||b)
        for(const [t,s] of [[0,0],[.15,.05],[.5,.5],[.85,.95],[1,1]]){
          grad.addColorStop(t*edge,'rgba(0,0,0,'+s+')')
          grad.addColorStop(1-t*edge,'rgba(0,0,0,'+s+')')
        }
        q.fillStyle=grad;q.fillRect(0,0,tw,th)
      }
      q.globalCompositeOperation='source-over'
      this.variant=j
   }
   c.drawImage(this.tile,0,0,tw,th,
     (x/a-clip[0])*w/clip[2],(y/b-clip[1])*h/clip[3],
     tw*w/(a*clip[2]),th*h/(b*clip[3]))
 }
 async record(canvas,w,h,view,stamp=()=>true,cooperative=false,keepSteam=true){
    const g=this.data[view.key]
    const clip=glass(w,h,g,view)
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    const c=canvas.getContext('2d',{alpha:false})
    if(view.key==='desk'){
      if(!await this.desk(c,w,h,view,clip,stamp,cooperative))return false
    }else if(view.key==='eggs')this.tray(c,view,clip,w,h)
    else this.fit(c,this.photos[view.key],clip,w,h)
    const seat=this.broken?+(view.seat>=.5):view.seat
    if(view.key==='page'||view.key==='desk')write(c,g,clip,seat,w,h,view.text)
    if(keepSteam&&(view.key==='desk'||view.key==='eggs'))steam(c,g,clip,seat,w,h,view.elapsed,view.light)
    return true
 }
 drawSteam(cv,view){
    const {width:w,height:h}=cv,c=cv.getContext('2d')
    const f=this.data[view.key]
    c.clearRect(0,0,w,h)
    if(f&&(view.key==='desk'||view.key==='eggs')){
      steam(c,f,glass(w,h,f,view),this.broken?+(view.seat>=.5):view.seat,w,h,view.elapsed,view.light)
    }
 }
 close(){if(this.tile)this.tile.width=this.tile.height=1;this.bank=null;this.items.clear();this.photos={};this.data={}}
}
