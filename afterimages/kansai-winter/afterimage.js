// A damp square seen from a physically short lateral rail, not a free-depth
// pan over a bitmap. All five colour + Z pairs are precomputed from geometry.
// Calibration and rendered camera shift are shared with the map and the lens.
import { asset,picture } from './catalog.js'
import { Bank,copyPlate,quartzProgram } from './quartz.js'
import { clamp,mix } from './optics.js'
const first=46
const file=i=>asset('nara-night-'+i+'.webp')
const idle=()=>new Promise(ok=>requestAnimationFrame(ok))
export const grid=(a,b,w,h,s=1,x=.5,y=.5)=>{
 const r=w*b/(h*a)
 const width=Math.min(1,r)/s,height=Math.min(1,1/r)/s
 return [clamp(x-width*.5,0,1-width),clamp(y-height*.5,0,1-height),width,height]
}
export function locate(g,t){
 // Keys are equiangular but their x spacing is not constant. Blend at the
 // requested real angle, not a naive fraction of the animation timeline.
 const p=clamp(t),k=g.keys,i=Math.min(3,Math.floor(4*p)),a=k[i],b=k[i+1]
 const d=40.773
 const x=d*Math.tan((.65+13*(1-p))*Math.PI/180)
 const fraction=clamp((a.x-x)/(a.x-b.x))
 return {x,i,fraction,a,b,shift:mix(a.s,b.s,fraction)}
}
export function register(g,t,point){
 const pose=locate(g,t),d=[point[0]-pose.x,point[1]-g.eye[1],point[2]-g.eye[2]]
 const dot=a=>a[0]*d[0]+a[1]*d[1]+a[2]*d[2]
 const depth=dot(g.look),aspect=g.w/g.h
 return [.5-pose.shift+dot(g.right)*g.f/depth,.5+g.origin*aspect-dot(g.up)*g.f*aspect/depth,depth]
}
export function setEye(bank,g,t,crop,fast=false){
 const {i,fraction,a,b}=locate(g,t)
 bank.params.set(crop);bank.params.set(g.eye,4)
 bank.params.set(g.right,7);bank.params.set(g.up,10);bank.params.set(g.look,13)
 bank.params[16]=g.f;bank.params[17]=g.f*g.w/g.h
 bank.params.set([i,fraction,a.x-b.x,a.s-b.s,Number(fast)],24)
}
export const realPhoto=['nara.jpg','nara-east.webp','nara-old.webp']
const dims=[[4000,2252],[3198,2104],[3488,2315]]
const pack=async(src,signal)=>{
 const response=await fetch(src,{signal})
 if(!response.ok)throw Error('Missing photographic station record')
 return response.json()
}
const paused=signal=>{if(signal.aborted)throw new DOMException('Left the station','AbortError')}
export class Hall{
 constructor(signal){
   this.signal=signal
   this.poses=new Map()
   this.photos=[]
   this.wh=dims.map(d=>d.slice())
   this.low=Boolean(navigator.deviceMemory&&navigator.deviceMemory<=3)||innerWidth<540
   this.wh[3]=[1984,1428]
 }
 async photograph(i){
   if(!this.poses.has(i))this.poses.set(i,picture(asset(realPhoto[i]),'high',this.signal)
    .then(p=>{paused(this.signal);this.photos[i]=p;this.wh[i]=[p.naturalWidth,p.naturalHeight]})
    .catch(e=>{this.poses.delete(i);throw e}))
   return this.poses.get(i)
 }
 async ready(i){
   if(i<3)return this.photograph(i)
   if(!this.track)this.track=this.setup().catch(async e=>{
       this.bank=null;paused(this.signal)
       // A restricted still edition is intentionally identified as such.
       this.stills=[]
       for(let i of [0,4])this.stills.push(await picture(file(i),'high',this.signal))
       this.wh[3]=[this.stills[0].naturalWidth,this.stills[0].naturalHeight]
       this.broken=true
    }).catch(e=>{this.track=null;throw e})
   return this.track
 }
 async setup(){
   const s=this.signal
   const [program,rail]=await Promise.all([quartzProgram(s),pack(asset('nara-rail.json'),s)])
   if(rail.keys.length!==5||rail.w*rail.h>4e6)throw Error('Unexpected rail')
   this.rail=rail;this.wh[3]=[rail.w,rail.h]
   const b=new Bank(program);b.scanlines()
   for(let j=0;j<5;j++){
      const [c,z]=await Promise.all([picture(file(j),'high',s),picture(file(j+'-z'),'high',s)])
      paused(s)
      if(z.naturalWidth!==rail.w||z.naturalHeight!==rail.h||c.naturalWidth!==rail.w||c.naturalHeight!==rail.h)throw Error('Bad depth plate')
      copyPlate(c,first+j*2,this.low?1512:0,undefined,b)
      copyPlate(z,first+1+j*2,0,undefined,b)
      // Releases our decoded image handles; these are local to this lens.
      c.removeAttribute('src');z.removeAttribute('src')
      this.progress?.(j+1)
      await idle()
   }
   paused(s);this.bank=b
 }
 crop(view,w,h){
   const [a,b]=this.wh[view.frame]
   return grid(a,b,w,h,view.zoom,view.x,view.y)
 }
 render(canvas,view,w,h,fast=false,clip){
   const {frame,t}=view
   if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
   const c=canvas.getContext('2d',{alpha:false})
   clip=clip||this.crop(view,w,h)
   if(frame<3||this.broken){
      const image=frame===3?this.stills[Number(t>=.5)]:this.photos[frame]
      const [a,b]=this.wh[frame];c.imageSmoothingQuality=fast?'low':'high'
      c.drawImage(image,clip[0]*a,clip[1]*b,clip[2]*a,clip[3]*b,0,0,w,h)
   }else{
      const b=this.bank
      b.resize(w,h);setEye(b,this.rail,t,clip,fast)
      if(b.x.quartz_nara(0,h)!==h)throw Error('Outside near clip')
      c.putImageData(new ImageData(b.rgba,w,h),0,0)
   }
   return clip
 }
 async shutter(canvas,view,w,h,stamp){
    const [a,b]=this.wh[view.frame]
    const clip=this.crop(view,w,h)
    const fac=Math.min(Math.max(2,1756/Math.max(w,h)),2832/w,2896/h,Math.sqrt(4600000/(w*h)),Math.max(.73,a*clip[2]/w))
    const targetW=Math.max(4,Math.round(w*fac)),targetH=Math.max(4,Math.round(h*fac))
    if(view.frame<3||this.broken){this.render(canvas,view,targetW,targetH,false,clip);return true}
    canvas.width=targetW;canvas.height=targetH
    const k=this.bank;k.resize(targetW,targetH);setEye(k,this.rail,view.t,clip)
    const block=Math.min(112,Math.max(20,Math.floor(86700/targetW)))
    for(let y=0;y<targetH;y+=block){
        if(!stamp())return false
        const end=Math.min(targetH,y+block)
        if(k.x.quartz_nara(y,end)!==end-y)throw Error('Shutter left the rail')
        if(y+block<targetH)await idle()
    }
    if(!stamp())return false
    canvas.getContext('2d',{alpha:false}).putImageData(new ImageData(k.rgba,targetW,targetH),0,0)
    return true
 }
 release(){
    this.bank=null;this.track=null;this.stills=[];this.poses.clear()
    for(const p of this.photos)p?.removeAttribute('src')
    this.photos=[]
 }
}
