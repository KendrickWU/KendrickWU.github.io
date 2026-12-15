// Paired cameras, not stereo. Independent provenance + one managed frame pool.
import {picture,asset} from './catalog.js'
import {quartzProgram, Bank, copyPlate} from './quartz.js'
import {clamp} from './optics.js'
const prefix=k=>asset('river-'+k)
const room=()=>Boolean(navigator.deviceMemory&&navigator.deviceMemory<=4)||innerWidth<660
const frame=()=>new Promise(ok=>requestAnimationFrame(ok))
export const aperture=(w,h,v)=>{
 const f=w/h/(16/9),zoom=clamp(v.zoom||1,1,3.6)
 const a=Math.min(1,f)/zoom,b=Math.min(1,1/f)/zoom
 return [clamp(v.x-a*.5,0,1-a),clamp(v.y-b*.5,0,1-b),a,b]
}
export function measured(b,geo,v,clip){
 const r=geo.prism,lens=geo.views[v.bank]
 const p=b.params
 p.set(clip);p.set(r.eye,4);p.set([1,0,0],7);p.set(r.up,10);p.set(r.fwd,13)
 p.set([lens.fx,lens.fy,v.shoulder||0,v.rise||0],16)
 p.set([v.bank,v.clock||0,+!!v.taken,+!!v.fast,r.reach,Math.tan(r.yaw),+(v.rail!==false)],24)
}
export function placeBird(geo,v,clip){
 const [u,y,z]=geo.prism.point
 const {fx,fy}=geo.views[0]
 return [(u-(v.shoulder||0)*fx/z-clip[0])/clip[2],(y+(v.rise||0)*fy/z-clip[1])/clip[3]]
}
export function ballpark(w,h,bank,zoom){
 // Do not crop the bridge from the first composition on wider screens.
 const eye=bank ? .593 : .412
 return {x:eye,y:bank ? .483 : .624,zoom:zoom||1,shoulder:0,rise:0}
}
export class PlateBank extends Bank {
 slots=new Map()
 texture(index,rgba,w,h,rect=[0,0,1,1]){
   if(index<0||index>63||rgba.byteLength!==4*w*h||w<2||h<2)throw Error('Kamo plate')
   // The images and their fields are never morph targets. Store the active
   // pair in reused slots, and do not double RAM use when turning a page.
   const slot=index===37||index===39?index-1:index
   let place=this.slots.get(slot)
   if(!place||place.length<rgba.byteLength){
      place={offset:this.take(rgba.byteLength),length:rgba.byteLength}
      this.slots.set(slot,place);this.w=this.h=0
   }
   new Uint8Array(this.x.memory.buffer,place.offset,rgba.byteLength).set(rgba)
   this.x.quartz_texture(index,place.offset,w,h,...rect,1)
 }
}
export class RiverCamera{
 constructor(signal){
   this.signal=signal;this.plate=null;this.selection=-1;this.blocked=false;this.closed=false
 }
 async prepare(which){
   if(this.closed||this.signal.aborted)return false
   const req=(url,pri='auto')=>picture(url,pri,this.signal)
   const first=this.selection===-1
   if(first){
     const r=await fetch(prefix('rail.json'),{signal:this.signal})
     if(!r.ok)throw Error('Missing Kamo prism')
     this.geo=await r.json()
     try{
       const api=await quartzProgram(this.signal)
       if(!api.quartz_river)throw Error('No river lens')
       this.plate=new PlateBank(api)
       this.plate.scanlines()
     }catch(e){
       if(this.signal.aborted)throw e
       this.blocked=true
     }
   }
   // A projection with an unavailable field is shown as the actual flat
   // source frame. No false perspective animation.
   const base=await req(asset(which?'ponto2.webp':'ponto.webp'),'high')
   if(this.plate){
     try{
       const b=this.plate,small=room()
       const z=await req(prefix(which+'-z.webp'))
       if(!which&&!this.railsReady){
        for(const [i,name]of ['bird','plain'].entries()){
           const rail=await req(prefix(name+'.webp'))
           copyPlate(rail,40+i,small?2370:0,this.geo.prism.rect,b)
           await frame()
        }
        this.railsReady=true
       }
       copyPlate(base,36+which,small?2096:0,undefined,b)
       copyPlate(z,38+which,small?1120:0,undefined,b)
     }catch(e){
       if(this.signal.aborted)throw e
       this.plate=null;this.blocked=true
     }
   }
   this.fallback=this.blocked?base:null
   this.selection=which
   return true
 }
 // Shared by drag quality, the resting gate and the independent shutter.
 // Finished scan lines land in a back buffer. An interrupted pass can
 // therefore never draw over a newer city or be archived in the roll.
 async draw(cv,w,h,v,valid=()=>true,slice=0,yMin=0,waves=false){
   if(this.closed||!valid()||v.bank!==this.selection)return false
   const c=cv.getContext('2d',{alpha:false}),clip=aperture(w,h,v)
   if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;yMin=0;waves=false}
   const x=this.plate
   if(this.blocked){
      const img=this.fallback,a=img.naturalWidth||img.width,b=img.naturalHeight||img.height
      c.imageSmoothingQuality='high'
      c.drawImage(img,a*clip[0],b*clip[1],a*clip[2],b*clip[3],0,0,w,h)
      return true
   }
   x.resize(w,h);measured(x,this.geo,v,clip)
   yMin=Math.max(0,Math.min(h,Math.floor(yMin)))
   const shade=waves&&x.x.quartz_water?x.x.quartz_water:x.x.quartz_river
   const band=slice?Math.max(3,Math.floor(slice/w)):h
   let last=performance.now()
   for(let y=yMin;y<h;y+=band){
     if(this.closed||!valid()||v.bank!==this.selection)return false
     if(!shade(y,Math.min(y+band,h)))throw Error('Empty river pass')
     if(slice&&y+band<h&&performance.now()-last>5.2){await frame();last=performance.now()}
   }
   if(!valid())return false
   if(yMin<h)c.putImageData(new ImageData(x.rgba,w,h),0,0,0,yMin,w,h-yMin)
   return true
 }
 release(){this.closed=true;this.plate=null;this.fallback=null;this.selection=-1}
}
