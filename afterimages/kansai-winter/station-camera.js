// The island has no real-time network source. Fetch calibration in meters
// alongside the two passes so an old cached camera can never mask a bad pair.
import {asset,picture} from './catalog.js'
import {coat} from './media.js'
import {Bank,copyPlate,quartzProgram} from './quartz.js'
import {stationFiles,stationBank,setStereo,renderStation,cameraCrop} from './shore.js'
const stock={train:3650,trailer:3650,saloon:2638,rearsaloon:2638,cab:1116,tail:1116}
const small={train:2380,trailer:2380,saloon:1824,rearsaloon:1824,cab:944,tail:944}
async function geometry(key,signal){
 const res=await fetch(asset(key+'.json'),{signal})
 if(!res.ok)throw new Error('Station geometry')
 const geo=await res.json()
 if(!geo.width||!geo.fx||geo.width*geo.height>9e6||!Array.isArray(geo.mirror))throw new Error('Bad camera')
 return geo
}
export class StationCamera{
 static async stock(canvas,signal,compact){
  const [program,geo,side,hidden]=await Promise.all([quartzProgram(signal),geometry('platform',signal),geometry('side',signal),geometry('hidden',signal)])
  setStereo(geo,side,hidden)
  const film=new Bank(program)
  const size=compact?small:stock
  const pieces=Object.entries(stationFiles)
  // Never hold all the 4K side plates in ImageBitmap space alongside WASM.
  for(let j=0;j<pieces.length;j+=2)await Promise.all(pieces.slice(j,j+2).map(async([key,i])=>{
    const url=coat[key]||asset(key+'.webp')
    const still=await picture(url,'auto',signal)
    if(signal.aborted)throw signal.reason
    const m=i>=22?hidden:i>=20?side:geo
    if(i>=18&&(still.naturalWidth!==m.width||still.naturalHeight!==m.height))
      throw new Error('Mismatched depth pass')
    const w=size[key]||0
    copyPlate(still,i,w,undefined,film)
    if(i>0&&i<18)copyPlate(still,i+32,Math.round(Math.min(w||8192,still.naturalWidth)*.5),undefined,film)
  }))
  stationBank(film)
  const cam=new StationCamera(canvas)
  cam.film=film;cam.geo=geo
  return cam
 }
 constructor(canvas){
  this.canvas=canvas
  this.ctx=canvas.getContext('2d',{alpha:false})
  this.plate=null
 }
 get name(){return 'quartz'}
 render(s,w,h){
  const {pixels,resized,area}=renderStation(this.film,this.geo,s,w,h)
  if(resized||!this.plate){
   this.canvas.width=w;this.canvas.height=h
   this.plate=new ImageData(pixels,w,h)
  }
  this.ctx.putImageData(this.plate,0,0)
  return {area,front:s.front}
 }
 destroy(){
  this.canvas.width=this.canvas.height=1
  this.film=this.plate=this.ctx=null
 }
}
// If script compilation is restricted by the host, use an explicit contact
// sheet. Every cell was rendered with this camera, not a substitute photograph.
export const marks=[-48,-16,-9.14,-5.71,8.2,30.288,47.5,74]
export class StationStills extends StationCamera{
 static async stock(canvas,signal){
   const cam=new StationStills(canvas)
   cam.plate=await Promise.all(marks.map((_,i)=>picture(asset('platform-'+i+'.webp'),'low',signal)))
   return cam
 }
 get name(){return 'stills'}
 render(s,w,h){
   const i=marks.reduce((best,n,j)=>Math.abs(n-s.front)<Math.abs(marks[best]-s.front)?j:best,0)
   const area=cameraCrop(w,h,s),img=this.plate[i]
   if(w!==this.canvas.width||h!==this.canvas.height){
     this.canvas.width=w;this.canvas.height=h;this.ctx.imageSmoothingQuality='high'
   }
   this.ctx.drawImage(img,area[0]*img.width,area[1]*img.height,area[2]*img.width,area[3]*img.height,0,0,w,h)
   return {area,front:marks[i]}
 }
}
