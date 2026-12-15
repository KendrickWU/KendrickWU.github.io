/* The same view without a hardware graphics queue.
 * No timed media, device profile or network dependency. All triangles pass through
 * the same optics; ticket/door, station and coast units are shared with WebGL.
 */
import {optics,pose,fx,fy,passage,lamps} from './optics.js'
import {unpackGeometry,coachShell} from './lumen.js'
export const keys=['sea','mast','kerb','glazing','compartment','shadowcar','opposite','shadowseat','sill','shadowcan','train','trailer','saloon','rearsaloon','cab','mirror','tail','glimmer']
const texID=s=>keys.indexOf(s)
const ids={shell:4,chair:6,stilllife:8}
const noLamp=[0,0,-1]
const compact={sea:1860,compartment:2560,shadowcar:1492,train:3072,trailer:3072,saloon:2340,rearsaloon:2340,kerb:1750,glazing:1440,mirror:1380,cab:1152}
const standard={sea:1860,compartment:2880,shadowcar:1664,train:4096,trailer:4096,saloon:3072,rearsaloon:3072,kerb:2384,glazing:1880,mirror:1800,cab:1152}
export async function quartzProgram(signal){
 const url=new URL('./images/quartz.bin',import.meta.url)
 const r=await fetch(url,{signal})
 if(!r.ok)throw new Error('Optics failed to load')
 const body=await r.arrayBuffer()
 if(body.byteLength>780000||body.byteLength<128)throw new Error('Optics file incomplete')
 return new WebAssembly.Instance(await WebAssembly.compile(body),{}).exports
}
export function copyPlate(image,index,width,rect,bank){
 let w=image.naturalWidth||image.width,h=image.naturalHeight||image.height
 if(width&&width<w){h=Math.max(2,Math.round(h*width/w));w=width}
 const surface=document.createElement('canvas')
 surface.width=w;surface.height=h
 const c=surface.getContext('2d',{willReadFrequently:true})
 c.imageSmoothingQuality='high';c.drawImage(image,0,0,w,h)
 const pixels=c.getImageData(0,0,w,h)
 bank.texture(index,pixels.data,w,h,rect)
 surface.width=surface.height=1
}
export class Bank {
 constructor(x){
   this.x=x;this.p=x.quartz_init();this.vertices=1;this.n=0
 }
 ensure(q){
   const heap=this.x.memory
   if(q>330*1024*1024)throw new Error('Frame budget exceeded')
   if(q>heap.buffer.byteLength)heap.grow(Math.ceil((q-heap.buffer.byteLength)/65536))
 }
 take(bytes){
   const base=this.p
   this.p=(base+bytes+31)&~31;this.ensure(this.p);return base
 }
 data(target){
   const p=this.take(target.byteLength)
   new Uint8Array(this.x.memory.buffer,p,target.byteLength).set(new Uint8Array(target.buffer,target.byteOffset,target.byteLength))
   return p
 }
 texture(index,rgba,w,h,rect=[0,0,1,1]){
   if(index<0||index>63||rgba.byteLength!==4*w*h||w<2||h<2)throw new Error('Plate geometry')
   const p=this.data(rgba)
   this.x.quartz_texture(index,p,w,h,...rect,1)
 }
 mesh(d,shader,type,mode=0){
   const n=d.points.length/(shader===0?3:5)
   if(!Number.isInteger(n)||d.ids.some(k=>k>=n))throw new Error('Index bound')
   this.vertices=Math.max(this.vertices,n)
   const ok=this.x.quartz_mesh(this.n++,this.data(d.points),n,this.data(d.ids),d.ids.length,d.ids.BYTES_PER_ELEMENT,shader,type,mode)
   if(!ok)throw new Error('Assembly failed')
 }
 room(bytes){
   for(const d of unpackGeometry(bytes))this.mesh(d,0,ids[d.key])
 }
 train(includeTail=false){
   for(const [i,group] of coachShell(includeTail).entries()){
    for(const d of group)this.mesh(d,i+1,texID(d.type),['trailer','rearsaloon','tail'].includes(d.type)?1:0)
   }
 }
 // Epipolar room and river lenses need a finished frame plus at most
 // two scan lines. They never allocate a full depth / triangle workspace.
 scanlines(){this.pane=-1}
 reserve(pane=true){
   if(pane)this.ink=this.take(1161*1161*4)
   this.pane=pane?1:0
 }
 resize(w,h){
  if(this.w===w&&this.h===h)return false
  this.w=w;this.h=h
  if(w<1||h<1||w*h>5100000)throw new Error('Bad frame size')
  this.ensure(this.p+this.x.quartz_space(w,h,this.vertices,this.pane))
  this.x.quartz_resize(w,h,this.p,this.pane)
  this.params=new Float32Array(this.x.memory.buffer,this.x.quartz_params(),160)
  this.rgba=new Uint8ClampedArray(this.x.memory.buffer,this.x.quartz_output(),w*h*4)
  return true
 }
 wipe(t){
  if(!t.wipe||this.lastWipe===t.wipe&&this.inked===t.ink)return
  const {width:w,height:h}=t.wipe
  if(w>1161||h>1161||w<2||h<2)return
  const bytes=t.wipe.getContext('2d').getImageData(0,0,w,h).data
  new Uint8Array(this.x.memory.buffer,this.ink,bytes.byteLength).set(bytes)
  this.x.quartz_texture(28,this.ink,w,h,0,0,1,1,0)
  this.lastWipe=t.wipe;this.inked=t.ink
 }
 draw(c,t){
   const rail=passage(c,t.trainSecond),lt=lamps(c,rail)
   this.params.set([...c.crop,...c.world,...optics.right,...optics.up,...optics.fwd,fx,fy,...c.eye.slice(0,2),
       ...c.sea,...c.summer,rail.front,rail.shadow,+rail.running,t.clock,...(lt[0]||noLamp),...(lt[1]||noLamp),t.memory||0,t.wet||0,
       +(!!t.print),+(!t.paused),0,+!!t.wipe,...optics.mast,optics.edgeY,optics.track,rail.shine*(1-t.memory)])
   const key=c.crop.concat(c.eye).map(a=>Math.round(1e6*a)).join('.')+':'+c.w+':'+c.h
   this.wipe(t)
   this.x.quartz_cabin(key===this.last?1:0)
   this.last=key
   return this.rgba
 }
}
export class Quartz {
 static async build(canvas,p,bytes,signal){
   const bank=new Bank(await quartzProgram(signal))
   if(signal.aborted)throw new Error('Cancelled')
   const levels=innerWidth<716?compact:standard
   // Decode one plate at a time. No long-lived offscreen bitmaps or frame arrays.
   for(const [index,name]of keys.entries()){
    if(name==='tail'||(name==='glimmer'&&!p[name]))continue
    if(!p[name])throw new Error('Missing '+name)
    copyPlate(p[name],index,levels[name],p.rect?.[name],bank)
    if(/^(?:train|trailer|saloon|rearsaloon|cab)$/.test(name))copyPlate(p[name],index+32,Math.round(levels[name]/2),undefined,bank)
   }
   bank.room(bytes);bank.train();bank.reserve()
   return new Quartz(canvas,bank)
 }
 constructor(cv,bank){
   this.label='quartz';this.canvas=cv;this.bank=bank
   this.ctx=cv.getContext('2d',{willReadFrequently:true,alpha:false})
   if(!this.ctx)throw new Error('No ink')
 }
 render(t){
   const w=this.canvas.width,h=this.canvas.height
   const c=pose(w,h,t),q=this.bank
   if(q.resize(w,h))this.image=new ImageData(q.rgba,w,h)
   q.draw(c,t)
   this.ctx.putImageData(this.image,0,0)
   return c
 }
 destroy(){
   this.bank=null;this.image=null;this.ctx=null
 }
}
