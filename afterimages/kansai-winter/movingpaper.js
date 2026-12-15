/* Silverprint compositor. ID mask comes from a camera first-hit pass, so the
   drink keeps interrupting the window when the mouth of the tunnel sweeps by. */
import {asset,picture} from './catalog.js'
import {optics,expose,turn} from './railglass.js'
function surface(w,h){
 const c=document.createElement('canvas')
 c.width=w;c.height=h
 return c
}
function brush(c,readback=false){
 const x=c.getContext('2d',readback?{willReadFrequently:true}:undefined)
 if(!x)throw Error('No image memory')
 return x
}
export const portraitShot=photo=>photo.naturalHeight>photo.naturalWidth
export function makeImage(photo){
 const w=1404,h=896,sw=photo.naturalWidth,sh=photo.naturalHeight
 const print=surface(w,h),t=brush(print),p=portraitShot(photo)
 t.fillStyle='#fff';t.fillRect(0,0,w,h)
 const f=Math.min(w/(p?sh:sw),h/(p?sw:sh))
 t.save();t.translate(w/2,h/2)
 if(p)t.rotate(Math.PI/2)
 t.imageSmoothingEnabled=true;t.imageSmoothingQuality='high'
 t.drawImage(photo,-f*sw/2,-f*sh/2,f*sw,f*sh)
 t.restore()
 return print
}
function emulsion(photo){
 const w=702,h=448
 const c=surface(w,h),g=brush(c,true)
 g.drawImage(photo,0,0,w,h)
 const data=g.getImageData(0,0,w,h).data
 c.width=c.height=0
 return {w,h,data}
}
function printCopy(plate,spec,art,pose,mode){
 const {w,h}=spec
 const c=surface(w,h),g=brush(c,true)
 g.drawImage(plate,0,0,w,h)
 const io=g.getImageData(0,0,w,h)
 expose(io.data,w,h,art,pose,mode)
 g.putImageData(io,0,0)
 return c
}
export function bindLight(spec,image,pane,shore,inland){
 for(const p of [pane,shore,inland]){
   if(p.naturalWidth!==spec.w||p.naturalHeight!==spec.h)throw Error('Unregistered camera')
 }
 const {w,h}=spec
 const target={W:w,H:h,x:0,y:0,w,h}
 const rig=optics(spec,target).position(0)
 const art=emulsion(image)
 const sunset=printCopy(shore,spec,art,rig,'dusk')
 const room=printCopy(inland,spec,art,rig,'tunnel')
 // No moving layers are needed below the pane. Keep the mask within its top half.
 const skyline=Math.ceil(h*.52),grain=surface(2,2),mask=surface(2,2)
 const clean=c=>{if(c)c.width=c.height=0}
 let clearCoast=null,clearRoom=null,opening=null
 function bare(signal){
   if(opening)return opening
   const get=n=>picture(asset('after-ride-'+n+'.webp'),'low',signal)
   return opening=Promise.all([get('coast'),get('empty')]).then(([a,b])=>{
       if(a.naturalWidth!==w||a.naturalHeight!==h||b.naturalWidth!==w||b.naturalHeight!==h)throw Error('A shifted frame')
       clearCoast=a;clearRoom=b
   }).catch(e=>{opening=null;throw e})
 }
 function draw(canvas,phase,height=0,density=1){
   const f=turn(phase),q=Math.max(0,Math.min(1,height))
   const W=Math.round(w*density),H=Math.round(h*density),HH=Math.ceil(skyline*density)
   if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
   const g=brush(canvas)
   const pair=(brush,base,vacant,alpha=1)=>{
     const from=height>=.999&&vacant?vacant:base
     const blend=q>0&&q<.999&&vacant
     brush.globalAlpha=blend?alpha*(1-q)/(1-alpha*q):alpha
     brush.drawImage(from,0,0,W,H)
     if(blend){
         brush.globalAlpha=alpha*q
         brush.drawImage(vacant,0,0,W,H)
     }
     brush.globalAlpha=1
   }
   // At the endpoints use a single measured plate. In between, illumination
   // changes across the whole car while the tunnel edge traverses only glass.
   if(f===1){pair(g,room,clearRoom);return}
   pair(g,sunset,clearCoast)
   if(f===0)return
   pair(g,room,clearRoom,f)
   if(mask.width!==W||mask.height!==HH){
      for(const c of [grain,mask]){c.width=W;c.height=HH}
   }
   const fog=brush(grain),m=brush(mask),d=W*.057
   pair(fog,room,clearRoom)
   // Perspective from a receding wall at the line side.
   const point=W*((1.34*phase)-.17)
   const fade=fog.createLinearGradient(point-d,HH*.29,point+d,HH*.29+d*.34)
   fade.addColorStop(0,'#fff');fade.addColorStop(1,'#fff0')
   fog.globalCompositeOperation='destination-in';fog.fillStyle=fade;fog.fillRect(0,0,W,HH)
   fog.globalCompositeOperation='source-over'
   pair(m,sunset,clearCoast)
   m.drawImage(grain,0,0)
   m.globalCompositeOperation='destination-in';m.drawImage(pane,0,0,W,H)
   m.globalCompositeOperation='source-over';g.drawImage(mask,0,0)
 }
 function glass(phase,x,y){
    return turn(.5+(1.34*phase-.17-x-.17*(y-.151)*h/w)/.114)
 }
 function file(phase,f,canvas){
    // Exactly the visible optical area. Type and notes never enter the file.
    draw(canvas,phase,0,1)
    const ox=Math.max(0,Math.round(-f.x*w/f.w)),oy=Math.max(0,Math.round(-f.y*h/f.h))
    const dx=Math.min(w,Math.round((f.W-f.x)*w/f.w)),dy=Math.min(h,Math.round((f.H-f.y)*h/f.h))
    const out=surface(dx-ox,dy-oy)
    brush(out).drawImage(canvas,-ox,-oy)
    return out
 }
 return {draw,bare,file,glass,
    release(){clean(sunset);clean(room);clean(mask);clean(grain);clearCoast=clearRoom=null}
 }
}
