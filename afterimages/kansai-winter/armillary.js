import {asset} from './catalog.js'
import {plateW,plateH,cap} from './prick.js'
import {route,match,cssMatrix,aperture,underGlass} from './starfield.js'
const smooth=t=>(t=cap(t),t*t*(3-2*t))
export function darkroom(host,signal,notify){
 const film=host.querySelector('.flight')
 const pins=host.querySelector('.ray')
 const moon=host.querySelector('.moon')
 const frame=host.querySelector('.stamp-crop')
 const mirror=host.querySelector('.focus-core')
 const ret=host.querySelector('.focus-ring')
 const pairs=route.map(([file,,,caption,alt],i)=>{
   const img=new Image()
   img.draggable=false
   img.decoding='async'
   img.fetchPriority=i===1?'high':i===0?'low':'auto'
   img.setAttribute('alt',alt)
   img.style.opacity='0';img.style.transformOrigin='0 0'
   img.addEventListener('error',()=>notify('这格底片还没收到，请重新打开这一页。'),{signal})
   img.src=asset(file)
   film.append(img)
   return img
 })
 let w=0,h=0,value=1,adapt=0,mark=null,crop=false,inspecting=false
 function shine(){
    const {exposure,contrast,light}=aperture(adapt)
    const style=pairs[3].style
    style.filter=adapt<.9999?'contrast('+contrast+') brightness('+exposure+')':'none'
    host.style.setProperty('--sight',light.toFixed(3))
 }
 function expose(v){if(adapt===v)return;adapt=cap(v);shine()}
 function render(){
   const t=value
   host.style.setProperty('--sky',cap(t-2).toFixed(3))
   const at=cap(t-1),tail=cap(t-2)
   const {f,l,mix}=match(at)
   const move=smooth(tail)
   const alpha=[
     1-smooth(t),t<=1?1:1-mix,t<1?0:1-move,t<2?0:1
   ]
   const matrices=[
     'translate3d('+(-t*4.25)+'%,0,0)',
     t<1?'translate3d('+((1-t)*6)+'%,0,0)':cssMatrix(f,w),
     tail>0?'translate3d(0,'+move*15+'%,0) scale('+(1+move*.15)+')':cssMatrix(l,w),
     'translate3d(0,'+(-10*(1-move))+'%,0) scale('+(1+.10*(1-move))+')'
   ]
   // Two opaque back-plates and one fading front; no fade through white.
   for(let i=0;i<4;i++){
      const p=pairs[i],on=alpha[i]>0&&Math.abs(t-i)<1.00001
      p.style.opacity=on?alpha[i]:'0'
      p.style.zIndex=String(4-i)
      p.style.transform=on?matrices[i]:'none'
      p.setAttribute('aria-hidden',String(i!==Math.round(t)))
   }
   pins.hidden=!mark||t<2.9999||adapt<.9999
   if(pins.hidden)return
   if(crop){
     const [x,y,a,b]=underGlass(3,mark)
     frame.style.cssText='left:'+100*x/plateW+'%;top:'+100*y/plateH+'%;width:'+100*a/plateW+'%;height:'+100*b/plateH+'%'
   }
   frame.hidden=!crop
   const u=mark.u*w,v=mark.v*h
   ret.style.transform='translate3d('+u+'px,'+v+'px,0)'
   moon.hidden=!inspecting
   if(!inspecting)return
   // A top-facing viewing lens, always clear of the finger and selected point.
   const r=Math.min(81,Math.max(38,Math.min(w,h)*.172))
   const lx=cap(u,r+8,w-r-8)
   const ly=v>2.25*r+30?v-r-38:v+r+38
   moon.style.width=moon.style.height=2*r+'px'
   moon.style.transform='translate3d('+(lx-r)+'px,'+(ly-r)+'px,0)'
   const z=Math.max(.92,w*3.41/plateW)
   mirror.style.width=z*plateW+'px';mirror.style.height=z*plateH+'px'
   mirror.style.transform='translate3d('+(r-mark.x*z)+'px,'+(r-mark.y*z)+'px,0)'
 }
 function aim(point,mask=false,lens=false){
    mark=point;inspecting=lens;crop=mask
    render()
 }
 function read(v){value=cap(v,0,3);render()}
 function rescale(){w=host.clientWidth;h=host.clientHeight;render()}
 const ro=new ResizeObserver(rescale)
 ro.observe(host);rescale();shine()
 signal.addEventListener('abort',()=>{ro.disconnect();pairs.forEach(p=>p.removeAttribute('src'))},{once:true})
 function still(){
   const i=Math.round(value)
   if(i!==3||!mark||!crop)return
   const pic=pairs[i]
   if(Math.abs(i-value)>.0001||adapt<.9999||!pic.complete||!pic.naturalWidth||pic.naturalWidth!==plateW||pic.naturalHeight!==plateH)return
   const [x,y,width,height]=underGlass(i,mark)
   const still=document.createElement('canvas')
   still.width=width;still.height=height
   const g=still.getContext('2d',{alpha:false})
   g.drawImage(pic,x,y,width,height,0,0,width,height)
   return still
 }
 return {read,aim,expose,still,pairs}
}
