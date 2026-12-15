/* A paper gate, not the building. The four corners below are projected by
   dev/blender/oculus.py; all paper, shutters and snow use the same camera. */
export const apertureSize=[736,1054]
export const bound=(v,a=0,b=1)=>Math.min(b,Math.max(a,v))
const ramp=(lo,hi,t)=>{const u=bound((t-lo)/(hi-lo));return u*u*(3-2*u)}
export function register(spec,width,height,size=apertureSize){
  if(!spec||!Array.isArray(spec.p)||spec.p.length!==4||spec.p.some(p=>p.length!==2||p.some(v=>!(v>0&&v<1))))return null
  const [[a,b],[c,d],[e,f],[g,h]]=spec.p.map(([u,v])=>[u*width,v*height])
  const x1=c-e,x2=g-e,y1=d-f,y2=h-f
  const sx=a-c+e-g,sy=b-d+f-h,det=x1*y2-x2*y1
  if(Math.abs(det)<1e-9)return null
  const k=(sx*y2-x2*sy)/det,l=(x1*sy-sx*y1)/det
  const A=c*(1+k)-a,B=d*(1+k)-b,C=g*(1+l)-a,D=h*(1+l)-b
  const [w,H]=size
  return [A/w,B/w,0,k/w,C/H,D/H,0,l/H,0,0,1,0,a,b,0,1]
}
export function xy(m,x,y){
 const z=m[3]*x+m[7]*y+1
 return [(m[0]*x+m[4]*y+m[12])/z,(m[1]*x+m[5]*y+m[13])/z]
}
export function phase(t){
 return {
  lever:ramp(0,.119,t),gap:ramp(.047,.94,t),
  lamp:ramp(.131,.97,t),
  view:ramp(.03,.18,t)*(1-ramp(.408,.858,t)),
  snow:ramp(.145,.322,t)*(1-ramp(.557,.932,t)),
  page:t<.168?0:t<.535?1:t<.899?2:3
 }
}
const tape=seed=>()=>{
 seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5
 return (seed>>>0)/4294967296
}
export function flurry(seed=717330){
 const rand=tape(seed)
 return Array.from({length:127},()=>{
   const depth=rand()**2
   return [rand(),rand(),rand()*6.283,depth,rand()*.95+.29,rand()*.3+.033]
 })
}
function fibre(w,h,seed){
 const paper=document.createElement('canvas')
 paper.width=w;paper.height=h
 const g=paper.getContext('2d',{alpha:false})
 const rand=tape(seed)
 const pixels=g.createImageData(w,h)
 for(let j=0;j<h;j++){
   const streak=(rand()-.5)*2
   for(let i=0;i<w;i++){
     const q=4*(i+w*j)
     const vign=3*Math.sin(i/w*2.26+j/h*2.5+.25)+1.25*Math.cos(i/w*6.28-j/h*2.5+.5)
     const v=streak+vign+(rand()-.5)*8+(rand()>.9998?24:0)+Math.sin(i*.34)*.58+Math.cos(j*1.6)*.67
     pixels.data[q]=v+23;pixels.data[q+1]=v+28;pixels.data[q+2]=v+33;pixels.data[q+3]=255
   }
 }
 g.putImageData(pixels,0,0)
 for(let i=0;i<38;i++){
    const x=rand()*w,y=rand()*h
    g.fillStyle='rgba(233,221,192,'+(rand()*.091+.016)+')'
    g.fillRect(x,y,rand()*.55+.4,rand()*31+7)
 }
 return paper
}
function cut(w,h,side){
 const p=fibre(w,h,side>0?278:63370)
 const g=p.getContext('2d'),l=side>0?0:w
 g.save();g.translate(l,0);g.scale(side,1)
 const wash=g.createLinearGradient(0,0,44,0)
 for(const [s,c]of [[0,'#040506'],[.009,'#8d8064'],[.058,'#9e8564'],[.099,'#5a4a39'],[.11,'#27231f'],[.16,'#141617'],[.189,'#3c3a32'],[.255,'#1c2225'],[.344,'#0d1115'],[.49,'#0002'],[.88,'#0000']])wash.addColorStop(s,c)
 g.fillStyle=wash;g.fillRect(0,0,48,h)
 g.lineWidth=.73;g.strokeStyle='#e9cb8c51'
 for(let i=0;i<3;i++){
   const len=12+i*3
   for(let j of [1,-1]){
     const y=j>0?47+i*6:h-47-i*6
     g.beginPath();g.moveTo(22,y);g.lineTo(len+22,y);g.stroke()
   }
 }
 for(const y of [h*.142,h*.845]){
   const grad=g.createLinearGradient(0,y-7,0,y+7)
   grad.addColorStop(0,'#7f7261');grad.addColorStop(.29,'#554c41');grad.addColorStop(.66,'#292c2c');grad.addColorStop(1,'#0d0c0a')
   g.fillStyle=grad;g.beginPath();g.arc(27,y,5.1,0,Math.PI*2);g.fill()
   g.fillStyle='#595046';g.fillRect(21,y-.3,10,.64)
 }
 g.restore()
 return p
}
function apertureLight(g,x,y,t){
  g.save()
  const q=.93+.22*t
  const z=g.createRadialGradient(x,y,0,x,y,23*q)
  z.addColorStop(0,'#fffff8');z.addColorStop(.074,'#fcf3cb');z.addColorStop(.277,'#eddca845');z.addColorStop(1,'#e6a05000')
  g.fillStyle=z;g.beginPath();g.arc(x,y,23*q,0,2*Math.PI);g.fill()
  g.strokeStyle='#c3b188';g.lineWidth=.52
  g.beginPath();g.arc(x,y,5*q,0,2*Math.PI);g.stroke()
  g.restore()
}
export function makeShutter(canvas,mark,plate){
 const [w,h]=apertureSize
 canvas.width=w;canvas.height=h
 const g=canvas.getContext('2d')
 const cuts=[cut(w*.5,h,-1),cut(w*.5,h,1)]
 const field=flurry(),x0=w*.5
 function redress(at){
   g.clearRect(0,0,w,h)
   const t=bound(at)
   if(t===1)return
   const {gap,lamp,view,snow}=phase(t)
   const center=x0
   const a=center*(1-gap),b=center+(w-center)*gap
   // The light well stays in the paper rectangle. Only the chosen July
   // negative is carried over; no invented astronomical material.
   if(b>a+.18){
     g.save();g.beginPath();g.rect(a,0,b-a,h);g.clip()
     const v=1-ramp(.535,.931,t)
     const wash=g.createLinearGradient(0,0,w*.52,h)
     wash.addColorStop(0,'#0a1421');wash.addColorStop(.48,'#1b2c3f');wash.addColorStop(1,'#8d9da9')
     g.globalAlpha=v;g.fillStyle=wash;g.fillRect(a,0,b-a,h)
     if(mark&&view>.001&&plate?.complete&&plate.naturalWidth){
       g.globalAlpha=view*.947
       g.drawImage(plate,0,0,w,h)
     }
     if(snow>.001){
       const q=(t-.08)*1.97
       for(const [u,v,z,near,period,opacity] of field){
         const dz=((v+q*(.31+.97*near)*period)%1)
         const y=dz*(h+170)-85
         const x=(u+q*.182+Math.sin(z+q*5.13)*(.013+.023*near)+1)%1*(w+138)-102
         const r=1.16+.9*period+(near**4.8)*16.92
         if(x+r<a||x-r>b)continue
         g.save()
         g.translate(x,y);g.rotate(-.45+Math.sin(z+q*.5)*.16)
         g.globalAlpha=(.18+opacity+near*.36)*snow*(near>.91?.39:1)
         if(r>4.93){
          const blur=g.createRadialGradient(0,0,0,0,0,r)
          blur.addColorStop(0,'#fcf9ff');blur.addColorStop(.42,'#fffefaee');blur.addColorStop(.76,'#edf6ff8c');blur.addColorStop(1,'#f4f9ff00')
          g.fillStyle=blur
         }else g.fillStyle='#eff5ff'
         g.beginPath();g.ellipse(0,0,r,r+.98+near*.9,0,0,Math.PI*2);g.fill()
         g.restore()
       }
     }
     // Moving contact shadows just inside the unexposed paper.
     for(const k of [-1,1]){
       g.globalAlpha=.64*(1-gap**7)
       const origin=k>0?a:b,width=28+lamp*15
       const shade=g.createLinearGradient(origin,0,origin+k*width,0)
       shade.addColorStop(0,'#02080c');shade.addColorStop(.15,'#04101aaa');shade.addColorStop(1,'#01111a00')
       g.fillStyle=shade;g.fillRect(origin,0,k*width,h)
     }
     g.restore()
   }
   g.drawImage(cuts[0],a-x0,0);g.drawImage(cuts[1],b,0)
   // A perforation in whichever half of the slide contains the chosen star.
   // The selected hole travels with that half, not with the sky.
   if(mark){
     const x=mark.u*w+(mark.u<.5?(a-x0):(b-x0))
     apertureLight(g,x,mark.v*h,lamp)
   }
   g.save()
   const shade=g.createLinearGradient(0,0,0,h)
   shade.addColorStop(0,'#04081aaa');shade.addColorStop(.03,'#17090039');shade.addColorStop(.14,'#100d0800')
   shade.addColorStop(.891,'#00111700');shade.addColorStop(1,'#0108124d')
   g.fillStyle=shade;g.globalAlpha=1-gap;g.fillRect(0,0,w,h);g.restore()
 }
 return {redress}
}
