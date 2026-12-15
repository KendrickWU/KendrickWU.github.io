/* A single 37 mm camera, a 6x4" fibre print, and its virtual image in the
   window. All lengths below are in metres unless suffixed px. A projective
   transform is used, not a vertical CSS flip: the reflection is further away. */
const tr=x=>Math.min(1,Math.max(0,x))
const {sin,cos,PI}=Math
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
const cross=([a,b,c],[d,e,f])=>[b*f-c*e,c*d-a*f,a*e-b*d]
const unit=a=>{const length=Math.hypot(...a)||1;return a.map(v=>v/length)}
const path=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t)
const along=(a,b,t=1)=>a.map((v,i)=>v+b[i]*t)
const delta=(a,b)=>along(a,b,-1)
const plane=(p,right,up,w,h)=>[[-1,1],[1,1],[1,-1],[-1,-1]].map(([x,y])=>along(along(p,right,x*w*.5),up,y*h*.5))
export const turn=t=>{t=tr(t);return t*t*(3-2*t)}
export function field(spec,W,H){
 // A narrow screen keeps both the 6" original AND its glass reflection.
 const w=Math.min(Math.max(W,.83*H),1.716*H,W/.598)
 const h=spec.h/spec.w*w
 return {W,H,w,h,x:(W-w)/2+(W<w?.017*w:0),y:(H-h)*(h>H?.423:.387)}
}
export function optics(spec,view,portrait=false){
 const {w,h,x,y,W,H}=view
 const e=spec.entrance,focus=unit(delta(spec.target,e)),glass=spec.glassY
 const right=unit(cross(focus,[0,0,1])),up=unit(cross(right,focus))
 const inside=v=>[v[0],2*glass-v[1],v[2]],other=inside(e)
 const lens=spec.lens*w/36
 function projection(p){
    const d=delta(p,e),persp=lens/dot(d,focus)
    return [x+w/2+dot(d,right)*persp,y+h/2-dot(d,up)*persp]
 }
 const [pw,ph]=spec.paper,aw=portrait?ph:pw,ah=portrait?pw:ph
 const origin=spec.points.reduce((a,i)=>along(a,i,.25),[0,0,0])
 const z0=[0,0,1],r0=unit(delta(spec.points[1],spec.points[0]))
 const z1=focus.map(v=>-v),r1=portrait?up:right
 const flat=n=>unit(along(r0,n,-dot(n,r0)))
 const baseline=flat(z1),roll=Math.atan2(dot(cross(z1,baseline),r1),dot(baseline,r1))
 const narrow=W/H<1.11 || (W<=730&&H>=520)
 const facePx=Math.min(Math.max(168,W*.84),Math.max(130,H*(narrow?0.585:.626))*aw/ah,1100)
 const endDepth=Math.min(.416,Math.max(.162,lens*aw/facePx))
 const dx=W/2-x-w/2,dy=H*(narrow?0.447:.49)-y-h/2
 const goal=along(along(along(e,focus,endDepth),right,dx*endDepth/lens),up,-dy*endDepth/lens)
 // Roll on a camera-upright axis. At a glancing angle the far edge
 // recedes from the eye; swap the paper axes as the unprinted side faces us.
 function turnOver(t){
    const theta=PI*tr(t),a=cos(theta),b=sin(theta)
    const side=along(right.map(v=>v*Math.abs(a)),z1,a<0?-b:b)
    // Rotate a long upright print a little nearer the face in a shallow
    // landscape viewport. Otherwise its far corner runs below the sill.
    const travel=portrait?Math.min(.18,.5-1.67*endDepth):.18
    const pivot=along(goal,focus,aw*travel*b)
    const clearance=.777+ah*.5*up[2]-goal[2]+aw*(.5+travel)*z1[2]
    pivot[2]+=Math.max(0,clearance)*b
    const outer=portrait?plane(pivot,up,side.map(x=>-x),pw,ph):plane(pivot,side,up,pw,ph)
    return {outer,front:outer.map(projection),cos:a,back:t>=.5}
 }
 return {projection,turnOver,position(t){
    const n=unit(path(z0,z1,t)),r=flat(n),u=unit(cross(n,r))
    const axis=along(r.map(v=>v*cos(t*roll)),u,sin(t*roll))
    const rise=unit(cross(n,axis)),c=path(origin,goal,t)
    c[2]+=.061*sin(PI*t)
    // Slide the hand in camera space, never deform the print. In a narrow
    // window the diagonal of a rotating 6x4 is wider than either edge alone.
    const first=plane(c,axis,rise,pw,ph)
    const bend=d=>d<-.0025?0:d>.0025?d:(d+.0025)**2/.01
    function span(center,size,a,sgn){
       const near=(.026*size-center)/lens,far=(.974*size-center)/lens
       let low=-Infinity,high=Infinity
       for(const p of first){
          const v=delta(p,e),z=dot(focus,v),x=sgn*dot(a,v)
          low=Math.max(low,z*near-x);high=Math.min(high,z*far-x)
       }
       return {needed:(low-high)/(far-near),offset:z=>bend(low+z*near)-bend(-high-z*far)}
    }
    const tx=span(x+w/2,W,right,1),ty=span(y+h/2,H,up,-1)
    const dz=bend(Math.max(tx.needed,ty.needed)+.006)
    const cp=along(along(along(c,focus,dz),right,tx.offset(dz)),up,-ty.offset(dz))
    const outer=plane(cp,axis,rise,pw,ph)
    const inner=plane(cp,axis,rise,...spec.physical)
    const mirror=outer.map(inside)
    return {outer,front:outer.map(projection),glass:mirror.map(projection),
     well:inner.map(projection),reflection:inner.map(inside).map(projection),
     visible:dot(n,unit(delta(other,c))),seen:dot(n,unit(delta(e,c))),roll}
 }}
}
// Unit square to arbitrary perspective quadrilateral. No clipping on the edges
// of a camera sensor while the print crosses from one hand to the other.
export function map4([[a,b],[c,d],[e,f],[g,h]]){
 const x1=c-e,x2=g-e,y1=d-f,y2=h-f
 const sx=a-c+e-g,sy=b-d+f-h,det=x1*y2-x2*y1
 if(Math.abs(det)<1e-9)return null
 const k=(sx*y2-x2*sy)/det,l=(x1*sy-sx*y1)/det
 return [c*(1+k)-a,d*(1+k)-b,g*(1+l)-a,h*(1+l)-b,a,b,k,l]
}
export function matrix(p,w=1524,h=1016){
 const q=map4(p)
 if(!q)return null
 const [a,b,c,d,e,f,k,l]=q
 return 'matrix3d('+[a/w,b/w,0,k/w,c/h,d/h,0,l/h,0,0,1,0,e,f,0,1].join(',')+')'
}
export function scanner(points,W,H,read){
 const q=map4(points)
 if(!q)return
 const [a,b,c,d,e,f,k,l]=q
 const xx=points.map(p=>p[0]),yy=points.map(p=>p[1])
 const u0=Math.max(0,Math.floor(Math.min(...xx))),u1=Math.min(W,Math.ceil(Math.max(...xx)))
 const v0=Math.max(0,Math.floor(Math.min(...yy))),v1=Math.min(H,Math.ceil(Math.max(...yy)))
 for(let j=v0;j<v1;j++){
    const y=j+.5,by=b-y*k,dy=d-y*l,fy=y-f
    for(let i=u0;i<u1;i++){
      const x=i+.5,ax=a-x*k,cx=c-x*l,ex=x-e,inv=1/(ax*dy-cx*by)
      const u=(ex*dy-cx*fy)*inv,v=(ax*fy-ex*by)*inv
      if(u>0&&u<1&&v>0&&v<1)read(i,j,u,v)
    }
 }
}
// Fast, separable elliptical scattering in image space. Three box kernels
// approximate the out-of-focus silver print in the grazing glass reflection.
export function scatter(source,w,h,rx,ry){
 const fresh=new Uint8ClampedArray(source)
 if(rx+ry===0)return fresh
 const line=new Uint8ClampedArray(fresh.length)
 function spread(src,dst,n,step,span,proceed,r){
   const win=r*2+1
   for(let s=0;s<span;s++)for(let c=0;c<3;c++){
     const origin=s*proceed+c;let acc=src[origin]*(r+1)
     for(let i=1;i<=r;i++)acc+=src[origin+i*step]
     for(let i=0;i<n;i++){
      dst[origin+i*step]=acc/win
      acc+=src[origin+Math.min(n-1,i+r+1)*step]-src[origin+Math.max(0,i-r)*step]
     }
   }
 }
 for(let j=0;j<3;j++){
   spread(fresh,line,w,4,h,4*w,rx)
   spread(line,fresh,h,4*w,w,4,ry)
 }
 return fresh
}
export function sample(img,x,y,p,out){
 const {w,h,data}=img
 const X=Math.max(0,Math.min(w-1.001,x*w-.5)),Y=Math.max(0,Math.min(h-1.001,y*h-.5))
 const i=X|0,j=Y|0,du=X-i,dv=Y-j
 const a=(i+j*w)*4,b=a+4*w
 for(let k=0;k<3;k++)out[p+k]=
  ((1-du)*data[a+k]+du*data[a+4+k])*(1-dv)+((1-du)*data[b+k]+du*data[b+4+k])*dv
}
// A ray through the print sees the daylight spill or the warmer fluorescent.
// These response curves and their control samples live in dev/night/reference.mjs.
export const response={
 tunnel:[[.152,.102,.049],1.126,[5,11],[.237,.244,.25],1.808],
 dusk:[[.109,.079,.064],.817,[6,11],[.92,.92,.94],1.93]
}
const luminance={tunnel:[
 [[.130,.139,.173,.239,.349,.490,.651,.766,.866,.933,.981],
  [.122,.132,.153,.212,.311,.439,.593,.721,.847,.926,.989],
  [.101,.101,.119,.161,.238,.343,.488,.633,.793,.905,.988]],
 [[.262,.264,.268,.277,.313,.381,.490,.592,.711,.823,.925],
  [.286,.287,.289,.293,.328,.391,.489,.587,.699,.816,.926],
  [.296,.299,.302,.308,.339,.405,.496,.586,.696,.816,.922]]
],dusk:[
 [[.284,.284,.308,.365,.455,.578,.701,.796,.882,.939,.981],
  [.302,.302,.315,.362,.442,.545,.673,.774,.874,.939,.990],
  [.349,.349,.349,.386,.450,.545,.667,.762,.867,.938,1.0]],
 [[.918,.919,.920,.921,.922,.925,.948,.950,.958,.978,.989],
  [.918,.920,.921,.922,.923,.926,.947,.950,.953,.974,.989],
  [.938,.939,.939,.940,.941,.944,.959,.961,.963,.978,.994]]
]}
function density(kind,reflected,floor,power){
 const codes=[0,18,35,55,80,107,137,166,197,228,255]
 const row=luminance[kind]?.[reflected?1:0]
 return floor.map((f,ch)=>Float32Array.from({length:256},(_,i)=>{
   if(!row)return f+(1-f)*Math.pow(i/255,power)
   const j=1+codes.slice(1,-1).filter(c=>i>c).length
   const a=(i-codes[j-1])/(codes[j]-codes[j-1])
   return row[ch][j-1]+(row[ch][j]-row[ch][j-1])*a
 }))
}
export function expose(frame,W,H,art,rig,mode){
 const [mainFloor,power,[rx,ry],glow,glowPower]=response[mode]
 for(const mirrored of [false,true]){
    const pts=rig[mirrored?'reflection':'well']
    const source={...art,data:scatter(art.data,art.w,art.h,mirrored?rx:1,mirrored?ry:1)}
    const samples=[0,0,0],floor=mirrored?glow:mainFloor,curve=mirrored?glowPower:power
    const lookup=density(mode,mirrored,floor,curve)
    scanner(pts,W,H,(i,j,u,v)=>{
       const k=(i+j*W)*4
       sample(source,u,v,0,samples)
       const edge=mirrored?turn(Math.min(u*49,(1-u)*49,v*15,(1-v)*15)):tr(Math.min(u*420,(1-u)*420,v*237,(1-v)*237))
       for(let ch=0;ch<3;ch++)frame[k+ch]*=1-edge*(1-lookup[ch][Math.round(samples[ch])])
    })
 }
 return frame
}
