// Shared, calibrated optics. The room and the crossing are different world spaces
// joined by a common metric scale and an eye height of 2.32 m above the track.
export const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v))
export const mix=(a,b,k)=>a+(b-a)*k
export function smooth(a,b,k){let t=clamp((k-a)/(b-a));return t*t*(3-2*t)}
export const ease=t=>t<.5?4*t*t*t:1-((-2*t+2)**3)/2
export const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
export const TAU=Math.PI*2
const az=.768,el=-.043,sa=Math.sin(az),ca=Math.cos(az),ce=Math.cos(el),se=Math.sin(el)
export const optics=Object.freeze({
  f:17.5/36,a:2880/2102,
  right:[ca,sa,0],
  up:[sa*se,-ca*se,ce],
  fwd:[-sa*ce,ca*ce,se],
  eye:[1.256,-1.024,1.18],
  track:-1.14,other:4.12,edgeY:6.295,half:1.432,car:20.23,
  mast:[-12.72,8.12],poleWidth:3.10,poleBottom:-3.045,poleTop:6.555
})
export const {right,up,fwd}=optics
export const fx=optics.f, fy=fx*optics.a
export function sight(u,v){
 const vx=(u-.5)/fx,vy=(.5-v)/fy
 return [fwd[0]+right[0]*vx+up[0]*vy,fwd[1]+right[1]*vx+up[1]*vy,fwd[2]+up[2]*vy]
}
export function pose(w,h,state={}){
 const aspect=w/h, narrow=1-smooth(.62,1.43,aspect)
 const horizontal=mix(.746,.84,smooth(1.85,2.55,aspect))+.045*(1-smooth(1.16,1.81,aspect))
 const baseHeight=Math.min(.931,horizontal*optics.a/aspect),baseWidth=baseHeight*aspect/optics.a
 const homeX=.5-.033*narrow,homeY=.5-.006*narrow
 const x=clamp(Number(state.x)||0,-1,1),y=clamp(Number(state.y)||0,-1,1)
 const scale=clamp(Number(state.zoom)||1,1,2.61),focus=smooth(1,1.475,scale),pan=.008+.108*focus
 const dw=baseWidth/scale,dh=baseHeight/scale
 const midx=clamp(mix(homeX,.648-.139*narrow,focus)+x*pan*(1-.50*narrow),dw*.5+.028,.971-dw*.5)
 const midy=clamp(mix(homeY,.467,focus)+y*(.007+.066*focus),dh*.5+.012,.988-dh*.5)
 const eye=[x*.054,-y*.036,0]
 const world=optics.eye.map((p,i)=>p+right[i]*eye[0]+up[i]*eye[1])
 const crop=[midx-dw*.5,midy-dh*.5,dw,dh]
 // The imagined breakwater remains at infinity relative to a few centimetres of head movement.
 const seaHeight=mix(.657,.725,narrow), seaWidth=seaHeight*(1860/846)/optics.a
 const seaX=mix(.188,.039,narrow)+(state.drift||0)*.0082
 const waterline=.5+fy*Math.tan(el)
 const sea=[seaX,waterline-seaHeight*.528,seaWidth,seaHeight]
 // The original vertical station mirror enters the rectangular glass with its rails on the horizon.
 const sw=mix(.591,.472,narrow),sh=sw*optics.a*4/3
 const summer=[mix(.637,.501,narrow)-sw*.543,mix(.457,.459,narrow)-sh*.472,sw,sh]
 return {w,h,aspect,narrow,scale,x,y,eye,world,crop,sea,summer,baseWidth,baseHeight}
}
export function framePoint(c,u,v){
 const p=c.crop;return [(u-p[0])*c.w/p[2],(v-p[1])*c.h/p[3]]
}
export function rectScreen(c,rect){
 const [x,y]=framePoint(c,rect[0],rect[1])
 return [x,y,rect[2]*c.w/c.crop[2],rect[3]*c.h/c.crop[3]]
}
export function rawProject(point,eye=optics.eye){
 const p=[point[0]-eye[0],point[1]-eye[1],point[2]-eye[2]],d=dot(p,fwd)
 return [.5+fx*dot(p,right)/d,.5-fy*dot(p,up)/d,d]
}
export function project(c,x,y,z){
 const [u,v,d]=rawProject([x,y,z],c.world)
 const [px,py]=framePoint(c,u,v)
 return [px,py,d]
}
export function eyeRay(c,x,y){
 const [u,v,s,t]=c.crop
 return sight(u+s*x/c.w,v+t*y/c.h)
}
export function hitGlass(c,sx,sy){
 const ray=eyeRay(c,sx,sy)
 if(ray[1]<=0)return null
 const k=(.032-c.world[1])/ray[1]
 return [c.world[0]+k*ray[0],c.world[2]+k*ray[2]]
}
export function glassUV(c,sx,sy){
 const xy=hitGlass(c,sx,sy)
 if(!xy)return [-1,-1]
 const [x,z]=xy
 return [(x+.573)/2.353,(1.776-z)/.999]
}
export function inGlass(c,sx,sy){
 const [u,v]=glassUV(c,sx,sy)
 return u>.03&&u<.985&&v>.093&&v<.97
}
export function offsetPlane(c,u,v,which){
 // Plane equation in the original viewing coordinates. With a lateral eye
 // shift the transform for each plane is exactly affine; no CSS parallax.
 const r=sight(u,v)
 let id=which==='chair'?r[0]/(-.757-optics.eye[0]):
    which==='sill'?r[1]/(-.12-optics.eye[1]):
    which==='glazing'?1/3.32:r[1]/(.022-optics.eye[1])
 const q=[u-fx*c.eye[0]*id,v+fy*c.eye[1]*id]
 return framePoint(c,q[0],q[1])
}
export function railTime(second){
 // A single encounter, not an endless video loop. A stop is possible at any exposure.
 const s=clamp(second,0,9.6),front=-17.51+s*4.06+.339*s*s
 return {s,front,running:second>=0&&second<9.6,shine:smooth(-13,-3,front)*(1-smooth(-.3,5,front))}
}
export function xNose(y,z){
 const p=Math.abs(y)/1.43
 return -.137-.057*Math.max(0,z-1.97)-.106*p*p-.338*(p**7)-.101*Math.max(0,1.12-z)
}
export function passage(c,second){
 const {front,running,shine}=railTime(second)
 const lamp=project(c,front-.17,optics.other-.83,optics.track+1.48)
 const sweep=smooth(-14,-2,front)*(1-smooth(32.2,41.2,front))
 const shadow=running?clamp(sweep*.83+.035*Math.sin(front*1.59)*sweep):0
 return {front,running,shine:running?shine:0,shadow,lamp}
}
export function clockFrame({clock=0,trainAt=-100,x=0,y=0,zoom=1,drift=0,wet=0,memory=0,wipe=null,paused=false}={}){
 return {clock,trainSecond:clock-trainAt,x,y,zoom,drift,wet,memory,wipe,paused}
}

export function roofProfile(z){
 // Visible part of the arched stainless-steel roof from a seated eye.
 // The louvre box recedes behind the eaves; it is not coplanar with the doors.
 return z-.093*smooth(3.464,3.722,z)-.066*smooth(3.69,4.01,z)
}
export function headSurface(y,z){
 const bow=xNose(y,z)
 const centre=(1-smooth(.41,.451,Math.abs(y)))*smooth(.936,1.047,z)*(1-smooth(3.088,3.181,z))
 return bow+centre*.214
}

export function lamps(c,rail){
 if(!rail.running||rail.front>1.83||rail.front< -20)return []
 const a=[]
 for(const s of [-1,1]){
  const y=.838*s,z=1.477,xx=rail.front+headSurface(y,z)+.057
  const [x,v,d]=project(c,xx,optics.other+y,optics.track+z)
  // The opposite headlamp disappears behind the protruding gangway first.
  const view=(c.world[0]-xx)/(optics.other+y-c.world[1])
  const vis=s<0?smooth(.049,.23,view):smooth(.584,.869,view)
  if(vis<=.002||d<.21||x< -120||x>c.w+120)continue
  a.push([x/c.w,v/c.h,.367/(c.crop[2]*d)*vis])
 }
 return a
}
