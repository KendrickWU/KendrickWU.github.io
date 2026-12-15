// Dry-erase glass: purposeful strokes keep their width in physical screen space.
// The grain is the edge of the disturbed condensation, not a filter on the photo.
import {clamp,mix,smooth} from './optics.js'
export class Frost{
 constructor(){
  this.bitmap=document.createElement('canvas')
  this.q=this.bitmap.getContext('2d')
  this.pen=document.createElement('canvas');this.pen.width=this.pen.height=252
  const q=this.pen.getContext('2d'),g=q.createRadialGradient(126,126,0,126,126,126)
  g.addColorStop(0,'#fffffff9');g.addColorStop(.53,'#fffffff2')
  g.addColorStop(.72,'#ffffffbc');g.addColorStop(.86,'#ffffff49');g.addColorStop(1,'#ffffff00')
  q.fillStyle=g;q.fillRect(0,0,252,252)
  let seed=4091
  const rand=()=>((seed=Math.imul(1664525,seed)+1013904223|0)>>>0)/4294967296
  q.globalCompositeOperation='destination-out'
  for(let i=0;i<184;i++){
   const r=65+rand()*62
   q.strokeStyle='rgba(0,0,0,'+(.07+rand()*.25)+')'
   q.lineWidth=.17+rand()*1.13;q.beginPath();const start=rand()*6.29
   q.arc(126,126,r,start,start+.1+rand()*2.78);q.stroke()
  }
  this.streaks=[]
  for(let i=0;i<165;i++)this.streaks.push([(rand()<.5?-1:1)*(.704+.351*rand()),rand()*.065+.034,rand()*.533+.31])
  this.serial=0
 }
 reset(w,h){
  const k=Math.min(1.45,1160/Math.max(w,h))
  this.w=this.bitmap.width=Math.round(w*k)
  this.h=this.bitmap.height=Math.round(h*k)
  this.last=null;this.phase=0;this.distance=0;this.serial++
 }
 add(x,y,width=1){
  x*=this.w;y*=this.h
  const r=(.118+.004*Math.sin(this.phase*.119))*Math.min(this.w,this.h)*width
  const q=this.q,start=this.last||[x,y],dx=x-start[0],dy=y-start[1]
  const d=Math.sqrt(dx*dx+dy*dy)
  this.distance+=d
  const n=Math.max(1,Math.ceil(d/(r*.21)))
  for(let i=1;i<=n;i++){
   const a=start[0]+dx*i/n,b=start[1]+dy*i/n
   q.drawImage(this.pen,a-r,b-r,2*r,2*r);this.phase++
  }
  if(d>1){
   const nx=-dy/d,ny=dx/d
   q.lineCap='round'
   for(const [offset,opacity,thick] of this.streaks){
    const u=nx*r*offset,v=ny*r*offset
    q.strokeStyle='rgba(255,255,255,'+opacity+')';q.lineWidth=thick
    q.beginPath();q.moveTo(start[0]+u,start[1]+v)
    q.lineTo(x+u,y+v);q.stroke()
   }
  }
  this.last=[x,y];this.serial++
 }
 stroke(t,narrow,centre){
  const ix=mix(.265,.41,narrow),iy=mix(.171,.106,narrow)
  const k=clamp(t/.824)
  const f=1-Math.pow(1-k,1.39)
  const theta=(f-.149)*Math.PI*3.6
  const x=centre[0]+ix*Math.sin(theta)*(.65+.326*k)
  const y=centre[1]+iy*(f*1.69-.761+.28*Math.sin(2*theta+.74))
  this.add(x,y,.81+1.242*f)
 }
 close(){this.bitmap.width=this.bitmap.height=0;this.pen.width=this.pen.height=0}
}
