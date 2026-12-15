// A miniature route is an instrument in the book, not a walking guide.
// All distance calculation and occlusion are in the same miniature-world
// coordinates as the Blender camera. One on-screen unit there is a metre in
// the survey frame, or 1 mm of paper.
import { asset,picture } from './catalog.js'
import { mix,clamp,smooth } from './optics.js'
import { Bank, copyPlate, quartzProgram } from './quartz.js'
import { articulate } from './kamo-pass.js'

const tau=2*Math.PI
const frame=()=>new Promise(ok=>requestAnimationFrame(ok))
const narrow=()=>innerWidth<710||!!(navigator.deviceMemory&&navigator.deviceMemory<=4)
const image=(place,tag)=>asset('fold-'+place+'-'+tag+'.webp')
export const bookCover=place=>image(place,'thumb')
const dot=(p,q)=>p[0]*q[0]+p[1]*q[1]+p[2]*q[2]
const diff=(a,b)=>a.map((e,j)=>e-b[j])
const norm=a=>Math.hypot(...a)
const lerp=(a,b,k)=>a.map((x,i)=>mix(x,b[i],k))
export function hinge(geo){
 const samples=geo.route,ds=[0]
 for(let i=1;i<samples.length;i++)ds.push(ds[i-1]+norm(diff(samples[i],samples[i-1])))
 const total=ds.at(-1)
 const rigid=s=>{
   s=clamp(s,0,total)
   let j=1
   while(j<ds.length-1&&s>ds[j])j++
   return lerp(samples[j-1],samples[j],(s-ds[j-1])/(ds[j]-ds[j-1]))
 }
 const ground=s=>{
   const sm=rigid(s-.83),sp=rigid(s+.83)
   return lerp(rigid(s),lerp(sm,sp,.5),Math.min(1,s,total-s)*.46)
 }
 const traveller=(s,offset=0,variant=0,way=1)=>{
   s=clamp(s,0,total)
   const p=ground(s),d=diff(ground(s+3.4),ground(s-3.4))
   const t=1/(norm(d)||1)
   const tang=d.map(l=>l*t)
   p[0]-=offset*tang[1];p[1]+=offset*tang[0]
   const facing=tang.map(x=>x*way)
   return {p,s,variant,direction:dot(facing,geo.right),face:-dot(facing,geo.fwd)}
 }
 return {total,traveller,ds,ground}
}
function basis(g,p,dx,dy){
 const e=diff(p,g.eye),z=dot(g.fwd,e)
 return [.5+g.fx*(dot(e,g.right)-dx)/z,.5-g.fy*(dot(e,g.up)-dy)/z,z]
}
export function projector(g,track,v,w,h){
 const a=g.lens==='walk',p=clamp(v.p||0)
 // Only tiny parallel eye changes. Travel is along the actual fold, not a
 // universal orbit that could reveal the undecorated reverse of the paper.
 const lean=Math.sin((p+.127)*tau*.891)
 const dx=(a?2.71:4.157)*lean+clamp(v.lean||0,-1,1)*(a?2.39:3.57)
 const dy=.94*Math.cos(p*tau+.141)+(v.lift||0)
 const s=p*track.total
 const figure=track.traveller(s,.0,0,v.way||1)
 const player=basis(g,figure.p,dx,dy)
 const ratio=(w/h)/(g.w/g.h),zoom=clamp(v.zoom||1,1,3.42)
 const width=Math.min(1,ratio)/zoom,height=Math.min(1,1/ratio)/zoom
 // A small amount of empty page is reserved on the travelling side.
 const guide=clamp(v.follow===false?0:1)
 const ahead=(figure.direction>0 ? .37 : .628)
 const cx=player[0]+width*(.5-ahead)*Math.abs(figure.direction)+(v.x||0)
 const cy=player[1]-.163*height+(v.y||0)
 const pull=(ratio<.68 ? .18 : .74)*smooth(1,2.23,zoom)
 const left=clamp(mix(.5+(v.x||0),cx,guide*(a||ratio<.76?1:pull))-.5*width,0,1-width)
 const top=clamp(mix(.5+(v.y||0),cy,guide*.94)-.5*height,0,1-height)
 const clip=[left,top,width,height]
 const project=pt=>{
   let [u,t,z]=basis(g,pt,dx,dy)
   return [w*(u-left)/width,h*(t-top)/height,z]
 }
 const people=[figure]
 // A schoolboy passes the other way on the bridge; further on, a woman
 // returning from the shops heads up the embankment. Both exit, no loops.
 const other1=(.299-p)*342
 if(other1>=.5&&other1<80)people.push(track.traveller(other1,-1.471,1,-1))
 const other2=.94*track.total-(p-.573)*364
 if(other2>106&&other2<track.total)people.push(track.traveller(other2,1.642,2,-1))
 for(const t of people){
   let nearest=Infinity
   for(let k=0;k<g.poles.length;k++){
     const [x,y,z]=g.poles[k]
     nearest=Math.min(nearest,Math.hypot(t.p[0]-x,t.p[1]-y))
   }
   t.warm=(1-smooth(1,10,nearest))*smooth(.18,.68,p)
   t.xyz=project(t.p)
   t.tall=(a?8.37:10.97)*(t.variant? .769:1)
   t.head=project([t.p[0],t.p[1],t.p[2]+t.tall])
   const duration=t.variant?1-smooth(64,80,t.s):1
   t.alpha=t.variant===1?duration*smooth(0,11,t.s):t.variant===2?smooth(106,119,t.s)*(1-smooth(track.total-14,track.total,t.s)):1
 }
 people.sort((a,b)=>b.xyz[2]-a.xyz[2])
 return {clip,project,player,dx,dy,people}
}
export function mapPass(bank,g,projection,v){
 const p=bank.params
 p.set(projection.clip);p.set(g.eye,4);p.set(g.right,7);p.set(g.up,10);p.set(g.fwd,13)
 p.set([g.fx,g.fy,projection.dx,projection.dy],16)
 p.set([v.p,v.clock||0,+!!v.fast],24)
}
export function reserveFigure(bank){
 bank.figure=bank.take(448*544*4)
 bank.scanlines()
}
// The figure is projected onto its footing, drafted at output density,
// and clipped to the same calibrated depth field as the background.
export function puppet(tile,projection,v,bank,c){
 for(const member of projection.people){
   const [x,y,z]=member.xyz
   const size=clamp(y-member.head[1],7.3,414)
   const W=Math.ceil(size*.866),H=Math.ceil(size*1.14)
   const l=Math.round(x-W*.5),top=Math.round(y-size*1.069)
   if(member.alpha<.001||x<-W||x>c.canvas.width+W||y<-H||y>c.canvas.height+H)continue
   if(tile.width!==W||tile.height!==H){tile.width=W;tile.height=H}
   const tc=tile.getContext('2d',{willReadFrequently:true})
   tc.clearRect(0,0,W,H);tc.save()
   tc.globalAlpha=member.alpha;tc.translate(x-l,y-top)
   tc.scale(size/101,size/101)
   articulate(tc,{
     gait:member.s*tau/(member.variant?4.712:6.896),
     walk:member.variant?1:.35+.65*smooth(.001,.026,v.p)*(1-smooth(.969,.999,v.p)),
     age:v.clock||0,face:member.face,direction:member.direction,
     night:smooth(.012,.973,v.p),warm:member.warm,variant:member.variant,
     carrying:v.taken,watch:v.p>.984||v.p<.018
   })
   tc.restore()
   if(bank){
     const d=tc.getImageData(0,0,W,H).data
     new Uint8Array(bank.x.memory.buffer,bank.figure,d.byteLength).set(d)
     const slope=(z-member.head[2])/size
     bank.x.quartz_figure(bank.figure,W,H,l,top,z-slope*(y-top),slope,.716)
   }else c.drawImage(tile,l,top)
 }
}
export class Fold{
 constructor(signal){
    this.signal=signal;this.g=null;this.bank=null;this.busy=true;this.closed=false
    this.tile=document.createElement('canvas');this.flat=[]
 }
 async use(name='walk'){
    const sig=this.signal
    const meta=await fetch(asset('fold-'+name+'.json'),{signal:sig})
    if(!meta.ok)throw Error('Missing camera')
    const g=await meta.json()
    if(g.lens!==name||!(g.w*g.h<=8400000&&g.w>0&&g.h>0))throw Error('Setting')
    this.g=g;this.track=hinge(g)
    const rgb=['gold','blue','lamp']
    try{
       const b=new Bank(await quartzProgram(sig)),small=narrow()
       if(!b.x.quartz_fold)throw Error('No depth gate')
       for(const [i,k] of [...rgb,'z'].entries()){
          if(this.closed||sig.aborted)return false
          const im=await picture(image(name,k),'auto',sig)
          if(this.closed||sig.aborted)return false
          copyPlate(im,42+i,i===3?0:small?(name==='walk'?2328:1890):0,undefined,b)
          await frame()
       }
       reserveFigure(b)
       this.bank=b
    }catch(e){
       if(this.closed||sig.aborted)return false
       for(const k of rgb)this.flat.push(await picture(image(name,k),'auto',sig))
    }
    this.busy=false;return true
 }
 async draw(cv,w,h,v,valid=()=>true,slice=0){
   if(this.closed||this.busy||!valid())return false
   if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
   const c=cv.getContext('2d',{alpha:false})
   const q=projector(this.g,this.track,v,w,h)
   const b=this.bank
   if(!b){
      const [x,y,a,d]=q.clip
      const pair=v.p<.464?0:1,f=pair?(v.p-.464)/.536:v.p/.464
      for(const j of [pair,pair+1]){
         const im=this.flat[j],u=im.naturalWidth,r=im.naturalHeight
         c.globalAlpha=j===pair?1:clamp(f)
         c.drawImage(im,x*u,y*r,a*u,d*r,0,0,w,h)
      }
      c.globalAlpha=1
      puppet(this.tile,q,v,null,c)
      return true
   }
   b.resize(w,h);mapPass(b,this.g,q,v)
   const rows=slice?Math.max(7,Math.floor(slice/w)):h
   let start=performance.now()
   for(let y=0;y<h;y+=rows){
      if(!valid()||this.closed)return false
      if(!b.x.quartz_fold(y,Math.min(y+rows,h)))throw Error('No paper')
      if(slice&&y+rows<h&&performance.now()-start>6.3){
        await frame();start=performance.now()
      }
   }
   if(!valid()||this.closed)return false
   puppet(this.tile,q,v,b,c)
   c.putImageData(new ImageData(b.rgba,w,h),0,0)
   return true
 }
 release(){this.closed=true;this.flat=[];this.bank=null;this.tile.width=this.tile.height=1}
}
