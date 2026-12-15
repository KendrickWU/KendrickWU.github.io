// Software path for browsers without WebGL 2 and for print proofs.
// The horizon, crossing, objective motion, frame bounds and shutter are shared.
import {pose,passage,project,framePoint,rectScreen,offsetPlane,optics,xNose,roofProfile,headSurface,lamps,clamp,mix,smooth} from './optics.js'
const {sin,cos,PI,min,max,abs,floor,ceil}=Math
function plane(ctx,img,a,b,c,opacity=1,reverse=false){
 if(!img||opacity<.001)return
 const x=(b[0]-a[0])/img.width,y=(b[1]-a[1])/img.width
 ctx.save()
 ctx.globalAlpha=opacity
 ctx.transform(reverse?-x:x,reverse?-y:y,(c[0]-a[0])/img.height,(c[1]-a[1])/img.height,...(reverse?b:a))
 ctx.drawImage(img,0,0)
 ctx.restore()
}
function light(ctx,x,y,r,stops){
 if(!isFinite(x+y+r)||r<=0||x< -r||y< -r||x>ctx.canvas.width+r||y>ctx.canvas.height+r)return
 const g=ctx.createRadialGradient(x,y,0,x,y,r)
 for(let i=0;i<stops.length;i+=2)g.addColorStop(stops[i],stops[i+1])
 ctx.fillStyle=g;ctx.fillRect(x-r,y-r,2*r,2*r)
}
function drawSea(ctx,img,c,time){
 const [x,y,w,h]=rectScreen(c,c.sea),iw=img.width,ih=img.height
 ctx.drawImage(img,x,y,w,h)
 if(y>0) ctx.drawImage(img,0,0,iw,3,x,0,w,y+1)
 if(y+h<c.h) ctx.drawImage(img,0,ih-2,iw,2,x,y+h-1,w,c.h-y-h+1)
 // Wavelets follow the unbroken sea only. The harbour, headland and boat stay still.
 const sw=iw/w,sh=ih/h,step=max(2,round(h/261)),top=max(0,ceil(y+h*.551))
 for(let row=top;row<min(c.h,y+h-1);row+=step){
  const v=(row-y)/h
  const shore=v<.589?.431:v<.61?.205:v<.632?.01:v<.751?.23:0
  const left=max(0,x+shore*w+8),start=(left-x)*sw
  if(left>=c.w)continue
  const r=smooth(.525,.946,v),t=time
  const shift=(sin(v*154+t*1.44)+.66*sin(v*392-t*1.147)+.46*cos(v*87+t*.922))*r*1.32
  const dy=(cos(v*64+t*1.31)+sin(v*187-t*.89))*.49*r
  const hh=min(step,y+h-row-1)
  ctx.drawImage(img,start+shift,sh*(row-y)+dy,(c.w-left)*sw,sh*hh,left,row,c.w-left,hh)
 }
}
function round(x){return Math.round(x)}
function drawMast(ctx,img,c){
 const {mast,poleWidth,poleBottom,poleTop}=optics
 const [x,y]=mast,z0=poleBottom,z1=poleTop,h=poleWidth*.5
 const wx=.72*h,wy=.695*h
 if(img)plane(ctx,img,project(c,x-wx,y-wy,z1),project(c,x+wx,y+wy,z1),project(c,x-wx,y-wy,z0),.971)
 ctx.save();ctx.lineCap='round';ctx.lineJoin='round'
 const wire=(Z,oy,sag,stroke,weight)=>{
  ctx.beginPath()
  for(let j=0;j<84;j++){
   const sx=-50+.707*j
   const sz=Z-sag*(1-cos((sx-x)*PI*.042))*.5
   const [u,v,d]=project(c,sx,oy,sz)
   if(d<.26)break
   if(!j)ctx.moveTo(u,v);else ctx.lineTo(u,v)
  }
  ctx.strokeStyle=stroke;ctx.lineWidth=max(.48,c.w/c.crop[2]*weight)
  ctx.stroke()
 }
 wire(4.034,optics.other,.049,'rgba(35,36,36,.52)',.00041)
 wire(4.948,optics.other,.225,'rgba(55,50,49,.47)',.00031)
 for(const xx of [-17.49,-12.72,-7.99,-3.22]){
  const a=project(c,xx,optics.other,4.034),b=project(c,xx,optics.other,4.946-.112*(1-cos((xx-x)*PI*.042)))
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1])
  ctx.strokeStyle='rgba(30,31,30,.48)';ctx.lineWidth=max(.49,c.w/c.crop[2]*.000255);ctx.stroke()
 }
 ctx.restore()
}
// Perspective ribbons are ordered far to near. Warp the actual projection of the
// far lining separately so the opposite windows slide behind the nearer pillars.
function ribbon(ctx,img,c,point,uu0,uu1,step=8,v0=0,v1=1,layers=1){
 if(!img||uu1<=uu0||v1<=v0)return
 // Adaptive image-space affine patches. Split in depth until both end columns
 // agree on vertical scale to ~1px at the rendered resolution. The centre line
 // remains projectively correct. Receding patches are not given equal widths.
 const edge=u=>[point(u,1-v0),point(u,1-v1)]
 const h=(v1-v0)*img.height
 const renderer=(u0,u1,a,b,depth)=>{
  const [lt,lb]=a,[rt,rb]=b
  const dp=min(lt[2],lb[2],rt[2],rb[2])
  if(max(lt[2],lb[2],rt[2],rb[2])<.078)return
  if(dp>.077&&(max(lt[0],lb[0],rt[0],rb[0])< -1.5||min(lt[0],lb[0],rt[0],rb[0])>c.w+1.5||min(lt[1],lb[1],rt[1],rb[1])>c.h+2||max(lt[1],lb[1],rt[1],rb[1])< -2))return
  const tx=(lt[0]+lb[0])*.5,rx=(rt[0]+rb[0])*.5
  const error=abs((rt[1]-lt[1])-(rb[1]-lb[1]))+abs((rt[0]-lt[0])-(rb[0]-lb[0]))
  if(depth<14&&(dp<.078||abs(rx-tx)>step||error>layers*1.314)){
    const u=.5*(u0+u1),p=edge(u)
    if(lt[2]>rt[2]){renderer(u0,u,a,p,depth+1);renderer(u,u1,p,b,depth+1)}
    else {renderer(u,u1,p,b,depth+1);renderer(u0,u,a,p,depth+1)}
    return
  }
  if(dp<.078||abs(rx-tx)<.008)return
  const sx=u0*img.width,span=(u1-u0)*img.width
  const du=(rx-tx)/span,dv=(rt[1]+rb[1]-lt[1]-lb[1])*.5/span
  const xv=(lb[0]+rb[0]-lt[0]-rt[0])*.5/h
  const yv=(lb[1]+rb[1]-lt[1]-rt[1])*.5/h
  const x0=tx-xv*h*.5,y0=(lt[1]+lb[1])*.5-yv*h*.5
  const w=min(img.width-sx,span+.919/abs(du))
  ctx.save();ctx.transform(du,dv,xv,yv,x0,y0)
  ctx.drawImage(img,sx,v0*img.height,w,h,0,0,w,h);ctx.restore()
 }
 // Split independently at the point where the nose curls out of sight.
 if(step<6){
  for(let j=11;j>=0;j--){
   const a=mix(uu0,uu1,j/12),b=mix(uu0,uu1,(j+1)/12)
   renderer(a,b,edge(a),edge(b),0)
  }
 }else renderer(uu0,uu1,edge(uu0),edge(uu1),0)
}
function kerb(ctx,img,c,rail){
 if(!img)return
 const u=(x,z)=>project(c,x,optics.edgeY,optics.track+z)
 const hi=.99,lo=-.81
 for(const base of [-33.27,-17.27,-1.27]){
  const point=(u0,a)=>u(base+16*u0,lo+a*(hi-lo))
  ribbon(ctx,img,c,point,0,1,17,0,1,3.6)
 }
}
function band(ctx,c,a,b,y,z0,z1,fill){
 const ps=[[a,y,z0],[b,y,z0],[b,y,z1],[a,y,z1]].map(q=>project(c,...q))
 if(ps.some(q=>q[2]<.088))return
 ctx.beginPath()
 for(let j=0;j<ps.length;j++)j?ctx.lineTo(ps[j][0],ps[j][1]):ctx.moveTo(ps[j][0],ps[j][1])
 ctx.closePath();ctx.fillStyle=fill;ctx.fill()
}
function drawLocal(ctx,p,c,rail){
 if(!rail.running||!p.train||!p.cab)return
 const {half,car,other:y,track:k}=optics,x=rail.front
 const near=y-half,far=y+1.218
 const slice=(h,r,z)=>project(c,h,r,z+k)
 const sidepoint=(front,reverse,level)=>(u,a)=>slice(front+(reverse?-u*20.48:-20.23+u*20.48),level,roofProfile(-.14+a*5.76))
 for(const back of [true,false]){
  const xpos=x-(back?car:0)
  if(xpos< -25||xpos>24)continue
  const res=back?[0,.991]:[0,.9585]
  const znear=sidepoint(xpos,back,near)
  const zfar=sidepoint(xpos,back,far)
  ribbon(ctx,back&&p.rearsaloon?p.rearsaloon:p.saloon,c,zfar,...res,11,0,1,1.7)
  // A cool window, never an orange emissive rectangle.
  const start=max(-30,xpos-19.84),end=min(3.10,xpos-.642)
  if(end>start){
   const metal=ctx.createLinearGradient(0,c.h*.25,0,c.h*.6)
   metal.addColorStop(0,'rgba(29,39,46,.25)');metal.addColorStop(.52,'rgba(70,96,93,.25)')
   metal.addColorStop(1,'rgba(28,54,59,.18)')
   band(ctx,c,start,end,near+.012,1.648+k,3.042+k,metal)
  }
  ribbon(ctx,back&&p.trailer?p.trailer:p.train,c,znear,...res,8,0,1,1.47)
  if(end>start){
   const st=ctx.createLinearGradient(0,0,c.w,0)
   st.addColorStop(0,'rgba(131,153,191,.08)');st.addColorStop(.7,'rgba(255,223,168,.075)');st.addColorStop(1,'rgba(82,119,156,.041)')
   band(ctx,c,start,end,near-.002,1.137+k,3.311+k,st)
  }
 }
 if(x<1.954&&x> -21){
  const nose=(u,a)=>{
   const yy=(u-.5)*3.48,zz=-.07+a*4.64
   return slice(x+headSurface(yy,zz),y+yy,zz)
  }
  ribbon(ctx,p.cab,c,nose,0,1,3.35,0,1,1.32)
  for(const [lx,ly,lr] of lamps(c,rail)){
   const u=c.w*lx,v=c.h*ly,r=Math.min(c.w*.124,lr*c.w)
   if(r<.4)continue
   ctx.save();ctx.globalCompositeOperation='screen'
   light(ctx,u,v,r,[0,'rgba(255,215,151,.83)',.12,'rgba(255,177,103,.305)',.34,'rgba(255,144,56,.079)',1,'rgba(255,103,41,0)'])
   ctx.restore()
  }
 }
}
function glass(ctx,img,c,t,rail){
 if(!img)return
 const point=(u,v)=>offsetPlane(c,u,v,'glazing')
 const a=point(0,0),b=point(1,0),p=point(0,1)
 ctx.save();ctx.globalCompositeOperation='screen'
 plane(ctx,img,a,b,p,.118+.057*rail.shadow,true)
 plane(ctx,img,[a[0]-2.01,a[1]+1.21],[b[0]-2.01,b[1]+1.21],[p[0]-2.01,p[1]+1.21],.029,true)
 ctx.restore()
}
function memory(ctx,img,c,state,layer){
 if(!img||state.memory<=.001&&!state.wipe)return
 const [x,y,w,h]=rectScreen(c,c.summer)
 if(state.memory>.001){
   ctx.save();ctx.globalAlpha=state.memory;ctx.drawImage(img,x,y,w,h);ctx.restore()
 }
 if(state.wipe&&layer&&state.memory<.997){
  let q=layer.getContext('2d')
  if(layer.width!==c.w||layer.height!==c.h){layer.width=c.w;layer.height=c.h}
  q.clearRect(0,0,c.w,c.h);q.drawImage(img,x,y,w,h)
  q.globalCompositeOperation='destination-in';q.drawImage(state.wipe,0,0,c.w,c.h)
  q.globalCompositeOperation='source-over';ctx.drawImage(layer,0,0)
 }
}
function shell(ctx,p,c,passage){
 const maps=[['compartment','shadowcar','shell'],['opposite','shadowseat','chair'],['sill','shadowcan','sill']]
 for(const [lit,dark,zone] of maps){
  if(!p[lit])continue
  const shot=(key,opacity=1)=>{
   const [u,v,w,h]=p.rect?.[key]||[0,0,1,1]
   const a=offsetPlane(c,u,v,zone),b=offsetPlane(c,u+w,v,zone),d=offsetPlane(c,u,v+h,zone)
   plane(ctx,p[key],a,b,d,opacity)
  }
  shot(lit)
  if(p[dark]&&passage.shadow>.002)shot(dark,passage.shadow)
 }
}
export function paperFrame(ctx,p,w,h,state,layer=null){
 const c=pose(w,h,state),rail=passage(c,state.trainSecond)
 ctx.save();ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality=state.print?'high':'low'
 ctx.fillStyle='#212c36';ctx.fillRect(0,0,w,h)
 drawSea(ctx,p.sea,c,state.clock)
 drawMast(ctx,p.mast,c)
 kerb(ctx,p.kerb,c,rail)
 drawLocal(ctx,p,c,rail)
 memory(ctx,p.mirror,c,state,layer)
 glass(ctx,p.glazing,c,state.clock,rail)
 shell(ctx,p,c,{shadow:rail.shadow*(1-state.memory)})
 ctx.restore();return c
}
export class Paper {
 constructor(canvas,p){
   this.canvas=canvas;this.p=p;this.ctx=canvas.getContext('2d',{alpha:false})
   this.layer=document.createElement('canvas')
 }
 render(state){return paperFrame(this.ctx,this.p,this.canvas.width,this.canvas.height,state,this.layer)}
 destroy(){this.layer.width=this.layer.height=0}
}
