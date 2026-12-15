/* The train film: two eye spaces, a shared view frustum.
 * The moving local uses a hinged, projectively textured shell, a separate far
 * window lining and the curved cab. It never renders as a pre-timed video.
 * The compartment is a camera-calibrated subset of the original Blender geometry.
 */
import {optics,pose,fx,fy,passage,xNose,headSurface,roofProfile,lamps,smooth} from './optics.js'
import * as s from './shaders.js'
const normalRect=[0,0,1,1],noLamp=[0,0,-1]
const media={
 shell:['compartment','shadowcar'],
 chair:['opposite','shadowseat'],
 stilllife:['sill','shadowcan']
}
export function unpackGeometry(bytes){
 const d=new DataView(bytes),tag=(p,n)=>String.fromCharCode(...new Uint8Array(bytes,p,n)).split('\0')[0]
 if(tag(0,4)!=='KSC2')throw new Error('Incomplete cabin')
 const n=d.getUint32(4,true),f=d.getFloat32(8,true),aspect=d.getFloat32(12,true)
 if(n!==3||Math.abs(f-fx)>.001||Math.abs(aspect-optics.a)>.003)throw new Error('Mismatched optics')
 const out=[]
 let p=16
 for(let j=0;j<n;j++){
  const key=tag(p,16);p+=16
  const nv=d.getUint32(p,true),ni=d.getUint32(p+4,true),size=d.getUint32(p+8,true);p+=12
  if(!(key in media)||nv>300000||ni>1800000||ni%3||!(size===2||size===4))throw new Error('Layer damaged: '+key)
  const points=new Uint16Array(bytes,p,nv*3);p=(p+nv*6+3)&~3
  const ids=new (size===2?Uint16Array:Uint32Array)(bytes,p,ni);p=(p+size*ni+3)&~3
  out.push({key,points,ids})
 }
 if(p!==bytes.byteLength)throw new Error('Truncated frame')
 return out
}
function grid(us,vs,point){
 const v=[],i=[],nx=us.length
 for(let y=0;y<vs.length;y++)for(let x=0;x<us.length;x++){
  const u=us[x],t=vs[y];v.push(...point(u,t),u,t)
  if(x&&y){
    const q=y*nx+x;i.push(q-1-nx,q-nx,q,q-1-nx,q,q-1)
  }
 }
 return {points:new Float32Array(v),ids:new Uint16Array(i)}
}
function roofStamp(reverse){
 const pos=[],ids=[]
 const modelX=x=>reverse?-40.46-x:x
 const vertex=(x,y,z,s,t)=>{
  // The original orthographic plates use 200 texels per metre.
  pos.push(modelX(x),y,z,(s+20.23)/20.48,(5.62-t)/5.76)
 }
 function panel(us,vs,fn){
   const nx=us.length
   for(let j=0;j<vs.length;j++)for(let i=0;i<us.length;i++){
    const q=pos.length/5;vertex(...fn(us[i],vs[j]))
    if(i&&j)ids.push(q-1-nx,q-nx,q,q-1-nx,q,q-1)
   }
 }
 const axis=(n,lo=0,hi=1)=>Array.from({length:n+1},(_,i)=>lo+(hi-lo)*i/n)
 const slope=[...axis(16,0,Math.PI/2),...axis(8,.553*Math.PI,Math.PI)]
 panel([0,.22,.48,.82,.959,.998,1],slope,(u,v)=>{
   const y=-1.429*Math.cos(v),z=3.417+.292*Math.sin(v)
   const tip=headSurface(y,z)-.048
   return [-19.858+(19.858+tip)*u,y,z,-9.263+u*1.101,Math.min(z,3.689)]
 })
 const clip=(xs,xe,ys,ye,zs,ze,s)=>{
   const t0=3.452,t1=3.554
   for(let x of [xs,xe])panel([0,1],[0,1],(a,b)=>[x,ys+(ye-ys)*a,zs+(ze-zs)*b,s+.073*a,t0+(t1-t0)*b])
   for(let z of [zs,ze])panel([0,1],[0,1],(a,b)=>[xs+(xe-xs)*a,ys+(ye-ys)*b,z,s+.227*a,t0+(t1-t0)*b])
 }
 for(const x of [-18.53,-14.372]){
   clip(x-.295,x+.295,-.431,.152,3.683,3.939,-8.173)
   panel([x-.307,x+.307],[3.694,3.929,3.946],(u,v)=>[u,-.449,v,u,v])
   panel([x-.307,x+.307],[-.451,.169],(u,v)=>[u,v,3.946,u,3.926])
 }
 for(const x of [-5.896,-11.124]){
  // Add the visible vertical return and ends of the casing. A flat crop alone
  // would float above the roof when the train changes angle.
  
  clip(x-1.485,x+1.485,-.932,.932,3.601,3.787,-9.383)
  panel([x-1.423,x+1.423],[3.601,3.687,3.737,3.772,3.854,3.889,3.931,3.972,4.01],(u,v)=>{
    const a=Math.max(0,(v-3.777)/.241),y=-1.015*Math.sqrt(Math.max(.044,1-a*a))
    return [u,y,v,u,v]
  })
  for(const x0 of [x-1.421,x+1.421]){
    panel([0,.2,.438,.72,1],axis(16,-1,1),(a,b)=>{
      const z0=3.639,z1=3.777+.241*Math.sqrt(Math.max(0,1-b*b))
      return [x0,1.013*b,z0+(z1-z0)*a,-8.454+.121*b,3.489+.077*a]
    })
  }
 }
 // The steel bow sits inboard. Its bottom strut is sunk into the roof,
 // never separated by a strip of bright sky.
 panel([-17.268,-16.446,-15.791,-15.09,-14.89],[3.627,3.707,4.001,4.721,5.596],(x,z)=>[x,-.284,z,x,z])
 return {points:new Float32Array(pos),ids:new Uint16Array(ids),type:reverse?'trailer':'train'}
}
export function coachShell(includeTail=false){
 const saloon=[],skin=[],endcap=[]
 // Each roof panel follows the original elliptical cross-section. The fittings
 // above it are shallower and sit independently inboard of the eaves.
 const abscissa=[0,.018,.033,.11,.251,.38,.55,.735,.844,.883,.917,.939]
 const row=[3.473,3.469,3.435,3.412,3.398,3.065,2.961,1.748,1.328,1.155,1.042,.956,.938,.86,.72,.464,.31,.011,-.14].map(z=>(5.62-z)/5.76)
 for(const reverse of [true,false]){
  const xx=u=>reverse?-20.23-u*20.48:-20.23+u*20.48
  const face=reverse?.991:.95991
  const pack=(m,type)=>({...m,type})
  saloon.push(pack(grid([0,face],[0,1],(u,v)=>[xx(u),1.254,5.62-v*5.76]),reverse?'rearsaloon':'saloon'))
  const ux=[...abscissa,face]
  const type=reverse?'trailer':'train'
  skin.push(pack(grid(ux,row,(u,v)=>{
   const z=5.62-v*5.76
   let y=z>=1.14?-1.432:z>=.94?-1.43+(.14-(z-1))*.351:-1.35+Math.min(.328,(.938-z)*1.5)
   if(z>3.435)y=-1.432*Math.sqrt(Math.max(.01,1-((z-3.435)/.28)**2))
   const dx=reverse?0:smooth(.914,.96,u)*smooth(3.394,3.708,z)*.126
   return [xx(u)+dx,y,z]
  }),type))
  skin.push(roofStamp(reverse))
 }
 const ys=Array.from({length:81},(_,i)=>i/80),zs=Array.from({length:49},(_,i)=>i/48)
 for(const y of [-1.428,-1.404,-1.306,-1.165,-.902,-.846,-.682,-.451,-.435,-.377,-.272,0,.272,.377,.435,.451,.682,.846,.902,1.165,1.306,1.404,1.428])ys.push(.5+y/3.48)
 for(const z of [.143,.81,.856,.941,.981,1.018,1.134,1.307,1.476,1.887,1.97,2.877,3.022,3.106,3.142,3.181,3.611])zs.push((4.57-z)/4.64)
 endcap.push(grid([...new Set(ys)].sort((a,b)=>a-b),[...new Set(zs)].sort((a,b)=>a-b),(u,v)=>{
   const y=(u-.5)*3.48,z=4.57-v*4.64
   return [headSurface(y,z),y,z]
 }))
 endcap[0].type='cab'
 if(includeTail){
  const points=new Float32Array(endcap[0].points)
  for(let i=0;i<points.length;i+=5){points[i]=-40.46-points[i];points[i+1]=-points[i+1]}
  endcap.push({points,ids:endcap[0].ids,type:'tail'})
 }
 return [saloon,skin,endcap]
}
export class Lumen {
 constructor(canvas,p,bytes){
  this.canvas=canvas;this.p=p
  const g=this.gl=canvas.getContext('webgl2',{antialias:false,alpha:false,premultipliedAlpha:false,preserveDrawingBuffer:true,depth:true,powerPreference:'high-performance',stencil:false,failIfMajorPerformanceCaveat:true})
  if(!g)throw new Error('WebGL 2 unavailable')
  this.stack=[]
  try{
   // Do not send a software WebGL queue hundreds of thousands of GL calls
   // when direct, perspective-correct C rendering is available on this machine.
   const id=g.getExtension('WEBGL_debug_renderer_info')
   if(id&&/swiftshader|llvmpipe|softpipe|software rasterizer|microsoft basic render|lavapipe|virgl|mock renderer|\bwarp\b/i.test(g.getParameter(id.UNMASKED_RENDERER_WEBGL)))throw new Error('Use native CPU film')
   this.ink()
   const max=g.getParameter(g.MAX_TEXTURE_SIZE)
   if(max<4096||g.getParameter(g.MAX_DRAW_BUFFERS)<3)throw new Error('Insufficient texture capacity')
   this.empty=this.item('VertexArray')
   this.room=unpackGeometry(bytes).map(d=>this.object(d,true))
   this.train=coachShell().map(pass=>pass.map(d=>this.object(d)))
   this.tex={}
   g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true)
   g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL,false)
   g.pixelStorei(g.UNPACK_COLORSPACE_CONVERSION_WEBGL,g.BROWSER_DEFAULT_WEBGL)
   for(const key of ['sea','mast','kerb','glazing','compartment','opposite','sill','shadowcar','shadowseat','shadowcan','train','saloon','trailer','rearsaloon','cab','mirror','glimmer']){
    if(!p[key])throw new Error('Missing plate '+key)
    this.tex[key]=this.texture(p[key],/^(?:train|saloon|trailer|rearsaloon|cab|mast|kerb)$/.test(key))
   }
   this.wipeTex=this.texture(null,false)
   this.frame=this.item('Framebuffer')
   this.depth=this.item('Renderbuffer')
   this.tex.bright=this.texture(null,false)
   this.tex.dim=this.texture(null,false)
   this.tex.passing=this.texture(null,false)
   this.fullPass={camera:['crop','eye','rightV','upV','forward','focal']}
   this.lastRoom=''
   this.label='gl'
   this.check('load')
  }catch(error){
   this.destroy(true)
   throw error
  }
 }
 item(kind,...a){
  const gl=this.gl,o=gl['create'+kind](...a)
  if(!o)throw new Error('Unable to allocate '+kind)
  this.stack.push([kind,o]);return o
 }
 check(tag){
  const g=this.gl,n=g.getError()
  if(n!==g.NO_ERROR)throw new Error(tag+' GL '+n)
 }
 program(vs,fs){
  const g=this.gl,p=this.item('Program')
  for(const [kind,source] of [[g.VERTEX_SHADER,vs],[g.FRAGMENT_SHADER,fs]]){
   const shader=g.createShader(kind)
   g.shaderSource(shader,source);g.compileShader(shader)
   if(!g.getShaderParameter(shader,g.COMPILE_STATUS)){
    const err=g.getShaderInfoLog(shader);g.deleteShader(shader);throw new Error(err)
   }
   g.attachShader(p,shader);g.deleteShader(shader)
  }
  g.linkProgram(p)
  if(!g.getProgramParameter(p,g.LINK_STATUS))throw new Error(g.getProgramInfoLog(p))
  const loc={}
  for(let i=0;i<g.getProgramParameter(p,g.ACTIVE_UNIFORMS);i++){
    const name=g.getActiveUniform(p,i).name;loc[name]=g.getUniformLocation(p,name)
  }
  return {p,loc}
 }
 ink(){
  this.roomInk=this.program(s.roomVertex,s.roomFragment)
  this.seaInk=this.program(s.fullVertex,s.coastFragment)
  this.carInk=this.program(s.carVertex,s.carFragment)
  this.finInk=this.program(s.fullVertex,s.finishFragment)
 }
 object(d,room=false){
  const g=this.gl,vao=this.item('VertexArray'),vert=this.item('Buffer'),index=this.item('Buffer')
  g.bindVertexArray(vao)
  g.bindBuffer(g.ARRAY_BUFFER,vert);g.bufferData(g.ARRAY_BUFFER,d.points,g.STATIC_DRAW)
  g.enableVertexAttribArray(0)
  g.vertexAttribPointer(0,3,room?g.UNSIGNED_SHORT:g.FLOAT,false,room?6:20,0)
  if(!room){g.enableVertexAttribArray(1);g.vertexAttribPointer(1,2,g.FLOAT,false,20,12)}
  g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,index);g.bufferData(g.ELEMENT_ARRAY_BUFFER,d.ids,g.STATIC_DRAW)
  g.bindVertexArray(null)
  return {vao,count:d.ids.length,type:d.type,kind:d.ids.BYTES_PER_ELEMENT===2?g.UNSIGNED_SHORT:g.UNSIGNED_INT,key:d.key}
 }
 texture(img,mips=false){
  const g=this.gl,t=this.item('Texture'),k=g.TEXTURE_2D;g.bindTexture(k,t)
  g.texParameteri(k,g.TEXTURE_MAG_FILTER,g.LINEAR)
  g.texParameteri(k,g.TEXTURE_MIN_FILTER,mips?g.LINEAR_MIPMAP_LINEAR:g.LINEAR)
  g.texParameteri(k,g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE)
  g.texParameteri(k,g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE)
  if(img)g.texImage2D(k,0,g.RGBA,g.RGBA,g.UNSIGNED_BYTE,img)
  else g.texImage2D(k,0,g.RGBA,1,1,0,g.RGBA,g.UNSIGNED_BYTE,new Uint8Array(4))
  if(mips&&img)g.generateMipmap(k)
  return t
 }
 set(q,values){
  const g=this.gl
  for(const [name,v] of Object.entries(values)){
   const at=q.loc[name]
   if(at==null)continue
   if(typeof v==='number')g.uniform1f(at,v)
   else if(v.length===2)g.uniform2fv(at,v)
   else if(v.length===3)g.uniform3fv(at,v)
   else if(v.length===4)g.uniform4fv(at,v)
  }
 }
 sample(q,id,slot,t){
  const g=this.gl;g.activeTexture(g.TEXTURE0+slot)
  g.bindTexture(g.TEXTURE_2D,t);g.uniform1i(q.loc[id],slot)
 }
 prep(q,c){
  this.gl.useProgram(q.p)
  this.set(q,{crop:c.crop,eye:c.world,rightV:optics.right,upV:optics.up,forward:optics.fwd,offset:c.eye.slice(0,2),focal:[fx,fy]})
 }
 allocations(w,h){
  if(w===this.w&&h===this.h)return
  this.w=w;this.h=h;this.lastRoom=''
  const g=this.gl,k=g.TEXTURE_2D,F=g.FRAMEBUFFER
  g.viewport(0,0,w,h)
  g.bindFramebuffer(F,this.frame)
  for(const [i,t] of [this.tex.bright,this.tex.dim,this.tex.passing].entries()){
    g.bindTexture(k,t)
    g.texImage2D(k,0,g.RGBA8,w,h,0,g.RGBA,g.UNSIGNED_BYTE,null)
    g.framebufferTexture2D(F,g.COLOR_ATTACHMENT0+i,k,t,0)
  }
  g.bindRenderbuffer(g.RENDERBUFFER,this.depth)
  g.renderbufferStorage(g.RENDERBUFFER,g.DEPTH_COMPONENT24,w,h)
  g.framebufferRenderbuffer(F,g.DEPTH_ATTACHMENT,g.RENDERBUFFER,this.depth)
  g.drawBuffers([g.COLOR_ATTACHMENT0,g.COLOR_ATTACHMENT1,g.COLOR_ATTACHMENT2])
  if(g.checkFramebufferStatus(F)!==g.FRAMEBUFFER_COMPLETE)throw new Error('Film memory')
  g.bindFramebuffer(F,null)
 }
 draw(obj){
  const g=this.gl;g.bindVertexArray(obj.vao);g.drawElements(g.TRIANGLES,obj.count,obj.kind,0)
 }
 fill(){const g=this.gl;g.bindVertexArray(this.empty);g.drawArrays(g.TRIANGLES,0,3)}
 bake(c){
  const key=c.crop.concat(c.eye).map(n=>Math.round(n*1e6)).join('|')
  if(this.lastRoom===key)return
  const g=this.gl,q=this.roomInk
  g.bindFramebuffer(g.FRAMEBUFFER,this.frame)
  g.enable(g.DEPTH_TEST);g.disable(g.BLEND)
  g.depthMask(true);g.depthFunc(g.LEQUAL)
  g.clearColor(0,0,0,0);g.clearDepth(1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT)
  this.prep(q,c)
  for(const d of this.room){
   const [pos,neg]=media[d.key]
   this.sample(q,'positive',0,this.tex[pos]);this.sample(q,'negative',1,this.tex[neg])
   this.sample(q,'catchlight',2,this.tex.glimmer)
   this.set(q,{posCrop:this.p.rect?.[pos]||normalRect,negCrop:this.p.rect?.[neg]||normalRect})
   this.draw(d)
  }
  g.bindFramebuffer(g.FRAMEBUFFER,null)
  this.lastRoom=key
 }
 render(state){
  const g=this.gl,w=this.canvas.width,h=this.canvas.height,c=pose(w,h,state),rail=passage(c,state.trainSecond)
  if(g.isContextLost())throw new Error('Context interrupted')
  this.allocations(w,h);this.bake(c)
  g.disable(g.BLEND);g.disable(g.DEPTH_TEST);g.depthMask(true)
  g.clearDepth(1);g.clear(g.DEPTH_BUFFER_BIT)
  const a=this.seaInk;this.prep(a,c)
  this.set(a,{seaRect:c.sea,post:optics.mast,clockS:state.clock})
  this.sample(a,'sea',0,this.tex.sea);this.sample(a,'mast',1,this.tex.mast);this.sample(a,'kerb',2,this.tex.kerb)
  this.fill()
  g.enable(g.BLEND);g.blendFunc(g.ONE,g.ONE_MINUS_SRC_ALPHA)
  if(rail.running&&rail.front> -24&&rail.front<47){
   const r=this.carInk;this.prep(r,c)
   this.sample(r,'sea',1,this.tex.sea)
   this.set(r,{locationX:rail.front,exposure:state.paused||state.print?.000019:.000427})
   g.enable(g.DEPTH_TEST);g.depthFunc(g.LEQUAL);g.depthMask(true)
   for(let i=0;i<3;i++){
     if(i===2&&rail.front>1.98)continue
     g.uniform1i(r.loc.layer,i)
     for(const d of this.train[i]){
      this.sample(r,'carriage',0,this.tex[d.type])
      this.draw(d)
     }
   }
   g.disable(g.DEPTH_TEST)
  }
  const q=this.finInk
  this.prep(q,c)
  const lt=lamps(c,rail)
  this.set(q,{photo:c.summer,clockS:state.clock,darkening:rail.shadow*(1-state.memory),lampA:lt[0]||noLamp,lampB:lt[1]||noLamp,
   crossing:[rail.front,rail.shine*(1-state.memory)],memory:state.memory||0,wet:state.wet||0,hasWipe:state.wipe?1:0})
  this.sample(q,'roomLight',0,this.tex.bright);this.sample(q,'roomShadow',1,this.tex.dim)
  this.sample(q,'glazing',2,this.tex.glazing);this.sample(q,'mirror',3,this.tex.mirror)
  this.sample(q,'roomGlow',5,this.tex.passing)
  this.sample(q,'wipe',4,this.wipeTex)
  if(state.wipe&&(this.oldWipe!==state.wipe||this.oldInk!==state.ink)){
   g.texImage2D(g.TEXTURE_2D,0,g.RGBA,g.RGBA,g.UNSIGNED_BYTE,state.wipe)
   this.oldWipe=state.wipe;this.oldInk=state.ink
  }
  this.fill()
  if(!this.started){this.check('first image');this.started=true}
  return c
 }
 destroy(force=false){
  const g=this.gl
  while(this.stack.length){
    const [kind,o]=this.stack.pop();g['delete'+kind](o)
  }
  g.bindFramebuffer(g.FRAMEBUFFER,null);g.bindVertexArray(null);g.useProgram(null)
  if(force)g.getExtension('WEBGL_lose_context')?.loseContext()
  this.p=null
 }
}
