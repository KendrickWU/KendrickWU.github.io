// A live two-sided take. The atlas geometry is the same eight meshes as the short.
import {coachShell} from '../lumen.js'

export const CATCH=2.25+11.94/10.91
export const END=8.3
export const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x))
const s=(a,b,x)=>{let y=clamp((x-a)/(b-a));return y*y*(3-2*y)}
const range=(t)=>-1.094*t-Math.sign(t)*1.81*Math.max(0,Math.abs(t)-1.15)**3
// A and B look at opposite sides of the same crossing. In the second cut,
// time is retimed, but the longitudinal seat-to-photographer position is shared.
export function reverseAt(a){
  const x=11.94-10.91*(a-2.25)
  let lo=-2.439,hi=2.457
  for(let i=0;i<17;i++){let mid=(lo+hi)/2;if(range(mid)>x)lo=mid;else hi=mid}
  const d=(lo+hi)/2,t=d+2.44
  return {t,x:clamp(x,-12,12),focus:s(.70,1.66,t)*s(4.14,3.28,t),offset:-clamp(x,-6.8,6.4)*1428/13.68*.473*s(2.75,.4,Math.abs(x))+3.6*Math.sin(1.09*t),pulse:Math.exp(-((d/.049)**2))}
}
export const trainNames=['saloon','rearsaloon','train','trailer','cab','tail']
const names=['cross','lane','man','mattes']
const urlFor=(k)=>new URL(names.includes(k)?k+(k==='mattes'?'.png':'.webp'):'../images/'+k+'.webp',import.meta.url)
function read(url,signal){
 return new Promise((resolve,reject)=>{
   if(signal.aborted){reject(signal.reason);return}
   const img=new Image();img.decoding='async'
   const fail=()=>{img.removeAttribute('src');reject(signal.reason||new Error('Missing artwork'))}
   signal.addEventListener('abort',fail,{once:true})
   img.onload=()=>{signal.removeEventListener('abort',fail);resolve(img)}
   img.onerror=()=>{signal.removeEventListener('abort',fail);fail()}
   img.src=url
 })
}
function program(gl,vert,frag){
 const p=gl.createProgram(),st=[]
 try{
  for(const [kind,source] of [[gl.VERTEX_SHADER,vert],[gl.FRAGMENT_SHADER,frag]]){
   const sh=gl.createShader(kind);st.push(sh)
   gl.shaderSource(sh,source);gl.compileShader(sh)
   if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh))
   gl.attachShader(p,sh)
  }
  gl.linkProgram(p)
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p))
  return {p,loc:new Map()}
 }catch(e){gl.deleteProgram(p);throw e}finally{for(const x of st)gl.deleteShader(x)}
}
const trainsVert=`#version 300 es
precision highp float;
layout(location=0) in vec3 body;
layout(location=1) in vec2 texel;
uniform float tick;
uniform vec3 eye;
uniform vec2 layer;
out vec2 uv;
out vec2 source;
out float level;
void main(){
 float x=body.x+10.91*(tick-2.25);
 float z=body.z+smoothstep(.2,1.1,body.z)*(.007*sin(tick*16.9)+.0035*sin(tick*20.)*sin(body.x*.23));
 float dep=15.21+body.y-eye.y;
 vec2 screen=vec2(470.0+(x-eye.x)*1440./dep,840.4+(eye.z-z)*1440./dep);
 vec2 screen01=vec2(screen.x/941., (screen.y-448.)/640.);
 gl_Position=vec4((2.*screen01.x-1.)*dep,(1.-2.*screen01.y)*dep,1.013*dep-1.006,dep);
 uv=texel;level=z;source=screen;
}`
const trainsFrag=`#version 300 es
precision highp float;
uniform sampler2D atlas;
uniform int kind;
uniform float redTurn;
in vec2 uv;
in vec2 source;
in float level;
out vec4 pixel;
float soft(float x){return 1./(1.+x*x);}
float ga(float z){return exp(-z*z);}
void main(){
 vec4 col=texture(atlas,uv);
 vec3 m=col.rgb;
 if(kind<=1){
   float cabin=smoothstep(1.03,1.41,level)*(1.-smoothstep(3.055,3.225,level));
   vec3 lit=(m*vec3(1.35,1.3,1.22)+vec3(.098,.070,.055))*mix(.82,1.125,smoothstep(1.28,3.22,level));
   vec3 unseen=vec3(.235,.18,.144)+vec3(.19,.12,.086)*smoothstep(1.48,2.99,level);
   m=mix(unseen,lit,col.a)+vec3(.14,.085,.04)*ga((level-3.055)*6.);
   col.a=max(col.a,cabin);
 } else if(kind<=3) {
   m=m*vec3(.86,.96,1.066)*(.78+.16*smoothstep(0.,3.5,level))+vec3(.03,.038,.05);
   m+=vec3(.211,.026,.009)*soft((source.x-160.)/68.)*(.26+.74*redTurn)*smoothstep(.67,1.54,level)*(1.-smoothstep(2.55,3.84,level));
   m+=vec3(.17,.102,.042)*soft((source.x-746.)/134.)*smoothstep(.43,1.12,level)*(1.-smoothstep(3.25,3.91,level));
   if(col.a<.12&&level>1.37&&level<3.1&&uv.x>.021&&uv.x<.932){
      if(level>2.42&&level<2.46)m=vec3(.33,.22,.16);
      else discard;
   }
 } else m=m*vec3(.86,.92,1.02)+vec3(.03,.036,.04);
 if(col.a<.105)discard;
 pixel=vec4(clamp(m,0.,1.),1.);
}`
const fieldVert=`#version 300 es
precision highp float;
out vec2 screen;
void main(){
 vec2 xy=vec2(-1.,-1.);
 if(gl_VertexID==1)xy.x=3.;
 if(gl_VertexID==2)xy.y=3.;
 gl_Position=vec4(xy,0.,1.);
 screen=vec2((xy.x+1.)*.5,(1.-xy.y)*.5);
}`
const fieldFrag=`#version 300 es
precision highp float;
in vec2 screen;
out vec4 pixel;
uniform vec2 crop;
uniform vec3 eye;
uniform float turn;
uniform float dusk;
uniform float movie;
uniform bool fromTrain;
uniform bool stillMotion;
uniform bool running;
uniform vec4 reverse;
uniform vec2 bracket;
uniform sampler2D plateA;
uniform sampler2D mattes;
uniform sampler2D rollingStock;
uniform sampler2D plateB;
uniform sampler2D portrait;
uniform vec2 fieldSize;
const vec2 aSize=vec2(941.,1672.);
const vec2 bSize=vec2(1536.,1024.);
const float F=1440.;
float ga(float x){return exp(-x*x);}
float g2(vec2 p){return exp(-dot(p,p));}
float soft(float d){return 1./(1.+d*d);}
float bend(float a,float b,float x){float y=clamp((x-a)/(b-a),0.,1.);return y*y*(3.-2.*y);}
float rnd(vec2 p){vec3 q=fract(p.xyx*0.1030791);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(rnd(i),rnd(i+vec2(1,0)),f.x),mix(rnd(i+vec2(0,1)),rnd(i+vec2(1)),f.x),f.y);}
vec3 coast(vec2 p){return texture(plateA,clamp(p/aSize,vec2(.0008),vec2(.9992))).rgb;}
vec4 train(vec2 p){
 vec2 uv=vec2(p.x/941.,1.-(p.y-448.)/640.);
 if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))return vec4(0);
 return texture(rollingStock,uv);
}
float light(vec3 p){return dot(p,vec3(.26,.62,.12));}
vec3 signalDisk(vec3 base,vec2 xy,float amount){
 float dist=length(xy),r=amount*bend(11.23,8.9,dist);
 vec3 hot=vec3(1.09,.19,.057)+vec3(.11,.203,.044)*bend(8.35,4.61,dist);
 return mix(base,hot,r)+vec3(.328,.021,.0037)*soft(dist*.043)*amount;
}
vec3 streetCanvas(vec2 p){
 vec2 q=p;
 q.x+=eye.x*F/13.15;
 q.y-=(eye.z-1.77)*F/13.15;
 vec3 masks=texture(mattes,clamp(q/aSize,vec2(.0008),vec2(.9992))).rgb;
 float v=p.y;
 float nose=10.91*(movie-2.25), tail=nose-40.46;
 float on0=mod(movie+.056,1.03)<.515?1.:.075;
 float on1=mod(movie+.056,1.03)>=.515?1.:.075;
 float duty=bend(6.94,6.86,movie);
 if(stillMotion){on0=.8;on1=.21;}
 on0*=duty;on1*=duty;
 vec3 base=coast(q);
 float wMask=masks.b*(1.-masks.g)*(1.-masks.r);
 if(wMask>.002){
   float n=noise(vec2(p.x*.051+movie*.2,p.y*.261-movie*1.4))-.5;
   float d=(p.y-830.)*.0101;
   float dy=sin(21./max(.45,.81+d)+movie*2.7+(n+1.)*.87+p.x*.019);
   float dx=n*8.7+sin(movie*4.83+.104*p.y)*1.25;
   vec3 sea=coast(q+vec2(dx,dy*max(.3,d)*1.52));
   sea+=vec3(.131,.168,.169)*bend(.52,.96,n+dy*.586)*bend(.17,.91,d);
   base=mix(base,sea,wMask*.91);
 }
 float cover=bend(-.89,.58,nose-(p.x-470.)/95.)*bend(41.4,38.39,nose-(p.x-470.)/95.);
 if(v>948.){
   float land=bend(-5.,11.,(v-956.)*.435+139.-abs(q.x-467.));
   float val=light(base);
   float water=bend(.225,.525,val)*land;
   float laneWidth=bend(985.,1067.,v)*(1.-bend(1216.,1581.,v));
   float random1=noise(vec2(q.x*.075,v*.40));
   float random2=noise(vec2(q.x*.11,v*.289+movie*.628));
   float jitter=(.17+.58*bend(960.,1672.,v));
   float dy=(random1-.5)*38.+(random2-.5)*29.;
   float wr=sin(v*.266+7.637*movie+.055*p.x+noise(p*.017)*6.);
   vec4 mirror=train(vec2(p.x+(random2-.5)*19.,2.*(840.4+F*eye.z/(15.21-eye.y))-v+(dy+4.3*wr)*jitter));
   base*=1.-(.18+.28*bend(.17,.58,val))*cover*laneWidth*land;
   base+=mirror.rgb*vec3(1.13,.828,.625)*mirror.a*water*laneWidth*(.18+.26*random1);
   float red=ga((v-1275.+dy)/173.)*(.16+.54*water+.22*val);
   float sx=q.x+dy*.125;
   base+=vec3(.675,.045,.013)*red*(soft((sx-113.+(v-1248.)*.061)/14.)*on0+soft((sx-191.+(v-1248.)*.03)/16.2)*on1);
   float lead=(q.x-470.)/95.-nose,nearP=bend(-.45,.52,lead)*ga((lead-2.47)/3.9);
   base+=vec3(.458,.361,.201)*nearP*ga((v-1054.)/101.)*land*(.16+.53*water+random1*.22);
   float pulse=pow(max(0.,wr),9.)*bend(.37,.97,random2);
   base+=vec3(.079,.076,.065)*pulse*water;
 }
 vec4 car=train(p);
 if(running){
    vec4 a=train(p-vec2(3.02,0)),b=train(p+vec2(3.02,0));
    float ca=a.a*.21+b.a*.21+car.a*.58;
    car.rgb=(a.rgb*a.a*.21+b.rgb*b.a*.21+car.rgb*car.a*.58)/max(ca,.001);
    car.a=ca;
 }
 float fg=max(masks.r,masks.g);
 if(p.y>987.)fg=max(bend(775.,790.,q.x),bend(106.,85.,q.x));
 base=mix(base,car.rgb,car.a*(1.-fg));
 if(masks.r>.123)base=mix(base,coast(q),masks.r);
 if(v>470.&&v<955.){
    float headAt=470.+(nose-eye.x)*F/(14.35-eye.y);
    float headY=840.4+(eye.z-1.477)*F/(14.35-eye.y);
    float appears=bend(-.37,-2.913,nose)*bend(-11.42,-4.12,nose);
    base+=vec3(1.18,.873,.521)*(g2((p-vec2(headAt,headY))/vec2(16.,11.))+.25*g2((p-vec2(headAt,headY))/vec2(56.,38.)))*appears;
 }
 base=signalDisk(base,q-vec2(116.64,747.44),on0);
 base=signalDisk(base,q-vec2(193.22,747.2),on1);
 float wash=bend(1.91,2.8,movie)*bend(6.84,5.96,movie);
 vec2 rr=vec2((p.x+.08*p.y)/15.5,(p.y-217.*dusk)/30.1);
 vec2 rf=fract(rr)-.5;
 float fall=ga((rf.x+.79*(rnd(floor(rr))-.5))/.047)*ga(rf.y/.32)*bend(.42,.93,rnd(floor(rr)+vec2(12.7,8.9)));
 base+=vec3(.34,.40,.46)*fall*(.067+.058*wash);
 return base;
}
vec3 timber(float side,vec2 p){
 float u=p.x*8.2, f=fract(u);
 float b=.42+.51*noise(vec2(u*5.2,p.y*.013))+.49*rnd(vec2(floor(u),197.));
 vec3 wood=vec3(.073,.105,.132)*b;
 float pane=bend(.08,.17,f)*bend(.962,.89,f)*bend(.31,.39,p.x)*bend(2.25,2.,p.x);
 float y=(side<0.?p.y-541.:p.y-514.)/232.;
 pane*=bend(-.9,-.66,y)*bend(.81,.68,y)*bend(.041,.14,fract(p.y*.011));
 return mix(wood,vec3(.66,.4,.188)*(.77+.31*b),pane);
}
vec3 glassScene(vec2 screenPoint){
 float cx=786.,cy=517.,f=1428.,manD=13.68,eyeB=2.19;
 vec2 q=vec2((screenPoint.x-.5)*crop.x+reverse.z+bracket.x,(screenPoint.y-.5)*crop.y+595.+bracket.y);
 float xx=reverse.x, t=reverse.y;
 vec2 ray=vec2(q.x,q.y-cy)/f;
 float floorInv=max(0.,ray.y/eyeB);
 float hor=1./41., z=f*clamp(xx,-2.063,2.181);
 float h0=q.x+z*hor, kr=(1./11.54-hor)/279.,kl=(1./20.55-hor)/140.;
 float u=h0/max(.19,1.-(h0>0.?kr:-kl)*z);
 float wallInv=hor+max(u*kr,-u*kl);
 float src=cx+q.x+z*max(floorInv,wallInv);
 vec3 col=texture(plateB,clamp(vec2(src,q.y)/bSize,0.,1.)).rgb;
 float side=xx+ray.x*4.12;
 float gx=bend(1.867,2.01,abs(side));
 if(gx>.01)col=mix(col,timber(side,vec2((abs(side)-1.85)*1.5,q.y)),gx);
 vec2 ap=vec2((ray.x*manD+xx-.047)*1.5/2.104+.5, 1.-(eyeB-ray.y*manD)/2.104);
 if(ap.x>0.&&ap.x<1.&&ap.y>0.&&ap.y<1.52&&gx<.999){
   float foot=g2((ap-vec2(.377,.997))/vec2(.079,.025))+g2((ap-vec2(.557,.966))/vec2(.078,.023));
   col*=1.-clamp(.56*foot+.19*g2((ap-vec2(.468,1.004))/vec2(.29,.053)),0.,1.)*(1.-gx);
   if(ap.y<1.002){
     ap.x+=.005*sin(3.5*t)*bend(.83,.155,ap.y);
     ap.y+=.006*sin(4.31*t)*(ap.x-.52)*bend(.4,.11,ap.y);
     vec4 guy=texture(portrait,ap);
     float canopy=bend(.282,.188,ap.y);
     float a=bend(.036,.64,guy.a)*mix(1.,.62+.35*bend(.32,.7,light(guy.rgb)),canopy)*(1.-gx);
     vec3 ink=guy.rgb*vec3(.806,.848,.903)+vec3(.01,.026,.035);
     col=mix(col,ink,a);
     col+=vec3(.53,.36,.2)*g2((ap-vec2(.447,.232))/vec2(.018,.012))*ga((t-2.416)/.085)*(1.-gx);
   }else{
     float dark=g2((ap-vec2(.462,1.014))/vec2(.274,.085));
     float n=noise(vec2(34.*ap.x,q.y*.50));
     vec4 ref=texture(portrait,vec2(ap.x+.027*(n-.5),1.987-ap.y+(n-.5)*.057));
     float opacity=ref.a*bend(1.002,1.032,ap.y)*bend(1.49,1.096,ap.y)*(.27+.24*bend(.17,.5,light(col)));
     col=mix(col,ref.rgb*.15+vec3(.01,.025,.041),opacity)*(1.-.21*dark);
   }
 }
 col+=vec3(.14,.096,.045)*g2((vec2(src,q.y)-vec2(994.,302.))/vec2(50.,39.));
 float jamb=abs(abs(xx+ray.x*5.41)-1.721);
 col=mix(col,vec3(.069,.084,.108)+vec3(.25,.14,.049)*ga((jamb-.065)/.011),bend(.112,.075,jamb));
 return col;
}
vec3 reverseFinal(vec2 p){
 float focus=reverse.w;
 vec3 sharp=glassScene(p);
 if(focus<.988){
   float b=.0035+.006*(1.-focus);
   vec3 far=glassScene(p+vec2(b,b*.71))+glassScene(p+vec2(-b,b*.67))+glassScene(p+vec2(b,-b*.72))+glassScene(p-vec2(b,b*.69));
   sharp=mix(far*.25,sharp,.078+.922*focus);
 }
 float asym=(1.-bend(2.05,3.3,abs(reverse.x)))*.32+.68;
 float l=ga((p.y-.178+.034*p.x)/.024);
 vec3 glazing=sharp*vec3(.92,.98,1.02)+vec3(.036,.05,.068)+vec3(.149,.099,.05)*l*(1.-asym*.78);
 float paneSlip=bend(0.,.12,abs(reverse.y-2.44));
 vec2 qr=vec2(p.x*(79.-33.*paneSlip),(p.y+.0005*sin(dusk*1.8))*122.);
 vec2 id=floor(qr), dp=fract(qr)-vec2(.1+.81*rnd(id),.13+.74*rnd(id+77.13));
 float scale=mix(.058,.191,pow(rnd(id+413.01),2.73))*(1.+.289*paneSlip);
 float v=length(dp/vec2(scale,scale*1.38));
 if(v<1.28){
   vec3 droplet=glazing*.66+glassScene(p-dp*vec2(.21,.11))*.19;
   droplet+=vec3(.32,.375,.413)*g2((dp/scale-vec2(.16,-.51))*4.)+vec3(.13,.154,.171)*ga((v-.79)*7.);
   glazing=mix(glazing,droplet,bend(1.28,.79,v)*mix(.79,.22,focus));
 }
 float sill=.95-.017*p.x+.003*sin(reverse.y*2.);
 return mix(glazing,vec3(.043,.057,.066)+vec3(.10,.078,.052)*ga((p.y-sill-.022)*85.),bend(sill-.016,sill+.033,p.y));
}
void main(){
 vec2 p=screen;
 vec3 color;
 if(fromTrain)color=reverseFinal(p);
 else{
  float tilt=.006*sin(movie*1.37);
  vec2 pct=p-.5;
  vec2 q=vec2(pct.x*crop.x-pct.y*crop.y*tilt+470.0+bracket.x,
              pct.y*crop.y+pct.x*crop.x*tilt+turn+bracket.y);
  color=streetCanvas(q);
 }
 vec2 vi=(p-.5)*vec2(1.7,1.38);
 color*=1.-.09*pow(dot(vi,vi),2.);
 color+=vec3(.032,.019,.01)*bend(.67,1.,light(color));
 color+=vec3((rnd(gl_FragCoord.xy+fract(61.3*dusk)*283.0)-.5)*.020);
 pixel=vec4(clamp(color,0.,1.),1.);
}`
export class Lens {
 static async open(canvas,signal,contextLost){
    const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:true,desynchronized:true,preserveDrawingBuffer:false,powerPreference:'low-power'})
    if(!gl)throw Error('WebGL 2 unavailable')
    const opt=new Lens(canvas,gl,contextLost)
    try{
     const dim=gl.getParameter(gl.MAX_TEXTURE_SIZE)
     if(dim<4096||gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)<5)throw Error('Small render budget')
     const list=[...names,...trainNames]
     const frames=await Promise.all(list.map(async n=>[n,await read(urlFor(n),signal)]))
     if(signal.aborted)throw Error('Scene closed')
     opt.init(frames)
     return opt
    }catch(e){opt.dispose();throw e}
 }
 constructor(canvas,gl,lost){this.gl=gl;this.canvas=canvas;this.obj=[];this.res=null;this.ma=new Map()
    this.lost=e=>{e.preventDefault();lost()}
    canvas.addEventListener('webglcontextlost',this.lost)
 }
 create(key,...args){const x=this.gl['create'+key](...args);if(!x)throw Error(key+' unavailable');this.obj.push([key,x]);return x}
 texture(img,sampled=false){
   const g=this.gl,key=g.TEXTURE_2D,t=this.create('Texture');g.bindTexture(key,t)
   g.texParameteri(key,g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE);g.texParameteri(key,g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE)
   g.texParameteri(key,g.TEXTURE_MIN_FILTER,sampled?g.LINEAR_MIPMAP_LINEAR:g.LINEAR)
   g.texParameteri(key,g.TEXTURE_MAG_FILTER,g.LINEAR)
   if(img){
    g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL,false)
    g.texImage2D(key,0,g.RGBA,g.RGBA,g.UNSIGNED_BYTE,img)
    if(sampled)g.generateMipmap(key)
   }else g.texImage2D(key,0,g.RGBA8,752,512,0,g.RGBA,g.UNSIGNED_BYTE,null)
   return t
 }
 init(frames){
   const g=this.gl
   this.head=program(g,trainsVert,trainsFrag)
   this.light=program(g,fieldVert,fieldFrag)
   this.emptyVAO=this.create('VertexArray')
   for(const [name,img] of frames)this.ma.set(name,this.texture(img,trainNames.includes(name)))
   this.parts=coachShell(true).flat().map(({points,ids,type})=>{
     const vao=this.create('VertexArray')
     g.bindVertexArray(vao)
     const vertex=this.create('Buffer'),inds=this.create('Buffer')
     g.bindBuffer(g.ARRAY_BUFFER,vertex);g.bufferData(g.ARRAY_BUFFER,points,g.STATIC_DRAW)
     g.enableVertexAttribArray(0);g.vertexAttribPointer(0,3,g.FLOAT,false,20,0)
     g.enableVertexAttribArray(1);g.vertexAttribPointer(1,2,g.FLOAT,false,20,12)
     g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,inds);g.bufferData(g.ELEMENT_ARRAY_BUFFER,ids,g.STATIC_DRAW)
     return {vao,size:ids.length,type,kind:trainNames.indexOf(type)}
   })
   this.fb=this.create('Framebuffer')
   this.rolling=this.texture(null)
   g.bindFramebuffer(g.FRAMEBUFFER,this.fb)
   g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,this.rolling,0)
   const z=this.create('Renderbuffer');g.bindRenderbuffer(g.RENDERBUFFER,z)
   g.renderbufferStorage(g.RENDERBUFFER,g.DEPTH_COMPONENT16,752,512)
   g.framebufferRenderbuffer(g.FRAMEBUFFER,g.DEPTH_ATTACHMENT,g.RENDERBUFFER,z)
   if(g.checkFramebufferStatus(g.FRAMEBUFFER)!==g.FRAMEBUFFER_COMPLETE)throw Error('Incomplete image layers')
   g.bindFramebuffer(g.FRAMEBUFFER,null);g.bindVertexArray(null)
   if(g.getError()!==g.NO_ERROR)throw Error('Unavailable GL texture')
 }
 uniforms(q,p){
   const g=this.gl
   for(const [k,v] of Object.entries(p)){
     if(!q.loc.has(k))q.loc.set(k,g.getUniformLocation(q.p,k))
     const a=q.loc.get(k)
     if(a===null)continue
     if(typeof v==='number')g.uniform1f(a,v)
     else if(typeof v==='boolean')g.uniform1i(a,+v)
     else if(v.length===2)g.uniform2fv(a,v)
     else if(v.length===3)g.uniform3fv(a,v)
     else if(v.length===4)g.uniform4fv(a,v)
   }
 }
 bind(q,key,n,tex){
    const g=this.gl
    if(!q.loc.has(key))q.loc.set(key,g.getUniformLocation(q.p,key))
    g.activeTexture(g.TEXTURE0+n);g.bindTexture(g.TEXTURE_2D,tex);g.uniform1i(q.loc.get(key),n)
 }
 render(when,side,pan,visual,still,playing=false){
    const g=this.gl,c=this.canvas
    if(g.isContextLost())throw Error('Scene context unavailable')
    const zoom=window.devicePixelRatio||1
    const {width,height}=c.getBoundingClientRect()
    if(!width||!height)return
    const q=Math.min(zoom,1.66,Math.sqrt(2060000/(width*height)))
    const W=Math.max(2,Math.round(q*width)),H=Math.max(2,Math.round(q*height))
    if(c.width!==W||c.height!==H){c.width=W;c.height=H}
    const a=W/H,t=when
    const ey=[.017*Math.sin(2.17*t)+pan*.255,.15+.13*s(0,2.1,t),1.77+.034*Math.sin(t*2.0)+pan*.021]
    if(side==='road'){
      const h=this.head
      g.bindFramebuffer(g.FRAMEBUFFER,this.fb);g.viewport(0,0,752,512)
      g.depthMask(true);g.disable(g.BLEND);g.clearColor(0,0,0,0);g.clearDepth(1)
      g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);g.enable(g.DEPTH_TEST);g.depthFunc(g.LEQUAL)
      g.useProgram(h.p);this.uniforms(h,{tick:t,eye:ey,redTurn:Math.floor((t+.056)/.515)%2===0?1:.16})
      const kind=g.getUniformLocation(h.p,'kind')
      let nose=10.91*(t-2.25)
      if(nose>-6.8&&nose-40.46<6.8)for(const part of this.parts){
        g.bindVertexArray(part.vao);this.bind(h,'atlas',0,this.ma.get(part.type));g.uniform1i(kind,part.kind)
        g.drawElements(g.TRIANGLES,part.size,g.UNSIGNED_SHORT,0)
      }
      g.disable(g.DEPTH_TEST)
    }
    const l=this.light
    g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,W,H);g.useProgram(l.p);g.bindVertexArray(this.emptyVAO)
    this.bind(l,'plateA',0,this.ma.get('cross'));this.bind(l,'mattes',1,this.ma.get('mattes'))
    this.bind(l,'rollingStock',2,this.rolling);this.bind(l,'plateB',3,this.ma.get('lane'));this.bind(l,'portrait',4,this.ma.get('man'))
    const streetW=Math.min(936,1635*a),streetH=streetW/a
    const r=reverseAt(t),backW=Math.min(771,Math.max(303,658*a)),backH=backW/a
    const p=side==='road'?[streetW,streetH]:[backW,backH]
    const y=side==='road'?pan*26:pan*17
    this.uniforms(l,{crop:p,eye:ey,turn:836+Math.max(0,1.15-streetH/900)*88,bracket:[(side==='road'?16:25)*pan,y],
      movie:t,dusk:still?t:visual,fromTrain:side!=='road',stillMotion:still,running:playing&&!still,reverse:[r.x,r.t,r.offset,r.focus],fieldSize:[W,H]})
    g.drawArrays(g.TRIANGLES,0,3)
 }
 dispose(){
    this.canvas.removeEventListener('webglcontextlost',this.lost)
    const g=this.gl
    for(const p of [this.head,this.light])if(p)g.deleteProgram(p.p)
    for(const [key,x] of this.obj)g['delete'+key](x)
    this.obj.length=0;this.ma.clear()
    try{g.getExtension('WEBGL_lose_context')?.loseContext()}catch{}
 }
}

