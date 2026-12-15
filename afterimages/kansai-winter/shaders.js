// GLSL ES 3.0 passes. UVs throughout are top-left to match the film plates.
// Data texture orientation is fixed at allocation; page and capture share the same output.
export const fullVertex=`#version 300 es
precision highp float;
out vec2 q;
void main(){
 vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
 gl_Position=vec4(p*2.-1.,0.,1.);
 q=vec2(p.x,1.-p.y);
}`
export const roomVertex=`#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec3 printPoint;
uniform vec4 crop;
uniform vec2 offset;
uniform vec2 focal;
out vec3 p;
void main(){
 vec2 uv=printPoint.xy/65535.;
 float d=printPoint.z*.0001;
 p=vec3(uv*d,d);
 vec2 screen=(uv-crop.xy)*d + offset*focal*vec2(-1.,1.);
 // Stored upside-down in an internal framebuffer, so v=0 is consistently top.
 gl_Position=vec4(2.*screen/crop.zw-d,d*1.001-.068,d);
}`
export const roomFragment=`#version 300 es
precision highp float;
in vec3 p;
uniform sampler2D positive;
uniform sampler2D negative,catchlight;
uniform vec4 posCrop, negCrop;
layout(location=0) out vec4 bright;
layout(location=1) out vec4 dim;
layout(location=2) out vec4 passing;
void main(){
 vec2 uv=p.xy/p.z;
 vec2 t=(uv-posCrop.xy)/posCrop.zw;
 if(any(greaterThan(abs(t-.5),vec2(.5))))discard;
 bright=texture(positive,t);
 if(bright.a<.003)discard;
 passing=texture(catchlight,uv);
 dim=texture(negative,(uv-negCrop.xy)/negCrop.zw);
}`
export const coastFragment=`#version 300 es
precision highp float;
in vec2 q;
uniform vec4 crop,seaRect;
uniform vec3 eye,forward,rightV,upV;
uniform vec2 focal,post;
uniform sampler2D sea,mast,kerb;
uniform float clockS;
out vec4 color;
float sq(float x){return x*x;}
float wire(vec3 dir,float y,float h,float sag,float thickness){
 float dist=(y-eye.y)/max(.006,dir.y);
 vec3 p=eye+dir*dist;
 float low=.5*sag*(1.-cos((p.x-post.x)*.13195));
 float dz=p.z-h+low;
 float aa=max(.0005,fwidth(dz));
 return (1.-smoothstep(.002,.002+.886*aa,abs(dz)))*min(.78,thickness/aa);
}
vec3 water(vec2 uv){
 float start=.606- .064*smoothstep(.112,.47,uv.x)-.013*smoothstep(.435,.639,uv.x);
 float wet=smoothstep(start+.002,start+.029,uv.y);
 wet*=smoothstep(.18,.226,uv.x)+.999*(1.-smoothstep(.18,.226,uv.x))*smoothstep(.731,.771,uv.y);
 float boat=1.-smoothstep(.004,.015,length((uv-vec2(.838,.557))*vec2(1.,1.6)));
 wet*=1.-boat;
 float shallow=clamp((uv.y-.525)*2.751,0.,1.);
 float phase=30.5/(max(.075,uv.y-.519)+.036);
 float t=clockS;
 float primary=sin(phase*.692+t*1.178+sin(uv.x*18.)*.704);
 float closeWave=cos(phase*2.137-t*.844+cos(uv.x*17.+t*.07)*1.572);
 float tide=sin(2.35*t+uv.x*151.+uv.y*410.);
 vec2 flow=vec2(.00116*(primary+.452*closeWave),.00108*(.733*closeWave-.38*primary+.263*tide));
 vec2 source=uv+wet*shallow*flow;
 vec3 base=texture(sea,source).rgb;
 float accent=(.5+.5*primary)*(.5+.5*tide);
 float light=smoothstep(.345,.689,base.r)*wet*shallow;
 base+=vec3(.022,.021,.018)*light*accent;
 return base;
}
void main(){
 vec2 uv=crop.xy+q*crop.zw;
 vec2 angle=(uv-.5)/focal*vec2(1.,-1.);
 vec3 dir=forward+rightV*angle.x+upV*angle.y;
 vec2 coast=(uv-seaRect.xy)/seaRect.zw;
 vec3 c=water(coast);
 float strength=wire(dir,4.12,4.034,.049,.0136);
 strength=max(strength,wire(dir,4.12,4.948,.225,.0095));
 float lengthToWire=(4.12-eye.y)/max(.006,dir.y);
 vec3 along=eye+dir*lengthToWire;
 float x=along.x-post.x;
 float s=4.77;
 float tieDistance=abs(fract(x/s+.5)-.5)*s;
 float aa=max(.002,fwidth(x));
 float reach=smoothstep(4.006,4.06,along.z)*(1.-smoothstep(4.887-.117*(1.-cos(.13195*x)),4.963,along.z));
 float tie=reach*(1.-smoothstep(.001,aa*.98,tieDistance))*min(.66,.009/aa);
 c=mix(c,vec3(.114,.129,.138),max(strength,tie)*.86);
 vec2 normal=normalize(forward.xy);
 float depth=dot(post-eye.xy,normal)/max(.001,dot(dir.xy,normal));
 vec3 p=eye+depth*dir;
 vec2 pt=vec2(.5+dot((p.xy-post),rightV.xy)/3.10,(6.555-p.z)/9.60);
 if(all(lessThan(abs(pt-.5),vec2(.5)))){
   vec4 m=texture(mast,pt);
   c=m.rgb+(1.-m.a)*c;
 }
 float depthWall=(6.295-eye.y)/max(.006,dir.y);
 vec3 baseWall=eye+dir*depthWall;
 float h=(.99-(baseWall.z+1.14))/1.8;
 if(h>0.){
  vec2 alongWall=vec2(fract((baseWall.x+1.27)/16.),min(.989,h));
  vec4 salt=texture(kerb,alongWall);
  c=salt.rgb+(1.-salt.a)*c;
 }
 color=vec4(c,1.);
}`
export const carVertex=`#version 300 es
precision highp float;
layout(location=0) in vec3 objectPoint;
layout(location=1) in vec2 printUV;
uniform vec4 crop;
uniform vec3 eye,forward,rightV,upV;
uniform vec2 focal;
uniform float locationX;
out vec2 uv;
out vec3 p;
out vec3 ray;
void main(){
 p=objectPoint;uv=printUV;
 vec3 d=objectPoint+vec3(locationX,4.12,-1.14)-eye;
 ray=d;
 float z=dot(d,forward);
 vec2 local=(.5-crop.xy)*z+vec2(dot(d,rightV),-dot(d,upV))*focal;
 vec2 frame=2.*local/crop.zw-z;
 gl_Position=vec4(frame.x,-frame.y,z*1.0002-.045,z);
}`
export const carFragment=`#version 300 es
precision highp float;
in vec2 uv;
in vec3 p;
in vec3 ray;
uniform int layer;
uniform sampler2D carriage,sea;
uniform float exposure;
out vec4 color;
float saturate(float n){return clamp(n,0.,1.);}
float band(float v,float a,float b,float e){return smoothstep(a-e,a+e,v)*(1.-smoothstep(b-e,b+e,v));}
void main(){
 vec4 paint=texture(carriage,uv);
 // A 1/125 s travelling exposure, sampled along the train. Still photographs
 // use the same geometry with static detail; no global post-process blur.
 if(layer==1&&exposure>.00001){
  vec2 e=vec2(exposure,0.);
  paint=.572*paint+.214*(texture(carriage,uv-e)+texture(carriage,uv+e));
 }
 vec3 dir=normalize(ray);
 float angle=1.-clamp(abs(dir.y),0.,1.);
 float xi=clamp(.48-.648*dir.x,0.,1.);
 float vz=clamp(.528-.681*dir.z,0.,1.);
 vec3 tone=texture(sea,vec2(xi,vz)).rgb;
 if(layer==0){
   if(paint.a<.001)discard;
   paint.rgb*=vec3(1.081,1.038,.988);
 }else if(layer==1){
   float x=uv.x*20.48-20.23;
   float body=band(p.z,1.157,3.365,.016)*band(x,-19.91,-.62,.035);
   float window=band(p.z,1.69,2.995,.012)*band(x,-19.847,-2.211,.031);
   float through=(1.-paint.a)*window;
   float glass=through*(.221+.246*angle*angle);
   vec3 sheen=vec3(.042,.081,.092)+tone*vec3(.524,.746,.803);
   float edge=band(p.z,3.075,3.428,.095)+.54*band(p.z,1.222,1.562,.217);
   paint.rgb+=paint.a*edge*.103*tone;
   paint.rgb+=paint.a*body*vec3(.014,.017,.012)*(1.+.6*angle);
   paint.rgb+=sheen*glass;paint.a+=glass;
 }else{
   float cabin=band(abs(p.y),.432,1.356,.024)*band(p.z,2.04,3.04,.019);
   float mainDoor=band(abs(p.y),0.,.305,.013)*band(p.z,1.797,2.916,.013);
   float reflection=.169*cabin+.127*mainDoor;
   float slant=.63+.098*p.y-.18*(p.z-1.81);
   vec3 reflected=texture(sea,vec2(clamp(.413+.246*p.y,.0,1.),clamp(slant,0.,1.))).rgb;
   paint.rgb+=paint.a*reflected*reflection;
   paint.rgb+=paint.a*vec3(.018,.024,.028)*band(p.z,.89,1.164,.211);
 }
 if(paint.a<.002)discard;
 color=paint;
}`
export const finishFragment=`#version 300 es
precision highp float;
in vec2 q;
uniform vec4 crop,photo;
uniform vec2 offset,focal;
uniform sampler2D roomLight,roomShadow,roomGlow,glazing,mirror,wipe;
uniform vec2 crossing;
uniform vec3 lampA,lampB;
uniform float darkening,clockS,memory,hasWipe,wet;
out vec4 color;
float halo(vec3 light){
 if(light.z<=0.)return 0.;
 vec2 r=(q-light.xy)*vec2(1.,crop.w/crop.z*2102./2880.);
 float t=length(r)/max(.0001,light.z);
 return .591*exp(-t*t*112.)+.168*exp(-t*t*17.)+.054*exp(-t*t*2.9);
}
void main(){
 vec2 uv=crop.xy+q*crop.zw;
 vec4 lit=texture(roomLight,q),dim=texture(roomShadow,q);
 float under=darkening*(.81+.19*smoothstep(.056,.914,q.x));
 // A soft, oblique beam registers on actual polished wood; a quieter
 // fluctuation follows the pitch of the passing bays after the head goes by.
 float xx=crossing.x+.29-3.*q.x;
 float bay=.5+.5*sin(.953*xx+.096);
 float light=crossing.y*(.084+.371*exp(-.36*(xx+1.02)*(xx+1.02)));
 light+=.042*under*bay*bay;
 vec4 shell=mix(mix(lit,dim,under*(1.-.088*bay)),texture(roomGlow,q),light);
 shell.a=lit.a;
 if(shell.a>.9985){color=shell;return;}
 vec2 reflected=uv+offset*focal/3.33*vec2(1.,-1.);
 reflected.x=1.-reflected.x;
 vec3 glint=texture(glazing,reflected).rgb;
 vec3 ghost=texture(glazing,reflected+vec2(-.00321,.00126)).rgb;
 float fresnel=1.-smoothstep(.36,.84,uv.x);
 float reflective=.097+.021*fresnel+.082*darkening;
 float reveal=memory;
 if(hasWipe>.5)reveal=max(reveal,texture(wipe,q).a);
 vec2 old=(uv-photo.xy)/photo.zw;
 reveal*=smoothstep(0.,.009,min(old.x,1.-old.x));
 vec3 atagawa=texture(mirror,old).rgb*reveal;
 vec3 veil=(glint+.221*ghost)*reflective*(1.-.38*reveal);
 float coating=.017+.039*dot(glint,vec3(.31,.62,.07))+.132*wet;
 vec3 lens=vec3(.124,.151,.17)*coating+veil;
 float lamps=halo(lampA)+halo(lampB);
 lens+=vec3(.986,.621,.266)*lamps*(1.-reveal);
 vec3 coverage=atagawa*(1.-coating)+lens;
 float alpha=reveal+(1.-reveal)*coating;
 color=vec4(shell.rgb+coverage*(1.-shell.a),shell.a+alpha*(1.-shell.a));
}`
