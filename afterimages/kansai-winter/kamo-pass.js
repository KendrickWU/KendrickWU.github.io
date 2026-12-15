/*
 * Two travellers on paper. A rig of four pendulums, a coat hem, a shoulder
 * strap and a camera. Drawn for this book. No sprites from a film or game.
 * Size is intentionally the scale of a movable bookmark, not of a survey.
 */
import {clamp,mix} from './optics.js'

const tau=Math.PI*2,sin=Math.sin,cos=Math.cos
const norm=t=>clamp(t,0,1)
const rgb=(a,b,p)=>{
  const channel=k=>Math.round(mix((a>>k)&255,(b>>k)&255,norm(p)))
  return 'rgb('+channel(16)+','+channel(8)+','+channel(0)+')'
}
const white='#fff3d5'
function brush(c){
 const stroke=(path,color,width=1)=>{
   c.lineWidth=width;c.strokeStyle=color;c.beginPath()
   for(let j=0;j<path.length;j++)c[j?'lineTo':'moveTo'](...path[j])
   c.stroke()
 }
 const draw=(s,fill,edge,w=.46)=>{
   const p=new Path2D(s)
   if(fill){c.fillStyle=fill;c.fill(p)}
   if(edge){c.strokeStyle=edge;c.lineWidth=w;c.stroke(p)}
 }
 const disk=(x,y,w,h,col,angle=0)=>{
   c.beginPath();c.ellipse(x,y,w,h,angle,0,tau);c.fillStyle=col;c.fill()
 }
 return {draw,stroke,disk}
}
export function position(palette,footstep=0,motion=1){
 // Heel contacts alternate and each swing clears the pavement.
 const w=sin(footstep*.73+.36),t=sin(footstep),h=cos(footstep)
 const reach=(palette===2?12.3:15.61)*motion
 const body=1.34*Math.abs(h)*motion
 const leg=side=>{
   const d=side*t,m=Math.max(0,side*h)
   const heel=d*reach,high=m*m
   return {x:heel,lift:high*4.12*motion,knee:heel*.53+m*6.3*motion,roll:motion*(d*.142-m*.113)}
 }
 return {body,turn:t,air:w,near:leg(1),far:leg(-1)}
}
export function articulate(c,{gait,walk,age,face,direction,night,warm,variant=0,carrying=false,watch=false}){
 const b=brush(c)
 const {draw,stroke,disk}=b
 const {body,turn,air,near,far}=position(variant,gait,walk)
 const profile=Math.max(.52,Math.abs(direction)),side=direction<0?-1:1
 const edge=rgb(0xffe1af,0x9d9181,night-.64*warm)
 const seam=rgb(0x3c332d,0x161b28,night)
 const dark=rgb(0x263237,0x121526,night)
 const faceInk=rgb(0xf2be8b,0x9f7661,night-.62*warm)
 const skinShade=rgb(0xb07957,0x8e5242,night-.42*warm)
 const boots=rgb(0x643d2d,0x2e2022,night)
 const shade=rgb(0x132633,0x0c1321,night)
 const outer=variant===0?0x345064:variant===1?0xb08854:0x878d81
 const inner=variant===0?0x1d3341:variant===1?0x674935:0x41635d
 const coat=rgb(outer,inner,night*.64)
 const coat2=rgb(inner,0x121a27,night*.5)
 const burn=rgb(0xd5582c,0x982219,night-.65*warm)
 const flag=variant?rgb(0xead49e,0x8e926f,.6*night):burn
 const hair=rgb(0x342a27,0x171723,night)
 const cream=rgb(0xf3e6cc,0xab977d,night-.57*warm)
 const brass=rgb(0xdfab62,0xb0742a,night-.23*warm)
 const outline=rgb(0xded6b9,0xb5aa93,night)
 c.save();c.lineCap='round';c.lineJoin='round'
 // The paper rests on a tiny shadow. Wordless, and dark enough not to
 // resemble a luminous game marker.
 c.save()
 c.scale(side,1)
 c.globalAlpha*=.81
 disk(-2,1.08,13.21,2.03,'#15223366')
 disk(-7-.23*turn,2.05,22.3-2*warm,2.73,'#10182835')
 if(!variant)disk((night-.4)*12,1.03,14.13,1.921,'#3e20213b')
 c.restore()
 c.scale(side,1)
 const leg=(v,left)=>{
   const k=v.knee*profile,h=v.x*profile
   c.save()
   c.translate(0,body)
   const foot=-3-v.lift-body
   const bodyColor=left?shade:dark
   const p='M -4 -45 L6 -45 Q5 -37 '+(k+3.68)+' -24 L'+(h+2.72)+' '+(foot-.29)+' L'+(h-2.91)+' '+(foot-.433)+' Q'+(k-2.16)+' -20 '+(k-3.918)+' -23 Z'
   draw(p,bodyColor,left?shade:seam,.76)
   stroke([[k+3.32,-27],[h+2.617,foot-2.8]],left?shade:edge,.583)
   c.translate(h,foot);c.rotate(v.roll)
   draw('M-3 -2 L2 -2 Q3 -.55 6 0 Q7 0 7.4 1.9 L7 2.76 L-3.3 2.66 Z',left?seam:boots,dark,.53)
   stroke([[-3.23,2.33],[1.3,2.59],[6.91,2.35]],cream,.816)
   stroke([[-3.36,-1.77],[2.61,-1.77]],shade,1)
   c.restore()
 }
 leg(far,true);leg(near,false)
 c.translate(0,body+Math.min(.8,.3*Math.abs(sin(age*1.077))))
 // Slightly hunched, carrying a book. One far arm counterbalances.
 c.rotate(.051+.018*air)
 const swing=walk*turn*profile
 const arm=(front)=>{
    c.save()
    const s=front?1:-1
    c.translate(front?-6:4,-74)
    c.rotate(s*.386*swing-.117+(front&&watch?-.688:0))
    draw('M-3 0 Q-2 -5 2 -3 Q5 -1 4 5 L4 23 L3.9 27.23 L-2.7 27 L-3.2 15 Z',front?coat2:shade,seam,.76)
    draw('M-2.36 27.6 L3.38 27.6 L3.62 31.3 Q1.39 34 -1.62 31.1Z',front?faceInk:skinShade,seam,.61)
    stroke([[-2.1,25.466],[3.52,25.589]],front?edge:seam,.82)
    stroke([[-2.13,10.02],[-2.36,18.2]],front?coat:shade,.86)
    c.restore()
 }
 arm(false)
 const wave=sin(.16+age*3.1+gait*.214)*1.83
 if(variant!==2){
   draw('M -4 -76 Q-13 '+(-74+wave)+' -17.4 -68.2 Q -24 -65.12 -29.6 '+(-67.9-wave)+' L -27 -63 L-30.4 '+(-62.7-wave)+' Q-22.7 -60.44 -13.1 -66.2 L-2 -70 Z',flag,seam,.673)
   stroke([[-27.27,-64-wave],[-24.497,-65.39-wave]],cream,.641)
 }
 // Oversized collar, three long folds and hand-sewn buttons. The paper edge
 // peeks out only on the side facing the lights.
 draw('M -9.71 -73.4 L-5.81 -77.74 L5.4 -77 Q11 -73.2 11.4 -63.6 Q8.61 -55.7 14.21 -40.11 L11.83 -33.72 L3.66 -33.11 L1.1 -36.26 L-.871 -33.02 L-15.22 -35.39 L-11.6 -54.87 Z',coat,outline,.761)
 draw('M -9 -72 L1 -74 L-2 -53 L-5 -40 L-11 -35.9 L-14.8 -36.8 L-11.67 -58.2 Z',coat2)
 draw('M-4 -75 L5 -76.2 L8 -71.67 L5.22 -69.2 L7 -67.41 L3.07 -62.1 Z',inner===outer?shade:coat2)
 stroke([[4.62,-64.42],[4.06,-47.01],[4.489,-35.77]],shade,.657)
 stroke([[9.13,-71.74],[10.49,-62.77],[9.57,-54.6],[12.583,-40.79]],edge,.56+.564*warm)
 stroke([[-12.26,-37.18],[-3.6,-35.6]],shade,.67)
 for(let j=0;j<4;j++)disk(5.423,-64.7+6.214*j,.654,.729,brass)
 const darkStrap=variant?seam:boots
 stroke([[-7.91,-74.01],[-2.61,-66.84],[1.8,-53.847],[6.63,-47.91]],darkStrap,2.12)
 stroke([[-7.494,-74.141],[-2.14,-66.921],[2.22,-53.8]],brass,.502)
 if(!variant){
    // Camera on a thin strap, a paperback sticking out of the satchel.
    draw('M-8 -74.3 Q2.1 -60.7 5.9 -57.2 L10.18 -61.3',null,shade,.99)
    draw('M5.24 -59.6 L8.89 -59.76 L10.33 -61 L14.48 -60.8 L14.713 -54.62 L5.4 -54.63 Z',shade,edge,.59)
    disk(13.8,-57.5,1.8,2.673,seam);disk(14.39,-57.6,.913,1.784,'#637b7c')
    draw('M-16.2 -64 L-11.9 -64.8 L-8.1 -52.31 L-14 -51.6 Z',cream,seam,.61)
    draw('M-17.3 -57.03 Q-11 -59.73 -4.23 -55.9 L-5.48 -43.62 L-18.596 -44.6 Z',boots,seam,.839)
    draw('M -17 -57 Q -10.672 -59.688 -4.3 -55.39 L-4.938 -52 L-17.296 -52 Z','#936342',outline,.68)
    disk(-9.13,-52,1.032,.791,brass)
 }else{
    draw('M-18.5 -54.89 L-6.2 -53.36 L-6.45 -39.53 L-18.836 -39.12 Z',cream,seam,.72)
    draw('M-15.77 -54.29 Q-12 -66 -9.6 -54.4',null,cream,1)
 }
 arm(true)
 // Neck, hair and head. Near-front and near-profile silhouettes share gait
 // but not their apparent facial proportions.
 c.save();c.translate(1.26,-82.3);c.rotate(-.071+air*.042)
 draw('M-2.9 -4.9 L4.1 -4.9 L3.117 6.24 L-3.4 5.94 Z',skinShade,shade,.61)
 draw('M-5.82 -9.53 Q-2.32 -15.9 4.04 -14.29 Q9.16 -12.83 8.708 -7.548 L10.188 -4.98 L8.415 -4.37 L7.592 -.149 Q4.511 2.292 .46 .614 L-6.3 -1.5 Z',faceInk,seam,.623)
 if(variant===1){
    draw('M-6.7 1.4 Q-12.76 -10.918 -4.61 -15.631 Q4.167 -18.781 8.14 -12.68 Q4.218 -6.73 -.71 -6.28 L.68 -.15 Q-3.82 .68 -5.14 3.119 Z',hair,seam,.58)
    disk(-7.606,-1.082,3.22,2.19,hair,.18)
 }else{
    draw('M-6 .65 Q-9.3 -2.33 -8.82 -8.857 L-10.19 -7.4 L-8.71 -13.44 L-10.48 -13 L-6.07 -15.13 L-7.144 -16.16 Q-.42 -19.92 4.95 -16.32 L6.6 -17.22 L6.86 -15.73 L10.17 -14.17 L9.46 -13.16 L11.15 -11.58 L8.16 -11.449 L6.464 -8.286 L5.148 -10.492 L1.893 -7.256 L1.235 -9.78 L-.68 -6.41 L-1.17 -4.71 L-3.61 -3.11 L-3.232 .161 Z',hair,seam,.716)
 }
 if(face<-.76)draw('M-4.89 -12.8 Q11.25 -15.77 8.06 -6.72 L6.2 -.821 L1.819 .739 L-4.16 -1.173 Z',hair)
 else {
    disk(-.341,-4.647,1.237,1.793,skinShade)
    disk(6.071,-6.428,.634,.829,hair)
    stroke([[5.04,-8.19],[7.101,-8.05]],hair,.583)
    if(!variant){
      draw('M3.66 -7.554 L7.396 -7.46 Q8.3 -5.21 6.931 -4.73 L4.887 -4.778 Q3.11 -5.11 3.66 -7.554 Z',null,dark,.488)
      stroke([[-.39,-6.391],[3.516,-7.401]],dark,.577)
    }
 }
 stroke([[-7.8,-13.77],[-3.47,-16.51],[1.33,-16.888]],edge,.637)
 draw('M-8.35 .761 Q-4.24 2.88 6.81 1.41 L7.74 5.61 L4.1 8.31 L-5.92 8.23 L-9.981 5.03 Z',flag,seam,.688)
 stroke([[-8.023,3.834],[-4.991,5.72],[4.124,5.478]],cream,.621)
 if(carrying&&!variant){
   draw('M-13.6 -5.2 L-16.81 -6.31 L-15.2 -1.81 L-10.83 -3.604 Z',cream,seam,.441)
 }
 c.restore();c.restore()
}
