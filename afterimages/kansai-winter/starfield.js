import {cap,plateW,plateH} from './prick.js'
// Paired lights in the two real frames. Conventional photograph coordinates.
// The left and right centres were measured on the supplied plates, in pixels.
export const route=[
 ['izu.jpg','去程','热川','去热海的车','铁轨边，两辆蓝色的伊豆列车'],
 ['fireworks.jpg','花火','热海','热海的花火','岸上的人和夜空中两朵金色花火'],
 ['lamp.jpg','灯笼','热川','散场，回热川','乡下夜路上一对橙红灯笼'],
 ['stars.jpg','银河','热川','老家那把躺椅','热川上空隐约可见的银河']
]
export const axis=[
 [[529.669,1019.465],[897.664,1059.190]],
 [[542.231,663.615],[803.991,683.244]]
]
const s=t=>t*t*(3-2*t)
const smooth=(a,b,t)=>s(cap((t-a)/(b-a)))
function pose(pair,t){
 const [[x1,y1],[x2,y2]]=axis[pair]
 const width=x2-x1,height=y2-y1
 // A 45.3% image-width chord. Match midpoint, distance and tilt at the cut.
 const size=Math.hypot(width,height),m=.453*plateW/size
 const scale=1+(m-1)*t
 const a=(.076-Math.atan2(height,width))*t
 const cos=scale*Math.cos(a),sin=scale*Math.sin(a)
 const dx=(x1+x2)*.5,dy=(y1+y2)*.5
 const tx=dx+t*(.527*plateW-dx),ty=dy+t*(.524*plateH-dy)
 return [cos,sin,-sin,cos,tx-cos*dx+sin*dy,ty-sin*dx-cos*dy]
}
export function match(t){
 const f=pose(0,smooth(0,.401,t)),l=pose(1,1-smooth(.599,1,t))
 return {f,l,mix:smooth(.403,.597,t)}
}
export function cssMatrix(m,w){
 return 'matrix('+m.slice(0,4).join(',')+','+m[4]*w/plateW+','+m[5]*w/plateW+')'
}
export function aperture(t){
 // The first look suppresses the toe. End exactly at the original positive.
 const gaze=cap(t)
 const e=.076+.924*s(gaze**.891)
 return {exposure:e,contrast:1+.314*(1-gaze)**2,light:e**.437}
}
export function underGlass(active,mark){
 if(active!==3||!mark)return [0,0,plateW,plateH]
 const w=810,h=1080
 return [Math.round(cap(mark.x-.56*w,0,plateW-w)),Math.round(cap(mark.y-.423*h,0,plateH-h)),w,h]
}
