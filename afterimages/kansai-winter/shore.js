// The other side of the carriage. Small camera motions stay inside the
// fully lit sensor. No fabricated out-of-frame edges, no prerecorded film.
import {clamp,mix,smooth,railTime,headSurface,dot} from './optics.js'
export const stationFiles={sea:0,train:10,trailer:11,saloon:12,rearsaloon:13,cab:14,tail:16,platform:18,'platform-z':19,side:20,'side-z':21,hidden:22,'hidden-z':23}
export function setStereo(main,side,hidden){
 if(hidden)main.hiddenRatio=hidden.fy/main.fy
 const d=main.eye.map((x,i)=>x-side.eye[i])
 const along=dot(d,main.right)
 if(!(Math.abs(along-.414)<.0005&&Math.abs(dot(d,main.up))<.0005&&Math.abs(dot(d,main.fwd))<.0005&&Math.abs(main.fx-side.fx)<1e-5))
   throw new Error('Mismatched lens pair')
 main.baseline=along;main.shiftRatio=side.fy/main.fy
 return main
}
export function movingEye(geo,n){
 const a=clamp(n||0)*(geo.baseline||0)
 return geo.eye.map((x,i)=>x-a*geo.right[i])
}
export const secondarySize=512
export function cameraCrop(w,h,o={}){
 if(o.contact)return [0,0,1,1]
 const a=w/h,b=1.542
 const phone=1-smooth(.55,1.16,a)
 const focus=clamp(o.focus||0)
 const zoom=mix(1,2.407-.927*phone,focus)*clamp(o.zoom||1,.98,1.86)
 const dw=(1-.039*(1-phone))*.998*Math.min(1,a/b)/zoom
 const dh=dw*b/a
 const slide=clamp(o.step||0)
 const x=mix(.497,.493,phone)+slide*.021
 const midX=mix(x,.2447+slide*.077,focus)+(o.pan||0)
 const midY=mix(.473,.234+phone*.124,focus)+(o.lift||0)
 return [clamp(midX-dw*.5,.001,.999-dw),clamp(midY-dh*.5,.001,.999-dh),dw,dh]
}
export function through(m,crop,p,falloff){
 const a=p.map((n,i)=>n-m.eye[i]),z=dot(a,m.fwd)
 if(z<.1)return [-1,-1,0,0]
 return [(.5+m.fx*dot(a,m.right)/z-crop[0])/crop[2],
  (.5-m.fy*dot(a,m.up)/z-crop[1])/crop[3],falloff*m.fx/(crop[2]*z),1/z]
}
// Match the carriage section selected in an earlier image. This is a second
// fictional shot down the line, not two simultaneous documentary photographs.
export function matchingPoint(second){
 return Number.isFinite(second)?railTime(second).front-5.74:-9.142
}
export function stationBank(bank){
 bank.train(true)
 bank.turn=bank.take(secondarySize*secondarySize*8)
 bank.reserve(false)
 return bank
}
export function renderStation(bank,geo,state,w,h){
 const area=cameraCrop(w,h,state),front=state.front
 const slide=geo.baseline?clamp(state.step||0):0
 const view=slide?{...geo,eye:movingEye(geo,slide)}:geo
 const headlight=y=>{
   const z=1.477,v=(view.eye[0]-front)/(geo.track+y-view.eye[1])
   const power=y<0?smooth(-.01,.111,v):smooth(.50,1.18,v)
   return through(view,area,[front+headSurface(y,z)+.05,geo.track+y,z],power*.39)
 }
 const light=through(view,area,[-9.14,.738,4.124],.494)
 const resized=bank.resize(w,h)
 bank.params.set([...area,...geo.eye,...geo.right,...geo.up,...geo.fwd,geo.fx,geo.fy,0,0,
    geo.track,front,state.time||0,state.light||0,...geo.mirror,...geo.pole,geo.radius,geo.aperture,+!!state.moving,slide,geo.baseline||0,geo.shiftRatio||1,
    ...headlight(-.838),...headlight(.838),...light,geo.hiddenRatio||1])
 const lock=[w,h,...area,slide,!!state.moving&&slide>0].join(':')
 bank.x.quartz_station(lock===bank.last&&!resized?1:0,bank.turn,secondarySize)
 bank.last=lock
 return {area,pixels:bank.rgba,resized}
}
