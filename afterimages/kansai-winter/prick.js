// The perforation is indexed into the print, not the viewport or a star atlas.
// It follows the photograph to the book, even when screen aspect changes.
import {points,screen,plateMark} from './needles.js'
export const pinTag='pinhole:'+plateMark.slice(0,9)
export const [plateW,plateH]=screen
export const cap=(n,lo=0,hi=1)=>Math.min(hi,Math.max(lo,n))
export function spot(id){
 if(!Number.isInteger(id)||id<0||id>=points.length)return null
 const [x,y,peak]=points[id]
 return {x,y,u:x/plateW,v:y/plateH,peak,id}
}
export function marked(journey,storage){
 const s=Object.prototype.hasOwnProperty.call(journey,'pinID')?journey.pinID:storage(pinTag)
 return /^(?:0|[1-9][0-9]{0,3})$/.test(String(s))?spot(+s):null
}
export function punch(journey,storage,index){
 const mark=spot(index)
 journey.pinID=mark?.id??null
 return storage(pinTag,mark?String(mark.id):null)
}
export function closest(u,v){
 let score=Infinity,id=null
 if(![u,v].every(Number.isFinite))return null
 const x=cap(u)*plateW,y=cap(v)*plateH
 // Equivalent at a hit. A slightly brighter point has a larger target.
 points.forEach(([i,j,c],k)=>{
  const d=((x-i)**2+(y-j)**2)/(1+.37*c/255)
  if(d<score){score=d;id=k}
 })
 return spot(id)
}
export function nextPoint(at,direction){
 if(!at)return closest(.475,.461)
 const [x,y]=({up:[0,-1],down:[0,1],right:[1,0],left:[-1,0]})[direction]||[0,0]
 if(!x&&!y)return at
 let score=Infinity,id=null
 points.forEach(([i,j],k)=>{
   const dx=i-at.x,dy=j-at.y,l=dx*x+dy*y,c=Math.abs(dx*y-dy*x)
   if(l>0&&l*9>=c){
     const d=l+2.6*c+c*c/l
     if(d<score){score=d;id=k}
   }
 })
 // At the edge wrap to the next point on the opposite edge of the print.
 if(id===null)id=closest(x===0?at.u:x<0?1:0,y===0?at.v:y<0?1:0).id
 return spot(id)
}
export function position(mark){
 const {u,v}=mark
 return '--pin-x:'+(100*u).toFixed(5)+'%;--pin-y:'+(100*v).toFixed(5)+'%'
}
