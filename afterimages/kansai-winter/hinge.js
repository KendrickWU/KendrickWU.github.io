/* Cylindrical page transport, in units of one leaf. The pivot is the sewn
   joint. The camera came from Cycles, and is not a browser field of view. */
import {xy,register,bound} from './written-snow.js'
export const depth=0.198/0.1496,outer=0.204/0.1496
export const bleed=Object.freeze({side:.189,head:.567,foot:.163})
const mix=(a,b,t)=>a+(b-a)*t
export function ease(lo,hi,t){const r=bound((t-lo)/(hi-lo));return r*r*(3-2*r)}
export function projection(eye,x,y,z){
 const a=eye[2]/(eye[2]-z)
 return [eye[0]+(x-eye[0])*a,eye[1]+(y-eye[1])*a]
}
export function arc(t,eye,n=86,board=false){
 const phase=Math.PI*bound(t)
 const facing=board?1-ease(.49,.64,t):0
 const half=mix(depth,outer,facing)*.5
 const width=mix(1,.153/.1496,facing)
 // θ = a + bu. Integrating cos θ and sin θ preserves the length
 // of each material line on the curling page, without scaling text.
 const curvature=(board?.047:1.08)*Math.sin(phase)
 const initial=phase-curvature*.53
 const baseZ=facing*(.022166-.01875)/.1496
 const shell=[]
 for(let j=0;j<=n;j++){
    const u=j/n,a=initial+curvature*u
    const x=width*(curvature>1e-6?(Math.sin(a)-Math.sin(initial))/curvature:u*Math.cos(initial))
    const z=baseZ+width*(curvature>1e-6?(Math.cos(initial)-Math.cos(a))/curvature:u*Math.sin(initial))
    const [sx,top]=projection(eye,x,-half,z)
    const [,bottom]=projection(eye,x,half,z)
    shell.push({u,x,z,a,sx,top,bottom})
 }
 return shell
}
export function pane(leaf){
 const ox=Math.round((bleed.side+1)*leaf),oy=Math.round(leaf*bleed.head)
 return {ox,oy,leaf,height:Math.round(leaf*depth),cw:ox*2,ch:oy+Math.round(leaf*(depth+bleed.foot))}
}
export function cssSheet(ledger,W,H,layout){
 const {ox,oy,leaf,height}=layout
 const m=register({p:ledger.spread},W,H,[leaf*2,height])
 return m?'matrix3d('+m.join(',')+') translate('+(leaf-ox)+'px,'+(-oy)+'px)':'none'
}
export function pinpoint(ledger,mark,W,H){
 const m=register({p:ledger.cover},W,H,[1,1])
 return xy(m,mark.u,mark.v)
}
export function stacking(shots){
 return shots.map((item,index)=>({item,index})).sort((a,b)=>Number(!!b.item.chosen)-Number(!!a.item.chosen)||a.index-b.index).map(v=>v.item)
}
export const demoImages=[
 {caption:'特意带了本书',file:'local.webp',page:'window',credit:'纪伊海岸 · 三维预写',note:'后来一路都在看海。'},
 {caption:'散场，回热川',file:'lamp.jpg',page:'stars',credit:'吴洪帆 · 热川实拍',note:'明明刚才还是两朵花火。'},
 {caption:'钟底下见',file:'nara-night-2.webp',page:'nara',credit:'奈良旧站舍 · 三维预写',note:'最早走到的那一个，有时是车站。'}
]
export function pagesOf(items,skip,mark){
 const pages=stacking(items)
 if(!pages.length&&!skip&&!mark)return demoImages.map(v=>({...v,demo:true}))
 if(!pages.length&&mark)pages.push({sky:true,caption:'老家那把躺椅',credit:'吴洪帆 · 热川实拍',file:'stars.jpg',page:'stars'})
 if(skip)pages.push({empty:true,page:'snow',caption:'没有拍的那张',credit:'旭川 · 留白'})
 return pages
}
