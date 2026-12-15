// A small tracing, in the spirit of the folding maps left in the guest room.
// Original drawing from dimensions in Nara city’s 2009 material, pp.4–5.
// Its 18 m and 13° endpoints are the record. No geodata, map tiles, route,
// daily intermediate positions, or historical photogrammetry are implied.
import { clamp } from './optics.js'
const seq=(n,p)=>Array.from({length:n},(_,i)=>p(i)).join('')
const rect=(x,y,w,h)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'"/>'
const shell='<path d="M-12.5-12.25H12.5V7.76H7.5V5.22H-7.5V7.76H-12.5Z M-7.5 5.22V12.25H7.5V5.22"/>'+
 '<path d="M-7.5-12.25V5.22M7.5-12.25V5.22M-12.5-9.73H-7.5M-12.5-3H-7.5M7.5-5.6H12.5M7.5 0H12.5"/>'+
 '<path class="n-sub" d="M-13.32-13.05H13.32V8.62H7.5M-13.32-13.05V8.62H-7.5M-7.5 5.22H7.5M-7.5 7.42H7.5 M-7.24 9.21H7.16"/>'+
 '<path d="M-7.5 9H-10.6V11.3H-7.5 M-10.6 9.56H-7.5M-10.6 10.17H-7.5 M-10.6 10.78H-7.5"/>'+
 '<g class="n-columns">'+[-6.6,-2.5,2.5,6.6].map(x=>rect(x-.5,10.69,1,1)).join('')+
 seq(3,i=>[-7.5,7.5].map(x=>rect(x-.312,-9.66+i*5,.624,.624)).join(''))+
 [-1,1].map(sign=>rect(-.61+5.84*sign,4.94,1.22,.52)+rect(-.61+2.5*sign,4.94,1.22,.52)).join('')+'</g>'+
 '<path class="n-axis" d="M-9-9.4H9M-9-4.4H9M-9 .6H9 M-2.5-13.4V12.25 M2.5-13.4V12.25"/>'+
 '<g class="n-inset">'+seq(10,j=>rect(-7.39+j*1.52,-11.97,1.07,.156))+seq(7,j=>rect(-12.476,-10.56+2.6*j,.179,2.124))+
 seq(7,j=>rect(12.293,-10.56+2.6*j,.197,2.124))+'</g>'
const shift=18/Math.SQRT2,scale=5.93,origin=[110,177]
export const frameAt=p=>{
 const x=origin[0]+shift*p*scale,y=origin[1]-shift*p*scale
 return 'translate('+x+' '+y+') rotate('+(-77-13*p)+') scale('+scale+')'
}
const start=frameAt(0),finish=frameAt(1)
const line=(i,r,delta)=>[Math.cos(r)*i+delta[0],Math.sin(r)*i+delta[1]]
function arc(){
 const c=[110,177],t=k=>k*Math.PI/180
 const len=109
 let d=''
 for(let i=0;i<39;i++){
    const a=t(15+i*.71)
    d+='M'+line(len-(i%5?3:7),a,c).join(' ')+'L'+line(len,a,c).join(' ')+' '
 }
 return d
}
export function tracing(){
 return '<svg class="n-map" viewBox="0 0 334 286" role="img" aria-label="奈良站旧站舍的平面示意。原址用虚线，现址用实线。">'+
 '<defs><g id="hiki-plan">'+shell+'</g><pattern id="n-block" patternUnits="userSpaceOnUse" width="10" height="10"><path d="M10 0H0V10" stroke-width=".36"/></pattern></defs>'+
 '<rect x="14" y="3" width="305" height="268" fill="url(#n-block)" stroke="none" opacity=".33"/>'+
 '<path class="n-grids" d="M14 33H313M14 93H318M109 3V265M184 3V265 M14 177H316M17 264H284"/>'+
 '<g class="n-shadow" transform="'+start+'"><use href="#hiki-plan"/></g>'+
 '<g class="n-anchor" transform="'+finish+'"><use href="#hiki-plan"/></g>'+
 '<g class="n-move" transform="'+start+'"><use href="#hiki-plan"/></g>'+
 '<path class="n-route" d="M110 177 185.479 101.52m-5.8.68 5.8-.68-.29 6.5"/>'+
 '<path class="n-rule" d="M112 175H12M110 174V61 M188 101h118M185 99V10 M15 112v8m0-4h33M16 111h23 M13 36h22m-11-11v22M14 259H72M96 259h31M145 259h20"/>'+
 '<circle class="n-knot n-then" r="2.7" cx="110" cy="177"/><circle class="n-knot n-now" r="2.81" cx="185.48" cy="101.52"/>'+
 '<path class="n-angle" d="'+arc()+' M214 208a114 114 0 0 1 -12 23"/>'+
 '<g class="n-pen"><path d="M106 6v11m-5.5-5.5h11"/><circle r="4.4" cx="106" cy="6"/></g>'+
 '<g class="n-north"><path d="M298 36v42M293 56l5-20 5 20-5-4-5 4Z"/><text x="298" y="28" text-anchor="middle">N</text></g>'+
 '<g class="n-letters"><text x="13" y="85">原址</text><text x="278" y="94">今</text><text x="230" y="229">13°</text>'+
 '<text x="239" y="177" font-size="11">东　北</text><text x="235" y="201" font-size="19">18 m</text></g>'+
 '<g class="n-scale"><path d="M234 249v5h59.3v-5M263.65 249v5"/><text x="264" y="268" text-anchor="middle">10 m</text></g></svg>'
}
export function trace(root){
 const plan=root.querySelector('.n-move'),pen=root.querySelector('.n-pen')
 return p=>{
   p=clamp(p)
   plan.setAttribute('transform',frameAt(p))
   const x=origin[0]+shift*p*scale,y=origin[1]-shift*p*scale
   pen.setAttribute('transform','translate('+(x-106)+' '+(y-6)+')')
 }
}
