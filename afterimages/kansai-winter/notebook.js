// Stationery. The handwriting belongs on a slightly convex sheet, not on a
// flat HUD. Eleven sampled sections are the same vertices that held the lines
// in Cycles. Interpolate homogeneous coordinates before applying the crop.
const clamp=(v,lo=0,hi=1)=>Math.max(lo,Math.min(v,hi))
const seq=typeof Intl.Segmenter==='function'?new Intl.Segmenter('zh',{granularity:'grapheme'}):null
export const words=value=>{
 const body=(''+value).replace(/[\x00-\x08\x0b-\x1f\x7f\u200b\u202a-\u202e\u2066-\u2069]/g,'').replace(/\r\n?/gu,'\n').replace(/[^\S\n]+/gu,' ').replace(/ *\n[ \n]*/gu,'\n').trim()
 return seq?Array.from(seq.segment(body),seg=>seg.segment):Array.from(body)
}
export const plain=value=>words(value).slice(0,44).join('')
export const lerp=(a,b,t)=>a+(b-a)*t
export function pointOnPage(geo,crop,step,w,h){
 const {points,baseline=0,fx}=geo,shift=step*baseline*fx
 const at=(j,i)=>points['page'+j+'.'+i]
 function loc(x,y){
   const t=clamp(x)*10,i=Math.min(9,Math.floor(t)),f=t-i
   const a=at(0,i),b=at(0,i+1),c=at(1,i),d=at(1,i+1)
   const sum=(k,z)=>lerp(lerp(a[k]*a[z],b[k]*b[z],f),lerp(c[k]*c[z],d[k]*d[z],f),y)
   const depth=lerp(lerp(a[2],b[2],f),lerp(c[2],d[2],f),y)
   return [w*((sum(0,2)-shift)/depth-crop[0])/crop[2],h*(sum(1,2)/depth-crop[1])/crop[3]]
 }
 return loc
}
// Gentle kinsoku for a small page. User-entered returns may move a line
// early, but reserve enough unused lines for every remaining grapheme.
// Hanging end punctuation is set into the outer margin, never lost.
const trailing=/^[!?,.:;，、。！？：；》〉」』）〕】”’…%]$/u
const opening=/^[（(〔【《〈「『“‘]$/u
const latin=/^[A-Za-z\d.,: ;!%\-\[\]()?]$/u
const step=g=>latin.test(g)?.56:1
export function arrange(sentence){
 const list=words(sentence).slice(0,44),runs=[]
 let col=0,line=0
 function next(){if(line<5){line++;col=0}}
 for(let j=0;j<list.length;j++){
   const ch=list[j]
   if(ch==='\n'){
      if(col>0&&line+1+Math.ceil((list.length-j-1)/10)<=6)next()
      continue
   }
   if(ch===' '&&(!col||col>10.55))continue
   const half=latin.test(ch),amount=step(ch)
   const hang=trailing.test(ch)&&col<=11.08&&col+amount<=12.02
   if(!hang&&(col+amount>11.06||opening.test(ch)&&col+amount+1>11.06))next()
   if(col+amount>12)throw Error('Insufficient page margin')
   runs.push({index:j,ch,col,line,half})
   col+=amount
 }
 return runs
}
export function write(c,geo,crop,step,w,h,sentence){
 if(!sentence||!geo?.points?.['page0.0'])return
 const place=pointOnPage(geo,crop,step,w,h)
 c.save();c.globalCompositeOperation='multiply'
 c.fillStyle='#263438';c.globalAlpha=.89
 c.font='76px "Kaiti SC","STKaiti","KaiTi","Winter Han","Noto Serif CJK SC",serif'
 c.textAlign='left';c.textBaseline='alphabetic'
 for(const {index:i,ch,col,line,half} of arrange(sentence)){
   const x=.097+.0732*col+.0019*Math.sin(5.01*i+.19)
   const y=(450+222*line)/2004+.00215*Math.cos(4.73*i)
   const [a,b]=place(x,y),[d,e]=place(x+.0748,y),[p,q]=place(x,y+.0509)
   c.setTransform((d-a)/92,(e-b)/92,(p-a)/92,(q-b)/92,a,b)
   c.rotate(.013*Math.sin(i*2.31))
   c.globalAlpha=.917-.043*Math.cos(2.163*i)
   c.fillText(ch,0,0,half?52:87)
 }
 c.restore()
}
// A few advected filaments of condensation, projected at the centre of the
// cup's mouth. No timer, no particles or loops when the reader has paused.
export function steam(c,geo,crop,step,w,h,time,light=0){
 const p=geo?.points?.steam
 if(!p)return
 const x=(p[0]-step*(geo.baseline||0)*geo.fx/p[2]-crop[0])/crop[2]*w
 const y=(p[1]-crop[1])/crop[3]*h
 const sc=geo.fx/p[2]*w/crop[2]
 if(x<-.15*sc||x>w+.15*sc||y<0||y>h+.2*sc)return
 c.save();c.globalCompositeOperation='screen'
 const sin=Math.sin,cos=Math.cos
 for(let k=0;k<5;k++){
  const duration=1.07+.074*k
  for(let i=0;i<25;i++){
    const s=(i+.5)/25
    const t=time*.93-s*2.12*duration
    const drift=.008*sin(.78*t+.975*k)+.012*sin(3.1*t+.61*k)*(.21+.72*s)+.022*s*s*cos(t*.77)
    const cx=x+(drift-.007*s+.014*cos(.87*k))*sc
    const cy=y-(.013+.119*s+.012*s*cos(t+.81*k))*sc
    const r=sc*(.0056+.0131*s+.0017*sin(4.04*s+t+.84*k))
    if(r<.5)continue
    const shape=c.createRadialGradient(cx,cy,0,cx,cy,r)
    shape.addColorStop(0,'rgba(241,232,210,1)');shape.addColorStop(.55,'rgba(208,223,237,.45)');shape.addColorStop(1,'rgba(193,206,220,0)')
    c.fillStyle=shape
    c.globalAlpha=.021*(1-.27*light)*Math.sin(Math.PI*Math.sqrt(s))*(.79+.19*cos(3.27*t+1.4*k))
    c.fillRect(cx-r,cy-r,2*r,2*r)
  }
 }
 c.restore()
}
