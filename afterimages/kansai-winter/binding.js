// A local print table. The only pixels rectified here are the blank Cycles
// paper and cloth, never a reader's photograph or an invented user note.
import {asset,picture,two,pageFor} from './catalog.js'
import {register} from './written-snow.js'
import {depth} from './hinge.js'
const han='"Winter Han", "Songti SC", "Noto Serif CJK SC", "SimSun", serif'
const lettra='"Letter", Georgia, serif'
const page=(w,h)=>{
 const c=document.createElement('canvas')
 c.width=w;c.height=h
 return c
}
const inks=['#222d31','#815337','#605a4e','#a7997e']
function line(q,x,y,x2,y2,s,c){
 q.strokeStyle=c;q.lineWidth=s;q.beginPath();q.moveTo(x,y);q.lineTo(x2,y2);q.stroke()
}
function title(q,t,x,y,max,sz=38,style=0,align='left',it=false){
 q.fillStyle=inks[style]||style
 q.font=(it?'italic ':'')+sz+'px '+(it?lettra:han)
 q.textAlign=align;q.textBaseline='alphabetic'
 q.fillText(String(t),x,y,max)
}
function block(q,txt,x,y,max,sz,lead,rows,c='#273748'){
 if(!txt)return
 q.font=sz+'px '+han
 const wrap=[]
 let line=''
 for(const ch of String(txt).replace(/\r/g,'').replace(/\n{3,}/g,'\n\n')){
    if(ch==='\n'){wrap.push(line);line='';continue}
    if(line&&q.measureText(line+ch).width>max){wrap.push(line);line=ch}
    else line+=ch
 }
 if(line)wrap.push(line)
 if(rows&&wrap.length>rows)wrap[rows-1]=wrap[rows-1].replace(/.$/u,'')+'…'
 wrap.slice(0,rows||wrap.length).forEach((s,j)=>title(q,s,x,y+j*lead,max,sz,c))
}
export function flatten(src,corners,w,h){
 const tmp=page(src.naturalWidth,src.naturalHeight)
 const g=tmp.getContext('2d',{alpha:false,willReadFrequently:true})
 const width=tmp.width,height=tmp.height
 g.drawImage(src,0,0)
 const pix=g.getImageData(0,0,width,height).data
 const m=register({p:corners},width,height,[w,h])
 if(!m)throw Error('Camera is not registered')
 const out=page(w,h)
 const q=out.getContext('2d',{alpha:false})
 const p=q.createImageData(w,h)
 for(let j=0;j<h;j++){
    const py=j+.5
    const v0=m[4]*py+m[12],v1=m[5]*py+m[13],v2=m[7]*py+1
    for(let i=0;i<w;i++){
       const px=i+.5,f=1/(m[3]*px+v2),x=(m[0]*px+v0)*f-.5,y=(m[1]*px+v1)*f-.5
       const a=x|0,b=y|0,dx=x-a,dy=y-b
       const k=4*(b*width+a),l=k+4*width,t=(j*w+i)*4
       for(let c=0;c<3;c++)p.data[t+c]=Math.round((pix[k+c]*(1-dx)+pix[k+4+c]*dx)*(1-dy)+(pix[l+c]*(1-dx)+pix[l+4+c]*dx)*dy)
       p.data[t+3]=255
    }
 }
 q.putImageData(p,0,0)
 tmp.width=tmp.height=0
 return out
}
export function poke(q,mark,w,h){
 if(!mark)return
 const x=w*mark.u,y=h*mark.v,z=.0178*w
 const a=q.createRadialGradient(x,y,0,x,y,z)
 a.addColorStop(0,'#fff9e8');a.addColorStop(.181,'#ffe6ae');a.addColorStop(.38,'#facc8c56');a.addColorStop(1,'#ecb55700')
 q.fillStyle=a
 q.fillRect(x-z,y-z,2*z,2*z)
 q.beginPath();q.arc(x,y,z*.23,0,Math.PI*2);q.lineWidth=Math.max(.86,w*.0011);q.strokeStyle='#ddb875';q.stroke()
}
function jacket(cover,mark){
 if(!mark)return cover
 const q=cover.getContext('2d')
 poke(q,mark,cover.width,cover.height)
 return cover
}
function linesOf(rec){
 const note=(rec.note||'').trim()
 if(note)return note
 if(rec.sky)return '这本书的针孔，开在这张底片上。'
 if(rec.empty)return '那天，雪从穹顶里落了进来。'
 return ''
}
function print(q,bg,img,x,y,w,h){
  q.save()
  q.shadowColor='rgba(27,20,14,.17)';q.shadowBlur=2.6;q.shadowOffsetX=.6;q.shadowOffsetY=.89
  q.fillStyle='#f0eee7';q.fillRect(x-4,y-4,w+8,h+8)
  q.shadowColor='transparent'
  q.imageSmoothingQuality='high'
  q.drawImage(img,x,y,w,h)
  q.globalAlpha=.16;q.globalCompositeOperation='multiply'
  q.drawImage(bg,x/2000*bg.width,y/(1000*depth)*bg.height,w/2000*bg.width,h/(1000*depth)*bg.height,x,y,w,h)
  q.restore()
}
export function sheet(bg,img,rec,n,mark){
 const w=bg.width/2,h=bg.height,k=w/1000,bh=h/k
 const c=page(bg.width,h),q=c.getContext('2d',{alpha:false})
 q.drawImage(bg,0,0);q.scale(k,k)
 const meta=pageFor(rec.page)
 const head=rec.demo?'样张':rec.empty?'留白':rec.sky?'针孔':'No. '+two(rec.num??n)
 const footer=rec.demo?meta.name+'　/　样张':rec.empty?'北海道 · 冬日回想':rec.sky?'伊豆热川 · 七月旧影':meta.place+'　/　'+meta.season
 const note=linesOf(rec)
 const landscape=img&&img.naturalWidth/img.naturalHeight>=1.145
 const a=103,b=1903
 if(rec.empty){
   title(q,'旭　川',a,147,500,31,2)
   title(q,'没有拍的那张',a,562,765,72,0)
   line(q,a,642,196,642,2,inks[3])
   block(q,note,a,775,790,41,69,4)
   title(q,'据吴洪帆的北海道摄影随笔',a,bh-132,775,27,2)
 }else if(landscape){
   const sc=Math.min(1796/img.naturalWidth,850/img.naturalHeight)
   const pw=sc*img.naturalWidth,ph=sc*img.naturalHeight
   print(q,bg,img,(2000-pw)*.5,95+(855-ph)*.5,pw,ph)
   title(q,rec.caption,a,1071,744,55,0)
   title(q,footer,a,1153,730,29,1)
   block(q,note,1092,1039,813,33,48,4)
   if(!note)title(q,head,b,1071,665,44,1,'right',!rec.demo)
 }else if(img){
   const sc=Math.min(844/img.naturalWidth,1100/img.naturalHeight)
   const pw=sc*img.naturalWidth,ph=sc*img.naturalHeight
   const x=1498-pw*.5,y=bh*.478-ph*.5
   print(q,bg,img,x,y,pw,ph)
   if(rec.sky&&mark){
     const a=x+pw*mark.u,b=y+ph*mark.v
     q.beginPath();q.arc(a,b,19,0,2*Math.PI);q.lineWidth=1.25;q.strokeStyle='#f4d298';q.stroke()
   }
   title(q,footer,a,158,765,28,1)
   title(q,rec.caption,a,548,782,69,0)
   line(q,a,629,205,629,1.6,inks[3])
   block(q,note,a,730,787,41,65,6)
   if(rec.demo||rec.sky)title(q,head,a,bh-171,744,31,2)
   else title(q,head,a,bh-171,744,51,2,'left',true)
 }
 if(!rec.empty){
    title(q,rec.credit,a,bh-77,1294,24,2)
    title(q,two(n),b,bh-77,144,47,2,'right',true)
 }
 // Faint printed crease, also on the joined wide images.
 const seam=q.createLinearGradient(954,0,1046,0)
 for(const [s,color] of [[0,'#1d161000'],[.31,'#1d161007'],[.48,'#180f0629'],[.512,'#180f063b'],[.54,'#ffefe706'],[.67,'#feeab20d'],[1,'#fefdf900']])seam.addColorStop(s,color)
 q.fillStyle=seam;q.fillRect(954,0,92,bh)
 return c
}
export function makePress(ledger,wide,closed,items,mark,layout,signal){
 const {leaf,height}=layout
 const cloth=jacket(flatten(closed,ledger.cover,leaf,height),mark)
 const paper=flatten(wide,ledger.spread,2*leaf,height)
 const cache=new Map()
 let done=false
 async function fetchSheet(n){
   const item=items[n-1]
   const img=item.empty?null:await picture(item.uri||asset(item.file),'high',signal)
   if(signal.aborted||done)throw new DOMException('Book closed','AbortError')
   const result=sheet(paper,img,item,n,mark)
   if(cache.has(n))cache.get(n).result=result
   return result
 }
 async function open(n){
   if(!n)return cloth
   if(n<0||n>items.length)throw Error('Leaf out of range')
   if(!cache.has(n)){
     const slot={}
     cache.set(n,slot)
     slot.promise=fetchSheet(n).catch(e=>{cache.delete(n);throw e})
   }
   // Hold the current opening, its two neighbours, and nothing else.
   for(const [k,slot] of cache){
      if(Math.abs(k-n)>1&&slot.result){
         slot.result.width=slot.result.height=0
         cache.delete(k)
      }
   }
   return cache.get(n).promise
 }
 function release(){
   done=true
   for(const a of [cloth,paper,...Array.from(cache.values()).map(x=>x.result)])if(a)a.width=a.height=0
   cache.clear()
 }
 return {open,release}
}
