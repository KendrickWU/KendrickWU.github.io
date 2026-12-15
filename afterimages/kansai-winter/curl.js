import {depth,arc,ease} from './hinge.js'
// Only a narrow strip of the turning sheet is planar. At each slice
// choose its visible side and project it from the measured camera.
export function curl(canvas,job,spec,layout){
 const q=canvas.getContext('2d')
 const {leaf:w,height:h,ox,oy,cw,ch}=layout
 const {front,back,board,t}=job
 q.setTransform(1,0,0,1,0,0)
 q.clearRect(0,0,cw,ch)
 if(!front||!back)return
 q.save()
 q.translate(ox,oy)
 if(!board)q.drawImage(front,0,0,w,h,-w,0,w,h)
 q.drawImage(back,w,0,w,h,0,0,w,h)
 if(t<=.00001){
    if(!board)q.drawImage(front,w,0,w,h,0,0,w,h)
    q.restore();return
 }
 if(t>=.99999){q.drawImage(back,0,0,w,h,-w,0,w,h);q.restore();return}
 const r=arc(t,spec.eye,board?52:114,board)
 const air=Math.sin(Math.PI*t)
 const end=r.at(-1)
 const hand=ease(.03,.382,t)*(1-ease(.653,.975,t))
 const shadowW=.063+air*.394
 q.save()
 q.beginPath();q.rect((board?-ease(.52,.68,t):-1)*w,0,2*w,h);q.clip()
 const line=(end.sx-.276*air)*w
 const sh=q.createLinearGradient(line-w*shadowW,0,line+.11*w*shadowW,0)
 sh.addColorStop(0,'#30201000');sh.addColorStop(.39,'#34201116');sh.addColorStop(.86,'#1c100b5b');sh.addColorStop(1,'#1d150e00')
 q.fillStyle=sh;q.globalAlpha=.13+.8*hand
 q.fillRect(-w,0,2*w,h)
 const lift=q.createLinearGradient(-.44*w,0,.62*w,0)
 lift.addColorStop(0,'#271d1000');lift.addColorStop(.52,'#22170985');lift.addColorStop(1,'#261b0f00')
 q.globalAlpha=hand*.64;q.fillStyle=lift;q.fillRect(-w,0,2*w,h)
 q.restore()
 const slices=[]
 for(let j=1;j<r.length;j++){
   const a=r[j-1],b=r[j],reverse=a.sx>b.sx
   const low=reverse?b:a,high=reverse?a:b
   slices.push({low,high,z:.5*(a.z+b.z),a:.5*(a.a+b.a),reverse})
 }
 slices.sort((a,b)=>a.z-b.z)
 // A fraction of a pixel of overlap prevents oblique alpha seams in Safari.
 q.imageSmoothingQuality='low'
 for(const {low,high,a,reverse} of slices){
    const dx=(high.sx-low.sx)*w
    if(dx<.019)continue
    const src=reverse?back:front
    const a0=(reverse?1-low.u:low.u+(board?0:1))*w
    const crop=Math.abs(high.u-low.u)*w
    const y=oy+depth*w*.5+low.top*w
    const span=(low.bottom-low.top+high.bottom-high.top)*.5*w
    const mid=((high.top-low.top)+(high.bottom-low.bottom))*.5*w
    const slope=mid/(dx+.72)
    const bleed=Math.min(.68,dx*.463)
    q.setTransform(1,slope,0,1,ox+low.sx*w-bleed,y-bleed*slope)
    q.drawImage(src,a0,0,crop,h,0,0,dx+bleed*2,span)
    // Local material normals, strongest grazing effect in the middle.
    const amount=air*(reverse?.185-.074*Math.cos(a):.362+.19*Math.sin(a*1.41))
    q.fillStyle='rgba(26,21,17,'+amount+')'
    q.fillRect(0,0,dx+bleed*2,span)
 }
 q.restore()
}
