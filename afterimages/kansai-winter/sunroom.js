import { clamp } from './optics.js'

const round=[3048/4000,1281/2252]
const other=[(1850+435*3900/986)/5892,(1080+132*3900/986)/3877]
const square=[(790+460*4600/960)/6006,(1280+77*4600/960)/3986]
export const dials=[round,other,square]
export const gateNotes=[
 {source:'JR 奈良站　／　东口，2023',cap:'奈良　广场的圆钟',
  credit:'mtr_D406 · JR 奈良站东口 · 2023.07 · CC0 实拍取景',
  alt:'JR 奈良站东口实拍。站名旁的白色外墙接着绿玻璃，广场有一只架在杆子上的圆钟。',
  title:'钟底下见。',words:'「我到了。」<br>「我也到了。」',
  next:'怎么没看见你',zoom:'找找圆钟',tag:'圆钟'},
 {source:'站前广场　／　两代站舍，2020',cap:'奈良　同一座广场',
  credit:'Saigen Jiro · 2020.08 · JR 奈良站与旧站舍 · CC0 实拍取景',
  alt:'从广场望向车站，现役车站的彩色玻璃在左边。右侧有相轮塔饰的旧站舍现在是旅游咨询处。',
  title:'「我的钟是方的。」',words:'出站走到广场，回头。<br>眼前竟有两座奈良站。',
  next:'走到方钟底下',zoom:'找找方钟',tag:'方钟'},
 {source:'旧站舍　／　正面，2016',cap:'奈良　檐下的方钟',
  credit:'Saigen Jiro · 2016.08 · 原 JR 奈良站舍正面 · CC0 实拍取景',
  alt:'老站舍现作旅游咨询处。正面有四根方柱，七扇竖窗上方是方钟，屋顶有九轮。',
  title:'这座车站也出过门。',words:'从前总说，车站是送人走的地方。<br>轮到它自己走，竟走了四天。',
  next:'跟它走一趟',zoom:'看看表盘',tag:'方钟'},
 {source:'旧站舍　／　雨后，三维预写',cap:'奈良　说好在钟底下见',
  credit:'雨后场景为原创三维预写 · 建筑细部据 Saigen Jiro、mtr_D406 的 CC0 原片 · 非实拍，非工程复原',
  alt:'三维想象中的雨后傍晚。一个人撑着暗红色的伞，在旧站舍前等候。玻璃窗有三扇透着暖光。'}]
const link=(title,url)=>'<a target="_blank" rel="noopener noreferrer" href="'+url+'">'+title+'</a>'
export const footnote=()=>'<small>奈良　／　两座站舍，两只钟</small>'+
 '<h2>从东口出来，回头看。</h2>'+
 '<p>有绿玻璃、写着 JR 奈良駅的那一座才是现在的车站。隔壁屋顶像寺院的老站舍建于 1934 年，现作奈良市综合旅游咨询处。两张钟的照片拍于不同年份，几句对话是虚构的。</p>'+
 '<p>为配合铁路高架工程，2004 年 5 月 11 日至 14 日，老站舍保留下来的主体向东北移动约 18 米，逆时针旋转 13°。曳屋的意思，是把房子整个挪过去。</p>'+
 '<p>折页只比划了距离和角度，不是施工路线。雨后是另写的画面：按市府平面图和两个角度的照片估算立面，用五个机位让视线也转过 13°。雨、天光、灯、等人的背影，都是想象。</p>'+
 '<p class="fine">'+link('JR 西日本　奈良站内图','https://eki.jr-odekake.net/premises?id=0620816')+'<br>'+
 link('奈良市　曳屋记录与平面图，页 4–5','https://www.city.nara.lg.jp/uploaded/attachment/6252.pdf#page=4')+'<br>'+
 link('土木学会关西支部 CVV　旧站舍资料','https://cvv.jp/cms/wp-content/uploads/2024/02/kokutetsu_naraekishaold.pdf')+'<br>'+
 link('奈良市　综合观光案内所','https://www.city.nara.lg.jp/site/kankou/71420.html')+'<br>'+
 link('东口实拍 · mtr_D406','https://commons.wikimedia.org/wiki/File:20230711_JR_Nara_Exterior.jpg')+'　'+
 link('广场实拍','https://commons.wikimedia.org/wiki/File:Nara_Station,_ekisha.jpg')+'、'+
 link('正面实拍 · Saigen Jiro','https://commons.wikimedia.org/wiki/File:Nara_Station,_old_building.jpg')+'（CC0）</p>'
// A small optical lens; the coordinates are measured against the two
// actual clock faces. It enlarges source pixels, never a generated clock.
export function dial(host,glass,tap){
 const c=glass.getContext('2d')
 let uv=null,S=0,guide=null,rate=1,shown=false
 function tickMarks(size,r){
   c.save();c.translate(size*.5,size*.5)
   c.lineCap='round';c.lineWidth=Math.max(1,size*.0027)
   for(let i=0;i<60;i++){
      const big=i%5===0
      c.rotate(Math.PI/30)
      c.strokeStyle=big?'#efe9d9d8':'#f0e8d760'
      c.beginPath();c.moveTo(r*.891,0);c.lineTo(r*(big ? .831 : .866),0);c.stroke()
   }
   c.restore()
 }
 function focus(image,u,v){
    if(!S)return
    const s=glass.width,r=s*.5,cx=s/2
    const w=Math.min(image.naturalWidth,image.naturalHeight)*.0897
    const x=clamp(u*image.naturalWidth-w*.5,0,image.naturalWidth-w)
    const y=clamp(v*image.naturalHeight-w*.5,0,image.naturalHeight-w)
    c.clearRect(0,0,s,s)
    c.save();c.beginPath();c.arc(cx,cx,r*.91,0,2*Math.PI);c.clip()
    c.imageSmoothingQuality='high';c.drawImage(image,x,y,w,w,0,0,s,s)
    const glare=c.createRadialGradient(cx,cx,r*.12,cx,cx,r)
    glare.addColorStop(0,'#fff9ed00');glare.addColorStop(.647,'#23323100');glare.addColorStop(.98,'#0610189c')
    c.fillStyle=glare;c.fillRect(0,0,s,s)
    c.restore()
    c.beginPath();c.arc(cx,cx,.942*r,0,Math.PI*2);c.lineWidth=.062*r;c.strokeStyle='#242322'
    c.stroke();c.beginPath();c.arc(cx,cx,r*.928,0,Math.PI*2);c.lineWidth=r*.017;c.strokeStyle='#cdb790';c.stroke()
    c.beginPath();c.arc(cx,cx,r*.982,0,Math.PI*2);c.lineWidth=r*.008;c.strokeStyle='#c5b79e';c.stroke()
    tickMarks(s,r)
 }
 function place(u,v){
    if(!guide)return
    const {image,clip,width,height}=guide
    const x=(u-clip[0])/clip[2]*width,y=(v-clip[1])/clip[3]*height
    const px=clamp(x,S*.5+5,width-S*.5-5)
    const py=clamp(y,S*.5+6,height-S*.5-6)
    glass.style.left=px+'px';glass.style.top=py+'px'
    focus(image,u,v)
 }
 function locate(shot,clip,width,height,image){
    guide={shot,clip,width,height,image}
    const ref=dials[shot],x=(ref[0]-clip[0])/clip[2]*width,y=(ref[1]-clip[1])/clip[3]*height
    tap.style.left=clamp(x,27,width-27)+'px';tap.style.top=clamp(y,25,height-25)+'px'
    S=Math.min(208,Math.max(112,.227*width),height*.6,width*.57)
    rate=clamp(devicePixelRatio||1,1.3,2.2)
    glass.style.width=glass.style.height=S+'px'
    if(glass.width!==Math.round(S*rate))glass.width=glass.height=Math.round(S*rate)
    if(shown)place(...(uv||ref))
 }
 function move(x,y){
    if(!guide)return
    const {clip,width,height}=guide
    uv=[clip[0]+clamp(x/width)*clip[2],clip[1]+clamp(y/height)*clip[3]]
    place(...uv)
 }
 function show(yes){
    shown=yes;glass.hidden=!yes
    host.classList.toggle('under-glass',yes)
    if(yes&&guide){uv=null;place(...dials[guide.shot])}
 }
 return {locate,move,show,get on(){return shown}}
}
