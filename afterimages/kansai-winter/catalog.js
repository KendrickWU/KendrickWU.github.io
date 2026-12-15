// One tiny route table. A folio is a reading gesture, not a checklist.
export const pages = [
 {id:'window',num:'序',place:'纪伊半岛',season:'冬日预写',name:'窗外是冬天',cover:'local.webp',note:'书带了一路。'},
 {id:'supper',num:'一',place:'伊豆热川',season:'七月旧照',name:'这次没订晚饭',cover:'katase.jpg',note:'拎着两大瓶水，空不出手去拍那条河。'},
 {id:'kamo',num:'二',place:'京都',season:'鸭川',name:'五分二十四秒',cover:'ponto.webp',note:'两张照片之间，还有一个傍晚。'},
 {id:'platform',num:'三',place:'见老津',season:'冬日预写',name:'再多看几秒',cover:'platform-2.webp',note:'刚才隔着车窗见过。'},
 {id:'juso',num:'岔',place:'大阪・十三',season:'冬日预写',name:'一个人的分量',cover:'room-dawn.webp',note:'站在货架前，掰着手指数了数，还能在这里吃几顿早饭。'},
 {id:'nara',num:'岔',place:'JR 奈良站',season:'东口',name:'钟底下见',cover:'nara.jpg',note:'两个人都到了。怎么谁也没看见谁？'},
 {id:'stars',num:'四',place:'伊豆热川',season:'夏夜旧照',name:'花火散场以后',cover:'lamp.jpg',note:'眼睛要过一会儿才习惯。'},
 {id:'snow',num:'页',place:'旭川',season:'冬日回想',name:'没有拍的那张',cover:'snow-warm.webp',note:'有人替我打开了穹顶。'},
 {id:'album',num:'终',place:'手边',season:'冲印',name:'留给这一卷',cover:'summer.webp',note:'替几张照片，写一点别的。'}
]
export const pageFor=id=>pages.find(p=>p.id===id)||pages[0]
export const urlFor=id=>'#'+pageFor(id).id
export const asset=file=>'./images/'+file
export const $=(name,scope=document)=>scope.querySelector(name)
export const $$=(name,scope=document)=>Array.from(scope.querySelectorAll(name))
export const reduced=matchMedia('(prefers-reduced-motion: reduce)')
export const coarse=matchMedia('(pointer: coarse)')
export const two=n=>String(n).padStart(2,'0')
export function parts(role,attrs={},children=[]){
 const el=document.createElement(role)
 for(const [key,value] of Object.entries(attrs)){
  if(key==='text')el.textContent=value
  else if(key==='class')el.className=value
  else if(key.startsWith('on'))el.addEventListener(key.slice(2),value)
  else el.setAttribute(key,value)
 }
 for(const child of children)el.append(child)
 return el
}
export function picture(src,priority='auto',scope){
 return new Promise((ok,bad)=>{
  const img=new Image()
  img.decoding='async';img.fetchPriority=priority
  const clean=()=>{img.onload=img.onerror=null;scope?.removeEventListener('abort',abort)}
  const fail=()=>{clean();bad(new Error('Missing '+src.split('/').pop()))}
  const abort=()=>{clean();img.src='';bad(new DOMException('Left the page','AbortError'))}
  img.onerror=fail
  img.onload=async()=>{
   try{await img.decode()}catch{}
   if(!img.naturalWidth||!img.naturalHeight)return fail()
   clean();ok(img)
  }
  if(scope?.aborted)return abort()
  scope?.addEventListener('abort',abort,{once:true})
  img.src=src
 })
}
export function button(el,fn,signal){el?.addEventListener('click',fn,{signal})}
export function blobFrom(canvas,quality=.961){
 return new Promise((ok,bad)=>{
  try{canvas.toBlob(b=>b?ok(b):bad(new Error('Photo memory')),'image/jpeg',quality)}catch(e){bad(e)}
 })
}
export function download(blob,file){
 const url=URL.createObjectURL(blob)
 const a=parts('a',{href:url,download:file})
 document.body.append(a);a.click();a.remove()
 setTimeout(()=>URL.revokeObjectURL(url),20000)
}
export const label=(id,kind='button')=>'<svg width="24" height="24" class="icon '+kind+'" aria-hidden="true"><use href="#i-'+id+'"></use></svg>'
export function storage(name,value){
 try{
  if(value===undefined)return localStorage.getItem('coast/v1/'+name)
  if(value===null)localStorage.removeItem('coast/v1/'+name)
  else localStorage.setItem('coast/v1/'+name,value)
  return true
 }catch{return value===undefined?null:false}
}
