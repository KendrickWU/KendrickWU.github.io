import {blobFrom,download,two} from './catalog.js'

// A negative contains only pixels from this browser's image surface plus its
// public print caption. No account, exact time, location data or upload endpoint.
function mark(image,record){
 if(image.type!=='image/jpeg')return image
 const part=new TextEncoder().encode('Kansai Winter Notebook / '+record.page+' / '+record.caption+' / '+record.credit)
 if(part.length>65500)return image
 const n=part.length+2,tag=new Uint8Array([255,254,n>>8,n&255])
 return new Blob([image.slice(0,2),tag,part,image.slice(2)],{type:'image/jpeg'})
}
function openDrawer(){
 return new Promise((ok,bad)=>{
  const req=indexedDB.open('kansai-winter-window-v5',1)
  req.onupgradeneeded=()=>req.result.createObjectStore('roll',{keyPath:'id'})
  req.onsuccess=()=>ok(req.result)
  req.onerror=()=>bad(req.error)
  req.onblocked=()=>bad(new Error('Another tab has this album open'))
 })
}
function run(db,mode,fn){
 return new Promise((ok,bad)=>{
   const t=db.transaction('roll',mode),a=fn(t.objectStore('roll'))
   t.onerror=t.onabort=()=>bad(t.error||new Error('Film could not be stored'))
   t.oncomplete=()=>ok(a?.result)
 })
}
function uniq(){
 const s=new Uint32Array(3)
 crypto.getRandomValues(s)
 return Array.from(s,v=>v.toString(36)).join('-')
}
export const basename=item=>'kansai-'+two(item.num)+'-'+item.page+(item.real?'-photo':'-scene')+'.jpg'
export const saveNegative=rec=>download(rec.blob,basename(rec))

export class Album{
 constructor(notify){
  this.photos=[];this.notify=notify;this.limit=24
  this.ready=this.init()
 }
 async init(){
  try{
   this.db=await Promise.race([openDrawer(),new Promise((ok,bad)=>setTimeout(()=>bad(new Error('Drawer')),2800))])
   this.db.onversionchange=()=>{this.db?.close();this.db=null}
   const list=await run(this.db,'readonly',store=>store.getAll())
   this.photos=list.filter(a=>a.blob instanceof Blob&&a.id&&Number.isFinite(a.num))
     .sort((a,b)=>a.num-b.num).map(item=>({...item,uri:URL.createObjectURL(item.blob),local:true}))
  }catch{this.db=null}
  this.notify(this.photos.length)
 }
 async capture(canvas,details){
  // Request the browser's current drawing buffer before anything can animate it.
  const w=canvas.width,h=canvas.height,copy=blobFrom(canvas,details.page==='stars'?.996:undefined)
  const [jpeg]=await Promise.all([copy,this.ready])
  const record={...details,w,h,id:uniq(),num:1+Math.max(0,...this.photos.map(a=>a.num)),note:'',chosen:false}
  record.blob=mark(jpeg,record)
  const full=this.photos.length>=this.limit
  let local=false
  if(this.db&&!full){
   try{await run(this.db,'readwrite',s=>s.put(record));local=true}catch{}
  }
  const item={...record,uri:URL.createObjectURL(record.blob),local,full}
  if(!full){this.photos.push(item);this.notify(this.photos.length)}
  return item
 }
 async change(id,prop){
  const item=this.photos.find(v=>v.id===id)
  if(!item)return
  Object.assign(item,prop)
  if(item.local&&this.db){
   const {uri,full,local,...data}=item
   try{await run(this.db,'readwrite',s=>s.put(data))}catch{item.local=false}
  }
 }
 async remove(id){
  const item=this.photos.find(v=>v.id===id)
  if(!item)return
  if(this.db)await run(this.db,'readwrite',s=>s.delete(id))
  this.photos=this.photos.filter(v=>v!==item)
  URL.revokeObjectURL(item.uri);this.notify(this.photos.length)
 }
 close(){
  this.photos.forEach(item=>URL.revokeObjectURL(item.uri))
  this.db?.close()
 }
}
