document.querySelectorAll('[data-city]').forEach(button=>button.addEventListener('click',()=>{
  const city=button.dataset.city;
  document.querySelectorAll('[data-city]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  document.querySelectorAll('[data-region]').forEach(card=>card.hidden=city!=='all'&&card.dataset.region!==city);
}));
const container=document.getElementById('published');
const node=(tag,txt)=>{const e=document.createElement(tag);if(txt)e.textContent=txt;return e};
const plain=(value,length=30000)=>typeof value==='string'?value.slice(0,length):'';
function publicPhoto(path){
 if(typeof path!=='string'||!/^photos\/[A-Za-z0-9][A-Za-z0-9._-]*\.(?:jpg|jpeg|png|webp)$/i.test(path)||path.includes('..'))return '';
 return new URL(path,location.href).href;
}
async function readPublished(){
 if(!container)return;
 try{
  const response=await fetch('./published-entries.json',{cache:'no-cache'});
  if(!response.ok)return;
  const data=await response.json();
  if((data.version!==1&&data.schema!=='kansai-travel-public-v1')||!Array.isArray(data.entries)||!data.entries.length)return;
  const groups=new Map();
  for(const entry of data.entries){
   if(!entry||!/^\d{4}-\d{2}-\d{2}$/.test(entry.date))continue;
   const arr=groups.get(entry.date)||[];
   arr.push(entry);groups.set(entry.date,arr);
  }
  if(!groups.size)return;
  const frag=document.createDocumentFragment();
  for(const [date,entries] of [...groups].sort((a,b)=>a[0].localeCompare(b[0]))){
   const section=node('section'); section.className='diary-day';
   section.append(node('h3',date.replaceAll('-',' / ')));
   for(const entry of entries){
    const item=node('article');item.className='diary-item';
    item.append(node('time',plain(entry.time,20)));
    const detail=node('div');
    if(entry.title)detail.append(node('h4',plain(entry.title,200)));
    const photo=publicPhoto(entry.photo);
    if(photo){
     const fig=node('figure');const img=node('img');img.src=photo;img.alt=plain(entry.alt||entry.caption,300);img.loading='lazy';img.decoding='async';
     fig.append(img);if(entry.caption)fig.append(node('figcaption',plain(entry.caption)));
     detail.append(fig);
    }else if(entry.caption)detail.append(node('p',plain(entry.caption)));
    if(entry.note)detail.append(node('p',plain(entry.note)));
    item.append(detail);section.append(item);
   }
   frag.append(section);
  }
  container.replaceChildren(frag);
 }catch{ /* leave the honest, server-rendered empty-state */ }
}
readPublished();
