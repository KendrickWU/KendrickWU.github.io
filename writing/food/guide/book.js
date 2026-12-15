"use strict";
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)];
const el=(tag,txt,cls)=>{const x=document.createElement(tag);if(txt!==undefined)x.textContent=txt;if(cls)x.className=cls;return x};
const unique=x=>[...new Set(x.filter(Boolean))].sort((a,b)=>a.localeCompare(b,"zh-CN"));
const chunks=s=>(s??"").split(/\s*[,，、]\s*/).filter(Boolean);
const filters=["zone","tags","budget","sort"], defaults={city:"全部",group:"",zone:"",tags:"",budget:"",sort:"original",high:false,q:"",size:18};
let rows=[],state={...defaults},detailRow=null,saved=new Set();
try{saved=new Set(JSON.parse(localStorage.getItem("table-book-saved")??"[]"));}catch{}
const shelves=[
 {key:"tea",name:"茶餐厅与点心",labels:["茶餐厅","早茶","点心小吃"]},
 {key:"canton",name:"粤菜与烧味",labels:["粤菜","烧鹅","烧味","潮汕菜","顺德菜","椰子鸡"]},
 {key:"japan",name:"日料",labels:["日料","Omakase","海鲜丼","回转寿司","烧鸟","居酒屋"]},
 {key:"west",name:"西餐",labels:["西餐","扒房","披萨","意大利菜","法餐","德国菜","汉堡","熏肉","俄罗斯菜"]}
];
const shelf = key=>shelves.find(x=>x.key===key);
const groups = r=>{const matched=shelves.filter(s=>s.labels.some(tag=>r._tags.includes(tag))).map(x=>x.key);return matched.length?matched:["other"];};
const normalizeGroup=k=>k==="other"||shelf(k)?k:"";
state.group=normalizeGroup(new URLSearchParams(location.search).get("category"));
for(const s of shelves){const b=el("button",undefined,"shelf");b.type="button";b.dataset.group=s.key;b.setAttribute("aria-pressed","false");const img=el("img");img.src="shelf-"+s.key+".webp";img.alt="";img.loading="lazy";img.width=640;img.height=360;const tail=el("span",undefined,"shelf-text");const n=el("small");n.dataset.n=s.key;tail.append(el("strong",s.name),n);b.append(img,tail);$("#shelfbar").append(b);}
function changeGroup(k,scroll=false){state.group=normalizeGroup(k);state.zone="";state.tags="";state.size=18;filterOptions();draw();const u=new URL(location.href);if(state.group)u.searchParams.set("category",state.group);else u.searchParams.delete("category");history.replaceState(null,"",u);if(scroll)$("#filters").scrollIntoView({behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth",block:"start"});}
for(const b of $$("[data-group]"))b.addEventListener("click",()=>changeGroup(state.group===b.dataset.group?"":b.dataset.group,true));
$("#cleargroup").addEventListener("click",()=>changeGroup("",true));
const rubric=[["5.0","无敌好吃，破产也得去一次"],["4.5 – 5.0","非常好吃，还有特色菜"],["4.0 – 4.5","好吃，去了随便点"],["3.5 – 4.0","推荐去，但是需要避雷一些菜"],["3.0 – 3.5","总体还不错，路过可以去吃"],["2.5 – 3.0","出品不稳定，有些好有些差"],["2.0 – 2.5","及格，能吃"],["1.0 – 2.0","拉了"],["0 – 1.0","别去"]];
for(const [rate,note] of rubric){const x=el("li");x.append(el("b",rate),el("span",note));$("#rubric").append(x);}
const cityRows=()=>rows.filter(r=>state.city==="全部"|| (state.city==="书签"?saved.has(r.id):r._city.includes(state.city)));
function options(id,values,label){const e=$("#"+id);e.replaceChildren(new Option(label,""),...values.map(x=>new Option(x,x)));if(!values.includes(state[id]))state[id]="";e.value=state[id]}
function filterOptions(){const subset=cityRows().filter(r=>!state.group||r._group.includes(state.group));options("zone",unique(subset.flatMap(r=>r._zone)),"全部区域");options("tags",unique(subset.flatMap(r=>r._tags)),"全部菜式")}
function selected(){const q=state.q.normalize("NFKC").trim().toLowerCase().split(/\s+/).filter(Boolean);const result=cityRows().filter(r=>
 (!state.group||r._group.includes(state.group))&&(!state.zone||r._zone.includes(state.zone))&&(!state.tags||r._tags.includes(state.tags))&&(!state.high||(r.score??-1)>=4.5)&&(!state.budget||(r.cost!==null&&(state.budget==="501"?r.cost>500:r.cost<=+state.budget)))&&q.every(token=>r.search.includes(token)));
 return state.sort==="score"?result.sort((a,b)=>(b.score??-1)-(a.score??-1)||Number(a.id)-Number(b.id)):state.sort==="price"?result.sort((a,b)=>(a.cost??Infinity)-(b.cost??Infinity)||Number(a.id)-Number(b.id)):result;}
function setSaved(id){if(saved.has(id))saved.delete(id);else saved.add(id);try{localStorage.setItem("table-book-saved",JSON.stringify([...saved]))}catch{} if(state.city==="书签")filterOptions();draw();if(detailRow)showSavedButton();}
function makeCard(r){const card=el("article",undefined,"card"),line=el("div",undefined,"card-top"),mark=el("button",saved.has(r.id)?"★":"☆","mark");mark.type="button";mark.setAttribute("aria-label",(saved.has(r.id)?"取消收藏 ":"收藏 ")+r.name);mark.setAttribute("aria-pressed",String(saved.has(r.id)));mark.dataset.mark=r.id;mark.addEventListener("click",()=>{setSaved(r.id);const target=$('[data-mark="'+r.id+'"]');if(target)target.focus({preventScroll:true});else $("[data-city='书签']").focus({preventScroll:true});});line.append(el("p",[r.city,r.zone].filter(Boolean).join(" · "),"card-place"),mark);
 const title=el("h3"),open=el("button",r.name,"namebtn");open.type="button";open.addEventListener("click",()=>show(r));title.append(open);
 const bottom=el("div",undefined,"card-bottom");bottom.append(el("span",r.price?'人均 '+r.price:"人均未填"),el("span",r.rating??"暂未评分",r.rating?"score":"unrated"));card.append(line,title,el("p",r.tags??"","types"),el("p",r.note??"","note"),bottom);return card}
function draw(){const result=selected();$("#count").textContent=result.length+" 家"+(result.length>state.size?" · 已显示 "+state.size+" 家":"");$("#grid").replaceChildren(...result.slice(0,state.size).map(makeCard));$("#more").hidden=result.length<=state.size;$("#empty").hidden=!!result.length;$("#random").disabled=!result.length;$("#reset").hidden=!(state.q||state.group||state.zone||state.tags||state.high||state.budget||state.sort!=="original");$$("[data-savecount]").forEach(x=>x.textContent=saved.size);
 for(const b of $$("[data-group]")) b.setAttribute("aria-pressed",String(state.group===b.dataset.group));
 for(const n of $$("[data-n]"))n.textContent=cityRows().filter(r=>r._group.includes(n.dataset.n)).length+" 家";
 $("#cleargroup").hidden=!state.group;
 $("#section-label").textContent=state.group?(shelf(state.group)?.name??"其他菜式"):"餐馆索引";
 const title={"全部":"两城餐桌","深圳":"深圳篇","香港":"香港篇","书签":"我的书签"};$("#section-title").textContent=title[state.city];$$("[data-city]").forEach(x=>x.setAttribute("aria-pressed",String(x.dataset.city===state.city)));}
function pick(city,scroll=false){state.city=city;state.zone="";state.tags="";state.size=18;filterOptions();draw();if(scroll){$("#list").focus({preventScroll:true});$("#list").scrollIntoView({behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth"});}}
function clear(everything=false){const c=state.city;state={...defaults,city:everything?"全部":c};for(const id of filters)$("#"+id).value=state[id];$("#high").checked=false;$("#search").value="";const u=new URL(location.href);u.searchParams.delete("category");history.replaceState(null,"",u);filterOptions();draw();}
function showSavedButton(){$("#d-save").textContent=saved.has(detailRow.id)?"取消书签":"存入书签";}
function show(r){detailRow=r;$("#d-title").textContent=r.name;$("#d-place").textContent=[r.city,r.zone].filter(Boolean).join(" · ");$("#d-meta").textContent=[r.tags,r.price?"人均 "+r.price:null,r.rating?"评分 "+r.rating:"暂未评分"].filter(Boolean).join("　·　");$("#d-note").textContent=r.note??"原表未写短评。";$("#maps").href="https://www.google.com/maps/search/?api=1&query="+encodeURIComponent([r.name,r.city.replace(","," "),r.zone].join(" "));showSavedButton();$("#detail").showModal();}
for(const x of $$("[data-city]")) x.addEventListener("click",()=>pick(x.dataset.city));
for(const x of $$("[data-port]")) x.addEventListener("click",()=>{clear(true);pick(x.dataset.port,true);});
$("[data-saved]").addEventListener("click",()=>{clear(true);pick("书签",true);});
for(const id of filters)$("#"+id).addEventListener("change",e=>{state[id]=e.target.value;state.size=18;draw()});
$("#high").addEventListener("change",e=>{state.high=e.target.checked;state.size=18;draw()});
$("#search").addEventListener("input",e=>{state.q=e.target.value;state.size=18;draw()});
$("#random").addEventListener("click",()=>{const rs=selected();if(rs.length)show(rs[Math.floor(Math.random()*rs.length)])});
$("#more").addEventListener("click",()=>{state.size+=18;draw();});
$("#reset").addEventListener("click",()=>clear());
$("#emptyreset").addEventListener("click",()=>clear(true));
$("#detail .close").addEventListener("click",()=>$("#detail").close());
$("#detail").addEventListener("click",e=>{if(e.target===$("#detail"))$("#detail").close()});
$("#detail").addEventListener("close",()=>{detailRow=null});
$("#d-save").addEventListener("click",()=>{if(detailRow)setSaved(detailRow.id)});
fetch("restaurants.json").then(r=>{if(!r.ok)throw Error("data");return r.json()}).then(data=>{
 rows=data.map(r=>({...r,_city:chunks(r.city),_zone:chunks(r.zone),_tags:chunks(r.tags),cost:r.price?Number(r.price):null,score:r.rating?Number(r.rating):null,search:[r.name,r.city,r.zone,r.tags,r.note].join(" ").normalize("NFKC").toLowerCase()}));
 for(const r of rows)r._group=groups(r);
 for(const x of $$("[data-port-count]"))x.textContent=rows.filter(r=>r._city.includes(x.dataset.portCount)).length;
 filterOptions();draw();
}).catch(()=>{$("#count").textContent="餐馆页没加载出来，请刷新。";$("#random").disabled=true;});
