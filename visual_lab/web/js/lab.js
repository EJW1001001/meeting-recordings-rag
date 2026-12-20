// Recording Memory Studio - page logic (tabs: Process, Compare, Flow, Pilot recording). Plain JS, no build step.
const $=id=>document.getElementById(id);
const HUES=[212,150,28,285,350,186,60,320];const hue=n=>HUES[(n||0)%HUES.length];
const sid=id=>String(id).slice(0,8)+"…";const sidEl=(id,pre)=>{const e=document.createElement("small");e.className="mono";e.textContent=(pre||"id ")+sid(id);e.title=String(id);return e};
const el=(t,x,c)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;if(c)e.className=c;return e};
const mmss=ms=>{const s=Math.round(ms/1000);return Math.floor(s/60)+":"+String(s%60).padStart(2,"0")};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
async function api(path,body,method){
  const r=await fetch(path,{method:method||(body!==undefined?"POST":"GET"),headers:body!==undefined&&!(body instanceof Blob)?{"Content-Type":"application/json","X-Lab":"1"}:{"X-Lab":"1"},body:body instanceof Blob?body:(body!==undefined?JSON.stringify(body):undefined)});
  const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(typeof j.detail==="string"?j.detail:("Error "+r.status));return j}

async function loadMap(){const r=await api("/api/map");S.points=r.points;S.variance=r.variance||[0,0,0]}
const S={lib:[],cmp:new Set(),fileId:null,blob:null,peaks:null,duration:0,segments:[],chunks:[],vectors:{},points:[],hits:[],queryXY:null,queryXYZ:null,variance:[0,0,0],runs:[],selected:null,anim:null,busy:false};
const video=$("video");
const fidx=f=>Math.max(0,S.lib.findIndex(x=>x.file_id===f));
const fcol=f=>`hsl(${hue(fidx(f))} 70% 58%)`;
const fname=f=>(S.lib.find(x=>x.file_id===f)||{}).name||"file";

// ---------- file / recording
async function loadFile(b,name){
  S.blob=b;video.src=URL.createObjectURL(b);$("empty").classList.add("hide");
  Object.assign(S,{segments:[],chunks:[],vectors:{},hits:[],queryXY:null,peaks:null,runs:[]});renderAll();
  $("go").disabled=true;$("go").textContent="Uploading...";
  decodePeaks(b);
  const r=await api("/api/upload?name="+encodeURIComponent(name),b);S.fileId=r.file_id;$("go").disabled=false;$("go").textContent="Process it";
  ["listen","think","remember"].forEach(p=>$("p-"+p).classList.remove("done","active"));await refreshLibrary()}
$("file").onchange=()=>{const f=$("file").files[0];$("file").value="";if(f)loadFile(f,f.name).catch(e=>alert(e.message))};
let drag=0;addEventListener("dragover",e=>e.preventDefault());
addEventListener("drop",e=>{e.preventDefault();const f=e.dataTransfer.files[0];if(f)loadFile(f,f.name).catch(x=>alert(x.message))});
let recorder=null,recT=0,recI=null;
$("rec").onclick=async()=>{
  if(recorder){recorder.stop();return}
  try{const s=await navigator.mediaDevices.getUserMedia({audio:true}),parts=[];recorder=new MediaRecorder(s);
    recorder.ondataavailable=e=>parts.push(e.data);
    recorder.onstop=()=>{s.getTracks().forEach(t=>t.stop());clearInterval(recI);recorder=null;$("rec").textContent="● Record voice";$("recinfo").textContent="";loadFile(new Blob(parts,{type:parts[0]?.type||"audio/webm"}),"recording.webm").catch(e=>alert(e.message))};
    recorder.start();recT=Date.now();$("rec").textContent="■ Stop";recI=setInterval(()=>$("recinfo").textContent=((Date.now()-recT)/1000).toFixed(0)+" s",300)}
  catch(e){alert("Microphone not available: "+e.message)}};

async function decodePeaks(b){
  try{const ctx=new (window.AudioContext||window.webkitAudioContext)();const buf=await ctx.decodeAudioData(await b.arrayBuffer());
    const d=buf.getChannelData(0),n=900,step=Math.floor(d.length/n)||1,p=[];
    for(let i=0;i<n;i++){let m=0;for(let j=i*step;j<(i+1)*step&&j<d.length;j+=8)m=Math.max(m,Math.abs(d[j]));p.push(m)}
    const mx=Math.max(...p)||1;S.peaks=p.map(v=>v/mx);S.duration=buf.duration;ctx.close()}catch(e){S.peaks=null}
  drawTL()}

// ---------- timeline: waveform + idea bands + answer pins + playhead
const tl=$("tl");
function dur(){return video.duration||S.duration||(S.segments.length?S.segments[S.segments.length-1].end_ms/1000:0)}
function drawTL(){
  const w=tl.clientWidth,h=128,dpr=devicePixelRatio||1;tl.width=w*dpr;tl.height=h*dpr;const g=tl.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,w,h);
  const D=dur()||1,X=t=>t/D*w;
  if(S.peaks){const bw=w/S.peaks.length;g.fillStyle=css("--mute");g.globalAlpha=.55;S.peaks.forEach((v,i)=>{const bh=Math.max(1,v*60);g.fillRect(i*bw,44-bh/2,Math.max(1,bw-.5),bh)});g.globalAlpha=1}
  else{g.fillStyle=css("--line");g.fillRect(0,43,w,2)}
  // spoken regions
  g.fillStyle=css("--accent");g.globalAlpha=.9;S.segments.forEach(s=>g.fillRect(X(s.start_ms/1000),78,Math.max(1.5,X((s.end_ms-s.start_ms)/1000)),4));g.globalAlpha=1;
  // idea bands (overlaps alternate rows)
  S.chunks.forEach(c=>{const x=X(c.start_ms/1000),bw=Math.max(3,X((c.end_ms-c.start_ms)/1000)),y=88+(c.chunk_no%2)*17;
    g.fillStyle=`hsl(${hue(c.chunk_no)} 70% 58% / .85)`;g.beginPath();g.roundRect(x,y,bw,14,5);g.fill();
    if(bw>40){g.fillStyle="#fff";g.font="11px system-ui";g.fillText("idea "+(c.chunk_no+1),x+6,y+11)}});
  // answer pins
  S.hits.forEach(hh=>{if(hh.start_ms==null||hh.file_id!==S.fileId)return;const x=X(hh.start_ms/1000),x2=X(hh.end_ms/1000);g.fillStyle=css("--ok");g.globalAlpha=.25;g.fillRect(x,0,Math.max(3,x2-x),122);g.globalAlpha=1;
    g.beginPath();g.arc(x,10,6,0,6.3);g.fill();g.fillStyle="#fff";g.font="bold 9px system-ui";g.textAlign="center";g.fillText(hh.rank,x,13);g.textAlign="start"});
  // playhead
  const px=X(video.currentTime||0);g.strokeStyle=css("--ink");g.lineWidth=2;g.beginPath();g.moveTo(px,0);g.lineTo(px,128);g.stroke();
  g.fillStyle=css("--mute");g.font="11px system-ui";g.fillText(mmss((video.currentTime||0)*1000)+" / "+mmss(D*1000),6,122)}
tl.onclick=e=>{const r=tl.getBoundingClientRect();video.currentTime=(e.clientX-r.left)/r.width*dur();drawTL()};
function loop(){drawTL();markNow();requestAnimationFrame(loop)}
function seek(ms,play){video.currentTime=ms/1000;if(play)video.play().catch(()=>{});drawTL()}
addEventListener("resize",()=>{drawTL();drawMap();drawCmap();if(!$("how3").classList.contains("hide"))drawH3Lines()});

// ---------- lens: said (synced transcript)
function chunkOf(s){const c=S.chunks.find(c=>s.start_ms>=c.start_ms-1&&s.start_ms<=c.end_ms);return c?c.chunk_no:null}
function renderSaid(){
  const L=$("l-said");L.replaceChildren();
  if(!S.segments.length){L.append(el("div","The words will appear here, synchronized with the video. Click any line to jump there.","note"));return}
  S.segments.forEach((s,i)=>{const n=chunkOf(s),d=el("div",null,"seg");d.dataset.i=i;if(n!=null)d.style.setProperty("--c",`hsl(${hue(n)} 70% 58%)`);
    d.append(el("time",mmss(s.start_ms)),el("span",s.text));d.onclick=()=>seek(s.start_ms,true);L.append(d)});
  if(S.chunks.length)L.append(el("div","The coloured edge shows which idea (chunk) each line belongs to, the same colours as the bands under the video.","note"))}
let lastNow=-1;
function markNow(){if(!S.segments.length)return;const t=video.currentTime*1000;let k=-1;S.segments.forEach((s,i)=>{if(t>=s.start_ms&&t<s.end_ms+400)k=i});
  if(k!==lastNow){lastNow=k;document.querySelectorAll(".seg.now").forEach(e=>e.classList.remove("now"));const e=document.querySelector(`.seg[data-i="${k}"]`);if(e){e.classList.add("now");if(!$("l-said").classList.contains("hide"))e.scrollIntoView({block:"nearest",behavior:"smooth"})}}}

// ---------- lens: gist
function renderGist(r){
  const L=$("l-gist");L.replaceChildren();
  if(!r){L.append(el("div","A local AI model writes the gist after the words are ready.","note"));return}
  const ul=el("ul");r.summary.split(/\n+/).map(x=>x.replace(/^[\s*\-•\d.]+/,"").trim()).filter(Boolean).forEach(t=>{const li=el("li",t);li.title="Click to search the recording for this";li.onclick=()=>{$("q").value=t;ask()};ul.append(li)});
  L.append(ul);const g=r.grounding;
  if(g)L.append(el("span",g.grounded?"✓ every name and number is in the recording":"⚠ not found in the recording: "+g.unsupported.join(", "),"chip "+(g.grounded?"ok":"bad")));
  L.append(el("div",(r.model?r.model+" · "+r.seconds+" s. ":"Saved summary. ")+"Click a line to search the recordings for it.","note"))}

// ---------- shared 3-D renderer (plain canvas 2-D maths, no library): used by the Memory map and the Compare map
const RM=matchMedia("(prefers-reduced-motion: reduce)").matches;
function newView(cv,h,box){
  const V={cv,h,d3:true,yaw:.7,pitch:.35,zoom:1,auto:false,drag:false,moved:false,pos:[],onPick:null,redraw:()=>{},sync:()=>{}},ptr=new Map();let sx=0,sy=0,pinch=0;
  cv.style.touchAction="none";cv.style.cursor="grab";
  cv.addEventListener("pointerdown",e=>{ptr.set(e.pointerId,[e.clientX,e.clientY]);if(ptr.size===1){sx=e.clientX;sy=e.clientY;V.moved=false}else V.moved=true;V.drag=true;pinch=0;try{cv.setPointerCapture(e.pointerId)}catch(_){}});
  cv.addEventListener("pointermove",e=>{const o=ptr.get(e.pointerId);if(!o)return;const n=[e.clientX,e.clientY];ptr.set(e.pointerId,n);if(!V.d3)return;
    if(ptr.size>=2){const [a,b]=[...ptr.values()],d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(pinch&&d)V.zoom=Math.max(.5,Math.min(4,V.zoom*d/pinch));pinch=d;V.moved=true;V.redraw();return}
    if(Math.hypot(n[0]-sx,n[1]-sy)>5)V.moved=true;
    if(V.moved){V.yaw+=(n[0]-o[0])*.01;V.pitch=Math.max(-1.45,Math.min(1.45,V.pitch+(n[1]-o[1])*.01));V.redraw()}});
  const up=e=>{if(!ptr.has(e.pointerId))return;ptr.delete(e.pointerId);pinch=0;if(ptr.size)return;V.drag=false;
    if(e.type==="pointerup"&&!V.moved&&V.onPick){const r=cv.getBoundingClientRect(),m=pickAt(V,e.clientX-r.left,e.clientY-r.top,14);if(m)V.onPick(m)}};
  cv.addEventListener("pointerup",up);cv.addEventListener("pointercancel",up);
  cv.addEventListener("wheel",e=>{if(!V.d3)return;e.preventDefault();V.zoom=Math.max(.5,Math.min(4,V.zoom*Math.exp(-e.deltaY*.0015)));V.redraw()},{passive:false});
  const mk=(t,f)=>{const b=document.createElement("button");b.type="button";b.className="vbtn";b.textContent=t;b.onclick=f;box.append(b);return b};
  const bm=mk("",()=>{V.d3=!V.d3;V.sync();V.redraw()}),br=RM?null:mk("",()=>{V.auto=!V.auto;V.sync()}),bz=mk("Reset view",()=>{V.yaw=.7;V.pitch=.35;V.zoom=1;V.redraw()});
  const help=document.createElement("span");help.className="note";box.append(help);
  V.sync=()=>{bm.textContent="View: "+(V.d3?"3D":"2D");bm.title="Switch between the 3-D view and the flat 2-D view";if(br)br.textContent="Auto-rotate: "+(V.auto?"on":"off");
    if(br)br.disabled=!V.d3;bz.disabled=!V.d3;help.textContent=V.d3?"Drag to rotate, wheel or pinch to zoom, click a dot.":"Flat view (first two axes). Click a dot."};
  V.sync();return V}
function spin(V,dt){if(!RM&&V.d3&&V.auto&&!V.drag){V.yaw+=dt*.00025;return true}return false}
function pickAt(V,x,y,rad){let best=null,bd=rad;V.pos.forEach(m=>{const d=Math.hypot(m.x-x,m.y-y);if(d<bd){best=m;bd=d}});return best}
function varLabels(v){return[0,1,2].map(i=>"axis "+(i+1)+(v&&v[i]?" "+Math.round(v[i]*100)+"%":""))}
function varNote(V,v){const k=V.d3?3:2,s=(v||[]).slice(0,k).reduce((a,b)=>a+b,0);return s>0?k+" axes keep "+Math.round(s*100)+"% of the variation; distances are approximate.":""}
function setText(e,t){if(e.textContent!==t)e.textContent=t}
// o: pts [{x,y,z,...}], extra [{x,y,z}] (counted in the bounds), keep(p), axes [3 labels], under(g,pos,P), dot(g,m), over(g,P)
// every m = {p,id,x,y,t (0 far..1 near),s (size factor),a (opacity factor)}; returns the drawn list (also kept in V.pos for clicks)
function render3d(V,o){
  const cv=V.cv,w=cv.clientWidth,h=V.h,dpr=devicePixelRatio||1,pad=34;if(!w)return null;
  cv.width=w*dpr;cv.height=h*dpr;const g=cv.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,w,h);
  const A=o.pts.concat(o.extra||[]),rng=k=>{const v=A.map(p=>p[k]||0);return[Math.min(...v),Math.max(...v)]};
  const [x0,x1]=rng("x"),[y0,y1]=rng("y"),[z0,z1]=rng("z");let P;
  if(!V.d3)P=(x,y)=>({x:pad+(x1===x0?.5:(x-x0)/(x1-x0))*(w-2*pad),y:pad+(y1===y0?.5:(y-y0)/(y1-y0))*(h-2*pad),t:1,s:1,a:1});
  else{const c=[(x0+x1)/2,(y0+y1)/2,(z0+z1)/2],R=Math.max(x1-x0,y1-y0,z1-z0)/2||1,cy=Math.cos(V.yaw),sy=Math.sin(V.yaw),cp=Math.cos(V.pitch),sp=Math.sin(V.pitch),D=3.4,S=(Math.min(w,h)/2-pad)/1.5*V.zoom;
    P=(x,y,z)=>{const u=(x-c[0])/R,v=(y-c[1])/R,d=((z||0)-c[2])/R,xr=u*cy+d*sy,zr=-u*sy+d*cy,yr=v*cp-zr*sp,z2=v*sp+zr*cp,f=D/(D-z2),t=Math.max(0,Math.min(1,(z2+1.74)/3.48));
      return{x:w/2+xr*f*S,y:h/2+yr*f*S,t,s:.6+.8*t,a:.35+.65*t}};
    // thin box around the data + one axis line per component, for orientation
    const X=[x0,x1],Y=[y0,y1],Z=[z0,z1],corner=(i)=>P(X[i&1],Y[(i>>1)&1],Z[(i>>2)&1]);
    g.strokeStyle=css("--line");g.lineWidth=1;g.globalAlpha=.7;
    for(let i=0;i<8;i++)for(let b=0;b<3;b++)if(!(i&(1<<b))){const a=corner(i),c2=corner(i|(1<<b));g.beginPath();g.moveTo(a.x,a.y);g.lineTo(c2.x,c2.y);g.stroke()}
    g.globalAlpha=1;g.font="10px system-ui";g.fillStyle=css("--mute");g.strokeStyle=css("--accent");
    [1,2,4].forEach((bit,k)=>{const a=corner(0),b=corner(bit);g.lineWidth=1.6;g.beginPath();g.moveTo(a.x,a.y);g.lineTo(b.x,b.y);g.stroke();
      if(o.axes)g.fillText(o.axes[k],b.x+4,b.y+(k===1?10:-3))})}
  const pos=o.pts.map(p=>Object.assign({p,id:p.id},P(p.x,p.y,p.z))),shown=o.keep?pos.filter(m=>o.keep(m.p)):pos;V.pos=shown;
  if(o.under)o.under(g,shown,P);
  shown.slice().sort((a,b)=>a.t-b.t).forEach(m=>o.dot(g,m));
  if(o.over)o.over(g,P);
  return shown}

// ---------- lens: memory map (constellation)
const VM=newView($("map"),340,$("mapctl"));VM.redraw=()=>drawMap();
VM.onPick=m=>{if(m.p.file_id&&m.p.file_id!==S.fileId){selectFile(m.p.file_id);return}S.selected=m.id;showGlyph(m.p);seek(m.p.start_ms,true)};
function drawMap(){
  if(!S.points.length&&!S.vectors)return;
  if(!S.points.length){const cv=VM.cv,dpr=devicePixelRatio||1,w=cv.clientWidth;cv.width=w*dpr;cv.height=VM.h*dpr;const g=cv.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,w,VM.h);VM.pos=[];
    g.fillStyle=css("--mute");g.font="14px system-ui";g.fillText("The map fills in when the ideas are remembered.",20,40);return}
  const hitIds=new Set(S.hits.map(x=>x.chunk_id)),now=video.currentTime*1000,qv=S.queryXYZ,h=VM.h;let keep=null,q=null;
  if(S.reveal!=null){let k=0;const allow=new Set();S.points.forEach(p=>{if(p.file_id!==S.fileId||k++<S.reveal)allow.add(p.id)});keep=p=>allow.has(p.id)}
  render3d(VM,{pts:S.points,extra:qv?[{x:qv[0],y:qv[1],z:qv[2]}]:[],keep,axes:varLabels(S.variance),
    under:(g,pos,P)=>{
      // faint links between neighbours of the same file
      g.strokeStyle=css("--line");g.lineWidth=1;pos.forEach((a,i)=>pos.forEach((c,j)=>{if(j>i&&a.p.file_id===c.p.file_id&&Math.hypot(a.x-c.x,a.y-c.y)<70){g.globalAlpha=Math.min(a.a,c.a);g.beginPath();g.moveTo(a.x,a.y);g.lineTo(c.x,c.y);g.stroke()}}));g.globalAlpha=1;
      if(qv){const A=S.anim,f=A?Math.min(1,(performance.now()-A.t0)/1100):1,e=1-Math.pow(1-f,3),T=P(qv[0],qv[1],qv[2]);
        q={x:-20+(T.x+20)*e,y:h+20+(T.y-h-20)*e,f,s:T.s}}
      // beams from the question to the hits
      if(q&&q.f>=1)pos.forEach(m=>{if(!hitIds.has(m.id))return;const A=S.anim,k=A?Math.min(1,(performance.now()-A.t0-1100)/700):1;if(k<=0)return;
        g.strokeStyle=css("--ok");g.lineWidth=2;g.setLineDash([6,4]);g.beginPath();g.moveTo(q.x,q.y);g.lineTo(q.x+(m.x-q.x)*k,q.y+(m.y-q.y)*k);g.stroke();g.setLineDash([])})},
    dot:(g,m)=>{const n=m.p.chunk_no,own=!m.p.file_id||m.p.file_id===S.fileId,sel=S.selected===m.id,hit=hitIds.has(m.id),playing=own&&m.p.start_ms!=null&&now>=m.p.start_ms&&now<=m.p.end_ms;
      const r=(sel?11:hit?10:7)*m.s;if(hit||playing||sel){g.fillStyle=hit?css("--ok"):css("--accent");g.globalAlpha=.25*m.a;g.beginPath();g.arc(m.x,m.y,r+7+(playing?Math.sin(performance.now()/200)*2:0),0,6.3);g.fill();g.globalAlpha=1}
      g.fillStyle=own?`hsl(${hue(n)} 70% 58%)`:fcol(m.p.file_id);g.globalAlpha=(own||hit?1:.3)*m.a;g.beginPath();g.arc(m.x,m.y,r,0,6.3);g.fill();g.globalAlpha=1;
      if(own){g.globalAlpha=Math.max(.5,m.a);g.fillStyle=css("--ink");g.font="11px system-ui";g.fillText("idea "+(n+1),m.x+r+4,m.y+4);g.globalAlpha=1}},
    over:g=>{if(q){g.shadowColor=css("--bad");g.shadowBlur=14;g.fillStyle=css("--bad");g.beginPath();g.arc(q.x,q.y,9*(VM.d3?q.s:1),0,6.3);g.fill();g.shadowBlur=0;g.fillStyle=css("--ink");g.font="bold 11px system-ui";g.fillText("your question",q.x+13,q.y+4)}}});
  setText($("mapvar"),varNote(VM,S.variance))}
let lastFrame=performance.now();
function animMap(){const n=performance.now(),dt=Math.min(100,n-lastFrame);lastFrame=n;spin(VM,dt);const c=spin(VC,dt);drawMap();if(c)drawCmap();requestAnimationFrame(animMap)}
function showGlyph(p){
  const c=$("glyph"),g=c.getContext("2d"),v=S.vectors[p.id];g.clearRect(0,0,240,240);if(!v)return;
  const n=v.length,R=110,r0=38,mx=Math.max(...v.map(Math.abs))||1;
  g.strokeStyle=css("--line");g.beginPath();g.arc(120,120,r0,0,6.3);g.stroke();
  v.forEach((x,i)=>{const a=i/n*Math.PI*2-Math.PI/2,len=Math.abs(x)/mx*(R-r0);g.strokeStyle=x>=0?css("--accent"):css("--bad");g.lineWidth=1.6;g.beginPath();g.moveTo(120+Math.cos(a)*r0,120+Math.sin(a)*r0);g.lineTo(120+Math.cos(a)*(r0+len),120+Math.sin(a)*(r0+len));g.stroke()});
  g.fillStyle=css("--ink");g.font="12px system-ui";g.textAlign="center";g.fillText("idea "+(p.chunk_no+1),120,124);g.textAlign="start";
  $("mapinfo").textContent="Fingerprint of idea "+(p.chunk_no+1)+" ("+mmss(p.start_ms)+" - "+mmss(p.end_ms)+"): "+(S.vectors[p.id]||[]).length+" numbers drawn as a ring. Blue spikes point outward = positive, red = negative. \""+p.preview+"...\""}

// ---------- lens: where it lives
async function renderDB(){
  const L=$("l-db");L.replaceChildren();const p=await api("/api/db_peek");
  const wrap=el("div",null,"drawers"),d1=el("div",null,"drawer"),d2=el("div",null,"drawer");
  d1.append(el("h4","📚 Library (SQL table of words) · "+p.counts.chunks+" rows"),el("small",p.main_db));
  d2.append(el("h4","🗄 Vault (numbers) · "+p.counts.vectors+" rows"),el("small",p.vector_db));
  p.chunks_rows.forEach((c,i)=>{const r=el("div",null,"row");r.dataset.k=c.chunk_id;r.append(el("b","idea "+(c.chunk_no+1)+" · "+c.tokens+" tokens"),el("div",'"'+c.body_preview+'..."'),sidEl(c.chunk_id));
    r.onmouseenter=()=>hl(c.chunk_id,1);r.onmouseleave=()=>hl(c.chunk_id,0);d1.append(r)});
  p.vector_rows.forEach(v=>{const r=el("div",null,"row");r.dataset.k=v.id;r.append(el("b",v.bytes+" bytes = "+v.bytes/4+" decimals"),sidEl(v.id),el("small",v.hex_start,"mono"),el("small","= ["+v.first_floats.join(", ")+", ...]","mono"));
    const vec=S.vectors[v.id];if(vec){const bar=el("div",null,"vec"),mx=Math.max(...vec.map(Math.abs));for(let i=0;i<vec.length;i+=4){const q=document.createElement("i"),t=Math.abs(vec[i])/mx;q.style.background=vec[i]>=0?`rgba(108,155,255,${.1+.9*t})`:`rgba(255,107,115,${.1+.9*t})`;bar.append(q)}r.append(bar)}
    r.onmouseenter=()=>hl(v.id,1);r.onmouseleave=()=>hl(v.id,0);d2.append(r)});
  wrap.append(d1,d2);L.append(wrap,el("div","Hover a row: the same id in both drawers is highlighted. The vault has no text, only numbers and the id that points back to the library. That id is the way from a fingerprint back to words.","note"))}
function hl(id,on){document.querySelectorAll(`#l-db .row[data-k="${id}"]`).forEach(e=>e.classList.toggle("hi",!!on))}

// ---------- tabs
document.querySelectorAll(".tab").forEach(t=>t.onclick=()=>openLens(t.dataset.lens));
document.querySelectorAll(".phase").forEach(p=>p.onclick=()=>openLens(p.dataset.lens));
function openLens(n){document.querySelectorAll(".tab").forEach(t=>t.classList.toggle("on",t.dataset.lens===n));["said","gist","memory","db"].forEach(k=>$("l-"+k).classList.toggle("hide",k!==n));if(n==="memory")drawMap();if(n==="db"&&S.points.length)renderDB().catch(()=>{})}
function lock(names,on){document.querySelectorAll(".tab").forEach(t=>{if(names.includes(t.dataset.lens))t.classList.toggle("locked",on)})}

// ---------- process (the natural journey: every phase fills its own panel while it happens)
function phase(n,state,text,pct){const p=$("p-"+n);p.classList.toggle("active",state==="active");p.classList.toggle("done",state==="done");if(text)$("pt-"+n).textContent=text;
  const i=p.querySelector("i");if(pct==null){i.classList.remove("det");i.style.width=""}else{i.classList.add("det");i.style.width=pct+"%"}}
function renderRuns(){const r=$("runs");r.replaceChildren();S.runs.forEach(x=>{const d=el("div",null,"run");d.append(el("b",x.model+" · "+x.seconds+" s"),el("span",x.words+" words · x"+x.rtf+" real time"));r.append(d)})}
function resetView(){Object.assign(S,{segments:[],chunks:[],vectors:{},hits:[],queryXY:null,selected:null,reveal:null});
  renderSaid();renderGist(null);$("l-db").replaceChildren(el("div","After processing you will see the two stores: words in one drawer, numbers in the other, tied by the same id.","note"));
  renderRuns();drawTL();$("reply").classList.add("hide");$("q").value="";updateAsk();
  ["listen","think","remember"].forEach(p=>{phase(p,"")});lock(["gist","memory","db"],false);openLens("said")}
function renderAll(){resetView()}

async function streamTranscribe(onStart,onSeg){
  const r=await fetch("/api/transcribe_stream",{method:"POST",headers:{"Content-Type":"application/json","X-Lab":"1"},body:JSON.stringify({file_id:S.fileId,model:$("wm").value})});
  if(!r.ok||!r.body)throw new Error("Could not start listening");
  const rd=r.body.getReader(),dec=new TextDecoder();let buf="",done=null;
  for(;;){const{value,done:end}=await rd.read();if(end)break;buf+=dec.decode(value,{stream:true});
    let k;while((k=buf.indexOf("\n"))>=0){const line=buf.slice(0,k);buf=buf.slice(k+1);if(!line.trim())continue;const m=JSON.parse(line);
      if(m.type==="start")onStart(m);else if(m.type==="segment")onSeg(m);else if(m.type==="error")throw new Error(m.detail);else if(m.type==="done")done=m}}
  if(!done)throw new Error("Listening stopped before it finished");return done}

$("go").onclick=async()=>{
  if(S.busy||!S.fileId)return;S.busy=true;$("go").disabled=true;const keepRuns=S.runs;resetView();S.runs=keepRuns;renderRuns();
  lock(["gist","memory","db"],true);
  try{
    // 1. LISTENING: the transcript fills in live, like lyrics being loaded
    openLens("said");const L=$("l-said");L.replaceChildren();phase("listen","active","Loading the model and listening to "+$("wm").value+"...",2);let total=0;
    const a=await streamTranscribe(m=>{total=m.duration;S.duration=S.duration||m.duration;phase("listen","active","Listening... ",2)},seg=>{
      S.segments.push(seg);const d=el("div",null,"seg new");d.dataset.i=S.segments.length-1;d.append(el("time",mmss(seg.start_ms)),el("span",seg.text));d.onclick=()=>seek(seg.start_ms,true);L.append(d);L.scrollTop=L.scrollHeight;
      phase("listen","active","Listening... "+S.segments.length+" lines",Math.min(98,Math.round(seg.end_ms/1000/(total||1)*100)));drawTL()});
    S.runs=keepRuns.concat({model:a.model,seconds:a.seconds,words:a.words,rtf:a.rtf});renderRuns();phase("listen","done",a.seconds+" s · "+a.words+" words ("+a.language+")",100);
    // 2. UNDERSTANDING: ideas appear on the timeline, the summary is written in the background
    openLens("gist");lock(["gist"],false);$("l-gist").replaceChildren(el("div","Cutting the words into ideas...","note"),el("div",null,"shimmer"),el("div",null,"shimmer"));
    phase("think","active","Finding the ideas...");const c=await api("/api/chunk",{file_id:S.fileId});S.chunks=c.chunks;renderSaid();drawTL();
    let summaryDone=Promise.resolve();
    if($("lm").value){$("l-gist").replaceChildren(el("div",c.chunks.length+" ideas found (see the coloured bands under the video). Writing the summary with "+$("lm").value+"...","note"),el("div",null,"shimmer"),el("div",null,"shimmer"),el("div",null,"shimmer"));
      phase("think","active",c.chunks.length+" ideas · writing the summary...");
      summaryDone=api("/api/summary",{file_id:S.fileId,model:$("lm").value}).then(r=>{renderGist(r);phase("think","done",c.chunks.length+" ideas · summary in "+r.seconds+" s",100)}).catch(e=>{$("l-gist").replaceChildren(el("div","Summary not available: "+e.message,"note"));phase("think","done",c.chunks.length+" ideas",100)})}
    else{renderGist(null);$("l-gist").replaceChildren(el("div",c.chunks.length+" ideas found. No summary model is available (Ollama is off).","note"));phase("think","done",c.chunks.length+" ideas",100)}
    // 3. REMEMBERING: fingerprints are made, dots appear on the map one by one, then the two stores are shown
    lock(["memory","db"],false);openLens("memory");S.reveal=0;phase("remember","active","Making fingerprints...");
    const e=await api("/api/embed",{file_id:S.fileId});S.vectors={};e.vectors.forEach(v=>S.vectors[v.chunk_id]=v.values);
    await loadMap();const mine=S.points.filter(p=>p.file_id===S.fileId);S.selected=mine.length?mine[0].id:null;
    for(let i=1;i<=mine.length;i++){S.reveal=i;showGlyph(mine[i-1]);phase("remember","active","Placing idea "+i+" of "+mine.length+" on the map",Math.round(i/mine.length*90));await new Promise(r=>setTimeout(r,350))}
    S.reveal=null;phase("remember","active","Writing to the two databases...",95);await renderDB();
    phase("remember","done",e.vectors.length+" fingerprints stored · "+(e.embed_seconds+e.store_seconds).toFixed(2)+" s",100);
    await refreshLibrary();if(remoteOn())await sendToApi({file_id:S.fileId},"the transcript");$("q").focus();
    await summaryDone;
  }catch(err){alert(err.message);["listen","think","remember"].forEach(p=>$("p-"+p).classList.remove("active"))}
  finally{S.busy=false;$("go").disabled=false;refreshLibrary().catch(()=>{})}};

// ---------- ask: retrieve the passages, then write the answer from them
const remoteOn=()=>!!S.remoteUrl&&$("source").value==="api";
async function askApi(q){
  $("reply").classList.remove("hide");const vd=$("verdict"),at=$("answertext"),A=$("answers");
  vd.textContent="Asking your API...";vd.className="chip";at.className="answertext wait";at.textContent="Waiting for "+S.remoteUrl+" (a sleeping instance takes a while)";
  $("sim").textContent="";$("aboutline").textContent="";$("gline").textContent="";$("gline").className="gline";$("how").textContent="";$("how3").classList.add("hide");A.replaceChildren();renderChips([],[]);
  try{const r=await api("/api/remote_ask",{question:q,top_k:3,mode:$("mode").value});
    const lab={EVIDENCE_FOUND:["Found by your API","chip ok"],PARTIAL:["Maybe","chip"],INSUFFICIENT_EVIDENCE:["Not enough evidence","chip bad"]}[r.status]||[r.status,"chip"];
    vd.textContent=lab[0];vd.className=lab[1];at.className="answertext";at.textContent=r.evidence.length?r.evidence[0].excerpt:"Your API found no passage that supports an answer.";
    $("gline").textContent="Search: "+r.mode+(r.fallback?" (the API has no embeddings: keywords only)":"")+" · passages copied from your API, no model wrote them";
    r.evidence.forEach((e,i)=>{const s=e.scores||{},d=el("div",null,"ans"),m=el("div",null,"m");
      m.append(el("span","#"+(i+1)+" · "+e.recording_id+(s.dense!=null?" · similarity "+s.dense:"")+(s.bm25_rank?" · keyword #"+s.bm25_rank:"")+(s.strength?" · "+s.strength:"")));d.append(m,el("div",e.excerpt));A.append(d)});
    if(r.evidence.length&&$("lm").value)await writeApiAnswer(q,r)}
  catch(err){vd.textContent="API error";vd.className="chip bad";at.className="answertext";at.textContent=err.message}}
async function writeApiAnswer(q,r){
  const at=$("answertext"),g=$("gline"),found=r.mode+" search by your API";
  at.className="answertext wait";at.textContent="The local model is reading the passages your API found...";
  try{const w=await api("/api/remote_answer",{question:q,passages:r.evidence.map(e=>e.excerpt),model:$("lm").value,weak:r.status==="PARTIAL"});
    at.className="answertext";at.textContent=w.answer;
    const ok=w.grounding.grounded;g.textContent=found+" · written by "+$("lm").value+" on this computer in "+w.seconds+" s · "+(ok?"names and numbers checked ✓":"⚠ not found in the passages: "+w.grounding.unsupported.join(", "));g.className="gline"+(ok?"":" warnl")}
  catch(err){at.className="answertext";at.textContent=r.evidence[0].excerpt;g.textContent=found+" · "+err.message;g.className="gline warnl"}}
async function sendToApi(body,what){
  $("sent").textContent="Saving "+what+" in your API...";
  try{const r=await api("/api/remote_ingest",body);
    $("sent").textContent="Saved in your API as "+r.recording_id+(r.created?"":" (already there)")+" · "+r.chunks+" chunks, "+r.vectors+" vectors in total";return true}
  catch(e){$("sent").textContent="Not saved in your API: "+e.message;return false}}
$("pastego").onclick=async()=>{const t=$("pastetext").value.trim();if(!t)return;$("pastego").disabled=true;
  if(await sendToApi({text:t},"the text"))$("pastetext").value="";$("pastego").disabled=false};
async function ask(){
  const q=$("q").value.trim();if(!q||$("q").disabled)return;$("askgo").disabled=true;
  if(remoteOn()){try{await askApi(q)}finally{$("askgo").disabled=false}return}
  try{const body={question:q,top_k:3,mode:$("mode").value};if($("scope").value==="this"&&S.fileId)body.file_ids=[S.fileId];
    const r=await api("/api/ask",body);S.hits=r.hits;S.queryXY=r.query_xy;S.queryXYZ=r.query_xyz||r.query_xy.concat(0);S.anim={t0:performance.now()};openLens("memory");
    const lab={EVIDENCE_FOUND:["Found in the recording","ok"],PARTIAL_EVIDENCE:["Maybe","warn"],INSUFFICIENT_EVIDENCE:["Probably not in this recording","bad"]}[r.verdict];
    $("reply").classList.remove("hide");const vd=$("verdict");vd.textContent="Working on it...";vd.className="chip";
    $("sim").textContent="";$("sim").title="";
    const at=$("answertext");at.className="answertext wait";at.textContent="The local model is reading the best passages...";
    $("aboutline").textContent="";$("gline").textContent="";$("gline").className="gline";
    $("how").textContent="Question to fingerprint "+r.embed_seconds+" s · compared with every stored fingerprint in "+r.search_seconds+" s · the matching ids were looked up in SQL to get the words back.";
    const A=$("answers");A.replaceChildren();
    renderHow3(r);renderChips([],r.hits);
    r.hits.forEach(h=>{const d=el("div",null,"ans");d.style.borderLeft="4px solid "+fcol(h.file_id);const m=el("div",null,"m");
      m.append(el("span","#"+h.rank+" · "+fname(h.file_id)+" · idea "+(h.chunk_no+1)+" · "+(h.dense_score!=null?"similarity "+h.dense_score:"no meaning match")+(h.bm25_rank?" · keyword #"+h.bm25_rank:"")+(h.copies>1?" · same passage found in "+h.copies+" copies":"")),el("span","▶ "+mmss(h.start_ms)));d.append(m);
      const mt=el("div",null,"meter");const bar=document.createElement("i");bar.style.width=Math.max(2,Math.min(100,(h.dense_score||0)*100))+"%";mt.append(bar);d.append(mt,el("div",h.text));
      d.onclick=async()=>{if(h.file_id!==S.fileId)await selectFile(h.file_id);S.selected=h.chunk_id;const p=S.points.find(p=>p.id===h.chunk_id);if(p)showGlyph(p);seek(h.start_ms,true)};A.append(d)});
    if(r.hits[0]&&r.hits[0].file_id===S.fileId)seek(r.hits[0].start_ms,false);
    const ids=r.hits.filter(h=>r.verdict==="INSUFFICIENT_EVIDENCE"||(h.dense_score||0)>=r.thresholds.partial||h===r.hits[0]).map(h=>h.chunk_id);
    const abody={question:q,chunk_ids:ids,model:$("lm").value||"qwen3:4b",verdict:r.verdict,best_similarity:r.top_dense_score};if(body.file_ids)abody.file_ids=body.file_ids;
    const w=await api("/api/answer",abody);
    if(w.evidence==="overview"){vd.textContent="Answered from the recording summary";vd.className="chip"}
    else{vd.textContent=lab[0];vd.className="chip "+(lab[1]==="warn"?"":lab[1]);$("sim").textContent="best similarity "+r.top_dense_score;$("sim").title="found ≥ "+r.thresholds.found+" · maybe ≥ "+r.thresholds.partial}
    const ov=w.evidence==="overview",ext=w.by==="extract"&&w.message&&!ov;at.className="answertext"+(ext?" wait":"");at.textContent=ext?w.message:w.answer;
    $("aboutline").textContent=w.about||"";
    const g=$("gline");
    if(w.by==="llm"){const ok=w.grounding.grounded;g.textContent=ok?"every name and number checked against the passages ✓":"⚠ not found in the passages: "+w.grounding.unsupported.join(", ");g.className="gline"+(ok?"":" warnl")}
    else if(ov&&w.message)g.textContent=w.message;
    else if(w.by==="none")g.textContent=w.evidence==="overview"?"No summary could be written.":"No model call. "+(w.detail||"");
    renderChips(w.used,r.hits);
    $("how").textContent+=" Answer written by "+(w.by==="llm"?$("lm").value:"nobody (no summary model)")+" in "+w.seconds+" s."}
  catch(e){alert(e.message)}finally{$("askgo").disabled=false}}
function renderChips(used,hits){
  const box=$("bchips"),open=$("chipopen");box.replaceChildren();open.replaceChildren();
  used.forEach(u=>{if(u.kind==="summary"){const b=el("button","summary · "+u.short+(u.copies>1?" ×"+u.copies:""),"pchip");b.type="button";b.title="Summary of "+u.name;b.setAttribute("aria-expanded","false");
      const pop=el("div",null,"pop");pop.hidden=true;pop.style.setProperty("--c",fcol(u.file_id));pop.append(el("div",u.text||"(no summary)"));if(u.copies>1)pop.append(el("small","same text found in "+u.copies+" files","dupnote"));
      b.onclick=()=>{const o=pop.hidden;pop.hidden=!o;b.setAttribute("aria-expanded",String(o))};box.append(b);open.append(pop);return}
    const h=hits.find(x=>x.chunk_id===u.chunk_id)||{},sc=h.dense_score!=null?h.dense_score:h.score;
    const b=el("button","idea "+(u.chunk_no+1)+(sc!=null?" · "+sc:"")+" · "+sid(u.chunk_id)+(h.copies>1?" ×"+h.copies:""),"pchip");
    b.type="button";b.title="chunk id "+u.chunk_id;b.setAttribute("aria-expanded","false");
    const pop=el("div",null,"pop");pop.hidden=true;pop.style.setProperty("--c",fcol(u.file_id));pop.append(el("div",u.text));
    pop.append(el("small",fname(u.file_id)+" · idea "+(u.chunk_no+1)+(h.copies>1?" · same passage found in "+h.copies+" copies":""),h.copies>1?"dupnote":null));
    b.onclick=()=>{const o=pop.hidden;pop.hidden=!o;b.setAttribute("aria-expanded",String(o))};
    box.append(b);open.append(pop)});
  $("based").classList.toggle("hide",!used.length)}
$("howfound").addEventListener("toggle",()=>{if($("howfound").open&&!$("how3").classList.contains("hide"))drawH3Lines()});
$("askgo").onclick=ask;$("q").addEventListener("keydown",e=>{if(e.key==="Enter")ask()});
$("reset").onclick=async()=>{if(!confirm("Clear EVERYTHING (all files in the library, texts, summaries, vectors and database rows of this demo) so you can start again?"))return;
  await api("/api/reset",{});video.removeAttribute("src");video.load();$("empty").classList.remove("hide");Object.assign(S,{fileId:null,blob:null,peaks:null,duration:0,runs:[],points:[],lib:[]});S.cmp.clear();$("file").value="";$("go").disabled=true;resetView();$("cmpres").classList.add("hide");await refreshLibrary()};

// ---------- library: every stored file (read from the server, so it survives a reload)
const SVGNS="http://www.w3.org/2000/svg";
async function refreshLibrary(){
  S.lib=(await api("/api/library")).files;const ok=new Set(S.lib.filter(f=>f.steps.embedded).map(f=>f.file_id));
  [...S.cmp].forEach(f=>{if(!ok.has(f))S.cmp.delete(f)});renderLibrary();updateAsk()}
function renderLibrary(){
  const L=$("libl");L.replaceChildren();
  if(!S.lib.length){L.append(el("div","Nothing stored yet. Add a recording to start.","note"));$("libsum").textContent="Files you add stay stored on this computer until you remove them.";updateCmp();return}
  $("libsum").textContent=S.lib.length+" file"+(S.lib.length>1?"s":"")+" stored · click one to open it · tick remembered files to compare them";
  S.lib.forEach(f=>{const r=el("div",null,"lrow"+(f.file_id===S.fileId?" cur":""));r.style.setProperty("--c",fcol(f.file_id));
    const cb=document.createElement("input");cb.type="checkbox";cb.disabled=!f.steps.embedded;cb.checked=S.cmp.has(f.file_id);cb.title=f.steps.embedded?"Include in the comparison":"Finish processing this file to compare it";
    cb.onclick=e=>e.stopPropagation();cb.onchange=()=>{cb.checked?S.cmp.add(f.file_id):S.cmp.delete(f.file_id);updateCmp()};
    const st=f.steps,chips=el("span",(st.transcribed?"words ✓ ":"words – ")+(st.chunked?"ideas ✓ ":"ideas – ")+(st.embedded?"remembered ✓":(f.embedded_with&&f.embedded_with.length&&act?"not embedded with "+act.label:"remembered –")),"chip"+(st.embedded?" ok":""));
    const meta=el("span",(f.duration_s?mmss(f.duration_s*1000)+" · ":"")+f.chunks+" chunks · "+f.vectors+" vectors"+(f.bytes?" · "+(f.bytes/1048576).toFixed(1)+" MB":""),"meta");
    const act=S.emb?S.emb.list.find(e=>e.key===S.emb.key):null,short=k=>((S.emb&&S.emb.list.find(e=>e.key===k))||{label:k}).label;
    const withs=el("span","embedded with: "+(f.embedded_with&&f.embedded_with.length?f.embedded_with.map(short).join(", "):"none"),"meta");
    let em=null;if(act&&st.transcribed&&!st.embedded){em=el("button","Embed with "+act.label,"ghost sm");em.title="Re-cut this file for "+act.label+" and store it in that model's own index (the other models are untouched)";em.onclick=e=>{e.stopPropagation();embedActive(f)}}
    const rm=el("button","Remove","ghost sm");rm.onclick=e=>{e.stopPropagation();removeFile(f)};
    r.append(cb,el("span",f.name,"nm"),meta,chips,withs);if(f.duplicate_of){const dc=el("span","duplicate of "+f.duplicate_of.name+"; remove one","chip dupchip");dc.title="This file has the same text as "+f.duplicate_of.name+" ("+f.duplicate_of.file_id+")";r.append(dc)}if(em)r.append(em);r.append(rm);r.onclick=()=>selectFile(f.file_id);L.append(r)});
  updateCmp()}
function updateAsk(){const any=remoteOn()||S.lib.some(f=>f.steps.embedded);$("askbox").classList.toggle("hide",!any);$("q").disabled=!any;$("askgo").disabled=!any}
function updateCmp(){$("cmpsel").textContent=S.cmp.size+" selected";$("cmpgo").disabled=S.cmp.size<2}
async function removeFile(f){
  if(S.busy)return;if(!confirm("Remove \""+f.name+"\" and everything stored from it (text, chunks, vectors)? The other files stay."))return;
  try{await api("/api/remove",{file_id:f.file_id});S.cmp.delete(f.file_id);
    if(S.fileId===f.file_id){Object.assign(S,{fileId:null,blob:null,peaks:null,duration:0});video.removeAttribute("src");video.load();$("empty").classList.remove("hide");$("go").disabled=true;resetView()}
    await loadMap();await refreshLibrary();drawMap()}catch(e){alert(e.message)}}
async function selectFile(fid){
  if(S.busy)return;
  try{const d=await api("/api/file/"+fid);
    S.fileId=fid;S.blob=null;S.peaks=null;video.src="/api/media/"+fid;$("empty").classList.add("hide");resetView();
    S.segments=d.segments;S.chunks=d.chunks;S.vectors=d.vectors;S.duration=d.duration_s||0;
    const f=S.lib.find(x=>x.file_id===fid)||{steps:{}};
    renderSaid();renderGist(d.summary?{summary:d.summary}:null);
    if(f.steps.transcribed)phase("listen","done",d.segments.length+" lines"+(d.language?" ("+d.language+")":""),100);
    if(f.steps.chunked)phase("think","done",d.chunks.length+" ideas",100);
    if(f.steps.embedded)phase("remember","done",d.chunks.length+" fingerprints stored",100);
    $("go").disabled=false;$("go").textContent=f.steps.transcribed?"Process again":"Process it";
    S.selected=(S.points.find(p=>p.file_id===fid)||{}).id||null;
    fetch("/api/media/"+fid).then(r=>r.blob()).then(decodePeaks).catch(()=>{});
    renderLibrary();drawTL();openLens(f.steps.embedded?"memory":"said");if(f.steps.embedded&&S.points.some(p=>p.file_id===fid))renderDB().catch(()=>{})}
  catch(e){alert(e.message)}}
document.querySelectorAll(".vtab").forEach(b=>b.onclick=()=>{document.querySelectorAll(".vtab").forEach(x=>x.classList.toggle("on",x===b));
  $("v-process").classList.toggle("hide",b.dataset.view!=="process");$("v-compare").classList.toggle("hide",b.dataset.view!=="compare");$("v-flow").classList.toggle("hide",b.dataset.view!=="flow");$("v-pilot").classList.toggle("hide",b.dataset.view!=="pilot");$("v-exp").classList.toggle("hide",b.dataset.view!=="exp");if(b.dataset.view==="exp"&&window.expOpen)window.expOpen();if(b.dataset.view==="pilot")pilotOpenTab();if(b.dataset.view==="compare")drawCmap()});
document.querySelectorAll("#v-flow .fb").forEach(b=>{const t=()=>{$("flownote").textContent=b.dataset.note||""};b.title=b.dataset.note||"";b.onmouseenter=t;b.onfocus=t});
(()=>{
const $=id=>document.getElementById(id),tl=$("flowtl");if(!tl)return;
const reduce=matchMedia("(prefers-reduced-motion: reduce)");
const boxes=[...tl.querySelectorAll(".fb[data-step]")];
const st3=$("st3");st3.dataset.path="whisper";
let idx=-1,running=false,paused=false,timer=null;
function clearAll(){boxes.forEach(b=>{b.classList.remove("playing","wk-cur");const c=b.querySelector(".bcap");if(c)c.textContent=""})}
function playBox(b){boxes.forEach(x=>{x.classList.remove("playing","wk-cur");const c=x.querySelector(".bcap");if(c&&x!==b)c.textContent=""});
  void b.offsetWidth;b.classList.add("playing","wk-cur");b.querySelector(".bcap").textContent=b.dataset.cap||"";
  const n=$("flownote");if(n)n.textContent=b.dataset.note||""}
function buttons(){$("pa-play").disabled=running;$("pa-pause").disabled=!running;$("pa-stop").disabled=!running;$("pa-pause").textContent=paused?"Resume":"Pause"}
function next(){clearTimeout(timer);if(!running||paused)return;idx++;
  if(idx>=boxes.length){stop(true);return}
  const b=boxes[idx];playBox(b);b.scrollIntoView({behavior:reduce.matches?"auto":"smooth",block:"center"});
  timer=setTimeout(next,4500)}
function stop(keep){running=false;paused=false;clearTimeout(timer);tl.classList.remove("wkon");if(!keep)clearAll();idx=-1;buttons()}
$("pa-play").onclick=()=>{clearAll();running=true;paused=false;idx=-1;tl.classList.add("wkon");buttons();next()};
$("pa-pause").onclick=()=>{if(!running)return;paused=!paused;buttons();if(!paused){timer=setTimeout(next,300)}else clearTimeout(timer)};
$("pa-stop").onclick=()=>stop(false);
boxes.forEach(b=>{
  b.addEventListener("click",e=>{if(e.target.closest("select,label,button,a"))return;if(running)stop(true);playBox(b)});
  b.addEventListener("keydown",e=>{if(e.target===b&&(e.key==="Enter"||e.key===" ")){e.preventDefault();if(running)stop(true);playBox(b)}})});
$("wk-path").onchange=()=>{st3.dataset.path=$("wk-path").value;playBox(st3)};
buttons();
})();

// ---------- compare view
let C=null;
$("cmpgo").onclick=async()=>{
  const ids=S.lib.filter(f=>S.cmp.has(f.file_id)).map(f=>f.file_id);if(ids.length<2)return;$("cmpgo").disabled=true;
  try{C=await api("/api/compare",{file_ids:ids});C.hi=null;renderCompare()}catch(e){alert(e.message)}finally{updateCmp()}};
function renderCompare(){
  $("cmphint").classList.add("hide");$("cmpres").classList.remove("hide");
  const b=$("cmpbanner");b.textContent=C.message+" (link threshold "+C.threshold+", provisional)";b.className="banner "+(C.verdict==="SHARED_TOPICS"?"ok":"none");
  const lg=$("cmplegend");lg.replaceChildren();C.files.forEach(f=>{const s=el("span");const sw=el("span",null,"sw");sw.style.background=fcol(f.file_id);s.append(sw,f.name);lg.append(s)});
  const cards=$("cmpcards");cards.replaceChildren();
  C.files.forEach(f=>{const c=el("div",null,"fcard");c.style.setProperty("--c",fcol(f.file_id));
    c.append(el("b",f.name),el("span",f.chunks+" ideas"+(f.duration_s?" · "+mmss(f.duration_s*1000):"")),el("div",f.summary?f.summary:"No summary saved for this file (it was processed without a summary model).","note"));cards.append(c)});
  const ov=$("cmpover");ov.replaceChildren();
  C.overlap.forEach(o=>{ov.append(el("div",fname(o.files[0])+" ↔ "+fname(o.files[1])+": "+Math.round(o.score*100)+"% of ideas have a close match in the other file ("+(o.linked_a+o.linked_b)+" of "+(o.chunks_a+o.chunks_b)+")","note"))});
  const kw=$("cmpkw");kw.replaceChildren();
  if(!C.keywords.length)kw.append(el("div","No word appears in more than one file.","note"));
  C.keywords.forEach(k=>kw.append(el("span",k.term+" "+C.files.filter(f=>k.per_file[f.file_id]).map(f=>"×"+k.per_file[f.file_id]).join(" / "),"chip")," "));
  if(C.keywords.length)kw.append(el("div","Shared words are not the same as shared topics: only the linked ideas below say two passages mean the same thing.","note"));
  const pr=$("cmppairs");pr.replaceChildren();
  if(!C.pairs.length)pr.append(el("div","No clear overlap: nothing to link.","note"));
  const order=f=>C.files.findIndex(x=>x.file_id===f);
  C.pairs.forEach((p,i)=>{let [a,b]=p.a.file_id===p.b.file_id||order(p.a.file_id)<=order(p.b.file_id)?[p.a,p.b]:[p.b,p.a];
    const side=x=>{const d=el("div",null,"pside");d.style.setProperty("--c",fcol(x.file_id));d.append(el("small",fname(x.file_id)+" · idea "+(x.chunk_no+1)+" · "+mmss(x.start_ms||0)),el("div",x.text));return d};
    const mid=el("div",null,"pmid");mid.append(el("b",p.similarity),el("span","similarity"));
    const row=el("div",null,"pairrow");row.append(side(a),mid,side(b));row.onmouseenter=()=>{C.hi=i;drawCmap()};row.onmouseleave=()=>{C.hi=null;drawCmap()};pr.append(row)});
  drawCmap()}
const VC=newView($("cmap"),380,$("cmapctl"));VC.redraw=()=>drawCmap();
VC.onPick=m=>{$("cmapinfo").textContent=fname(m.p.file_id)+" · idea "+(m.p.chunk_no+1)+" · \""+m.p.preview+"...\""};
function drawCmap(){
  if(!C||$("cmpres").classList.contains("hide"))return;const P=C.points;if(!P.length||!VC.cv.clientWidth)return;
  const linked=new Set();
  render3d(VC,{pts:P,axes:varLabels(C.variance),
    under:(g,pos)=>{const at={};pos.forEach(m=>at[m.p.id]=m);
      C.pairs.forEach((q,i)=>{const a=at[q.a.chunk_id],b=at[q.b.chunk_id];if(!a||!b)return;linked.add(q.a.chunk_id);linked.add(q.b.chunk_id);
        g.strokeStyle=C.hi===i?css("--ok"):css("--accent");g.globalAlpha=(C.hi===i?1:.3+.5*q.similarity)*Math.min(a.a,b.a);g.lineWidth=C.hi===i?3.5:1.8;g.beginPath();g.moveTo(a.x,a.y);g.lineTo(b.x,b.y);g.stroke();g.globalAlpha=1})},
    dot:(g,m)=>{const l=linked.has(m.p.id);g.globalAlpha=m.a;g.fillStyle=fcol(m.p.file_id);g.beginPath();g.arc(m.x,m.y,(l?8:5)*m.s,0,6.3);g.fill();
      if(l){g.strokeStyle=css("--ink");g.lineWidth=2;g.stroke()}g.globalAlpha=1}});
  setText($("cmapvar"),varNote(VC,C.variance))}

// ---------- how this answer was found: three ranked lists, the same passage joined across them
function renderHow3(r){
  const box=$("how3");box.replaceChildren();box.classList.remove("hide");
  const cols=[["dense","Meaning (vector similarity)"],["keyword","Keywords (BM25)"],["hybrid","Fused (RRF: both lists)"]];
  const wrap=el("div",null,"h3cols");
  cols.forEach(([k,title])=>{const c=el("div",null,"h3col"+(k===r.mode?" used":""));c.append(el("h4",title));
    if(!r.columns[k].length)c.append(el("div",k==="keyword"?"No passage contains the question's words.":"Nothing found.","note"));
    r.columns[k].forEach(x=>{const d=el("div",null,"h3item");d.dataset.k=x.chunk_id;d.dataset.col=k;d.style.setProperty("--c",fcol(x.file_id));
      d.append(el("span",(k==="dense"?"cosine ":k==="keyword"?"BM25 ":"RRF ")+x.score,"sim"),el("b","#"+x.rank+" · "+fname(x.file_id)+" · idea "+(x.chunk_no+1)),el("div",x.preview+"..."),el("small",x.copies>1?"same passage found in "+x.copies+" copies":"","dupnote"));
      d.onmouseenter=()=>h3hl(x.chunk_id,1);d.onmouseleave=()=>h3hl(x.chunk_id,0);c.append(d)});
    wrap.append(c)});
  const svg=document.createElementNS(SVGNS,"svg");svg.setAttribute("class","h3svg");svg.id="h3svg";
  box.append(el("div","How this answer was found. Each list ranks the stored passages its own way; a line joins the same passage across lists. Hybrid keeps passages both lists like, and finds exact words the meaning search can miss.","note"),wrap,svg);
  requestAnimationFrame(drawH3Lines)}
function h3hl(id,on){document.querySelectorAll(`.h3item[data-k="${id}"]`).forEach(e=>e.classList.toggle("hi",!!on))}
function drawH3Lines(){
  const box=$("how3"),svg=$("h3svg"),wrap=box.querySelector(".h3cols");if(!svg||!wrap)return;svg.replaceChildren();const o=box.getBoundingClientRect();
  const by={};box.querySelectorAll(".h3item").forEach(e=>{(by[e.dataset.k]=by[e.dataset.k]||{})[e.dataset.col]=e});
  const link=(a,b,id)=>{const ra=a.getBoundingClientRect(),rb=b.getBoundingClientRect(),x1=ra.right-o.left,y1=ra.top+ra.height/2-o.top,x2=rb.left-o.left,y2=rb.top+rb.height/2-o.top;
    const p=document.createElementNS(SVGNS,"path");p.setAttribute("d",`M${x1},${y1} C${x1+40},${y1} ${x2-40},${y2} ${x2},${y2}`);p.setAttribute("fill","none");
    p.setAttribute("stroke",a.style.getPropertyValue("--c")||"#888");p.setAttribute("stroke-width","2.5");p.setAttribute("opacity",".65");svg.append(p)};
  Object.entries(by).forEach(([id,c])=>{if(c.dense&&c.keyword)link(c.dense,c.keyword,id);if(c.keyword&&c.hybrid)link(c.keyword,c.hybrid,id);if(c.dense&&c.hybrid&&!c.keyword)link(c.dense,c.hybrid,id)})}

const embLabel=e=>e.label+" · "+e.dims+"-d · "+e.language+" · "+(e.cached?"local":e.note);
function showEmbedders(list,key){S.emb={key,list};const sel=$("em");sel.replaceChildren();
  list.forEach(e=>{const o=new Option(embLabel(e),e.key);o.disabled=!e.cached;if(!e.cached)o.title=e.label+" is "+e.note;sel.append(o)});sel.value=key;
  const a=list.find(e=>e.key===key);$("flow-emb").textContent=a?"Active model: "+a.label+" · "+a.dims+"-d":"";{const w=$("wk-model");if(w)w.textContent=a?"Model: "+a.label+" · "+a.dims+" numbers per piece":"Model: shown when the Lab server answers"}
  $("mapinfo").textContent="Each dot is a piece of the conversation placed by its meaning: close dots talk about similar things (in 3-D, drag to rotate; nearer dots look bigger). Click a dot to hear it. The ring is that piece's fingerprint"+(a?" ("+a.dims+" numbers with "+a.label+")":"")+"."}
$("em").onchange=async()=>{
  const want=$("em").value,prev=S.emb.key;if(S.busy){$("em").value=prev;return}
  try{await api("/api/embedder",{key:want});showEmbedders(S.emb.list,want);
    Object.assign(S,{hits:[],queryXY:null,queryXYZ:null,vectors:{},selected:null});$("reply").classList.add("hide");$("how3").classList.add("hide");
    await refreshLibrary();await loadMap();drawMap();drawTL();
    if(S.fileId)await selectFile(S.fileId);
    if(!$("l-db").classList.contains("hide")&&S.points.length)renderDB().catch(()=>{})}
  catch(e){alert(e.message);$("em").value=prev}};
async function embedActive(f){
  if(S.busy)return;S.busy=true;
  try{await api("/api/chunk",{file_id:f.file_id});await api("/api/embed",{file_id:f.file_id});await loadMap();await refreshLibrary();drawMap()}
  catch(e){alert(e.message)}finally{S.busy=false}}

// ---------- Pilot recording view (read-only; opened by ?recording=<id>&chunks=30,31&q=<text>)
const PL={id:null,loaded:false};
function plMeta(rows){const d=$("pl-meta");d.replaceChildren();rows.forEach(([k,v])=>{d.append(el("dt",k),el("dd",v==null||v===""?"-":String(v)))})}
async function pilotList(){
  try{const r=await api("/api/pilot/recordings");PL.loaded=true;const box=$("pl-list");box.replaceChildren();
    if(!r.configured){$("pl-count").textContent="";box.append(el("div",r.message,"note"));return}
    $("pl-count").textContent=r.total+" recording"+(r.total===1?"":"s")+(r.total>r.recordings.length?" (newest "+r.recordings.length+")":"");
    if(!r.recordings.length)box.append(el("div","The pilot database has no recordings yet.","note"));
    r.recordings.forEach(x=>{const b=el("button",null,"pli ghost"+(x.recording_id===PL.id?" on":""));b.type="button";
      b.append(el("span",x.short_id+(x.start_time_utc?"  ·  "+x.start_time_utc.slice(0,10):"")),el("span",x.chunks+" chunks"+(x.has_video?" · video":""),"tag"));
      b.onclick=()=>pilotShow(x.recording_id,[],"");box.append(b)})}
  catch(e){$("pl-list").replaceChildren(el("div",e.message,"note"))}}
async function pilotShow(id,chunks,q){
  PL.id=id;const msg=$("pl-msg"),vd=$("pl-video"),cb=$("pl-chunks");
  msg.textContent="Loading...";cb.classList.add("hide");vd.classList.add("hide");vd.removeAttribute("src");vd.load();$("pl-vnote").textContent="";plMeta([]);
  $("pl-q").textContent=q?"Your question: "+q:"";
  document.querySelectorAll("#pl-list .pli").forEach(b=>b.classList.remove("on"));
  try{const qs=chunks.length?"?chunks="+chunks.join(","):"";
    const r=await api("/api/pilot/recording/"+encodeURIComponent(id)+qs);
    msg.textContent="Recording "+r.short_id;
    plMeta([["Meeting key",r.meeting_key],["Start (UTC)",r.start_time_utc],["Duration",r.duration],["Transcript origin",r.transcript_origin],
      ["Language",r.language],["Chunks",r.chunks.length],["Cited chunks",r.highlight.length?r.highlight.join(", "):"none"]]);
    if(r.has_video){vd.src=r.video_url;vd.classList.remove("hide")}else $("pl-vnote").textContent=r.video_note||"";
    cb.replaceChildren();
    if(!r.chunks.length)cb.append(el("div","This recording has no transcript chunks yet.","note"));
    let first=null;
    r.chunks.forEach(c=>{const d=el("div",null,"plc"+(c.cited?" cited":""));d.dataset.chunk=c.chunk_no;
      const h=el("small","Chunk "+c.chunk_no+(c.cited?" (cited)":"")+"  ");
      if(c.start_ms!=null){const t=el("span",mmss(c.start_ms)+(c.end_ms!=null?" - "+mmss(c.end_ms):""),r.has_video?"seek":"");
        if(r.has_video)t.onclick=()=>{vd.currentTime=c.start_ms/1000;vd.scrollIntoView({block:"nearest"})};h.append(t)}
      d.append(h,el("div",c.body));cb.append(d);if(c.cited&&!first)first=d});
    cb.classList.remove("hide");
    if(first)first.scrollIntoView({block:"center"})}
  catch(e){msg.textContent=e.message;cb.classList.add("hide")}
  pilotList()}
function pilotOpenTab(){if(!PL.loaded)pilotList()}
(()=>{const p=new URLSearchParams(location.search),id=p.get("recording");if(!id)return;
  const nums=(p.get("chunks")||"").split(",").filter(x=>/^\d{1,6}$/.test(x)).slice(0,50).map(Number);
  $("tab-pilot").click();pilotShow(id,nums,(p.get("q")||"").slice(0,500))})();
(async()=>{
  const o=await api("/api/options");showEmbedders(o.embedders,o.embedder);$("dir").textContent="Stored only on this computer: "+o.dir;
  o.whisper.forEach(m=>$("wm").append(new Option(m.name+(m.cached?"":" (downloads)"),m.name)));$("wm").value="small";
  if(o.llm.available&&o.llm.models.length)o.llm.models.forEach(m=>$("lm").append(new Option(m,m)));else $("lm").append(new Option("no summary (Ollama off)",""));
  loop();animMap();
  await refreshLibrary();await loadMap();drawMap();
  S.remoteUrl=(await api("/api/remote")).url;
  if(S.remoteUrl){$("source").classList.remove("hide");$("source").onchange=()=>{$("scope").classList.toggle("hide",remoteOn());$("paste").classList.toggle("hide",!remoteOn());$("sent").textContent="";$("reply").classList.add("hide");$("answers").replaceChildren();updateAsk()};$("source").onchange()}
})().catch(e=>alert(e.message));

/* Experiments tab: reads data/experiments.json (static numbers). One block per stage, each with a small illustration (invented text) and a metrics table. */
(function(){
  const $e=id=>document.getElementById(id);
  const BADGE={winner:["WINNER","winner"],kept:["OFF","kept"],no_gain:["NO GAIN","nogain"],replaced:["REPLACED","nogain"],baseline:["IN PRODUCTION","base"]};
  let data=null,loading=false,cur=null,timers=[];
  const reduced=()=>window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
  function clearTimers(){timers.forEach(clearTimeout);timers=[]}
  function fmt(m){if(!m)return "-";if(m.text)return m.text;if("value" in m)return String(m.value);
    const t="tuning" in m?String(m.tuning):"-",n="new" in m?String(m.new):"-";return t+" / "+n}
  function table(dec){
    if(!dec.columns.length)return null;
    const t=el("table","exptable");t.appendChild(el("caption",null,"Numbers: tuning set / new set (a dash means not measured)"));
    const hr=el("tr");hr.appendChild(el("th",null,"Option"));dec.columns.forEach(c=>hr.appendChild(el("th",null,c.label)));
    const th=el("thead");th.appendChild(hr);t.appendChild(th);const tb=el("tbody");
    dec.options.forEach(o=>{const r=el("tr","row-"+o.status);r.appendChild(el("th",null,o.name));dec.columns.forEach(c=>r.appendChild(el("td",null,fmt(o.metrics[c.key]))));tb.appendChild(r)});
    t.appendChild(tb);const w=el("div","exptablew");w.appendChild(t);return w}
  function badge(status){const b=BADGE[status]||[status,"nogain"];return el("span","badge b-"+b[1],(status==="winner"?"✓ ":"")+b[0])}
  function vbars(seed,n,cls){const w=el("div","vbars"+(cls?" "+cls:""));w.setAttribute("aria-hidden","true");
    for(let i=0;i<n;i++){const v=Math.abs(Math.sin((i+1)*(seed*0.37+1.3)+seed))*0.8+0.15;const b=el("span","vbar");b.style.setProperty("--h",Math.round(v*100)+"%");b.style.setProperty("--i",i);w.appendChild(b)}return w}
  function seedOf(s){let h=7;for(let i=0;i<s.length;i++)h=(h*31+s.charCodeAt(i))%997;return h/97}

  /* ---------- Chunking: one invented paragraph cut four ways (illustration, not real tokenisation) ---------- */
  const SENT=["The team reviewed the new pricing plan.","Three tiers were proposed for small shops.","The starter tier costs less than last year.","Support hours stay the same for every tier.",
    "Next, the group talked about the launch date.","Marketing wants to announce it in March.","Design still owes two banner drafts.","A final check is planned for next week."];
  const wc=s=>s.split(" ").length;
  function cutWords(n){const out=[];let cur=[],pos=0;SENT.forEach((s,si)=>s.split(" ").forEach((w,wi,a)=>{cur.push({t:w,end:wi===a.length-1});if(cur.length===n){out.push(cur);cur=[]}}));if(cur.length)out.push(cur);
    return out.map((c,i)=>({parts:[{t:c.map(x=>x.t).join(" ")}],midCut:i<out.length-1&&!c[c.length-1].end}))}
  function cutTokens(limit){const out=[];let i=0,prev=-1;
    while(i<SENT.length){const idx=[];let n=0;if(prev>=0){idx.push(prev);n+=wc(SENT[prev])}
      let added=0;while(i<SENT.length&&(added===0||n+wc(SENT[i])<=limit)){idx.push(i);n+=wc(SENT[i]);i++;added++}
      out.push(idx.map((k,j)=>({t:SENT[k],ov:j===0&&prev>=0})));prev=idx[idx.length-1]}
    return out.map(c=>({parts:c}))}
  function cutTurns(min){const out=[];let cur=[],n=0;SENT.forEach(s=>{cur.push({t:s,line:true});n+=wc(s);if(n>=min){out.push(cur);cur=[];n=0}});if(cur.length)out.push(cur);return out.map(c=>({parts:c}))}
  function cutSemantic(){const topic=s=>/pric|tier|cost|support/i.test(s)?0:1;const out=[];let cur=[];
    SENT.forEach((s,i)=>{if(i&&topic(s)!==topic(SENT[i-1])){out.push(cur);cur=[]}cur.push({t:s})});if(cur.length)out.push(cur);return out.map(c=>({parts:c}))}
  const CHUNK_ROWS=[["Words","Cuts every 12 words, even mid-sentence",()=>cutWords(12)],["Tokens","Whole sentences up to a size; the last sentence repeats (hatched)",()=>cutTokens(24)],
    ["Turns","Cuts fall between lines; short lines are merged",()=>cutTurns(14)],["Semantic","Cuts where the topic changes",()=>cutSemantic()]];
  const HUES=[210,30,140,285,50,350,180,100];
  function chunkVisual(){
    const box=el("div","expvis");box.appendChild(el("p","expcap","One invented paragraph, cut four ways. Each colour = one chunk. Illustration only (simple rules, not real tokenisation)."));
    CHUNK_ROWS.forEach(([name,hint,fn])=>{
      const chunks=fn(),row=el("div","chrow"),lab=el("div","chlab");lab.appendChild(el("b",null,name));lab.appendChild(el("small",null,hint));row.appendChild(lab);
      const turns=name==="Turns",strip=el("div","chstrip"+(turns?" lines":""));
      const mid=chunks.filter(c=>c.midCut).length;
      strip.setAttribute("role","img");strip.setAttribute("aria-label",name+": "+chunks.length+" chunks"+(mid?", "+mid+" cuts fall mid-sentence":""));
      chunks.forEach((c,ci)=>{const hue=name==="Semantic"?HUES[ci%2]:HUES[ci%HUES.length];
        c.parts.forEach(p=>{const s=el("span","seg"+(p.ov?" ov":"")+(p.line?" ln":""),p.t+" ");s.style.setProperty("--h",hue);if(p.ov)s.title="Repeated from the previous chunk (overlap)";strip.appendChild(s)});
        if(c.midCut){const m=el("span","cutmark","✂");m.title="Cut in the middle of a sentence";strip.appendChild(m)}});
      row.appendChild(strip);box.appendChild(row)});
    return box}

  /* ---------- Embedding: chunk text -> model box -> vector (row of bars) ---------- */
  function embFlow(o){
    const f=el("div","embflow");f.setAttribute("role","img");f.setAttribute("aria-label","Chunk text goes into "+o.name+", which makes a vector");
    f.appendChild(el("div","embtxt","The starter tier costs less than last year."));f.appendChild(el("span","expto","→")).setAttribute("aria-hidden","true");
    f.appendChild(el("div","embmodel",o.name));f.appendChild(el("span","expto","→")).setAttribute("aria-hidden","true");
    const v=el("div","embvec");v.appendChild(vbars(seedOf(o.id),16));v.appendChild(el("small",null,"vector"));f.appendChild(v);return f}

  /* ---------- Search: one question, two result lists ---------- */
  function searchVisual(){
    const box=el("div","expvis");box.appendChild(el("p","expcap","Question: \"How much does the starter tier cost?\" (invented passages, illustration)"));
    const g=el("div","srgrid");
    [["Keywords only",[["Tier names are printed on the poster.",0],["The cost center audit is due in May.",0],["The starter tier costs less than last year.",1]]],
     ["Meaning only",[["The starter plan is cheaper than before.",1],["Pricing was discussed in the budget meeting.",0],["The starter tier costs less than last year.",1]]],
     ["Keywords + meaning",[["The starter tier costs less than last year.",1],["The starter plan is cheaper than before.",1],["Tier names are printed on the poster.",0]]]].forEach(([t,items])=>{
      const c=el("div","srlist");c.appendChild(el("b",null,t));const ol=el("ol");
      items.forEach(([x,ok])=>{const li=el("li",ok?"hit":null);li.appendChild(document.createTextNode(x+" "));if(ok)li.appendChild(el("span","tag","relevant"));ol.appendChild(li)});c.appendChild(ol);g.appendChild(c)});
    box.appendChild(g);return box}

  /* ---------- Evidence gate: blocks ranked by RRF, each tagged by its cosine score ---------- */
  function gateVisual(){
    const box=el("div","expvis");
    box.appendChild(el("p","expcap","Passages are ranked by RRF (best on top). The gate then tags each one by its cosine score: strong, weak, or too weak. No strong passage = \"not enough evidence\"."));
    const NEW=[0.50,0.35],OLD=[0.55,0.40],MAXR=0.035;
    const tag=(c,t)=>c>=t[0]?["STRONG","b-winner"]:c>=t[1]?["WEAK","b-kept"]:["TOO WEAK","b-nogain"];
    [["The launch date moved to the second week of March.",0.0323,0.44],["Marketing wants to announce it in March.",0.0318,0.58],["A final check is planned for next week.",0.0159,0.37],["Design still owes two banner drafts.",0.0154,0.29]].forEach(([txt,rrf,cos],i)=>{
      const r=el("div","gateblk r"+(i+1));r.style.marginLeft=(i*10)+"px";
      r.appendChild(el("span","gaterank",String(i+1)));
      const m=el("div","gatemain");m.appendChild(el("span","gatetxt",txt));
      const tr=el("div","gatetrack");tr.setAttribute("aria-hidden","true");const bar=el("div","gatebar");bar.style.width=(cos*100)+"%";tr.appendChild(bar);
      NEW.forEach((t,k)=>{const l=el("i","gateline "+(k?"weak":"strong"));l.style.left=(t*100)+"%";tr.appendChild(l)});
      OLD.forEach(t=>{const l=el("i","gateline old");l.style.left=(t*100)+"%";tr.appendChild(l)});
      m.appendChild(tr);const a=tag(cos,NEW),line=el("div","gatetags");line.appendChild(el("span","badge "+a[1],a[0]));
      line.appendChild(el("small",null,"cosine "+cos.toFixed(2)+" · old thresholds: "+tag(cos,OLD)[0]));m.appendChild(line);r.appendChild(m);
      const rr=el("div","gaterrf");rr.appendChild(el("small",null,"RRF "+rrf.toFixed(4)));const rw=el("span","rrbarw");const rb=el("span","rrbar");rb.style.width=(rrf/MAXR*100)+"%";rw.appendChild(rb);rr.appendChild(rw);r.appendChild(rr);
      box.appendChild(r)});
    box.appendChild(el("p","expcap","Lines on the cosine bar: strong 0.50, weak 0.35 (dashed: old 0.55 / 0.40). Final answer lists strong passages first."));return box}

  /* ---------- Reranker: passages re-order by score (CSS transform transitions) ---------- */
  function rerankVisual(){
    const box=el("div","expvis");
    box.appendChild(el("p","expcap","The reranker reads the question and each passage together and re-orders them by how well they match."));
    box.appendChild(el("div","rrq","Question: \"When is the launch?\""));
    const P=[["The starter tier costs less than last year.",0.22],["Design still owes two banner drafts.",0.12],["Marketing wants to announce it in March.",0.71],["Support hours stay the same.",0.15],["The launch date moved to the second week of March.",0.93],["A final check is planned for next week.",0.48]];
    const H=46,order=P.map((p,i)=>i).sort((a,b)=>P[b][1]-P[a][1]);
    const list=el("div","rrlist");list.style.height=(P.length*H)+"px";
    const cards=P.map((p,i)=>{const c=el("div","rrcard");c.style.height=(H-6)+"px";c.appendChild(el("span","rrrank",String(i+1)));c.appendChild(el("span","rrtxt",p[0]));
      const bw=el("span","rrbarw");const b=el("span","rrbar");bw.appendChild(b);c.appendChild(bw);c.appendChild(el("span","rrsc",p[1].toFixed(2)));list.appendChild(c);return c});
    function place(final){cards.forEach((c,i)=>{const pos=final?order.indexOf(i):i;c.style.transform="translateY("+(pos*H)+"px)";c.classList.toggle("best",final&&pos===0);
      c.firstChild.textContent=String(pos+1);c.querySelector(".rrbar").style.width=final?(P[i][1]*100)+"%":"0%"})}
    function play(){clearTimers();list.classList.add("noanim");place(false);void list.offsetWidth;list.classList.remove("noanim");
      if(reduced()){list.classList.add("noanim");place(true);return}
      timers.push(setTimeout(()=>place(true),900))}
    const bt=el("button","expreplay","Replay");bt.type="button";bt.onclick=play;
    box.appendChild(list);box.appendChild(bt);
    if(reduced()){list.classList.add("noanim");place(true)}else{place(false);timers.push(setTimeout(()=>place(true),900))}
    return box}

  /* ---------- Video routing: static schematic of the idea ---------- */
  function routeVisual(){
    const box=el("div","expvis");
    box.appendChild(el("p","expcap","Idea: summarise each video first, ask the summaries, then search only inside the best videos. It did not help with 13 videos, so it is off."));
    const d=el("div","rtdiag");
    const row=cls=>{const r=el("div","rtrow "+cls);d.appendChild(r);return r};
    const dn=()=>{const a=el("span","expto","↓");a.setAttribute("aria-hidden","true");return a};
    d.appendChild(el("div","note","Step 0, done once before any question: every video gets a summary (today: the average of its chunk vectors; a text summary or its most meaningful pieces could be used instead, not tested)"));
    const r1=row("");["Video A","Video B","Video C"].forEach(n=>r1.appendChild(el("div","rtbox",n)));
    const r1b=row("arr");for(let i=0;i<3;i++)r1b.appendChild(dn());
    const r2=row("");for(let i=0;i<3;i++)r2.appendChild(el("div","rtbox sm","Summary of the video: one vector = the average of its chunks"));
    const r2b=row("arr");for(let i=0;i<3;i++)r2b.appendChild(dn());
    d.appendChild(el("div","note","When a question arrives"));
    row("one").appendChild(el("div","rtbox q","1. The question is compared with the summaries"));
    row("one").appendChild(dn());
    row("one").appendChild(el("div","rtbox keep","2. Keep the closest summaries (their videos)"));
    row("one").appendChild(dn());
    row("one").appendChild(el("div","rtbox keep","3. Search the passages only inside those videos"));
    box.appendChild(d);return box}

  const VISUALS={chunking:chunkVisual,search:searchVisual,gate:gateVisual,reranker:rerankVisual,routing:routeVisual};
  function card(o,st){
    const c=el("div","expcard s-"+o.status);c.setAttribute("role","group");c.setAttribute("aria-label",o.name+": "+(BADGE[o.status]||[o.status])[0]);
    if(st.id==="embedding")c.appendChild(embFlow(o));
    c.appendChild(badge(o.status));c.appendChild(el("b",null,o.name));
    if(o.tag)c.appendChild(el("span","tag",o.tag));c.appendChild(el("p",null,o.desc));return c}
  function show(id){
    const st=data.stages.find(s=>s.id===id);if(!st||cur===id)return;cur=id;clearTimers();
    document.querySelectorAll("#exp-stages .expstage").forEach(b=>{const on=b.dataset.stage===id;b.classList.toggle("on",on);b.setAttribute("aria-pressed",on?"true":"false")});
    const p=$e("exp-panel");p.textContent="";
    p.appendChild(el("h3",null,st.label+(st.optional?" (optional)":"")));p.appendChild(el("p","expsumm",st.summary));
    const two=id==="chunking"||id==="embedding";
    let L=p,R=p;
    if(two){const w=el("div","expcols");L=el("div","expl");R=el("div","expr");w.appendChild(L);w.appendChild(R);p.appendChild(w)}
    if(VISUALS[id])L.appendChild(VISUALS[id]());
    st.decisions.forEach(d=>{const cardHost=id==="embedding"?L:(two?R:p),restHost=two?R:p;
      cardHost.appendChild(el("h4",null,d.title));
      const row=el("div","expcards"+(id==="embedding"?" wide":"")+(id==="chunking"?" compact":""));d.options.forEach(o=>row.appendChild(card(o,st)));cardHost.appendChild(row);
      const t=table(d);if(t)restHost.appendChild(t);
      if(d.no_gain&&d.no_gain.length){const u=el("ul","expnogain");d.no_gain.forEach(x=>{const li=el("li");li.appendChild(badge("no_gain"));li.appendChild(document.createTextNode(" "+x));u.appendChild(li)});restHost.appendChild(u)}});
    if(st.note)p.appendChild(el("div","note",st.note))}
  function build(){
    $e("exp-caption").textContent=data.caption;
    const box=$e("exp-stages");box.textContent="";
    data.stages.forEach(s=>{
      const b=el("button","expstage"+(s.optional?" opt":""));b.type="button";b.dataset.stage=s.id;b.setAttribute("aria-pressed","false");
      b.appendChild(el("span",null,s.label));if(s.optional)b.appendChild(el("small",null,"optional"));
      const w=s.decisions.some(d=>d.options.some(o=>o.status==="winner")),k=s.decisions.some(d=>d.options.some(o=>o.status==="kept"));
      if(w||k)b.appendChild(el("i","dot "+(w?"d-win":"d-kept")));
      b.onclick=()=>show(s.id);b.onmouseenter=()=>show(s.id);b.onfocus=()=>show(s.id);box.appendChild(b)});
    const c=cur;cur=null;show(c||"chunking")}
  window.expOpen=function(){
    if(data||loading)return;loading=true;
    fetch("data/experiments.json").then(r=>{if(!r.ok)throw new Error("HTTP "+r.status);return r.json()})
      .then(j=>{data=j;build()}).catch(e=>{$e("exp-panel").textContent="Could not load the experiment numbers ("+e.message+")."})
      .finally(()=>{loading=false})}
})();
