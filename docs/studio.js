"use strict";
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const pressed=(el,yes)=>el.setAttribute("aria-pressed",yes);
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const nfmt=n=>n.toLocaleString("en-US");
const figureFamily=getComputedStyle(document.documentElement).getPropertyValue("--figure-font").trim();
const figureFont=(size,style="bold")=>style+" "+size+"px "+figureFamily;
const localReview=JSON.parse($("reviewData").content.textContent);
const brain=makeAtlas(atlas), amber="#ffba70",mint="#77eed8",blue="#98bcdd";
const orientation=()=>({yaw:2.61,pitch:.29,zoom:1});
const defaults=()=>({...orientation(),spread:0,region:-1,clip:brain.lastAP,radius:1.44,style:"domains",second:-1,gene:-1,threshold:0});
const scene=defaults(), stack={yaw:-.22,pitch:.54,zoom:1};
let reviewing=false,spin=false,raf=0,stamp,drag,gpu;
const cam=()=>reviewing?stack:scene;
const surface=()=>reviewing?$("canvas"):$("brain");
function activeMarkers(){
  return [scene.gene,scene.second].filter(i=>i>=0).map(i=>atlas.markers[i]).join(" + ");
}
function draw(){
  let el=surface();
  if(!el.clientWidth||!el.clientHeight)return;
  // Pixel budget depends only on the viewport, never on pointer or spin state.
  const density=Math.min(2.2,Math.max(1.6,devicePixelRatio),Math.max(1,2200/el.clientWidth),
    Math.sqrt(6800000/(el.clientWidth*el.clientHeight)));
  const w=Math.round(el.clientWidth*density),h=Math.round(el.clientHeight*density);
  if(el.width!==w||el.height!==h){el.width=w;el.height=h}
  if(reviewing){
    const ctx=el.getContext("2d");
    ctx.clearRect(0,0,w,h);
    ctx.save();ctx.scale(density,density);
    drawReview(ctx,w/density,h/density);
    ctx.restore();
  }else{
    let info;
    if(gpu){
      try{info=brain.render(null,w,h,scene,gpu)}
      catch(err){el=useCanvas(el,err)}
    }
    if(!gpu)info=brain.render(el.getContext("2d"),w,h,scene);
    $("scale").style.width=(info.mm/density)+"px";
    $("scale").hidden=!!scene.spread;
    $("binCount").textContent=info.visible?nfmt(info.visible)+" display bins":"No bins · Check filters";
    $("modeName").textContent=scene.spread?"Expanded AP spacing":scene.gene>=0?
      activeMarkers()+(scene.region>=0?" · "+atlas.regions[scene.region]:" · Predicted"):scene.style==="domains"?
      atlas.regions[scene.region]||"300 virtual sections":$("structureNote").dataset.label;
    updateCompass();
  }
  el.closest(".stage").querySelector(".zoom output").textContent=Math.round(cam().zoom*100)+"%";
}
function schedule(){
  $("readout").hidden=true;
  if(raf)return;
  raf=requestAnimationFrame(t=>{
    raf=0;
    if(spin){
      if(stamp)scene.yaw+=Math.min(t-stamp,100)*.00034;
      stamp=t;
    }
    draw();
    if(spin)schedule();
  });
}
function toggleSpin(active){
  spin=active;stamp=null;
  pressed($("turn"),spin);
  $("turn").lastChild.textContent=spin?"Pause":"Rotate";
  $("turn").querySelector("path").setAttribute("d",spin?"M7 4v12m6-12v12":"M6 3v14l11-7Z");
  schedule()
}
function mode(){
  const review=location.hash==="#review"||(!location.hash&&!!localReview);
  const asking=location.hash==="#ask";
  reviewing=review;
  positionChat(asking);
  $("atlasPane").hidden=review;$("reviewPane").hidden=!review;
  pressed($("reviewTab"),review);pressed($("atlasTab"),!review);
  drag=null;
  document.title="ST-Volume · "+(review?"Agent Workbench":"Atlas Studio");
  toggleSpin(false);
}
$("atlasTab").onclick=()=>{location.hash="atlas"};
$("reviewTab").onclick=()=>{location.hash="review"};
window.onhashchange=mode;
$("askAtlas").onclick=()=>{location.hash="ask"};
$("toControls").onclick=()=>{location.hash="atlas"};
$("source").onclick=$("guide").onclick=()=>{$("info").showModal();toggleSpin(false)};
$("info").onclick=e=>{if(e.target===$("info"))$("info").close()};
$("turn").onclick=()=>toggleSpin(!spin);
$("swap").onclick=()=>{scene.yaw+=Math.PI;toggleSpin(false)};
$("spread").onclick=()=>{scene.spread=1-scene.spread;pressed($("spread"),!!scene.spread);schedule()};
function swatch(c){return '<i class="swatch" style="background:'+c+'"></i>'}

function updateCompass(){
  const c=Math.cos(scene.yaw),s=Math.sin(scene.yaw),p=Math.sin(scene.pitch),q=Math.cos(scene.pitch);
  const axes=[["AP",c,s*p,"#e4b37f"],["ML",-s,c*p,"#8cd3c0"],["DV",0,q,"#9fb7e0"]];
  all("[data-pose]").forEach(b=>{
    const pose=b.dataset.pose;
    const {yaw,pitch}=pose==="oblique"?orientation():{yaw:Math.PI,pitch:pose==="dorsal"?Math.PI/2:0};
    pressed(b,Math.abs(scene.yaw-yaw)<.001&&Math.abs(scene.pitch-pitch)<.001);
  });
  $("compass").innerHTML='<svg viewBox="-45 -45 90 90">'+axes.map(([name,x,y,color])=>
    '<path stroke="'+color+'" opacity=".68" d="M'+(-x*16)+' '+(-y*16)+'L'+(x*30)+' '+(y*30)+'"/>'+
    '<text fill="'+color+'" x="'+(37*x)+'" y="'+(37*y+3)+'" text-anchor="middle" font-size="11">'+name+'</text>'
  ).join("")+'</svg>';
}
function setMode(gene,style=gene>=0?"gene":"domains",region=-1){
  Object.assign(scene,{gene,style,region});
  if(gene<0)scene.second=-1;
  const dual=scene.second>=0;
  if(dual&&gene===scene.second)scene.second=(gene+1)%atlas.markers.length;
  pressed($("dual"),dual);pressed($("single"),!dual);
  $("markerA").textContent=dual?"Marker A":"Marker";
  $("second").hidden=!dual;$("dualNote").hidden=!dual;$("singleKey").hidden=dual;
  all("#genesB button").forEach((b,i)=>{
    b.disabled=i===gene;pressed(b,i===scene.second);
  });
  const domains=style==="domains",expression=gene>=0,structure=!domains&&!expression;
  pressed($("regionsTab"),domains);pressed($("geneTab"),expression);pressed($("structureTab"),structure);
  $("regions").hidden=!domains;$("expression").hidden=!expression;$("structure").hidden=!structure;
  $("depthKey").hidden=style!=="depth";
  pressed($("depth"),style==="depth");pressed($("relief"),style==="relief");
  $("structureNote").dataset.label=style==="depth"?"AP depth":"Relief";
  $("structureNote").textContent=style==="depth"?"Color follows the anterior–posterior axis.":"Monochrome shading reveals surface contours.";
  scene.threshold=expression?Math.round(255*$("cutoff").value/100):0;
  $("reveal").textContent=$("cutoff").value+"%";
  if(expression){
    $("limit").textContent=atlas.limits[gene].toFixed(2)+" · log1p(CP10k)";
    $("leaders").replaceChildren();
    for(const p of brain.leaders(gene)){
      const b=document.createElement("button");
      b.innerHTML=swatch(regionColors[p.id])+p.name+'<small>'+(100*p.mean).toFixed(1)+'% of scale</small>';
      b.onclick=()=>setMode(gene,"gene",scene.region===p.id?-1:p.id);
      pressed(b,region===p.id);$("leaders").append(b);
    }
  }
  all("#genes button").forEach((b,i)=>pressed(b,i===gene));
  all("#list button").forEach((b,i)=>pressed(b,i===scene.region));
  $("pin").hidden=true;
  schedule();
}
atlas.regions.forEach((label,i)=>{
  const b=document.createElement("button");
  b.innerHTML=swatch(regionColors[i]);b.append(label);
  const n=document.createElement("small");n.textContent=nfmt(brain.count[i]);b.append(n);
  b.title=label+" · "+nfmt(brain.count[i])+" bins before clipping";
  b.onclick=()=>setMode(-1,"domains",scene.region===i?-1:i);
  $("list").append(b)
});
atlas.markers.forEach((name,i)=>{
  const b=document.createElement("button");b.textContent=name;
  b.onclick=()=>setMode(i);
  $("genes").append(b);
  const other=b.cloneNode(true);
  other.onclick=()=>{scene.second=i;setMode(scene.gene)};
  $("genesB").append(other);
});
$("single").onclick=()=>{scene.second=-1;setMode(scene.gene)};
$("dual").onclick=()=>{
  if(scene.second===-1)scene.second=scene.gene===0?1:0;
  setMode(scene.gene);
};
$("regionsTab").onclick=$("all").onclick=()=>setMode(-1);
$("geneTab").onclick=()=>setMode(Math.max(scene.gene,0));
$("structureTab").onclick=$("relief").onclick=()=>setMode(-1,"relief");
$("depth").onclick=()=>setMode(-1,"depth");
all(".heat").forEach(el=>el.style.background="linear-gradient(to right,"+heatColors.join()+")");
$("size").oninput=()=>{
  const v=$("size").value/100;
  scene.radius=1.44*v;$("radius").textContent=v.toFixed(2)+"×";schedule()
};
Object.assign($("clip"),{min:brain.firstAP,max:brain.lastAP,value:brain.lastAP});
$("cutoff").oninput=()=>{
  scene.threshold=Math.round(255*$("cutoff").value/100);
  $("reveal").textContent=$("cutoff").value+"%";schedule()
};
$("clip").oninput=()=>{
  scene.clip=Number($("clip").value);
  $("plane").textContent=scene.clip===brain.lastAP?"Whole volume":(scene.clip*atlas.unit/1000).toFixed(2)+" mm";
  schedule()
};
function showBin(e,pin=false){
  if(spin||reviewing)return;
  const c=$("brain"),p=brain.inspect(e.offsetX*c.width/c.clientWidth,e.offsetY*c.height/c.clientHeight);
  const t=pin?$("pinned"):$("readout");
  if(!pin)t.hidden=!p;
  if(!p)return;
  const value=g=>'<div class="row"><i>'+atlas.markers[g]+'</i><output>'+
      (100*p.values[g]/255).toFixed(1)+'% of scale</output></div>';
  t.innerHTML='<div class="row"><strong>'+swatch(regionColors[p.id])+p.region+'</strong><span class="tag">Predicted bin</span></div>'+
    (!pin&&scene.gene>=0?value(scene.gene)+(scene.second>=0?value(scene.second):""):"")+
    '<small>AP '+p.ap+' · ML '+p.ml+' · DV '+p.dv+' µm</small>';
  if(pin){
    t.innerHTML+='<div class="values">'+atlas.markers.map((_,i)=>value(i)).join("")+'</div>';
    $("pin").hidden=false;
    const rail=$("pin").parentElement;
    if(rail.scrollHeight>rail.clientHeight)rail.scrollTop=rail.scrollHeight;
  }else{
    t.style.left=clamp(e.offsetX+15,4,c.clientWidth-t.offsetWidth-4)+"px";
    t.style.top=clamp(e.offsetY-t.offsetHeight-9,4,c.clientHeight-t.offsetHeight-4)+"px";
  }
}
$("clearPin").onclick=()=>$("pin").hidden=true;
function home(){
  if(reviewing)Object.assign(stack,{yaw:-.22,pitch:.54,zoom:1});
  else Object.assign(scene,orientation());
  toggleSpin(false)
}
all("[data-home]").forEach(b=>b.onclick=home);
window.addEventListener("keydown",e=>{
  if(e.target.matches("input,textarea")||$("info").open||e.ctrlKey||e.metaKey||e.altKey)return;
  if(e.key.toLowerCase()==="r")home();
  if(e.key==="?")$("guide").click();
});
all("[data-pose]").forEach(b=>b.onclick=()=>{
  home();
  if(b.dataset.pose==="lateral")Object.assign(scene,{yaw:Math.PI,pitch:0});
  if(b.dataset.pose==="dorsal")Object.assign(scene,{yaw:Math.PI,pitch:Math.PI/2});
  schedule();
});
function magnify(factor){
  cam().zoom=clamp(cam().zoom*factor,.55,3.2);schedule()
}
all("[data-factor]").forEach(b=>b.onclick=()=>magnify(+b.dataset.factor));
all("[data-reset]").forEach(b=>b.onclick=()=>{
  if(reviewing)Object.assign(stack,{yaw:-.22,pitch:.54,zoom:1});
  else{
    Object.assign(scene,defaults());
    $("clip").value=brain.lastAP;$("size").value=100;$("radius").textContent="1.00×";$("plane").textContent="Whole volume";
    pressed($("spread"),false);$("cutoff").value=35;setMode(-1)
  }
  toggleSpin(false)
});
function bindCanvas(el){
  el.onpointerdown=e=>{
    if(reviewing&&view==="wipe"){
      el.setPointerCapture(e.pointerId);drag="wipe";moveDivider(e);return
    }
    if(reviewing&&view!=="stack")return;
    if(spin)toggleSpin(false);
    el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,cam().yaw,cam().pitch];
  };
  el.onpointermove=e=>{
    if(drag==="wipe"){moveDivider(e);return}
    if(!drag)return showBin(e);
    const dx=e.clientX-drag[0],dy=e.clientY-drag[1];
    if(Math.hypot(dx,dy)<4&&!drag.moved)return;
    drag.moved=true;
    cam().yaw=drag[2]+dx*.008;
    cam().pitch=clamp(drag[3]+dy*.007,reviewing ? .08 :-1.48,1.48);
    schedule()
  };
  el.onpointerup=e=>{
    if(!reviewing&&Array.isArray(drag)&&!drag.moved)showBin(e,true);
  };
  el.onpointerleave=()=>$("readout").hidden=true;
  el.onlostpointercapture=()=>{drag=null;schedule()};
  el.addEventListener("wheel",e=>{
    if(!e.ctrlKey){e.preventDefault();magnify(Math.exp(-e.deltaY*.001))}
  },{passive:false});
  el.onkeydown=e=>{
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();
    if(e.key==="ArrowRight")cam().yaw+=.1;
    if(e.key==="ArrowLeft")cam().yaw-=.1;
    cam().pitch=clamp(cam().pitch+(e.key==="ArrowUp" ? .08 :e.key==="ArrowDown"?-.08:0),reviewing ? .08 :-1.48,1.48);
    schedule()
  };
}
all("canvas").forEach(bindCanvas);
// Canvas context types are immutable. On driver failure replace only the
// drawing surface, retaining the camera, filters and conversation.
function useCanvas(old,reason){
  console.warn("Using Canvas for the atlas:",reason);
  gpu=null;drag=null;
  const canvas=old.cloneNode(false);
  canvas.dataset.renderer="canvas2d";
  old.replaceWith(canvas);
  bindCanvas(canvas);
  return canvas;
}
function initRenderer(el){
  try{
    gpu=makeGL(el,atlas.count);
    el.dataset.renderer=gpu?"webgl2":"canvas2d";
    if(gpu)el.addEventListener("webglcontextlost",()=>{
      if(el.isConnected){useCanvas(el,"WebGL context lost");schedule()}
    },{once:true});
  }catch(err){useCanvas(el,err)}
}
initRenderer($("brain"));
all("[data-export]").forEach(b=>b.onclick=()=>{
  toggleSpin(false);draw();
  const el=surface(),snap=document.createElement("canvas");
  snap.width=el.width;snap.height=el.height+98;
  const ctx=snap.getContext("2d");
  ctx.fillStyle="#111827";ctx.fillRect(0,0,snap.width,snap.height);
  ctx.drawImage(el,0,47);
  const title=reviewing?(localReview?"Local CSV · ":"Synthetic · ")+$("caseTitle").textContent+" · "+nameOf(selected):"MERFISH · Animal 1 · "+(scene.gene<0?(atlas.regions[scene.region]||scene.style):activeMarkers()+(scene.region<0?"":" · "+atlas.regions[scene.region]));
  const note=reviewing?$("legend").innerText.replace(/\n/g," · ")+(localReview?" · Primary sample":" · Precomputed"):(scene.spread?"Expanded · ":"")+(scene.gene<0?(scene.style==="domains"?"Transferred domains":"Predicted locations"):"Binned predictions · Relative color")+" · 120 µm bins";
  label(ctx,"ST-Volume  /  "+title,18,31,Math.min(18,snap.width/((title.length+14)*.6)),"#f0f5ff","left");
  label(ctx,note,18,snap.height-18,Math.min(16,snap.width/(note.length*.59)),mint,"left");
  const link=document.createElement("a");
  link.download="ST-Volume-"+(reviewing?kind:"MERFISH")+".png";link.href=snap.toDataURL();link.click()
});
function label(ctx,s,x,y,size,color,align="center"){
  ctx.font=figureFont(size);ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(s,x,y)
}
let kind="strain", selected=replay.editedIndex, phase=0, view="stack";
function moveDivider(e){
  $("divider").value=100*clamp(e.offsetX/$("canvas").clientWidth,0,1);
  schedule()
}
$("divider").oninput=()=>schedule();
const nameOf=i=>localReview?localReview.result.sections[i]:"S"+String(i+1).padStart(2,"0");
const sample=i=>localReview?localReview.planes[i]:i===replay.editedIndex?replay.cases[kind].sample:replay.reference;
function drawReview(ctx,w,h){
  const r=replay.cases[kind], active=!localReview&&phase===2 && selected===r.slot;
  const gap=kind==="gap";
  // Cache a shaded sphere per material and size, rather than a flat marker.
  const sprites=new Map();
  function dot(a,b,rad,color){
    const key=color+":"+rad;
    if(!sprites.has(key)){
      const t=document.createElement("canvas"),r=clamp(Math.ceil(rad*2),6,80);
      t.width=t.height=2*r;
      const g=t.getContext("2d"),fill=g.createRadialGradient(.68*r,.55*r,0,r,r,r);
      fill.addColorStop(0,"#fff");fill.addColorStop(.2,color);fill.addColorStop(.54,color);
      fill.addColorStop(1,"#222d41");
      g.fillStyle=fill;g.beginPath();g.arc(r,r,r,0,2*Math.PI);g.fill();
      sprites.set(key,t);
    }
    ctx.drawImage(sprites.get(key),a-rad,b-rad,rad*2,rad*2);
  }
  if(view==="neighbors"){
    // Use the same transform in all panels, including the unmodified neighbors.
    const first=clamp(selected-1,0,10),W=w/3,cy=h/2;
    const scale=Math.min(W/(localReview?26:37),(h-44)/(localReview?26:23))*stack.zoom;
    for(let k=0;k<3;k++){
      const i=first+k,cx=W*(k+.5),pts=sample(i),focus=i===selected;
      const color=focus?amber:blue;
      ctx.save();ctx.beginPath();ctx.rect(W*k+2,0,W-4,h);ctx.clip();
      const offset=Math.min(cy-15,(localReview?12:10)*scale+28);
      if(k){ctx.fillStyle="#394050";ctx.fillRect(k*W+2,cy-offset,1,2*offset)}
      ctx.save();ctx.beginPath();ctx.rect(W*k+2,cy-offset+10,W-4,2*offset-20);ctx.clip();
      for(const [x,y] of pts)dot(cx+x*scale,cy-y*scale,.44*scale,color);
      ctx.restore();
      ctx.font=figureFont(W<170?13:16);
      ctx.fillStyle=color;ctx.textAlign="center";ctx.fillText(nameOf(i),cx,cy-offset+4,W-12);
      label(ctx,pts.length+(localReview?" sampled":" sites"),cx,cy+offset+4,W<170?10:12,"#b8b7bc");
      ctx.restore();
    }
    return;
  }
  if(view==="stack"){
    const c=Math.cos(stack.yaw),s=Math.sin(stack.yaw),p=Math.sin(stack.pitch);
    const spacing=1.48*Math.cos(stack.pitch);
    const half=localReview?11.5*(Math.abs(s)+Math.abs(c)):Math.hypot(14*s,9*c);
    const scale=Math.min(w/38,h/(3+spacing*12+2*p*half))*stack.zoom;
    function plane(i,points,color,radius){
      for(const [x,y] of points){
        const a=w/2+scale*(x*c-y*s),b=h/2-scale*((x*s+y*c)*p+(i-6)*spacing);
        dot(a,b,radius,color);
      }
    }
    for(let i=0;i<13;i++){
      const focus=i===selected;
      ctx.globalAlpha=focus?1:(i>selected ? .17 :.44);
      const after=active&&focus;
      plane(i,after&&!gap?r.preview:sample(i),after?(gap?blue:mint):(focus?amber:blue),scale*(focus ? .49 :.35));
      if(after&&gap)plane(i,r.preview,mint,.34*scale);
    }
    ctx.globalAlpha=1;return;
  }
  const both=view==="compare"&&active,narrow=h>w;
  const W=both&&!narrow?w/2:w,H=both&&narrow?h/2:h;
  const scale=Math.min(W/(localReview?26:37),(H-23)/(localReview?26:23))*stack.zoom;
  function flat(x,y,after){
    ctx.save();ctx.beginPath();ctx.rect(x,y,W,H);ctx.clip();
    const paint=(pts,color)=>pts.forEach(([a,b])=>dot(x+W/2+a*scale,y+H/2+10-b*scale,.475*scale,color));
    paint(after&&!gap?r.preview:sample(selected),after?(gap?blue:mint):amber);
    if(after&&gap)paint(r.preview,mint);
    if(view!=="wipe")label(ctx,after?(gap?"Completed":"Recovered"):"Input",x+W/2,y+22,14,after?mint:amber);
    ctx.restore()
  }
  if(view==="wipe"&&active){
    const x=w*Number($("divider").value)/100;
    for(const after of [false,true]){
      ctx.save();ctx.beginPath();ctx.rect(after?x:0,0,after?w-x:x,h);ctx.clip();
      flat(0,0,after);ctx.restore()
    }
    ctx.fillStyle="#cedfeb";ctx.fillRect(x-1,12,2,h-24);
    dot(x,h/2,15,"#eef6fd");label(ctx,"↔",x,h/2+5,16,"#09212a");
    if(x>65)label(ctx,"Input",x/2,22,14,amber);
    if(w-x>80)label(ctx,"Preview",(x+w)/2,22,14,mint);
    return
  }
  flat(0,0,!both&&active);
  if(both){
    ctx.fillStyle="#33495c";
    if(narrow)ctx.fillRect(12,H,w-24,1);else ctx.fillRect(W,15,1,h-30);
    flat(narrow?0:W,narrow?H:0,true);
  }
}
function review(){
  const r=replay.cases[kind],ready=!localReview&&phase===2;
  const changed=ready&&selected===r.slot;
  if(["compare","wipe"].includes(view)&&!changed)view="plane";
  $("swipePane").hidden=view!=="wipe";
  $("canvas").style.cursor=view==="wipe"?"ew-resize":view==="stack"?"grab":"default";
  $("caseSource").textContent=localReview?"Local CSV · 13 sections":"Synthetic replay · 13 sections";
  $("caseTabs").hidden=!!localReview;$("privateLabel").hidden=!localReview;
  $("caseTitle").textContent=localReview?"Section review":{strain:"Global strain",gap:"Observation gap",control:"Unperturbed control"}[kind];
  $("scene").classList.toggle("comparing",view==="compare");
  all("[data-case]").forEach(b=>pressed(b,b.dataset.case===kind));
  all("[data-view]").forEach(b=>{
    b.hidden=(["compare","wipe"].includes(b.dataset.view)&&!changed)||(b.dataset.view==="neighbors"&&changed);pressed(b,b.dataset.view===view)
  });
  $("site").textContent=nameOf(selected)+" · "+sample(selected).length+
    (localReview?" sampled sites · z = "+localReview.depths[selected]:" input sites");
  $("layer").value=selected+1;$("counter").textContent=(localReview?(selected+1):nameOf(selected))+" / 13";
  $("legend").innerHTML=changed?
    (["compare","wipe"].includes(view)?swatch(amber)+"Input":"")+
    (kind==="gap"?swatch(blue)+"Retained"+swatch(mint)+"Queries":swatch(mint)+"Recovered"):
    swatch(amber)+"Selected"+(view==="stack"||view==="neighbors"?swatch(blue)+"Context":"");
  $("hint").textContent=view==="wipe"?"Drag the divider to compare":
    view==="neighbors"?"Adjacent sections · Shared XY scale":
    view==="stack"&&localReview?"Primary sample · Even display spacing · Drag to orbit":
    view==="stack"?"Drag to orbit · Scroll to zoom · Choose a section":
    view==="compare"?"Shared scale · Scroll to zoom":"Scroll to zoom · Choose a section";
  agentButtons();
  schedule()
}
function choose(key){
  kind=key;phase=0;selected=replay.editedIndex;view="stack";
  if(localReview){
    phase=1;
    if(localReview.result.nomination){
      selected=localReview.result.sections.indexOf(localReview.result.nomination.section);
      view="neighbors";
    }
  }
  Object.assign(stack,{yaw:-.22,pitch:.54,zoom:1});
  review();
}
function changeView(next){
  view=next;$("divider").value=50;stack.zoom=1;review();
}
all("[data-case]").forEach(b=>b.onclick=()=>startChat(b.dataset.case));
all("[data-view]").forEach(b=>b.onclick=()=>changeView(b.dataset.view));
$("layer").oninput=e=>{selected=Number(e.target.value)-1;review()};
bindChat();setMode(-1);startChat(kind);mode();
new ResizeObserver(()=>schedule()).observe($("volume"));
new ResizeObserver(()=>schedule()).observe($("scene"));
