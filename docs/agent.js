"use strict";
// Local intent routing only. Screening and recovery come from scripts/build_demo.py.
// The only transition to phase 2 is an explicit confirmation after a nomination.
let zh=false;
const say=(en,cn)=>zh?cn:en;
const nomination=()=>replay.cases[kind].status==="nominated";
// Move the conversation rail, not the canvas. Each workspace keeps its own history.
let atlasChat=false;
const logs=[document.createDocumentFragment(),document.createDocumentFragment()];
const drafts=["",""];
function positionChat(asking){
  if(atlasChat===asking)return;
  const rail=$("chat"),thread=$("thread");
  drafts[+atlasChat]=$("message").value;
  logs[+atlasChat].append(...thread.childNodes);
  atlasChat=asking;
  $(asking?"atlasPane":"reviewPane").append(rail);
  $("atlasControls").hidden=asking;
  $("toControls").hidden=!asking;
  $("stackControls").hidden=asking;
  $("atlasPane").classList.toggle("asking",asking);
  $("message").value=drafts[+asking];$("message").oninput();
  thread.append(logs[+asking]);
  if(asking&&!thread.childElementCount)welcomeAtlas();
  $("message").placeholder=asking?"Ask about a marker or domain…":localReview?"Ask about the screening result…":"Ask about this stack or a marker…";
  agentButtons();
}
function welcomeAtlas(){
  const box=message(say("Which part of the hemisphere would you like to explore? I can compare domains or open a marker directly in this view.",
    "想看哪个脑区？我可以比较不同脑区的同一基因，或直接打开指定的分区与基因视图。"));
  for(const q of [say("Compare Drd2 in striatum and hippocampus","比较纹状体和海马体的 Drd2"),
    say("Show Slc17a7 and Gad2","显示 Slc17a7 和 Gad2"),say("Open cerebellum","打开小脑")]){
    example(box,q,()=>send(q));
  }
}
function localFinding(){
  const r=localReview.result,p=r.diagnostics.primary_candidate,n=r.nomination;
  const msg=n?say("The screen nominated "+n.section+" for review ("+n.family+"). No correction has been applied.",
    "筛查提名 "+n.section+"（"+n.family+"），供人工复核。未执行修复。"):
    say("The screen abstained. No section is nominated. The gold layer is your current selection.",
    "筛查未提名候选。金色仅表示当前选中的切片。");
  const box=message(msg);
  const reason=p.native_verification_status==="native_density_veto"?say("Denser view vetoed the candidate.","更高密度复核未通过。"):
    p.margin_score<=0?say("The score did not exceed the cutoff.","未超过筛查阈值。"):
    !p.local_consistency_passed?say("Local windows did not agree.","局部窗口结果不一致。"):
    p.native_verification_status==="passed"?say("Local windows and denser view agree.","局部窗口与高密度复核均通过。"):
      say("Local windows agree.","局部窗口结果一致。");
  evidence(box,say("Screening margin  ","筛查阈值差  ")+(p.margin_score>0?"+":"")+p.margin_score.toFixed(3),reason);
  example(box,say("Inspect adjacent sections","对照邻层"),()=>send(say("Show neighbors","对照邻层")));
}
function localRoute(s){
  const index=localReview.result.sections.findIndex(n=>s===n.toLowerCase());
  const slot=s.match(/^(?:show |inspect |查看|第)?\s*(?:section |slot )?(\d+)\s*(?:层)?$/);
  if(index>=0||slot){
    const i=index>=0?index:Number(slot[1])-1;
    if(i<0||i>=13){message(say("Use section positions 1–13.","请使用 1–13 之间的层序。"));return}
    selected=i;changeView("plane");
    message(nameOf(i)+" · z = "+localReview.depths[i]+say(" · Primary sample: "," · 初筛点数：")+sample(i).length);
  }else if(/why|explain|screen|result|candidate|为什么|解释|筛查|结果|候选/.test(s)){
    const n=localReview.result.nomination;
    if(n){selected=localReview.result.sections.indexOf(n.section);changeView("neighbors")}
    localFinding();
  }else if(/neighbor|neighbour|adjacent|邻层|对照/.test(s)){
    changeView("neighbors");
    message(say("Shared XY frame. Gold is the selected section; blue shows context.",
      "各层使用相同的平面坐标系。金色为选中层，蓝色为参照层。"));
  }else if(/stack|3d|堆栈|三维/.test(s)){
    changeView("stack");message(say("Ordered by depth. The gap between layers is for display only.",
      "按深度排序。图中层间距只用于显示。"));
  }else{
    message(say("This report is read-only. Try “Why?”, “Show neighbors”, “Show 6”, an exact section ID or “3D stack”.",
      "这是只读报告，可输入“为什么”“对照邻层”“第 6 层”、切片原名或“三维堆栈”。"));
  }
}
const namesCN=["小脑","皮层下板","纤维束","海马体","下丘脑","等皮层","延髓","中脑","嗅区","苍白球","脑桥","纹状体","丘脑","脑室","未分配"];
function domainsIn(s){
  const text=s.replaceAll("下丘脑"," hypothalamus ").replace(/海马(?!体)/g,"海马体");
  return atlas.regions.flatMap((name,id)=>{
    // Match whole English terms: "hypothalamus" must not also select "thalamus".
    const words=new RegExp("\\b"+name.toLowerCase()+"\\b");
    const pos=Math.max(text.search(words),text.indexOf(namesCN[id]));
    return pos>=0?[{id,pos}]:[];
  }).sort((a,b)=>a.pos-b.pos).map(d=>d.id);
}
function atlasIntent(s){
  const genes=atlas.markers.map((m,id)=>({pos:s.indexOf(m.toLowerCase()),id}))
    .filter(d=>d.pos>=0).sort((a,b)=>a.pos-b.pos).map(d=>d.id);
  const areas=domainsIn(s);
  const [g,b]=genes,[region=-1]=areas;
  if(genes.length>2||areas.length>1&&genes.length!==1){
    message(say("Compare one marker across domains, or two markers in a single domain.",
      "可以比较同一基因在不同脑区的读数，或查看同一脑区的两个基因。"));return;
  }
  if(genes.length===2){
    message(say("Dual view: ","双基因视图：")+atlas.markers[g]+" + "+atlas.markers[b]+" · "+(atlas.regions[region]||"MERFISH"));
    showAtlas(g,region);scene.second=b;setMode(g,"gene",region);return;
  }
  if(genes.length&&areas.length){
    const rows=areas.map(id=>brain.domainStats(g,id)).sort((a,b)=>b.mean-a.mean);
    const box=message(say("Mean "+atlas.markers[g]+" display level across all bins in each selected domain, before display filters.",
      atlas.markers[g]+" 在指定脑区全部显示格的平均相对读数，未应用显示筛选。"));
    ranking(box,g,rows);
    if(areas.length===1)showAtlas(g,region);
    return;
  }
  if(genes.length){
    if(/open |show |view |打开|显示|查看|看看/.test(s)){
      message(say("Opened ","已打开 ")+atlas.markers[g]+" · MERFISH");return showAtlas(g)
    }
    return markers(g);
  }
  if(areas.length){
    message(say("Opened ","已打开 ")+atlas.regions[region]+" · MERFISH");return showAtlas(-1,region);
  }
  if(/reset|overview|whole|重置|全图|全脑/.test(s)){
    showAtlas(-1);message(say("Back to the whole hemisphere.","已返回半脑全景。"));return;
  }
  welcomeAtlas();
}
function agentButtons(){
  if(atlasChat||localReview){
    $("action").textContent=atlasChat?say("View whole atlas","全脑视图"):say("Show neighbors","对照邻层");
    $("follow").textContent=atlasChat?say("Where is Drd2 high?","哪里 Drd2 较高？"):say("Screen result","筛查结果");return;
  }
  $("action").textContent=!phase?say("Screen stack","筛查切片"):
    !nomination()?say("Try gap","试试缺损案例"):phase===1?
    say("Confirm preview","确认预览")+" · "+nameOf(replay.cases[kind].slot):say("Undo preview","撤销预览");
  $("follow").textContent=phase?say("Why?","为什么？"):say("Where is Drd2 high?","哪里 Drd2 较高？");
}
function message(text,user=false){
  const box=document.createElement("div"),p=document.createElement("p");
  box.className="message"+(user?" user":"");
  if(!user){
    const name=document.createElement("strong");
    name.textContent="ST-Volume";box.append(name);
  }
  p.textContent=text;box.append(p);
  $("thread").append(box);
  return box;
}
function evidence(box,title,body){
  const d=document.createElement("div"),h=document.createElement("b");
  d.className="evidence";h.textContent=title;
  d.append(h,body);box.append(d);
}
function example(box,label,run){
  const b=document.createElement("button");
  b.className="link";b.textContent=label+"  →";b.onclick=run;box.append(b);
}
function startChat(key){
  choose(key);
  $("thread").replaceChildren();
  $("message").value="";$("prompt").querySelector("button").disabled=true;
  if(localReview){$("message").placeholder="Ask about the screening result…";return localFinding()}
  const box=message(say("I can walk you through this saved 13-section example. Screen the stack to see which section, if any, needs review.",
    "这是一个 13 层的预计算示例。可以筛查可疑切片、查看原因，再决定是否预览。"));
  example(box,say("What can I ask?","可以问什么？"),()=>send(say("Help","帮助")));
}
function screen(){
  const r=replay.cases[kind];
  if(phase===2){
    message(say("A preview is already open. Undo it to return to the original stack.",
      "已打开预览。撤销后可再次查看输入。"));return;
  }
  phase=1;
  if(!nomination()){
    message(say("No section passed the geometric screen. I’ll leave the control unchanged.",
      "几何筛查没有提名候选。对照保持原样，不开放预览。"));
    review();return;
  }
  selected=r.slot;changeView("plane");
  const gap=r.family==="Dropout";
  const box=message(say("Review "+nameOf(selected)+(gap?" for a possible gap.":" for possible global strain.")+
    " Confirm to compare the preview with the input.",
    "候选是 "+nameOf(selected)+(gap?"，疑似局部缺损。":"，疑似全局应变。")+"确认后可以对比原始切片与预览。"));
  evidence(box,say("Screening margin","超过筛查阈值")+"  +"+r.margin.toFixed(3),
    say("Coordinates only · Input unchanged","仅用坐标 · 未改动输入"));
}
function why(){
  const r=replay.cases[kind];
  if(!phase){
    message(say("Screen the stack first. The screen uses spatial coordinates, not the example name.",
      "请先筛查切片。筛查依据是点坐标，不是案例名称。"));return;
  }
  if(!nomination()){
    message(say("The control repeats the same geometry in all 13 sections. The screen abstained; no preview is available.",
      "13 层对照的点坐标相同。筛查器弃权，不提供修复预览。"));return;
  }
  const span=pts=>Math.max(...pts.map(p=>p[0]))-Math.min(...pts.map(p=>p[0]));
  const text=r.family==="Dropout"?say(
    "The central gap is visible in "+nameOf(r.slot)+". It has "+r.sample.length+" sites; each adjacent section has "+replay.reference.length+".",
    nameOf(r.slot)+" 中部可见空区，有 "+r.sample.length+" 个点，相邻两层各有 "+replay.reference.length+" 个点。"):
    say("The horizontal span is "+span(r.sample).toFixed(1)+" grid units, compared with "+span(replay.reference)+" on either side.",
    "目标层横向跨度为 "+span(r.sample).toFixed(1)+" 个网格单位，紧邻两层均为 "+span(replay.reference)+"。");
  message(text+say(" The margin is a score above the cutoff, not a probability."," 分数差表示超过筛查阈值的幅度，不是概率。"));
}
function confirmPreview(){
  const r=replay.cases[kind];
  if(!phase||!nomination()||selected!==r.slot){
    message(say("Screen the stack and select the nominated section first. A control cannot be edited.",
      "请先筛查并选中被提名的切片；对照不能预览。"));return;
  }
  if(phase===2){message(say("The preview is already open.","已经打开预览。"));return}
  phase=2;changeView("compare");
  const box=message(kind==="gap"?
    say("Added "+r.preview.length+" query locations. All "+r.sample.length+" original sites stay fixed.",
      "预览增加 "+r.preview.length+" 个查询位置。全部 "+r.sample.length+" 个原始点零位移。"):
    say("Previewing "+r.preview.length+" sites. Maximum displacement: "+r.maxChange.toFixed(2)+" grid units. The input is unchanged.",
      "在副本中预览 "+r.preview.length+" 个点，最大位移为 "+r.maxChange.toFixed(2)+" 个网格单位。原图未变。"));
  evidence(box,say("Preview · ","预览 · ")+nameOf(r.slot),say("References: ","参考层：")+r.refs.join(", "));
}
function showAtlas(gene,id=-1){
  $("clip").value=brain.lastAP;$("clip").oninput();
  scene.spread=0;pressed($("spread"),false);
  $("cutoff").value=gene>=0&&id>=0?0:35;
  Object.assign(scene,orientation(),{second:-1});
  setMode(gene,gene>=0?"gene":"domains",id);
  if(!atlasChat)location.hash="atlas";
}
function ranking(box,g,rows){
  for(const row of rows){
    const button=document.createElement("button");
    button.className="domain-result";
    button.title=say("Open this domain","查看该分区");
    const name=document.createElement("strong"),value=document.createElement("output");
    name.textContent=row.name;
    value.textContent=(row.mean*100).toFixed(1)+"%";
    const chart=document.createElement("span"),band=document.createElement("i");
    band.style.width=(100*row.mean)+"%";
    band.style.background=regionColors[row.id];chart.append(band);
    const bins=document.createElement("small");
    bins.textContent=nfmt(row.bins)+say(" bins"," 格");
    button.append(name,value,chart,bins);
    button.onclick=()=>showAtlas(g,row.id);box.append(button);
  }
}
function markers(i){
  const gene=atlas.markers[i],top=brain.leaders(i);
  const box=message(say("In the MERFISH atlas, "+top[0].name+" ranks highest for "+gene+". These are mean display levels across bins in each labeled domain, not raw counts.",
    "在 MERFISH 图谱中，"+gene+" 以 "+top[0].name+" 最高。这里比较各已标注分区的平均显示强度，不是原始计数。"));
  ranking(box,i,top);
}
function route(text){
  const s=text.toLowerCase().replace(/[.?!。？！]+$/g,"").trim();
  if(atlasChat)return atlasIntent(s);
  if(localReview)return localRoute(s);
  if(/^(confirm|confirm preview|preview|确认|确认预览|同意预览|预览)$/.test(s))return confirmPreview();
  if(/^(undo|undo preview|cancel|撤销|撤回|取消)(预览)?$/.test(s)){
    if(phase===2){
      phase=1;selected=replay.cases[kind].slot;changeView("plane");
      message(say("Preview closed. You’re looking at the input.","已撤销预览。现在显示原始输入。"));
    }else message(say("No active preview.","当前没有打开的预览。"));
    return;
  }
  if(/why|explain|为什么|原因|解释|依据/.test(s))return why();
  if(atlas.markers.some(m=>s.includes(m.toLowerCase()))||domainsIn(s).length)return atlasIntent(s);
  if(/neighbor|neighbour|邻层/.test(s)){
    changeView("neighbors");message(say("Selected section in gold, neighbors in blue.","选中层为金色，邻层为蓝色。"));return;
  }
  const next=/gap|dropout|缺损|缺口|缺失/.test(s)?"gap":/control|对照/.test(s)?"control":/strain|拉伸|应变/.test(s)?"strain":null;
  if(next&&next!==kind)choose(next);
  if(/screen|check|scan|detect|筛查|扫描|检查|检测|找出/.test(s)||next)return screen();
  const match=s.match(/(?:s|section\s*|第)\s*(\d+)\s*层?/);
  if(match){
    const i=Number(match[1])-1;
    if(i<0||i>=replay.depths.length){
      message(say("Choose S01 through S13.","请选择 S01 到 S13。"));return;
    }
    selected=i;changeView("plane");
    message(nameOf(i)+" · "+sample(i).length+say(" input sites."," 个输入点。"));return;
  }
  if(/stack|3d|堆栈|三维/.test(s)){
    changeView("stack");message(say("Showing all 13 sections.","已显示全部 13 层。"));return;
  }
  if(/swipe|compare|对比|滑动|比较/.test(s)){
    if(phase!==2){
      message(say("Screen the example, then confirm its preview to compare.","请先完成筛查并确认预览，再对比。"));return;
    }
    selected=replay.cases[kind].slot;changeView(/swipe|滑动/.test(s)?"wipe":"compare");
    message(say("Comparing the input and preview at the same scale.","已按相同比例显示输入和预览。"));return;
  }
  message(say("Try “Screen gap”, “Why?”, “Show S06”, “3D stack”, “Compare”, “Swipe” or “Undo”. Ask about Slc17a7, Pvalb, Drd2 or Gad2, or open a domain by name.",
    "试试“检查缺损”“为什么”“查看 S06”“三维堆栈”“对比”“滑动”“撤销”。也可以询问 Slc17a7、Pvalb、Drd2、Gad2，或输入“打开海马体”。"));
}
function send(text){
  text=text.trim();if(!text)return;
  if(/[\u3400-\u9fff]/.test(text))zh=true;
  else if(/[a-z]{3}/i.test(text))zh=false;
  message(text,true);route(text);agentButtons();
  $("thread").scrollTop=$("thread").scrollHeight;
}
function bindChat(){
  new ResizeObserver(()=>{
    if(reviewing||atlasChat)$("thread").scrollTop=$("thread").scrollHeight;
  }).observe($("thread"));
  $("message").oninput=()=>$("prompt").querySelector("button").disabled=!$("message").value.trim();
  $("message").onkeydown=e=>{
    if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){
      e.preventDefault();$("prompt").requestSubmit();
    }
  };
  $("prompt").onsubmit=e=>{
    e.preventDefault();send($("message").value);$("message").value="";$("message").oninput();
  };
  $("action").onclick=()=>{
    if(atlasChat||localReview)return send($("action").textContent);
    if(phase===1&&nomination())selected=replay.cases[kind].slot;
    send(!phase?say("Screen stack","筛查切片"):!nomination()?say("Screen gap","检查缺损"):
      phase===1?say("Confirm preview","确认预览"):say("Undo","撤销"));
  };
  $("follow").onclick=()=>send($("follow").textContent);
  $("reset").onclick=()=>{
    if(!atlasChat)return startChat(kind);
    $("thread").replaceChildren();
    $("message").value="";$("message").oninput();welcomeAtlas();
  };
}
