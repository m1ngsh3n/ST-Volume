// One camera, selection, color map and set of sphere centers for both renderers.
const regionColors = [
  "#dc829b","#a792d3","#879dc5","#ffce68","#df7498",
  "#5aacf9","#e8916a","#7f80df","#40c9b9","#d7b6ed",
  "#efac86","#f37b55","#62ceb3","#dbdfcb","#68768c"
];
const heatColors = ["#22364f","#23588a","#23abb0","#7be7c5","#ffe97b","#ff964c"];
const unpack = str => str.match(/[\da-f]{2}/gi).map(h=>parseInt(h,16));
function ramp(palette, value){
  const n=palette.length-1, p=Math.min(n,value*n), j=Math.floor(p);
  return palette[j].map((c,i)=>Math.round(c+(palette[Math.min(n,j+1)][i]-c)*(p-j)));
}
function makeAtlas(data){
  const raw = Uint8Array.from(atob(data.bytes),c=>c.charCodeAt(0));
  const n=data.count, stride=data.markers.length+4;
  if(raw.length!==n*stride) throw Error("Atlas payload incomplete");
  const x=new Float32Array(n), y=new Float32Array(n), z=new Float32Array(n);
  const count=new Uint32Array(data.regions.length);
  const totals=data.markers.map(()=>new Float64Array(data.regions.length));
  let firstAP=255,lastAP=0;
  const heat=heatColors.map(unpack), rgb=regionColors.map(unpack);
  // Two independently normalized display channels: warm A, cool B, pale overlap.
  const dualColor=([a,b])=>[28+220*a+37*b,35+145*a+175*b,52+14*a+152*b];
  const blend=Array.from({length:256*256},(_,i)=>dualColor([(i>>8)/255,(i&255)/255]));
  const gradient=Array.from({length:256},(_,i)=>ramp(heat,i/255));
  for(let i=0,j=0;i<n;i++,j+=stride){
    x[i]=raw[j+2]-130; y[i]=78-raw[j]; z[i]=63-raw[j+1];
    count[raw[j+3]]++;
    firstAP=Math.min(firstAP,raw[j+2]);
    lastAP=Math.max(lastAP,raw[j+2]);
    for(let g=0;g<totals.length;g++)totals[g][raw[j+3]]+=raw[j+4+g];
  }
  // Descriptive, unweighted means of the display levels, not expression estimates.
  function domainStats(g,id){
    return {id,name:data.regions[id],mean:totals[g][id]/count[id]/255,bins:count[id]};
  }
  function leaders(g){
    return data.regions.map((_,id)=>domainStats(g,id))
      .filter(d=>d.name!=="Unassigned" && count[d.id]>0)
      .sort((a,b)=>b.mean-a.mean).slice(0,3);
  }
  // Screen x/y, depth, radius, RGB, original bin index. Reuse the same buffers
  // when the camera moves, including for hover and click hit testing.
  const points=new Float32Array(n*8), stone=[184,197,213];
  let Z, IDs, frame, visible=0, canvasWidth=0, canvasHeight=0;
  function render(ctx,w,h,state,gpu=null){
    canvasWidth=w;canvasHeight=h;
    const {yaw,pitch,zoom,spread,clip,region,gene,threshold}=state;
    const cs=Math.cos(yaw),sn=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    const focus=region!==-1, molecular=gene!==-1,dual=molecular&&state.second>=0;
    // Frame the selected anatomy, never the expression threshold or cutaway:
    // both of those should change visibility without panning the camera.
    let left=Infinity,right=-Infinity,top=-Infinity,bottom=Infinity;
    for(let i=0;i<n;i++){
      if(focus && raw[i*stride+3]!==region)continue;
      const ax=x[i]+(Math.floor((x[i]+120)/40)-2.5)*spread*22;
      const u=ax*cs+z[i]*sn, v=y[i]*cp+(z[i]*cs-ax*sn)*sp;
      left=Math.min(left,u);right=Math.max(right,u);
      bottom=Math.min(bottom,v);top=Math.max(top,v);
    }
    const nativeScale=Math.min(w/270,h/172)/(1+.47*spread);
    const fit=Math.min(w/(right-left+12),h/(top-bottom+12));
    const s=zoom*(focus?Math.min(fit*.94,3.1*nativeScale):Math.min(fit*.96,1.16*nativeScale));
    const cx=w*.5-s*(left+right)*.5,cy=h*.5+s*(top+bottom)*.5;
    const rad=Math.max(1.1,s*(state.radius||1.44));
    visible=0;
    for(let i=0,j=0;i<n;i++,j+=stride){
      if(raw[j+2]>clip)continue;
      const id=raw[j+3], ghost=focus && id!==region;
      const value=dual?Math.max(raw[j+4+gene],raw[j+4+state.second]):
        molecular?raw[j+4+gene]:255;
      if(ghost || value<threshold)continue;
      const ax=x[i]+(Math.floor((x[i]+120)/40)-2.5)*spread*22;
      const u=ax*cs+z[i]*sn, v=z[i]*cs-ax*sn;
      const a=cx+s*u,b=cy-s*(y[i]*cp+v*sp),depth=(v*cp-y[i]*sp)*s;
      const r=molecular?rad*(.52+.6*value/255):rad;
      const c=dual?blend[raw[j+4+gene]*256+raw[j+4+state.second]]:molecular?gradient[raw[j+4+gene]]:
        state.style==="relief"?stone:state.style==="depth"?
        gradient[Math.round(255*(raw[j+2]-firstAP)/(lastAP-firstAP))]:rgb[id];
      const p=visible++*8;
      points[p]=a;points[p+1]=b;points[p+2]=depth;points[p+3]=r;
      points[p+4]=c[0];points[p+5]=c[1];points[p+6]=c[2];points[p+7]=i;
    }
    if(gpu)gpu.draw(points,visible,w,h,s,rad);
    else raster(ctx,w,h,s,rad);
    return {visible,mm:s*1000/data.unit};
  }
  // Canvas fallback and headless documentation captures.
  function raster(ctx,w,h,s,rad){
    if(!frame||w!==frame.width||h!==frame.height){
      frame=ctx.createImageData(w,h);
      Z=new Float32Array(w*h);IDs=new Int32Array(w*h);
    }
    const pixels=frame.data;
    Z.fill(-1e6);IDs.fill(-1);pixels.fill(0);
    for(let i=0;i<visible*8;i+=8){
      const a=points[i],b=points[i+1],depth=points[i+2],r=points[i+3];
      if(a+r<0||a-r>=w||b+r<0||b-r>=h)continue;
      const r2=r*r, yMax=Math.min(h-1,Math.floor(b+r));
      for(let yy=Math.max(0,Math.ceil(b-r));yy<=yMax;yy++){
        const rem=r2-(yy-b)*(yy-b);
        if(rem<=0)continue;
        const dx=Math.sqrt(rem),xMax=Math.min(w-1,Math.floor(a+dx));
        for(let xx=Math.max(0,Math.ceil(a-dx));xx<=xMax;xx++){
          const k=yy*w+xx;
          if(Z[k]>=depth+r)continue;
          const dz=Math.sqrt(Math.max(0,rem-(xx-a)*(xx-a))),front=depth+dz;
          if(front<=Z[k])continue;
          Z[k]=front;IDs[k]=i;
          const intensity=(dz*.78-(xx-a)*.33-(yy-b)*.53)/r;
          pixels[4*k+3]=Math.round(255*Math.max(0,intensity));
        }
      }
    }
    // Recessed points darken in proportion to nearby foreground relief.
    const reach=Math.max(2,Math.round(rad*1.55)), far=reach*3;
    const offsets=[-reach,reach,-reach*w,reach*w,-far,far,-far*w,far*w];
    for(let k=0,p=0;k<IDs.length;k++,p+=4){
      const i=IDs[k];if(i===-1)continue;
      const d=Z[k], lambert=pixels[p+3]/255;
      let ao=0;
      for(let a=0;a<8;a++){
        const delta=Z[k+offsets[a]]-d;
        if(delta>rad*.4)ao+=Math.min(1,delta/(rad*3));
      }
      const relief=Math.max(.46,1-ao*.071+d/(s*580));
      const cube=lambert*lambert*lambert;
      const light=(.57+lambert*.68)*relief, gloss=28*cube*cube*cube*cube*relief;
      pixels[p]=points[i+4]*light+gloss;
      pixels[p+1]=points[i+5]*light+gloss;
      pixels[p+2]=points[i+6]*light+gloss;
      pixels[p+3]=255;
    }
    ctx.putImageData(frame,0,0);
  }
  function inspect(a,b){
    if(a<0||b<0||a>=canvasWidth||b>=canvasHeight)return null;
    // Intersect the very same spheres in display space without stalling WebGL
    // to read back a pixel. Hidden bins never enter this list.
    a=Math.floor(a);b=Math.floor(b);
    let front=-Infinity,i=-1;
    for(let p=0;p<visible*8;p+=8){
      const dx=a-points[p],r=points[p+3];
      if(Math.abs(dx)>r)continue;
      const dy=b-points[p+1],d=r*r-dx*dx-dy*dy;
      if(d<0)continue;
      const z=points[p+2]+Math.sqrt(d);
      if(z>front){front=z;i=points[p+7]}
    }
    if(i<0)return null;
    const j=i*stride;
    return {region:data.regions[raw[j+3]],id:raw[j+3],dv:raw[j]*data.unit,ml:raw[j+1]*data.unit,
      ap:raw[j+2]*data.unit,values:raw.slice(j+4,j+stride)};
  }
  return {render,inspect,count,firstAP,lastAP,leaders,domainStats};
}
