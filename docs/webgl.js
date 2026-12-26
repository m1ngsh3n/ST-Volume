"use strict";
// WebGL 2 sphere impostors. The first pass records the nearest surface and
// Lambert term. The second shades only visible pixels, as in render.js.
function makeGL(canvas, capacity){
  const gl=canvas.getContext("webgl2",{antialias:false,depth:false,alpha:true});
  if(!gl)return null;

  function program(vertex,fragment){
    const p=gl.createProgram();
    for(const [kind,code] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]){
      const shader=gl.createShader(kind);
      gl.shaderSource(shader,"#version 300 es\nprecision highp float;\n"+code);
      gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(p,shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(p);
    if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
    return p;
  }
  const spheres=program(`
    layout(location=0) in vec4 sphere;
    layout(location=1) in vec3 tint;
    uniform vec2 viewport;
    out vec2 disk;
    flat out vec2 zr;
    flat out vec3 color;
    void main(){
      disk=vec2(gl_VertexID & 1,gl_VertexID >> 1)*2.0-1.0;
      vec2 center=sphere.xy+0.5+disk*sphere.w;
      gl_Position=vec4((2.0*center/viewport-1.0)*vec2(1,-1),0,1);
      zr=sphere.zw;
      color=tint/384.0;
    }`,`
    in vec2 disk;
    flat in vec2 zr;
    flat in vec3 color;
    uniform float span;
    out vec4 material;
    void main(){
      float d=1.0-dot(disk,disk);
      if(d<=0.0)discard;
      float z=sqrt(d);
      gl_FragDepth=0.5-(zr.x+z*zr.y)/span;
      float intensity=max(0.0,dot(vec3(disk,z),vec3(-0.33,-0.53,0.78)));
      material=vec4(color,intensity);
    }`);
  const lighting=program(`
    void main(){
      vec2 corner=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      gl_Position=vec4(2.0*corner-1.0,0,1);
    }`,`
    uniform highp sampler2D colors, depths;
    uniform float span, radius;
    out vec4 result;
    const ivec2 axes[4]=ivec2[4](ivec2(1,0),ivec2(-1,0),ivec2(0,1),ivec2(0,-1));
    void main(){
      ivec2 p=ivec2(gl_FragCoord.xy);
      float z=texelFetch(depths,p,0).r;
      if(z>=1.0){result=vec4(0);return;}
      vec4 c=texelFetch(colors,p,0);
      int reach=max(2,int(floor(radius*1.55+0.5)));
      ivec2 limit=textureSize(depths,0)-1;
      float ao=0.0;
      for(int k=0;k<8;k++){
        ivec2 q=p+axes[k%4]*reach*(k<4?1:3);
        float delta=(z-texelFetch(depths,clamp(q,ivec2(0),limit),0).r)*span;
        if(delta>0.4*radius)ao+=min(1.0,delta/(3.0*radius));
      }
      float relief=max(0.46,1.0-ao*0.071+(0.5-z)*1024.0/580.0);
      float gloss=28.0*pow(c.a,12.0);
      result=vec4((384.0*c.rgb*(0.57+c.a*0.68)+gloss)*relief/255.0,1);
    }`);

  const vertices=gl.createVertexArray();
  gl.bindVertexArray(vertices);
  const buffer=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  gl.bufferData(gl.ARRAY_BUFFER,capacity*32,gl.DYNAMIC_DRAW);
  for(let i=0;i<2;i++){
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i,i===0?4:3,gl.FLOAT,false,32,i*16);
    gl.vertexAttribDivisor(i,1);
  }
  gl.bindVertexArray(null);
  const target=gl.createFramebuffer();
  const textures=[gl.createTexture(),gl.createTexture()];
  const viewport=gl.getUniformLocation(spheres,"viewport");
  const zSpan=gl.getUniformLocation(spheres,"span");
  const lightSpan=gl.getUniformLocation(lighting,"span");
  const radius=gl.getUniformLocation(lighting,"radius");
  gl.useProgram(lighting);
  gl.uniform1i(gl.getUniformLocation(lighting,"colors"),0);
  gl.uniform1i(gl.getUniformLocation(lighting,"depths"),1);
  gl.disable(gl.DITHER);
  let width=0,height=0;
  function resize(w,h){
    if(gl.drawingBufferWidth!==w||gl.drawingBufferHeight!==h)throw Error("Canvas exceeds GPU limits");
    textures.forEach((tex,i)=>{
      gl.activeTexture(gl.TEXTURE0+i);
      gl.bindTexture(gl.TEXTURE_2D,tex);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D,0,i?gl.DEPTH_COMPONENT24:gl.RGBA8,w,h,0,
        i?gl.DEPTH_COMPONENT:gl.RGBA,i?gl.UNSIGNED_INT:gl.UNSIGNED_BYTE,null);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,i?gl.DEPTH_ATTACHMENT:gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,tex,0);
    });
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
      throw Error("Cannot allocate atlas framebuffer");
    gl.viewport(0,0,w,h);
    width=w;height=h;
  }
  function draw(points,count,w,h,scale,rad){
    gl.bindFramebuffer(gl.FRAMEBUFFER,target);
    if(width!==w||height!==h)resize(w,h);
    gl.enable(gl.DEPTH_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.useProgram(spheres);
    gl.bindVertexArray(vertices);
    // +/-512 display units includes every camera pose and exploded block.
    gl.uniform1f(zSpan,1024*scale);
    gl.uniform2f(viewport,w,h);
    if(count){
      gl.bufferSubData(gl.ARRAY_BUFFER,0,points,0,count*8);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
    }
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(lighting);
    gl.uniform1f(lightSpan,1024*scale);
    gl.uniform1f(radius,rad);
    gl.drawArrays(gl.TRIANGLES,0,3);
  }
  return {draw};
}
