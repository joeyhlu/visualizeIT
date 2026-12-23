/* Draws pictures on the tracked surface with WebGL, and turns finger movements
 * into movements across that surface. */
(function(root,factory){const api=factory(typeof module==='object'&&module.exports?require('./phone-surface.js'):root.PhoneSurface);if(typeof module==='object'&&module.exports)module.exports=api;else root.PhoneOverlay=api;})(typeof globalThis!=='undefined'?globalThis:this,function(Surface){
  'use strict';
  const GRID=18,FIT=.82;
  const VERTEX='attribute vec2 at;attribute vec2 art;attribute vec2 seen;attribute float fade;varying vec2 a;varying vec2 s;varying float f;void main(){gl_Position=vec4(at,0.,1.);a=art;s=seen;f=fade;}';
  const FRAGMENT='precision mediump float;uniform sampler2D picture;uniform sampler2D mask;uniform float light;uniform float opacity;varying vec2 a;varying vec2 s;varying float f;void main(){vec4 c=texture2D(picture,a);float m=texture2D(mask,s).a;gl_FragColor=vec4(min(c.rgb*light,vec3(c.a)),c.a)*(opacity*m*clamp(f,0.,1.));}';

  /** Where a design sits on the tapped surface. Design coordinates run from -0.5 to 0.5 across its unscaled box. */
  class Placement {
    constructor(surface,outline){
      this.surface=surface;this.outline=outline;const {box,quad,point,left,right}=outline,w=box[2]-box[0],h=box[3]-box[1];
      if(surface.kind==='cylinder'){
        const uv=surface.lift((left[0]+right[0])/2,(left[1]+right[1])/2,surface.start)||[0,0];
        const size=Math.min(1.855*surface.radius,this.length());     // .8 of the visible width
        this.at=(a,b)=>[uv[0]+a*size/surface.radius,uv[1]+b*size];
        this.from=([u,v])=>[(u-uv[0])*surface.radius/size,(v-uv[1])/size];
      }else if(quad){
        const across=(Math.hypot(quad[1][0]-quad[0][0],quad[1][1]-quad[0][1])+Math.hypot(quad[2][0]-quad[3][0],quad[2][1]-quad[3][1]))/2,down=(Math.hypot(quad[3][0]-quad[0][0],quad[3][1]-quad[0][1])+Math.hypot(quad[2][0]-quad[1][0],quad[2][1]-quad[1][1]))/2;
        const ratio=proportion(quad,surface.spec)||across/down,sx=FIT*Math.min(1,1/ratio),sy=FIT*Math.min(1,ratio);
        const H=Surface.quadMap([[0,0],[1,0],[1,1],[0,1]],quad),back=H&&Surface.invert(H);
        this.at=(a,b)=>Surface.apply(H,.5+a*sx,.5+b*sy);
        this.from=([x,y])=>{const p=Surface.apply(back,x,y);return p&&[(p[0]-.5)/sx,(p[1]-.5)/sy];};
      }else if(outline.across){
        // Lay a square on the side itself, seen from the angle its lines give.
        const {width,height}=surface.spec,f=Surface.FOCAL*Math.max(width,height),{right:r,down:d}=outline.across,p=[(point[0]-width/2)/f,(point[1]-height/2)/f,1];
        const H=[0,1,2].flatMap(i=>[r[i],d[i],p[i]]),view=Surface.multiply([f,0,width/2,0,f,height/2,0,0,1],H),back=Surface.invert(view);
        const reach=[[1,0],[-1,0],[0,1],[0,-1]].map(([x,y])=>{let k=0;for(;k<3;k+=.01){const q=Surface.apply(view,x*k,y*k);if(!q||q[0]<box[0]||q[0]>box[2]||q[1]<box[1]||q[1]>box[3])break;}return k;});
        const size=.68*Math.min(reach[0]+reach[1],reach[2]+reach[3]);
        this.at=(a,b)=>Surface.apply(view,a*size,b*size);this.from=([x,y])=>{const q=Surface.apply(back,x,y);return q&&[q[0]/size,q[1]/size];};
      }else{
        const size=.8*Math.min(w,h),at=outline.round?[(left[0]+right[0])/2,(left[1]+right[1])/2]:point;
        this.at=(a,b)=>[at[0]+a*size,at[1]+b*size];this.from=([x,y])=>[(x-at[0])/size,(y-at[1])/size];
      }
    }
    /** Length of the object along a cylinder's axis. */
    length(){
      const {box,axis,point}=this.outline,s=this.surface,reach=Math.max(box[2]-box[0],box[3]-box[1]);let low=0,high=0;
      for(let k=-reach;k<=reach;k+=2){const x=point[0]+axis[0]*k,y=point[1]+axis[1]*k;if(x<box[0]||x>box[2]||y<box[1]||y>box[3])continue;const uv=s.lift(x,y,s.start);if(uv){low=Math.min(low,uv[1]);high=Math.max(high,uv[1]);}}
      return Math.max(high-low,s.radius);
    }
    /** Design coordinates under a point of the current frame, or null off the surface. */
    locate(x,y,state){const uv=this.surface.lift(x,y,state);return uv&&this.from(uv);}
  }

  /** Real width over height of a rectangle seen as `quad`, assuming a typical phone lens. */
  function proportion(quad,{width,height}){
    const f=Surface.FOCAL*Math.max(width,height),H=Surface.quadMap([[0,0],[1,0],[1,1],[0,1]],quad);if(!H)return null;
    const size=k=>Math.hypot((H[k]-width/2*H[k+6])/f,(H[k+3]-height/2*H[k+6])/f,H[k+6]),r=size(0)/size(1);
    return r>.15&&r<7?r:null;
  }

  /** Four points on the edges of a cylinder as one frame sees it. */
  function edges(surface,state,low,high){
    const s=state,x=-(s[0]*s[9]+s[3]*s[10]+s[6]*s[11]),z=-(s[2]*s[9]+s[5]*s[10]+s[8]*s[11]),d=Math.hypot(x,z);if(d<=surface.radius)return null;
    const middle=Math.atan2(x,-z),half=Math.acos(surface.radius/d),out=[[middle-half,low],[middle+half,low],[middle+half,high],[middle-half,high]].map(uv=>surface.project(uv,state));
    return out.every(Boolean)?out:null;
  }
  /** Homography that carries the tapped outline to the current frame. */
  function carry(placement,state){
    const s=placement.surface;if(s.kind==='plane')return state;
    const r=s.radius,a=edges(s,s.start,-r,r),b=edges(s,state,-r,r);return a&&b&&Surface.quadMap(a,b);
  }

  /** The part of a picture that is not see-through, as shares of its size, so empty borders do not shrink a design. */
  function content(canvas){
    const n=128,small=document.createElement('canvas');small.width=small.height=n;const c=small.getContext('2d',{willReadFrequently:true});c.drawImage(canvas,0,0,n,n);
    const d=c.getImageData(0,0,n,n).data;let x0=n,y0=n,x1=-1,y1=-1;
    for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(d[(y*n+x)*4+3]>8){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
    return x1<0?{x:.5,y:.5,size:1}:{x:(x0+x1+1)/2/n,y:(y0+y1+1)/2/n,size:Math.max(x1-x0,y1-y0,0)/n+1/n};
  }
  /** Triangles for the design. */
  function designMesh(placement,state,width,height,{x,y,scale,rotation},art={x:.5,y:.5,size:1}){
    const s=placement.surface,turn=rotation*Math.PI/180,c=Math.cos(turn),n=Math.sin(turn);
    return grid((u,v)=>{
      const a=(u-art.x)/art.size*scale/100,b=(v-art.y)/art.size*scale/100,uv=placement.at(a*c-b*n+x/100,a*n+b*c+y/100),at=uv&&s.project(uv,state),seen=uv&&s.project(uv,s.start);
      return at&&seen&&[at[0]/width*2-1,1-at[1]/height*2,u,v,seen[0]/width,seen[1]/height,s.kind==='plane'?1:Math.min(1,(at[2]-.06)*6)];
    });
  }
  /** Triangles for a picture the size of the tapped frame, such as its outline. */
  function outlineMesh(placement,state,width,height){
    const H=carry(placement,state),[x0,y0,x1,y1]=placement.outline.box,p=8;if(!H)return new Float32Array(0);
    return grid((u,v)=>{const x=x0-p+u*(x1-x0+2*p),y=y0-p+v*(y1-y0+2*p),at=Surface.apply(H,x,y);return at&&[at[0]/width*2-1,1-at[1]/height*2,x/width,y/height,0,0,1];});
  }
  function grid(vertex){
    const points=[],out=[];for(let j=0;j<=GRID;j++)for(let i=0;i<=GRID;i++)points.push(vertex(i/GRID,j/GRID));
    for(let j=0;j<GRID;j++)for(let i=0;i<GRID;i++){const a=j*(GRID+1)+i,b=a+GRID+1;for(const t of [[a,b,a+1],[a+1,b,b+1]]){const q=t.map(k=>points[k]);if(q.every(Boolean))out.push(...q[0],...q[1],...q[2]);}}
    return new Float32Array(out);
  }

  class Painter {
    constructor(){
      const canvas=this.canvas=document.createElement('canvas'),gl=this.gl=canvas.getContext('webgl',{alpha:true,premultipliedAlpha:true,antialias:true});
      if(!gl)throw Error('This browser cannot draw designs on the camera view.');
      const compile=(type,text)=>{const o=gl.createShader(type);gl.shaderSource(o,text);gl.compileShader(o);return o;},program=this.program=gl.createProgram();
      gl.attachShader(program,compile(gl.VERTEX_SHADER,VERTEX));gl.attachShader(program,compile(gl.FRAGMENT_SHADER,FRAGMENT));gl.linkProgram(program);gl.useProgram(program);
      gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());let offset=0;
      for(const [name,size] of [['at',2],['art',2],['seen',2],['fade',1]]){const l=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,size,gl.FLOAT,false,28,offset);offset+=size*4;}
      gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
      this.textures={};const solid=document.createElement('canvas');solid.width=solid.height=1;solid.getContext('2d').fillRect(0,0,1,1);this.picture('solid',solid);
    }
    /** Upload a picture under a name; call again when it changes. */
    picture(name,source){
      const gl=this.gl,t=this.textures[name]||(this.textures[name]=gl.createTexture());gl.bindTexture(gl.TEXTURE_2D,t);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,source);
      const square=source.width===source.height&&!(source.width&(source.width-1));if(square)gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,square?gl.LINEAR_MIPMAP_LINEAR:gl.LINEAR);
      for(const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE);
    }
    get lost(){return this.gl.isContextLost();}
    begin(width,height){const c=this.canvas,gl=this.gl;if(c.width!==width||c.height!==height){c.width=width;c.height=height;}gl.viewport(0,0,width,height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);}
    draw(name,vertices,{mask='solid',light=1,opacity=1}={}){
      const gl=this.gl,at=n=>gl.getUniformLocation(this.program,n);
      gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.textures[name]);gl.uniform1i(at('picture'),0);
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.textures[mask]);gl.uniform1i(at('mask'),1);
      gl.activeTexture(gl.TEXTURE0);gl.uniform1f(at('light'),light);gl.uniform1f(at('opacity'),opacity);
      gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);gl.drawArrays(gl.TRIANGLES,0,vertices.length/7);
    }
  }
  return {Placement,Painter,content,designMesh,outlineMesh,proportion};
});
