/* Draws pictures on the tracked surface with WebGL, and turns finger movements
 * into movements across that surface. */
(function(root,factory){const api=factory(typeof module==='object'&&module.exports?require('./phone-surface.js'):root.PhoneSurface);if(typeof module==='object'&&module.exports)module.exports=api;else root.PhoneOverlay=api;})(typeof globalThis!=='undefined'?globalThis:this,function(Surface){
  'use strict';
  const GRID=18,FIT=.82;
  const VERTEX='attribute vec2 at;attribute vec2 art;attribute vec2 seen;attribute float fade;varying vec2 a;varying vec2 s;varying float f;void main(){gl_Position=vec4(at,0.,1.);a=art;s=seen;f=fade;}';
  // Colours are lit on linear values: the design as print under the light of the scene (phone-light.js), then brighter
  // or darker as the object has become since. `sheet` is how the light falls off across the object.
  const FRAGMENT=`#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D picture;uniform sampler2D mask;uniform float light;uniform float opacity;uniform float lit;
uniform sampler2D below;uniform vec2 frame;uniform float relief;
uniform vec3 white;uniform vec3 black;uniform float dull;uniform vec4 box;uniform vec4 bend;uniform vec2 twist;uniform vec2 lean;
varying vec2 a;varying vec2 s;varying float f;
vec3 under(float soft){return pow(texture2D(below,gl_FragCoord.xy/frame,soft).rgb,vec3(2.2));}
void main(){
  vec4 c=texture2D(picture,a);float m=texture2D(mask,s).a,k=opacity*m*clamp(f,0.,1.);
  if(lit<.5){gl_FragColor=vec4(min(c.rgb*light,vec3(c.a)),c.a)*k;return;}
  vec3 p=pow(clamp(c.rgb/max(c.a,.004),0.,1.),vec3(2.2));p=mix(p,vec3(dot(p,vec3(.2126,.7152,.0722))),dull);p=p*(1.-black)+black;
  vec2 q=clamp((s-box.xy)/box.zw,-1.2,1.2);
  float fall=clamp(dot(bend,vec4(q,q*q))+twist.x*q.x*q.y-twist.y,-.9,.5)+clamp(dot(lean,q),-.6,.6);
  p*=white*exp(fall)*pow(light,2.2);
  if(relief>0.){
    // Folds, dents and shine of the object itself: where it is lighter or darker than just around, in the same colour.
    // Its own print mostly changes colour too, so that part is left out.
    vec3 near=under(.5),wide=under(4.5),w=vec3(.2126,.7152,.0722);float ln=dot(near,w)+.012,lw=dot(wide,w)+.012;
    float other=length(near/ln-wide/lw),d=log(ln/lw)*relief*exp(-other*other/.05);
    p*=exp(d<0.?-.75*(1.-exp(d/.75)):.6*(1.-exp(-d/.6)));
  }
  p=mix(p,1.-.2*exp(-(p-.8)/.2),step(.8,p));
  gl_FragColor=vec4(pow(p,vec3(1./2.2))*c.a,c.a)*k;
}`;

  /** Where a design sits on the tapped surface. Design coordinates run from -0.5 to 0.5 across its unscaled box. */
  class Placement {
    /** `before` is the placement on the shape as it was known until now: the design then stays where it is seen. */
    constructor(surface,outline,before=null){
      this.surface=surface;this.outline=outline;const {box,quad,point,left,right}=outline,w=box[2]-box[0],h=box[3]-box[1];
      if(surface.kind==='cylinder'){
        const uv=surface.lift((left[0]+right[0])/2,(left[1]+right[1])/2,surface.start)||[0,0],band=surface.spec.band;
        // .8 of the visible width, and no longer than the straight part of the object.
        const size=Math.min(1.855*surface.radius,band?.92*(band[1]-band[0]):this.length());
        if(band)uv[1]=Math.max(band[0]+size/2,Math.min(band[1]-size/2,uv[1]));
        this.at=(a,b)=>[uv[0]+a*size/surface.radius,uv[1]+b*size];
        this.from=([u,v])=>[(u-uv[0])*surface.radius/size,(v-uv[1])/size];
      }else if(quad&&!surface.spec.lay){
        const across=(Math.hypot(quad[1][0]-quad[0][0],quad[1][1]-quad[0][1])+Math.hypot(quad[2][0]-quad[3][0],quad[2][1]-quad[3][1]))/2,down=(Math.hypot(quad[3][0]-quad[0][0],quad[3][1]-quad[0][1])+Math.hypot(quad[2][0]-quad[1][0],quad[2][1]-quad[1][1]))/2;
        const ratio=surface.spec.ratio||proportion(quad,surface.spec)||across/down,sx=FIT*Math.min(1,1/ratio),sy=FIT*Math.min(1,ratio);
        const H=Surface.quadMap([[0,0],[1,0],[1,1],[0,1]],quad),back=H&&Surface.invert(H);
        this.at=(a,b)=>Surface.apply(H,.5+a*sx,.5+b*sy);
        this.from=([x,y])=>{const p=Surface.apply(back,x,y);return p&&[(p[0]-.5)/sx,(p[1]-.5)/sy];};
      }else if(outline.across||surface.spec.lay){
        // Lay a square on the side itself, seen from the angle its lines give.
        const across=surface.spec.lay||outline.across,{width,height}=surface.spec,f=focal(surface.spec),{right:r,down:d}=across,point=across.at||outline.point,p=[(point[0]-width/2)/f,(point[1]-height/2)/f,1];
        const H=[0,1,2].flatMap(i=>[r[i],d[i],p[i]]),view=Surface.multiply([f,0,width/2,0,f,height/2,0,0,1],H),back=Surface.invert(view);
        const reach=[[1,0],[-1,0],[0,1],[0,-1]].map(([x,y])=>{let k=0;for(;k<3;k+=.01){const q=Surface.apply(view,x*k,y*k);if(!q||q[0]<box[0]||q[0]>box[2]||q[1]<box[1]||q[1]>box[3])break;}return k;});
        const size=across.size||.68*Math.min(reach[0]+reach[1],reach[2]+reach[3]);
        this.at=(a,b)=>Surface.apply(view,a*size,b*size);this.from=([x,y])=>{const q=Surface.apply(back,x,y);return q&&[q[0]/size,q[1]/size];};
      }else{
        const size=.8*Math.min(w,h),at=outline.round?[(left[0]+right[0])/2,(left[1]+right[1])/2]:point;
        this.at=(a,b)=>[at[0]+a*size,at[1]+b*size];this.from=([x,y])=>[(x-at[0])/size,(y-at[1])/size];
      }
      if(before)this.keep(before);
    }
    /** The shape was measured again. Put the design in the same place, as large and turned the same way, in the tapped
     *  picture as `before` had it, and let the new shape only change how it bends and leans. */
    keep(before){
      const {at,from,surface}=this,{quad}=this.outline,seen=p=>(a,b)=>{const uv=p.at(a,b),q=uv&&p.surface.project(uv,p.surface.start);return q&&[q[0],q[1]];},E=.05;
      const slopes=(f,a,b)=>{const p=[f(a+E,b),f(a-E,b),f(a,b+E),f(a,b-E)];return p.every(Boolean)?[p[0][0]-p[1][0],p[2][0]-p[3][0],p[0][1]-p[1][1],p[2][1]-p[3][1]]:null;};
      let c;const old=seen(before),centre=old(0,0),uv=centre&&surface.lift(centre[0],centre[1],surface.start);c=uv&&from(uv);const was=slopes(old,0,0),now=c&&slopes(seen({at,surface}),c[0],c[1]);if(!was||!now)return;
      const d=now[0]*now[3]-now[1]*now[2];if(!(d>1e-9))return;
      const m=[(now[3]*was[0]-now[1]*was[2])/d,(now[3]*was[1]-now[1]*was[3])/d,(now[0]*was[2]-now[2]*was[0])/d,(now[0]*was[3]-now[2]*was[1])/d],full=Math.sqrt(Math.max(0,m[0]*m[3]-m[1]*m[2]));if(!(full>.2&&full<5))return;
      // It turned out to lie across an edge of the object: then it gets as small as the tapped side needs. Not for the small
      // differences between two measurements, nor where four clear corners or an earlier
      // measurement showed the whole side: that would only make it shrink.
      this.whole=before.whole||surface.spec.lay?.whole;
      const over=surface.spec.lay?.snug&&!quad&&!before.whole&&full>(surface.spec.lay.whole?1.25:1.12);let size=over?1:full;if(over)c=[0,0];
      // Now that the side is measured its own edges say how the design stands on it, to a quarter turn. A guess from before does not,
      // but four clear corners did say how large it is and where.
      let turn=Math.atan2(m[2]-m[1],m[0]+m[3]);const lay=surface.spec.lay;this.true=before.true;if(lay?.true){const near=Math.round(turn*2/Math.PI)*Math.PI/2;if(!before.true||Math.abs(turn-near)>.14){turn=near;if(!before.true&&!quad&&before.surface.kind!=='cylinder'){c=[0,0];size=1;}else if(lay.whole&&!before.whole){c=[0,0];size=Math.max(.8,Math.min(full,1.15));}else if(!before.true)size=Math.min(full,1.35);this.true=true;}}
      else if(lay?.whole&&!before.whole)size=Math.max(.8,size);
      const x=size*Math.cos(turn),y=size*Math.sin(turn);
      this.at=(a,b)=>at(c[0]+x*a-y*b,c[1]+y*a+x*b);
      this.from=uv=>{const p=from(uv);if(!p)return null;const a=p[0]-c[0],b=p[1]-c[1];return [(x*a+y*b)/size**2,(x*b-y*a)/size**2];};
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

  /** Real width over height of a rectangle seen as `quad`. */
  function proportion(quad,spec){
    const {width,height}=spec,f=focal(spec),H=Surface.quadMap([[0,0],[1,0],[1,1],[0,1]],quad);if(!H)return null;
    const size=k=>Math.hypot((H[k]-width/2*H[k+6])/f,(H[k+3]-height/2*H[k+6])/f,H[k+6]),r=size(0)/size(1);
    return r>.15&&r<7?r:null;
  }

  /** Focal length in pixels: as measured, or that of a typical phone lens. */
  const focal=({focal,width,height})=>focal||Surface.FOCAL*Math.max(width,height);
  /** Four points on the edges of a cylinder as one frame sees it. */
  function edges(surface,state,low,high){
    const s=state,x=-(s[0]*s[9]+s[3]*s[10]+s[6]*s[11]),z=-(s[2]*s[9]+s[5]*s[10]+s[8]*s[11]),d=Math.hypot(x,z);if(d<=surface.radius)return null;
    const middle=Math.atan2(x,-z),half=Math.acos(surface.radius/d),out=[[middle-half,low],[middle+half,low],[middle+half,high],[middle-half,high]].map(uv=>surface.project(uv,state));
    return out.every(Boolean)?out:null;
  }
  /** Homography that carries the tapped outline to the current frame. */
  function carry(placement,state){
    const s=placement.surface;if(s.kind==='plane')return state;if(s.kind==='sheet')return s.flat(state);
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
      return at&&seen&&[at[0]/width*2-1,1-at[1]/height*2,u,v,seen[0]/width,seen[1]/height,s.kind!=='cylinder'?1:Math.min(1,(at[2]-.14)*7)];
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

  /** The shape of the object is measured better as more sides are seen, about once a second. The design then glides to
   *  its new place, too slowly to be seen as a wobble, and starts and ends the glide gently. Only that correction is
   *  eased: the camera's own movement always shows at once. What is left of it sticks to the object meanwhile. */
  const GLIDE=.075;                // how quickly, per frame of a 30 a second camera
  class Settle {
    constructor(){this.last=this.raw=this.off=this.speed=this.key=this.time=null;}
    /** `key` changes whenever the place was corrected. `now` is in milliseconds, or left out for one frame at a time.
     *  `flow` is how the picture moved since the frame before, for a picture of `size`: without it the design would
     *  stand still on the screen for one frame at every correction while the camera moves on. */
    ease(mesh,key,now=null,flow=null,size=[1,1]){
      const n=mesh.length/7,frames=now===null||this.time===null?1:Math.max(.2,Math.min(4,(now-this.time)*.03)),fits=this.last?.length===mesh.length;this.time=now;
      if(!fits)this.off=null;
      if(fits&&this.key!==null&&this.key!==key){
        this.speed=this.off?this.speed:new Float32Array(2*n);this.off=new Float32Array(2*n);const [w,h]=size,m=flow||[1,0,0,0,1,0];
        for(let i=0;i<n;i++){const x=(this.last[7*i]+1)/2*w,y=(1-this.last[7*i+1])/2*h;this.off[2*i]=(m[0]*x+m[1]*y+m[2])/w*2-1-mesh[7*i];this.off[2*i+1]=1-(m[3]*x+m[4]*y+m[5])/h*2-mesh[7*i+1];}
      }else if(this.off){
        const m=moved(this.raw,mesh);if(m)for(const a of [this.off,this.speed])for(let i=0;i<n;i++){const x=a[2*i],y=a[2*i+1];a[2*i]=m[0]*x+m[1]*y;a[2*i+1]=m[2]*x+m[3]*y;}
      }
      this.key=key;this.raw=mesh.slice();
      if(this.off){
        // A spring that never swings past its rest.
        const e=Math.exp(-GLIDE*frames);let most=0;for(let i=0;i<2*n;i++){const o=this.off[i],b=this.speed[i]+GLIDE*o;this.off[i]=(o+b*frames)*e;this.speed[i]=(this.speed[i]-GLIDE*b*frames)*e;most=Math.max(most,Math.abs(this.off[i]));}
        for(let i=0;i<n;i++){mesh[7*i]+=this.off[2*i];mesh[7*i+1]+=this.off[2*i+1];}if(most<.0005)this.off=null;
      }
      this.last=mesh;return mesh;
    }
  }
  /** How the picture of the design was turned and scaled between two frames, as a 2 by 2 matrix, or null. */
  function moved(from,to){
    const n=from.length/7;let ax=0,ay=0,bx=0,by=0;for(let i=0;i<n;i++){ax+=from[7*i];ay+=from[7*i+1];bx+=to[7*i];by+=to[7*i+1];}ax/=n;ay/=n;bx/=n;by/=n;
    let xx=0,xy=0,yy=0,ux=0,uy=0,vx=0,vy=0;for(let i=0;i<n;i++){const x=from[7*i]-ax,y=from[7*i+1]-ay,u=to[7*i]-bx,v=to[7*i+1]-by;xx+=x*x;xy+=x*y;yy+=y*y;ux+=u*x;uy+=u*y;vx+=v*x;vy+=v*y;}
    const d=xx*yy-xy*xy;if(!(d>1e-3*(xx+yy)**2))return null;const m=[(ux*yy-uy*xy)/d,(uy*xx-ux*xy)/d,(vx*yy-vy*xy)/d,(vy*xx-vx*xy)/d],size=m[0]*m[3]-m[1]*m[2];return size>.7&&size<1.4&&m.every(v=>Math.abs(v)<1.4)?m:null;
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
    /** The camera picture that the next designs are drawn over. */
    under(source){
      const c=this.small||(this.small=document.createElement('canvas'));if(c.width!==512)c.width=c.height=512;c.getContext('2d',{alpha:false}).drawImage(source,0,0,512,512);
      const gl=this.gl;gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,true);this.picture('below',c);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
    }
    get lost(){return this.gl.isContextLost();}
    begin(width,height){const c=this.canvas,gl=this.gl;if(c.width!==width||c.height!==height){c.width=width;c.height=height;}gl.viewport(0,0,width,height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);}
    draw(name,vertices,{mask='solid',light=1,opacity=1,scene=null,lean=null}={}){
      const gl=this.gl,at=n=>gl.getUniformLocation(this.program,n);
      gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.textures[name]);gl.uniform1i(at('picture'),0);
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.textures[mask]);gl.uniform1i(at('mask'),1);
      gl.activeTexture(gl.TEXTURE0);gl.uniform1f(at('light'),light);gl.uniform1f(at('opacity'),opacity);gl.uniform1f(at('lit'),scene?1:0);
      if(scene){const b=scene.sheet;gl.uniform3fv(at('white'),scene.white);gl.uniform3fv(at('black'),scene.black);gl.uniform1f(at('dull'),scene.dull||0);gl.uniform4f(at('box'),...scene.centre,...scene.half);gl.uniform4f(at('bend'),b[0],b[1],b[2],b[3]);gl.uniform2f(at('twist'),b[4],scene.middle);gl.uniform2fv(at('lean'),lean||[0,0]);}
      const relief=scene&&this.textures.below?scene.relief||0:0;gl.uniform1f(at('relief'),relief);gl.uniform1i(at('below'),2);gl.uniform2f(at('frame'),this.canvas.width,this.canvas.height);
      gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,this.textures.below||this.textures.solid);gl.activeTexture(gl.TEXTURE0);
      gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.DYNAMIC_DRAW);gl.drawArrays(gl.TRIANGLES,0,vertices.length/7);
    }
  }
  /** The part of the picture a design may cover. Outlines of a box or a book often miss a piece of the print. When what
   *  is left is nearly the full simple shape, the bites are filled; handles, necks and sleeves leave it as it is. */
  function whole(mask,width,height){
    const ends=[];let area=0;
    for(let y=0;y<height;y++){let a=-1,b=-1;for(let x=0;x<width;x++)if(mask[y*width+x]>0){if(a<0)a=x;b=x;area++;}if(a>=0)ends.push([a,b,y]);}
    if(ends.length<3)return mask;
    const side=(k,way)=>{const h=[];for(const e of ends){const p=[e[k],e[2]];while(h.length>1&&way*((h.at(-1)[0]-h.at(-2)[0])*(p[1]-h.at(-2)[1])-(h.at(-1)[1]-h.at(-2)[1])*(p[0]-h.at(-2)[0]))<=0)h.pop();h.push(p);}
      const at=new Float32Array(height).fill(-1);for(let i=0;i<h.length;i++){const p=h[i],q=h[i+1]||p;for(let y=p[1];y<=q[1];y++)at[y]=p[0]+(q[0]-p[0])*(y-p[1])/Math.max(1,q[1]-p[1]);}return at;};
    const left=side(0,-1),right=side(1,1),out=new Uint8Array(mask.length);let full=0;
    for(let y=ends[0][2];y<=ends.at(-1)[2];y++)for(let x=Math.ceil(left[y]);x<=right[y];x++){out[y*width+x]=255;full++;}
    return area>.92*full?out:mask;
  }
  return {whole,Placement,Painter,Settle,content,designMesh,outlineMesh,proportion};
});
