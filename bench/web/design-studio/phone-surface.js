/* The shape a design is attached to, and how it appears in a camera frame.
 * Plain geometry shared by the page and the tracking worker.
 *
 * Surface coordinates: a plane uses pixels of the tapped frame; a cylinder uses
 * (angle around the axis, height along it), with the tapped side at angle 0.
 * A state places the surface in one frame: a 3x3 homography from the tapped
 * frame for a plane, or [rotation 9, translation 3] for a cylinder, which may end in a last correction in the
 * picture: x' = s12 x + s13 y + s14, y' = s15 x + s16 y + s17. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.PhoneSurface=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const FOCAL=.8;                       // focal length as a share of the long side: a typical phone main camera
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const scale=(a,s)=>[a[0]*s,a[1]*s,a[2]*s];
  const add=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
  const unit=a=>scale(a,1/Math.hypot(...a));

  function multiply(a,b){const o=new Array(9);for(let r=0;r<3;r++)for(let c=0;c<3;c++)o[r*3+c]=a[r*3]*b[c]+a[r*3+1]*b[c+3]+a[r*3+2]*b[c+6];return o;}
  function invert(m){
    const [a,b,c,d,e,f,g,h,i]=m,A=e*i-f*h,B=f*g-d*i,C=d*h-e*g,det=a*A+b*B+c*C;
    if(!(Math.abs(det)>1e-12))return null;
    return [A,c*h-b*i,b*f-c*e,B,a*i-c*g,c*d-a*f,C,b*g-a*h,a*e-b*d].map(v=>v/det);
  }
  function apply(H,x,y){const w=H[6]*x+H[7]*y+H[8];return w>1e-6?[(H[0]*x+H[1]*y+H[2])/w,(H[3]*x+H[4]*y+H[5])/w]:null;}
  /** Homography taking the four points `from` to the four points `to`. */
  function quadMap(from,to){
    const rows=[];
    for(let i=0;i<4;i++){const [x,y]=from[i],[u,v]=to[i];rows.push([x,y,1,0,0,0,-u*x,-u*y,u],[0,0,0,x,y,1,-v*x,-v*y,v]);}
    const s=solve(rows);return s&&[...s,1];
  }
  /** Gaussian elimination on an n x (n+1) system. */
  function solve(m){
    const n=m.length;
    for(let c=0;c<n;c++){
      let p=c;for(let r=c+1;r<n;r++)if(Math.abs(m[r][c])>Math.abs(m[p][c]))p=r;
      if(Math.abs(m[p][c])<1e-12)return null;[m[c],m[p]]=[m[p],m[c]];
      for(let r=0;r<n;r++)if(r!==c){const k=m[r][c]/m[c][c];if(k)for(let j=c;j<=n;j++)m[r][j]-=k*m[c][j];}
    }
    return m.map((row,i)=>row[n]/row[i]);
  }

  class Plane {
    constructor(spec){this.spec=spec;this.kind='plane';this.start=[1,0,0,0,1,0,0,0,1];}
    /** [x, y, facing], where facing is 1 straight on and 0 or less when hidden. */
    project(uv,state){const p=apply(state,uv[0],uv[1]);return p&&[p[0],p[1],1];}
    lifter(state){const back=invert(state);return (x,y)=>back&&apply(back,x,y);}
    lift(x,y,state){return this.lifter(state)(x,y);}
  }

  class Cylinder {
    constructor(spec){
      this.spec=spec;this.kind='cylinder';
      this.f=spec.focal||FOCAL*Math.max(spec.width,spec.height);this.cx=spec.width/2;this.cy=spec.height/2;
      this.radius=spec.radius;this.taper=spec.taper||0;this.swell=spec.swell||0;this.start=spec.start;
    }
    /** A cup widens along its axis by `taper` for each unit of height, and the shoulder of a bottle bends in by `swell` h². */
    point([a,h]){const r=this.radius+(this.taper+this.swell*h)*h;return [r*Math.sin(a),h,-r*Math.cos(a)];}
    project(uv,s){
      const X=this.point(uv),lean=this.taper+2*this.swell*uv[1],n=[Math.sin(uv[0]),-lean,-Math.cos(uv[0])];
      const x=s[0]*X[0]+s[1]*X[1]+s[2]*X[2]+s[9],y=s[3]*X[0]+s[4]*X[1]+s[5]*X[2]+s[10],z=s[6]*X[0]+s[7]*X[1]+s[8]*X[2]+s[11];
      if(z<1e-3)return null;
      const nx=s[0]*n[0]+s[1]*n[1]+s[2]*n[2],ny=s[3]*n[0]+s[4]*n[1]+s[5]*n[2],nz=s[6]*n[0]+s[7]*n[1]+s[8]*n[2];
      const u=this.f*x/z+this.cx,v=this.f*y/z+this.cy,fixed=s.length>12;
      return [fixed?s[12]*u+s[13]*v+s[14]:u,fixed?s[15]*u+s[16]*v+s[17]:v,-(nx*x+ny*y+nz*z)/Math.hypot(x,y,z)/Math.hypot(1,lean)];
    }
    /** Radians between the directions two frames see the object from. */
    turned(a,b){
      const eye=s=>unit([-(s[0]*s[9]+s[3]*s[10]+s[6]*s[11]),-(s[1]*s[9]+s[4]*s[10]+s[7]*s[11]),-(s[2]*s[9]+s[5]*s[10]+s[8]*s[11])]);
      return Math.acos(Math.min(1,Math.max(-1,dot(eye(a),eye(b)))));
    }
    lifter(s){
      // The camera centre and a ray in object space, met with x² + z² = (r + taper·y)².
      const back=(a,b,c)=>[s[0]*a+s[3]*b+s[6]*c,s[1]*a+s[4]*b+s[7]*c,s[2]*a+s[5]*b+s[8]*c];
      const o=scale(back(s[9],s[10],s[11]),-1);
      const D=s.length>12?s[12]*s[16]-s[13]*s[15]:0;
      return (x,y)=>{
        if(D){const a=x-s[14],b=y-s[17];x=(s[16]*a-s[13]*b)/D;y=(s[12]*b-s[15]*a)/D;}
        const d=back((x-this.cx)/this.f,(y-this.cy)/this.f,1);let t=0,h=0;
        // Where it swells, met with the cone that touches it there, a few times over.
        for(let i=0;i<(this.swell?6:1);i++){
          const g=this.taper+2*this.swell*h,e=this.radius-this.swell*h*h+g*o[1],k=o[0]*o[0]+o[2]*o[2]-e*e;
          const a=d[0]*d[0]+d[2]*d[2]-g*g*d[1]*d[1],b=o[0]*d[0]+o[2]*d[2]-g*e*d[1],q=b*b-a*k;
          if(q<0||a<1e-9)return null;
          t=(-b-Math.sqrt(q))/a;if(t<=0)return null;h=o[1]+t*d[1];
        }
        return [Math.atan2(o[0]+t*d[0],-(o[2]+t*d[2])),o[1]+t*d[1]];
      };
    }
    lift(x,y,s){return this.lifter(s)(x,y);}
  }

  /** Any gently bent side. Like a plane it uses pixels of the tapped frame, and `bend` says how far away it is there: one over
   *  the distance, against the middle `at`, is 1 + b0 u + b1 v + b2 u² + b3 uv + b4 v², with u, v in steps of `reach` pixels.
   *  Farther out than it was measured it goes on straight. A state is the camera against the tapped one:
   *  [rotation 9, translation 3 in distances of the middle], and may end in a correction like a cylinder's. */
  class Sheet {
    constructor(spec){this.spec=spec;this.kind='sheet';this.f=spec.focal;this.cx=spec.width/2;this.cy=spec.height/2;this.start=[1,0,0,0,1,0,0,0,1,0,0,0];}
    near(x,y){
      const {at,reach,bend:b}=this.spec;let u=(x-at[0])/reach,v=(y-at[1])/reach,k=1;const l=Math.hypot(u,v);if(l>1.3)k=1.3/l;const p=u*k,q=v*k,o=1/k;
      const line=b[0]*p+b[1]*q,curve=b[2]*p*p+b[3]*p*q+b[4]*q*q;return Math.max(.2,1+line*o+curve*(2*o-1));
    }
    project([x,y],s){
      const w=this.near(x,y),a=(x-this.cx)/this.f,b=(y-this.cy)/this.f,X=s[0]*a+s[1]*b+s[2]+s[9]*w,Y=s[3]*a+s[4]*b+s[5]+s[10]*w,Z=s[6]*a+s[7]*b+s[8]+s[11]*w;if(!(Z>1e-3))return null;
      const u=this.f*X/Z+this.cx,v=this.f*Y/Z+this.cy;return s.length>12?[s[12]*u+s[13]*v+s[14],s[15]*u+s[16]*v+s[17],1]:[u,v,1];
    }
    /** The flat side that touches it at a spot, as a homography. */
    flat(s,[x,y]=this.spec.at){
      const {f,cx,cy}=this,w=this.near(x,y),g=[(this.near(x+1,y)-this.near(x-1,y))/2*f,(this.near(x,y+1)-this.near(x,y-1))/2*f],n=[g[0],g[1],w-g[0]*(x-cx)/f-g[1]*(y-cy)/f],M=[0,1,2,3,4,5,6,7,8].map(i=>s[i]+s[9+(i/3|0)]*n[i%3]);
      const H=multiply(multiply([f,0,cx,0,f,cy,0,0,1],M),[1/f,0,-cx/f,0,1/f,-cy/f,0,0,1]);return s.length>12?multiply([...s.slice(12,18),0,0,1],H):H;
    }
    lifter(s){
      const back=invert(this.flat(s));if(!back)return ()=>null;
      return (x,y)=>{
        const to=apply(back,x,y);let q=to;if(!q)return null;for(let i=0;i<6;i++){const p=this.project(q,s),r=p&&apply(back,p[0],p[1]);if(!r)return null;const dx=to[0]-r[0],dy=to[1]-r[1];q=[q[0]+dx,q[1]+dy];if(Math.abs(dx)+Math.abs(dy)<.02)return q;}
        const p=this.project(q,s);return p&&Math.hypot(p[0]-x,p[1]-y)<1?q:null;
      };
    }
    lift(x,y,s){return this.lifter(s)(x,y);}
  }

  /** A cylinder whose outline runs through `left` and `right` (pixels either side
   *  of the tapped height), with its axis along `axis` in the picture and leaning
   *  away from the camera by `tilt` radians. */
  function cylinderFrom({width,height,left,right,axis,tilt,focal}){
    const f=focal||FOCAL*Math.max(width,height),ray=p=>unit([(p[0]-width/2)/f,(p[1]-height/2)/f,1]);
    const d=unit([axis[0]*Math.cos(tilt),axis[1]*Math.cos(tilt),Math.sin(tilt)]);
    const a=ray(left),b=ray(right),na=unit(cross(d,a)),nb=unit(cross(d,b));
    const half=Math.acos(Math.min(1,Math.max(-1,dot(na,nb))))/2,middle=unit(add(na,nb));
    let c=unit(add(a,b));c=unit(add(c,scale(middle,-dot(c,middle))));
    const away=add(c,scale(d,-dot(c,d))),radius=Math.hypot(...away)*Math.sin(half);
    if(!(radius>1e-3)||!(radius<.9))return null;
    const z=unit(away),y=d,x=cross(y,z);               // z points from the camera into the object
    return new Cylinder({kind:'cylinder',width,height,...(focal?{focal}:{}),radius,tilt,start:[x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2],...c]});
  }
  /** The straight part of a cylinder around the tap, as heights along its axis, or null. `mask` marks the object in the
   *  tapped picture. A design must not run over the rim of a cup or onto the neck of a bottle. */
  function bandOf(surface,mask,wide){
    const k=wide/surface.spec.width,tall=mask.length/wide,s=surface.start,r=surface.radius,on=p=>{if(!p)return false;const x=Math.round(p[0]*k),y=Math.round(p[1]*k);return x<0||y<0||x>=wide||y>=tall||mask[y*wide+x]>0;};
    const x=-(s[0]*s[9]+s[3]*s[10]+s[6]*s[11]),z=-(s[2]*s[9]+s[5]*s[10]+s[8]*s[11]),d=Math.hypot(x,z);if(d<=r)return null;const middle=Math.atan2(x,-z),half=Math.acos(r/d);
    // Both sides, and towards the far side: beyond the rim of a cup the near side seems to go on over the opening.
    const fits=h=>[-.75,.75].every(a=>on(surface.project([middle+a*half,h],s)))&&on(inside(h));
    const inside=h=>{const q=-.7*r,a=q*Math.sin(middle),b=-q*Math.cos(middle),z=s[6]*a+s[7]*h+s[8]*b+s[11];return z>1e-3?[surface.f*(s[0]*a+s[1]*h+s[2]*b+s[9])/z+surface.cx,surface.f*(s[3]*a+s[4]*h+s[5]*b+s[10])/z+surface.cy]:null;};
    const step=.05*r;let low=null,high=null;for(let i=0;i<=20&&low===null;i++)for(const h of [i*step,-i*step])if(fits(h)){low=high=h;break;}
    if(low===null)return null;while(high<8*r&&fits(high+step))high+=step;while(low>-8*r&&fits(low-step))low-=step;return high-low>.8*r?[low,high]:null;
  }
  /** Which way a design stands on a flat side that faces along `normal`: most edges of a thing, and most of what is
   *  printed on it, run along two directions at right angles. Returns the one closest to upright in the picture, as a
   *  direction in the room, or null when the side is seen too flat to tell. `gray` is the tapped picture, `mask` the
   *  object in it, and `up` which way is up in the room, when that is known. */
  function grain(normal,{width:w,height:h,focal:f},{box,point},gray,mask,wide,up=null){
    const n=unit(normal),k=wide/w,tall=mask.length/wide,on=(x,y)=>{const i=Math.round(x*k),j=Math.round(y*k);return i>=0&&j>=0&&i<wide&&j<tall&&mask[j*wide+i]>0;};
    const p=[(point[0]-w/2)/f,(point[1]-h/2)/f,1],c=dot(n,p);if(Math.abs(c)<.2*Math.hypot(...p))return null;
    const flat=v=>unit(add(v,scale(n,-dot(v,n)))),lies=up?Math.abs(dot(n,up))>.77:n[1]*-Math.sign(c)<-.3,down=flat(up&&!lies?scale(up,-1):scale(cross(n,cross(p,[0,1,0])),c<0?1:-1)),right=cross(down,n),near=.5*Math.max(box[2]-box[0],box[3]-box[1]),N=90,votes=new Float64Array(N);let all=0;
    const soft=(x,y)=>(4*gray[y*w+x]+2*(gray[y*w+x-1]+gray[y*w+x+1]+gray[(y-1)*w+x]+gray[(y+1)*w+x])+gray[(y-1)*w+x-1]+gray[(y-1)*w+x+1]+gray[(y+1)*w+x-1]+gray[(y+1)*w+x+1])/16;
    const x0=Math.max(4,Math.floor(box[0])),x1=Math.min(w-5,Math.ceil(box[2])),y0=Math.max(4,Math.floor(box[1])),y1=Math.min(h-5,Math.ceil(box[3])),W=x1-x0+1,H=y1-y0+1;if(W<12||H<12)return null;
    const S=new Float32Array(W*H);for(let y=0;y<H;y++)for(let x=0;x<W;x++)S[y*W+x]=soft(x+x0,y+y0);
    const slope=(x,y)=>{const i=y*W+x;return [S[i-W+1]+2*S[i+1]+S[i+W+1]-S[i-W-1]-2*S[i-1]-S[i+W-1],S[i+W-1]+2*S[i+W]+S[i+W+1]-S[i-W-1]-2*S[i-W]-S[i-W+1]];};
    for(let y=2;y<H-2;y++)for(let x=2;x<W-2;x++){
      if(!on(x+x0,y+y0))continue;const [u,v]=slope(x,y),m=Math.hypot(u,v);if(m<40)continue;
      // Only the crest of each edge, where its direction is cleanest.
      const [a,b]=Math.abs(u)>Math.abs(v)?[1,0]:[0,1];if(m<Math.hypot(...slope(x-a,y-b))||m<Math.hypot(...slope(x+a,y+b)))continue;
      const X=x+x0,Y=y+y0,q=[(X-w/2)/f,(Y-h/2)/f,1],d=cross(n,cross(q,[-v,u,0])),l=Math.hypot(...d);if(!(l>1e-9))continue;
      // The object's own border says more about its shape than its print does.
      const border=on(X-4,Y)&&on(X+4,Y)&&on(X,Y-4)&&on(X,Y+4)?1:2.5,weight=border*Math.min(m,250)*Math.exp(-((X-point[0])**2+(Y-point[1])**2)/(2*near*near));
      const t=Math.atan2(dot(d,right),dot(d,down))*2/Math.PI,i=((t-Math.floor(t))*N)%N,j=Math.floor(i);votes[j]+=weight*(1-i+j);votes[(j+1)%N]+=weight*(i-j);all+=weight;
    }
    let best=0,at=0;const sum=new Float64Array(N);
    for(let i=0;i<N;i++){for(let j=-7;j<=7;j++)sum[i]+=votes[(i+j+N)%N]*(1-(j/8)**2);if(sum[i]>best){best=sum[i];at=i;}}
    // Next to an even spread over all directions, and to the best direction that has nothing to do with this one.
    const even=all*10.6/N;let other=0;for(let i=0;i<N;i++)if(Math.min(Math.abs(i-at),N-Math.abs(i-at))>16)other=Math.max(other,sum[i]);
    const a=sum[(at+N-1)%N],b=sum[(at+1)%N],square=t=>t-Math.round(2*t/Math.PI)*Math.PI/2,clear=best>1.9*even&&best>1.3*other;let turn=square((at+(a-b)/(2*(a-2*best+b)||1))*Math.PI/180);
    // What stands up straight is upright in the picture too, give or take. What lies there can be turned any way.
    if(!lies){if(!clear||Math.abs(turn)>(up?.14:.3))turn=0;}
    else if(!clear){
      // Few straight edges, such as on a shoe: then along its length.
      let k0=0,ka=0,kb=0,aa=0,ab=0,bb=0;for(let y=0;y<tall;y+=2)for(let x=0;x<wide;x+=2)if(mask[y*wide+x]>0){const q=[(x/k-w/2)/f,(y/k-h/2)/f,1],D=c/dot(n,q);if(!(D>0&&D<3))continue;const X=add(scale(q,D),scale(p,-1)),i=dot(X,right),j=dot(X,down),m=D**3;k0+=m;ka+=m*i;kb+=m*j;aa+=m*i*i;ab+=m*i*j;bb+=m*j*j;}
      aa=aa/k0-(ka/k0)**2;bb=bb/k0-(kb/k0)**2;ab=ab/k0-ka*kb/k0/k0;const g=Math.hypot(aa-bb,2*ab);turn=aa+bb+g>2*(aa+bb-g)?square(.5*Math.atan2(2*ab,bb-aa)):0;
    }
    return {down:add(scale(down,Math.cos(turn)),scale(right,Math.sin(turn))),turn,true:true};
  }
  /** How a square lies on a flat side whose place is known: {right,down} as steps in the room for a spot one unit
   *  deep, `at` its middle in the picture and `size` its side, or no size when the outline is not a rectangle.
   *  `normal` is in the camera of the tapped picture. */
  function layOn(normal,{width,height,focal},outline,mask,wide){
    const f=focal,n=unit(normal),ray=(x,y)=>[(x-width/2)/f,(y-height/2)/f,1],[px,py]=outline.point,p=ray(px,py),D=dot(n,p);if(Math.abs(D)/Math.hypot(...p)<.08)return null;
    const lift=(x,y)=>{const v=ray(x,y),t=dot(n,v);return t*D>1e-4?scale(v,D/t):null;},toward=(dx,dy)=>{const q=lift(px+dx,py+dy);return q&&unit(add(q,scale(p,-1)));};
    // Upright as the person sees it, or along the lines on that side.
    const guide=outline.across,way=v=>[f*(v[0]-p[0]*v[2]),f*(v[1]-p[1]*v[2])],g=guide&&!guide.true&&way(guide.down);let down=guide?.true?guide.down:g&&Math.hypot(...g)>1e-6?toward(g[0]/Math.hypot(...g),g[1]/Math.hypot(...g)):toward(0,1);if(!down)return null;
    let right=unit(cross(down,n));if(way(right)[0]*way(down)[1]-way(right)[1]*way(down)[0]<0)right=scale(right,-1);
    const k=width/wide,tall=mask.length/wide,edge=[];let cut=false,area=0;
    for(let y=0;y<tall;y+=2){let a=-1,b=-1;for(let x=0;x<wide;x++)if(mask[y*wide+x]>0){if(a<0)a=x;b=x;area++;}if(a<0)continue;if(y<3||y>tall-4||a<3||b>wide-4)cut=true;for(const x of [a,b]){const q=lift(x*k,y*k);if(!q)return {right,down,at:[px,py]};edge.push([dot(add(q,scale(p,-1)),right),dot(add(q,scale(p,-1)),down),x,y]);}}
    if(!cut&&edge.length>16&&!outline.stay){
      const ring=hull(edge),flat=hull(edge.map(e=>[e[2],e[3]]));let best=null;
      for(let i=0;i<90;i++){const t=(i-45)*Math.PI/180,c=Math.cos(t),s=Math.sin(t);let a=1e9,b=-1e9,l=1e9,h=-1e9;for(const [x,y] of ring){const u=c*x+s*y,v=-s*x+c*y;a=Math.min(a,u);b=Math.max(b,u);l=Math.min(l,v);h=Math.max(h,v);}const m=(b-a)*(h-l);if(!best||m<best.m)best={m,c,s,u:(a+b)/2,v:(l+h)/2,w:b-a,h:h-l};}
      if(span(ring)>.88*best.m&&area>.46*span(flat)){
        const {c,s,u,v}=best,x=c*u-s*v,y=s*u+c*v,q=add(p,add(scale(right,x),scale(down,y)));
        const R=add(scale(right,c),scale(down,s)),B=add(scale(right,-s),scale(down,c)),at=[f*q[0]/q[2]+width/2,f*q[1]/q[2]+height/2];
        // Its middle, unless that is far from the tap: then it is only a part that happens to have straight sides from here.
        if(Math.hypot(at[0]-px,at[1]-py)<.36*f*Math.min(best.w,best.h)/q[2])return {right:R,down:B,at,whole:true,size:.82*Math.min(best.w,best.h)/q[2]};
      }
    }
    // Any other shape: a square inside the outline where the tap was. It moves only as far as it takes to have room, because
    // what lies farther off, such as the seat of a chair, is often another side.
    const on=(u,v)=>{const q=add(p,add(scale(right,u),scale(down,v)));if(q[2]<1e-4)return 0;const x=Math.round((f*q[0]/q[2]+width/2)/k),y=Math.round((f*q[1]/q[2]+height/2)/k);return x<0||y<0||x>=wide||y>=tall?0:mask[y*wide+x]>0?1:0;};
    let most=0;for(const [u,v] of edge)most=Math.max(most,Math.abs(u),Math.abs(v));if(!most)return {right,down,at:[px,py]};
    const spots=[];const reach=outline.stay?1:6;
    for(let i=-reach;i<=reach;i++)for(let j=-reach;j<=reach;j++){
      const u=i*.05*most,v=j*.05*most;if(!on(u,v))continue;let low=0,high=2*most;
      for(let step=0;step<7;step++){const size=(low+high)/2;let n=0;for(let a=-4;a<=4;a++)for(let b=-4;b<=4;b++)n+=on(u+a*size/8,v+b*size/8);if(n>=79)low=size;else high=size;}
      const q=add(p,add(scale(right,u),scale(down,v)));spots.push({size:low,u,v,shown:low/q[2],off:Math.hypot(q[0]/q[2]-p[0],q[1]/q[2]-p[1])});
    }
    const roomy=.6*Math.max(0,...spots.map(q=>q.shown));let best=null;for(const q of spots){q.score=Math.min(q.shown,roomy)*1.5+.1*q.shown-q.off-4*Math.max(0,q.off-.3*q.shown);if(!best||q.score>best.score)best=q;}
    if(!best||!(best.size>0))return {right,down,at:[px,py]};
    const q=add(p,add(scale(right,best.u),scale(down,best.v)));return {right,down,at:[f*q[0]/q[2]+width/2,f*q[1]/q[2]+height/2],size:.84*best.size/q[2],room:.94*best.size/q[2]};
  }
  /** Width over height of four corners in the picture as they lie on a flat side with this normal, or 0 when they are not
   *  about square at each corner there. */
  function squared(normal,quad,{width,height,focal:f}){
    const X=quad.map(([x,y])=>{const v=[(x-width/2)/f,(y-height/2)/f,1];return scale(v,1/dot(normal,v));}),side=(i,k)=>add(X[(i+k)%4],scale(X[i],-1)),long=i=>Math.hypot(...side(i,1));
    return X.every((_,i)=>Math.abs(dot(unit(side(i,1)),unit(side(i,3))))<.3)?(long(0)+long(2))/(long(1)+long(3)):0;
  }
  function hull(points){
    const p=points.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]),half=list=>{const o=[];for(const q of list){while(o.length>1&&(o.at(-1)[0]-o.at(-2)[0])*(q[1]-o.at(-2)[1])-(o.at(-1)[1]-o.at(-2)[1])*(q[0]-o.at(-2)[0])<=0)o.pop();o.push(q);}o.pop();return o;};
    return [...half(p),...half(p.reverse())];
  }
  const span=p=>Math.abs(p.reduce((s,a,i)=>{const b=p[(i+1)%p.length];return s+a[0]*b[1]-b[0]*a[1];},0))/2;
  const fromSpec=spec=>spec.kind==='cylinder'?new Cylinder(spec):spec.kind==='sheet'?new Sheet(spec):new Plane(spec);

  /** Least-squares cylinder pose from surface points and pixels, ignoring outliers.
   *  `steps` lists the pixel error at which a point stops counting, in turn. */
  function fitPose(surface,uvs,pixels,start,steps=[24,10,5,3,3]){
    let s=start.slice();const X=uvs.map(uv=>surface.point(uv)),f=surface.f;
    for(const limit of steps)for(let pass=0;pass<2;pass++){
      const A=Array.from({length:6},()=>new Array(7).fill(0));let used=0;
      for(let i=0;i<X.length;i++){
        const [a,b,c]=X[i],rx=s[0]*a+s[1]*b+s[2]*c,ry=s[3]*a+s[4]*b+s[5]*c,rz=s[6]*a+s[7]*b+s[8]*c;
        const x=rx+s[9],y=ry+s[10],z=rz+s[11];if(z<1e-3)continue;
        const ex=pixels[i][0]-(f*x/z+surface.cx),ey=pixels[i][1]-(f*y/z+surface.cy),q=(ex*ex+ey*ey)/(limit*limit);
        if(q>=1)continue;used++;
        const w=(1-q)**2,iz=f/z,px=-f*x/(z*z),py=-f*y/(z*z);
        const jx=[px*ry,iz*rz-px*rx,-iz*ry,iz,0,px],jy=[-iz*rz+py*ry,-py*rx,iz*rx,0,iz,py];
        for(let r=0;r<6;r++){for(let k=r;k<6;k++)A[r][k]+=w*(jx[r]*jx[k]+jy[r]*jy[k]);A[r][6]+=w*(jx[r]*ex+jy[r]*ey);}
      }
      if(used<6)return null;
      for(let r=0;r<6;r++){for(let k=0;k<r;k++)A[r][k]=A[k][r];A[r][r]*=1+1e-4;}
      const d=solve(A);if(!d||d.some(v=>!Number.isFinite(v)))return null;
      s=[...multiply(rotation(d),s),s[9]+d[3],s[10]+d[4],s[11]+d[5]];
      if(Math.hypot(...d)<1e-6)break;
    }
    return s[11]>0?s:null;
  }
  function rotation([x,y,z]){
    const t=Math.hypot(x,y,z);if(t<1e-12)return [1,0,0,0,1,0,0,0,1];
    x/=t;y/=t;z/=t;const c=Math.cos(t),s=Math.sin(t),k=1-c;
    return [c+x*x*k,x*y*k-z*s,x*z*k+y*s,y*x*k+z*s,c+y*y*k,y*z*k-x*s,z*x*k-y*s,z*y*k+x*s,c+z*z*k];
  }
  return {cross,dot,unit,Plane,Cylinder,cylinderFrom,fromSpec,fitPose,rotation,invert,multiply,apply,quadMap,solve,bandOf,grain,layOn,squared,FOCAL};
});
