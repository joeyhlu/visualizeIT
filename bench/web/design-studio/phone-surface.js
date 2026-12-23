/* The shape a design is attached to, and how it appears in a camera frame.
 * Plain geometry shared by the page and the tracking worker.
 *
 * Surface coordinates: a plane uses pixels of the tapped frame; a cylinder uses
 * (angle around the axis, height along it), with the tapped side at angle 0.
 * A state places the surface in one frame: a 3x3 homography from the tapped
 * frame for a plane, or [rotation 9, translation 3] for a cylinder. */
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
      this.radius=spec.radius;this.taper=spec.taper||0;this.start=spec.start;
    }
    /** A cup widens along its axis by `taper` for each unit of height. */
    point([a,h]){const r=this.radius+this.taper*h;return [r*Math.sin(a),h,-r*Math.cos(a)];}
    project(uv,s){
      const X=this.point(uv),n=[Math.sin(uv[0]),-this.taper,-Math.cos(uv[0])];
      const x=s[0]*X[0]+s[1]*X[1]+s[2]*X[2]+s[9],y=s[3]*X[0]+s[4]*X[1]+s[5]*X[2]+s[10],z=s[6]*X[0]+s[7]*X[1]+s[8]*X[2]+s[11];
      if(z<1e-3)return null;
      const nx=s[0]*n[0]+s[1]*n[1]+s[2]*n[2],ny=s[3]*n[0]+s[4]*n[1]+s[5]*n[2],nz=s[6]*n[0]+s[7]*n[1]+s[8]*n[2];
      return [this.f*x/z+this.cx,this.f*y/z+this.cy,-(nx*x+ny*y+nz*z)/Math.hypot(x,y,z)/Math.hypot(1,this.taper)];
    }
    /** Radians between the directions two frames see the object from. */
    turned(a,b){
      const eye=s=>unit([-(s[0]*s[9]+s[3]*s[10]+s[6]*s[11]),-(s[1]*s[9]+s[4]*s[10]+s[7]*s[11]),-(s[2]*s[9]+s[5]*s[10]+s[8]*s[11])]);
      return Math.acos(Math.min(1,Math.max(-1,dot(eye(a),eye(b)))));
    }
    lifter(s){
      // The camera centre and a ray in object space, met with x² + z² = (r + taper·y)².
      const back=(a,b,c)=>[s[0]*a+s[3]*b+s[6]*c,s[1]*a+s[4]*b+s[7]*c,s[2]*a+s[5]*b+s[8]*c];
      const o=scale(back(s[9],s[10],s[11]),-1),g=this.taper,e=this.radius+g*o[1],k=o[0]*o[0]+o[2]*o[2]-e*e;
      return (x,y)=>{
        const d=back((x-this.cx)/this.f,(y-this.cy)/this.f,1),a=d[0]*d[0]+d[2]*d[2]-g*g*d[1]*d[1],b=o[0]*d[0]+o[2]*d[2]-g*e*d[1],q=b*b-a*k;
        if(q<0||a<1e-9)return null;
        const t=(-b-Math.sqrt(q))/a;if(t<=0)return null;
        return [Math.atan2(o[0]+t*d[0],-(o[2]+t*d[2])),o[1]+t*d[1]];
      };
    }
    lift(x,y,s){return this.lifter(s)(x,y);}
  }

  /** A cylinder whose outline runs through `left` and `right` (pixels either side
   *  of the tapped height), with its axis along `axis` in the picture and leaning
   *  away from the camera by `tilt` radians. */
  function cylinderFrom({width,height,left,right,axis,tilt}){
    const f=FOCAL*Math.max(width,height),ray=p=>unit([(p[0]-width/2)/f,(p[1]-height/2)/f,1]);
    const d=unit([axis[0]*Math.cos(tilt),axis[1]*Math.cos(tilt),Math.sin(tilt)]);
    const a=ray(left),b=ray(right),na=unit(cross(d,a)),nb=unit(cross(d,b));
    const half=Math.acos(Math.min(1,Math.max(-1,dot(na,nb))))/2,middle=unit(add(na,nb));
    let c=unit(add(a,b));c=unit(add(c,scale(middle,-dot(c,middle))));
    const away=add(c,scale(d,-dot(c,d))),radius=Math.hypot(...away)*Math.sin(half);
    if(!(radius>1e-3)||!(radius<.9))return null;
    const z=unit(away),y=d,x=cross(y,z);               // z points from the camera into the object
    return new Cylinder({kind:'cylinder',width,height,radius,tilt,start:[x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2],...c]});
  }
  const fromSpec=spec=>spec.kind==='cylinder'?new Cylinder(spec):new Plane(spec);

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
  return {cross,dot,unit,Plane,Cylinder,cylinderFrom,fromSpec,fitPose,rotation,invert,multiply,apply,quadMap,solve,FOCAL};
});
