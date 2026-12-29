/* Carries the design along in the pictures the tracker had no time for.
 *
 * The tracker needs longer for a picture than the camera, so its answer is always a few pictures old. Every camera picture
 * is shown at once all the same: here is worked out how the object under the design moved from each picture to the
 * next, and the design of the last answer goes along with that. This is quick, as it compares the brightness of a few
 * hundred spots directly. It would drift in the long run, but never has to last for more than a few pictures.
 */
(function(root,factory){
  if(typeof module==='object'&&module.exports)module.exports=factory();else root.PhoneRide=factory();
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const LEVELS=4,SEARCH=6;         // halvings of the picture, and how far it is searched in the smallest one, in its pixels
  const FADE=.85;                  // how much of a correction by the tracker is still to be made up one picture later
  const KEEP=90;                   // pictures remembered
  const STRAY=.03;                 // how far the object may move differently from the whole picture, in picture heights
  const STIFF=1;                  // how much more the turn and stretch of the whole picture count than where it went, on a small part of it
  const NEAR=.09;                  // how far around the tapped spot belongs to the object for sure, in picture heights
  const PLAIN=5.5;                 // with less to see than this under the design, what is around it on the same side counts as well
  const HOLD=.001;                 // how much the whole picture's movement counts for what is under the design. More pulls it along with the background
  const SAME=[1,0,0,0,1,0];
  const after=(a,b)=>[a[0]*b[0]+a[1]*b[3],a[0]*b[1]+a[1]*b[4],a[0]*b[2]+a[1]*b[5]+a[2],a[3]*b[0]+a[4]*b[3],a[3]*b[1]+a[4]*b[4],a[3]*b[2]+a[4]*b[5]+a[5]];

  const back=M=>{const d=M[0]*M[4]-M[1]*M[3];return [M[4]/d,-M[1]/d,(M[1]*M[5]-M[4]*M[2])/d,-M[3]/d,M[0]/d,(M[3]*M[2]-M[0]*M[5])/d];};
  const move=(p,M)=>{const o=new Float32Array(p.length);for(let i=0;i<p.length;i+=2){o[i]=M[0]*p[i]+M[1]*p[i+1]+M[2];o[i+1]=M[3]*p[i]+M[4]*p[i+1]+M[5];}return o;};
  /** How much there is to see on the spots, in the picture of half the size: the mean step in brightness, along the weaker of two directions. */
  function seams({a,w,h},spots){
    let xx=0,yy=0,xy=0,n=0;for(let i=0;i<spots.length;i+=2){const x=Math.round(spots[i]/2),y=Math.round(spots[i+1]/2);if(x<1||y<1||x>w-2||y>h-2)continue;const p=y*w+x,u=(a[p+1]-a[p-1])/2,v=(a[p+w]-a[p-w])/2;xx+=u*u;yy+=v*v;xy+=u*v;n++;}
    return Math.sqrt(Math.max(0,(xx+yy-Math.hypot(xx-yy,2*xy))/2/(n||1)));
  }
  function halve({a,w,h}){
    const W=w>>1,H=h>>1,o=new Uint8Array(W*H);
    for(let y=0,k=0;y<H;y++)for(let x=0,i=2*y*w;x<W;x++,i+=2)o[k++]=(a[i]+a[i+1]+a[i+w]+a[i+w+1]+2)>>2;
    return {a:o,w:W,h:H};
  }
  /** Solves A x = b in place, or returns null. `A` holds n rows of n+1. */
  function solve(A,n){
    for(let i=0;i<n;i++){
      let p=i;for(let r=i+1;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;if(Math.abs(A[p][i])<1e-9)return null;[A[i],A[p]]=[A[p],A[i]];
      for(let r=i+1;r<n;r++){const f=A[r][i]/A[i][i];for(let c=i;c<=n;c++)A[r][c]-=f*A[i][c];}
    }
    for(let i=n-1;i>=0;i--){for(let c=i+1;c<n;c++)A[i][n]-=A[i][c]*A[c][n];A[i][n]/=A[i][i];}
    return A.map(r=>r[n]);
  }
  /** The movement of `spots` ([x,y,...] in pixels of the whole picture) from picture `one` to `two`, starting from `M`.
   *  `hold`: how much `M` counts against what is seen. Returns {M,off}, `off` being the mean difference in brightness left. */
  function align(one,two,level,spots,M,rounds,hold=0){
    const {a:I,w,h}=one[level],J=two[level].a,k=1/2**level,n=spots.length/2,g=[];let cx=0,cy=0,s=1;
    for(let i=0;i<n;i++){cx+=spots[2*i]/n;cy+=spots[2*i+1]/n;}for(let i=0;i<n;i++)s=Math.max(s,Math.abs(spots[2*i]-cx),Math.abs(spots[2*i+1]-cy));
    for(let i=0;i<n;i++){
      const x=(spots[2*i]+.5)*k-.5,y=(spots[2*i+1]+.5)*k-.5,X=Math.round(x),Y=Math.round(y);if(X<1||Y<1||X>w-2||Y>h-2)continue;const p=Y*w+X;
      g.push([(X+.5)/k-.5,(Y+.5)/k-.5,I[p],(I[p+1]-I[p-1])/2*k,(I[p+w]-I[p-w])/2*k]);
    }
    if(g.length<30)return null;
    // The movement as seen from the middle of the spots.
    let q=[M[0]*cx+M[1]*cy+M[2]-cx,(M[0]-1)*s,M[1]*s,M[3]*cx+M[4]*cy+M[5]-cy,M[3]*s,(M[4]-1)*s,1,0],off=1e9;const first=q.slice();
    let grain=0;for(const e of g)grain+=e[3]*e[3]+e[4]*e[4];grain=hold*(grain/g.length+.5)*g.length;
    const seen=new Float32Array(g.length),out=new Uint8Array(g.length);
    for(let round=0;round<=rounds;round++){
      let sum=0,all=0;
      for(let i=0;i<g.length;i++){
        const e=g[i],u=(e[0]-cx)/s,v=(e[1]-cy)/s,x=(e[0]+q[0]+q[1]*u+q[2]*v+.5)*k-.5,y=(e[1]+q[3]+q[4]*u+q[5]*v+.5)*k-.5,X=Math.floor(x),Y=Math.floor(y);
        if(X<0||Y<0||X>w-2||Y>h-2){out[i]=1;continue;}out[i]=0;const a=x-X,b=y-Y,p=Y*w+X;
        seen[i]=(J[p]*(1-a)+J[p+1]*a)*(1-b)+(J[p+w]*(1-a)+J[p+w+1]*a)*b-q[6]*e[2]-q[7];sum+=Math.abs(seen[i]);all++;
      }
      if(all<30)return null;off=sum/all;if(round===rounds)break;
      const A=Array.from({length:8},()=>new Float64Array(9)),most=Math.max(1.5,1.5*off),j=new Float64Array(8);
      for(let i=0;i<g.length;i++){
        if(out[i])continue;const e=g[i],u=(e[0]-cx)/s,v=(e[1]-cy)/s,r=seen[i],t=Math.abs(r)>most?most/Math.abs(r):1;
        j[0]=e[3];j[1]=e[3]*u;j[2]=e[3]*v;j[3]=e[4];j[4]=e[4]*u;j[5]=e[4]*v;j[6]=-e[2];j[7]=-1;
        for(let a=0;a<8;a++){const c=t*j[a];for(let b=a;b<8;b++)A[a][b]+=c*j[b];A[a][8]-=c*r;}
      }
      for(let a=0;a<8;a++)for(let b=0;b<a;b++)A[a][b]=A[b][a];
      for(let a=0;a<6;a++){const c=a%3?STIFF*grain:grain;A[a][a]+=c+1e-6;A[a][8]+=c*(first[a]-q[a]);}A[6][6]+=1e-3*g.length;A[7][7]+=1e-3*g.length;A[6][8]+=1e-3*g.length*(1-q[6]);
      const d=solve(A,8);if(!d)return null;q=q.map((x,i)=>x+d[i]);if(Math.hypot(d[0],d[3])<.01&&Math.hypot(d[1],d[2],d[4],d[5])<.01)round=Math.max(round,rounds-1);
    }
    const m=[1+q[1]/s,q[2]/s,0,q[4]/s,1+q[5]/s,0];m[2]=q[0]+cx-m[0]*cx-m[1]*cy;m[5]=q[3]+cy-m[3]*cx-m[4]*cy;
    return m.every(Number.isFinite)&&Math.abs(m[0]-1)+Math.abs(m[1])+Math.abs(m[3])+Math.abs(m[4]-1)<.6?{M:m,off}:null;
  }
  /** How far the whole picture went, found by trying in its smallest copy. */
  function shift(one,two){
    const {a:I,w,h}=one[LEVELS-1],J=two[LEVELS-1].a,m=SEARCH;let best=1e18,at=[0,0];
    for(let dy=-m;dy<=m;dy++)for(let dx=-m;dx<=m;dx++){
      let sum=0,d=0,n=0;for(let y=m;y<h-m;y+=2)for(let x=m;x<w-m;x+=2){const e=J[(y+dy)*w+x+dx]-I[y*w+x];d+=e;sum+=e*e;n++;}
      const off=sum-d*d/n+n*.02*(dx*dx+dy*dy);if(off<best){best=off;at=[dx,dy];}
    }
    const k=2**(LEVELS-1);return [1,0,at[0]*k,0,1,at[1]*k];
  }

  class Ride {
    constructor(){this.reset();}
    reset(){this.side=null;this.ref=null;this.alone=false;this.steps=[];this.last=null;this.shown=null;this.off=null;this.base=null;}
    /** The next camera picture, numbered `id`. */
    add(gray,w,h,id){
      const now=[{a:gray,w,h}];while(now.length<LEVELS)now.push(halve(now.at(-1)));const was=this.last;this.last=now;
      if(!was||was[0].w!==w||was[0].h!==h){this.steps=[{id,M:null,whole:null}];this.shown=null;return;}
      if(!this.wide||this.wide.w!==w||this.wide.h!==h){const p=[];for(let y=6;y<h-6;y+=9)for(let x=6;x<w-6;x+=9)p.push(x,y);this.wide={p:new Float32Array(p),w,h};}
      let M=shift(was,now);for(const level of [3,2,1])M=align(was,now,level,this.wide.p,M,level===1?2:4)?.M||M;
      const whole=M,print=this.shown&&this.spots(this.shown,w,h),plain=print&&seams(was[1],print)<PLAIN,spots=plain&&this.side||print;
      if(spots){
        // The object moves a little differently from what is around it. With little to see on it, the picture as a whole counts more.
        const there=align(was,now,1,spots,M,0),a=align(was,now,1,spots,M,6,HOLD),b=a&&align(was,now,0,spots,a.M,6,HOLD),as=align(was,now,0,spots,M,0);
        if(there&&b&&as&&b.off<=as.off){let far=0;for(let i=0;i<spots.length;i+=20){const x=spots[i],y=spots[i+1];far=Math.max(far,Math.hypot((b.M[0]-M[0])*x+(b.M[1]-M[1])*y+b.M[2]-M[2],(b.M[3]-M[3])*x+(b.M[4]-M[4])*y+b.M[5]-M[5]));}if(far<STRAY*h){M=this.lock(was,now,spots,b.M,b.off);}else this.ref=null;}else this.ref=null;
      }
      this.steps.push({id,M,whole});if(this.side)this.side=move(this.side,M);if(this.steps.length>KEEP)this.steps.shift();if(this.alone&&this.shown)this.shown=this.carry(this.shown,M);
    }
    /** Small errors from picture to picture add up. So the object is also compared with how it looked some pictures ago. */
    lock(was,now,spots,M,off){
      const p=this.ref;
      if(p){
        const to=after(M,p.M),a=align(p.pic,now,0,p.spots,to,4,.002);
        if(a&&a.off<1.6*Math.max(off,1)+1){
          let far=0;for(let i=0;i<p.spots.length;i+=20){const x=p.spots[i],y=p.spots[i+1];far=Math.max(far,Math.hypot((a.M[0]-to[0])*x+(a.M[1]-to[1])*y+a.M[2]-to[2],(a.M[3]-to[3])*x+(a.M[4]-to[4])*y+a.M[5]-to[5]));}
          if(far<3){M=after(a.M,back(p.M));p.M=a.M;p.age++;const m=a.M;if(p.age<15&&Math.abs(m[0]-1)+Math.abs(m[1])+Math.abs(m[3])+Math.abs(m[4]-1)<.35)return M;}
        }
      }
      this.ref={pic:now,M:SAME,age:0,spots:move(spots,M)};return M;
    }
    /** The person moved the design: the next one shows at once where it belongs. */
    put(){this.shown=this.off=null;}
    /** Until something is drawn, what lies around the tapped spot [x,y] in the newest picture is followed. */
    tap(x,y){
      const {w,h}=this.last[0],N=10,s=NEAR*h/N,p=[],at=(i,j)=>[(x+i*s+.5)/w*2-1,1-(y+j*s+.5)/h*2,0,0,0,0,1];
      for(let j=-N;j<N;j++)for(let i=-N;i<N;i++)if((i+.5)**2+(j+.5)**2<N*N)p.push(...at(i,j),...at(i,j+1),...at(i+1,j));this.shown=new Float32Array(p);this.alone=true;
    }
    /** Spots of the object under the design, or null when hardly any is in view. */
    spots(mesh,w,h){
      const p=[];for(let i=0;i<mesh.length;i+=21){
        if(mesh[i+6]<.3||mesh[i+13]<.3||mesh[i+20]<.3)continue;const X=[0,7,14].map(k=>(mesh[i+k]+1)/2*w-.5),Y=[1,8,15].map(k=>(1-mesh[i+k])/2*h-.5);
        p.push((X[0]+X[1]+X[2])/3,(Y[0]+Y[1]+Y[2])/3,(X[0]+X[1])/2,(Y[0]+Y[1])/2);
      }
      return p.length>120?new Float32Array(p):null;
    }
    /** The movement since picture `id`, or null when that is not known any more. */
    since(id,what='M'){let i=this.steps.length-1,M=SAME;for(;i>=0&&this.steps[i].id!==id;i--){if(!this.steps[i][what])return null;M=after(M,this.steps[i][what]);}return i<0?null:M;}
    /** The same for the picture as a whole. The tracker looks for its corners there after the pictures it had to leave out. */
    went(id){return this.since(id,'whole');}
    /** Where the spot [x,y] of the newest picture was in picture `id`. */
    back(x,y,id){const M=this.since(id)||SAME,d=M[0]*M[4]-M[1]*M[3],u=x-M[2],v=y-M[5];return [(M[4]*u-M[1]*v)/d,(M[0]*v-M[3]*u)/d];}
    carry(mesh,M){
      const {w,h}=this.last[0],o=mesh.slice();for(let i=0;i<o.length;i+=7){const x=(mesh[i]+1)/2*w-.5,y=(1-mesh[i+1])/2*h-.5;o[i]=(M[0]*x+M[1]*y+M[2]+.5)/w*2-1;o[i+1]=1-(M[3]*x+M[4]*y+M[5]+.5)/h*2;}return o;
    }
    /** Where to draw the design in the newest picture. `mesh` is where the last answer has it, in picture `id`. A newer
     *  answer that differs from the ride so far is made up for over a few pictures. Null when it is too old.
     *  `what` is drawn: one thing does not turn into another. */
    show(mesh,id,what='design',side=null){
      if(this.what!==what){this.what=what;this.shown=this.off=this.base=null;}
      const M=this.since(id);if(!M){this.shown=this.off=this.side=null;return null;}this.alone=false;
      const out=this.carry(mesh,M),step=this.steps.at(-1),n=mesh.length/7,again=this.at===step.id;
            if(this.shown?.length===mesh.length&&step.M){
        if(this.base!==mesh){const due=again?this.shown:this.carry(this.shown,step.M);this.off=new Float32Array(2*n);for(let i=0;i<n;i++){this.off[2*i]=due[7*i]-out[7*i];this.off[2*i+1]=due[7*i+1]-out[7*i+1];}}
        if(this.off)for(let i=0;i<n;i++){if(!again){this.off[2*i]*=FADE;this.off[2*i+1]*=FADE;}out[7*i]+=this.off[2*i];out[7*i+1]+=this.off[2*i+1];}
      }else this.off=null;
      if(this.base!==mesh)this.side=side&&move(side,M);this.base=mesh;this.at=step.id;return this.shown=out;
    }
  }
  return {Ride,align,shift,halve,LEVELS};
});
