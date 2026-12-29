/* Holds a design to the very spot of the object it was put on.
 *
 * phone-live.js works out where the design is from the camera's place in the room and the measured shape of the
 * object. Both are a little off, and with every step to the side that error shows as sliding. Here the picture under
 * the design is compared with how that spot looked when it was tapped, turned and bent the way the shape says it should
 * look by now. What is left of a difference is the slide, and it is taken out in the same frame.
 * Where there is nothing to see on the object the design keeps to its place in the room. */
(function(root,factory){
  const node=typeof module==='object'&&module.exports,api=factory(node?require('./phone-surface.js'):root.PhoneSurface);
  if(node)module.exports=api;else root.PhoneGrip=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(Surface){
  'use strict';
  const LOOKS=14;                  // pictures of the spot that are kept, from different sides
  const OTHER=.13;                 // how differently the spot must be seen before it is worth another picture
  const SPOTS=50;                  // marks compared in each
  const SOFT=1;                    // how far marks may be off a plain stretch while the shape is not known, in pixels
  const MANY=18;                   // marks from which on the most of them are asked when they do not agree
  const LEAST=6;                   // marks that must agree
  const ENOUGH=20;                 // marks wanted before the surroundings are left out
  const PAIRS=60,MOST=18;          // pairs of pictures whose marks are remembered, and those used to measure the shape
  const GREY=900;                  // how much grey values differ between two pictures of the same thing, squared and summed over a mark
  const PLAIN=4;                   // how much there must be to see on a mark
  const FAST=.94;                  // how quickly a correction fades that nothing on the object bears out, per frame
  const SAME=[1,0,0,0,1,0];
  const after=(a,b)=>[a[0]*b[0]+a[1]*b[3],a[0]*b[1]+a[1]*b[4],a[0]*b[2]+a[1]*b[5]+a[2],a[3]*b[0]+a[4]*b[3],a[3]*b[1]+a[4]*b[4],a[3]*b[2]+a[4]*b[5]+a[5]];
  const at=(m,x,y)=>[m[0]*x+m[1]*y+m[2],m[3]*x+m[4]*y+m[5]];
  const undo=m=>{const d=m[0]*m[4]-m[1]*m[3];if(!(Math.abs(d)>1e-6))return null;const a=m[4]/d,b=-m[1]/d,c=-m[3]/d,e=m[0]/d;return [a,b,-a*m[2]-b*m[5],c,e,-c*m[2]-e*m[5]];};

  /** Every picture here is {mat,x,y,k}: the part of the camera picture that starts at x, y, with k pixels for each one of
   *  the camera picture as phone-live.js sees it. Places are always in pixels of the latter. */
  const into=(q,[x,y])=>[(x-q.x+.5)*q.k-.5,(y-q.y+.5)*q.k-.5],outof=(q,x,y)=>[(x+.5)/q.k-.5+q.x,(y+.5)/q.k-.5+q.y];
  const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  const copy=(cv,m)=>{const o=new cv.Mat();m.copyTo(o);return o;};      // clone() shares its pixels in OpenCV.js

  /** A place of the surface in one picture, as ways to and from the tapped picture. */
  function view(surface,state,fix){
    const g=Surface.fromSpec(surface),first=g.lifter(g.start),back=undo(fix),here=back&&g.lifter(state);if(!here)return null;
    return {to:(x,y)=>{const uv=first(x,y),p=uv&&g.project(uv,state);return p&&p[2]>.1?at(fix,p[0],p[1]):null;},
      from:(x,y)=>{const q=at(back,x,y),uv=here(q[0],q[1]);if(!uv||g.kind==='cylinder'&&Math.abs(uv[0])>1.5)return null;const p=g.project(uv,g.start);return p&&[p[0],p[1]];}};
  }

  /** The slopes of a picture around x, y, summed over a mark. */
  function slopes(D,w,x0,y0){
    let xx=0,xy=0,yy=0;for(let y=y0-8;y<=y0+8;y++)for(let x=x0-8;x<=x0+8;x++){const k=y*w+x,gx=(D[k+1]-D[k-1])/2,gy=(D[k+w]-D[k-w])/2;xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;}return [xx,xy,yy];
  }

  /** How well a mark holds its place in each direction, as the inverse of its spread in pixels: the end of a line can be
   *  found exactly across the line and hardly at all along it. From the slopes of the picture around it. */
  function hold([a,b,c],floor){
    const m=(a+c)/2,d=Math.hypot((a-c)/2,b),big=m+d,small=Math.max(0,m-d),k=v=>v/(1+floor*floor*v),p=k(big),q=k(small);if(d<1e-9)return [p,0,p];
    const u=(a-c)/2/d,w=b/d;return [(p+q)/2+(p-q)/2*u,(p-q)/2*w,(p+q)/2-(p-q)/2*u];
  }

  class Grip {
    constructor(cv,{width,height}){
      Object.assign(this,{cv,width,height,looks:[],matches:[],fix:SAME,last:null,held:0,base:null,calm:false,blind:false});
      this.criteria=new cv.TermCriteria(cv.TermCriteria_EPS+cv.TermCriteria_COUNT,20,.01);
    }
    close(){for(const l of this.looks)l.image.mat.delete();this.looks=[];}
    /** `image` is the tapped picture, key frame n, `mask` the outline found in it, `spot` where the design is. */
    start(image,{n,mask,wide,spot,reach}){
      this.close();Object.assign(this,{mask,wide,spot,reach,fix:SAME,last:null,held:0,base:null,matches:[],calm:false,blind:false,adrift:false,lately:0,bent:null,sought:false,gone:0,line:null});
      const same=(x,y)=>[x,y];let l=null;
      // Little to see under the design: what is next to it on the object moves with it.
      for(let k=1;k<2.1;k*=1.4){this.reach=k*reach;const q=this.look(image,{to:same,from:same},n);if(!q)break;l?.image.mat.delete();l=q;if(l.spots.length>=ENOUGH)break;}
      if(l){this.looks.push(l);this.last=l.v;}
    }
    inside(x,y){
      const k=this.wide/this.width,tall=this.mask.length/this.wide;if(Math.hypot(x-this.spot[0],y-this.spot[1])>this.reach||!this.on(x,y))return false;
      for(const [a,b] of [[3,0],[-3,0],[0,3],[0,-3]]){const i=Math.round((y+b)*k),j=Math.round((x+a)*k);if(i<0||j<0||i>=tall||j>=this.wide||!(this.mask[i*this.wide+j]>0))return false;}return true;
    }
    /** The object has an edge at a*x+b*y+c=0 in the tapped picture. What lies beyond it is on another side, and moves differently. */
    beside(line){
      this.line=line;for(const l of this.looks)l.spots=l.spots.filter(p=>this.on(...p));
      this.matches=this.matches.map(m=>{const l=this.looks.find(q=>q.n===m.a);return {...m,marks:m.marks.filter(q=>{const p=l&&l.v.from(...q.from);return !p||this.on(...p);})};}).filter(m=>m.marks.length>=4);
    }
    on(x,y){const l=this.line;return !l||l[0]*x+l[1]*y+l[2]>0;}
    /** How the surroundings of the spot are turned and stretched in this view, from the tapped picture. */
    bend(v){
      const [x,y]=this.spot,d=.3*this.reach,a=v.to(x-d,y),b=v.to(x+d,y),c=v.to(x,y-d),e=v.to(x,y+d);if(!a||!b||!c||!e)return null;
      return [b[0]-a[0],e[0]-c[0],b[1]-a[1],e[1]-c[1]].map(q=>q/(2*d));
    }
    unlike(a,b){const d=a[0]*a[3]-a[1]*a[2];if(!(Math.abs(d)>1e-3))return 9;const [p,q,r,s]=[a[3]/d,-a[1]/d,-a[2]/d,a[0]/d];return Math.hypot(p*b[0]+q*b[2]-1,p*b[1]+q*b[3],r*b[0]+s*b[2],r*b[1]+s*b[3]-1);}
    /** Keep this picture of the spot, key frame n, with the marks on it. */
    look(image,v,n){
      const cv=this.cv,box=this.box(v,image),bend=this.bend(v);if(!box||!bend)return null;const [x0,y0,x1,y1]=box,w=x1-x0,h=y1-y0,part=image.mat.roi(new cv.Rect(x0,y0,w,h)),on=new cv.Mat.zeros(h,w,cv.CV_8UC1),found=new cv.Mat(),spots=[],step=Math.round(3*image.k);
      for(let y=0;y<h;y+=step)for(let x=0;x<w;x+=step){const q=outof(image,x+x0,y+y0),p=v.from(q[0],q[1]);if(p&&this.inside(p[0],p[1]))for(let j=0;j<step&&y+j<h;j++)on.data.fill(255,(y+j)*w+x,(y+j)*w+Math.min(w,x+step));}
      cv.goodFeaturesToTrack(part,found,SPOTS,.01,Math.max(4,.09*this.reach*image.k),on,5);
      const D=image.mat.data,W=image.mat.cols,G=GREY/image.k/image.k;
      for(let i=0;i<found.rows;i++){
        const a=found.data32F[2*i]+x0,b=found.data32F[2*i+1]+y0,p=v.from(...outof(image,a,b));if(!p)continue;const [xx,xy,yy]=slopes(D,W,Math.max(9,Math.min(W-10,Math.round(a))),Math.max(9,Math.min(image.mat.rows-10,Math.round(b))));
        if((xx+yy)/2+Math.hypot((xx-yy)/2,xy)>PLAIN*G)spots.push(p);        // the grain of the camera is no mark
      }
      for(const o of [part,on,found])o.delete();return {n,image:{...image,mat:copy(cv,image.mat)},v,spots,bend};
    }
    /** The part of a picture around the spot, in its own pixels. */
    box(v,image){
      let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;for(let i=0;i<16;i++)for(const r of [.5,1]){const a=i*Math.PI/8,q=v.to(this.spot[0]+r*this.reach*Math.cos(a),this.spot[1]+r*this.reach*Math.sin(a)),p=q&&into(image,q);if(p){x0=Math.min(x0,p[0]);y0=Math.min(y0,p[1]);x1=Math.max(x1,p[0]);y1=Math.max(y1,p[1]);}}
      const m=14;x0=Math.max(0,Math.floor(x0-m));y0=Math.max(0,Math.floor(y0-m));x1=Math.min(image.mat.cols,Math.ceil(x1+m));y1=Math.min(image.mat.rows,Math.ceil(y1+m));return x1-x0>30&&y1-y0>30?[x0,y0,x1,y1]:null;
    }
    /** Where the marks of `look` are in this picture against where `v` has them: {x,y,dx,dy,s,g}, with s the mark in the
     *  tapped picture and g how surely it was found in each direction. */
    compare(look,image,v,wide){
      const cv=this.cv,k=image.k,box=this.box(v,image);if(!box||!look.spots.length)return [];const [x0,y0,x1,y1]=box,w=x1-x0,h=y1-y0,cell=9*Math.max(1,k),C=Math.max(3,Math.round(w/cell)+1),R=Math.max(3,Math.round(h/cell)+1),mx=new cv.Mat(R,C,cv.CV_32FC1),my=new cv.Mat(R,C,cv.CV_32FC1);
      // Every ninth pixel is worked out and the rest lie between: the same to a few hundredths of a pixel.
      const sx=w/C,sy=h/R;for(let i=0;i<R;i++)for(let j=0;j<C;j++){const p=v.from(...outof(image,x0+(j+.5)*sx-.5,y0+(i+.5)*sy-.5)),o=p&&look.v.to(p[0],p[1]),q=o&&into(look.image,o);mx.data32F[i*C+j]=q?q[0]:-1e4;my.data32F[i*C+j]=q?q[1]:-1e4;}
      const size=new cv.Size(w,h),X=new cv.Mat(),Y=new cv.Mat(),was=new cv.Mat(),now=image.mat.roi(new cv.Rect(x0,y0,w,h));cv.resize(mx,X,size,0,0,cv.INTER_LINEAR);cv.resize(my,Y,size,0,0,cv.INTER_LINEAR);cv.remap(look.image.mat,was,X,Y,cv.INTER_LINEAR,cv.BORDER_CONSTANT,new cv.Scalar(128));
      const list=[];for(const s of look.spots){const o=v.to(s[0],s[1]),p=o&&into(image,o);if(p&&p[0]>x0+9&&p[1]>y0+9&&p[0]<x1-10&&p[1]<y1-10)list.push([p,s,o]);}
      const out=[];if(list.length>=LEAST){
        const a=cv.matFromArray(list.length,1,cv.CV_32FC2,list.flatMap(([p])=>[p[0]-x0,p[1]-y0])),b=copy(cv,a),c=copy(cv,a),ok=new cv.Mat(),ok2=new cv.Mat(),err=new cv.Mat(),win=new cv.Size(17,17),deep=wide?3:1,D=was.data;
        cv.calcOpticalFlowPyrLK(was,now,a,b,ok,err,win,deep,this.criteria,cv.OPTFLOW_USE_INITIAL_FLOW,1e-4);cv.calcOpticalFlowPyrLK(now,was,b,c,ok2,err,win,0,this.criteria,cv.OPTFLOW_USE_INITIAL_FLOW,1e-4);
        list.forEach(([,s,o],i)=>{
          const ax=a.data32F[2*i],ay=a.data32F[2*i+1];if(!ok.data[i]||!ok2.data[i]||Math.hypot(c.data32F[2*i]-ax,c.data32F[2*i+1]-ay)>.7)return;
          const [xx,xy,yy]=slopes(D,w,Math.round(ax),Math.round(ay));
          const G=GREY/k/k;out.push({x:o[0],y:o[1],dx:(b.data32F[2*i]-ax)/k,dy:(b.data32F[2*i+1]-ay)/k,s,g:hold([xx/G,xy/G,yy/G],.35/k),look});
        });
        for(const o of [a,b,c,ok,ok2,err])o.delete();
      }
      for(const o of [mx,my,X,Y,was,now])o.delete();return out;
    }
    /** The turn, stretch and shift that the marks agree on, on top of `fix`, or null. A large correction has to be borne
     *  out by the marks, more so once the shape is measured (`calm`). */
    agree(rows,centre,fix,calm=this.calm){
      const got=this.settled(rows,centre,fix,calm);if(rows.length<MANY||got&&got.n>=.7*rows.length)return got;
      // Many marks were found and yet few agree: then the shape is well out, and the marks say by how much.
      // On a cup that widens they do not move by one even stretch either, so each may be off by a pixel.
      const soft=rows.map(q=>({...q,g:hold(q.g,SOFT)})),start=this.majority(soft,centre),more=start&&start.n>=(calm?.65:.5)*rows.length&&start.n>1.3*(got?.n||0)?this.settled(soft,centre,fix,calm,start.a):null;
      return more&&more.n>1.3*(got?.n||0)?{...more,soft:true}:got;
    }
    /** The turn, stretch and shift that most of the marks share, tried with three of them at a time, or null. */
    majority(rows,[X,Y]){
      const r=this.reach,N=rows.length,T=rows.map(q=>[(q.x-X)/r,(q.y-Y)/r]);let best=null,seed=7;const pick=()=>(seed=seed*16807%2147483647)%N;
      for(let k=0;k<120;k++){
        const [i,j,l]=[pick(),pick(),pick()],[p,q,t]=[T[i],T[j],T[l]],u=q[0]-p[0],v=q[1]-p[1],w=t[0]-p[0],z=t[1]-p[1],D=u*z-v*w;if(Math.abs(D)<.12)continue;
        const plane=f=>{const a=rows[i][f],b=rows[j][f]-a,c=rows[l][f]-a,g=(b*z-c*v)/D,h=(c*u-b*w)/D;return [a-g*p[0]-h*p[1],g,h];},A=plane('dx'),B=plane('dy');if(Math.max(...[A[1],A[2],B[1],B[2]].map(Math.abs))>.4*r)continue;
        let n=0;for(let m=0;m<N;m++){const [x,y]=T[m],ex=rows[m].dx-A[0]-A[1]*x-A[2]*y,ey=rows[m].dy-B[0]-B[1]*x-B[2]*y;if(ex*ex+ey*ey<4)n++;}
        if(!best||n>best.n)best={n,a:[A[0],B[0],A[1],A[2],B[1],B[2]]};
      }
      return best;
    }
    settled(rows,centre,fix,calm,start=null){
      if(rows.length<LEAST)return null;const r=this.reach,[X,Y]=centre,back=undo(fix),from=at(back,X,Y),had=this.adrift?[0,0,0,0,0,0]:[X-from[0],Y-from[1],(fix[0]-1)*r,fix[1]*r,fix[3]*r,(fix[4]-1)*r];
      const give=start?.4*r:(calm?.05:rows.length<25?.04:.12)*r,far=start?60:calm?5:60,loose=[far,far,give,give,give,give];       // a few marks say where it is, not how it is bent
      let a=[0,0,0,0,0,0],n=0,off=0,M=null;
      const mid=k=>{const s=rows.map(q=>q[k]).sort((a,b)=>a-b);return s[s.length>>1];};if(start)a=start;else{a[0]=mid('dx');a[1]=mid('dy');}
      const T=rows.map(q=>[(q.x-X)/r,(q.y-Y)/r]);
      for(const limit of start?[4,3,3]:[9,6,4,3,3,3]){
        M=Array.from({length:6},()=>new Array(7).fill(0));n=0;off=0;
        rows.forEach((q,i)=>{
          const [u,v]=T[i],ex=q.dx-(a[0]+a[2]*u+a[3]*v),ey=q.dy-(a[1]+a[4]*u+a[5]*v),[A,B,C]=q.g,e=(A*ex*ex+2*B*ex*ey+C*ey*ey)/(limit*limit);if(e>=1||ex*ex+ey*ey>limit*limit)return;n++;off+=ex*ex+ey*ey;const w=(1-e)**2/(1+(2*(u*u+v*v))**2);
          const jx=[1,0,u,v,0,0],jy=[0,1,0,0,u,v],px=w*(A*q.dx+B*q.dy),py=w*(B*q.dx+C*q.dy);
          for(let j=0;j<6;j++){const ax=w*(jx[j]*A+jy[j]*B),ay=w*(jx[j]*B+jy[j]*C);for(let k=0;k<6;k++)M[j][k]+=ax*jx[k]+ay*jy[k];M[j][6]+=jx[j]*px+jy[j]*py;}
        });
        if(n<LEAST||n<.3*rows.length)return null;const sure=(M[0][0]+M[1][1])/2-Math.hypot((M[0][0]-M[1][1])/2,M[0][1]);if(sure<3)return null;
        for(let j=0;j<6;j++){const k=1/loose[j]**2;M[j][j]+=k;M[j][6]-=k*had[j];}a=Surface.solve(M);if(!a)return null;
      }
      if(Math.sqrt(off/n)>.5+.02*n)return null;         // a few marks that hardly agree: reflections, or the end of the object
      return {n,of:rows.length,off:Math.sqrt(off/n),m:[1+a[2]/r,a[3]/r,a[0]-(a[2]*X+a[3]*Y)/r,a[4]/r,1+a[5]/r,a[1]-(a[4]*X+a[5]*Y)/r],a};
    }
    /** How the design's place in view `a` lies to that in view `b`, moved by `flow`, or null. */
    between(a,b,flow=null){
      const [x,y]=this.spot;
      // On something narrow the outer points can lie past its edge.
      for(const part of [.5,.2]){const d=part*this.reach,from=[],to=[];for(const [u,w] of [[-d,-d],[d,-d],[d,d],[-d,d],[0,0]]){const p=a.to(x+u,y+w),q=b.to(x+u,y+w);if(p&&q){from.push(p);to.push(flow?at(flow,q[0],q[1]):q);}}if(from.length>3)return through(from,to);}
      return null;
    }
    /** Correct where `out` has the design in this picture. `base` changes when the shape or the map was measured again,
     *  `flow` is how the picture around the design moved since the frame before, `key` the number of a key frame. */
    hold(image,out,base,flow,key=null){
      const jump=this.base!==null&&this.base!==base,before=this.held>0?this.last:null;this.base=base;
      if(jump&&!this.lately)this.fix=SAME;
      else if(jump&&this.last&&flow){
        // Measured again: stay where it was, and let the picture say the rest.
        const v=view(out.surface,out.state,SAME),m=v&&this.between(v,this.last,flow);if(m)this.fix=this.nearer(image,out,m);
      }
      let v=view(out.surface,out.state,this.fix),got=null,moved=0,rough=false;const bend=v&&this.bend(v);let centre=v&&v.to(...this.spot);
      if(v&&bend&&centre&&this.looks.length){
        const order=this.looks.map(l=>({l,d:this.unlike(l.bend,bend)})).sort((a,b)=>a.d-b.d),use=[order[0]];const first=order.find(o=>o.l===this.looks[0]);if(first!==order[0]&&first.d<.6&&(!this.calm||key!==null||this.held<5||(this.turn=!this.turn)))use.push(first);
        for(let pass=0;pass<(this.held?1:2);pass++){
          const rows=use.flatMap(o=>o.d<.9?this.compare(o.l,image,v,!this.held&&!pass):[]);got=this.agree(rows,centre,this.fix,this.calm&&!(this.gone>9));if(!got)break;        // lost for long: then the shape was not that certain
          if(key!==null&&(this.held||pass))this.note(rows,got,centre,key);
          if(this.blind){got=null;break;}
          const p=at(got.m,...centre);moved+=Math.hypot(p[0]-centre[0],p[1]-centre[1]);this.fix=after(got.m,this.fix);v=view(out.surface,out.state,this.fix);centre=v&&v.to(...this.spot);if(!centre)break;
        }
        if(!got&&!this.blind&&key===null&&(this.sought||(this.gone=(this.gone||0)+1)%3===1)){const back=this.seek(image,out);this.sought=!!back;if(back){const was=this.last&&at(this.fix,...back.mid);got=back.got;this.fix=back.fix;moved=was?gap(was,at(this.fix,...back.mid)):back.moved;rough=back.rough&&moved>0;v=view(out.surface,out.state,this.fix);centre=v&&v.to(...this.spot);}}
        const good=got&&got.n>=10&&got.n>.5*got.of&&got.off<.8;this.want=!!good&&key===null&&order[0].d>OTHER;
        if(good&&v&&centre&&key!==null&&order[0].d>OTHER){const l=this.look(image,v,key);if(l&&l.spots.length>=LEAST){this.looks.push(l);if(this.looks.length>LOOKS)this.looks.splice(1,1)[0].image.mat.delete();}else l?.image.mat.delete();}
      }
      this.lately=got?8:Math.max(0,(this.lately||0)-1);if(got)this.held=Math.min(30,this.held+1);else{this.held=0;this.fix=this.fix.map((q,i)=>SAME[i]+(q-SAME[i])*FAST);if(this.shift()>.08*this.reach&&this.nearer(image,out,this.fix)===SAME)this.fix=SAME;v=view(out.surface,out.state,this.fix);}
      if(got)this.gone=0;
      if(got&&v)this.bent=this.bend(v)||this.bent;
      // Held in both pictures: this is how the object itself moved, better than what is around it can tell.
      const own=got&&!rough&&before&&v?this.between(before,v):null;
      this.last=v;this.info={n:got?.n||0,off:got?.off||0,moved,looks:this.looks.length,calm:this.calm,pairs:this.matches.length};
      return {state:out.surface.kind==='plane'?Surface.multiply([...this.fix,0,0,1],out.state):[...out.state.slice(0,12),...this.fix],sure:!!got,moved,flow:own,off:this.shift()};
    }
    /** The marks are lost: look for the whole spot around where it should be, small and soft, turned and stretched as the shape
     *  says or as it was last seen. {fix,got,moved} or null. */
    seek(image,out){
      const cv=this.cv,v=view(out.surface,out.state,SAME),due=v&&this.bend(v),mid=v&&v.to(...this.spot);if(!due||!mid)return null;
      const found=[due,this.bent].filter(Boolean).map(b=>this.spotted(image,mid,b)).filter(Boolean).sort((a,b)=>b.sure-a.sure)[0];if(!found)return null;
      const [p,q,r,t]=due,e=1/(p*t-q*r),[a,b,c,d]=found.bend,M=[(a*t-b*r)*e,(b*p-a*q)*e,(c*t-d*r)*e,(d*p-c*q)*e];if(!M.every(Number.isFinite))return null;
      const start=[M[0],M[1],found.at[0]-M[0]*mid[0]-M[1]*mid[1],M[2],M[3],found.at[1]-M[2]*mid[0]-M[3]*mid[1]],adrift=this.adrift;let fix=start,got=null,rough=false;this.adrift=true;
      for(let pass=0;pass<3;pass++){const g=view(out.surface,out.state,fix),centre=g&&g.to(...this.spot);got=centre&&this.agree(this.compare(found.look,image,g,!pass),centre,fix);if(!got||got.n<12||got.n<.35*got.of){got=null;break;}fix=after(got.m,fix);}
      this.adrift=adrift;if(!got){if(!found.clear)return null;const here=at(this.fix,...mid);fix=gap(found.at,here)<.15*this.reach*Math.sqrt(Math.abs(p*t-q*r))?this.fix:start;got={n:LEAST,of:LEAST,off:1};rough=true;}         // there is nothing like it around
      return {fix,got,rough,mid,moved:gap(found.at,mid)};
    }
    /** Where in this picture, near `mid`, the spot is seen with this bend: {at,bend,look,sure,clear} or null. */
    spotted(image,mid,bend){
      const cv=this.cv,[p,q,r,t]=bend,e=1/(p*t-q*r),half=.75*this.reach*Math.sqrt(Math.abs(p*t-q*r));if(!(half>12))return null;const near=this.looks.map(l=>({l,d:this.unlike(l.bend,bend)})).sort((a,b)=>a.d-b.d)[0];if(near.d>.9||near.l.spots.length<20)return null;        // on something plain only what is around it could be found
      const N=36,s=N/(2*half),wide=1.6*half,c=into(image,mid),K=s/image.k,x0=Math.max(0,Math.round(c[0]-(half+wide)*image.k)),y0=Math.max(0,Math.round(c[1]-(half+wide)*image.k)),x1=Math.min(image.mat.cols,Math.round(c[0]+(half+wide)*image.k)),y1=Math.min(image.mat.rows,Math.round(c[1]+(half+wide)*image.k)),w=Math.round((x1-x0)*K),h=Math.round((y1-y0)*K);
      if(w<N+4||h<N+4)return null;const L=near.l.image,T=N/(2*.75*this.reach)/L.k,B=near.l.bend,o=near.l.v.to(...this.spot);            // the look, as small as the picture will be
      const old=new cv.Mat(),now=new cv.Mat(),part=new cv.Mat(),mx=new cv.Mat(9,9,cv.CV_32FC1),my=new cv.Mat(9,9,cv.CV_32FC1),X=new cv.Mat(),Y=new cv.Mat(),fit=new cv.Mat(),size=new cv.Size(N,N),roi=image.mat.roi(new cv.Rect(x0,y0,x1-x0,y1-y0));let best=null;
      cv.resize(L.mat,old,new cv.Size(Math.max(4,Math.round(L.mat.cols*T)),Math.max(4,Math.round(L.mat.rows*T))),0,0,cv.INTER_AREA);cv.resize(roi,now,new cv.Size(w,h),0,0,cv.INTER_AREA);
      for(let i=0;i<9;i++)for(let j=0;j<9;j++){const x=((j+.5)/9*2-1)*half,y=((i+.5)/9*2-1)*half,a=(t*x-q*y)*e,b=(p*y-r*x)*e,z=into(L,[o[0]+B[0]*a+B[1]*b,o[1]+B[2]*a+B[3]*b]);mx.data32F[i*9+j]=(z[0]+.5)*T-.5;my.data32F[i*9+j]=(z[1]+.5)*T-.5;}
      cv.resize(mx,X,size,0,0,cv.INTER_LINEAR);cv.resize(my,Y,size,0,0,cv.INTER_LINEAR);cv.remap(old,part,X,Y,cv.INTER_LINEAR,cv.BORDER_REPLICATE);cv.matchTemplate(now,part,fit,cv.TM_CCOEFF_NORMED);
      const m=cv.minMaxLoc(fit),F=fit.data32F,W=fit.cols;let next=-1;for(let i=0;i<F.length;i++)if(Math.hypot(i%W-m.maxLoc.x,(i/W|0)-m.maxLoc.y)>7)next=Math.max(next,F[i]);
      if(m.maxVal>.6&&m.maxVal>next+.08)best={at:outof(image,x0+(m.maxLoc.x+N/2)/K-.5,y0+(m.maxLoc.y+N/2)/K-.5),bend,look:near.l,sure:m.maxVal,clear:m.maxVal>.65&&m.maxVal>next+.2};
      for(const o of [old,now,part,mx,my,X,Y,fit,roi])o.delete();return best;
    }
    /** Which correction the marks bear out after the shape or the room was measured again: `stay`, which keeps the design
     *  where the picture around it went, or none. In a quick turn few things around are followed, and `stay` can be far out. */
    nearer(image,out,stay){
      const found=fix=>{const v=view(out.surface,out.state,fix),bend=v&&this.bend(v);if(!bend||!this.looks.length)return {n:0,p:null};const look=this.looks.map(l=>({l,d:this.unlike(l.bend,bend)})).sort((a,b)=>a.d-b.d)[0].l;return {n:this.compare(look,image,v,false).length,p:v.to(...this.spot)};};
      const a=found(stay),b=found(SAME);
      // Without a mark to bear it out, a place that is turned or stretched much against the measured shape is no place to stay.
      if(a.n<LEAST&&a.p&&b.p&&(Math.hypot(stay[0]-1,stay[1],stay[3],stay[4]-1)>.35||Math.hypot(a.p[0]-b.p[0],a.p[1]-b.p[1])>.6*this.reach))return SAME;
      if(!b.p||!a.p||Math.hypot(a.p[0]-b.p[0],a.p[1]-b.p[1])<.04*this.reach)return stay;
      return a.n>=Math.max(1,b.n)||!b.n?stay:SAME;
    }
    /** How far the correction moves the spot. */
    shift(){const b=this.last&&undo(this.fix),p=b&&this.last.to(...this.spot),q=p&&at(b,...p);return q?Math.hypot(p[0]-q[0],p[1]-q[1]):0;}
    /** Remember which marks of earlier pictures are where in key frame n. */
    note(rows,{a,soft},[X,Y],n){
      const r=this.reach,by=new Map();
      for(const q of rows){const u=(q.x-X)/r,v=(q.y-Y)/r,ex=q.dx-(a[0]+a[2]*u+a[3]*v),ey=q.dy-(a[1]+a[4]*u+a[5]*v),[A,B,C]=soft?hold(q.g,SOFT):q.g;if(A*ex*ex+2*B*ex*ey+C*ey*ey>9||ex*ex+ey*ey>9||q.look.n===n)continue;const from=q.look.v.to(...q.s);if(from)(by.get(q.look.n)||by.set(q.look.n,[]).get(q.look.n)).push({from,to:[q.x+q.dx,q.y+q.dy],g:q.g});}
      for(const [k,marks] of by)if(marks.length>=4){marks.sort((x,y)=>y.g[0]+y.g[2]-x.g[0]-x.g[2]);this.matches.push({a:k,b:n,marks:marks.slice(0,30)});}
      if(this.matches.length>PAIRS)this.matches.splice(1,this.matches.length-PAIRS);this.count=(this.count||0)+1;
    }
    /** The part of the next picture that is needed sharp, {x,y,width,height} in pixels of the camera picture, or null. */
    near(){
      if(!this.last)return null;const all={mat:{cols:this.width,rows:this.height},x:0,y:0,k:1},b=this.box(this.last,all);if(!b)return null;const m=8,x=Math.max(0,b[0]-m),y=Math.max(0,b[1]-m);
      return {x,y,width:Math.min(this.width,b[2]+m)-x,height:Math.min(this.height,b[3]+m)-y};
    }
    /** Do not compare with picture n any more. The tapped one always stays. */
    forget(n){this.looks=this.looks.filter((l,i)=>{const stays=!i||l.n!==n;if(!stays)l.image.mat.delete();return stays;});}
    /** Nothing is shown in this picture. */
    skip(){this.last=null;this.held=0;}

    /** Measure the shape by the marks themselves. `make(t)` gives the shape for some small numbers t, `spread` says how
     *  far each may be from 0, `seen(shape,n)` where the shape is in key frame n as {surface,state}, or null.
     *  Returns t, or null when too little was seen from the side. */
    measure(make,spread,seen){
      const size=spread.length,all=spread.map((_,i)=>i),none=all.map(()=>0),use=this.matches.filter(m=>seen(make(none),m.a)&&seen(make(none),m.b)).slice(-MOST),rows=use.flatMap(m=>m.marks.map(q=>({...q,a:m.a,b:m.b,g:hold(q.g,.6)})));if(rows.length<20)return null;
      const run=t=>{const shape=make(t);if(!shape)return null;const at=new Map(),place=n=>{if(!at.has(n)){const s=seen(shape,n);at.set(n,s&&view(s.surface,s.state,SAME));}return at.get(n);};return rows.map(q=>{const a=place(q.a),b=place(q.b),s=a&&b&&a.from(...q.from),p=s&&b.to(...s);return p?[p[0]-q.to[0],p[1]-q.to[1]]:null;});};
      // Marks are off together, by the light or the camera's place, so hundreds of them do not say much more than a hundred.
      const held=Math.max(1,rows.length/120);
      const cost=(e,t)=>{let sum=0;e.forEach((d,i)=>{const [A,B,C]=rows[i].g,q=d?A*d[0]*d[0]+2*B*d[0]*d[1]+C*d[1]*d[1]:60;sum+=6*Math.log(1+q/6);});return sum+held*t.reduce((s,v,i)=>s+(v/spread[i])**2,0);};
      let t=none,e=run(t),now=cost(e,t),lambda=1e-3;const before=now;
      for(let round=0;round<8;round++){
        const J=t.map((_,k)=>{const d=t.slice(),h=.004;d[k]+=h;const f=run(d);return f&&f.map((q,i)=>q&&e[i]&&[(q[0]-e[i][0])/h,(q[1]-e[i][1])/h]);});if(J.some(q=>!q))break;
        const M=all.map(()=>new Array(size+1).fill(0));rows.forEach((q,i)=>{const d=e[i];if(!d||J.some(j=>!j[i]))return;const [A,B,C]=q.g,w=1/(1+(A*d[0]*d[0]+2*B*d[0]*d[1]+C*d[1]*d[1])/6);for(let j=0;j<size;j++){const a=J[j][i],x=w*(a[0]*A+a[1]*B),y=w*(a[0]*B+a[1]*C);for(let k=0;k<size;k++)M[j][k]+=x*J[k][i][0]+y*J[k][i][1];M[j][size]-=x*d[0]+y*d[1];}});
        for(let j=0;j<size;j++){M[j][j]+=held/spread[j]**2;M[j][size]-=held*t[j]/spread[j]**2;}
        let better=false;for(let k=0;k<4&&!better;k++){const d=Surface.solve(M.map((m,j)=>m.map((v,i)=>i===j?v*(1+lambda):v)));if(!d||!d.every(Number.isFinite)){lambda*=8;continue;}const q=t.map((v,i)=>v+Math.max(-.25,Math.min(.25,d[i]))),f=run(q),c=f?cost(f,q):Infinity;if(c<now){better=now-c>1e-3*now;t=q;e=f;now=c;lambda/=5;if(!better)round=99;break;}lambda*=8;}
        if(!better)break;
      }
      const off=e.filter(Boolean).map(d=>Math.hypot(...d)).sort((a,b)=>a-b);
      // How far to one side of the spot the marks lie on the whole, as a share of the reach.
      const first=make(none),on=rows.map(q=>{const r=seen(first,q.a);return view(r.surface,r.state,SAME)?.from(...q.from);}).filter(Boolean),aside=on.length?Math.hypot(...[0,1].map(i=>on.reduce((s,p)=>s+p[i]-this.spot[i],0)/on.length))/this.reach:0;
      return {aside,t,far:Math.max(...t.map((v,i)=>Math.abs(v)/spread[i])),share:e.filter((d,i)=>d&&Math.hypot(...d)<1.5).length/rows.length,off:off[off.length>>1],n:off.length,pairs:use.length,before,now};
    }
    /** The shape was measured again: say anew where each earlier picture has the spot. */
    settle(seen){
      for(const l of this.looks.slice(1)){
        const s=seen(l.n),v=s&&view(s.surface,s.state,SAME),centre=v&&v.to(...this.spot);if(!centre)continue;
        const rows=[];for(const m of this.matches){if(m.b!==l.n)continue;const from=this.looks.find(q=>q.n===m.a);if(!from||from===l)continue;for(const q of m.marks){const s=from.v.from(...q.from),p=s&&v.to(...s);if(p)rows.push({x:p[0],y:p[1],dx:q.to[0]-p[0],dy:q.to[1]-p[1],s,g:q.g});}}
        const got=this.agree(rows,centre,SAME,true);l.v=got?view(s.surface,s.state,got.m):v;l.bend=this.bend(l.v)||l.bend;
      }
    }
  }
  const ASTRAY=.011;               // how far the print may go beyond what was expected of it, in sizes of the picture
  /** How the object itself moved from one picture to the next, by the print under the design. Where the design is comes
   *  from a measurement of its own in every picture, and each is a little off to another side: drawn as they are, the
   *  design trembles. Two pictures in a row look nearly the same, so this movement is found to a tenth of a pixel, and
   *  the tapped spot rides along with it (`follows` in phone-live.js). */
  class Glue {
    constructor(grip){this.grip=grip;this.was=null;this.move=null;this.age=0;this.info=null;}
    close(){this.was?.image.mat.delete();this.was=null;}
    /** Where the marks went from the picture before to this one, against where the movement `first` takes them. */
    follow(was,image,first){
      const cv=this.grip.cv,list=[];
      for(const s of was.spots){const o=was.v.to(...s),p=o&&into(was.image,o),e=o&&at(first,...o),q=e&&into(image,e);if(q&&[[p,was.image.mat],[q,image.mat]].every(([a,m])=>a[0]>9&&a[1]>9&&a[0]<m.cols-10&&a[1]<m.rows-10))list.push([p,q,e,s]);}
      if(list.length<LEAST)return [];
      const a=cv.matFromArray(list.length,1,cv.CV_32FC2,list.flatMap(l=>l[0])),b=cv.matFromArray(list.length,1,cv.CV_32FC2,list.flatMap(l=>l[1])),c=copy(cv,a),ok=new cv.Mat(),ok2=new cv.Mat(),err=new cv.Mat(),win=new cv.Size(15,15),out=[],k=image.k,D=was.image.mat.data,W=was.image.mat.cols,G=GREY/k/k;
      // Both the same size, as the comparison needs it.
      const w=Math.max(W,image.mat.cols),h=Math.max(was.image.mat.rows,image.mat.rows),[A,B]=[was.image.mat,image.mat].map(m=>{const o=new cv.Mat();cv.copyMakeBorder(m,o,0,h-m.rows,0,w-m.cols,cv.BORDER_REPLICATE);return o;});
      cv.calcOpticalFlowPyrLK(A,B,a,b,ok,err,win,2,this.grip.criteria,cv.OPTFLOW_USE_INITIAL_FLOW,1e-4);cv.calcOpticalFlowPyrLK(B,A,b,c,ok2,err,win,0,this.grip.criteria,cv.OPTFLOW_USE_INITIAL_FLOW,1e-4);
      list.forEach(([p,,e,s],i)=>{
        if(!ok.data[i]||!ok2.data[i]||Math.hypot(c.data32F[2*i]-p[0],c.data32F[2*i+1]-p[1])>.5)return;const [xx,xy,yy]=slopes(D,W,Math.round(p[0]),Math.round(p[1])),q=outof(image,b.data32F[2*i],b.data32F[2*i+1]);
        out.push({x:e[0],y:e[1],dx:q[0]-e[0],dy:q[1]-e[1],s,g:hold([xx/G,xy/G,yy/G],.35/k)});
      });
      for(const o of [a,b,c,ok,ok2,err,A,B])o.delete();return out;
    }
    /** `out` is the measured place in `image`, `around` how the picture around the design moved since the one before.
     *  Returns the movement as a turn, stretch and shift, or null. */
    step(image,out,around){
      const g=this.grip,was=this.was,v=view(out.surface,out.state,SAME);let by='new',n=0,move=null;
      if(was){
        // Only the two pictures count here, not the place and shape measured in either.
        const {calm,adrift}=g,mid=was.v.to(...g.spot);g.calm=false;g.adrift=false;
        for(const first of [around,this.move,SAME]){
          if(!first||move||!mid)continue;const c=at(first,...mid),got=g.agree(this.follow(was,image,first),c,SAME,false);if(!got)continue;
          // A pattern that repeats fits as well one row farther on: nothing goes that far beyond what was expected of it.
          if(got.n>.4*got.of&&gap(at(got.m,...c),c)<ASTRAY*Math.max(g.width,g.height)){move=after(got.m,first);n=got.n;by='print';}
        }
        g.calm=calm;g.adrift=adrift;if(!move){move=around;by=around?'around':'none';}
      }
      this.move=move;
      // The marks are looked for anew now and then.
      let spots=was?.spots;if(v&&(!spots||by!=='print'||n<16||++this.age>=5)){const l=g.look(image,v,-1);if(l){spots=l.spots;l.image.mat.delete();this.age=0;}}
      this.close();if(v&&spots)this.was={image:{...image,mat:copy(g.cv,image.mat)},v,spots};this.info={by,n};return move;
    }
  }
  /** Least-squares turn, stretch and shift taking points to points. */
  function through(from,to){
    const M=[0,1,2].map(()=>[0,0,0]),p=[0,0,0],q=[0,0,0];from.forEach(([x,y],i)=>{const t=[x,y,1];for(let j=0;j<3;j++){for(let k=0;k<3;k++)M[j][k]+=t[j]*t[k];p[j]+=t[j]*to[i][0];q[j]+=t[j]*to[i][1];}});
    const a=Surface.solve(M.map((m,i)=>[...m,p[i]])),b=Surface.solve(M.map((m,i)=>[...m,q[i]]));return a&&b&&[...a,...b];
  }
  return {Grip,Glue,view,copy,after};
});
