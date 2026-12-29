/* Works out how the camera moved through a recorded clip from everything that stands still in it.
 *
 * phone-tracker.js follows the print on the object, so plain, clear and shiny objects are lost. Here
 * corners all over the picture are followed instead. The clip is then explained as one camera moving
 * past fixed points (structure from motion with bundle adjustment), and the object only needs a
 * shape, not print. It must stand still. Positions are measured in every frame and never smoothed.
 *
 * A camera is [rotation 9, translation 3]; a point is seen at f * (x/z, y/z) + the picture centre. */
(function(root,factory){
  const api=factory(typeof module==='object'&&module.exports?require('./phone-surface.js'):root.PhoneSurface);
  if(typeof module==='object'&&module.exports)module.exports=api;else root.PhoneScene=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(Surface){
  'use strict';
  const CORNERS=420,GAP=9;                    // corners followed at once, and the least distance between them
  const STEP=.045,MOST_KEYS=70;               // movement between key frames as a share of the long side
  const REACH=2.5;                            // pixels a point may be off and still count
  const LEAST=16;                             // points needed to place a camera
  const {rotation,multiply,solve,dot,cross,unit}=Surface;
  const median=a=>{const s=Array.from(a).sort((x,y)=>x-y);return s.length?s[s.length>>1]:0;};
  const see=(c,X)=>[c[0]*X[0]+c[1]*X[1]+c[2]*X[2]+c[9],c[3]*X[0]+c[4]*X[1]+c[5]*X[2]+c[10],c[6]*X[0]+c[7]*X[1]+c[8]*X[2]+c[11]];
  const eye=c=>[-(c[0]*c[9]+c[3]*c[10]+c[6]*c[11]),-(c[1]*c[9]+c[4]*c[10]+c[7]*c[11]),-(c[2]*c[9]+c[5]*c[10]+c[8]*c[11])];
  const turn=(c,d)=>{const R=rotation(d);return [...multiply(R,c),...[0,1,2].map(i=>R[i*3]*c[9]+R[i*3+1]*c[10]+R[i*3+2]*c[11]+d[3+i])];};
  const HOME=[1,0,0,0,1,0,0,0,1,0,0,0];

  class Scene {
    constructor(cv,{width,height}){
      Object.assign(this,{cv,width,height,cx:width/2,cy:height/2,long:Math.max(width,height),f:Surface.FOCAL*Math.max(width,height),
        belief:1,slip:REACH,frames:[],keys:[],tracks:[],live:[],last:null,cameras:null});   // belief: how firmly to expect a usual lens
      this.window=new cv.Size(17,17);this.none=new cv.Mat();
      this.criteria=new cv.TermCriteria(cv.TermCriteria_EPS+cv.TermCriteria_COUNT,20,.02);
      this.orb=new cv.ORB(900,1.25,6,15,0,2,cv.ORB_HARRIS_SCORE,31,10);this.matcher=new cv.BFMatcher(cv.NORM_HAMMING,false);
    }
    /** Lets go of a key frame's pictures. */
    release(k){k.image.delete();k.descriptors.delete();for(const s of k.small||[])s.image.delete();k.small=null;}
    close(){this.last?.delete();for(const k of this.keys)this.release(k);for(const o of [this.none,this.orb,this.matcher])o.delete();this.keys=[];this.last=null;}

    // ------------------------------------------------------------ following corners
    /** Frames must come in order. */
    add(gray){
      const cv=this.cv,image=new cv.Mat(this.height,this.width,cv.CV_8UC1);image.data.set(gray);
      if(this.last&&this.live.length){
        const from=this.live.map(l=>l.at),there=this.flow(this.last,image,from),back=this.flow(image,this.last,there.to,from,1);
        this.live=this.live.filter((l,i)=>{l.at=there.to[i];return there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-from[i][0],back.to[i][1]-from[i][1])<.7;});
      }
      const n=this.frames.length,key=this.keys.at(-1);
      this.frames.push({ids:Int32Array.from(this.live,l=>l.id),at:Float32Array.from(this.live.flatMap(l=>l.at))});
      let fresh=!key;
      if(key){
        const moved=this.live.filter(l=>l.key===key.n).map(l=>Math.hypot(l.at[0]-l.from[0],l.at[1]-l.from[1]));
        fresh=median(moved)>STEP*this.long||moved.length<.55*key.count||moved.length<40;
        // A blurred frame makes a poor key frame, so wait a little for a sharper one.
        if(fresh&&moved.length>60&&n-key.n<20&&sharpness(cv,image)<.6*key.sharp&&median(moved)<2*STEP*this.long)fresh=false;
      }
      if(fresh)this.key(n,image);
      this.last?.delete();this.last=image;
      return n;
    }
    key(n,image){
      const cv=this.cv,most=this.most||CORNERS,mask=new cv.Mat(this.height,this.width,cv.CV_8UC1,new cv.Scalar(255)),out=new cv.Mat();
      for(const l of this.live){const [x,y]=l.at.map(Math.round);for(let j=Math.max(0,y-GAP);j<=Math.min(this.height-1,y+GAP);j++)mask.data.fill(0,j*this.width+Math.max(0,x-GAP),j*this.width+Math.min(this.width,x+GAP+1));}
      cv.goodFeaturesToTrack(image,out,CORNERS*3,.002,GAP,mask,5,false,.04);
      // Take turns between parts of the picture, so one busy corner cannot use up every place.
      const cells=new Map(),size=48;for(const l of this.live)cell(cells,l.at,size).push(null);
      const found=Array.from({length:out.rows},(_,i)=>[out.data32F[i*2],out.data32F[i*2+1]]);for(const p of found)cell(cells,p,size).push(p);
      for(let row=0;this.live.length<most&&row<40;row++)for(const c of cells.values())if(c[row]&&this.live.length<most){this.live.push({id:this.tracks.length,at:c[row]});this.tracks.push({seen:new Map(),X:null});}
      mask.delete();out.delete();
      const k=this.keys.length,frame=this.frames[n],sharp=sharpness(cv,image);
      for(const l of this.live){l.key=n;l.from=l.at;this.tracks[l.id].seen.set(k,l.at);}
      frame.ids=Int32Array.from(this.live,l=>l.id);frame.at=Float32Array.from(this.live.flatMap(l=>l.at));
      const points=new cv.KeyPointVector(),descriptors=new cv.Mat();this.orb.detectAndCompute(image,this.none,points,descriptors);
      const spots=Array.from({length:points.size()},(_,i)=>{const p=points.get(i).pt;return [p.x,p.y];});points.delete();
      const copy=new cv.Mat();image.copyTo(copy);
      this.keys.push({n,image:copy,count:this.live.length,sharp,spots,descriptors,camera:null});
    }
    /** `deep`: how many times the pictures are halved, so that far jumps are found. Checking a jump starts from the answer and needs little. */
    flow(a,b,points,guess=points,deep=3){
      if(!points.length)return {to:[],ok:[]};
      const cv=this.cv,p=cv.matFromArray(points.length,1,cv.CV_32FC2,points.flat()),q=cv.matFromArray(points.length,1,cv.CV_32FC2,guess.flat()),status=new cv.Mat(),err=new cv.Mat();
      cv.calcOpticalFlowPyrLK(a,b,p,q,status,err,this.window,deep,this.criteria,cv.OPTFLOW_USE_INITIAL_FLOW,1e-4);
      const to=[],ok=[];for(let i=0;i<points.length;i++){const x=q.data32F[i*2],y=q.data32F[i*2+1];to.push([x,y]);ok.push(!!status.data[i]&&x>4&&y>4&&x<this.width-5&&y<this.height-5);}
      for(const o of [p,q,status,err])o.delete();return {to,ok};
    }

    // ------------------------------------------------------------ solving
    /** Place every key frame, then every frame. Returns a summary, or null when the clip cannot be explained. */
    solve(){
      if(this.keys.length>MOST_KEYS)this.thin();
      this.bridge();
      // A poor pair to start from can bend the whole path, so other pairs get a try until everything fits.
      const fresh=this.tracks.map(t=>new Map(t.seen)),f=this.f,count=this.tracks.length;let best=null;
      for(const start of this.starts()){
        this.tracks.length=count;this.tracks.forEach((t,i)=>{t.seen=new Map(fresh[i]);t.X=start.points[i];});this.keys.forEach((k,i)=>{k.camera=start.cameras[i];});this.f=f;this.start=start;
        this.grow();const placed=this.placed().length,score=placed+Math.min(.9,this.tracks.filter(t=>t.X).length/1e4);
        if(!best||score>best.score)best={score,placed,start,f:this.f,cameras:this.keys.map(k=>k.camera),tracks:this.tracks.map(t=>({...t}))};
        if(placed===this.keys.length)break;
      }
      if(!best)return null;
      this.f=best.f;this.start=best.start;this.tracks=best.tracks;this.keys.forEach((k,i)=>{k.camera=best.cameras[i];});
      for(let pass=0;pass<2;pass++){this.revisit();this.adjust(10);this.prune();this.triangulate();}
      this.adjust(15);this.prune();
      // Another try for key frames that could not be placed at first.
      for(let next;(next=this.next());)next.camera=next.found;
      this.cameras=this.frames.map((_,n)=>this.place(n));
      bridgeGaps(this.cameras);
      const off=[];for(const t of this.tracks)if(t.X)for(const [k,p] of t.seen)if(this.keys[k].camera){const e=this.error(this.keys[k].camera,t.X,p);if(e<this.slip)off.push(e);}
      return {placed:this.cameras.filter(Boolean).length,frames:this.frames.length,keys:this.keys.length,points:this.tracks.filter(t=>t.X).length,error:median(off),f:this.f/this.long};
    }
    /** Add key frames one at a time to the ones that are placed. */
    grow(){
      let grown=this.placed().length;
      for(;;){
        let next=this.next();
        if(!next&&grown<this.placed().length){this.adjust(8);this.prune();this.triangulate();grown=this.placed().length;next=this.next();}
        if(!next)break;
        next.camera=next.found;this.triangulate();
        if(this.placed().length>=1.25*grown){this.adjust(6);this.prune();this.triangulate();grown=this.placed().length;}
      }
      this.adjust(12);this.prune();this.triangulate();
    }
    placed(){return this.keys.filter(k=>k.camera);}
    /** Long clips: drop every other key frame until few enough are left. */
    thin(){
      while(this.keys.length>MOST_KEYS){
        const keep=this.keys.map((k,i)=>i%2===0),to=[];let c=0;keep.forEach((v,i)=>{to[i]=v?c++:-1;});
        this.keys=this.keys.filter((k,i)=>{if(!keep[i])this.release(k);return keep[i];});
        for(const t of this.tracks)t.seen=new Map([...t.seen].filter(([k])=>keep[k]).map(([k,p])=>[to[k],p]));
      }
    }
    /** Where the picture jumped, corners were lost all at once: join both sides by matching what they look like. */
    bridge(){
      const shared=(a,b)=>{let n=0;for(const t of this.tracks)if(t.seen.has(a)&&t.seen.has(b))n++;return n;};
      for(let k=1;k<this.keys.length;k++)if(shared(k-1,k)<50)for(let j=Math.max(0,k-6);j<k;j++)this.join(j,k);
    }
    join(j,k){
      const pairs=this.pair(this.keys[j],this.keys[k]);if(pairs.length<15)return;
      const cv=this.cv,A=cv.matFromArray(pairs.length,1,cv.CV_32FC2,pairs.flatMap(p=>p[0])),B=cv.matFromArray(pairs.length,1,cv.CV_32FC2,pairs.flatMap(p=>p[1])),m=new cv.Mat();
      const H=cv.findHomography(A,B,cv.RANSAC,12,m,800,.99);           // loose: only to drop wild pairs
      if(H.rows===3)pairs.forEach(([a,b],i)=>{if(m.data[i])this.tracks.push({seen:new Map([[j,a],[k,b]]),X:null});});
      for(const o of [A,B,m,H])o.delete();
    }
    pair(a,b){
      if(a.descriptors.rows<2||b.descriptors.rows<2)return [];
      const m=new this.cv.DMatchVectorVector(),out=[],used=new Set();this.matcher.knnMatch(a.descriptors,b.descriptors,m,2);
      for(let i=0;i<m.size();i++){const v=m.get(i);if(v.size()>1){const p=v.get(0),q=v.get(1);if(p.distance<60&&p.distance<.75*q.distance&&!used.has(p.trainIdx)){used.add(p.trainIdx);out.push([a.spots[p.queryIdx],b.spots[p.trainIdx]]);}}v.delete();}
      m.delete();return out;
    }
    ray(p){return [(p[0]-this.cx)/this.f,(p[1]-this.cy)/this.f,1];}
    error(c,X,p){const [x,y,z]=see(c,X);return z>1e-3?Math.hypot(this.f*x/z+this.cx-p[0],this.f*y/z+this.cy-p[1]):1e3;}
    project(c,X){const [x,y,z]=see(c,X);return z>1e-3?[this.f*x/z+this.cx,this.f*y/z+this.cy]:null;}

    /** Pairs of key frames that see the same things from clearly different places, with a first solution, best first.
     *  Live, only the `most` likeliest pairs are tried, and the first that satisfies `enough` will do. */
    starts(most=8,enough=null){
      const n=this.keys.length,tries=[];
      for(const gap of [2,3,4,6,8])for(let i=0;i+gap<n;i+=Math.max(1,Math.floor(gap/2))){
        const both=this.tracks.filter(t=>t.seen.has(i)&&t.seen.has(i+gap));if(both.length<60)continue;
        const a=both.map(t=>t.seen.get(i)),b=both.map(t=>t.seen.get(i+gap));tries.push({i,j:i+gap,both,a,b,bend:this.bend(a,b)*Math.sqrt(both.length)});
      }
      tries.sort((a,b)=>b.bend-a.bend);const found=[],f=this.f,whole=this.tracks.map(t=>new Map(t.seen)),chosen=[];
      // Spread them over the clip.
      for(const t of tries)if(chosen.length<most&&!chosen.some(c=>Math.abs(c.i+c.j-t.i-t.j)<3))chosen.push(t);
      for(const t of chosen){let best=null;for(const camera of this.twoViews(t.a,t.b)){
        this.tracks.forEach((q,i)=>{q.seen=new Map(whole[i]);});this.f=f;
        for(const k of this.keys)k.camera=null;for(const q of this.tracks)q.X=null;
        this.keys[t.i].camera=HOME;this.keys[t.j].camera=camera;this.triangulate(.6);
        // Frames between the two tell a true solution from its mirror image.
        for(let k=t.i+1;k<t.j;k++){this.keys[k].camera=this.pose(this.seen(k),k-t.i<t.j-k?HOME:camera);}
        this.adjust(12,false);this.prune();this.triangulate(1);this.adjust(8,false);
        let good=0,all=0;const angles=[];
        for(const q of t.both){all++;if(!q.X)continue;let ok=true;for(let k=t.i;k<=t.j;k++)if(this.keys[k].camera&&q.seen.has(k)&&this.error(this.keys[k].camera,q.X,q.seen.get(k))>1.5)ok=false;if(ok){good++;angles.push(this.angle(q));}}
        const share=good/all,open=median(angles),score=share*Math.min(1,open/.12);
        if(good>=40&&(!best||score>best.score))best={score,share,open,cameras:this.keys.map(k=>k.camera),points:this.tracks.map(q=>q.X)};
      }
      if(best&&best.share>.4&&best.open>.015){found.push(best);if(enough?.(best))break;}}
      return found.sort((a,b)=>b.score-a.score).slice(0,5);
    }
    /** How far a movement is from what a flat scene or a turning camera would show, in pixels. */
    bend(a,b){
      const cv=this.cv,A=cv.matFromArray(a.length,1,cv.CV_32FC2,a.flat()),B=cv.matFromArray(b.length,1,cv.CV_32FC2,b.flat()),m=new cv.Mat(),H=cv.findHomography(A,B,cv.RANSAC,3,m,300,.99);
      const h=H.rows===3?Array.from(H.data64F):null;for(const o of [A,B,m,H])o.delete();if(!h)return 0;
      const off=a.map((p,i)=>{const q=Surface.apply(h,...p);return q?Math.min(20,Math.hypot(q[0]-b[i][0],q[1]-b[i][1])):20;}).sort((x,y)=>x-y);
      const move=median(a.map((p,i)=>Math.hypot(p[0]-b[i][0],p[1]-b[i][1])));
      return off[Math.floor(.7*off.length)]+.04*move;
    }
    /** Movements between two pictures that explain the pairs, best first. Several directions are tried because a flat scene has two answers. */
    twoViews(a,b){
      const A=a.map(p=>this.ray(p)),B=b.map(p=>this.ray(p)),n=A.length,f=this.f,out=[];
      const cost=(R,t,res)=>{
        const E=[0,1,2].map(j=>cross(t,[R[j],R[j+3],R[j+6]]));let sum=0;
        for(let i=0;i<n;i++){
          const p=A[i],q=B[i],l=[0,1,2].map(r=>E[0][r]*p[0]+E[1][r]*p[1]+E[2][r]),m0=dot(E[0],q),m1=dot(E[1],q),e=f*dot(q,l)/Math.sqrt(l[0]*l[0]+l[1]*l[1]+m0*m0+m1*m1+1e-12);
          const w=1/(1+e*e/2.25);if(res)res[i]=e*Math.sqrt(w);sum+=e*e*w;
        }
        return sum/n;
      };
      // A turn that cancels the average movement: the camera walks round while looking at the same spot.
      const mean=v=>[0,1].map(k=>v.reduce((s,p)=>s+p[k],0)/n),ma=mean(A),mb=mean(B),aim=rotation([-(mb[1]-ma[1]),mb[0]-ma[0],0]);
      const ways=[[1,0,0],[0,1,0],[0,0,1],[.7,.7,0],[.7,-.7,0],[.7,0,.7],[.7,0,-.7],[0,.7,.7],[0,.7,-.7]];
      for(const way of ways)for(const near of [0,1]){
        // Points at distance 1 should stay where they were seen, so a sideways step comes with a turn.
        let R=aim,t=unit(way);
        if(near)R=multiply(rotation([.25*t[1],-.25*t[0],0]),aim);
        let now=cost(R,t),lambda=1e-2;const r0=new Float64Array(n),r1=new Float64Array(n);
        for(let it=0;it<25;it++){
          cost(R,t,r0);const side=unit(Math.abs(t[0])<.8?cross(t,[1,0,0]):cross(t,[0,1,0])),up=cross(t,side),J=[];
          const move=d=>[multiply(rotation(d),R),unit([0,1,2].map(k=>t[k]+side[k]*d[3]+up[k]*d[4]))];
          for(let k=0;k<5;k++){const d=[0,0,0,0,0];d[k]=1e-5;const [r,s]=move(d);cost(r,s,r1);J.push(Float64Array.from(r1,(v,i)=>(v-r0[i])/1e-5));}
          let better=false;
          for(let k=0;k<4&&!better;k++){
            const M=J.map((u,i)=>[...J.map((v,j)=>{let s=0;for(let q=0;q<n;q++)s+=u[q]*v[q];return i===j?s*(1+lambda)+1e-9:s;}),-u.reduce((s,v,q)=>s+v*r0[q],0)]),d=solve(M);
            if(d&&d.every(Number.isFinite)){const [r,s]=move(d),c=cost(r,s);if(c<now){better=now-c>1e-5*now;R=r;t=s;now=c;lambda=Math.max(1e-6,lambda/5);if(!better)it=99;break;}}
            lambda*=8;
          }
          if(!better)break;
        }
        // The direction's sign and the point depths must agree.
        for(const s of [1,-1]){
          const c=[...R,t[0]*s,t[1]*s,t[2]*s];let front=0;
          for(let i=0;i<n;i++){const X=meet([[HOME,A[i]],[c,B[i]]]);if(X&&X[2]>0&&see(c,X)[2]>0)front++;}
          if(front>.6*n&&!out.some(o=>Math.hypot(...o.c.map((v,k)=>v-c[k]))<.08))out.push({c,cost:now});
        }
      }
      out.sort((x,y)=>x.cost-y.cost);return out.filter(o=>o.cost<2*out[0].cost+.02).slice(0,4).map(o=>o.c);
    }
    /** Placed points, with the first and last frame they were followed in. */
    points(){
      const from=new Map(),to=new Map();this.frames.forEach(({ids},n)=>{for(const id of ids){if(!from.has(id))from.set(id,n);to.set(id,n);}});
      return this.tracks.flatMap((t,id)=>t.X?[{X:t.X,from:from.get(id)??-1,to:to.get(id)??-1}]:[]);
    }
    seen(k){const X=[],p=[];for(const t of this.tracks)if(t.X&&t.seen.has(k)){X.push(t.X);p.push(t.seen.get(k));}return {X,p};}
    angle(t){const e=[...t.seen.keys()].filter(k=>this.keys[k].camera).map(k=>unit(eye(this.keys[k].camera).map((v,i)=>t.X[i]-v)));let most=0;for(let i=0;i<e.length;i++)for(let j=0;j<i;j++)most=Math.max(most,Math.acos(Math.min(1,dot(e[i],e[j]))));return most;}
    /** Give points their place once two cameras see them from different sides. */
    triangulate(slack=0){
      for(const t of this.tracks){
        if(t.X)continue;const rays=[];for(const [k,p] of t.seen)if(this.keys[k].camera)rays.push([this.keys[k].camera,this.ray(p),p]);if(rays.length<2)continue;
        // One bad sighting should not cost the whole point.
        for(let tries=0;tries<3&&rays.length>1;tries++){
          const X=meet(rays);if(!X)break;const off=rays.map(([c,,p])=>this.error(c,X,p)),most=Math.max(...off);
          if(most<this.slip+slack*4){t.X=X;if(this.angle(t)<(slack?.008:.025))t.X=null;break;}
          if(rays.length<4)break;rays.splice(off.indexOf(most),1);
        }
      }
    }
    prune(){for(const t of this.tracks)if(t.X){for(const [k,p] of t.seen){const c=this.keys[k].camera;if(c&&this.error(c,t.X,p)>2*this.slip)t.seen.delete(k);}
      const good=[...t.seen].filter(([k,p])=>this.keys[k].camera&&this.error(this.keys[k].camera,t.X,p)<this.slip).length;if(good<2)t.X=null;}}
    /** The key frame that already sees most placed points. */
    next(){
      const order=this.keys.map((key,k)=>({key,k,...(key.camera?{X:[]}:this.seen(k))})).filter(o=>!o.key.camera&&o.X.length>=LEAST).sort((a,b)=>b.X.length-a.X.length);
      for(const o of order){
        const near=this.keys.map((q,k)=>[Math.abs(k-o.k),q.camera]).filter(q=>q[1]).sort((a,b)=>a[0]-b[0])[0][1],c=this.pose(o,near);
        if(c){o.key.found=c;return o.key;}
      }
      return null;
    }
    /** Camera from points and where they are seen, or null when too few agree. */
    pose({X,p},start,least=LEAST){
      if(X.length<least)return null;
      const wide=this.slip/REACH,good=c=>{let n=0;for(let i=0;i<X.length;i++)if(this.error(c,X[i],p[i])<this.slip)n++;return n;};
      let c=start&&this.polish(X,p,start,[30,12,6,4,3].map(v=>v*wide)),n=c?good(c):0;
      if(n<.6*X.length){
        const cv=this.cv,A=cv.matFromArray(X.length,1,cv.CV_32FC3,X.flat()),B=cv.matFromArray(X.length,1,cv.CV_32FC2,p.flatMap(q=>[q[0],q[1]])),K=cv.matFromArray(3,3,cv.CV_64F,[this.f,0,this.cx,0,this.f,this.cy,0,0,1]),D=new cv.Mat(),r=new cv.Mat(),t=new cv.Mat(),l=new cv.Mat();
        try{if(cv.solvePnPRansac(A,B,K,D,r,t,false,300,5,.99,l,cv.SOLVEPNP_EPNP)){const d=this.polish(X,p,[...rotation(Array.from(r.data64F)),...t.data64F],[12,6,4,3].map(v=>v*wide)),m=d?good(d):0;if(m>n){c=d;n=m;}}}catch(error){/* degenerate points */}
        for(const o of [A,B,K,D,r,t,l])o.delete();
      }
      return n>=Math.max(least,.3*X.length)?c:null;
    }
    polish(X,p,c,steps){
      const f=this.f;
      for(const limit of steps)for(let pass=0;pass<3;pass++){
        const A=Array.from({length:6},()=>new Array(7).fill(0));let used=0;
        for(let i=0;i<X.length;i++){
          const [x,y,z]=see(c,X[i]);if(z<1e-3)continue;const ex=p[i][0]-f*x/z-this.cx,ey=p[i][1]-f*y/z-this.cy,q=(ex*ex+ey*ey)/(limit*limit);if(q>=1)continue;used++;
          const w=(1-q)**2,[u,v]=slope(f,x,y,z);
          for(let r=0;r<6;r++){for(let k=r;k<6;k++)A[r][k]+=w*(u[r]*u[k]+v[r]*v[k]);A[r][6]+=w*(u[r]*ex+v[r]*ey);}
        }
        if(used<6)return null;for(let r=0;r<6;r++){for(let k=0;k<r;k++)A[r][k]=A[k][r];A[r][r]*=1+1e-6;}
        const d=solve(A);if(!d||!d.every(Number.isFinite))return null;c=turn(c,d);if(Math.hypot(...d)<1e-7)break;
      }
      return c;
    }
    /** Bundle adjustment: move all cameras, points and the focal length together until they agree best. */
    adjust(rounds,focal=true){
      const cams=[];this.keys.forEach((k,i)=>{if(k.camera)cams.push(i);});if(cams.length<2)return;
      // Runs beside the camera on phones, so everything sits in flat arrays that are used again each round.
      const slot=new Map(cams.map((k,i)=>[k,i])),C=cams.length,m=C*6+1,F=m-1,points=this.tracks.filter(t=>t.X),N=points.length,soft=4*(this.slip/REACH)**2,at=new Int32Array(N+1),who=[],px=[],py=[],{cx,cy}=this;
      points.forEach((t,i)=>{for(const [k,p] of t.seen){const c=slot.get(k);if(c!==undefined){who.push(c);px.push(p[0]);py.push(p[1]);}}at[i+1]=who.length;});
      const O=who.length,L=new Float64Array(O*18),l=new Float64Array(O*3),V=new Float64Array(N*9),h=new Float64Array(N*3),Q=new Float64Array(N*9),fine=new Uint8Array(N),ok=new Uint8Array(O),S=new Float64Array(m*m),g=new Float64Array(m),M=new Float64Array(m*m),b=new Float64Array(m),u=new Float64Array(6),v=new Float64Array(6),A=new Float64Array(3),B=new Float64Array(3),y=new Float64Array(18),lf=new Float64Array(3);
      let cs=Float64Array.from(cams.flatMap(k=>this.keys[k].camera)),Xs=Float64Array.from(points.flatMap(t=>t.X)),nX=new Float64Array(N*3),f=this.f,lambda=1e-4;
      const total=(cs,Xs,f)=>{
        let s=0;for(let i=0;i<N;i++){const X=Xs[i*3],Y=Xs[i*3+1],Z=Xs[i*3+2];for(let j=at[i];j<at[i+1];j++){
          const c=who[j]*12,z=cs[c+6]*X+cs[c+7]*Y+cs[c+8]*Z+cs[c+11];if(z<1e-3){s+=soft;continue;}
          const a=f*(cs[c]*X+cs[c+1]*Y+cs[c+2]*Z+cs[c+9])/z+cx-px[j],b=f*(cs[c+3]*X+cs[c+4]*Y+cs[c+5]*Z+cs[c+10])/z+cy-py[j],e=a*a+b*b;s+=e/(1+e/soft);}}
        return s+PRIOR(f,this.long,N*this.belief);
      };
      let now=total(cs,Xs,f);
      for(let round=0;round<rounds;round++){
        S.fill(0);g.fill(0);L.fill(0);l.fill(0);V.fill(0);h.fill(0);ok.fill(0);
        for(let i=0;i<N;i++){const X=Xs[i*3],Y=Xs[i*3+1],Z=Xs[i*3+2],i3=i*3,i9=i*9;for(let j=at[i];j<at[i+1];j++){
          const c=who[j]*12,z=cs[c+6]*X+cs[c+7]*Y+cs[c+8]*Z+cs[c+11];if(z<1e-3)continue;ok[j]=1;
          const x=cs[c]*X+cs[c+1]*Y+cs[c+2]*Z+cs[c+9],w1=cs[c+3]*X+cs[c+4]*Y+cs[c+5]*Z+cs[c+10],iz=1/z,uf=x*iz,vf=w1*iz,ex=px[j]-f*uf-cx,ey=py[j]-f*vf-cy,q=1+(ex*ex+ey*ey)/soft,w=1/(q*q),o=who[j]*6;
          u[0]=-f*uf*vf;u[1]=f*(1+uf*uf);u[2]=-f*vf;u[3]=f*iz;u[4]=0;u[5]=-f*uf*iz;v[0]=-f*(1+vf*vf);v[1]=f*uf*vf;v[2]=f*uf;v[3]=0;v[4]=f*iz;v[5]=-f*vf*iz;
          for(let k=0;k<3;k++){A[k]=f*iz*(cs[c+k]-uf*cs[c+6+k]);B[k]=f*iz*(cs[c+3+k]-vf*cs[c+6+k]);}
          for(let r=0;r<6;r++){const a=w*u[r],b=w*v[r],row=(o+r)*m+o;for(let k=r;k<6;k++)S[row+k]+=a*u[k]+b*v[k];S[(o+r)*m+F]+=a*uf+b*vf;g[o+r]+=a*ex+b*ey;for(let k=0;k<3;k++)L[j*18+r*3+k]=a*A[k]+b*B[k];}
          S[F*m+F]+=w*(uf*uf+vf*vf);g[F]+=w*(uf*ex+vf*ey);
          for(let r=0;r<3;r++){for(let k=0;k<3;k++)V[i9+r*3+k]+=w*(A[r]*A[k]+B[r]*B[k]);h[i3+r]+=w*(A[r]*ex+B[r]*ey);l[j*3+r]=w*(uf*A[r]+vf*B[r]);}
        }}
        const p0=PRIOR.slope(f,this.long,N*this.belief);S[F*m+F]+=p0[0];g[F]+=p0[1];
        let done=true;
        for(let attempt=0;attempt<5;attempt++){
          M.set(S);b.set(g);for(let r=0;r<m;r++)M[r*m+r]*=1+lambda;
          for(let i=0;i<N;i++){
            const i9=i*9,i3=i*3,a=V[i9]*(1+lambda)+1e-9,e=V[i9+4]*(1+lambda)+1e-9,k9=V[i9+8]*(1+lambda)+1e-9,b1=V[i9+1],c1=V[i9+2],f1=V[i9+5],A0=e*k9-f1*f1,A1=c1*f1-b1*k9,A2=b1*f1-c1*e,det=a*A0+b1*A1+c1*A2;
            fine[i]=Math.abs(det)>1e-12*a*e*k9?1:0;if(!fine[i])continue;const s=1/det;
            Q[i9]=A0*s;Q[i9+1]=Q[i9+3]=A1*s;Q[i9+2]=Q[i9+6]=A2*s;Q[i9+4]=(a*k9-c1*c1)*s;Q[i9+5]=Q[i9+7]=(b1*c1-a*f1)*s;Q[i9+8]=(a*e-b1*b1)*s;
            const h0=h[i3],h1=h[i3+1],h2=h[i3+2];lf.fill(0);for(let j=at[i];j<at[i+1];j++)for(let k=0;k<3;k++)lf[k]+=l[j*3+k];
            for(let j=at[i];j<at[i+1];j++){
              if(!ok[j])continue;const oi=who[j]*6,J=j*18;
              for(let r=0;r<6;r++){const p=L[J+r*3],q=L[J+r*3+1],t=L[J+r*3+2],y0=p*Q[i9]+q*Q[i9+3]+t*Q[i9+6],y1=p*Q[i9+1]+q*Q[i9+4]+t*Q[i9+7],y2=p*Q[i9+2]+q*Q[i9+5]+t*Q[i9+8];y[r*3]=y0;y[r*3+1]=y1;y[r*3+2]=y2;b[oi+r]-=y0*h0+y1*h1+y2*h2;M[(oi+r)*m+F]-=y0*lf[0]+y1*lf[1]+y2*lf[2];}
              for(let n=at[i];n<at[i+1];n++){
                const oj=who[n]*6;if(oj<oi||!ok[n])continue;const K=n*18;
                for(let r=0;r<6;r++){const y0=y[r*3],y1=y[r*3+1],y2=y[r*3+2],row=(oi+r)*m+oj;for(let k=0;k<6;k++)M[row+k]-=y0*L[K+k*3]+y1*L[K+k*3+1]+y2*L[K+k*3+2];}
              }
            }
            const y0=lf[0]*Q[i9]+lf[1]*Q[i9+3]+lf[2]*Q[i9+6],y1=lf[0]*Q[i9+1]+lf[1]*Q[i9+4]+lf[2]*Q[i9+7],y2=lf[0]*Q[i9+2]+lf[1]*Q[i9+5]+lf[2]*Q[i9+8];b[F]-=y0*h0+y1*h1+y2*h2;M[F*m+F]-=y0*lf[0]+y1*lf[1]+y2*lf[2];
          }
          // The first camera stays put, and the focal length may be held.
          for(let r=0;r<6;r++)M[r*m+r]=1e15;if(!focal)M[F*m+F]=1e15;
          const d=cholesky(M,b,m);if(!d){lambda*=10;continue;}
          const nf=f+d[F],nc=new Float64Array(C*12);for(let c=0;c<C;c++)nc.set(turn(cs.subarray(c*12,c*12+12),d.subarray(c*6,c*6+6)),c*12);
          for(let i=0;i<N;i++){
            const i3=i*3,i9=i*9;if(!fine[i]){for(let k=0;k<3;k++)nX[i3+k]=Xs[i3+k];continue;}let r0=h[i3],r1=h[i3+1],r2=h[i3+2];
            for(let j=at[i];j<at[i+1];j++){const J=j*18,o=who[j]*6;r0-=l[j*3]*d[F];r1-=l[j*3+1]*d[F];r2-=l[j*3+2]*d[F];for(let q=0;q<6;q++){const e=d[o+q];r0-=L[J+q*3]*e;r1-=L[J+q*3+1]*e;r2-=L[J+q*3+2]*e;}}
            for(let k=0;k<3;k++)nX[i3+k]=Xs[i3+k]+Q[i9+k*3]*r0+Q[i9+k*3+1]*r1+Q[i9+k*3+2]*r2;
          }
          const c=nf>.4*this.long&&nf<2.5*this.long?total(nc,nX,nf):Infinity;
          if(c<now){done=now-c<1e-4*now;cs=nc;[Xs,nX]=[nX,Xs];f=nf;now=c;lambda=Math.max(1e-8,lambda/6);break;}
          lambda*=10;
        }
        if(done)break;
      }
      this.f=f;cams.forEach((k,i)=>{this.keys[k].camera=Array.from(cs.subarray(i*12,i*12+12));});points.forEach((t,i)=>{t.X=[Xs[i*3],Xs[i*3+1],Xs[i*3+2]];});
    }
    /** Look for every placed point in the key frames that should show it too. This ties the end of a walk to its start.
     *  `most` limits how many pairs of key frames are compared, those with the most to gain first and each only once. */
    revisit(most=Infinity){
      const jobs=new Map();
      this.tracks.forEach((t,id)=>{
        if(!t.X)return;const views=[...t.seen].filter(([k])=>this.keys[k].camera).map(([k,p])=>{const d=eye(this.keys[k].camera).map((v,i)=>v-t.X[i]);return {k,p,far:Math.hypot(...d),d:unit(d)};});
        this.keys.forEach((key,k)=>{
          if(!key.camera||t.seen.has(k))return;const at=this.project(key.camera,t.X);if(!at||at[0]<12||at[1]<12||at[0]>this.width-12||at[1]>this.height-12)return;
          const e=eye(key.camera).map((v,i)=>v-t.X[i]),far=Math.hypot(...e),d=unit(e);let best=null;
          for(const v of views){const c=dot(v.d,d);if(c>.9&&Math.abs(Math.log(far/v.far))<.35&&(!best||c>best.c))best={...v,c};}
          if(!best)return;const name=best.k+','+k;if(!jobs.has(name))jobs.set(name,[]);jobs.get(name).push([id,best.p,at]);
        });
      });
      const pairs=[...jobs].filter(([name])=>{if(most===Infinity)return true;const [a,b]=name.split(',').map(Number);return !this.keys[b].compared?.has(this.keys[a].n);}).sort((a,b)=>most===Infinity?0:b[1].length-a[1].length).slice(0,most);
      for(const [name,list] of pairs){
        const [a,b]=name.split(',').map(Number),from=list.map(l=>l[1]);(this.keys[b].compared||=new Set()).add(this.keys[a].n);const A=this.keys[a].image,B=this.keys[b].image,there=this.flow(A,B,from,list.map(l=>l[2])),back=this.flow(B,A,there.to,from);
        list.forEach(([id,p,at],i)=>{const q=there.to[i];if(there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-p[0],back.to[i][1]-p[1])<.7&&Math.hypot(q[0]-at[0],q[1]-at[1])<12&&alike(A,B,p,q)>.75)this.tracks[id].seen.set(b,q);});
      }
    }
    /** Camera of any frame, from the placed points followed into it. */
    place(n){
      const {ids,at}=this.frames[n],X=[],p=[];ids.forEach((id,i)=>{const t=this.tracks[id];if(t.X){X.push(t.X);p.push([at[i*2],at[i*2+1]]);}});
      let near=null;for(const k of this.keys)if(k.camera&&(!near||Math.abs(k.n-n)<Math.abs(near.n-n)))near=k;
      return this.pose({X,p},near?.camera);
    }
  }

  // -------------------------------------------------------------- the object's shape
  /** Frames too blurred to measure, between two measured ones: move evenly across a few. */
  function bridgeGaps(cameras){
    for(let n=1;n<cameras.length;n++)if(!cameras[n]&&cameras[n-1]){
      let e=n;while(e<cameras.length&&!cameras[e])e++;if(e===cameras.length||e-n>8){n=e;continue;}
      const a=cameras[n-1],b=cameras[e],D=multiply(b,[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]]),w=Math.acos(Math.max(-1,Math.min(1,(D[0]+D[4]+D[8]-1)/2))),k=w<1e-6?.5:w/(2*Math.sin(w)),axis=[k*(D[7]-D[5]),k*(D[2]-D[6]),k*(D[3]-D[1])],from=eye(a),to=eye(b);
      for(let i=n;i<e;i++){const s=(i-n+1)/(e-n+1),R=multiply(rotation(axis.map(v=>v*s)),a),o=from.map((v,j)=>v+s*(to[j]-v));cameras[i]=[...R,...[0,1,2].map(r=>-(R[r*3]*o[0]+R[r*3+1]*o[1]+R[r*3+2]*o[2]))];}
      n=e;
    }
  }
  /** Geometry shared by the shapes. `size` is {width,height,f} of the pictures the cameras were found in. */
  const beam=({width,height,f},c,[x,y])=>{const r=[(x-width/2)/f,(y-height/2)/f,1];return unit([0,1,2].map(k=>c[k]*r[0]+c[3+k]*r[1]+c[6+k]*r[2]));};
  const spot=({width,height,f},c,X)=>{const [x,y,z]=see(c,X);return z>1e-4?[f*x/z+width/2,f*y/z+height/2]:null;};
  const plus=(a,b,s=1)=>[a[0]+s*b[0],a[1]+s*b[1],a[2]+s*b[2]];

  const KEEP=6;                               // beginnings of a round shape that are worked out to the end
  /** Fit a round object to its outlines. Lines of sight along an outline touch it, so all pass its axis at
   *  one radius. This needs no print at all. `views` are {camera,mask,wide}; views[0] is the tapped one.
   *  `standing`: the direction of the axis, when it is known to stand on a table. `sides`: `left` and `right` are known to
   *  be the sides of the body itself. A body around a mug and its handle fits the outlines as well, but not those two. */
  function roundShape(size,views,{point,left,right,axis},depth,standing=null,sides=false){
    const c0=views[0].camera,o0=eye(c0),middle=beam(size,c0,point),half=Math.hypot(right[0]-left[0],right[1]-left[1])/2/size.f,out=[];
    const inPicture=(x,y,z)=>[0,1,2].map(k=>c0[k]*x+c0[3+k]*y+c0[6+k]*z);
    /** Lines of sight touching either side of the object near the tapped height. */
    const touch=s=>{
      const rays=[];
      views.forEach((v,i)=>{
        for(let j=-4;j<=4;j++){
          const p=spot(size,v.camera,plus(s.P,s.d,j*.16*s.r)),q=spot(size,v.camera,plus(s.P,s.d,(j+1)*.16*s.r));if(!p||!q)continue;
          const l=Math.hypot(q[0]-p[0],q[1]-p[1]);if(l<.3)continue;const across=[(p[1]-q[1])/l,(q[0]-p[0])/l];
          for(const sign of [-1,1]){const e=edge(v,size,p,across.map(a=>a*sign));if(e)rays.push({o:eye(v.camera),v:beam(size,v.camera,e),view:i,z:see(v.camera,s.P)[2]});}
        }
      });
      return rays;
    };
    const body=sides?[left,right].map(p=>({o:o0,v:beam(size,c0,p),view:0})):[],f=size.f;
    // This runs a hundred thousand times for one shape, so it is written out.
    const miss=(s,t,z)=>{
      const [a,b,c]=t.v,[p,q,r]=s.d,x=s.P[0]-t.o[0],y=s.P[1]-t.o[1],w=s.P[2]-t.o[2],n0=b*r-c*q,n1=c*p-a*r,n2=a*q-b*p,l=Math.sqrt(n0*n0+n1*n1+n2*n2)||1e-9,g=p*a+q*b+r*c,den=1-g*g;
      return (Math.abs(x*n0+y*n1+w*n2)/l-s.r-s.k*(den<1e-6?0:(g*(a*x+b*y+c*w)-(p*x+q*y+r*w))/den)/Math.sqrt(1+s.k*s.k))*f/z;
    };
    const measure=(s,rays,limit)=>{
      const held=(standing||sides)&&limit<=1e5,n=rays.length,out=new Float64Array(n+(held?(standing?3:0)+body.length:0));
      for(let i=0;i<n;i++){const e=miss(s,rays[i],rays[i].z),l=e>0?limit:limit*inward;out[i]=e/Math.sqrt(1+e*e/(l*l));}if(!held)return out;
      const hold=Math.sqrt(n)*15,z=see(c0,s.P)[2];let at=n;if(standing)for(const v of cross(s.d,standing))out[at++]=v*hold;for(const t of body)out[at++]=miss(s,t,z)*Math.sqrt(n)*.3;return out;
    };
    const sum=r=>r.reduce((a,v)=>a+v*v,0),sideways=inPicture((right[0]-left[0])/size.f/half/2,(right[1]-left[1])/size.f/half/2,0);
    // A handle makes one side of the outline stick out. When no plain fit is good, start from a narrower
    // body on either side, and mind lines that cut into the body more than lines that miss it.
    let inward=1;
    /** Move a shape until the lines of sight touch it, from round `from` up to `to`. */
    const work=(t,from,to)=>{
      let {s,rays}=t;
      for(let round=from;round<to;round++){
        rays=touch(s);if(rays.length<20)break;const limit=[20,12,6,4,3,3][round];let r0=measure(s,rays,limit),lambda=1e-3,cost=sum(r0);
        for(let it=0;it<12;it++){
          const a=unit(Math.abs(s.d[0])<.8?cross(s.d,[1,0,0]):cross(s.d,[0,1,0])),b=cross(s.d,a);
          const move=v=>({P:plus(plus(s.P,a,v[0]*s.r),b,v[1]*s.r),d:unit(plus(plus(s.d,a,v[2]),b,v[3])),r:s.r*Math.exp(v[4]),k:s.k+v[5]});
          const J=[0,1,2,3,4,5].map(k=>{const v=[0,0,0,0,0,0];v[k]=1e-4;const r=measure(move(v),rays,limit);for(let i=0;i<r.length;i++)r[i]=(r[i]-r0[i])/1e-4;return r;}),by=(u,w)=>{let q=0;for(let n=0;n<u.length;n++)q+=u[n]*w[n];return q;};let better=false;
          const A=J.map(u=>J.map(w=>by(u,w))),g=J.map((u,i)=>-by(u,r0)-(i===5?rays.length*s.k:0));
          for(let t=0;t<4;t++){
            const d=solve(A.map((u,i)=>[...u.map((q,j)=>q*(i===j?1+lambda:1)+(i===j?1e-6+(i===5?rays.length:0):0)),g[i]]));
            if(d&&d.every(Number.isFinite)){const next=move(d.map(x=>Math.max(-.5,Math.min(.5,x)))),r=measure(next,rays,limit),c=sum(r)+rays.length*(next.k**2-s.k**2);if(c<cost){better=cost-c>1e-4*cost;s=next;r0=r;cost=sum(r);lambda/=5;break;}}
            lambda*=8;
          }
          if(!better)break;
        }
        // Keep the middle at the height that was tapped.
        const hit=height(s,o0,middle);s.P=plus(s.P,s.d,hit);s.r+=s.k*hit;
      }
      const used=new Set(rays.map(t=>t.view)).size;
      if(rays.length<20||!(s.r>0)||Math.hypot(...plus(s.P,t.start,-1))>3*t.far)return null;
      return {...t,s,rays,used,score:sum(measure(s,rays,3))/rays.length+4*(1-rays.length/(views.length*18))+4*(1-used/views.length)};
    };
    for(const [slim,shift] of [[1,0],[.75,.25],[.75,-.25]]){
      if(slim<1){if(out.some(o=>o.off<1&&o.used>=views.length-1))break;inward=3;}let tries=[];
      for(const far of depth)for(const lean of standing?[null]:[-.9,-.45,0,.45,.9])for(const k of [0,-.15,.15]){
        const s={d:standing||unit(inPicture(axis[0]*Math.cos(lean),axis[1]*Math.cos(lean),Math.sin(lean))),r:half*far*slim,k};s.P=plus(plus(o0,middle,far+s.r),sideways,shift*half*far);
        const t=work({s,rays:[],far,start:s.P},0,2);if(t)tries.push(t);
      }
      // Most beginnings end up in the same place. Only the best different ones are worked out to the end.
      const picked=[];for(const t of tries.sort((a,b)=>a.score-b.score)){if(picked.length===KEEP)break;if(!picked.some(q=>Math.abs(q.s.r/t.s.r-1)<.02&&Math.abs(q.s.k-t.s.k)<.01&&Math.abs(dot(q.s.d,t.s.d))>.9998&&Math.hypot(...plus(q.s.P,t.s.P,-1))<.03*t.s.r))picked.push(t);}
      for(const p of picked){
        const t=work(p,2,6);if(!t)continue;const {s,rays,used,score}=t,off=median(measure(s,rays,1e6).map(Math.abs));
        // How far round it was seen: a box also keeps its width when hardly any of it is.
        const a=unit(Math.abs(s.d[0])<.8?cross(s.d,[1,0,0]):cross(s.d,[0,1,0])),b=cross(s.d,a),way=v=>{const e=plus(eye(v.camera),s.P,-1);return Math.atan2(dot(e,b),dot(e,a));},from=way(views[0]),turns=views.map(v=>{const t=way(v)-from;return Math.atan2(Math.sin(t),Math.cos(t));});
        out.push({...s,off,used,turn:Math.max(...turns)-Math.min(...turns),score});
      }
    }
    return out.sort((a,b)=>a.score-b.score)[0]||null;
  }
  /** Where along the axis, from s.P, a line of sight meets it closest. */
  function height(s,o,v){const w=plus(s.P,o,-1),b=dot(s.d,v),den=1-b*b;return den<1e-6?0:(b*dot(v,w)-dot(s.d,w))/den;}
  /** Walk from p until the outline ends. Null when it ends at the picture's border or p is outside. */
  function edge({mask,wide},size,p,way){
    const k=wide/size.width,tall=mask.length/wide,[u,v]=way;let x=p[0]*k,y=p[1]*k,a=x,b=y,gap=-1;
    for(let i=0;i<wide*1.5;i++){
      const c=Math.round(x),r=Math.round(y);if(c<2||r<2||c>=wide-2||r>=tall-2)return null;
      if(mask[r*wide+c]>0){a=x;b=y;gap=0;}else if(gap<0)return null;else if(++gap>6)break;x+=u;y+=v;
    }
    return [(a+u*.5)/k,(b+v*.5)/k];
  }
  /** Surface and per-frame states for phone-surface.js from a fitted round object. */
  function roundStates(size,cameras,tapped,s,down){
    const c0=cameras[tapped],o=eye(c0),far=Math.hypot(...plus(s.P,o,-1));let y=s.d,flip=1;
    const on=[c0[0]*y[0]+c0[1]*y[1]+c0[2]*y[2],c0[3]*y[0]+c0[4]*y[1]+c0[5]*y[2]];if(on[0]*down[0]+on[1]*down[1]<0){y=y.map(v=>-v);flip=-1;}
    const away=plus(s.P,o,-1),z=unit(plus(away,y,-dot(away,y))),x=cross(y,z),B=[x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2]];
    const states=cameras.map(c=>c&&[...multiply(c,B),...see(c,s.P).map(v=>v/far)]);
    return {surface:{kind:'cylinder',width:size.width,height:size.height,focal:size.f,radius:s.r/far,taper:flip*s.k,...(s.c?{swell:s.c*far}:{}),tilt:0,start:states[tapped]},states:states.map(v=>v&&v[11]>.02?v:null)};
  }

  /** Flat side through `points` (world), preferring those near `tap`. Returns {n,d,share} with n·X = d. */
  function flatShape(points,weights,reach){
    if(points.length<8)return null;let best=null,seed=1;const pick=()=>(seed=(seed*48271)%2147483647)%points.length;
    const score=(n,d)=>points.reduce((s,X,i)=>s+weights[i]*Math.max(0,1-((dot(n,X)-d)/reach)**2),0);
    for(let i=0;i<400;i++){const a=points[pick()],b=points[pick()],c=points[pick()],m=cross(plus(b,a,-1),plus(c,a,-1));if(Math.hypot(...m)<1e-9)continue;const n=unit(m),d=dot(n,a),v=score(n,d);if(!best||v>best.v)best={n,d,v};}
    if(!best)return null;
    for(let pass=0;pass<8;pass++){
      // Least squares over X = c + u: the normal is the direction of least spread.
      let c=[0,0,0],W=0;const w=points.map((X,i)=>weights[i]*Math.max(0,1-((dot(best.n,X)-best.d)/reach)**2));points.forEach((X,i)=>{c=plus(c,X,w[i]);W+=w[i];});if(!(W>0))return null;c=c.map(v=>v/W);
      const M=[0,1,2].map(()=>[0,0,0]);points.forEach((X,i)=>{const u=plus(X,c,-1);for(let r=0;r<3;r++)for(let k=0;k<3;k++)M[r][k]+=w[i]*u[r]*u[k];});
      const t=M[0][0]+M[1][1]+M[2][2];let n=best.n;for(let it=0;it<4;it++){const x=solve(M.map((r,i)=>[...r.map((v,k)=>v+(i===k?1e-9*t:0)),n[i]]));if(!x)break;n=unit(x);}
      best={n,d:dot(n,c),v:0};
    }
    best.share=score(best.n,best.d)/weights.reduce((a,b)=>a+b,0);return best;
  }
  function flatStates(size,cameras,tapped,{n,d},corners){
    const c0=cameras[tapped],o=eye(c0),X=corners.map(p=>{const v=beam(size,c0,p),t=(d-dot(n,o))/dot(n,v);return t>0?plus(o,v,t):null;});if(X.some(v=>!v))return null;
    const middle=X.reduce((a,b)=>plus(a,b,.25),[0,0,0]),side=Math.sign(dot(n,o)-d);
    return {surface:{kind:'plane',width:size.width,height:size.height},states:cameras.map(c=>{
      if(!c)return null;const e=eye(c),facing=side*(dot(n,e)-d)/Math.hypot(...plus(e,middle,-1)),p=X.map(v=>spot(size,c,v));
      if(facing<.1||p.some(q=>!q))return null;
      const H=Surface.quadMap(corners,p);return H&&(H[6]*corners[0][0]+H[7]*corners[0][1]+H[8]<0?H.map(v=>-v):H);})};      // positive in front of the camera
  }
  /** Place of a spot seen from several cameras, or null when they stand too close together. */
  function locate(size,seen){
    const X=meet(seen.map(([c,p])=>[c,[(p[0]-size.width/2)/size.f,(p[1]-size.height/2)/size.f,1]]));if(!X)return null;
    const e=seen.map(([c])=>unit(plus(eye(c),X,-1)));let most=0;for(const a of e)most=Math.max(most,Math.acos(Math.min(1,dot(a,e[0]))));
    const off=median(seen.map(([c,p])=>{const q=spot(size,c,X);return q?Math.hypot(q[0]-p[0],q[1]-p[1]):99;}));return {X,angle:most,off};
  }

  /** Point closest to several rays: least squares, then weighted by distance. */
  function meet(rays){
    let X=null;
    for(let pass=0;pass<2;pass++){
      const A=[[0,0,0,0],[0,0,0,0],[0,0,0,0]];
      for(const [c,r] of rays){const w=X?1/Math.max(1e-6,see(c,X)[2])**2:1;for(let row=0;row<2;row++){const l=[0,1,2,3].map(k=>{const g=j=>k<3?c[j*3+k]:c[9+j];return g(row)-r[row]*g(2);});for(let i=0;i<3;i++){for(let k=0;k<3;k++)A[i][k]+=w*l[i]*l[k];A[i][3]-=w*l[i]*l[3];}}}
      X=solve(A);if(!X||!X.every(Number.isFinite))return null;
    }
    return rays.every(([c])=>see(c,X)[2]>1e-3)?X:null;
  }
  /** How a point's place in the picture changes with a small turn and shift of the camera. */
  function slope(f,x,y,z){const i=f/z,a=-i*x/z,b=-i*y/z;return [[a*y,i*z-a*x,-i*y,i,0,a],[-i*z+b*y,-b*x,i*x,0,i,b]];}
  /** Phone main cameras have a focal length near .8 of the long side: a weak hint for clips that cannot tell. */
  const PRIOR=(f,long,n)=>n*.05*(Math.log(f/long/Surface.FOCAL)/.15)**2;
  PRIOR.slope=(f,long,n)=>{const k=n*.05/.0225,l=Math.log(f/long/Surface.FOCAL);return [k/(f*f),-k*l/f];};
  function cholesky(M,b,n){
    const L=new Float64Array(n*n),x=b.slice();
    for(let j=0;j<n;j++){
      let d=M[j*n+j];for(let k=0;k<j;k++)d-=L[j*n+k]**2;if(!(d>1e-12))return null;d=Math.sqrt(d);L[j*n+j]=d;
      for(let i=j+1;i<n;i++){let s=M[j*n+i];const a=i*n,c=j*n;for(let k=0;k<j;k++)s-=L[a+k]*L[c+k];L[a+j]=s/d;}
    }
    for(let i=0;i<n;i++){let s=x[i];for(let k=0;k<i;k++)s-=L[i*n+k]*x[k];x[i]=s/L[i*n+i];}
    for(let i=n-1;i>=0;i--){let s=x[i];for(let k=i+1;k<n;k++)s-=L[k*n+i]*x[k];x[i]=s/L[i*n+i];}
    return x;
  }
  function cell(cells,p,size){const key=Math.floor(p[0]/size)+1000*Math.floor(p[1]/size);if(!cells.has(key))cells.set(key,[]);return cells.get(key);}
  function sharpness(cv,image){const out=new cv.Mat(),mean=new cv.Mat(),dev=new cv.Mat();cv.Laplacian(image,out,cv.CV_16S);cv.meanStdDev(out,mean,dev);const v=dev.data64F[0];for(const o of [out,mean,dev])o.delete();return v;}
  /** Similarity of the 11x11 patches around p in a and q in b, from -1 to 1. */
  function alike(a,b,p,q){
    const R=5,ax=Math.round(p[0]),ay=Math.round(p[1]),bx=Math.round(q[0]),by=Math.round(q[1]),w=a.cols,h=a.rows,A=a.data,B=b.data;
    if(ax<R||ay<R||bx<R||by<R||ax>=w-R||ay>=h-R||bx>=w-R||by>=h-R)return -1;let sa=0,sb=0,aa=0,bb=0,ab=0;
    for(let y=-R;y<=R;y++){let i=(ay+y)*w+ax-R,j=(by+y)*w+bx-R;for(let x=0;x<=2*R;x++){const u=A[i++],v=B[j++];sa+=u;sb+=v;aa+=u*u;bb+=v*v;ab+=u*v;}}
    const n=121,va=aa-sa*sa/n,vb=bb-sb*sb/n;return va<n||vb<n?-1:(ab-sa*sb/n)/Math.sqrt(va*vb);
  }
  return {Scene,see,eye,spot,beam,roundShape,roundStates,flatShape,flatStates,locate};
});
