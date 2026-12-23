/* Follows an object live by where the camera is in the whole scene, not only by the print on the object.
 *
 * Two halves, so that a slow map never holds up the picture:
 *   Follower  runs on every camera frame. It follows corners all over the picture and works out the
 *             camera from those whose place in the room is known.
 *   Mapper    runs beside it on key frames. It gives corners their place in the room (phone-scene.js),
 *             and fits the tapped object's shape to its outline from several sides.
 * phone-tracker.js still leads until the map is ready, and whenever the object itself is moved.
 * Positions are measured in every frame and never averaged over time. */
(function(root,factory){
  const node=typeof module==='object'&&module.exports,api=node?factory(require('./phone-surface.js'),require('./phone-scene.js'),require('./phone-tracker.js')):factory(root.PhoneSurface,root.PhoneScene,root.PhoneTracker);
  if(node)module.exports=api;else root.PhoneLive=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(Surface,PhoneScene,PhoneTracker){
  'use strict';
  const {Scene,see,eye,spot,beam,roundShape,roundStates,flatShape,flatStates}=PhoneScene,{dot,unit}=Surface;
  const REACH=2.5,LEAST=14;                   // pixels a corner may be off, and corners needed to place the camera
  const KEYS=36;                              // key frames kept in the map
  const VIEWS=8;                              // outlines used for the shape
  const median=a=>{const s=Array.from(a).sort((x,y)=>x-y);return s.length?s[s.length>>1]:0;};
  const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);

  /** Runs on every frame. */
  class Follower extends Scene {
    constructor(cv,size){super(cv,size);this.map=null;this.camera=null;this.last3=null;this.serial=0;this.lost=0;this.n=-1;this.scale=1;}
    /** Returns the key frame to hand to the mapper, or null. */
    next(gray,wanted=false){
      const cv=this.cv,image=new cv.Mat(this.height,this.width,cv.CV_8UC1);image.data.set(gray);this.n++;
      const before=this.last;
      if(before&&this.live.length){
        const from=this.live.map(l=>l.at),there=this.flow(before,image,from),back=this.flow(image,before,there.to,from);
        this.live=this.live.filter((l,i)=>{l.at=there.to[i];return there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-from[i][0],back.to[i][1]-from[i][1])<.7;});
      }
      this.last=image;before?.delete();this.locate();
      const key=this.keys.at(-1);let fresh=!key||wanted;
      if(!fresh&&!this.held){
        const moved=this.live.filter(l=>l.key===key.n).map(l=>Math.hypot(l.at[0]-l.from[0],l.at[1]-l.from[1]));
        fresh=median(moved)>.045*this.long||moved.length<.55*key.count||moved.length<40;
        if(this.camera===null&&this.map)fresh=fresh&&moved.length>40;
      }
      return fresh?this.mark(image):null;
    }
    /** Place the camera of the newest frame. */
    locate(){
      if(!this.map){this.camera=null;return;}
      const {X:where,f}=this.map,X=[],p=[],who=[];this.f=f;
      for(const l of this.live){const w=where.get(l.id);if(w){X.push(w);p.push(l.at);who.push(l);}}
      let c=null;
      if(X.length>=LEAST)c=this.pose({X,p},this.camera||this.guess,LEAST);
      if(c){let n=0;who.forEach((l,i)=>{const off=this.error(c,X[i],p[i]);if(off<REACH)n++;l.off=off<2*REACH?0:(l.off||0)+1;});if(who.some(l=>l.off>4))this.live=this.live.filter(l=>!(l.off>4));this.agree=n/X.length;}
      if(!c&&this.lost%2===0)c=this.recognise();
      if(c){this.camera=c;this.guess=c;this.lost=0;}else{this.camera=null;this.lost++;}
    }
    /** Find the camera again from what key frames looked like. */
    recognise(){
      const marks=this.map.marks;if(!marks?.length)return null;
      const cv=this.cv,k=new cv.KeyPointVector(),d=new cv.Mat();this.orb.detectAndCompute(this.last,this.none,k,d);const now={spots:[],descriptors:d};for(let i=0;i<k.size();i++){const q=k.get(i).pt;now.spots.push([q.x,q.y]);}k.delete();
      try{
        // The key frames closest to the last known camera first, and the others in turn.
        const order=marks.slice().sort((a,b)=>this.guess?gap(eye(a.camera),eye(this.guess))-gap(eye(b.camera),eye(this.guess)):0),n=order.length,picks=new Set([order[0],order[1+this.lost%Math.max(1,n-1)],order[1+(this.lost*3+1)%Math.max(1,n-1)]]);
        for(const m of picks){
          if(!m)continue;const X=[],p=[];for(const [a,b] of this.pair({descriptors:m.descriptors,spots:m.X},now))if(a){X.push(a);p.push(b);}
          if(X.length<12)continue;const c=this.pose({X,p},null,10);if(!c)continue;
          this.live=[];this.recall(c,m);return c;
        }
        return null;
      }finally{d.delete();}
    }
    /** Pick up known corners again that are in view but not being followed. */
    recall(camera,only=null){
      const where=this.map.X,busy=new Set(this.live.map(l=>l.id)),e=eye(camera),near=this.keys.filter(k=>k.camera).sort((a,b)=>gap(eye(a.camera),e)-gap(eye(b.camera),e)).slice(0,only?3:2);
      for(const k of near){
        const ids=[],from=[],to=[];
        k.ids.forEach((id,i)=>{const X=where.get(id);if(!X||busy.has(id))return;const at=this.project(camera,X);if(!at||at[0]<8||at[1]<8||at[0]>this.width-8||at[1]>this.height-8)return;if(this.live.some(l=>Math.abs(l.at[0]-at[0])<5&&Math.abs(l.at[1]-at[1])<5))return;ids.push(id);from.push(k.at[i]);to.push(at);});
        if(ids.length<4)continue;const there=this.flow(k.image,this.last,from,to),back=this.flow(this.last,k.image,there.to,from);
        ids.forEach((id,i)=>{const q=there.to[i];if(there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-from[i][0],back.to[i][1]-from[i][1])<.7&&Math.hypot(q[0]-to[i][0],q[1]-to[i][1])<(only?14:7)){busy.add(id);this.live.push({id,at:q});}});
      }
    }
    mark(image){
      if(this.camera&&this.map)this.recall(this.camera);
      const count=this.keys.length;this.frames={[this.n]:{}};this.key(this.n,image);const k=this.keys[count];
      k.ids=this.live.map(l=>l.id);k.at=this.live.map(l=>l.at);k.camera=this.camera;
      // Older key frames are only needed for their pictures: keep those that see the scene from different places.
      const data={n:k.n,ids:k.ids,at:k.at,sharp:k.sharp,spots:k.spots,descriptors:new Uint8Array(k.descriptors.data),gray:new Uint8Array(image.data),camera:this.camera};
      k.descriptors.delete();k.descriptors=new this.cv.Mat();k.spots=[];return data;
    }
    /** Take over a newer map. */
    use(map){
      const cv=this.cv,first=!this.map;for(const m of this.map?.marks||[])m.descriptors.delete();
      const marks=map.marks.map(m=>{const d=new cv.Mat(m.descriptors.length/32,32,cv.CV_8UC1);d.data.set(m.descriptors);return {camera:m.camera,X:m.X,descriptors:d};});
      this.map={...map,marks};const at=new Map(map.cameras);
      this.keys=this.keys.filter((k,i)=>{k.camera=at.get(k.n)||null;if(!k.camera&&i<this.keys.length-6){k.image.delete();k.descriptors.delete();return false;}return true;});
      if(first)this.guess=map.cameras.at(-1)[1];this.camera=this.camera||null;this.locate();
    }
    close(){for(const m of this.map?.marks||[])m.descriptors.delete();super.close();}
  }

  /** Compares what surrounds the tap with other key frames, for any surface it could lie on. The edges in the
   *  picture then fall on edges only when the surface is at the right distance and angle. On plain things the
   *  object's own border is what lines up. */
  class Look {
    constructor(mapper,o,c0,depth){
      const {cv,width:w,height:h,f}=mapper,[px,py]=o.outline.point,k=o.wide/w,tall=o.mask.length/o.wide,dark=new Uint8Array(w*h);let area=0;
      for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(o.mask[Math.min(tall-1,Math.round(y*k))*o.wide+Math.min(o.wide-1,Math.round(x*k))]>0){dark[y*w+x]=1;area++;}
      const reach=Math.sqrt(area),pad=Math.max(2,Math.round(.05*reach)),far=.55*reach,step=Math.max(1,Math.round(reach/45));
      Object.assign(this,{mapper,c0,f,w,h,reach,x0:px,y0:py,half:far});this.at=[];
      for(let y=Math.max(6,Math.round(py-far));y<Math.min(h-6,py+far);y+=step)for(let x=Math.max(6,Math.round(px-far));x<Math.min(w-6,px+far);x+=step){
        if((x-px)**2+(y-py)**2>far*far)continue;let on=dark[y*w+x];
        for(const [a,b] of [[pad,0],[-pad,0],[0,pad],[0,-pad]])on|=dark[Math.max(0,Math.min(h-1,y+b))*w+Math.max(0,Math.min(w-1,x+a))];
        if(on)this.at.push([x,y]);
      }
      // Sharp key frames from as many directions as possible, but not from too far round.
      const e=eye(c0),v=beam(mapper.size,c0,[px,py]),X=v.map((q,i)=>e[i]+q*depth),way=c=>unit(eye(c).map((q,i)=>q-X[i])),front=way(c0),open=[];
      for(const key of mapper.keys){if(!key.camera||key.n===o.n)continue;const d=way(key.camera),turn=Math.acos(Math.min(1,dot(d,front))),p=spot(mapper.size,key.camera,X);if(turn<.7&&turn>.05&&p&&p[0]>10&&p[1]>10&&p[0]<w-10&&p[1]<h-10)open.push({key,d});}
      this.views=[];const had=[front];
      while(this.views.length<8&&open.length){let best=0,most=-1;open.forEach((q,i)=>{const t=Math.min(...had.map(d=>Math.acos(Math.min(1,dot(d,q.d)))));if(t>most){most=t;best=i;}});const q=open.splice(best,1)[0];had.push(q.d);this.views.push(q.key);}
      this.home=mapper.keys.find(q=>q.n===o.n);this.turn=this.views.length?Math.max(...this.views.map(q=>Math.acos(Math.min(1,dot(way(q.camera),front))))):0;this.soft(4);
    }
    soft(s){
      this.others=this.views.map(k=>this.mapper.edges(k,s));const mine=this.mapper.edges(this.home,s);this.mine=this.at.map(([x,y])=>mine[y*this.w+x]);
    }
    /** `carry(camera)` gives a function from tapped pixel to pixel in that camera, or null where hidden. */
    score(carry){
      const {w,h,at,mine}=this,n=at.length,all=[];
      this.views.forEach((key,q)=>{
        const go=carry(key.camera),E=this.others[q];let m=0,a=0,b=0,aa=0,bb=0,ab=0;if(!go){all.push(0);return;}
        for(let i=0;i<n;i++){
          const p=go(at[i][0],at[i][1]);if(!p)continue;const x=p[0],y=p[1];if(!(x>2&&y>2&&x<w-3&&y<h-3))continue;
          const ix=x|0,iy=y|0,u=x-ix,v=y-iy,j=iy*w+ix,t=(E[j]*(1-u)+E[j+1]*u)*(1-v)+(E[j+w]*(1-u)+E[j+w+1]*u)*v,s=mine[i];m++;a+=s;b+=t;aa+=s*s;bb+=t*t;ab+=s*t;
        }
        all.push(m<.5*n?0:(ab-a*b/m)/Math.sqrt((aa-a*a/m)*(bb-b*b/m)+1e-6));
      });
      if(!all.length)return 0;all.sort((x,y)=>y-x);const keep=all.slice(0,Math.max(1,Math.ceil(all.length*.67)));return keep.reduce((x,y)=>x+y,0)/keep.length;
    }
    /** A flat side as one over its distance: at the tap, and its change to the right and down. */
    flat([a,b,c]){
      const {f,w,h,x0,y0,half,c0}=this,B=b*f/half,C=c*f/half,A=a-b*(x0-w/2)/half-c*(y0-h/2)/half,n=[B,C,A];     // n·X = 1 in the tapped camera
      return camera=>{
        const R=Surface.multiply(camera,[c0[0],c0[3],c0[6],c0[1],c0[4],c0[7],c0[2],c0[5],c0[8]]),t=[0,1,2].map(i=>camera[9+i]-(R[i*3]*c0[9]+R[i*3+1]*c0[10]+R[i*3+2]*c0[11]));
        const M=R.map((v,i)=>v+t[i/3|0]*n[i%3]),[m0,m1,m2,m3,m4,m5,m6,m7,m8]=M;
        return (x,y)=>{const u=(x-w/2)/f,v=(y-h/2)/f,z=m6*u+m7*v+m8;return z>1e-4?[f*(m0*u+m1*v+m2)/z+w/2,f*(m3*u+m4*v+m5)/z+h/2]:null;};
      };
    }
    numbers({n,d}){
      const c=this.c0,m=[0,1,2].map(i=>c[i*3]*n[0]+c[i*3+1]*n[1]+c[i*3+2]*n[2]),D=d+m[0]*c[9]+m[1]*c[10]+m[2]*c[11];if(Math.abs(D)<1e-9)return null;const [B,C,A]=m.map(v=>v/D);
      return [A+B*(this.x0-this.w/2)/this.f+C*(this.y0-this.h/2)/this.f,B*this.half/this.f,C*this.half/this.f];
    }
    plane([a,b,c]){
      const {f,w,h,x0,y0,half,c0}=this,B=b*f/half,C=c*f/half,A=a-b*(x0-w/2)/half-c*(y0-h/2)/half,m=[B,C,A],l=Math.hypot(...m);
      return {n:[0,1,2].map(i=>(c0[i]*m[0]+c0[3+i]*m[1]+c0[6+i]*m[2])/l),d:(1-m[0]*c0[9]-m[1]*c0[10]-m[2]*c0[11])/l};
    }
    fine(p){return p&&p[0]>0&&Math.abs(p[1])+Math.abs(p[2])<.8*p[0];}
    /** Shift and tilt a flat side until its edges line up. */
    settle(p){
      let best=0;
      for(const [soft,start] of [[4,.04],[2,.012]]){
        this.soft(soft);best=this.score(this.flat(p));
        for(let step=start;step>start/5;){let better=false;
          for(const way of [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[1,0,1],[1,0,-1]])for(const s of [step,-step]){const q=p.map((v,i)=>v+s*p[0]*way[i]);if(!this.fine(q))continue;const v=this.score(this.flat(q));if(v>best+1e-4){best=v;p=q;better=true;}}
          if(!better)step/=2;}
      }
      this.soft(4);return {p,score:this.score(this.flat(p)),fine:best};
    }
  }

  /** Runs on key frames, away from the picture. */
  class Mapper extends Scene {
    constructor(cv,size){super(cv,size);this.started=false;this.views=[];this.asked=new Set();this.object=null;this.shape=null;this.tries=0;}
    add({n,ids,at,sharp,spots,descriptors,gray,tap,camera}){
      const cv=this.cv,k=this.keys.length,image=new cv.Mat(this.height,this.width,cv.CV_8UC1),d=new cv.Mat(descriptors.length/32,32,cv.CV_8UC1);image.data.set(gray);d.data.set(descriptors);
      this.keys.push({n,image,count:ids.length,sharp,spots,descriptors:d,camera:null,guess:camera,tap,marks:null});
      ids.forEach((id,i)=>{while(this.tracks.length<=id)this.tracks.push({seen:new Map(),X:null});this.tracks[id].seen.set(k,at[i]);});
    }
    /** Bring the map up to date. Returns what the follower needs, or null while there is none. */
    update(){
      if(!this.started){
        if(this.keys.length<3)return null;this.tries++;
        const fresh=this.tracks.map(t=>new Map(t.seen)),f=this.f,start=this.begin();
        this.tracks.forEach((t,i)=>{if(i<fresh.length)t.seen=fresh[i];t.X=start?start.points[i]||null:null;});this.keys.forEach((k,i)=>{k.camera=start?start.cameras[i]:null;});this.f=f;
        if(!start)return null;
        this.start=start;this.grow();if(this.placed().length<Math.min(3,this.keys.length)){this.keys.forEach(k=>{k.camera=null;});for(const t of this.tracks)t.X=null;return null;}
        this.started=true;
      }else{
        const grown=this.placed().length;for(let next;(next=this.next());){next.camera=next.found;this.triangulate();}
        if(this.placed().length>grown){this.adjust(4);this.prune();this.triangulate();if(this.keys.length%4===0){this.revisit();this.adjust(4);this.prune();}}
      }
      this.trim();this.landmarks();return this.report();
    }
    /** A first pair of key frames that gives a clear picture of the room. */
    begin(){const good=s=>s.share>.55&&s.open>.02;return this.starts(3,good).find(good)||null;}
    /** How strong the edges are in a key frame, softened by s pixels. */
    edges(key,s){
      const had=key.edges||={};if(had[s])return had[s];const cv=this.cv,g=new cv.Mat(),x=new cv.Mat(),y=new cv.Mat(),m=new cv.Mat();
      key.image.convertTo(g,cv.CV_32F);cv.GaussianBlur(g,g,new cv.Size(0,0),s);cv.Sobel(g,x,cv.CV_32F,1,0);cv.Sobel(g,y,cv.CV_32F,0,1);cv.magnitude(x,y,m);
      const out=new Float32Array(m.data32F),most=96/s;for(let i=0;i<out.length;i++)if(out[i]>most)out[i]=most;for(const o of [g,x,y,m])o.delete();return had[s]=out;
    }
    /** Drop key frames that show nothing the others do not. */
    trim(){
      while(this.keys.length>KEYS){
        let worst=-1,least=Infinity;const eyes=this.keys.map(k=>k.camera&&eye(k.camera));
        for(let i=1;i<this.keys.length-3;i++){if(this.keys[i].tapped)continue;if(!eyes[i]){worst=i;break;}let d=Infinity;for(let j=0;j<this.keys.length;j++)if(j!==i&&eyes[j])d=Math.min(d,gap(eyes[i],eyes[j]));if(d<least){least=d;worst=i;}}
        if(worst<0)return;const k=this.keys.splice(worst,1)[0];k.image.delete();k.descriptors.delete();
        for(const t of this.tracks)if(t.seen.size)t.seen=new Map([...t.seen].filter(([i])=>i!==worst).map(([i,p])=>[i>worst?i-1:i,p]));
      }
    }
    /** Give distinctive spots their place too, so the follower can recognise the room after looking away. */
    landmarks(){
      const placed=this.keys.map((k,i)=>i).filter(i=>this.keys[i].camera);
      for(let a=0;a+1<placed.length;a++){
        const i=placed[a],k=this.keys[i];if(k.marks&&k.markedAt===this.f)continue;const other=this.keys[placed[a+1]];
        const X=new Array(k.spots.length).fill(null);if(k.found2!==other.n){k.pairs=this.match(k,other);k.found2=other.n;}
        for(const [q,p,r] of k.pairs){const v=PhoneScene.locate({width:this.width,height:this.height,f:this.f},[[k.camera,p],[other.camera,r]]);if(v&&v.off<1.5&&v.angle>.02)X[q]=v.X;}
        k.marks=X;
      }
    }
    match(a,b){
      if(a.descriptors.rows<2||b.descriptors.rows<2)return [];const m=new this.cv.DMatchVectorVector(),out=[];this.matcher.knnMatch(a.descriptors,b.descriptors,m,2);
      for(let i=0;i<m.size();i++){const v=m.get(i);if(v.size()>1){const p=v.get(0),q=v.get(1);if(p.distance<60&&p.distance<.8*q.distance)out.push([p.queryIdx,a.spots[p.queryIdx],b.spots[p.trainIdx]]);}v.delete();}
      m.delete();return out;
    }
    report(){
      const X=new Map();this.tracks.forEach((t,i)=>{if(t.X)X.set(i,t.X);});
      const marks=this.keys.filter(k=>k.camera&&k.marks).map(k=>{const keep=k.marks.map((v,i)=>v?i:-1).filter(i=>i>=0),d=new Uint8Array(keep.length*32);keep.forEach((q,i)=>d.set(k.descriptors.data.subarray(q*32,q*32+32),i*32));return {camera:k.camera,X:keep.map(i=>k.marks[i]),descriptors:d};}).filter(m=>m.X.length>=12);
      this.fit();return {f:this.f,X,marks,cameras:this.keys.filter(k=>k.camera).map(k=>[k.n,k.camera]),shape:this.shape,ask:this.ask()};
    }

    // ------------------------------------------------------------ the tapped object
    /** `outline` is phone-tracker.js's description of `mask`, both from key frame n. */
    tapped({n,mask,wide,outline}){
      this.object={n,mask,wide,outline};this.flat=null;this.views=[{n,mask,wide}];this.asked=new Set([n]);this.shape=null;const k=this.keys.find(k=>k.n===n);if(k)k.tapped=true;
    }
    /** Another outline of the same object. */
    outlined({n,mask,wide}){if(mask)this.views.push({n,mask,wide});}
    cam(n){return this.keys.find(k=>k.n===n)?.camera||null;}
    get size(){return {width:this.width,height:this.height,f:this.f};}
    /** The next key frame worth outlining, chosen to see the object from as many sides as possible. */
    ask(){
      const s=this.shape;if(!s||!this.object||this.views.length>=VIEWS+4)return null;const w=this.width,h=this.height;let best=null;
      const way=c=>unit(eye(c).map((v,i)=>v-s.middle[i])),had=this.views.map(v=>this.cam(v.n)).filter(Boolean).map(way);
      for(const k of this.keys){
        if(!k.camera||this.asked.has(k.n))continue;const p=spot(this.size,k.camera,s.middle);if(!p||p[0]<.12*w||p[0]>.88*w||p[1]<.1*h||p[1]>.9*h)continue;
        const d=way(k.camera),turn=Math.min(...had.map(v=>Math.acos(Math.min(1,dot(v,d)))));if(turn>.09&&(!best||turn<best.turn))best={n:k.n,point:{x:p[0]/w,y:p[1]/h},turn};
      }
      if(best)this.asked.add(best.n);return best;
    }
    fit(){
      const o=this.object,c0=o&&this.cam(o.n);if(!c0)return;
      const {outline,mask,wide}=o,size=this.size,w=this.width,h=this.height,[px,py]=outline.point,b=outline.box,e=eye(c0),far=X=>gap(X,e),v=beam(size,c0,[px,py]);
      const key=this.keys.findIndex(k=>k.n===o.n),all=[],inside=[],k=wide/w,tall=mask.length/wide;
      for(const t of this.tracks)if(t.X){const p=spot(size,c0,t.X);if(!p||p[0]<0||p[1]<0||p[0]>=w||p[1]>=h)continue;all.push([p,t.X]);const i=Math.round(p[1]*k),j=Math.round(p[0]*k);if(i<tall&&j<wide&&mask[i*wide+j]>0&&t.seen.has(key))inside.push([p,t.X]);}
      const d=inside.map(([,X])=>far(X)).sort((x,y)=>x-y),span=b[2]-b[0],foot=all.filter(([p])=>p[0]>b[0]-span&&p[0]<b[2]+span&&p[1]>b[3]-.25*span&&p[1]<b[3]+.4*span).map(([,X])=>far(X)),near=foot.length>4?median(foot):null;
      const known=d.length>5,depth=known?d[Math.floor(.3*d.length)]:near||(all.length>8?median(all.slice().sort((x,y)=>Math.hypot(x[0][0]-px,x[0][1]-py)-Math.hypot(y[0][0]-px,y[0][1]-py)).slice(0,12).map(([,X])=>far(X))):null);if(!depth)return;
      const views=this.views.map(q=>({...q,camera:this.cam(q.n)})).filter(q=>q.camera).slice(0,VIEWS+1);
      const look=new Look(this,o,c0,depth),seen=look.views.length;
      // Flat: planes through the measured points, and boards that face the camera, compared with the other pictures.
      const reach=.3*Math.min(b[2]-b[0],b[3]-b[1]),weigh=q=>Math.exp(-((q[0][0]-px)**2+(q[0][1]-py)**2)/(2*reach*reach))+1e-3,tries=[];let left=inside,share=null;
      if(this.flat){const p=look.numbers(this.flat);if(look.fine(p))tries.push(p);}
      for(let i=0;i<4&&left.length>=8;i++){
        const s=flatShape(left.map(q=>q[1]),left.map(weigh),.012*depth);if(!s)break;if(i===0)share=s.share;const p=look.numbers(s);if(look.fine(p))tries.push(p);
        left=left.filter(q=>Math.abs(dot(s.n,q[1])-s.d)>.012*depth);
      }
      const tilt=1/f0(c0,v,depth);for(const k of [.8,.9,1,1.12,1.25])tries.push([tilt/k,0,0]);
      let flat=null;
      if(seen){const s=tries.map(p=>({p,score:look.score(look.flat(p))})).sort((x,y)=>y.score-x.score);flat=s.slice(0,2).map(q=>look.settle(q.p)).sort((x,y)=>y.score-x.score)[0];}
      else flat={p:tries[0],score:0};
      const plane=look.plane(flat.p);
      // Round: the outlines from all sides.
      let round=null;
      for(const q of this.views)if(q.boxy===undefined)q.boxy=boxiness(this.cv,q.mask,q.wide);
      const boxy=median(views.map(q=>q.boxy)),up=this.standing(all,o,c0,near||depth,outline);
      if(this.views[0].boxy>.03&&boxy>.045&&views.length>=2){
        const full={...outline,point:[px,py]};round=roundShape(size,views,full,(known?[.85,1,1.15]:[.65,.8,1,1.2,1.5]).map(q=>q*depth),up);
        if(known&&near&&(!round||round.off>1.5)){const again=roundShape(size,views,full,[.65,.8,1,1.2,1.5].map(q=>q*near),up);if(again&&(!round||again.off<round.off))round=again;}
        // How far the outlines disagree, as a share of the radius.
        if(round){round.rough=round.off*see(c0,round.P)[2]/this.f/round.r;if(round.used<Math.min(4,views.length)||round.rough>.06)round=null;}
      }
      const c=[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]].map(([x,y])=>[.85*x+.15*(b[0]+b[2])/2,.85*y+.15*(b[1]+b[3])/2]);
      let roundly=0;
      if(round&&seen){const s={kind:'round',data:round,axis:outline.axis};roundly=look.score(camera=>{const at=place(size,s,c0,camera);if(!at?.state)return null;const g=Surface.fromSpec(at.surface),lift=g.lifter(at.start);return (x,y)=>{const uv=lift(x,y),p=uv&&g.project(uv,at.state);return p&&p[2]>.1?p:null;};});}
      const lead=roundly-flat.score,pick=round&&(round.rough<.03?lead>-.35:lead>-.1)?'round':'flat';
      const middle=pick==='round'?round.P:v.map((q,i)=>e[i]+q*(plane.d-dot(plane.n,e))/dot(plane.n,v));this.flat=plane;
      this.shape={kind:pick,data:pick==='round'?round:plane,corners:c,axis:outline.axis,camera:c0,middle,rough:!seen||Math.max(roundly,flat.score)<.4,views:views.length,
        notes:{known,inside:inside.length,share,seen,turn:look.turn,flat:flat.score,fine:flat.fine,round:round&&[round.rough,round.used,round.turn,round.k,roundly],boxy,up:!!up,isround:!!outline.round,quad:!!outline.quad}};
    }
    /** Which way is up from the table the object stands on, or null. */
    standing(all,o,c0,depth,outline){
      const b=outline.box,span=b[2]-b[0],k=o.wide/this.width,tall=o.mask.length/o.wide,under=all.filter(([p])=>{const i=Math.round(p[1]*k),j=Math.round(p[0]*k);return !(i<tall&&j<o.wide&&o.mask[i*o.wide+j]>0)&&p[1]>b[1]+.5*(b[3]-b[1]);});
      if(under.length<20)return null;const foot=[(b[0]+b[2])/2,b[3]],s=flatShape(under.map(q=>q[1]),under.map(([p])=>1/(1+((p[0]-foot[0])**2+(p[1]-foot[1])**2)/(1.5*span)**2)),.015*depth);
      if(!s||s.share<.4)return null;const n=[0,1,2].map(i=>c0[i*3]*s.n[0]+c0[i*3+1]*s.n[1]+c0[i*3+2]*s.n[2]),flat=Math.hypot(n[0],n[1]);
      // A thing that lies on its side, or a wall behind it, says nothing about its axis.
      if(flat<.25)return null;const lined=(n[0]*outline.axis[0]+n[1]*outline.axis[1])/flat;return Math.abs(lined)>.8?s.n.map(v=>v*Math.sign(lined)):null;
    }
    states(shape,c0,camera=c0){return place(this.size,shape,c0,camera);}
  }
  /** Smallest error, as a share of the size, when the outline gets six corners: small for boxes, larger for round things. */
  function boxiness(cv,mask,wide){
    const m=new cv.Mat(mask.length/wide,wide,cv.CV_8UC1),list=new cv.MatVector(),tree=new cv.Mat();m.data.set(mask);cv.findContours(m,list,tree,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE);
    let best=null,most=0;for(let i=0;i<list.size();i++){const c=list.get(i),a=cv.contourArea(c);if(a>most){best?.delete();best=c;most=a;}else c.delete();}
    let high=0;if(best){const hull=new cv.Mat(),poly=new cv.Mat();cv.convexHull(best,hull);const size=Math.sqrt(Math.max(1,cv.contourArea(hull)));let low=0;high=.4;for(let i=0;i<12;i++){const e=(low+high)/2;cv.approxPolyDP(hull,poly,e*size,true);if(poly.rows<=6)high=e;else low=e;}for(const q of [hull,poly,best])q.delete();}
    for(const q of [m,list,tree])q.delete();return high;
  }
  /** Depth along the camera's axis of a spot `far` away in direction v. */
  const f0=(c,v,far)=>far*(c[6]*v[0]+c[7]*v[1]+c[8]*v[2]);
  /** The surface and its state in one frame, in the terms of phone-surface.js. */
  function place(size,shape,c0,camera){
    const made=shape.kind==='round'?roundStates(size,[c0,camera],0,shape.data,shape.axis):flatStates(size,[c0,camera],0,shape.data,shape.corners);
    return made&&{surface:made.surface,state:made.states[1],start:made.states[0]};
  }

  /** What the page talks to. Same calls and answers as phone-tracker.js.
   *  `send` hands work to the mapper: {type:'key'|'tap'|'outline'|'reset', ...}. */
  class Live {
    constructor(cv,send){this.cv=cv;this.send=send;this.print=new PhoneTracker.Tracker(cv);this.follower=null;this.reset();}
    reset(){this.follower?.close();this.follower=null;this.print.reset();Object.assign(this,{map:null,outline:null,home:null,out:null,skip:0,apart:0,moved:false,mode:'none',keyed:null});this.send({type:'reset'});}
    close(){this.follower?.close();this.follower=null;this.print.close();}
    start(frame){
      this.reset();const {gray,width,height}=frame;this.size={width,height};this.follower=new Follower(this.cv,this.size);this.send({type:'begin',width,height});
      this.print.start(frame);this.step(gray,true);this.home=this.follower.n;return this.out=this.answer(null,'awaiting-mask');
    }
    step(gray,wanted=false){
      const key=this.follower.next(gray,wanted);this.keyed=key?key.n:null;
      if(key){const r=this.out;key.tap=this.outline&&r?.valid&&r.by==='print'?this.at(r,this.outline.point):null;this.send({type:'key',key});}
    }
    setMask(data){
      const r=this.print.setMask(data);if(!r.outline)return this.out=r;
      this.outline=r.outline;this.shapeless=!r.surface;this.send({type:'tap',n:this.home,mask:data.mask,wide:data.width,outline:r.outline});return this.out=this.choose(r);
    }
    update(frame){
      if(!this.follower)return this.print.update(frame);
      this.step(frame.gray);
      if(!this.outline){this.print.update(frame);return this.out=this.answer(null,'awaiting-mask');}
      // Once the room carries the design, the print is only looked at now and then.
      const sure=this.scene();let r=null;
      if(!sure||!this.print.lost&&this.print.state)r=this.print.update(frame);
      return this.out=this.choose(r,sure);
    }
    /** A newer map from the mapper. */
    use(map){if(!this.follower)return;this.follower.use(map);this.map=map;}
    /** Where the room says the design is, or null. */
    scene(){
      const s=this.map?.shape,c=this.follower.camera;if(!s||!c||this.moved)return null;
      const made=place({...this.size,f:this.map.f},s,s.camera,c);return made?{...made,rough:s.rough,hidden:!made.state}:null;
    }
    choose(r,room=this.scene()){
      if(room&&!room.rough){
        if(room.hidden)return this.answer(null,'turned-away',room);
        return this.answer(room.state,'tracking',room,'room');
      }
      if(r?.valid)return {...r,by:'print'};
      if(room?.state)return this.answer(room.state,'tracking',room,'rough');
      const near=!this.map?.shape&&this.nearby();if(near)return this.answer(near,'tracking',{surface:{kind:'plane',...this.size}},'nearby');
      return this.answer(null,'searching');
    }
    /** Before the map is ready: move with what is seen closest to the object. */
    nearby(){
      const o=this.outline,b=o.box,f=this.follower,key=f.keys.find(k=>k.n===this.home);if(!key)return null;
      if(!this.origin){this.origin=new Map(key.ids.map((id,i)=>[id,key.at[i]]));}
      const size=Math.max(b[2]-b[0],b[3]-b[1]),far=p=>Math.hypot(Math.max(b[0]-p[0],0,p[0]-b[2]),Math.max(b[1]-p[1],0,p[1]-b[3]));
      const pairs=f.live.filter(l=>this.origin.has(l.id)).map(l=>({a:this.origin.get(l.id),b:l.at})).map(q=>({...q,d:far(q.a)})).sort((x,y)=>x.d-y.d).filter((q,i)=>i<12||q.d<.25*size);
      if(pairs.length<6)return null;let w=pairs.map(q=>1/(1+(q.d/(.1*size))**2)),m=null;
      for(let pass=0;pass<4;pass++){m=similar(pairs,w);if(!m)return null;w=pairs.map(q=>{const e=Math.hypot(m[0]*q.a[0]+m[1]*q.a[1]+m[2]-q.b[0],m[3]*q.a[0]+m[4]*q.a[1]+m[5]-q.b[1]);return 1/(1+(q.d/(.1*size))**2)/(1+(e/2)**2);});}
      return [...m,0,0,1];
    }
    at(r,[x,y]){const f=Surface.fromSpec(r.surface),uv=f.lift(x,y,f.start),p=uv&&f.project(uv,r.state);return p?[p[0],p[1]]:null;}
    answer(state,reason,room=null,by=null){
      const p=this.print;return {valid:!!state,reason,state,surface:room?.surface||p.surface?.spec||null,outline:this.outline,gain:p.gain,by,
        diagnostics:{matches:this.follower?.live.length??0,share:this.follower?.agree??0,views:this.map?.shape?.views??0,shape:room?.surface?.kind??null,settled:!!room&&!room.rough,held:0}};
    }
  }
  /** Least-squares turn, scale and shift taking a to b. */
  function similar(pairs,w){
    let W=0,ax=0,ay=0,bx=0,by=0;pairs.forEach((q,i)=>{W+=w[i];ax+=w[i]*q.a[0];ay+=w[i]*q.a[1];bx+=w[i]*q.b[0];by+=w[i]*q.b[1];});ax/=W;ay/=W;bx/=W;by/=W;
    let c=0,s=0,n=0;pairs.forEach((q,i)=>{const x=q.a[0]-ax,y=q.a[1]-ay,u=q.b[0]-bx,v=q.b[1]-by;c+=w[i]*(x*u+y*v);s+=w[i]*(x*v-y*u);n+=w[i]*(x*x+y*y);});if(!(n>1e-6))return null;c/=n;s/=n;
    return [c,-s,bx-c*ax+s*ay,s,c,by-s*ax-c*ay];
  }
  return {Follower,Mapper,Live,place};
});
