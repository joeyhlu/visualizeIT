/* Follows an object live by where the camera is in the whole scene, not only by the print on the object.
 *
 * Two halves, so that a slow map never holds up the picture:
 *   Follower  runs on every camera frame. It follows corners all over the picture and works out the
 *             camera from those whose place in the room is known.
 *   Mapper    runs beside it on key frames. It gives corners their place in the room (phone-scene.js),
 *             and fits the tapped object's shape to its outline from several sides.
 * The room is learned while the person points the camera, before they tap (`watch`), so the tapped object gets
 * its place almost at once. phone-tracker.js leads until the map is ready, and whenever the object itself is moved.
 * Positions are measured in every frame and never averaged over time. */
(function(root,factory){
  const node=typeof module==='object'&&module.exports,api=node?factory(require('./phone-surface.js'),require('./phone-scene.js'),require('./phone-tracker.js'),require('./phone-grip.js'),require('./phone-panel.js')):factory(root.PhoneSurface,root.PhoneScene,root.PhoneTracker,root.PhoneGrip,root.PhonePanel);
  if(node)module.exports=api;else root.PhoneLive=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(Surface,PhoneScene,PhoneTracker,PhoneGrip,PhonePanel){
  'use strict';
  const {Scene,see,eye,spot,beam,roundShape,roundStates,flatShape,flatStates}=PhoneScene,{dot,unit}=Surface;
  const LEAST=14;                             // corners needed to place the camera
  const REACH=2.5,FAINT=4;                    // pixels a corner may be off, and the same for faint marks on a bare table
  const KEYS=36;                              // key frames kept in the map
  const OVAL=.965;                 // an outline this near to an ellipse is a flat disc, such as the seat of a stool, and nothing that stands
  const LOOKS=6;                   // sides of an object seen before a design on a flat side may turn out to be on a round one
  const PANEL=1.2;                 // how clear the four edges of a panel must be, see phone-panel.js
  const RIVALS=6;                  // rectangles that are tried
  const COVERED=60;                // thirtieths of a second in full view without its edges after which something is in front of a panel
  const PROVEN=30;                 // pictures in which its edges were seen after which a panel is one
  const DARK=75,PRINTED=25;        // a panel darker than this all over, or with fewer marks on it, has no print to follow
  const APART=4.5;                 // pixels between where print and edges have the corners from which on the print is a reflection
  const CLEAR=.8;                  // how much a panel looks like it did when nothing speaks against it
  const LOST=4;                    // pictures without them after which something else says where the design is
  const WAIT=36;                   // thirtieths of a second that a design waits at most until its place is measured
  const LEAP=.006;               // of the long side of the picture, from one picture to the next
  const AGREED=6;                             // frames in a row the room must agree with the print before it leads
  const UNPLACED=14;                          // key frames kept while there is no map yet
  const FEW=130;                              // corners used to find the first cameras
  const VIEWS=8;                              // outlines used for the shape
  const COAST=60;                             // thirtieths of a second a design moves on with the picture around it while the camera's place is lost
  const TREMBLE=.004;              // how far the print may jump against the picture around it, per frame, in object sizes
  const ASTRAY=.15;                           // how far, as a share of its size, a guess may be from where the object was last outlined
  const CHECK=15;                             // thirtieths of a second between outlines that check where a round thing is once the room carries it
  const ROUND=.6;                             // how sure the outline must be before a thing is taken for round at once
  const BENT=.012;                            // how strongly a side that looks flat may turn out bent across the design, as a share of its distance
  const SMOOTH=33;                            // milliseconds a picture may take before long jobs are spread out
  const SCARCE=120;                           // with fewer corners left a new key frame can't wait
  const FEWER=280;                            // corners followed on a slow phone
  const median=a=>{const s=Array.from(a).sort((x,y)=>x-y);return s.length?s[s.length>>1]:0;};
  const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);

  /** The picture less its local brightness. Phones change the exposure all the time, and on plain things that
   *  moves the brightness more than the texture itself, so corners are followed in this. */
  function even(cv,gray,width,height,k=1){const box=2*Math.round(15.5*k-.5)+1;
    const image=new cv.Mat(height,width,cv.CV_8UC1),soft=new cv.Mat();image.data.set(gray);cv.blur(image,soft,new cv.Size(box,box));cv.addWeighted(image,1.5,soft,-1.5,128,image);soft.delete();return image;
  }

  /** On a slow phone a long search makes the next picture late, so things move further in between and the next search is
   *  longer still. So when pictures take long there is one long job a picture, and each kind rests in proportion to
   *  what it took. On a fast phone nothing waits. */
  class Pace{
    constructor(){this.clock=()=>performance.now();this.mean=0;this.free={};this.passed={};}
    begin(){this.from=this.clock();this.busy=false;}
    end(){const t=this.clock()-this.from;this.mean+=(Math.min(400,t)-this.mean)*(this.mean?.15:1);}
    /** How many times too long a picture takes. */
    get late(){return Math.max(0,this.mean/SMOOTH-1);}
    /** Whether a long job may run in this picture. One that had to give way twice goes first. */
    may(job){
      if(!this.late)return true;const now=this.clock();if(now<(this.free[job]||0))return false;
      if(this.busy&&(this.passed[job]=(this.passed[job]||0)+1)<3)return false;this.passed[job]=0;return true;
    }
    did(job,since){const now=this.clock(),t=now-since;if(t<.3*SMOOTH)return;this.busy=true;this.free[job]=now+t*Math.min(5,2*this.late);}
  }

  /** Runs on every frame. */
  class Follower extends Scene {
    constructor(cv,size){super(cv,size);this.map=null;this.camera=null;this.last3=null;this.serial=0;this.lost=0;this.tries=0;this.turn=0;this.n=-1;this.own=new Map();this.pace=null;}
    /** Returns the key frame to hand to the mapper, or null. `beats`: thirtieths of a second since the picture before.
     *  `went`: how the picture moved since then, [a,b,c,d,e,f], when that is known.
     *  `n` and `lost` count those, so that waits last as long on a phone that manages fewer pictures. */
    next(gray,wanted=false,beats=1,went=null){
      const image=even(this.cv,gray,this.width,this.height);this.n+=beats;this.beats=beats;this.turn++;this.gray=gray;
      const before=this.last;
      if(before&&this.live.length){
        const m=beats>1?went:null,mid=[this.width/2,this.height/2],to=([x,y])=>[m[0]*x+m[1]*y+m[2],m[3]*x+m[4]*y+m[5]],by=m&&to(mid).map((v,i)=>v-mid[i]),swing=this.swing=m?Math.hypot(...by)>8?by:null:this.swung(image,beats),from=this.live.map(l=>l.at),there=this.flow(before,image,from,m?from.map(to):swing?from.map(([x,y])=>[x+swing[0],y+swing[1]]):undefined),back=this.flow(image,before,there.to,from,1);
        this.live=this.live.filter((l,i)=>{l.was=from[i];l.at=there.to[i];return there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-from[i][0],back.to[i][1]-from[i][1])<.7;});
      }
      this.last=image;before?.delete();this.locate();
      const key=this.keys.at(-1);let fresh=!key||wanted;
      if(!fresh&&!this.held){
        const kept=this.live.filter(l=>l.key===key.n),moved=kept.map(l=>Math.hypot(l.at[0]-l.from[0],l.at[1]-l.from[1])),few=moved.length<.55*key.count||moved.length<40;
        fresh=median(moved)>(this.map?.045:.02)*this.long||few;
        // A shaking hand turns the phone more than it carries it anywhere. That shows nothing new, and a blurred picture shows it badly.
        if(fresh&&!few&&this.map&&this.camera&&key.camera&&this.n-key.n<30){
          const carried=median(this.beyondTurn(kept,key.camera,this.camera)),speed=median(kept.filter(l=>l.was).map(l=>Math.hypot(l.at[0]-l.was[0],l.at[1]-l.was[1])))/this.beats;
          if(carried<.03*this.long||speed>.02*this.long)fresh=false;
        }
        if(this.camera===null&&this.map)fresh=fresh&&this.n-key.n>=(moved.length>40?5:10);
      }
      const pace=this.pace;if(!fresh||!pace)return fresh?this.mark(image):null;
      if(!wanted&&this.live.length>=SCARCE&&!pace.may('key'))return null;
      this.most=pace.late>.5?FEWER:undefined;const since=pace.clock(),made=this.mark(image);pace.did('key',since);return made;
    }
    /** How far the whole picture went since the one before, [x,y] or null when that is little or unclear. On a slow phone a
     *  shaking hand moves it further between two pictures than corners can be followed without a hint. */
    swung(image,beats){
      const cv=this.cv,S=8,w=Math.round(this.width/S),h=Math.round(this.height/S),a=Math.round(.3*w),b=Math.round(.25*h),was=this.tiny,now=this.tiny=new cv.Mat();
      cv.resize(image,now,new cv.Size(w,h),0,0,cv.INTER_AREA);cv.GaussianBlur(now,now,new cv.Size(3,3),.8);
      if(!was||beats<2){was?.delete();return null;}
      const mid=was.roi(new cv.Rect(a,b,w-2*a,h-2*b)),fit=new cv.Mat();cv.matchTemplate(now,mid,fit,cv.TM_CCOEFF_NORMED);const m=cv.minMaxLoc(fit),still=fit.floatAt(b,a);for(const o of [was,mid,fit])o.delete();
      const d=[(m.maxLoc.x-a)*S,(m.maxLoc.y-b)*S];return (m.maxVal>.6&&m.maxVal>still+.05||m.maxVal>.3&&m.maxVal>still+.2)&&Math.hypot(...d)>S?d:null;
    }
    /** How far corners went since they were picked, beyond what turning the camera from a to b explains. */
    beyondTurn(list,a,b){
      const R=Surface.multiply(b,[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]]),f=this.f,cx=this.width/2,cy=this.height/2;
      return list.map(({from:[x,y],at})=>{const u=(x-cx)/f,v=(y-cy)/f,z=R[6]*u+R[7]*v+R[8];return Math.hypot(f*(R[0]*u+R[1]*v+R[2])/z+cx-at[0],f*(R[3]*u+R[4]*v+R[5])/z+cy-at[1]);});
    }
    /** Place the camera of the newest frame. */
    locate(){
      if(!this.map){this.camera=null;return;}
      const X=[],p=[],who=[];this.f=this.map.f;this.slip=this.map.slip||REACH;
      for(const l of this.live){const w=this.where(l.id);if(w){X.push(w);p.push(l.at);who.push(l);}}
      let c=null;
      if(X.length>=LEAST)c=this.pose({X,p},this.camera||this.guess,LEAST);
      if(c&&this.lost&&!this.near(c,X)){const n=X.filter((w,i)=>this.error(c,w,p[i])<this.slip).length;if(n<this.enough(X)||!this.confirmed(c,null,n,X.length))c=null;}
      if(c){let n=0;who.forEach((l,i)=>{const off=this.error(c,X[i],p[i]);if(off<this.slip)n++;l.off=off<this.slip?0:(l.off||0)+(off<2*this.slip?.4:1);});if(who.some(l=>l.off>4))this.live=this.live.filter(l=>!(l.off>4));this.agree=n/X.length;}
      // One search a frame, and fewer after a while: slow frames would only make the next jump bigger.
      if(!c&&(this.lost<12||this.tries%3===0||this.lost<75&&this.tries%3===1)){const since=this.pace?.clock();c=this.tries%2===0?this.reach():this.recognise();this.pace?.did('room',since);}
      if(c){this.camera=c;this.guess=c;this.lost=this.tries=0;}else{this.camera=null;this.lost+=this.beats;this.tries++;}
    }
    /** After a loss a few chance matches must not decide where the camera is: everything after would build on it. */
    enough(X){return Math.max(20,.5*X.length);}
    /** Whether a camera is where the last one could have moved to since. */
    near(c,X){
      const g=this.guess;if(!g||this.lost>15)return false;const e=eye(g),far=median(X.map(w=>gap(w,e))),k=.05+.01*this.lost,turn=Math.acos(Math.max(-1,Math.min(1,(c[0]*g[0]+c[1]*g[1]+c[2]*g[2]+c[3]*g[3]+c[4]*g[4]+c[5]*g[5]+c[6]*g[6]+c[7]*g[7]+c[8]*g[8]-1)/2)));
      return gap(eye(c),e)<k*far&&turn<k;
    }
    where(id){return this.map.X.get(id)||this.own.get(id);}
    /** How many corners of the map itself are in view. With plenty of them the camera's place is sure. */
    sees(){let n=0;for(const l of this.live)if(this.map?.X.has(l.id))n++;return n;}
    /** The mapper is a second or so behind. Until it has placed a corner, two key frames give a first place,
     *  so that a quick walk does not run off the edge of the map. */
    extend(key=this.keys.at(-1)){
      if(this.map.slab&&key.camera){
        const b=key.veil,size={width:this.width,height:this.height,f:this.f};key.ids.forEach((id,i)=>{if(this.where(id))return;const p=key.at[i];if(b&&p[0]>b[0]&&p[0]<b[2]&&p[1]>b[1]&&p[1]<b[3])return;const X=onto(this.map.slab,size,key.camera,p);if(X)this.own.set(id,X);});return;
      }
      const placed=this.keys.filter(k=>k.camera);if(placed.length<2)return;
      for(const id of key.ids){
        if(this.where(id))continue;let rays=[];for(const k of placed){const p=k.at[k.ids.indexOf(id)];if(p)rays.push([k.camera,p]);}
        if(rays.length<2)continue;const v=PhoneScene.locate({width:this.width,height:this.height,f:this.f},rays);if(v&&v.off<1.5&&v.angle>.02)this.own.set(id,v.X);
      }
    }
    /** A camera found after a longer loss, with few or loosely fitting corners, must also be right about another key
     *  frame: from a wrong place its corners are not where this camera expects them. */
    confirmed(c,from,n,all){
      if(this.lost<=15||n>=40&&n>=.6*all)return true;
      const e=eye(c),others=this.keys.filter(k=>k.camera&&k!==from).sort((a,b)=>gap(eye(a.camera),e)-gap(eye(b.camera),e));let tried=0;
      for(const k of others){
        const at=[],to=[];k.ids.forEach((id,i)=>{const w=this.where(id),p=w&&this.project(c,w);if(p&&p[0]>8&&p[1]>8&&p[0]<this.width-8&&p[1]<this.height-8){at.push(k.at[i]);to.push(p);}});if(at.length<30)continue;
        const there=this.flow(k.image,this.last,at,to.map(p=>p.slice())),back=this.flow(this.last,k.image,there.to,at);let good=0,right=0;
        at.forEach((p,i)=>{if(there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-p[0],back.to[i][1]-p[1])<.7){good++;if(Math.hypot(there.to[i][0]-to[i][0],there.to[i][1]-to[i][1])<2*this.slip)right++;}});
        if(right>=16&&right>=.4*good)return true;if(++tried===3)return false;
      }
      return false;
    }
    /** The key frame that looks most like the picture when both are small and soft, {k,to} with `to` taking its pixels
     *  to those of the picture, or null. Things with little print or with the same print all over are found again this way. */
    resembles(placed){
      const cv=this.cv,S=10,w=Math.round(this.width/S),h=Math.round(this.height/S),a=Math.round(.2*w),b=Math.round(.2*h),tiny=m=>{const o=new cv.Mat();cv.resize(m,o,new cv.Size(w,h),0,0,cv.INTER_AREA);cv.GaussianBlur(o,o,new cv.Size(5,5),1);return o;};
      const now=tiny(this.last),wide=new cv.Mat(),fit=new cv.Mat();let best=null;cv.copyMakeBorder(now,wide,2*b,2*b,2*a,2*a,cv.BORDER_REPLICATE);
      for(const k of placed){
        if(!k.small){const was=tiny(k.image);k.small=[0,-14,14,-28,28].map(turn=>{const M=cv.getRotationMatrix2D(new cv.Point((w-1)/2,(h-1)/2),turn,1),R=Array.from(M.data64F),r=new cv.Mat();cv.warpAffine(was,r,M,new cv.Size(w,h),cv.INTER_LINEAR,cv.BORDER_REPLICATE);const mid=r.roi(new cv.Rect(a,b,w-2*a,h-2*b)),image=PhoneGrip.copy(cv,mid);for(const o of [M,r,mid])o.delete();return {R,image};});was.delete();}
        for(const {R,image} of k.small){cv.matchTemplate(wide,image,fit,cv.TM_CCOEFF_NORMED);const m=cv.minMaxLoc(fit);if(!best||m.maxVal>best.sure)best={sure:m.maxVal,k,R,x:m.maxLoc.x-3*a,y:m.maxLoc.y-3*b};}
      }
      for(const o of [now,wide,fit])o.delete();if(!best||best.sure<.45)return null;const {R,x,y}=best;
      return {k:best.k,sure:best.sure,to:([p,q])=>{const u=(p+.5)/S-.5,v=(q+.5)/S-.5;return [(R[0]*u+R[1]*v+R[2]+x+.5)*S-.5,(R[3]*u+R[4]*v+R[5]+y+.5)*S-.5];}};
    }
    /** After a jerk or a blur corners land too far away to follow. Find roughly where a key frame's corners went in
     *  a small picture first, where a big jump is a small one, and then exactly. */
    reach(){
      const placed=this.keys.filter(k=>k.camera);if(!placed.length)return null;
      // The key frame that looks most like this picture as a whole, or else the newest ones in turn.
      const looks=this.tries%4===0||this.lost>12?this.resembles(placed):null,cv=this.cv,k=looks?.k||placed[placed.length-1-(this.tries/2|0)%Math.min(8,placed.length)],ids=[],from=[],X=[];
      k.ids.forEach((id,i)=>{const w=this.where(id);if(w){ids.push(id);from.push(k.at[i]);X.push(w);}});if(ids.length<LEAST)return null;
      const small=m=>{const o=new cv.Mat();cv.resize(m,o,new cv.Size(Math.round(this.width/4),Math.round(this.height/4)),0,0,cv.INTER_AREA);return o;},a=small(k.image),b=small(this.last);
      const p=cv.matFromArray(from.length,1,cv.CV_32FC2,from.flatMap(q=>[q[0]/4,q[1]/4])),q=looks?cv.matFromArray(from.length,1,cv.CV_32FC2,from.flatMap(q=>looks.to(q).map(v=>v/4))):new cv.Mat(),status=new cv.Mat(),err=new cv.Mat();
      cv.calcOpticalFlowPyrLK(a,b,p,q,status,err,new cv.Size(21,21),2,this.criteria,looks?cv.OPTFLOW_USE_INITIAL_FLOW:0,1e-4);
      let guess=from.map((_,i)=>[q.data32F[i*2]*4,q.data32F[i*2+1]*4]),c=null,good,there;for(const o of [a,b,p,q,status,err])o.delete();
      const fits=(slip=this.slip)=>good.filter(i=>this.error(c,X[i],there.to[i])<slip).length;
      for(let round=0;round<2;round++){
        there=this.flow(k.image,this.last,from,guess);const back=this.flow(this.last,k.image,there.to,from);
        good=ids.map((_,i)=>i).filter(i=>there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-from[i][0],back.to[i][1]-from[i][1])<.7);
        if(good.length<LEAST)return null;c=this.pose({X:good.map(i=>X[i]),p:good.map(i=>there.to[i])},c||k.camera,LEAST);if(!c)return null;
        // In a room that is only roughly measured so far corners fit loosely: then the whole picture has to look the same too.
        if(this.near(c,good.map(i=>X[i]))||fits()>=this.enough(good)||looks?.sure>.7&&fits(2*this.slip)>=Math.max(24,.65*good.length))break;
        // Too few agree. The camera they give says where the others should be: look for all of them once more from there.
        if(round)return null;guess=X.map(x=>this.project(c,x)||[-99,-99]);
      }
      if(!this.confirmed(c,k,fits(),good.length))return null;
      const had=new Set(this.live.map(l=>l.id));for(const i of good)if(!had.has(ids[i])&&this.error(c,X[i],there.to[i])<2*this.slip)this.live.push({id:ids[i],at:there.to[i]});return c;
    }
    /** Find the camera again from what key frames looked like. */
    recognise(){
      const marks=this.map.marks;if(!marks?.length)return null;
      const cv=this.cv,k=new cv.KeyPointVector(),d=new cv.Mat();this.orb.detectAndCompute(this.last,this.none,k,d);const now={spots:[],descriptors:d};for(let i=0;i<k.size();i++){const q=k.get(i).pt;now.spots.push([q.x,q.y]);}k.delete();
      try{
        // The key frames closest to the last known camera first, and the others in turn.
        const order=marks.slice().sort((a,b)=>this.guess?gap(eye(a.camera),eye(this.guess))-gap(eye(b.camera),eye(this.guess)):0),n=order.length,picks=new Set([order[0],order[1+this.tries%Math.max(1,n-1)],order[1+(this.tries*3+1)%Math.max(1,n-1)]]);
        for(const m of picks){
          if(!m)continue;const X=[],p=[];for(const [a,b] of this.pair({descriptors:m.descriptors,spots:m.X},now))if(a){X.push(a);p.push(b);}
          if(X.length<12)continue;const c=this.pose({X,p},null,Math.max(12,.4*X.length));if(!c||!this.confirmed(c,null,X.filter((w,i)=>this.error(c,w,p[i])<this.slip).length,X.length))continue;
          this.live=[];this.recall(c,m);return c;
        }
        return null;
      }finally{d.delete();}
    }
    /** Pick up known corners again that are in view but not being followed. */
    recall(camera,only=null){
      const busy=new Set(this.live.map(l=>l.id)),e=eye(camera),near=this.keys.filter(k=>k.camera).sort((a,b)=>gap(eye(a.camera),e)-gap(eye(b.camera),e)).slice(0,only?3:2);
      for(const k of near){
        const ids=[],from=[],to=[];
        k.ids.forEach((id,i)=>{const X=this.where(id);if(!X||busy.has(id))return;const at=this.project(camera,X);if(!at||at[0]<8||at[1]<8||at[0]>this.width-8||at[1]>this.height-8)return;if(this.live.some(l=>Math.abs(l.at[0]-at[0])<5&&Math.abs(l.at[1]-at[1])<5))return;ids.push(id);from.push(k.at[i]);to.push(at);});
        if(ids.length<4)continue;const there=this.flow(k.image,this.last,from,to),back=this.flow(this.last,k.image,there.to,from);
        ids.forEach((id,i)=>{const q=there.to[i];if(there.ok[i]&&back.ok[i]&&Math.hypot(back.to[i][0]-from[i][0],back.to[i][1]-from[i][1])<.7&&Math.hypot(q[0]-to[i][0],q[1]-to[i][1])<(only?14:7)){busy.add(id);this.live.push({id,at:q});}});
      }
    }
    mark(image){
      if(this.camera&&this.map)this.recall(this.camera);
      if(!this.map&&this.keys.length>=UNPLACED){const i=this.keys[0].n===this.hold?1:0;this.release(this.keys.splice(i,1)[0]);}
      const count=this.keys.length;this.frames={[this.n]:{}};this.key(this.n,image);const k=this.keys[count];
      k.ids=this.live.map(l=>l.id);k.at=this.live.map(l=>l.at);k.camera=this.camera;k.veil=this.veil||null;if(this.camera&&this.map)this.extend();
      // Older key frames are only needed for their pictures: keep those that see the scene from different places.
      const data={n:k.n,ids:k.ids,at:k.at,sharp:k.sharp,spots:k.spots,descriptors:new Uint8Array(k.descriptors.data),gray:new Uint8Array(this.gray),camera:this.camera};
      k.descriptors.delete();k.descriptors=new this.cv.Mat();k.spots=[];return data;
    }
    /** Take over a newer map. */
    use(map){
      const cv=this.cv,first=!this.map||this.map.serial!==map.serial;if(!map.quick)for(const m of this.map?.marks||[])m.descriptors.delete();
      const marks=map.quick?this.map.marks:map.marks.map(m=>{const d=new cv.Mat(m.descriptors.length/32,32,cv.CV_8UC1);d.data.set(m.descriptors);return {camera:m.camera,X:m.X,descriptors:d};});
      this.map={...map,marks};const at=new Map(map.cameras);
      this.keys=this.keys.filter((k,i)=>{k.was=k.camera;k.camera=at.get(k.n)||null;if(!k.camera&&i<this.keys.length-12){this.release(k);return false;}return true;});
      this.f=map.f;this.own.clear();
      // Key frames the mapper has not reached yet: where they are in the newer map.
      let near=null;for(const k of this.keys){
        if(!k.camera){const X=[],p=[];k.ids.forEach((id,i)=>{const w=this.where(id);if(w){X.push(w);p.push(k.at[i]);}});k.camera=this.pose({X,p},near||(first?null:k.was),LEAST);if(k.camera)this.extend(k);}
        near=k.camera||near;
      }
      if(map.slab)for(const k of this.keys.slice(-3))if(k.camera)this.extend(k);
      if(first)this.guess=near||map.cameras.at(-1)[1];if(first)this.camera=null;else if(near&&this.camera)this.camera=near;this.locate();
    }
    close(){this.tiny?.delete();for(const m of this.map?.marks||[])m.descriptors.delete();super.close();}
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
    /** Where the object has an edge between two flat sides, such as a screen above a keyboard or the front and the side of
     *  a box: which pixels are on the tapped side, and that side. Null when its marks show no such edge. */
    edge(marks,close){
      const off=(s,X)=>Math.abs(dot(s.n,X)-s.d),one=marks.length>=20&&flatShape(marks.map(q=>q[1]),marks.map(()=>1),close);if(!one)return null;
      const rest=marks.filter(q=>off(one,q[1])>close),two=rest.length>=10&&flatShape(rest.map(q=>q[1]),rest.map(()=>1),close);if(!two||Math.abs(dot(one.n,two.n))>.9)return null;
      if(marks.filter(q=>off(one,q[1])<close||off(two,q[1])<close).length<.67*marks.length)return null;       // a chair has more than two sides, or bent ones
      const a=this.numbers(one),b=this.numbers(two);if(!a||!b)return null;
      // Both sides are equally far away along the edge.
      const d=a.map((v,i)=>v-b[i]),side=(x,y)=>d[0]+d[1]*(x-this.x0)/this.half+d[2]*(y-this.y0)/this.half,here=Math.sign(d[0]),slope=Math.hypot(d[1],d[2]);if(Math.abs(d[0])<.12*slope)return null;
      const mine=marks.filter(q=>off(one,q[1])<close&&off(two,q[1])>close),other=marks.filter(q=>off(two,q[1])<close&&off(one,q[1])>close);if(mine.length<8||other.length<8)return null;
      const share=(l,s)=>l.filter(q=>Math.sign(side(...q[0]))===s).length/l.length,up=share(mine,1),down=share(other,1);if(!(up>.85&&down<.15||up<.15&&down>.85))return null;
      const k=here/slope;return {on:(x,y)=>side(x,y)*here>0,line:[d[1]*k/this.half,d[2]*k/this.half,(d[0]-(d[1]*this.x0+d[2]*this.y0)/this.half)*k],p:(up>.5)===(here>0)?a:b};
    }
    /** Look at a part of the object only. */
    only(on){const at=this.at.filter(p=>on(...p));if(at.length>.15*this.at.length){this.at=at;this.soft(4);}}
    /** `carry(camera)` gives a function from tapped pixel to pixel in that camera, or null where hidden. */
    score(carry){
      const {w,h,at,mine}=this,n=at.length,all=[];
      this.views.forEach((key,q)=>{
        const go=carry(key.camera),E=this.others[q];let m=0,a=0,b=0,aa=0,bb=0,ab=0;if(!go){all.push(0);return;}const M=go.M;
        // A flat side is tried hundreds of times, so its way from picture to picture is written out here.
        if(M){const [m0,m1,m2,m3,m4,m5,m6,m7,m8]=M,f=this.f;for(let i=0;i<n;i++){
          const X=(at[i][0]-w/2)/f,Y=(at[i][1]-h/2)/f,z=m6*X+m7*Y+m8;if(!(z>1e-4))continue;const x=f*(m0*X+m1*Y+m2)/z+w/2,y=f*(m3*X+m4*Y+m5)/z+h/2;if(!(x>2&&y>2&&x<w-3&&y<h-3))continue;
          const ix=x|0,iy=y|0,u=x-ix,v=y-iy,j=iy*w+ix,t=(E[j]*(1-u)+E[j+1]*u)*(1-v)+(E[j+w]*(1-u)+E[j+w+1]*u)*v,s=mine[i];m++;a+=s;b+=t;aa+=s*s;bb+=t*t;ab+=s*t;
        }}else for(let i=0;i<n;i++){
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
        const go=(x,y)=>{const u=(x-w/2)/f,v=(y-h/2)/f,z=m6*u+m7*v+m8;return z>1e-4?[f*(m0*u+m1*v+m2)/z+w/2,f*(m3*u+m4*v+m5)/z+h/2]:null;};go.M=M;return go;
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
        // Softened that much, every other spot shows the same.
        const all=this.at;if(soft===4&&all.length>400)this.at=all.filter((_,i)=>i%2===0);this.soft(soft);best=this.score(this.flat(p));
        for(let step=start;step>start/5;){let better=false;
          for(const way of [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[1,0,1],[1,0,-1]])for(const s of [step,-step]){const q=p.map((v,i)=>v+s*p[0]*way[i]);if(!this.fine(q))continue;const v=this.score(this.flat(q));if(v>best+1e-4){best=v;p=q;better=true;}}
          if(!better)step/=2;}
        this.at=all;
      }
      this.soft(4);return {p,score:this.score(this.flat(p)),fine:best};
    }
  }

  /** Runs on key frames, away from the picture. */
  class Mapper extends Scene {
    constructor(cv,size){super(cv,size);this.started=false;this.serial=0;this.belief=.2;        // phones differ: lenses from .55 to 1.6 of the long side were seen in clips
      this.views=[];this.asked=new Set();this.object=null;this.shape=null;}
    add({n,ids,at,sharp,spots,descriptors,gray,camera}){
      const cv=this.cv,k=this.keys.length,image=even(cv,gray,this.width,this.height),d=new cv.Mat(descriptors.length/32,32,cv.CV_8UC1);d.data.set(descriptors);
      this.keys.push({n,image,gray,count:ids.length,sharp,spots,descriptors:d,camera:null,guess:camera,tap:null,marks:null});
      ids.forEach((id,i)=>{while(this.tracks.length<=id)this.tracks.push({seen:new Map(),X:null});this.tracks[id].seen.set(k,at[i]);});
    }
    /** Only place the newest key frames and what they show, which takes a moment. The follower waits for nothing more:
     *  on a quick walk most of what it follows is new by the time the whole map is worked over. */
    quick(){
      if(!this.started||!this.known)return null;this.leave();let grown=false;for(let next;(next=this.next());){next.camera=next.found;this.triangulate();grown=true;}if(!grown)return null;this.fresh=true;
      const X=new Map();this.tracks.forEach((t,i)=>{if(t.X)X.set(i,t.X);});return {quick:true,f:this.f,slip:this.slip,slab:this.apart?this.slab:null,serial:this.serial,X,cameras:this.keys.filter(k=>k.camera).map(k=>[k.n,k.camera])};
    }
    /** Bring the map up to date. Returns what the follower needs, or null while there is none. */
    update(){
      if(!this.started){
        while(this.keys.length>UNPLACED)this.drop(this.keys[0].tapped?1:0);
        if(this.keys.length<3)return null;
        const start=this.begin();if(!start)return null;this.leave();
        this.triangulate();this.grow();if(this.placed().length<Math.min(3,this.keys.length)){this.keys.forEach(k=>{k.camera=null;});for(const t of this.tracks)t.X=null;return null;}
        this.started=true;
      }else{
        this.leave();const grown=this.placed().length-(this.fresh?1:0);this.fresh=false;for(let next;(next=this.next()||this.refind());){next.camera=next.found;this.triangulate();}
        // The place of a newly tapped object comes first.
        if(this.placed().length>grown&&!(this.object&&!this.shape)){this.adjust(4);this.prune();this.triangulate();if(this.keys.length%4===0){this.revisit(5);this.adjust(4);this.prune();}}
      }
      this.again();this.restart();this.trim();if(!this.started)return null;if(this.known&&!(this.object&&!this.shape))this.landmarks();this.known=true;return this.report();
    }
    /** A key frame that shares no followed corners with the map, after a jump or a blur: place it by what it looks like. */
    refind(){
      const marked=this.keys.filter(k=>k.camera&&k.marks);let left=6;
      for(let i=this.keys.length-1;i>=0&&left;i--){
        const key=this.keys[i];if(key.camera||key.tried===marked.length)continue;key.tried=marked.length;left--;
        const near=marked.slice().sort((a,b)=>Math.abs(a.n-key.n)-Math.abs(b.n-key.n)).slice(0,4),X=[],p=[];
        for(const m of near)for(const [q,,r] of this.match(m,key))if(m.marks[q]){X.push(m.marks[q]);p.push(r);}
        const c=X.length>=12&&this.pose({X,p},null,10);if(c){key.found=c;return key;}
      }
      return null;
    }
    /** A first pair of key frames that gives a clear picture of the room. On a plain, shiny object most corners are
     *  highlights, its own edge and its shadow. They move as if it turned with the camera and can outvote the room,
     *  so a beginning must also explain what lies around the object, and else that gets a try alone. */
    begin(){
      const first=this.first=this.opening(this.tracks);if(!this.object)return first;
      const own=this.own();if(!own.size)return first;const around=this.tracks.filter(t=>!own.has(t));if(first&&first.share>.75)return first;
      const cameras=this.keys.map(k=>k.camera),got=(this.slip=FAINT,this.table(around));this.apart=!!got;if(got)return this.first=got;
      this.slip=REACH;if(first&&this.explains(around,cameras)){this.keys.forEach((k,i)=>{k.camera=cameras[i];});return first;}
      this.keys.forEach(k=>{k.camera=null;});return this.first=null;
    }
    /** Whether the cameras fit these corners too. */
    explains(tracks,cameras){
      let all=0,good=0;for(const t of tracks){const rays=[...t.seen].filter(([k])=>cameras[k]).map(([k,p])=>[cameras[k],p]);if(rays.length<3)continue;all++;const v=PhoneScene.locate({width:this.width,height:this.height,f:this.f},rays);if(v&&v.off<2)good++;}
      return all<30||good>.5*all;
    }
    /** The corners that lie on or right beside the object in a key frame it was outlined in. */
    own(){
      const own=new Set();
      for(const v of this.views){
        const k=this.keys.findIndex(q=>q.n===v.n);if(k<0||!v.mask)continue;const s=v.wide/this.width,tall=v.mask.length/v.wide,r=.02*this.long;
        for(const t of this.tracks){const p=t.seen.get(k);if(!p||own.has(t))continue;
          for(const [a,b] of [[0,0],[r,0],[-r,0],[0,r],[0,-r]]){const x=Math.round((p[0]+a)*s),y=Math.round((p[1]+b)*s);if(x>=0&&y>=0&&x<v.wide&&y<tall&&v.mask[y*v.wide+x]>0){own.add(t);break;}}}
      }
      return own;
    }
    /** Around a thing on a bare table or floor there is little but that one flat surface, and faint marks on it are only
     *  followed to a few pixels. Two pictures of a flat surface have two explanations, but the person looks down at
     *  this one, which leaves the right one. From key frame to key frame it gives every camera. */
    table(tracks){
      const cv=this.cv,slack=.0065*this.long,pairs=[],rays=l=>l.map(p=>this.ray(p));
      for(let j=this.keys.length-1;j>0&&pairs.length<6;j--){
        const both=tracks.filter(t=>t.seen.has(j-1)&&t.seen.has(j));if(both.length<40)break;const a=both.map(t=>t.seen.get(j-1)),b=both.map(t=>t.seen.get(j));
        const A=cv.matFromArray(a.length,1,cv.CV_32FC2,a.flat()),B=cv.matFromArray(b.length,1,cv.CV_32FC2,b.flat()),m=new cv.Mat(),H=cv.findHomography(A,B,cv.RANSAC,slack,m,1500,.999),on=both.filter((_,i)=>H.rows===3&&m.data[i]>0);for(const o of [A,B,m,H])o.delete();
        if(on.length<25||on.length<.28*both.length)break;pairs.unshift({i:j-1,j,on,share:on.length/both.length,a:rays(on.map(t=>t.seen.get(j-1))),b:rays(on.map(t=>t.seen.get(j)))});
      }
      if(pairs.length<2)return null;
      // The pair with the longest step shows best how the surface lies. The others only have to fit it.
      let best=-1,far=.05;pairs.forEach((q,i)=>{q.way=overTable(q.a,q.b,this.f);const l=q.way?Math.hypot(...q.way.t):0;if(l>far){far=l;best=i;}});if(best<0)return null;
      const spin=(R,v)=>[0,1,2].map(i=>R[i*3]*v[0]+R[i*3+1]*v[1]+R[i*3+2]*v[2]),at=new Map([[pairs[best].i,{c:[1,0,0,0,1,0,0,0,1,0,0,0],n:pairs[best].way.n,d:1}]]);
      const go=(from,to,a,b,way)=>{const s=at.get(from),q=way||overTable(a,b,this.f,s.n);if(!q)return false;const c=[...Surface.multiply(q.R,s.c),...spin(q.R,s.c.slice(9)).map((v,i)=>v+q.t[i]*s.d)],n=spin(q.R,s.n),d=s.d+dot(n,q.t)*s.d;if(!(d>.2&&d<5))return false;at.set(to,{c,n,d});return true;};
      for(let i=best;i<pairs.length&&go(pairs[i].i,pairs[i].j,pairs[i].a,pairs[i].b,i===best?pairs[i].way:null);i++);
      for(let i=best-1;i>=0&&go(pairs[i].j,pairs[i].i,pairs[i].b,pairs[i].a,null);i--);
      const ends=[Math.min(...at.keys()),Math.max(...at.keys())],n=pairs[best].way.n;if(at.size<3||ends[1]!==this.keys.length-1)return null;
      const side=ends.map(k=>unit(eye(at.get(k).c).map((v,i)=>v-n[i]))),turn=Math.acos(Math.min(1,dot(...side)));if(turn<.06)return null;
      for(const t of this.tracks)t.X=null;this.keys.forEach((k,i)=>{k.camera=at.get(i)?.c||null;});this.slab={n,d:1};this.lay(new Set(pairs.flatMap(q=>q.on)));
      return {share:median(pairs.map(q=>q.share)),open:turn,score:1};
    }
    /** Corners around the object lie on the surface it stands on, unless other key frames say no. */
    lay(tracks){
      for(const t of tracks){if(t.X)continue;const seen=[...t.seen].filter(([k])=>this.keys[k].camera);if(!seen.length)continue;const X=onto(this.slab,this,this.keys[seen[0][0]].camera,seen[0][1]);if(X&&seen.every(([k,p])=>this.error(this.keys[k].camera,X,p)<1.5*this.slip))t.X=X;}
    }
    triangulate(slack=0){
      if(this.apart&&this.slab)this.lay(this.tracks);super.triangulate(slack);if(!this.apart||!this.slab)return;
      const X=this.tracks.filter(t=>t.X).map(t=>t.X),e=this.keys.find(k=>k.camera);if(X.length>=30&&e){const s=flatShape(X,X.map(()=>1),.02*median(X.map(p=>gap(p,eye(e.camera)))));if(s&&s.share>.4)this.slab={n:s.n,d:s.d};}
    }
    /** Once the room was found without the object, its corners stay out of the map. */
    leave(){if(this.apart)for(const t of this.own()){t.seen.clear();t.X=null;}}
    opening(tracks){
      // A few corners from all over the picture settle the first cameras, the rest follow from those.
      const last=this.keys.length-1,cells=new Map(),few=[];
      for(const t of tracks)if(t.seen.size>2&&t.seen.has(last)){const p=t.seen.get(last),c=Math.floor(p[0]*6/this.width)*20+Math.floor(p[1]*8/this.height);(cells.get(c)||cells.set(c,[]).get(c)).push(t);}
      for(let i=0;few.length<FEW;i++){let any=false;for(const list of cells.values())if(i<list.length&&few.length<FEW){few.push(list[i]);any=true;}if(!any)break;}
      return few.length>=60?this.from(few,3,s=>s.share>.55&&s.open>.02):null;
    }
    /** Find first cameras from these corners alone. `good` says when to stop looking. */
    from(few,tries,good){
      const whole=this.tracks,f=this.f;let found=null;this.tracks=few.map(t=>({seen:new Map(t.seen),X:null}));
      try{const all=this.starts(tries,good);found=good?all.find(good)||null:all[0]||null;}finally{this.tracks=whole;this.f=f;}
      for(const t of whole)t.X=null;this.keys.forEach((k,i)=>{k.camera=found?found.cameras[i]:null;});return found;
    }
    /** The first cameras come from very little movement. Once more has been seen, check whether another
     *  beginning explains the room better, and take it over if so. */
    again(){
      if(this.checked||this.apart||this.placed().length<8||this.object&&!this.shape)return;this.checked=true;if(this.first.open>.08)return;
      const was={f:this.f,cameras:this.keys.map(k=>k.camera),tracks:this.tracks.map(t=>({seen:new Map(t.seen),X:t.X})),placed:this.placed().length};
      const few=this.tracks.filter(t=>t.seen.size>2).sort((a,b)=>b.seen.size-a.seen.size).slice(0,1.5*FEW),best=this.from(few,2,null);
      if(best&&best.score>1.3*this.first.score){this.triangulate();this.grow();if(this.placed().length>=.8*was.placed){this.first=best;this.flat=null;this.shape=null;this.serial++;return;}}
      this.f=was.f;this.keys.forEach((k,i)=>{k.camera=was.cameras[i];});this.tracks.forEach((t,i)=>Object.assign(t,was.tracks[i]));
    }
    /** New key frames share plenty of corners with the map and still fit nowhere: the map itself is wrong. Begin again. */
    restart(){
      const late=this.keys.slice(-3);if(this.keys.length<6||late.some(k=>k.camera))return;
      // Looking elsewhere is no reason, but losing the way with the object in view is.
      const lost=this.keys.slice(-6),here=lost.every(k=>!k.camera)&&this.views.some(v=>v.n>=lost[0].n);
      if(here||late.every((k,i)=>this.seen(this.keys.length-3+i).X.length>=40))this.over();
    }
    over(){
      this.started=this.checked=this.apart=false;this.slip=REACH;this.shape=null;this.flat=null;this.serial++;this.f=Surface.FOCAL*this.long;for(const t of this.tracks)t.X=null;for(const k of this.keys){k.camera=null;k.marks=null;k.found2=null;k.tried=null;}
    }
    /** How strong the edges are in a key frame, softened by s pixels. */
    edges(key,s){
      const had=key.edges||={};if(had[s])return had[s];const cv=this.cv,g=new cv.Mat(),x=new cv.Mat(),y=new cv.Mat(),m=new cv.Mat();
      const raw=new cv.Mat(this.height,this.width,cv.CV_8UC1);raw.data.set(key.gray);raw.convertTo(g,cv.CV_32F);raw.delete();cv.GaussianBlur(g,g,new cv.Size(0,0),s);cv.Sobel(g,x,cv.CV_32F,1,0);cv.Sobel(g,y,cv.CV_32F,0,1);cv.magnitude(x,y,m);
      const out=new Float32Array(m.data32F),most=96/s;for(let i=0;i<out.length;i++)if(out[i]>most)out[i]=most;for(const o of [g,x,y,m])o.delete();return had[s]=out;
    }
    /** Drop key frames that show nothing the others do not. */
    trim(){
      while(this.keys.length>KEYS){
        let worst=-1,least=Infinity;const eyes=this.keys.map(k=>k.camera&&eye(k.camera));
        for(let i=1;i<this.keys.length-3;i++){if(this.keys[i].tapped)continue;if(!eyes[i]){worst=i;break;}let d=Infinity;for(let j=0;j<this.keys.length;j++)if(j!==i&&eyes[j])d=Math.min(d,gap(eyes[i],eyes[j]));if(d<least){least=d;worst=i;}}
        if(worst<0)return;this.drop(worst);
      }
    }
    drop(i){
      const k=this.keys.splice(i,1)[0];this.release(k);
      for(const t of this.tracks)if(t.seen.size){t.seen=new Map([...t.seen].filter(([j])=>j!==i).map(([j,p])=>[j>i?j-1:j,p]));if(!t.seen.size)t.X=null;}
    }
    /** Give distinctive spots their place too, so the follower can recognise the room after looking away. */
    landmarks(){
      const placed=this.keys.map((k,i)=>i).filter(i=>this.keys[i].camera);let left=3;
      for(let a=0;a+1<placed.length;a++){
        const i=placed[a],k=this.keys[i];if(k.marks)continue;if(!left--)return;const other=this.keys[placed[a+1]];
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
      this.fit();return {f:this.f,slip:this.slip,slab:this.apart?this.slab:null,serial:this.serial,X,marks,cameras:this.keys.filter(k=>k.camera).map(k=>[k.n,k.camera]),shape:this.shape,ask:this.ask()};
    }

    // ------------------------------------------------------------ the tapped object
    /** `outline` is phone-tracker.js's description of `mask`, both from key frame n. */
    tapped({n,mask,wide,outline}){
      this.object={n,mask,wide,outline};this.flat=null;this.views=[{n,mask,wide}];this.asked=new Set([n]);this.shape=null;const k=this.keys.find(k=>k.n===n);if(k)k.tapped=true;
    }
    /** A new tap is coming: keep the room, not the object. */
    forget(){this.object=null;this.flat=null;this.views=[];this.shape=null;for(const k of this.keys){k.tapped=false;k.tap=null;}}
    /** Another outline of the same object. */
    outlined({n,mask,wide}){if(mask&&!this.views.some(v=>v.n===n)){this.views.push({n,mask,wide});this.asked.add(n);}}
    /** Where the print carried the tapped spot in key frame n. */
    spot({n,tap}){const k=this.keys.find(k=>k.n===n);if(k)k.tap=tap;}
    cam(n){return this.keys.find(k=>k.n===n)?.camera||null;}
    get size(){return {width:this.width,height:this.height,f:this.f};}
    /** The next key frame worth outlining, chosen to see the object from as many sides as possible. */
    ask(){
      const s=this.shape;if(!s||!this.object||this.views.filter(v=>this.cam(v.n)).length>=VIEWS+4)return null;const w=this.width,h=this.height;let best=null;
      const way=c=>unit(eye(c).map((v,i)=>v-s.middle[i])),had=this.views.map(v=>this.cam(v.n)).filter(Boolean).map(way);
      for(const k of this.keys){
        if(!k.camera||this.asked.has(k.n))continue;const p=spot(this.size,k.camera,s.middle);if(!p||p[0]<.12*w||p[0]>.88*w||p[1]<.1*h||p[1]>.9*h)continue;
        const d=way(k.camera),turn=Math.min(...had.map(v=>Math.acos(Math.min(1,dot(v,d)))));if(turn>.09&&(!best||turn<best.turn))best={n:k.n,point:{x:p[0]/w,y:p[1]/h},turn};
      }
      if(best)this.asked.add(best.n);return best;
    }
    fit(){
      const o=this.object,c0=o&&this.cam(o.n),seen0=this.views.filter(v=>this.cam(v.n)).length,placed=this.placed().length;if(!c0)return;
      if(this.shape&&this.fitted.seen===seen0&&placed>=this.fitted.placed&&placed<this.fitted.placed+3)return;this.fitted={seen:seen0,placed};
      const {outline,mask,wide}=o,size=this.size,w=this.width,h=this.height,[px,py]=outline.point,b=outline.box,e=eye(c0),far=X=>gap(X,e),v=beam(size,c0,[px,py]);
      const key=this.keys.findIndex(k=>k.n===o.n),all=[],inside=[],k=wide/w,tall=mask.length/wide;
      for(const t of this.tracks)if(t.X){const p=spot(size,c0,t.X);if(!p||p[0]<0||p[1]<0||p[0]>=w||p[1]>=h)continue;all.push([p,t.X]);const i=Math.round(p[1]*k),j=Math.round(p[0]*k);if(i<tall&&j<wide&&mask[i*wide+j]>0&&t.seen.has(key))inside.push([p,t.X]);}
      const {depth:guess,near,sharp}=distance(all,inside,outline,far),spotted=this.spotted(o,c0),known=!!spotted||sharp,depth=spotted?far(spotted):guess;if(!depth)return;
      const views=this.spread(this.views.map(q=>({...q,camera:this.cam(q.n)})).filter(q=>q.camera),v.map((q,i)=>e[i]+q*depth));
      const look=new Look(this,o,c0,depth),seen=look.views.length;
      // Flat: planes through the measured points, and boards that face the camera, compared with the other pictures.
      const edge=seen?look.edge(inside,.012*depth):null;let same=inside;if(edge){look.only(edge.on);same=inside.filter(q=>edge.on(...q[0]));}
      const reach=.3*Math.min(b[2]-b[0],b[3]-b[1]),weigh=q=>Math.exp(-((q[0][0]-px)**2+(q[0][1]-py)**2)/(2*reach*reach))+1e-3,tries=[];let left=same,share=null;if(edge&&look.fine(edge.p))tries.push(edge.p);
      if(this.flat){const p=look.numbers(this.flat);if(look.fine(p))tries.push(p);}
      for(let i=0;i<4&&left.length>=8;i++){
        const s=flatShape(left.map(q=>q[1]),left.map(weigh),.012*depth);if(!s)break;if(i===0)share=s.share;const p=look.numbers(s);if(look.fine(p))tries.push(p);
        left=left.filter(q=>Math.abs(dot(s.n,q[1])-s.d)>.012*depth);
      }
      const hit=p=>{const q=look.plane(p),t=(q.d-dot(q.n,e))/dot(q.n,v);return v.map((a,i)=>e[i]+a*t);};
      const tilt=1/f0(c0,v,depth);for(const k of [.8,.9,1,1.12,1.25])tries.push([tilt/k,0,0]);
      // A round seat, or a plate, is as level as the floor or the table it stands on.
      const floor=outline.disc&&all.length>=40?flatShape(all.map(q=>q[1]),all.map(()=>1),.015*depth):null;
      if(floor?.share>.25){const level=[.8,.9,1,1.12,1.25].map(k=>look.numbers({n:floor.n,d:dot(floor.n,v.map((q,i)=>e[i]+q*depth*k))})).filter(p=>look.fine(p));if(level.length)tries.splice(0,tries.length,...level);}
      // Wherever the tapped spot is, it lies inside every outline of the object. Along the line of sight that leaves a
      // stretch, and the side that was tapped is where it begins.
      const inOutlines=X=>{let all=0,on=0;for(const q of views){const p=spot(size,q.camera,X);if(!p||p[0]<4||p[1]<4||p[0]>w-5||p[1]>h-5)continue;all++;const s=q.wide/w,t=q.mask.length/q.wide,r=2;let hit=false;for(const [x,y] of [[0,0],[r,0],[-r,0],[0,r],[0,-r]]){const i=Math.round((p[1]+y)*s),j=Math.round((p[0]+x)*s);if(i>=0&&j>=0&&i<t&&j<q.wide&&q.mask[i*q.wide+j]>0)hit=true;}if(hit)on++;}return all?on/all:1;};
      const line=Array.from({length:61},(_,i)=>depth*Math.exp((i-30)*.025)).map(z=>({z,on:inOutlines(v.map((q,i)=>e[i]+q*z))})),most=Math.max(...line.map(q=>q.on)),kept=line.filter(q=>q.on===most);
      if(views.length>2&&most>.6&&inOutlines(v.map((q,i)=>e[i]+q*depth))<most){const at=kept[0].z,mid=(kept[0].z+kept.at(-1).z)/2;for(const z of [at*1.01,(at+mid)/2])tries.push([1/f0(c0,v,z),0,0]);}
      // The print has already shown how far away the tapped spot is. A reflection moves like print too, but then
      // the edges around it say something else.
      let flat=null,trust=!!spotted;const apart=X=>X?(trust?2*Math.max(0,Math.abs(far(X)/depth-1)-.02):0)+(views.length>2?1.2*Math.max(0,most-inOutlines(X)):0):0;
      if(seen){
        const s=tries.map(p=>({p,score:look.score(look.flat(p))})),best=()=>s.map(q=>({...q,score:q.score-apart(hit(q.p))})).sort((x,y)=>y.score-x.score).slice(0,2).map(q=>look.settle(q.p)).map(q=>({...q,score:q.score-apart(hit(q.p))})).sort((x,y)=>y.score-x.score)[0];
        flat=best();
        if(trust&&flat.score<.55){trust=false;const free=best();if(free.score>.55&&free.score>flat.score+.2)flat=free;else trust=true;}
      }else flat={p:tries[0],score:0};
      const plane=look.plane(flat.p);
      // Round: the outlines from all sides.
      let round=null;
      for(const q of views)if(q.boxy===undefined)Object.assign(q,this.views.find(o=>o.n===q.n).form||={...form(this.cv,q.mask,q.wide),like:roundness(this.cv,q.mask,q.wide,w)?.sure??null});
      // A cup seen from above, or by its handle, may look round only from the other sides. A bowl does from all, but has no
      // straight part, and its print then says more than its outlines.
      const like=views.map(q=>q.like).filter(q=>q!==null),often=like.length>2&&!outline.bowl&&(outline.stands||outline.open)?median(like):0,sure=Math.max(outline.sure??.5,often>.8?often:0),boxy=median(views.map(q=>q.boxy)),even=median(views.map(q=>q.even)),up=this.standing(all,o,c0,near||depth,outline);
      if(views[0].boxy>.03&&boxy>.06&&views.length>=2&&!outline.disc){
        const full={...outline,point:[px,py]},body=sure>ROUND&&!!outline.cup&&!outline.open;round=roundShape(size,views,full,(known?[.85,1,1.15]:[.65,.8,1,1.2,1.5]).map(q=>q*depth),up,body);
        if(known&&near&&(!round||round.off>1.5)){const again=roundShape(size,views,full,[.65,.8,1,1.2,1.5].map(q=>q*near),up,body);if(again&&(!round||again.off<round.off))round=again;}
        // How far the outlines disagree, as a share of the radius.
        if(round){round.rough=round.off*see(c0,round.P)[2]/this.f/round.r;if(round.used<Math.min(4,views.length)||round.rough>.06)round=null;}
        // Its axis can come out anywhere, most of all when it was seen from nearly one side only: it must agree with what the
        // tapped picture shows.
        if(round&&sure>ROUND&&outline.stands){const q=outline.stands,d=[0,1,2].map(i=>c0[i*3]*round.d[0]+c0[i*3+1]*round.d[1]+c0[i*3+2]*round.d[2]);if(Math.abs(dot(q,d))<Math.cos(round.turn<.5?.55:.8))round=null;}
        if(round&&sure>ROUND&&!outline.open)round=this.trimmed(round,outline,c0,mask,wide);
      }
      // One poor fit must not turn a measured round thing flat.
      if(!round&&sure>ROUND&&this.shape?.kind==='round'&&!this.shape.rough){this.shape.views=views.length;return;}
      const c=[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]].map(([x,y])=>[.85*x+.15*(b[0]+b[2])/2,.85*y+.15*(b[1]+b[3])/2]);
      let roundly=0;
      if(round&&seen){const s={kind:'round',data:round,axis:outline.axis};roundly=look.score(camera=>{const at=place(size,s,c0,camera);if(!at?.state)return null;const g=Surface.fromSpec(at.surface),lift=g.lifter(at.start);return (x,y)=>{const uv=lift(x,y),p=uv&&g.project(uv,at.state);return p&&p[2]>.1?p:null;};})-apart(front(round,e,v));}
      // All outlines the same left and right, and all explained by one body that was seen from enough sides: that is round, even
      // when a flat board fits the print better, as it does on clear glass. One that stands beside its own outlines is not.
      // A rim says more than either: a handle spoils the outlines, and shine spoils the print.
      const was=this.shape?.views>2?this.shape.kind:null,held=was==='round'?outline.round&&round&&round.rough<.03?-.35:-.12:was?.12:0,lead=roundly-flat.score,cup=!!outline.cup&&sure>ROUND,none=!round&&!cup&&(views.length>3&&flat.score>.8||views.length>4&&flat.score>.72),clear=round&&outline.round&&round.rough<.014&&flat.score<.65&&even>=.82&&boxy>.07&&round.turn>.015,plain=clear||round&&(round.rough<.023&&even>=.875&&round.turn>.34||round.rough<.0135&&even>=.86&&round.turn>.28&&round.used>2||outline.round&&round.rough<.0135&&even>=.83&&round.turn>.8&&round.used>4||round.rough<.022&&even>=.82&&round.turn>.6&&round.used>5&&flat.score<.7)&&boxy>.07&&flat.score<=.8,never=round&&!cup&&(roundly<-.3&&even<.885&&views.length>2||flat.score>.9&&roundly<flat.score-.5&&even<.925),soon=round&&round.turn<.1&&flat.score>.8&&lead<-.25,level=round&&round.rough<.023&&even>=.94&&boxy>.085,alike=level&&round.turn>.4,odd=!alike&&(outline.uneven||=!!never),least=clear?-2:!round||never||soon?9:odd?.05:plain||alike?-2:even>.925&&round.rough<(was==='round'?.06:.045)?-.5:even<.8?.05:round.rough<.03&&round.turn>.35?(round.rough>.024&&even<.93?-.25:-.35):outline.round?-.1:.05,pick=round&&seen&&round.turn>(clear?.015:sure>ROUND?.02:.04)&&lead>least+held-(sure>ROUND&&!soon&&!odd?.4+sure:0)?'round':'flat';      // to change its mind it needs a better reason
      const middle=pick==='round'?round.P:v.map((q,i)=>e[i]+q*(plane.d-dot(plane.n,e))/dot(plane.n,v));this.flat=plane;
      // So well explained by its outlines from many sides, what shows through a clear glass says nothing against it.
      const firm=pick==='round'&&round.rough<(cup?.03:.012)&&round.turn>.4&&round.used>3&&even>=.9;
      this.shape={firm,edge:pick==='flat'&&edge?.line||null,home:o.n,kind:pick,data:pick==='round'?round:plane,board:plane,alike:!!level,corners:c,axis:outline.axis,camera:c0,middle,sure:!!spotted&&!trust&&flat.score>.6,unlike:!!never||none,rough:!firm&&(!seen||Math.max(roundly,flat.score)<(was&&!this.shape.rough&&this.shape.kind===pick?.28:.4)||pick==='flat'&&sure>ROUND&&!never&&!none&&(views.length<5||flat.score<.75||cup)),views:views.length,
        notes:{known,inside:inside.length,share,seen,turn:look.turn,flat:flat.score,fine:flat.fine,round:round&&[round.rough,round.used,round.turn,round.k,roundly],boxy,even,up:!!up,spotted:trust,isround:!!outline.round,quad:!!outline.quad}};
    }
    /** Handles and shadows in the outlines make a round thing come out a little too wide. It has to fit inside the
     *  tapped outline, so it may shrink and shift sideways a little. Null when it has no straight part even then. */
    trimmed(round,outline,c0,mask,wide){
      const front=beam(this.size,c0,outline.point),side=unit(Surface.cross(round.d,front));
      for(const less of [0,.05,.1,.15])for(const by of [0,.05,-.05,.1,-.1]){
        const data={...round,r:round.r*(1-less),P:round.P.map((v,i)=>v+side[i]*by*round.r)},at=place(this.size,{kind:'round',data,axis:outline.axis},c0,c0);
        if(at?.state&&Surface.bandOf(Surface.fromSpec(at.surface),mask,wide))return data;
      }
      return null;
    }
    /** The tapped outline and those seen from the most different sides. */
    spread(views,X){
      if(views.length<=VIEWS+1)return views;const way=views.map(q=>unit(eye(q.camera).map((v,i)=>v-X[i]))),had=[0];
      while(had.length<=VIEWS){let best=-1,most=-1;views.forEach((q,i)=>{if(had.includes(i))return;const t=Math.min(...had.map(j=>1-dot(way[i],way[j])));if(t>most){most=t;best=i;}});had.push(best);}
      return had.map(i=>views[i]);
    }
    /** Where the tapped spot is in the room, from where the print carried it, or null. */
    spotted(o,c0){
      const at=[[c0,o.outline.point]];for(const k of this.keys)if(k.tap&&k.camera&&k.n!==o.n)at.push([k.camera,k.tap]);if(at.length<3)return null;
      const v=PhoneScene.locate(this.size,at);return v&&v.off<2&&v.angle>.06?v.X:null;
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
  /** Where a flat surface is seen at a spot in the picture. */
  function onto({n,d},size,camera,p){const e=eye(camera),v=beam(size,camera,p),z=(d-dot(n,e))/dot(n,v);return z>1e-3?e.map((x,i)=>x+v[i]*z):null;}
  /** How the camera moved between two pictures of one flat surface that it looks down at: turn R, step t as a share of the
   *  distance to it, and its direction n, all from rays `a` and `b`. Null when no such movement explains them. */
  function overTable(a,b,f,known=null){
    const run=(R,t,n,out)=>{let sum=0;for(let i=0;i<a.length;i++){const p=a[i],k=dot(n,p),x=R[0]*p[0]+R[1]*p[1]+R[2]+t[0]*k,y=R[3]*p[0]+R[4]*p[1]+R[5]+t[1]*k,z=R[6]*p[0]+R[7]*p[1]+R[8]+t[2]*k;
      const u=f*(x/z-b[i][0]),v=f*(y/z-b[i][1]),e=u*u+v*v,w=1/(1+e/6);if(out){out[i*2]=u*Math.sqrt(w);out[i*2+1]=v*Math.sqrt(w);}sum+=e*w;}return sum/a.length;};
    let best=null;
    for(const start of known?[known]:[[0,.9,.44],[0,.6,.8],[0,.3,.95]]){
      let R=[1,0,0,0,1,0,0,0,1],t=[0,0,0],n=unit(start),now=run(R,t,n),lambda=1e-3;const N=a.length*2,r0=new Float64Array(N),r1=new Float64Array(N);
      const move=(d,side,up)=>[Surface.multiply(Surface.rotation(d.slice(0,3)),R),t.map((v,i)=>v+d[3+i]),unit(n.map((v,i)=>v+side[i]*d[6]+up[i]*d[7]))];
      for(let round=0;round<30;round++){
        run(R,t,n,r0);const side=unit(Surface.cross(n,[1,0,0])),up=Surface.cross(n,side),J=[];
        const free=known?6:8;for(let k=0;k<free;k++){const d=new Array(8).fill(0);d[k]=1e-5;run(...move(d,side,up),r1);J.push(Float64Array.from(r1,(v,i)=>(v-r0[i])/1e-5));}
        let better=false;
        for(let k=0;k<5&&!better;k++){
          const M=J.map((u,i)=>[...J.map((v,j)=>{let s=0;for(let q=0;q<N;q++)s+=u[q]*v[q];return i===j?s*(1+lambda)+1e-6:s;}),-u.reduce((s,v,q)=>s+v*r0[q],0)]),d=Surface.solve(M);
          if(d&&d.every(Number.isFinite)){while(d.length<8)d.push(0);const q=move(d,side,up),c=run(...q);if(c<now){better=now-c>1e-4*now;[R,t,n]=q;now=c;lambda=Math.max(1e-7,lambda/6);if(!better)break;}else lambda*=8;}else lambda*=8;
        }
        if(!better)break;
      }
      if(known){best={R,t,n,now};break;}
      if(n[2]<0){n=n.map(v=>-v);t=t.map(v=>-v);}
      if(n[1]>.15&&n[2]>.1&&Math.abs(n[0])<.45&&(!best||now<best.now-.05))best={R,t,n,now};
    }
    return best&&best.now<6?best:null;
  }
  /** boxy: smallest error, as a share of the size, when the outline gets six corners. Small for boxes, larger for round things.
   *  even: how well the outline matches its own mirror image. Bottles and cups do from every side, shoes and cameras do not. */
  function form(cv,mask,wide){
    const m=new cv.Mat(mask.length/wide,wide,cv.CV_8UC1),list=new cv.MatVector(),tree=new cv.Mat();m.data.set(mask);cv.findContours(m,list,tree,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE);
    let best=null,most=0;for(let i=0;i<list.size();i++){const c=list.get(i),a=cv.contourArea(c);if(a>most){best?.delete();best=c;most=a;}else c.delete();}
    let high=0;if(best){const hull=new cv.Mat(),poly=new cv.Mat();cv.convexHull(best,hull);const size=Math.sqrt(Math.max(1,cv.contourArea(hull)));let low=0;high=.4;for(let i=0;i<12;i++){const e=(low+high)/2;cv.approxPolyDP(hull,poly,e*size,true);if(poly.rows<=6)high=e;else low=e;}for(const q of [hull,poly,best])q.delete();}
    for(const q of [m,list,tree])q.delete();return {boxy:high,even:mirrored(mask,wide)};
  }
  /** How nearly an outline is an ellipse, 0 to 1. The round seat of a chair or a plate is one through and through. */
  function oval(mask,wide){
    let a=0,x=0,y=0,xx=0,xy=0,yy=0;for(let i=0;i<mask.length;i++)if(mask[i]>0){const p=i%wide,q=Math.floor(i/wide);a++;x+=p;y+=q;xx+=p*p;xy+=p*q;yy+=q*q;}if(a<100)return 0;
    x/=a;y/=a;xx=xx/a-x*x;xy=xy/a-x*y;yy=yy/a-y*y;const D=xx*yy-xy*xy;let both=0,any=0;for(let i=0;i<mask.length;i++){const p=i%wide-x,q=Math.floor(i/wide)-y,e=(yy*p*p-2*xy*p*q+xx*q*q)/D<4,m=mask[i]>0;if(e&&m)both++;if(e||m)any++;}return both/any;
  }
  /** The outline of a mug without its handle, filled in or not, or null when there is none: with a piece cut off at one side
   *  it is the same left and right and shows a clean rim. `spot` is a place on its body, in pixels of the mask. */
  function handled(...from){const all=handling(...from);for(;;){const {done,value}=all.next();if(done)return value;}}
  /** The same in parts: it takes long. */
  function* handling(cv,mask,wide,spot){
    if(!spot)return null;const by=Math.max(1,Math.max(wide,mask.length/wide)/200),w=Math.floor(wide/by),h=Math.floor(mask.length/wide/by),small=new Uint8Array(w*h);let left=w,right=0,top=h,foot=0,all=0;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(mask[Math.floor((y+.5)*by)*wide+Math.floor((x+.5)*by)]>0){small[y*w+x]=1;all++;left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);foot=Math.max(foot,y);}
    if(all<300)return null;let best=null;const mid=(top+foot)/2,tall=foot-top;
    for(const lean of [-.15,0,.15])for(const side of [1,-1]){yield;for(let part=.08;part<.42;part+=.04){
      const off=(x,y)=>side*(x+(y-mid)*lean-(side>0?right-part*(right-left):left+part*(right-left)))>0,cut=small.slice();if(off(spot[0]/by,spot[1]/by))continue;
      let n=0,a=h,b=0;for(let y=top;y<=foot;y++)for(let x=left;x<=right;x++)if(cut[y*w+x]&&off(x,y)){cut[y*w+x]=0;n++;a=Math.min(a,y);b=Math.max(b,y);}
      if(n<.03*all||n>.35*all||b-a>.8*tall||a-top<.08*tall)continue;       // a handle is not as tall as the mug
      const q=roundness(cv,cut,w,w,.93);if(!(q?.rim?.sure||q?.rim?.near&&q.sure>.88&&q.x[0]>.96)||q.x[0]<.93)continue;const bad=q.rim.off+.2*(1-q.x[0]);if(!best||bad<best.bad)best={bad,off};
    }}
    if(!best&&!(roundness(cv,small,w,w)?.x[0]>.93)){
      // A straight cut also takes a piece of a wide foot. So take what stands out against the other side of the mug.
      yield;const X=[],Y=[];for(let y=top;y<=foot;y++)for(let x=left;x<=right;x++)if(small[y*w+x]){X.push(x);Y.push(y);}
      const on=(x,y)=>{x=Math.round(x);y=Math.round(y);return x>=0&&y>=0&&x<w&&y<h&&small[y*w+x]===1;},cx=(left+right)/2,span=right-left;let even=null;
      for(let turn=-24;turn<=24;turn+=3){
        if(turn%12===0)yield;const u=Math.cos(turn*Math.PI/180),v=Math.sin(turn*Math.PI/180);
        for(let o=-.25;o<=.25;o+=.01){
          if(Math.abs(o)<.03)continue;const d=cx*u+mid*v+o*span,side=-Math.sign(o),rows=new Map();let gone=0,wrong=0;
          for(let i=0;i<X.length;i++){const g=d-X[i]*u-Y[i]*v,m=2*g-Math.sign(g);if(on(X[i]+m*u,Y[i]+m*v))continue;if(-g*side<0){if(++wrong>.012*all)break;}else{gone++;const r=Math.round(-X[i]*v+Y[i]*u);rows.set(r,(rows.get(r)||0)+1);}}
          if(wrong>.012*all||gone<.03*all||gone>.35*all)continue;
          // The handle is one piece, and what stands out above and below it is next to nothing.
          const thick=[...rows].filter(([,n])=>n>.05*span).map(([r])=>r),a=Math.min(...thick),b=Math.max(...thick);let rest=0;for(const [r,n] of rows)if(r<a||r>b)rest+=n;
          if(!thick.length||b-a>.85*tall||rest>.02*all)continue;const bad=3*wrong+rest+gone;if(!even||bad<even.bad)even={bad,off:(x,y)=>{const g=d-x*u-y*v,m=2*g-Math.sign(g);return -g*side>0&&!on(x+m*u,y+m*v);}};
        }
      }
      if(even){const cut=small.slice();for(let i=0;i<X.length;i++)if(even.off(X[i],Y[i]))cut[Y[i]*w+X[i]]=0;const q=roundness(cv,cut,w,w,.93);if(q?.sure>.75&&(q.rim?.sure||q.rim?.near&&q.sure>.88))best=even;}
    }
    if(!best)return null;const out=mask.slice();for(let i=0;i<out.length;i++)if(out[i]&&best.off(i%wide/by,Math.floor(i/wide)/by))out[i]=0;return out;
  }
  /** The outline of a bottle without what was taken in beside it, or null when it is no bottle: straight sides, then a neck
   *  over the middle of them. `spot` is a place on its body, in pixels of the mask. */
  function bottled(mask,wide,spot){
    const by=Math.ceil(Math.max(wide,mask.length/wide)/320);
    if(by>1&&spot){
      const w=Math.floor(wide/by),h=Math.floor(mask.length/wide/by),small=new Uint8Array(w*h);for(let y=0;y<h;y++)for(let x=0;x<w;x++)small[y*w+x]=mask[(y*by+(by>>1))*wide+x*by+(by>>1)];
      const got=bottled(small,w,spot.map(v=>v/by-.25));if(!got)return null;const out=mask.slice();for(let i=0;i<out.length;i++)if(out[i]){const x=Math.floor(i%wide/by),y=Math.floor(Math.floor(i/wide)/by);if(!(got[Math.min(h-1,y)*w+Math.min(w-1,x)]>0))out[i]=0;}return out;
    }
    const tall=mask.length/wide,on=(x,y)=>{x=Math.round(x);y=Math.round(y);return x>=0&&y>=0&&x<wide&&y<tall&&mask[y*wide+x]>0;};if(!spot||!on(...spot))return null;
    // Across the axis (u) from a place on the middle line to where the outline ends on both sides.
    const run=(x,y,u,most)=>{if(!on(x,y))return null;let a=0,b=0;while(a<most&&on(x-(a+1)*u[0],y-(a+1)*u[1]))a++;while(b<most&&on(x+(b+1)*u[0],y+(b+1)*u[1]))b++;return [a,b];};
    let best=null;
    for(let t=-40;t<=40;t+=2){
      const r=t*Math.PI/180,u=[Math.cos(r),Math.sin(r)],v=[-u[1],u[0]],first=run(...spot,u,wide);if(!first)continue;
      let W=first[0]+first[1]+1,mid=(first[1]-first[0])/2;if(W<10)continue;
      // The body: rows of the same width over the same middle. The width and the middle are those of the most rows near the spot.
      const near=[];for(let h=-Math.round(.8*W);h<=.8*W;h+=2){const q=run(spot[0]+mid*u[0]+h*v[0],spot[1]+mid*u[1]+h*v[1],u,wide);if(q)near.push([q[0]+q[1]+1,mid+(q[1]-q[0])/2]);}if(near.length<8)continue;
      const w=near.map(q=>q[0]).sort((a,b)=>a-b);W=w[Math.floor(.4*w.length)];const like=near.filter(q=>Math.abs(q[0]-W)<.08*W);mid=median(like.map(q=>q[1]));
      const at=h=>[spot[0]+mid*u[0]+h*v[0],spot[1]+mid*u[1]+h*v[1]],row=h=>run(...at(h),u,2*W),side=q=>q&&[Math.min(q[0],.56*W),Math.min(q[1],.56*W)];
      const body=h=>{const q=side(row(h));return !!q&&q[0]>.42*W&&q[1]>.42*W;};
      // One side may run into something behind it, so each side counts for itself.
      const clean=h=>{const q=row(h);return !!q&&Math.abs(q[0]-W/2)<.08*W&&Math.abs(q[1]-W/2)<.08*W;};
      let top=0,foot=0,miss=0;while(miss<.08*W&&top>-9*W){body(top-1)?miss=0:miss++;top--;}top+=miss;miss=0;while(miss<.05*W&&foot<9*W){body(foot+1)?miss=0:miss++;foot++;}foot-=miss;
      let same=0;for(let h=top;h<=foot;h++)if(clean(h))same++;const long=foot-top;if(long<1*W||same<.55*long)continue;
      // Above it the shoulder and the neck.
      let neck=0,h=top,off=0;const slim=[];for(;h>top-4*W;h--){const q=row(h);if(!q)break;const n=q[0]+q[1]+1;if(n>.16*W&&n<.66*W&&Math.abs(q[0]-q[1])<.2*W){neck++;slim.push(n);}else if(h<top-1.6*W&&n>=.66*W)break;off=h;}
      // A neck has straight sides somewhere. The toe of a shoe only runs to a point.
      const part=Math.round(.25*W);if(neck<.35*W||!slim.some((_,i)=>i+part<slim.length&&Math.max(...slim.slice(i,i+part))-Math.min(...slim.slice(i,i+part))<.07*W))continue;const score=same/long+Math.min(2,long/W)*.1-.002*Math.abs(t);if(!best||score>best.score)best={score,u,v,at,W,top:off,foot,row};
    }
    if(!best)return null;const {u,W,at,row,top,foot}=best,out=new Uint8Array(mask.length),half=.52*W;
    for(let h=top;h<=foot+.9*W;h+=.5){const q=row(h),p=at(h);if(!q||h>foot&&(q[0]+q[1]<.55*W||q[0]+q[1]>1.15*W)){if(h>foot)break;continue;}for(let k=-Math.min(q[0],half);k<=Math.min(q[1],half);k+=.5){const x=Math.round(p[0]+k*u[0]),y=Math.round(p[1]+k*u[1]);if(x>=0&&y>=0&&x<wide&&y<tall&&mask[y*wide+x]>0)out[y*wide+x]=mask[y*wide+x];}}
    return out;
  }
  /** Does this outline look like a bottle, cup or can? `sure` runs from 0 to 1, `tilt` is how far it leans away, and `left`, `right` are its sides across the middle of its body, in pixels of a picture `width` wide.
   *  Round things are their own mirror image and stand on a curved line, boxes on a straight or bent one. The
   *  weights were fitted to 327 outlines of tapped objects; of boxes and books about 1 in 40 is taken for round at .6. */
  function roundness(cv,mask,wide,width,least=0){
    const tall=mask.length/wide,k=Math.min(1,240/Math.max(wide,tall)),W=Math.round(wide*k),H=Math.round(tall*k),m=new Uint8Array(W*H),X=[],Y=[];let cx=0,cy=0;
    for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(mask[Math.min(tall-1,Math.floor((y+.5)/k))*wide+Math.min(wide-1,Math.floor((x+.5)/k))]>0){m[y*W+x]=1;X.push(x);Y.push(y);cx+=x;cy+=y;}
    const n=X.length;if(n<150)return null;cx/=n;cy/=n;if(X.some((x,i)=>x<2||Y[i]<2||x>W-3||Y[i]>H-3))return null;      // cut off by the picture
    const step=Math.max(1,Math.floor(n/1500)),size=Math.sqrt(n);let sym=-1,most=-1,t=0,off=0;
    for(let a=-40;a<=40;a+=4){const r=a*Math.PI/180,u=Math.cos(r),v=Math.sin(r);for(let o=-4;o<=4;o++){
      const d=cx*u+cy*v+o*.03*size;let both=0,c=0;for(let i=0;i<n;i+=step){c++;const g=2*(d-X[i]*u-Y[i]*v),x=Math.round(X[i]+g*u),y=Math.round(Y[i]+g*v);if(x>=0&&y>=0&&x<W&&y<H&&m[y*W+x])both++;}
      // A handle can make a slanted axis look a little better than the true one.
      const s=both/(2*c-both),likely=s-.002*Math.abs(a);if(likely>most){most=likely;sym=s;t=r;off=o*.03*size;}}}
    if(sym<least)return null;
    const u=[Math.cos(t),Math.sin(t)],v=[-Math.sin(t),Math.cos(t)],P=X.map((x,i)=>[(x-cx)*u[0]+(Y[i]-cy)*u[1]-off,(x-cx)*v[0]+(Y[i]-cy)*v[1]]);
    let top=Infinity;for(const p of P)top=Math.min(top,p[1]);const lo=[],hi=[];for(const p of P){const r=Math.floor(p[1]-top);if(!(p[0]>=lo[r]))lo[r]=p[0];if(!(p[0]<=hi[r]))hi[r]=p[0];}
    const R=lo.length,rows=[];for(let r=Math.floor(.5*R);r<Math.floor(.92*R);r++)if(lo[r]!==undefined)rows.push([hi[r]-lo[r],(hi[r]+lo[r])/2]);if(rows.length<4)return null;
    const wide2=rows.map(q=>q[0]).sort((a,b)=>a-b),at=p=>wide2[Math.min(wide2.length-1,Math.floor(p*wide2.length))],half=at(.5)/2,mid=median(rows.map(q=>q[1]));if(half<4)return null;
    // The line it stands on: half an ellipse, or straight.
    const reach=Math.floor(.85*half),foot=[];for(const p of P){const i=Math.round(p[0]-mid);if(Math.abs(i)<=reach&&!(foot[i+reach]>=p[1]))foot[i+reach]=p[1];}
    const pts=[];foot.forEach((y,i)=>pts.push([(i-reach)/half,y/half]));if(pts.length<8)return null;
    const fit=terms=>{const q=terms(0).length,A=Array.from({length:q},()=>new Array(q+1).fill(0));for(const [z,y] of pts){const r=terms(z);for(let i=0;i<q;i++){for(let j=0;j<q;j++)A[i][j]+=r[i]*r[j];A[i][q]+=r[i]*y;}}const c=Surface.solve(A);if(!c)return null;let e=0;for(const [z,y] of pts)e+=(terms(z).reduce((s,r,i)=>s+r*c[i],0)-y)**2;return {c,off:Math.sqrt(e/pts.length)};};
    const bow=fit(z=>[Math.sqrt(Math.max(0,1-z*z)),z,1]),flat=fit(z=>[z,1]);if(!bow||!flat)return null;const sag=bow.c[0];
    const x=[sym,Math.min(sag,1.2),Math.abs(sag-.8),Math.min(Math.abs(bow.c[1]),.3),Math.min(bow.off/Math.max(flat.off,.02),1.5),Math.min(bow.off,.12)*10,Math.min(Math.log(Math.max(R/(2*half),.2)),1.2),Math.min(form(cv,mask,wide).boxy,.15)*10,Math.min(Math.abs(t)*180/Math.PI,20)/20,Math.min(at(.9)/Math.max(1,at(.1))-1,1),1];
    const w=[3.936,-.24,-.851,-2.603,-.269,-.362,1.939,2.845,-1.543,.789,-5.439],like=1/(1+Math.exp(-x.reduce((s,q,i)=>s+q*w[i],0))),sure=sym<.84?Math.min(like,.5):like;      // round things look the same left and right, but for a handle
    const y=top+.7*R,to=(a,b)=>[(cx+(a+off)*u[0]+b*v[0]+.5)/k*width/wide,(cy+(a+off)*u[1]+b*v[1]+.5)/k*width/wide];
    // A clean half ellipse at the top is the rim of a cup, whatever a handle does to the rest. No box, shoe or book out of
    // 240 had one. It also shows the lean better than the bottom does.
    const rim=rimOf(mask,wide,v,width),cup=rim?.sure||rim&&sure>=.5&&sure<=ROUND&&rim.off<.018&&rim.deep>.15;     // a fair rim on something that may be round anyway: 13 cups and glasses, one shoe
    // How far the bow of an outline opens says from how high that spot is seen. Lower in the picture everything is seen from
    // higher up, so the place in the picture counts too. The weights were fitted to 49 recorded bottles and cups from many sides.
    const long=Math.max(width,tall*width/wide),aside=([x,y],[a,b])=>Math.atan(((x-width/2)*a+(y-tall*width/wide/2)*b)/(Surface.FOCAL*long)),rad=Math.PI/180;
    if(cup)return {sure:Math.max(sure,.7),rim,tilt:Math.max(-.2,Math.min(1.35,Math.asin(Math.min(.97,rim.deep))-.74*aside(rim.top,rim.axis)-2.7*rad)),axis:rim.axis,left:rim.left,right:rim.right,low:to(mid,y),x};
    // The sides run together towards the end that is farther away.
    let sq=0,sr=0,srr=0,srq=0;rows.forEach((q,i)=>{sq+=q[0];sr+=i;srr+=i*i;srq+=i*q[0];});const N=rows.length,narrows=-(srq-sr*sq/N)/(srr-sr*sr/N)/(2*half)*Surface.FOCAL*long*k*wide/width;
    const tilt=(35.5*Math.max(0,Math.min(1,sag))+10.7*Math.max(-1,Math.min(1.5,narrows))-7.6)*rad-.245*aside(to(mid,top+R),v);
    return {sure,rim,tilt:Math.max(-.25,Math.min(1.1,tilt)),axis:v,left:to(mid-half,y),right:to(mid+half,y),low:to(mid,y),x};
  }
  /** The rim of a cup seen from above, in pixels of a picture `width` wide, or null for things with a neck. The outline
   *  ends in the far side of the rim, half an ellipse. That gives the near side `at`, the `axis` of the cup, how far it
   *  leans (`deep`, the sine), its sides `left` and `right`, and its `foot`. A handle changes none of these. */
  function rimOf(mask,wide,axis,width){
    const tall=mask.length/wide,step=Math.max(1,Math.round(Math.max(wide,tall)/300)),spots=[],mid=[0,0];for(let y=0;y<tall;y+=step)for(let x=0;x<wide;x+=step)if(mask[y*wide+x]>0){spots.push([x/step,y/step]);mid[0]+=x/step;mid[1]+=y/step;}
    if(spots.length<200)return null;mid[0]/=spots.length;mid[1]/=spots.length;let found=null;
    for(let turn=0;turn<4;turn++){
      found=rimAlong(spots,mid,axis);if(!found)return null;const a=Math.atan(found.slope);if(Math.abs(a)<.01)break;
      axis=[axis[0]*Math.cos(a)-axis[1]*Math.sin(a),axis[0]*Math.sin(a)+axis[1]*Math.cos(a)];if(axis[1]<.6)return null;
    }
    const {x,half,deep,top,off,side,foot,base}=found,k=step*width/wide,to=(p,q)=>[(mid[0]+p*axis[1]+q*axis[0])*k,(mid[1]-p*axis[0]+q*axis[1])*k];
    const sure=off<.015&&deep>.22*half&&foot-top<3.6*half&&base>.56*half;       // a tall thing with a domed top is no cup, and a bowl has no straight side
    return {axis,sure,near:!sure&&off<.026&&deep>.22*half&&foot-top<3.6*half&&base>.56*half,top:to(x,top),at:to(x,top+2*deep),deep:deep/half,off,left:to(x-side,(top+deep+foot)/2),right:to(x+side,(top+deep+foot)/2),foot:to(x,foot)};
  }
  function rimAlong(spots,[cx,cy],[a,b]){
    const P=spots.map(([x,y])=>[(x-cx)*b-(y-cy)*a,(x-cx)*a+(y-cy)*b]);let top=Infinity;for(const p of P)top=Math.min(top,p[1]);
    const rows=[],ends=new Map();for(const [x,y] of P){const r=rows[Math.floor(y-top)]||=[x,x],c=Math.round(x);r[0]=Math.min(r[0],x);r[1]=Math.max(r[1],x);if(!(ends.get(c)<=y))ends.set(c,y);}
    const body=median(rows.slice(Math.floor(.5*rows.length),Math.floor(.92*rows.length)).filter(Boolean).map(r=>r[1]-r[0]))/2;let deep=.35*body,half=0,x=0,off=9,slope=0;
    for(let pass=0;pass<8;pass++){
      const row=rows[Math.round(deep)];if(!row)return null;half=(row[1]-row[0])/2;x=(row[0]+row[1])/2;if(half<4)return null;
      const A=[0,1,2].map(()=>[0,0,0,0]),q=[];for(const [u,y] of ends){const z=(u-x)/half;if(Math.abs(z)<.85)q.push([[Math.sqrt(1-z*z),z,1],y-top]);}if(q.length<8)return null;
      for(const [t,y] of q)for(let i=0;i<3;i++){for(let j=0;j<3;j++)A[i][j]+=t[i]*t[j];A[i][3]+=t[i]*y;}const c=Surface.solve(A);if(!c)return null;
      off=Math.sqrt(q.reduce((s,[t,y])=>s+(t[0]*c[0]+t[1]*c[1]+c[2]-y)**2,0)/q.length)/half;slope=c[1]/half;const next=-c[0];if(!(next>.05*half))return null;const near=Math.abs(next-deep)<.3;deep=near?next:(deep+next)/2;if(near)break;
    }
    if(half<.8*body||off>.035||deep>half)return null;
    // The side without a handle shows how wide it is.
    let foot=top;for(const [u,y] of P)if(Math.abs(u-x)<.1*half)foot=Math.max(foot,y);
    const sides=rows.slice(Math.round(1.2*deep),Math.round(foot-top-.6*deep)).filter(Boolean).map(r=>Math.min(x-r[0],r[1]-x)),side=sides.length?median(sides):0;
    const low=rows[Math.round(foot-top-.8*deep)],base=low?Math.min(x-low[0],low[1]-x):0;
    return side>.4*half?{x,half,deep,top,off,slope,side,foot,base}:null;
  }
  function mirrored(mask,wide){
    const tall=mask.length/wide,k=Math.max(1,Math.max(wide,tall)/120),w=Math.floor(wide/k),h=Math.floor(tall/k),m=new Uint8Array(w*h),xs=[],ys=[];let cx=0,cy=0,best=0;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(mask[Math.floor(y*k)*wide+Math.floor(x*k)]>0){m[y*w+x]=1;xs.push(x);ys.push(y);cx+=x;cy+=y;}
    const n=xs.length;if(!n)return 0;cx/=n;cy/=n;
    for(let a=-.8;a<.81;a+=.08){const u=Math.cos(a),v=-Math.sin(a);for(let s=-3;s<=3;s++){
      const d=u*cx+v*cy+s*.04*Math.sqrt(n);let both=0;
      for(let i=0;i<n;i++){const t=2*(d-u*xs[i]-v*ys[i]),x=Math.round(xs[i]+t*u),y=Math.round(ys[i]+t*v);if(x>=0&&y>=0&&x<w&&y<h&&m[y*w+x])both++;}
      best=Math.max(best,both/(2*n-both));}}
    return best;
  }
  /** Where a line of sight from e first meets a round shape, near enough: its axis less the radius. */
  function front(s,e,v){
    const n=[v[1]*s.d[2]-v[2]*s.d[1],v[2]*s.d[0]-v[0]*s.d[2],v[0]*s.d[1]-v[1]*s.d[0]],l=dot(n,n);if(l<1e-6)return null;const q=s.P.map((a,i)=>a-e[i]),m=[s.d[1]*n[2]-s.d[2]*n[1],s.d[2]*n[0]-s.d[0]*n[2],s.d[0]*n[1]-s.d[1]*n[0]];
    const t=dot(q,m)/l,miss=dot(q,n)/Math.sqrt(l);return Math.abs(miss)<s.r?v.map((a,i)=>e[i]+a*(t-Math.sqrt((s.r**2-miss**2)/l))):null;
  }
  /** Depth along the camera's axis of a spot `far` away in direction v. */
  const f0=(c,v,far)=>far*(c[6]*v[0]+c[7]*v[1]+c[8]*v[2]);
  /** How far away the object is, from the points measured on it, or else at its foot, or else around the tap. */
  function distance(all,inside,{box:b,point:[px,py]},far){
    const d=inside.map(([,X])=>far(X)).sort((x,y)=>x-y),span=b[2]-b[0],foot=all.filter(([p])=>p[0]>b[0]-span&&p[0]<b[2]+span&&p[1]>b[3]-.25*span&&p[1]<b[3]+.4*span).map(([,X])=>far(X)),near=foot.length>4?median(foot):null,sharp=d.length>5;
    return {near,sharp,depth:sharp?d[Math.floor(.3*d.length)]:near||(all.length>8?median(all.slice().sort((x,y)=>Math.hypot(x[0][0]-px,x[0][1]-py)-Math.hypot(y[0][0]-px,y[0][1]-py)).slice(0,12).map(([,X])=>far(X))):null)};
  }
  /** The surface and its state in one frame, in the terms of phone-surface.js. */
  function place(size,shape,c0,camera){
    if(shape.kind==='sheet'){
      const {at,bend,reach,far,normal,middle}=shape.data,R=Surface.multiply(camera,[c0[0],c0[3],c0[6],c0[1],c0[4],c0[7],c0[2],c0[5],c0[8]]),t=[0,1,2].map(i=>(camera[9+i]-(R[i*3]*c0[9]+R[i*3+1]*c0[10]+R[i*3+2]*c0[11]))/far);
      const surface={kind:'sheet',width:size.width,height:size.height,focal:size.f,at,bend,reach},g=Surface.fromSpec(surface),state=[...R,...t],e=eye(camera),way=unit(e.map((v,i)=>v-middle[i]));
      return {surface,state:dot(way,normal)>.1&&g.project(at,state)?state:null,start:g.start};
    }
    const made=shape.kind==='round'?roundStates(size,[c0,camera],0,shape.data,shape.axis):flatStates(size,[c0,camera],0,shape.data,shape.corners);
    return made&&made.states[0]&&{surface:made.surface,state:made.states[1],start:made.states[0]};
  }

  /** What the page talks to. Same calls and answers as phone-tracker.js.
   *  `send` hands work to the mapper: {type:'begin'|'forget'|'key'|'spot'|'tap'|'outline'|'reset', ...}. */
  class Live {
    constructor(cv,send){this.cv=cv;this.send=send;this.print=new PhoneTracker.Tracker(cv);this.follower=null;this.corrected=0;this.based=null;this.lastAt=null;this.pace=new Pace();this.swing=[0,0];this.reset();}
    reset(){this.follower?.close();this.follower=null;this.print.reset();this.map=null;this.clear();this.send({type:'reset'});}
    /** Forget the object, not the room. */
    clear(){this.glue?.close();this.grip?.close();this.tapped?.mat.delete();for(const q of this.film||[])q.image.mat.delete();Object.assign(this,{taking:null,newer:null,panel:null,reel:null,clearly:false,behind:false,unbent:false,loose:0,loosened:0,drawn:null,drew:null,ended:new Map(),aloof:0,proved:0,grip:null,glue:null,ready:false,waited:0,shown:null,tried:null,outside:0,printed:undefined,lies:false,steadily:0,votesOff:0,tapped:null,film:null,stage:null,point:null,better:null,bends:false,outline:null,home:null,out:null,keyed:null,anchor:null,origin:null,first:null,stood:null,board:null,mask:null,asked:-1,waiting:[],asking:false,agreed:0,parted:0,wayward:0,apart:0,moved:false,gain:1,lean:[0,0],before:null,fit:null,body:null,drum:null,kept:null,where:null,doubt:0,steps:null,mean:null,left:false,tremble:0,trembles:false});}
    close(){this.clear();this.sharper({});this.follower?.close();this.follower=null;this.print.close();}
    /** Drop the object but stay in the room. */
    forget(){if(!this.follower)return this.reset();this.print.reset();this.clear();if(this.map)this.map.shape=null;this.send({type:'forget'});}
    get lost(){return !this.out?.valid;}
    result(){return this.out||this.answer(null,'not-started');}
    /** A picture from before the tap. The room is learned while the person points the camera, so that the
     *  object's place is known almost at once after the tap. */
    watch({gray,width,height,timestamp}){this.room(width,height);this.tell(timestamp);this.step(gray);return this.out=this.answer(null,'watching');}
    /** How long ago the picture before was taken, in thirtieths of a second. */
    tell(at){this.beats=Number.isFinite(at)&&Number.isFinite(this.taken)?Math.max(1,Math.min(30,Math.round((at-this.taken)*.03))):1;this.taken=at;}
    room(width,height){
      if(this.follower&&this.size.width===width&&this.size.height===height)return;
      this.reset();this.size={width,height};this.follower=new Follower(this.cv,this.size);this.follower.pace=this.pace;this.send({type:'begin',width,height});
    }
    start(frame){
      const {gray,width,height}=frame;this.room(width,height);this.tell(frame.timestamp);this.sharper(frame);this.print.reset();this.clear();if(this.map)this.map.shape=null;this.send({type:'forget'});
      this.before=gray.slice();this.print.start(frame);this.swing=[0,0];this.follower.hold=null;this.step(gray,true);this.tapped=this.fine||this.whole();this.fine=null;this.home=this.follower.hold=this.follower.n;this.film=[];this.reel=[];this.point=frame.point?[frame.point.x*width,frame.point.y*height]:null;this.stage=new Map(this.follower.live.map(l=>[l.id,l.at]));this.stood=this.follower.camera&&{camera:this.follower.camera,serial:this.map.serial};return this.out=this.answer(null,'awaiting-mask');
    }
    /** Until the outline is there: the surroundings of the tapped point, to be sent sharp. */
    trail(){
      const f=this.follower,p=this.point;if(!p)return;const r=.12*Math.max(this.size.width,this.size.height),m=this.drift(new Map(f.live.filter(l=>l.was).map(l=>[l.id,l.was])),[p[0]-r,p[1]-r,p[0]+r,p[1]+r],f.live);if(m)this.point=[m[0]*p[0]+m[1]*p[1]+m[2],m[3]*p[0]+m[4]*p[1]+m[5]];
    }
    /** The part of the next picture that is needed sharper than the rest, {x,y,width,height}, or null. */
    near(){
      if(this.grip)return this.grip.near();const p=this.point,{width:w,height:h}=this.size||{};if(!p)return null;const r=.27*Math.max(w,h),x=Math.max(0,Math.round(p[0]-r)),y=Math.max(0,Math.round(p[1]-r)),a=Math.min(w,Math.round(p[0]+r))-x,b=Math.min(h,Math.round(p[1]+r))-y;return a>40&&b>40?{x,y,width:a,height:b}:null;
    }
    /** The sharper part of the picture that came with a frame, {gray,width,height,x,y,k}, less its local brightness. */
    sharper({fine}){this.fine?.mat.delete();this.fine=fine?{mat:even(this.cv,fine.gray,fine.width,fine.height,fine.k),x:fine.x,y:fine.y,k:fine.k}:null;}
    whole(){return {mat:PhoneGrip.copy(this.cv,this.follower.last),x:0,y:0,k:1};}
    step(gray,wanted=false,went=null){
      // Corners on and beside the object are not on the table.
      if(this.map?.slab&&this.outline){const m=this.carry(),[a,b,c,d]=this.outline.box,p=.12*Math.max(c-a,d-b);if(m){const q=[[a-p,b-p],[c+p,b-p],[c+p,d+p],[a-p,d+p]].map(([x,y])=>[m[0]*x+m[1]*y+m[2],m[3]*x+m[4]*y+m[5]]),x=q.map(v=>v[0]),y=q.map(v=>v[1]);this.follower.veil=[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)];}}
      const key=this.follower.next(gray,wanted,this.beats,went);this.keyed=key?key.n:null;
      if(key)this.send({type:'key',key});
    }
    /** The outline of what was tapped, all at once. */
    setMask(data){for(this.taking=this.took(data);!this.more(););return this.out;}
    /** The same in parts, so that the pictures that come meanwhile are still followed. more() works on it for `least` milliseconds, or one part, and says whether that was the last. */
    more(least=0){const t=this.taking,until=performance.now()+least;let step;do{step=t?.next();}while(step&&!step.done&&this.taking===t&&performance.now()<until);if(step?.done&&this.taking===t){this.taking=null;const map=this.newer;this.newer=null;if(map)this.use(map);}return !this.taking;}
    *took(data){
      // With a neck over straight sides it is a bottle, whatever else the outline took in.
      const clean=bottled(data.mask,data.width,data.point?[data.point.x*data.width,data.point.y*data.mask.length/data.width]:null);if(clean)data={...data,mask:clean};
      const disc=!clean&&oval(data.mask,data.width)>OVAL;let round=disc?null:roundness(this.cv,data.mask,data.width,this.size.width);if(clean&&round&&!round.rim?.sure)round={...round,sure:Math.max(round.sure,.9),neck:true};yield;
      if(!clean&&round&&!round.rim?.sure){const bare=yield* handling(this.cv,data.mask,data.width,data.point?[data.point.x*data.width,data.point.y*data.mask.length/data.width]:null),cup=bare&&roundness(this.cv,bare,data.width,this.size.width);if(cup?.rim?.sure||cup?.rim?.near&&cup.rim.off<(cup.sure>.88?.026:.02)&&cup.sure>.85){data={...data,mask:bare};round=cup.rim.sure?cup:{...cup,rim:{...cup.rim,sure:true}};}}
      // Round things have a straight part to put a design on. Without one it is something else, such as a shirt.
      if(round?.sure>ROUND&&!round.rim?.sure&&!Surface.bandOf(Surface.cylinderFrom({...this.size,...round}),data.mask,data.width))round={...round,sure:.5,bowl:true};
      const upright=round?.sure>ROUND?this.straight(round):null,stands=round?.sure>ROUND&&!upright?this.stance(data,round):null;if(upright)round=upright;else if(stands!==null)round={...round,read:round.tilt,tilt:stands,stood:true};const likely=round?.sure>ROUND?round.tilt:null;this.maybe=null;this.votes=0;yield;
      let r=this.print.setMask({...data,likely,body:likely===null?null:round});if(!r.outline){this.out=r;return;}
      this.outline=r.outline;this.outline.sure=round?round.sure:null;this.outline.disc=disc;this.outline.bowl=!!round?.bowl;this.outline.cup=!!round?.rim||!!round?.neck;this.outline.stands=round&&[round.axis[0]*Math.cos(round.tilt),round.axis[1]*Math.cos(round.tilt),Math.sin(round.tilt)];this.body=likely!==null&&!r.outline.quad?round:null;if(!this.body&&round&&round.sure>.1&&!r.outline.quad&&Surface.bandOf(Surface.cylinderFrom({...this.size,...round}),data.mask,data.width))this.maybe=round;this.anchor={n:this.home,m:[1,0,0,0,1,0]};this.traced=[];this.scale=this.sat=this.leant=null;this.pin=this.spot=null;this.first=this.heft(data);r.outline.open=!!this.first?.cut;this.tones=this.shades(this.follower.keys.find(k=>k.n===this.home)?.image,data.mask,data.width);this.mask={mask:data.mask,width:data.width};
      // A design belongs on the side of a cup, not over its opening.
      const cup=this.body||this.maybe,rim=cup?.rim;this.rim=rim||null;
      // What was tapped is no opening: the seat of a chair can look like one.
      if(this.rim&&!this.body){const [x,y]=r.outline.point;if((x-rim.at[0])*rim.axis[0]+(y-rim.at[1])*rim.axis[1]<0)this.rim=null;}
      if(this.rim&&!this.body){const [x,y]=rim.at,[a,b]=rim.axis,k=data.width/this.size.width,side=data.mask.slice();for(let i=0;i<side.length;i++)if((i%data.width/k-x)*a+(Math.floor(i/data.width)/k-y)*b<0)side[i]=0;this.mask.side=side;}
      this.send({type:'tap',n:this.home,mask:data.mask,wide:data.width,outline:r.outline});const start=this.stage;yield;if(this.body)this.reel=null;else yield* this.framed(data,start);
      // The design lies true with the edges, also while the print leads.
      if(this.panel&&!this.outline.quad)this.outline.quad=this.panel.quad;r=this.print.result();const out=this.fitted(this.choose(r));this.out=out;if(this.first&&this.film?.length>6)yield;yield* this.replay(out);this.out=this.follower.n===this.home||this.follower.turn===this.seen?out:this.fitted(this.choose(this.print.result()));
    }
    update(frame){this.pace.begin();try{return this.updated(frame);}finally{this.pace.end();}}
    /** Follow the print, which may have been left alone for a few pictures. */
    printing(frame){this.print.swing=this.swing.some(v=>v)?this.swing:null;this.swing=[0,0];return this.print.update(frame);}
    updated(frame){
      if(!this.follower||this.home===null||frame.width!==this.size.width||frame.height!==this.size.height)return this.out=this.print.update(frame);
      this.tell(frame.timestamp);this.sharper(frame);this.step(frame.gray,!!this.grip?.want,frame.went);const by=this.follower.swing;if(by)this.swing=this.swing.map((v,i)=>v+by[i]);
      if(!this.outline||this.taking){this.reel?.push({gray:frame.gray.slice(),live:this.follower.live.map(l=>({id:l.id,at:l.at})),key:this.keyed});if(this.reel?.length>30)this.reel.shift();this.trail();this.film?.push({image:this.fine||this.whole(),live:this.follower.live.map(l=>({id:l.id,at:l.at})),key:this.keyed});this.fine=null;if(this.film?.length>24)this.film=this.film.filter((q,i)=>{if(i%2||q.key!==null)return true;q.image.mat.delete();return false;});this.print.patient=this.pace.late>0;this.printing(frame);return this.out=this.answer(null,'awaiting-mask');}
      // Once the room carries the design, the print is only looked at now and then.
      const sure=this.scene();let r=null;
      const gripped=this.grip?.held>5&&!!this.follower.camera&&!!this.out?.valid&&(this.out.by!=='print'||!!sure);        // the look of the object itself says more than its print
      if(!sure&&!gripped&&!(this.print.lost&&this.follower.map&&this.follower.turn%3)||!this.print.lost&&this.print.state&&(!gripped||this.follower.turn%4===0)){const since=this.pace.clock();this.print.patient=!this.pace.may('print');r=this.printing(frame);if(!this.print.patient)this.pace.did('print',since);}
      if(r?.valid&&this.keyed!==null){const tap=this.at(r,this.outline.point);if(tap)this.send({type:'spot',n:this.keyed,tap});}
      const chosen=this.checked(this.choose(r,sure));if(chosen.valid&&['room','guess','nearby'].includes(chosen.by))this.keep(chosen);if(chosen.valid&&chosen.by==='print')this.printed=this.follower.n;const out=this.out=this.fitted(chosen);out.key=this.keyed;
      if(this.keyed!==null&&out.valid&&out.by!=='print'){const p=this.at(out,this.outline.point);if(p){(this.shown||=new Map()).set(this.keyed,p);if(this.shown.size>12)this.shown.delete(this.shown.keys().next().value);}}
      // Tells the drawing apart from the camera's movement when the place itself was corrected.
      const base=`${out.by}|${this.map?.serial}|${out.valid?JSON.stringify(out.surface):''}`;const changed=out.valid&&(this.based?.base!==base||this.based.map!==this.map||this.based.fit!==this.fit),flow=out.valid&&(changed||this.grip)?this.passed(out):null;if(changed){this.based={base,map:this.map,fit:this.fit};this.corrected++;out.flow=flow;}
      this.tighten(out,flow);this.leap(out,flow);out.corrected=this.corrected;if(out.valid){out.gain=this.light(frame.gray,out);out.lean=this.lean;}this.glued(out,flow);out.ready=this.measured(out);this.out=this.paneled(frame.gray,out);if(this.keyed!==null&&this.out.valid){const p=this.at(this.out,this.outline.point);if(p){this.ended.set(this.keyed,p);if(this.ended.size>12)this.ended.delete(this.ended.keys().next().value);}}this.out.beside=this.aloof>1;return this.out;
    }
    /** What was tapped may be a screen or another plain panel within the object. Its four edges are then followed, see
     *  phone-panel.js, through the pictures that came while the outline was being found as well. */
    *framed(data,start){
      const {width:w,height:h}=this.size,m=new this.cv.Mat(h,w,this.cv.CV_8UC1);m.data.set(this.before);const found=PhonePanel.find(this.cv,m,data.mask,data.width,this.outline.point,RIVALS).filter(q=>q.score>=PANEL);m.delete();yield;
      // Several may look right in one picture. Those that take in something behind the object do not hold together when the person moves.
      let tried=found.map(({quad,score})=>Object.assign(new PhonePanel.Panel(this.before,w,h,quad),{had:start,like:0,score}));const worth=(p,n)=>(n?p.like/n:1)+.5*p.score;
      let i=0;
      for(;this.reel?.length;i++){
        const q=this.reel.shift(),now=new Map(q.live.map(l=>[l.id,l.at]));for(const p of tried){this.panel=p;p.step(q.gray,p.had&&this.passing(p.had,q.live),null,q.key);p.had=now;p.like+=p.sure?p.info.like:0;(p.each||=[0,0,0,0]).forEach((v,j,all)=>{all[j]+=p.info.each?.[j]??1;});}
        if(i===4)tried=tried.sort((a,b)=>worth(b,5)-worth(a,5)).slice(0,2);
        if(i%5===4){this.panel=null;yield;}
      }
      this.reel=null;
      this.panel=tried.filter(p=>!i||p.each.every(v=>v>.5*i)).sort((a,b)=>worth(b,i)-worth(a,i))[0]||null;if(this.panel)this.panel.like=1;
    }
    /** How the picture around the panel moved, leaving out what is seen in it. */
    passing(from,live){
      const q=this.panel.corners();if(!q.every(Boolean))return null;const x=q.map(p=>p[0]),y=q.map(p=>p[1]),box=[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)],mid=[(box[0]+box[2])/2,(box[1]+box[3])/2];
      const within=([a,b])=>q.every(([x,y],i)=>{const [u,v]=q[(i+1)%4];return (u-x)*(b-y)-(v-y)*(a-x)>0;}),out=live.filter(l=>{const p=from.get(l.id);return p&&!within(p.map((v,i)=>mid[i]+(v-mid[i])*1.03));});
      return this.drift(from,box,out)||this.drift(from,box,live);
    }
    /** The camera of a picture against that of the tapped one, as the panel wants it. */
    against(c,c0){const R=Surface.multiply(c,[c0[0],c0[3],c0[6],c0[1],c0[4],c0[7],c0[2],c0[5],c0[8]]);return {R,t:[0,1,2].map(i=>c[9+i]-(R[i*3]*c0[9]+R[i*3+1]*c0[10]+R[i*3+2]*c0[11])),f:this.map.f};}
    /** The panel's own place in this picture, where its edges are followed. */
    paneled(gray,out){
      const p=this.panel;if(!p)return out;const live=this.follower.live,flow=p.had&&this.passing(p.had,live);p.had=new Map(live.map(l=>[l.id,l.at]));
      const c0=this.map&&this.follower.keys.find(k=>k.n===this.home)?.camera,c=this.follower.camera;
      if(c0&&(p.map!==this.map||this.keyed!==null)){p.map=this.map;p.settle(new Map(this.follower.keys.filter(k=>k.camera).map(k=>[k.n,this.against(k.camera,c0)])),this.map.f);}
      const from=c0&&c?this.against(c,c0):null,at=out.valid&&out.surface?p.quad.map(q=>this.at(out,q)):null,whole=at?.every(Boolean)?Surface.quadMap(p.quad,at):null;
      // What else is known of the object says how it moved since the panel was last seen, better than where the panel is.
      const other=whole&&p.lean?Surface.multiply(whole,p.lean):whole,sure=p.step(gray,flow,from,this.keyed,other);if(sure){const back=whole&&Surface.invert(whole);p.lean=back?Surface.multiply(back,p.H):null;}
      // One that is lost for long in full view, or soon after the tap, was no panel: its edges were partly those of something behind it.
      const full=p.corners().every(q=>q&&q[0]>3&&q[1]>3&&q[0]<this.size.width-4&&q[1]<this.size.height-4);const known=p.room?.off<2.5&&p.room.count>=4;p.count=(p.count||0)+(p.info.whole?1:0);p.gone=p.info.whole?Math.max(0,(p.gone||0)-1):(p.gone||0)+(known||p.by==='room'?0:sure?.25:full?1:0);
      // The same when it does not look quite like it did, and is no flat side of the room, or the marks on the object go elsewhere.
      const mean=p.like===undefined?1:p.like+=.2*((p.info.like||0)-p.like),far=mean<CLEAR&&this.grip?.info?.n>=6&&at?.every(Boolean)&&median(p.corners().map((q,i)=>q?Math.hypot(q[0]-at[i][0],q[1]-at[i][1]):0))>2*APART;p.against=far?(p.against||0)+1:0;
      if(p.bent&&mean<CLEAR||p.against>5||p.gone>(p.on&&p.count<PROVEN?2*LOST:3*PROVEN)){this.panel=null;return out;}
      // In full view and yet not seen for long: something is in front of it, such as the back of the chair it is the seat of.
      p.behind=sure||!full?0:(p.behind||0)+this.beats;if(p.on&&(p.away||p.behind>COVERED))return this.answer(null,p.away?'turned-away':'covered');
      if(!p.on&&!sure||!sure&&p.missed>LOST&&p.by==='flow')return out;
      if(!p.on&&this.byPrint(p,out,at,gray))return out;
      if(!p.on){p.on=true;p.since=++this.corrected;}
      p.outline||={...this.outline,quad:p.quad};return Object.assign(this.answer(p.drawn(flow),'tracking',{surface:{kind:'plane',...this.size}},'panel'),{outline:p.outline,corrected:p.since,gain:this.gain,lean:this.lean,ready:true,flow:null,held:true,glue:'panel'});
    }
    /** Print is found more exactly than edges, so it leads as long as it goes where the edges go. What is seen in a screen soon does not. */
    byPrint(p,out,at,gray){
      if(p.plain===undefined){
        const [x0,y0]=[0,1].map(i=>Math.min(...p.quad.map(q=>q[i]))),[x1,y1]=[0,1].map(i=>Math.max(...p.quad.map(q=>q[i]))),v=[],w=this.size.width,h=this.size.height;
        for(let i=.3;i<.71;i+=.02)for(let j=.3;j<.71;j+=.02){const x=Math.round(x0+i*(x1-x0)),y=Math.round(y0+j*(y1-y0));if(x>=0&&y>=0&&x<w&&y<h)v.push(this.before[y*w+x]);}
        v.sort((a,b)=>a-b);p.plain=v[.9*v.length|0]<DARK||!((this.grip?.looks[0]?.spots.length||0)>=PRINTED);p.apart=0;
      }
      if(p.plain||!out.valid)return false;const off=at?.every(Boolean)?median(p.corners().map((q,i)=>q?Math.hypot(q[0]-at[i][0],q[1]-at[i][1]):99)):99;
      const g=this.grip?.info,held=g?.n>=40&&g.off<.5;p.apart=p.info.whole&&p.count>=10&&off>APART&&!held&&!this.known()&&p.original(gray)?p.apart+1:Math.max(0,p.apart-1);
      p.bare=p.sure&&!(g?.n>=6)?(p.bare||0)+1:0;return p.apart<4&&p.bare<8;
    }
    /** Whether the design may be shown. Its first place is a guess, and a design that moves to a better one afterwards looks
     *  like it slides. So it waits until its side is measured, but not for long. */
    measured(out){
      if(this.ready||!out.valid||!out.surface)return !!this.ready;this.waited=(this.waited||0)+this.beats;const s=out.surface;
      // On a round thing the first guess is good once it is known which way it stands. As long as its place only comes from
      // what is around the tap, that is not so: a glass mug started askew.
      // A clear one shows no marks to check a guess with, and waits for the room.
      const seen=this.grip?.calm&&this.grip.info?.n||0;
      // A flat side is right when its own marks have been where the room says for a few pictures.
      this.proved=!this.body&&s.kind!=='cylinder'&&out.by==='room'&&seen>=30?(this.proved||0)+1:0;
      return this.ready=this.waited>WAIT||this.proved>4||(this.body?!!this.body.stood&&(out.by==='room'||out.by==='guess'&&seen>=10):!!s.lay?.true)||s.kind==='cylinder'&&out.by==='room'&&this.map?.shape?.views>2;
    }
    /** Tell the drawing how the object itself moved since the picture before. */
    glued(out,flow){
      if(!this.grip)return;this.glue||=new PhoneGrip.Glue(this.grip);if(!out.valid||!out.surface)return this.glue.close();
      // The print seen through a glass goes another way than the glass: only the measured place counts.
      if(this.clearly||this.behind||this.loose){this.glue.close();out.glue='through';out.held=false;this.follows(out);return;}
      out.flow=this.glue.step(this.fine||{mat:this.follower.last,x:0,y:0,k:1},out,flow||this.passed(out));out.glue=this.glue.info.by;out.held=!!out.grip&&this.grip.info?.n>=10;this.follows(out);
    }
    /** Where the tapped spot is when it rides on `flow` and
     *  is drawn only gently to the measured place. A cage or a table behind something narrow can carry it off. */
    follows(out){
      const p=this.at(out,this.outline.point);if(!p){this.drawn=null;return;}const m=out.flow,d=this.drawn;let q=p;
      if(d&&m){const x=m[0]*d[0]+m[1]*d[1]+m[2],y=m[3]*d[0]+m[4]*d[1]+m[5],l=Math.hypot(p[0]-x,p[1]-y),k=Math.min(1,this.beats*Math.min(.12,.0035*this.size.width/2/(l||1)));q=[x+k*(p[0]-x),y+k*(p[1]-y)];}
      this.drawn=q;if(this.keyed!==null){(this.drew||=new Map()).set(this.keyed,{p,q});if(this.drew.size>12)this.drew.delete(this.drew.keys().next().value);}
    }
    /** A place that is not held by the look of the object can hop from one picture to the next, against all that moved
     *  around it. That is a correction too, for the drawing to glide over. What is behind the object moves differently
     *  from it as well, but evenly. */
    leap(out,flow){
      const p=out.valid&&this.at(out,this.outline.point),was=this.lastAt,last=this.off||[0,0];this.lastAt=p||null;this.off=null;if(!p||!was||out.grip)return;
      flow||=this.passed(out);if(!flow)return;
      const off=this.off=[p[0]-flow[0]*was[0]-flow[1]*was[1]-flow[2],p[1]-flow[3]*was[0]-flow[4]*was[1]-flow[5]],far=LEAP*Math.max(this.size.width,this.size.height);
      if(!out.flow&&Math.hypot(...off)>far&&Math.hypot(off[0]-last[0],off[1]-last[1])>far){this.corrected++;out.flow=flow;if(this.grip)this.grip.base=this.corrected;}
    }
    /** Take out what is left of a slide, by the look of the object itself under the design. */
    tighten(out,flow){
      if(!this.grip)return;if(!out.valid||!out.surface)return this.grip.skip();
      // Taken for something round at first, the design was going to lie elsewhere. The marks are wanted where it lies now.
      const put=out.surface.lay?.at;if(put&&this.grip.round&&this.tapped&&Math.hypot(put[0]-this.grip.spot[0],put[1]-this.grip.spot[1])>.6*this.grip.reach){this.grip.start(this.tapped,{n:this.home,mask:this.mask.side||this.mask.mask,wide:this.mask.width,spot:put,reach:this.span(out)});this.grip.round=false;this.better=null;this.glue?.close();}
      const got=this.grip.hold(this.fine||{mat:this.follower.last,x:0,y:0,k:1},out,this.corrected,flow,this.keyed);out.state=got.state;out.grip=got.sure;if(got.sure&&out.by==='room')this.gripped=this.follower.n;if(got.sure&&this.grip.calm&&out.surface.kind==='sheet')this.steadily++;
      // Held where it was tapped while the print runs off: the print is a reflection.
      if(out.by==='print'&&got.sure&&!this.grip.adrift)this.wayward=got.off>.017*Math.max(this.size.width,this.size.height)?this.wayward+1:Math.max(0,this.wayward-1);
      // Nothing under the design looks like it did, and the print has left the place where the picture around it went: a reflection as well.
      if(out.by==='print'&&!got.sure&&!this.grip.blind&&this.first&&!this.body){
        const m=this.carry(),[x,y]=this.outline.point,p=m&&this.at(out,[x,y]);if(p)this.wayward=Math.hypot(p[0]-m[0]*x-m[1]*y-m[2],p[1]-m[3]*x-m[4]*y-m[5])>.08*Math.sqrt(this.first.area)?this.wayward+1:Math.max(0,this.wayward-1);
      }
      if(got.flow)out.flow=got.flow;else if(got.moved>2&&!out.flow){this.corrected++;out.flow=flow;this.grip.base=this.corrected;}
    }
    /** How far from its middle a design reaches in the tapped picture. What lies farther off is often another part of the
     *  object, nearer or farther away. */
    span(out){
      const all=.5*Math.sqrt(this.first.area),e=this.fit?.extra;let half=0;if(e?.lay?.size)half=.5*e.focal*(e.lay.room||e.lay.size);else if(out.surface?.kind==='cylinder'){const g=Surface.fromSpec(out.surface),r=g.f*g.radius/g.start[11];half=e?.band?Math.min(r,.5*(e.band[1]-e.band[0])*g.f/g.start[11]):r;}
      return Math.min(all,Math.max(.045*Math.max(this.size.width,this.size.height),1.25*half||.6*all));
    }
    /** Follow the tapped spot through the pictures that came while its outline was being found. */
    *replay(out){
      this.seen=this.follower.turn;if(!this.first){this.film=null;return;}
      this.grip=new PhoneGrip.Grip(this.cv,this.size);this.grip.start(this.tapped,{n:this.home,mask:this.mask.mask,wide:this.mask.width,spot:this.spot||this.pin?.at||this.outline.point,reach:this.span(out)});this.grip.round=out.surface.kind==='cylinder';
      const flat={kind:'plane',...this.size},still={surface:flat,state:[1,0,0,0,1,0,0,0,1]};let before=this.stage;
      for(let i=1;this.film?.length;i++){
        const q=this.film.shift(),b=this.outline.box,c=[0,1,2,3].map(i=>this.grip.last?.to(b[i%3?2:0],b[i>1?3:1])).filter(Boolean),box=c.length>2&&[Math.min(...c.map(p=>p[0])),Math.min(...c.map(p=>p[1])),Math.max(...c.map(p=>p[0])),Math.max(...c.map(p=>p[1]))];
        const flow=box&&this.drift(before,box,q.live);if(flow){this.grip.fix=PhoneGrip.after(flow,this.grip.fix);this.grip.hold(q.image,still,0,flow,q.key);before=new Map(q.live.map(l=>[l.id,l.at]));}
        q.image.mat.delete();if(i%6===0)yield;
      }
      this.film=null;this.stage=null;this.based=null;
    }
    /** A gently bent side `far` away at the design, see phone-surface.js. */
    sheet(s,far,bend){
      const c=s.camera,f=this.map.f,e=eye(c),g=this.grip,[x,y]=g.spot,a=(x-this.size.width/2)/f,b=(y-this.size.height/2)/f;if(!(far>0)||!Number.isFinite(far))return null;
      const k=f/g.reach,m=[bend[0]*k,bend[1]*k],q=[m[0],m[1],1-m[0]*a-m[1]*b],l=-Math.hypot(...q),turn=q=>[0,1,2].map(i=>c[i]*q[0]+c[3+i]*q[1]+c[6+i]*q[2]);
      return {...s,kind:'sheet',data:{at:[x,y],reach:g.reach,bend,far,normal:turn(q).map(v=>v/l),middle:turn([a*far,b*far,far]).map((v,i)=>e[i]+v)}};
    }
    /** What may be a little off in a shape, for the marks to say. */
    shaped(s){
      const size={...this.size,f:this.map.f},c0=s.camera,e=eye(c0),cams=new Map(this.follower.keys.filter(k=>k.camera).map(k=>[k.n,k.camera])),[x,y]=this.grip.spot;cams.set(this.home,c0);
      const seen=(shape,n)=>{const c=cams.get(n),r=c&&place(size,shape,c0,c);return r?.state?r:null;};let make,spread;
      if(s.kind==='flat'){
        // One over the distance, at the spot and how it changes to the right and down.
        const {n,d}=s.data,m=[0,1,2].map(i=>c0[i*3]*n[0]+c0[i*3+1]*n[1]+c0[i*3+2]*n[2]),D=d+m[0]*c0[9]+m[1]*c0[10]+m[2]*c0[11];if(Math.abs(D)<1e-9)return null;
        const [B,C,A]=m.map(v=>v/D),k=this.grip.reach/size.f,z=A+B*(x-size.width/2)/size.f+C*(y-size.height/2)/size.f;if(!(z>0))return null;
        spread=[.12,.25*k/.12,.25*k/.12,BENT,BENT,BENT];make=t=>this.sheet(s,1/(z*(1+t[0])),[B*k/z+t[1],C*k/z+t[2],...t.slice(3)]);
      }else{
        // How far away, how far it leans, and how strongly it is bent with its front where it is.
        // Then how much it widens along its axis and how far that bends, as a cup does and the shoulder of a bottle.
        const {d,r}=s.data,hit=front(s.data,e,beam(size,c0,[x,y])),foot=hit?dot(hit.map((v,i)=>v-s.data.P[i]),d):0,wide=r+(s.data.k||0)*foot,P=s.data.P.map((v,i)=>v+d[i]*foot),away=P.map((v,i)=>v-e[i]),side=unit(Surface.cross(d,away)),out=unit(away.map((v,i)=>v-dot(away,d)*d[i]));spread=[.1,.12,.15,.06,.06];
        make=t=>{
          const [p,q,b]=t,[u,w]=t.length>5?t.slice(3):[0,0],[g,c]=t.slice(-2),k=Math.exp(p),R=wide*k*Math.exp(b),lean=(d,by,q)=>{const x=Surface.cross(by,d);return d.map((v,i)=>v*Math.cos(q)+x[i]*Math.sin(q));};
          return {...s,data:{...s.data,P:away.map((v,i)=>e[i]+v*k+out[i]*(R-wide*k)+side[i]*u*r),d:lean(lean(d,side,q),out,w),r:R,k:(s.data.k||0)+g,c:c/R}};
        };
      }
      const o=this.map.shape?.kind==='round'&&!this.map.shape.rough?this.map.shape.notes.round:null;
      // Outlines from several sides say how wide it is, but not to a hair where its middle is and how it leans to the side.
      // Left out, a little of that makes it come out twice as wide.
      if(s.kind==='round'&&o&&o[0]<.03&&o[1]>2)spread=[.1,.12,.04,.06,.06];
      // The sides of a cup are plain to see below its rim, so its width is known for its distance.
      else if(s.kind==='round'&&this.body?.rim)spread=[.1,.12,.05,.06,.06];
      // How something stands is known from the table it stands on.
      if(s.kind==='round'&&this.body?.stood)spread[1]=.05;
      if(s.kind==='round')spread.push(.12,.12);
      return {make,spread,seen,size,c0,e,o,x,y};
    }
    /** How well the marks on the object fit a shape at its best. */
    fitness(s){const p=this.shaped(s);return p&&this.grip.measure(p.make,p.spread,p.seen);}
    /** The shape as the marks on the object have it, seen from many sides: a side that is taken for nearer or farther than
     *  it is, or for less tilted, slides with every step the person takes. */
    improve(s){
      const g=this.grip;if(!g||!s||!this.map||this.trying)return s;const was=this.better;if(was?.from===s&&was.map===this.map&&was.count===g.count)return was.made;
      const p=this.shaped(s);if(!p)return s;let {make}=p;const {spread,seen,size,c0,e,o,x,y}=p;
      let got=g.measure(make,spread,seen);
      // One picture in which the print was found a little off turns the whole shape, and then none after it fits any more.
      // So the newest picture must agree with those before it. Two in a row that do not are believed.
      if(got&&got.n>=80&&got.pairs>=6&&was?.got&&g.count>was.count){
        const rate=q=>q.now/q.n,then=was.got;
        if(this.refused!==g.count-1&&then.n>=60&&rate(got)>1.25*rate(then)){const all=g.matches,b=Math.max(...all.map(m=>m.b));g.matches=all.filter(m=>m.b!==b);const less=g.measure(make,spread,seen);if(less&&less.n>=60&&rate(less)<.8*rate(got)){got=less;this.refused=g.count;g.forget(b);}else g.matches=all;}
      }
      const rises=s.data.d?Math.asin(Math.max(-1,Math.min(1,Math.abs(c0[6]*s.data.d[0]+c0[7]*s.data.d[1]+c0[8]*s.data.d[2])))):0,stands=!!this.body?.stood&&Math.abs(rises-Math.abs(this.body.tilt))<.15,firm=!!this.body?.rim||!!this.body?.neck||!!o&&o[0]<.03&&(this.map.shape.notes.even>.9&&(o[2]>.5||stands)||!!this.rim);      // its outlines leave no doubt that it is round
      if(s.kind==='round'){
        // Something that only looks round, such as the toe of a shoe, is measured far better as a bent side.
        const {P,d,r}=s.data,v=beam(size,c0,[x,y]),hit=front(s.data,e,v);if(hit&&got&&!firm&&got.n>=(got.now>1.2*got.n?25:40)&&got.now>(this.bends?.5:.8)*got.n){
          const far=f0(c0,v,gap(hit,e)),foot=dot(hit.map((q,i)=>q-P[i]),d),out=unit(hit.map((q,i)=>q-P[i]-d[i]*foot)),m=[0,1,2].map(i=>c0[i*3]*out[0]+c0[i*3+1]*out[1]+c0[i*3+2]*out[2]),q=[(x-size.width/2)/size.f,(y-size.height/2)/size.f,1],D=dot(m,q),k=g.reach/size.f,wide=[.12,.5*k/.12,.5*k/.12,4*BENT,4*BENT,4*BENT];
          const bent=t=>this.sheet(s,far/(1+t[0]),[m[0]/D*k+t[1],m[1]/D*k+t[2],...t.slice(3)]),other=this.unbent?null:g.measure(bent,wide,seen);const upright=this.body?.stood&&this.outline.sure>.8;if(other&&(!upright||got.n>=80)&&other.now<(upright?this.bends?.6:.45:got.n<40?.4:this.bends?1.2:.7)*got.now){this.bends=true;got=other;make=bent;}else this.bends=false;
        }
      }
      // What a shiny side shows is not on it: seen from several places it fits no shape at all, or one far from the outline's.
      // Much print that holds together from picture to picture and still fits no shape is on the object: then it is the
      // room that is measured badly. And a reflection never seems nearer than the side it is seen in.
      // A hundred marks that fit one shape to about a pixel are no reflection, only the outline's distance was a little off.
      const sound=!!got&&got.n>=100&&got.pairs>4&&got.now<1.5*got.n;
      if(got){const torn=got.share<(g.blind?.85:.7);g.adrift=torn&&got.pairs>1&&got.n>=15*got.pairs;g.blind=torn?got.pairs>1&&!g.adrift:got.far>(sound?9:firm?g.blind?1.5:2.5:5)&&(firm||got.t[0]<0||got.n<20);
        // A plain side with all the marks beyond its edge, such as a dark screen above a keyboard: they are on another side.
        if(s.kind==='flat'&&got.aside>(g.blind?.55:.65)){g.blind=true;g.adrift=false;}}
      // A few marks seen through a clear glass must not tilt it.
      // Nor may a few beyond the edge of a plain side that do not even agree, such as those on the back of a chair next to its seat.
      const few=s.kind==='flat'&&(this.outline.round&&got?.n<40||got?.n<100&&got.share<.92&&got.aside>.3);
      // Marks on something round that fit it badly and only when it is bent far: they are on what lies behind the glass.
      this.clearly=s.kind==='round'&&!!got&&!sound&&got.n<60&&(got.share<.7||got.share<.85&&got.far>2);if(this.clearly){g.blind=true;g.adrift=false;}
      const made=got&&!g.blind&&!g.adrift&&!few&&got.share>=.5?make(got.t):s;g.calm=!!got&&!few&&!g.adrift&&got.off<1.5&&got.pairs>1&&got.n>=40;this.better={from:s,map:this.map,count:g.count,made,got};g.settle(n=>seen(made,n));return made;
    }
    /** Whether the print, taken over some frames, has the tapped spot somewhere else than `other`. Trembling print is
     *  still right on average, and a first guess that is far from it is worse. */
    apartFrom(r,other){
      const p=r?.valid&&this.at(r,this.outline.point),q=p&&this.at(other,this.outline.point);
      if(q){const d=[p[0]-q[0],p[1]-q[1]],m=this.mean;this.mean=m?m.map((v,i)=>v+(d[i]-v)*.2):d;}
      const far=!!this.mean&&!!r?.valid&&Math.hypot(...this.mean)>(this.left?.15:.06)*Math.sqrt(this.first.area);this.left=!far;return far;
    }
    /** On faint print the print alone trembles. Its place is then compared with how the picture around it moved. */
    shaky(r){
      if(!r?.valid){this.steps=null;return this.trembles=this.tremble>(this.trembles?.3:1)*TREMBLE;}
      const n=this.follower.n,[x0,y0,x1,y1]=this.outline.box,g=Surface.fromSpec(r.surface),at=[[.3,.3],[.7,.3],[.7,.7],[.3,.7]].map(([a,b])=>{const uv=g.lift(x0+a*(x1-x0),y0+b*(y1-y0),g.start),p=uv&&g.project(uv,r.state);return p&&[p[0],p[1]];}),old=this.steps;
      if(!at.every(Boolean))return this.trembles=this.tremble>(this.trembles?.3:1)*TREMBLE;this.steps={n,at};
      if(old?.n===n-this.beats){const m=this.passed(r);if(m){const off=Math.max(...at.map((p,i)=>{const [x,y]=old.at[i];return Math.hypot(m[0]*x+m[1]*y+m[2]-p[0],m[3]*x+m[4]*y+m[5]-p[1]);}))/Math.sqrt((x1-x0)*(y1-y0));this.tremble+=(Math.min(.1,off)-this.tremble)*.35;}}
      return this.trembles=this.tremble>(this.trembles?.3:1)*TREMBLE;
    }
    /** How the picture around the design was turned, scaled and shifted since the frame before, or null. */
    passed(out){
      const box=this.around(out),f=this.follower;return box&&f?this.drift(new Map(f.live.filter(l=>l.was).map(l=>[l.id,l.was])),box,f.live):null;
    }
    /** A newer map from the mapper. */
    use(map){if(!this.follower)return;if(map.quick){if((this.newer||this.map)?.serial===map.serial)this.follower.use(map);return;}
      if(this.taking){this.follower.use(map);this.newer=map;return;}if(map.shape&&map.shape.home!==this.home)map={...map,shape:null,ask:null};
      // Marks that have held on a flat or gently bent side for a while say more than outlines that a round body also fits, such as those of a pair of shoes.
      const s=map.shape;if(s?.kind==='round'&&!s.alike&&s.board&&!this.body?.rim&&!this.body?.neck&&(this.lies||=this.flatter(s)))map={...map,shape:{...s,kind:'flat',data:s.board,rough:false}};
      const from=this.map;
      // A shadow that crosses a seat can look like the side of something round.
      if(this.wraps(map,from))map={...map,shape:map.shape.board?{...map.shape,kind:'flat',data:map.shape.board,rough:false}:from.shape};
      this.follower.use(map);if(this.denies(map))map={...map,shape:from?.serial===map.serial&&from.shape&&!this.denies({...map,shape:from.shape})?from.shape:null};
      if(this.map&&this.map.serial!==map.serial){this.moved=false;this.apart=0;this.agreed=0;}this.map=map;if(this.outdone(map))this.map=map={...map,shape:null};
      // Square bottles have necks too. Then much print fits the flat side far better than anything round.
      else if(this.body?.neck&&!this.body.rim&&map.shape?.kind==='flat'&&this.duel?.n>=60&&this.duel.m>=60&&this.duel.body>1.6*this.duel.other){this.map=map={...map,shape:{...map.shape,rough:false}};this.body=null;this.drum=this.board=null;}
      if(map.shape?.edge)this.cut(map.shape.edge);if(map.shape?.unlike&&this.body){this.body=this.maybe=this.rim=null;this.drum=null;}if(map.ask&&this.waiting.length<4)this.waiting.push(map.ask);this.settleLean();}
    /** Whether a design on show on a flat side would be wrapped round something that was seen from a few sides only. */
    wraps(map,from){const s=map.shape;return s?.kind==='round'&&s.views<LOOKS&&!s.firm&&!this.body&&!!this.ready&&!!this.out?.valid&&this.out.surface?.kind!=='cylinder'&&from?.shape?.kind==='flat'&&from.serial===map.serial;}
    /** The object has an edge, and only the tapped side of it carries the design. */
    cut(line){
      this.grip?.beside(line);if(!this.mask)return;const {mask,width}=this.mask,k=width/this.size.width,[a,b,c]=line,side=mask.slice();let all=0,off=0;
      for(let i=0;i<side.length;i++)if(side[i]){all++;if(a*(i%width)/k+b*Math.floor(i/width)/k+c<0){side[i]=0;off++;}}
      // Only a strip along the border, or four corners that were measured to be square: they are those of the tapped side.
      if(this.outline.quad&&(off<.15*all||this.fit?.extra?.ratio&&off<.4*all))return;this.mask.side=side;this.mask.cut=true;this.outline={...this.outline,quad:null};
    }
    /** Whether a shape would put the design somewhere else altogether than where the object's own marks have it now. */
    denies(map){
      const s=map.shape,c=this.follower.camera,g=this.grip;if(!s||s.firm||!c||!this.first||!this.out?.valid||!this.out.grip||!g||g.blind||g.info?.n<12)return false;
      const r=place({...this.size,f:map.f},s,s.camera,c),p=r?.state&&this.at(r,this.outline.point),q=this.at(this.out,this.outline.point);return !!p&&!!q&&Math.hypot(p[0]-q[0],p[1]-q[1])>.4*Math.sqrt(this.first.area);
    }
    /** Whether the marks on the object fit the round body it had from the first outline far better than this new shape. */
    outdone(map){
      const s=map.shape,g=this.grip;if(!s||!g||!this.body||s.firm||!this.follower.camera||g.matches.length<3)return false;
      this.trying=true;const board=this.guess()&&this.board;this.trying=false;if(board?.kind!=='round')return false;
      const a=this.fitness(board),b=this.fitness(s);this.duel=a&&b&&{n:a.n,m:b.n,body:a.now,other:b.now,kind:s.kind};return !!a&&a.n>=40&&a.share>.8&&(!b||a.now<((this.body.rim||this.body.neck)&&s.kind==='flat'?1.6:.7)*b.now);
    }
    /** Whether the marks under the design have shown a side much flatter than the round body of `s` would have there. */
    flatter(s){
      const g=this.grip,o=this.out?.surface,c=s.camera;if(this.map?.shape?.kind!=='flat'||!g?.calm||g.blind||g.adrift||this.steadily<10||o?.kind!=='sheet'||!c)return false;
      const P=s.data.P,far=c[6]*P[0]+c[7]*P[1]+c[8]*P[2]+c[11],R=s.data.r*this.map.f/far,x=c[0]*s.data.d[0]+c[1]*s.data.d[1]+c[2]*s.data.d[2],y=c[3]*s.data.d[0]+c[4]*s.data.d[1]+c[5]*s.data.d[2],l=Math.hypot(x,y)||1,u=-y/l,v=x/l,b=o.bend;
      const bow=-(b[2]*u*u+b[3]*u*v+b[4]*v*v),due=o.reach**2/(2*R*o.focal);return bow<.4*due;
    }
    /** The key frame to outline next, {n,point}, or null. Until the shape is known this is the newest one:
     *  its outline shows where a plain object is now, and later gives the shape. Every one must be answered
     *  with outlined() before the next is asked for. */
    ask(){
      if(!this.outline||this.taking||this.asking)return null;const next=this.waiting.shift();if(next){this.asking=true;return next;}
      const key=this.follower.keys.at(-1),away=!this.follower.camera&&this.follower.lost>8;if(this.map?.shape&&!this.map.shape.rough&&!away&&!(key?.n>this.asked+(this.body?CHECK:2*CHECK)&&(this.body||!(this.follower.n-this.gripped<CHECK)))||!key||key.n<=Math.max(this.asked,this.home))return null;
      // Lost altogether: look where it was last.
      const m=this.carry(key.n)||this.where;if(!m)return null;const [x,y]=this.outline.point,p=[(m[0]*x+m[1]*y+m[2])/this.size.width,(m[3]*x+m[4]*y+m[5])/this.size.height];
      if(p.some(v=>v<.06||v>.94))return null;this.asked=key.n;this.asking=true;return {n:key.n,point:{x:p[0],y:p[1]}};
    }
    /** Whether a spot of the picture is off an outline that takes in the lines above and below it, or nearly so. */
    beside([x,y],mask,wide){
      const k=wide/this.size.width,j=Math.round(y*k),i=Math.round(x*k),tall=mask.length/wide;if(j<0||j>=tall)return false;let lo=-1,hi=-1;for(let q=0;q<wide;q++)if(mask[j*wide+q]>0){if(lo<0)lo=q;hi=q;}
      return lo>=0&&hi-lo>.02*wide&&(i<lo+.1*(hi-lo)||i>hi-.1*(hi-lo));
    }
    /** Whether what was outlined after a loss is as light and dark as the tapped object. Beside it may stand another. */
    alike(n,mask,wide){
      const now=this.shades(this.follower.keys.find(k=>k.n===n)?.image,mask,wide);if(!now||!this.tones)return true;
      const off=this.tones.map((v,i)=>now[i]-v),mid=off.reduce((s,v)=>s+v,0)/off.length;          // the phone may have changed its exposure
      return Math.abs(mid)<45&&off.reduce((s,v)=>s+Math.abs(v-mid),0)/off.length+.35*Math.abs(mid)<22;
    }
    /** Nine steps from the darkest to the lightest grey inside an outline, or null. */
    shades(image,mask,wide){
      if(!image)return null;const high=mask.length/wide,v=[],step=Math.max(1,Math.round(Math.sqrt(mask.length/2e4)));
      for(let y=0;y<high;y+=step)for(let x=0;x<wide;x+=step)if(mask[y*wide+x])v.push(image.ucharPtr(Math.min(image.rows-1,(y+.5)*image.rows/high|0),Math.min(image.cols-1,(x+.5)*image.cols/wide|0))[0]);
      if(v.length<40)return null;v.sort((a,b)=>a-b);return [.1,.2,.3,.4,.5,.6,.7,.8,.9].map(q=>v[v.length*q|0]);
    }
    /** The outline asked for. `mask` is null when none was found. */
    outlined({n,mask,wide}){
      this.asking=false;if(!mask||!this.outline||this.taking)return;
      if(this.body?.neck){const m=this.carry(n)||this.where,[x,y]=this.outline.point,k=wide/this.size.width,clean=m&&bottled(mask,wide,[(m[0]*x+m[1]*y+m[2])*k,(m[3]*x+m[4]*y+m[5])*k]);if(clean)mask=clean;}
      // What the tapped picture left open, two later ones in a row can settle.
      if(this.maybe&&!this.body&&this.out?.by!=='print'){const like=roundness(this.cv,mask,wide,this.size.width);if(like){this.votes=like.sure>.8||like.rim?.sure?this.votes+1:0;if(this.votes>1){this.body=this.maybe;this.drum=null;}}}
      // On a flat side the design turns away with the side. When it leaves the outline sideways instead, twice in a row, the thing is round.
      if(this.maybe&&!this.body&&this.shown?.has(n)&&this.first&&!this.first.cut){const beside=this.beside(this.shown.get(n),mask,wide);this.votesOff=beside?(this.votesOff||0)+1:0;if(this.votesOff>1){this.body=this.maybe;this.drum=null;}}
      const m=this.carry(n)||this.where,sure=!!this.carry(n),now=this.heft({mask,width:wide}),was=this.first;
      // Twice in a row clear of the object: a design hanging in the air is worse than none. It is shown again once an outline has it within.
      const end=this.ended?.get(n);if(end&&now&&was&&!now.cut){const off=this.away(end,mask,wide),size=Math.sqrt(now.area);if(off<.02*size)this.aloof=0;else if(off>.1*size&&now.area>.3*was.area&&now.area<3*was.area&&this.alike(n,mask,wide))this.aloof++;}
      if(m&&now&&was){
        // Keep the turn from the surroundings and take size and place from the outline.
        if(!sure){const s=Math.sqrt(was.area)*Math.hypot(m[0],m[3]),x=m[0]*was.x+m[1]*was.y+m[2],y=m[3]*was.x+m[4]*was.y+m[5];if(Math.hypot(now.x-x,now.y-y)>.8*s||now.cut||!this.alike(n,mask,wide))return;}
        // Another cup beside this one: elsewhere than the surroundings say, and lighter or darker.
        else if(!now.cut&&!was.cut&&Math.hypot(now.x-m[0]*was.x-m[1]*was.y-m[2],now.y-m[3]*was.x-m[4]*was.y-m[5])>.4*Math.sqrt(was.area)*Math.hypot(m[0],m[3])&&!this.alike(n,mask,wide))return;
        const newer=n>=this.anchor.n,k=Math.sqrt(now.area/was.area),stands=this.body&&!now.cut&&roundness(this.cv,mask,wide,this.size.width),b=this.body?.axis;
        // Something round shows by itself how it stands. What lies far behind it turns differently.
        const turn=stands?.sure>.4?Math.atan2(b[0]*stands.axis[1]-b[1]*stands.axis[0],b[0]*stands.axis[0]+b[1]*stands.axis[1]):Math.atan2(m[3],m[0]),like=k/Math.hypot(m[0],m[3]);
        // Its sides say where it is, whatever handle or shadow the outline took in.
        const wide2=q=>Math.hypot(q.left[0]-q.right[0],q.left[1]-q.right[1]),both=stands?.sure>.4&&stands.rim?.sure&&this.body.rim?.sure;
        const z=stands?.sure>.6?wide2(stands)/wide2(this.body):0,long=z&&Math.exp(stands.x[6]-this.body.x[6]),fair=z/k>.8&&z/k<1.25&&!was.cut&&long>.6&&long<1.2;    // an outline that takes in the foot of a glass, or half of it, says nothing
        const span=.1*Math.sqrt(now.area),holds=m=>{const [x,y]=this.outline.point;return this.away([m[0]*x+m[1]*y+m[2],m[3]*x+m[4]*y+m[5]],mask,wide)<span;};
        const sides=()=>{
          const from=both?this.body.rim.at:this.body.low,to=both?stands.rim.at:stands.low,c=z*Math.cos(turn),q=z*Math.sin(turn);
          return [c,-q,to[0]-c*from[0]+q*from[1],q,c,to[1]-q*from[0]-c*from[1]];
        },sided=fair&&newer?sides():null;
        if(sided&&holds(sided)){this.anchor={n,fixed:true,lean:both?stands.tilt-(this.body.read??this.body.tilt):0,m:sided};this.origin=null;}
        else if(newer&&like>.6&&like<1.6&&!now.cut&&!was.cut){const c=k*Math.cos(turn),q=k*Math.sin(turn);this.anchor={n,m:[c,-q,now.x-c*was.x+q*was.y,q,c,now.y-q*was.x-c*was.y]};this.origin=null;}
        // Cut off by the edge of the picture, an outline does not say how large the object is, but the spot still lies within it.
        else if(newer&&sure&&(was.cut||now.cut)&&this.alike(n,mask,wide)){
          const [x,y]=this.outline.point,at=[m[0]*x+m[1]*y+m[2],m[3]*x+m[4]*y+m[5]],to=this.nearest(at,mask,wide),d=to?[to[0]-at[0],to[1]-at[1]]:null,l=d&&Math.hypot(...d);
          if(d&&l<Math.sqrt(was.area)){const k=l>span?1-span/l:0;this.anchor={n,part:true,m:[m[0],m[1],m[2]+k*d[0],m[3],m[4],m[5]+k*d[1]]};this.origin=null;}
        }
        else if(!(like>.5&&like<2)&&!now.cut)return;       // something else was outlined
        if(this.anchor.n===n)this.anchor.seen={mask,wide,span};
        // The measured place lies within the outline and the drawing does not: it was carried off by what is around the object.
        const at=this.drew?.get(n);if(at&&!now.cut&&this.anchor.n===n&&this.away(at.p,mask,wide)<.3*span){
          if(this.away(at.q,mask,wide)>span){if(!this.loose){this.loosened=(this.loosened||0)+1;this.loose=n;}}
          else if(this.loose&&this.loosened<2&&n>this.loose+30)this.loose=0;
        }
        if(this.tried?.has(n)&&!now.cut&&this.anchor.n===n){this.outside=this.away(this.tried.get(n),mask,wide)>1.5*span?(this.outside||0)+1:0;if(!this.outside)this.agrees=n;
          // Bent so that it leaves the object: the marks were on what is seen through it.
          else if(this.bends&&this.map?.shape?.kind==='round'){this.unbent=true;this.bends=false;this.better=null;}}
      }
      this.send({type:'outline',n,mask,wide});
    }
    /** Middle and area of an outline, in camera pixels, and whether the picture cuts it off. */
    heft({mask,width}){
      const k=this.size.width/width,tall=mask.length/width;let a=0,x=0,y=0,cut=false;for(let i=0;i<tall;i+=2)for(let j=0;j<width;j+=2)if(mask[i*width+j]>0){a++;x+=j;y+=i;if(i<4||j<4||i>tall-5||j>width-5)cut=true;}
      return a?{area:a*4*k*k,x:x/a*k,y:y/a*k,cut}:null;
    }
    /** Where the room says the design is, or null. */
    scene(){
      const s=this.map?.shape,c=this.follower.camera;if(!s||!c||this.moved)return null;
      const made=place({...this.size,f:this.map.f},this.improve(this.settled(s)),s.camera,c);if(!made)return null;
      // Few sides seen: a body that leans quite another way than all else says is not measured yet.
      const lean=this.body?.stood?this.body.tilt:this.leant,odd=s.kind==='round'&&s.views<5&&lean!=null&&made.surface.kind==='cylinder'&&Math.abs(Math.asin(Math.max(-1,Math.min(1,made.start[7])))-lean)>.3;
      // Bowls and cups have no flat side.
      const flat=s.kind==='flat'&&!!this.body&&!this.grip?.calm;return {...made,rough:s.rough||odd||flat,hidden:!made.state};
    }
    /** The flat side the room found, moved nearer or farther when the print clearly went another way: on a chair
     *  the seat can win over the back that was tapped. */
    settled(s){
      if(s.kind!=='flat'||!this.outline||this.traced.length<4)return s;if(this.sat?.shape===s&&this.sat.count===this.traced.length)return this.sat.made;
      const size={...this.size,f:this.map.f},seen=this.traced.filter(q=>q.camera&&q.serial===this.map.serial),e=eye(s.camera),v=beam(size,s.camera,this.outline.point),{n,d}=s.data,on=dot(n,v),far=(d-dot(n,e))/on;let made=s;
      if(seen.length>3&&far>0){
        const miss=t=>{const X=v.map((q,i)=>e[i]+q*t);return median(seen.map(q=>{const p=spot(size,q.camera,X);return p?Math.hypot(p[0]-q.at[0],p[1]-q.at[1]):1e3;}));},was=miss(far);
        if(was>.05*Math.sqrt(this.first.area)){let best=.35*was,at=null;for(let i=-40;i<=40;i++){const t=far*Math.exp(i*.03),m=miss(t);if(m<best){best=m;at=t;}}if(at)made={...s,data:{...s.data,d:dot(n,e)+at*on}};}
      }
      this.sat={shape:s,count:this.traced.length,made};return made;
    }
    choose(r,room=this.scene()){
      this.watchHand(r,room);this.trace(r);if(this.moved)return r?.valid?{...r,by:'print'}:this.answer(null,'searching');
      // The print leads from the first moment, when the lean was only a guess. With a better one its surface is wrong.
      const bent=this.body?.stood&&r?.valid&&r.surface.kind==='cylinder'&&Math.abs(Math.asin(Math.max(-1,Math.min(1,r.surface.start[7])))-this.body.tilt)>.1;
      if(this.wayward>3)this.traced=[];if(this.grip?.blind&&(room?.state||this.clearly&&this.map&&this.follower.camera&&this.guess()?.state)||this.wayward>3&&(this.map?this.follower.camera:this.carry()))r=null;
      // The print follows the shape guessed at the tap. Once the marks have measured a better one, it does not lead again.
      if(r&&this.gauged()){const other=room?.state&&!room.rough?room:this.map&&this.follower.camera?this.guess():null;if(other?.state)r=null;}
      if(this.shaky(r)||bent){const other=room?.state&&!room.rough?room:this.map&&this.follower.camera?this.guess():null;if(other?.state&&!this.apartFrom(r,other))r=null;}
      if(room&&!room.rough&&r?.valid&&this.agreed<AGREED&&this.map.shape.views<5&&!this.map.shape.sure){
        // The print is right while it lasts. The room takes over once both say the same,
        // or once the object's shape is known from many sides.
        const a=this.at(r,this.outline.point),b=room.state&&this.at({surface:room.surface,state:room.state},this.outline.point),box=this.outline.box;
        const near=a&&b&&Math.hypot(a[0]-b[0],a[1]-b[1])<.03*Math.min(box[2]-box[0],box[3]-box[1]);this.agreed=near?this.agreed+1:0;this.parted=near?Math.max(0,this.parted-1):Math.min(40,this.parted+1);if(this.parted>7)this.wayward=30;
        // What is seen in a shiny side moves on its own: a print that keeps leaving the object is such a reflection.
        // Print that was let go a while ago does not come back against the room.
        const gone=this.printed!==undefined&&this.follower.n-this.printed>10&&room.state&&!near;
        if(this.agreed<AGREED&&this.parted<8&&!gone&&!(this.body&&r.surface.kind==='plane'))return {...r,by:'print'};
      }
      if(room&&!room.rough){
        // The outline shows best where something round is, the room how far it has turned. Where the look of the object has
        // just agreed with the room, one poor outline says nothing.
        const strayed=this.known()?null:this.strayed(room);if(this.weighed!==this.anchor.n&&this.anchor.fixed){this.weighed=this.anchor.n;this.astray=strayed?(this.astray||0)+1:0;}if(strayed&&this.astray>(this.follower.n-this.gripped<20?2:this.follower.agree<.7?0:1)){const state=turnedLike(strayed.state,room.surface.kind==='cylinder'?room.state:strayed.state);if(!room.hidden)return this.answer(state,'tracking',{surface:strayed.surface},'nearby');}
        if(room.hidden)return this.answer(null,'turned-away',room);
        return this.answer(room.state,'tracking',room,'room');
      }
      if(r?.valid&&!(this.body&&r.surface.kind==='plane'))return {...r,by:'print'};
      const board=this.map&&(!this.map.shape||this.map.shape.rough)&&this.follower.camera?this.guess():null;
      // A flat side that fits its print well is better than a guess that the newest outline speaks against.
      if(room?.state&&this.fitting()&&!(board?.state&&!this.strays(board)&&this.inside(this.board)))return this.answer(room.state,'tracking',room,'rough');
      if(board?.state&&!this.strays(board)){this.doubt=0;return this.answer(board.state,'tracking',board,'guess');}
      // One doubtful picture must not throw a design about that has been standing well.
      const shaken=this.out?.valid&&(this.out.by==='guess'||this.doubt)&&(this.doubt=(this.doubt||0)+1)<8;
      const on=(shaken||!this.follower.camera)&&this.coast();if(on)return this.answer(on.state,'tracking',on,'coast');
      const m=(!this.map?.shape||this.map.shape.rough||room?.rough||!this.follower.camera)&&(this.body?this.held():this.carry());if(m){this.where=m;const s=this.standing(m);
        // How far it had turned stays known when its place no longer fits.
        const as=s&&[room,board,this.out?.valid&&this.out].find(q=>q?.state&&q.surface?.kind==='cylinder');if(as)s.state=turnedLike(s.state,as.state.slice(0,12));
        return s?this.answer(s.state,'tracking',s,'nearby'):this.answer([...m,0,0,1],'tracking',{surface:{kind:'plane',...this.size}},'nearby');}
      if(room?.state)return this.answer(room.state,'tracking',room,'rough');
      if(r?.valid)return {...r,by:'print'};
      return this.answer(null,'searching');
    }
    /** Whether the marks on the object have agreed from many sides on the shape it is drawn on. */
    gauged(){const g=this.grip,got=this.better?.got;return !!g?.calm&&!g.blind&&!g.adrift&&got?.n>=40&&got.share>.9&&got.now<1.2*got.n&&this.follower.agree>.5;}
    known(){const g=this.grip,got=this.better?.got;return !!g?.calm&&!g.blind&&!g.adrift&&got?.pairs>4&&got.n>=60&&got.share>.9&&this.follower.agree>.6;}
    /** The tapped spot has to lie within every newer outline of the object. A place that does not is wrong, whatever it
     *  rests on, and until it does again the design goes by the newest outline itself. */
    checked(out){
      const p=out.valid&&out.by!=='nearby'&&this.at(out,this.outline.point);if(p&&this.keyed!==null){(this.tried||=new Map()).set(this.keyed,p);if(this.tried.size>12)this.tried.delete(this.tried.keys().next().value);}
      if(!out.valid||out.by==='nearby'||this.anchor.n===this.home)return out;const m=this.held(),[x,y]=this.outline.point;if(!m)return out;
      // A whole object away from where the newest outline went, or on a body that does not even hold the tapped spot, there
      // is no need to wait for the next one. Seen from above, an outline shrinks towards its middle: a spot within it is fine.
      const lost=!p||this.agrees!==this.anchor.n&&Math.hypot(p[0]-m[0]*x-m[1]*y-m[2],p[1]-m[3]*x-m[4]*y-m[5])>.8*Math.sqrt(this.first.area)*Math.hypot(m[0],m[3])&&this.follower.n-this.anchor.n<40;
      // Where the object's own look has agreed from many sides, it is the outline that is wrong, one of only the lens for example.
      const known=(out.by==='room'||out.by==='guess')&&this.known();
      if(!lost&&(this.outside||0)<=(known?3:0))return out;
      // Measured round from several sides, it turns as the outlines alone do not show.
      const h=this.map?.shape;if(p&&out.by==='room'&&out.surface.kind==='cylinder'&&h?.kind==='round'&&!h.rough&&(this.body?h.views>4&&h.notes.round[2]>.3:h.views>1))return out;
      // Gone round by half a right angle, a spot that leaves the outline is on a side that can't be seen any more.
      if(!lost&&this.gone()>.8)return this.answer(null,'turned-away',out);
      const s=this.body?this.standing(m):null;if(this.body&&!s)return out;if(s&&out.surface.kind==='cylinder'&&this.map?.shape?.kind==='round'&&!this.map.shape.rough)s.state=turnedLike(s.state,out.state.slice(0,12));
      return s?this.answer(s.state,'tracking',s,'nearby'):this.answer([...m,0,0,1],'tracking',{surface:{kind:'plane',...this.size}},'nearby');
    }
    /** Whether the shape is a flat side that fits the print of the object well, and has the tapped spot within the newest outline. */
    fitting(){const h=this.map?.shape;return h?.kind==='flat'&&!h.unlike&&!h.notes.round&&h.notes.flat>.8&&h.notes.inside>=30&&this.inside(h);}
    /** Whether a shape has the tapped spot within the newest outline. */
    inside(shape){
      const {n,seen}=this.anchor;if(!seen)return true;
      const to=this.follower.keys.find(k=>k.n===n)?.camera,s=to&&place({...this.size,f:this.map.f},shape,shape.camera,to),p=s?.state&&this.at(s,this.outline.point);return !!p&&this.away(p,seen.mask,seen.wide)<seen.span;
    }
    /** How far the camera has gone round the tapped spot, in radians, or 0 when that is not known. */
    gone(){
      const s=this.map?.shape||this.board,c=this.follower.camera;if(!s||!c||!this.map)return 0;
      const e=eye(s.camera),v=beam({...this.size,f:this.map.f},s.camera,this.outline.point),{n,d,P}=s.data,X=n?v.map((q,i)=>e[i]+q*(d-dot(n,e))/dot(n,v)):P||s.middle;if(!X)return 0;
      const a=unit(e.map((q,i)=>q-X[i])),b=unit(eye(c).map((q,i)=>q-X[i]));return Math.acos(Math.max(-1,Math.min(1,dot(a,b))));
    }
    /** The place of an outline that is nearest to a spot of the picture, in camera pixels, or null. */
    nearest([x,y],mask,wide){
      const k=this.size.width/wide,tall=mask.length/wide;let best=1/0,at=null;for(let i=0;i<tall;i+=2)for(let j=0;j<wide;j+=2)if(mask[i*wide+j]>0){const d=(j*k-x)**2+(i*k-y)**2;if(d<best){best=d;at=[j*k,i*k];}}
      return at;
    }
    away(p,mask,wide){const at=this.nearest(p,mask,wide);return at?Math.hypot(at[0]-p[0],at[1]-p[1]):1/0;}
    /** Where the newest outline has a round thing, when that is somewhere else than `board` says. Else null. */
    strayed(board){
      if(!board.state||!this.body||!this.anchor.fixed||this.follower.sees()>=60&&this.follower.agree>.8||this.follower.n-this.anchor.n>40)return null;
      const at=this.standing();if(!at)return null;
      // Compare the middle of the object at the height that was tapped.
      const spot=({surface,state:s})=>{const g=Surface.fromSpec(surface),h=g.lift(...this.outline.point,g.start)?.[1]||0,z=s[7]*h+s[11];return {x:g.f*(s[1]*h+s[9])/z,y:g.f*(s[4]*h+s[10])/z,r:g.f*g.radius/z};};
      const side=board.surface.kind!=='cylinder',flat=side&&this.at(board,this.outline.point);if(side&&!flat)return null;
      const a=spot(at),b=side?{x:flat[0]-this.size.width/2,y:flat[1]-this.size.height/2,r:a.r}:spot(board),d=at.state,x=a.x-b.x,y=a.y-b.y,l=Math.hypot(d[1],d[4]),u=[d[1]/l,d[4]/l];
      return Math.abs(x*u[1]-y*u[0])>(side?1.2:.45)*a.r||Math.abs(x*u[0]+y*u[1])>(side?1.2:.6)*a.r||b.r>1.5*a.r||b.r<.65*a.r?at:null;
    }
    /** Like carry(), but on a bare background too few corners are left at times: then where it just was. */
    held(){
      const m=this.carry(),n=this.follower.n;if(m){this.last={m,n};return m;}
      if(this.anchor.fixed&&n-this.anchor.n<8)return this.anchor.m;return this.last&&this.last.n>=this.home&&n-this.last.n<8?this.last.m:null;
    }
    /** Something round as its newest outline has it, or null. */
    standing(m=this.held()){
      const drum=m&&this.barrel(),s=drum&&this.within(drum,rolled(drum,m,this.size),m);if(!s)return null;const lean=this.anchor.lean,rim=this.body.rim,h=lean&&rim&&drum.lift(...rim.at,drum.start)?.[1];
      const plain={surface:drum.spec,state:s};if(h===undefined||!lean)return plain;
      // The spot goes up or down a little as it leans. When it goes far, what looked like a rim was something else.
      const tipped={surface:drum.spec,state:leaned(s,drum.radius,h,lean)},a=this.at(plain,this.outline.point),b=this.at(tipped,this.outline.point);
      return a&&b&&Math.hypot(a[0]-b[0],a[1]-b[1])<.2*Math.sqrt(this.first.area)*Math.hypot(m[0],m[3])?tipped:plain;
    }
    /** The place `s` of a round body, moved so that the tapped spot stays about where the outline has it. A shoe that looked
     *  round comes out as a body of quite another size, and its near side runs off as the camera comes closer. */
    within(drum,s,m){
      const [x,y]=this.outline.point,p=this.at({surface:drum.spec,state:s},[x,y]);if(!p)return s;
      const d=[m[0]*x+m[1]*y+m[2]-p[0],m[3]*x+m[4]*y+m[5]-p[1]],l=Math.hypot(...d),most=.12*Math.sqrt(this.first.area)*Math.hypot(m[0],m[3]);if(l<=most)return s;
      const k=(1-most/l)*s[11]/drum.f;return [...s.slice(0,9),s[9]+d[0]*k,s[10]+d[1]*k,s[11]];
    }
    /** Right after the tap nothing has shown yet where the object is by now. A guess far from where the picture
     *  around it went is wrong: the few points it rests on are not on the object. */
    strays(board){
      if(!this.known()&&this.strayed(board))return true;
      if(this.anchor.n!==this.home||!this.first)return false;const m=this.carry(),[x,y]=this.outline.point,p=m&&this.at(board,[x,y]);
      return !!p&&Math.hypot(p[0]-m[0]*x-m[1]*y-m[2],p[1]-m[3]*x-m[4]*y-m[5])>.35*Math.sqrt(this.first.area);
    }
    /** How far something round leans away in the tapped picture, from the table it stands on, or null. The table is
     *  often known before the tap. One outline can be 30 degrees out, and the design then starts out squashed. */
    stance({mask,width},round){
      const c=this.follower.keys.find(k=>k.n===this.home)?.camera||(this.stood?.serial===this.map?.serial?this.stood?.camera:null);if(!c||!this.map)return null;
      const size={...this.size,f:this.map.f},k=size.width/width,b=[1e9,1e9,-1e9,-1e9],spots=[],near=[];for(let i=0;i<mask.length;i++)if(mask[i]>0){const x=i%width*k,y=Math.floor(i/width)*k;b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.max(b[2],x);b[3]=Math.max(b[3],y);}
      const span=b[2]-b[0],foot=[(b[0]+b[2])/2,b[3]];
      for(const X of this.map.X.values()){
        const p=spot(size,c,X);if(!p||p[0]<0||p[1]<0||p[0]>=size.width||p[1]>=size.height)continue;const q=see(c,X);if(p[0]>b[0]-.3*span&&p[0]<b[2]+.3*span&&p[1]>b[1])near.push(q[2]);
        if(p[1]>b[1]+.5*(b[3]-b[1])&&!(mask[Math.min(mask.length/width-1,Math.round(p[1]/k))*width+Math.min(width-1,Math.round(p[0]/k))]>0))spots.push({q,w:1/(1+((p[0]-foot[0])**2+(p[1]-foot[1])**2)/(1.5*span)**2)});
      }
      if(spots.length<25||near.length<5)return null;spots.sort((x,y)=>y.w-x.w).splice(200);
      // The table is square to the axis, so only its lean and its height are open. Most corners near the foot lie on it.
      const reach=.02*median(near),[u,v]=round.axis,all=spots.reduce((s,x)=>s+x.w,0),found=[];
      for(let t=.08;t<1.4;t+=.044){
        const y=Math.cos(t),z=Math.sin(t),h=spots.map(({q,w})=>[(u*q[0]+v*q[1])*y+q[2]*z,w]).sort((x,y)=>x[0]-y[0]);let most=0,from=0;
        for(const [d] of h){while(h[from][0]<d-reach)from++;let s=0;for(let i=from;i<h.length&&h[i][0]<d+reach;i++)s+=h[i][1]*(1-((h[i][0]-d)/reach)**2);if(s>most)most=s;}found.push([most/all,t]);
      }
      found.sort((x,y)=>y[0]-x[0]);const [best,lean]=found[0],next=found.find(q=>Math.abs(q[1]-lean)>.21)[0];return best>.25&&best>1.5*next?lean:null;
    }
    /** Something round that stands on the floor or the table, with its axis square to that. Null when up is not known, or
     *  when it does not seem to stand. */
    straight(round){
      const c=this.follower.keys.find(k=>k.n===this.home)?.camera||(this.stood?.serial===this.map?.serial?this.stood?.camera:null),up=c&&this.map&&this.upward(c);if(!up)return null;
      const {axis:[a,b],tilt,left,right}=round,down=up.map(v=>-v);if(dot(down,[a*Math.cos(tilt),b*Math.cos(tilt),Math.sin(tilt)])<.86)return null;
      const x=(left[0]+right[0])/2,y=(left[1]+right[1])/2,half=Math.hypot(right[0]-left[0],right[1]-left[1])/2,f=this.map.f,u=down[0]-(x-this.size.width/2)/f*down[2],v=down[1]-(y-this.size.height/2)/f*down[2],l=Math.hypot(u,v);if(!(l>.3))return null;
      const axis=[down[0],down[1]].map(q=>q/Math.hypot(down[0],down[1])),lean=Math.asin(Math.max(-1,Math.min(1,down[2])));return lean>1.35?null:{...round,axis,left:[x-half*v/l,y+half*u/l],right:[x+half*v/l,y-half*u/l],read:round.read??tilt,tilt:lean,stood:true};
    }
    /** Read the lean again from a newer map, until the shape itself is measured. */
    settleLean(){
      if(!this.body||!this.mask||this.map.shape&&!this.map.shape.rough||this.body.stood)return;const upright=this.straight(this.body);if(upright){this.body=upright;this.drum=this.board=null;return;}const t=this.stance(this.mask,this.body);if(t===null)return;
      this.body={...this.body,read:this.body.read??this.body.tilt,tilt:t,stood:true};this.drum=this.board=null;
    }
    /** The body of something that looks round, as far as one picture shows it, or null. */
    barrel(tilt=null){
      const b=this.body;if(!b)return null;const focal=this.map?.f||Surface.FOCAL*Math.max(this.size.width,this.size.height);
      if(tilt!==null)return Surface.cylinderFrom({...this.size,...b,tilt,focal});
      if(this.drum?.f!==focal)this.drum=Surface.cylinderFrom({...this.size,...b,focal});return this.drum;
    }
    /** How far a round thing leans away in the tapped picture, from the flat side that fits its print best. One
     *  outline can be far out: a dark or clear bottom looks more bowed than it is. Null without enough print. */
    leaning(c){
      if(this.body?.stood)return this.body.tilt;const s=this.map.shape;if(!this.body||s?.kind!=='flat'||!(s.notes.inside>=30&&s.notes.known&&s.notes.flat>.5))return null;
      const n=s.data.n,[x,y,z]=[0,1,2].map(i=>c[i*3]*n[0]+c[i*3+1]*n[1]+c[i*3+2]*n[2]),[a,b]=this.body.axis;return Math.abs(z)<.3?null:.5*this.body.tilt+.5*Math.max(-.3,Math.min(1.02,Math.atan(-(a*x+b*y)/z)));
    }
    /** Remember where the print had the tapped spot, for when the print is lost. */
    trace(r){
      const f=this.follower;if(!r?.valid||!f||this.traced.at(-1)?.n===f.n)return;
      const at=this.at(r,this.outline.point);if(at)this.traced=[...this.traced,{n:f.n,at,map:this.map,serial:this.map?.serial,camera:f.camera}].slice(-90);
    }
    /** Correct how far away the object is: at the right distance it moves with its print, as long as that was seen,
     *  and with the newest outline of it. */
    nearer(c,depth){
      const {n,m,part}=this.anchor,to=n!==this.home&&!part&&this.follower.keys.find(k=>k.n===n)?.camera,seen=this.traced.map(q=>({at:q.at,camera:this.follower.keys.find(k=>k.n===q.n)?.camera||(q.map===this.map?q.camera:null)})).filter(q=>q.camera),serial=this.map.serial;
      if(seen.length>3){const d=this.traceable(c,depth,seen);
        // What shows through a clear glass moves like the table behind it, and leaves the outline of the glass.
        const {area,x,y}=this.first,size={...this.size,f:this.map.f},e=eye(c),p=to&&this.anchor.fixed&&spot(size,to,beam(size,c,[x,y]).map((q,i)=>e[i]+q*d)),aside=p?Math.hypot(p[0]-m[0]*x-m[1]*y-m[2],p[1]-m[3]*x-m[4]*y-m[5])/(Math.sqrt(area)*Math.max(1,Math.hypot(m[0],m[3]))):0;
        if(aside>.25){this.traced=[];this.scale=null;}else{this.scale={serial,by:d/depth};return {depth:d,off:0,traced:true};}}
      if(this.scale?.serial===serial){depth*=this.scale.by;if(!to)return {depth,off:0,traced:true};}
      if(!to)return {depth,off:0};
      const {area,x,y}=this.first,size={...this.size,f:this.map.f},e=eye(c),v=beam(size,c,[x,y]),at=[m[0]*x+m[1]*y+m[2],m[3]*x+m[4]*y+m[5]],grown=Math.log(Math.hypot(m[0],m[3])),span=Math.sqrt(area);let best=1/0,out={depth,off:0};
      for(let i=-14;i<=14;i++){
        const far=depth*Math.exp(i*.05),X=v.map((q,i)=>e[i]+q*far),p=spot(size,to,X);if(!p)continue;
        const off=((p[0]-at[0])**2+(p[1]-at[1])**2)/(.03*span)**2+((Math.log(far/gap(X,eye(to)))-grown)/.05)**2+(i*.05/.5)**2;if(off<best){best=off;out={depth:far,off:Math.hypot(p[0]-at[0],p[1]-at[1])/Math.max(span,span*Math.exp(grown))};}
      }
      return out;
    }
    traceable(c,depth,seen){
      const size={...this.size,f:this.map.f},e=eye(c),v=beam(size,c,this.outline.point),span=.03*Math.sqrt(this.first.area);let best=1/0,out=depth;
      for(let i=-24;i<=24;i++){
        const far=depth*Math.exp(i*.03),X=v.map((q,j)=>e[j]+q*far);let off=(i*.03/.5)**2;for(const q of seen){const p=spot(size,q.camera,X);off+=p?Math.min(9,((p[0]-q.at[0])**2+(p[1]-q.at[1])**2)/span**2):9;}
        if(off<best){best=off;out=far;}
      }
      return out;
    }
    /** Until the shape is measured: a board that faces the person, as far away as the points on the object. */
    guess(){
      const was=this.board,r=this.guessed(),b=this.board;if(!was||b===was||!r?.state||b.serial!==was.serial||!this.out?.grip||!(this.grip?.info?.n>=12)||!this.lastAt)return r;
      // One poor outline or a map that is still being measured must not throw a design about that the object's own look holds.
      const m=this.passed(this.out),[x,y]=this.lastAt;if(!m)return r;const off=s=>{const p=this.at(s,this.outline.point);return p?Math.hypot(p[0]-m[0]*x-m[1]*y-m[2],p[1]-m[3]*x-m[4]*y-m[5]):1e3;},far=off(r);if(far<.12*Math.sqrt(this.first.area))return r;
      const old=place({...this.size,f:this.map.f},this.improve(was),was.camera,this.follower.camera);if(!old?.state||off(old)>.5*far)return r;
      this.board=Object.assign(was,{leans:b.leans,map:b.map,few:b.few,from:b.from});return old;
    }
    guessed(){
      const {serial}=this.map,size={...this.size,f:this.map.f};
      if(this.board?.serial!==serial||this.board.leans!==!!this.map.shape||this.board.map!==this.map&&(this.board.few||this.traced.length)||this.board.from!==this.anchor.n){
        const c=this.follower.keys.find(k=>k.n===this.home)?.camera||(this.stood?.serial===serial?this.stood.camera:null);if(!c)return null;
        const {mask,width}=this.mask,o=this.outline,e=eye(c),k=width/size.width,tall=mask.length/width,all=[],inside=[];
        for(const X of this.map.X.values()){const p=spot(size,c,X);if(!p||p[0]<0||p[1]<0||p[0]>=size.width||p[1]>=size.height)continue;all.push([p,X]);const i=Math.round(p[1]*k),j=Math.round(p[0]*k);if(i<tall&&j<width&&mask[i*width+j]>0)inside.push([p,X]);}
        const {depth:found,sharp}=distance(all,inside,o,X=>gap(X,e));if(!found)return null;const near=this.nearer(c,found);const off=near.off,depth=sharp&&!near.traced?found:near.depth,v=beam(size,c,o.point),n=[c[6],c[7],c[8]],b=o.box;
        // An outline of which not even the sides were clear does not overrule a guess that has been standing.
        if(off>ASTRAY&&!this.anchor.fixed&&this.board?.serial===serial&&this.board.off<=ASTRAY){Object.assign(this.board,{leans:!!this.map.shape,map:this.map,few:all.length<30,from:this.anchor.n});return place(size,this.improve(this.board),this.board.camera,this.follower.camera);}
        const known=this.leaning(c),first=this.leant===null,drum=this.barrel(known??this.leant);
        if(drum){
          // The same, for something that looks round: its body at that distance.
          const turn=q=>[0,1,2].map(i=>c[i]*q[0]+c[3+i]*q[1]+c[6+i]*q[2]);
          const foot=(this.body.rim||this.body.neck)&&this.footed(c,drum),stands=foot&&foot<.93*depth/(1-drum.radius)&&foot>.4*depth/(1-drum.radius)?foot:null;this.behind=!!stands;const stand=drum=>{const s=drum.start,far=stands||depth/(1-drum.radius);return {kind:'round',leans:!!this.map.shape,off,serial,map:this.map,few:all.length<30,from:this.anchor.n,camera:c,axis:this.body.axis,data:{P:turn([s[9],s[10],s[11]]).map((v,i)=>e[i]+v*far),d:turn([s[1],s[4],s[7]]),r:drum.radius*far,k:0}};};
          this.board=stand(drum);
          // One outline says little about how far it leans. The way its print went says more, when that is clear.
          const seen=known===null&&first?this.traced.filter(q=>q.camera&&q.serial===serial):[];if(seen.length>2){
            const miss=b=>median(seen.map(q=>{const r=place(size,b,c,q.camera),p=r?.state&&this.at(r,o.point);return p?Math.hypot(p[0]-q.at[0],p[1]-q.at[1]):1e3;}));let best=miss(this.board);best=best>.06*Math.sqrt(this.first.area)?.35*best:0;
            for(let i=-4;i<=4;i++){const lean=Math.max(-.3,this.body.tilt+i*.1),b=stand(this.barrel(lean)),d=miss(b);if(d<best){best=d;this.board=b;this.leant=lean;}}
          }
          // From another side a wrong lean shows as an axis that stands askew in the picture. The newest outline says how it stands there.
          const to=!this.body.stood&&this.anchor.fixed&&this.anchor.n!==this.home&&this.follower.keys.find(k=>k.n===this.anchor.n)?.camera;if(to){
            const {m}=this.anchor,[p,q]=this.body.axis,want=[m[0]*p+m[1]*q,m[3]*p+m[4]*q],askew=b=>{const s=place(size,b,c,to)?.state;return s?Math.abs(Math.atan2(s[1]*want[1]-s[4]*want[0],s[1]*want[0]+s[4]*want[1])):9;};
            const had=known??this.leant??this.body.tilt;let best=askew(this.board);if(best>.06){let least=(best/.04)**2;for(let i=-24;i<=24;i++){const lean=had+i*.05;if(lean<-.7||lean>1.3)continue;const b=stand(this.barrel(lean)),d=(askew(b)/.04)**2+(i*.05/.4)**2;if(d<least){least=d;this.board=b;this.leant=lean;}}}
          }
          // Looked for once. Trying again with every map would bend the design to and fro.
          this.leant??=known??this.body.tilt;
          return off>ASTRAY?null:place(size,this.improve(this.board),c,this.follower.camera);
        }
        this.board={kind:'flat',leans:!!this.map.shape,off,serial,map:this.map,few:all.length<30,from:this.anchor.n,camera:c,axis:o.axis,data:{n,d:dot(n,v.map((q,i)=>e[i]+q*depth))},corners:[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]].map(([x,y])=>[.85*x+.15*(b[0]+b[2])/2,.85*y+.15*(b[1]+b[3])/2])};
      }
      // The newest outline shows it somewhere else altogether: the map is not good enough yet.
      return this.board.off>ASTRAY?null:place(size,this.improve(this.board),this.board.camera,this.follower.camera);
    }
    /** How far away something round is when it stands on the table: where the line of sight to its foot meets that. What
     *  is seen in a clear glass is the table behind it, and says that the glass is farther away than it is. For things
     *  with a rim or a neck only: a shoe is as round, but lies on the floor. */
    footed(c,drum){
      const up=this.upward(c),{mask,width}=this.mask;if(!up)return null;const d=this.above.d,s=drum.start,[a,b]=this.body.axis,k=this.size.width/width;let low=-1/0,at=null;
      // Its lowest place along the axis, close to the middle line.
      const [x0,y0]=this.body.low||this.outline.point,half=Math.hypot(this.body.right[0]-this.body.left[0],this.body.right[1]-this.body.left[1])/2;
      for(let i=0;i<mask.length;i++)if(mask[i]>0){const x=i%width*k,y=Math.floor(i/width)*k;if(Math.abs((x-x0)*b-(y-y0)*a)>.15*half)continue;const h=x*a+y*b;if(h>low){low=h;at=[x,y];}}
      if(!at)return null;const f=this.map.f,ray=[(at[0]-this.size.width/2)/f,(at[1]-this.size.height/2)/f,1],on=dot(up,ray);if(on>-.1)return null;const table=d/on;
      for(let i=1;i<8;i++){const uv=drum.lift(at[0]-i*.02*half*a,at[1]-i*.02*half*b,s);if(!uv)continue;const X=drum.point(uv),z=s[6]*X[0]+s[7]*X[1]+s[8]*X[2]+s[11];return z>0&&table>0?table/z:null;}
      return null;
    }
    /** Notice when the object itself is picked up: its print then goes somewhere else than its place in the room. */
    watchHand(r,room){
      if(!r?.valid||!room?.state||room.rough||this.map.shape.views<4||this.map.shape.sure)return;const p=this.outline.point,a=this.at(r,p),b=this.at({surface:room.surface,state:room.state},p),o=this.outline.box;if(!a||!b)return;
      const off=Math.hypot(a[0]-b[0],a[1]-b[1])/Math.sqrt((o[2]-o[0])*(o[3]-o[1]));this.apart=off>.35?this.apart+1:0;if(this.apart>10)this.moved=true;else if(off<.05)this.moved=false;
    }
    /** Which way is up in the room, for the camera of the tapped picture: square to the floor or the table, when enough of
     *  that is seen, or null. */
    upward(c){
      if(this.above?.map===this.map)return this.above.up;const size={...this.size,f:this.map.f},X=[];for(const p of this.map.X.values()){const q=see(c,p);if(q[2]>.05)X.push([q[0],q[1],q[2]]);}this.above={map:this.map,up:null,d:0};if(X.length<30)return null;
      const pick=X.length>500?X.filter((_,i)=>i%Math.ceil(X.length/500)===0):X;let seed=7,best=null;const any=()=>{seed=seed*16807%2147483647;return pick[seed%pick.length];};
      for(let i=0;i<220;i++){
        const a=any(),b=any(),e=any(),u=Surface.cross(b.map((v,k)=>v-a[k]),e.map((v,k)=>v-a[k])),l=Math.hypot(...u);if(!(l>1e-9))continue;let n=u.map(v=>v/l);if(n[1]>0)n=n.map(v=>-v);if(n[1]>-.35)continue;       // a phone is never held that far over
        const d=dot(n,a);let s=0,under=0;for(const q of pick){const o=dot(n,q)-d,t=.012*q[2];if(Math.abs(o)<t)s++;else if(o<0)under++;}
        const score=s-1.5*under;if(!best||score>best.score)best={score,s,under,n,d};       // nothing is below the floor
      }
      if(!best||best.s<Math.max(20,.2*pick.length)||best.under>.15*pick.length)return null;
      this.above.d=best.d;return this.above.up=best.n;
    }
    /** Where a design fits on the surface: the straight part of a round thing, or a square that lies true on a flat side. */
    fitted(out){
      const spec=out.surface;if(!out.valid||!spec||!this.mask)return out;const {mask,width}=this.mask,shape=out.by==='room'||out.by==='rough'?this.map.shape:null,key=shape||(out.by==='guess'?this.board:out.by==='nearby'&&this.drum)||(spec.kind==='plane'?'plane':spec);
      if(this.fit?.key!==key||this.fit.kind!==spec.kind){
        this.fit={key,kind:spec.kind,extra:null};
        if(spec.kind==='cylinder')this.fit.extra={band:this.steady(Surface.fromSpec(spec),this.band(Surface.fromSpec(spec)))};
        else{
          // Until the side's own angle is known: the one its lines give, or facing the person.
          const o=this.outline,c=shape?.camera,n=shape?.data.n,focal=this.map?.f||Surface.FOCAL*Math.max(this.size.width,this.size.height),size={...this.size,focal};
          const lean=spec.kind==='sheet'&&[spec.bend[0]*spec.focal/spec.reach,spec.bend[1]*spec.focal/spec.reach],known=!!shape||!!lean,normal=lean?[...lean,1-lean[0]*(spec.at[0]-spec.width/2)/spec.focal-lean[1]*(spec.at[1]-spec.height/2)/spec.focal]:shape?[0,1,2].map(i=>c[i*3]*n[0]+c[i*3+1]*n[1]+c[i*3+2]*n[2]):o.across&&Math.abs(unit(Surface.cross(o.across.right,o.across.down))[2])>.54?Surface.cross(o.across.right,o.across.down):[0,0,1];
          const ratio=o.quad&&known&&Surface.squared(normal,o.quad,size);if(ratio)this.fit.extra={ratio};
          // Between the four corners is where the design is on show, also when they turn out to belong to two sides.
          if(o.quad&&(ratio||!known)&&!this.spot){const [p,q,r,t]=o.quad,a=[r[0]-p[0],r[1]-p[1]],b=[t[0]-q[0],t[1]-q[1]],D=a[0]*b[1]-a[1]*b[0],k=((q[0]-p[0])*b[1]-(q[1]-p[1])*b[0])/D;if(k>0&&k<1)this.spot=[p[0]+k*a[0],p[1]+k*a[1]];}
          if(!o.quad||known&&!ratio){const side=this.mask.side||mask,home=c||this.board?.camera,up=home&&this.map?this.upward(home):null,grain=known&&this.before?Surface.grain(normal,size,o,this.before,side,width,up):null,sunk=up&&Surface.dot(up,normal)/Math.hypot(...normal),held=up&&!known&&!o.across&&Math.abs(sunk)<.77?{true:true,down:unit(up.map((v,i)=>sunk*normal[i]/Math.hypot(...normal)-v))}:null,from=grain||held?{...o,across:grain||held}:o,put=stay=>Surface.layOn(normal,size,this.spot?{...from,point:this.spot,stay}:from,side,width);let lay=put(false);
            // A design that is on show stays there. Only the angle and the size may still change.
            if(this.spot&&lay?.size&&grain&&(lay.whole||!this.trued))this.spot=lay.at;
            else if(this.spot&&lay&&Math.hypot(lay.at[0]-this.spot[0],lay.at[1]-this.spot[1])>.08*Math.sqrt(this.first?.area||0))lay=put(true);if(lay&&this.mask.cut){lay.snug=true;lay.size*=.88;}
            // As wide as a rounded or uneven thing it hangs over the edge once the person walks. Only a clean rectangle is filled.
            if(lay?.size&&!o.quad)lay.size*=.78;if(lay&&grain)lay.true=true;if(lay)lay.up=up;if(lay?.size&&grain)this.trued=true;this.fit.extra={focal,lay};if(lay?.size)this.spot||=lay.at;}
        }
      }
      if(this.fit.extra)out.surface={...spec,...this.fit.extra};return out;
    }
    /** Where a design fits on something round. On a cup that is between the near side of its rim and its foot. */
    band(g){
      const band=Surface.bandOf(g,this.mask.mask,this.mask.width);if(!this.rim)return band;const {at,foot}=this.rim,a=g.lift(...at,g.start),b=g.lift(...foot,g.start);if(!a||!b)return band;
      const r=g.radius,down=Math.sign(b[1]-a[1]),room=Math.abs(b[1]-a[1]);if(room<.5*r)return band;
      const low=.1*r,high=Math.max(low+.4*r,room-.2*r),q=[a[1]+down*low,a[1]+down*high];return down>0?q:[q[1],q[0]];
    }
    /** Each new measurement finds the straight part a little higher or lower. A design that is already on show stays
     *  where it is along the object as long as most of it still fits there. It starts in the middle of that part,
     *  unless the tap was clearly nearer to an end. */
    steady(g,band){
      const at=(x,y)=>g.lift(x,y,g.start),pin=this.pin,r=g.radius;if(pin){
        const uv=at(...pin.at),half=pin.half*r;if(uv&&(!band||Math.min(band[1],uv[1]+half)-Math.max(band[0],uv[1]-half)>1.4*half))return [uv[1]-half,uv[1]+half];
      }
      if(!band)return null;const tap=at(...this.outline.point);if(!tap)return band;
      const half=Math.min(1.855*r/.92,band[1]-band[0])/2,mid=(band[0]+band[1])/2,h=Math.abs(tap[1]-mid)<.3*(band[1]-band[0])?mid:Math.max(band[0]+half,Math.min(band[1]-half,tap[1])),p=g.project([tap[0],h],g.start);
      if(p)this.pin={at:[p[0],p[1]],half:half/r};return [h-half,h+half];
    }
    /** How much brighter the object is around the design than when it was tapped, and which way that changes across it. */
    light(gray,{surface,state}){
      const f=Surface.fromSpec(surface),{width:w,height:h}=this.size,[x,y]=this.outline.point,b=this.outline.box,hx=(b[2]-b[0])/2,hy=(b[3]-b[1])/2,r=.6*Math.min(hx,hy),k=this.mask.width/w,rows=[];
      for(let i=-4;i<=4;i++)for(let j=-4;j<=4;j++){
        const px=Math.round(x+i*r/4),py=Math.round(y+j*r/4);if(px<0||py<0||px>=w||py>=h||!(this.mask.mask[Math.round(py*k)*this.mask.width+Math.round(px*k)]>0))continue;const uv=f.lift(px,py,f.start),q=uv&&f.project(uv,state);if(!q)continue;
        const u=Math.round(q[0]),v=Math.round(q[1]);if(u>=0&&v>=0&&u<w&&v<h&&q[2]>.15)rows.push([(px-b[0]-hx)/hx,(py-b[1]-hy)/hy,2.2*Math.log((gray[v*w+u]+8)/(this.before[py*w+px]+8))]);
      }
      if(rows.length<16)return this.gain;const mid=median(rows.map(q=>q[2])),mx=median(rows.map(q=>q[0])),my=median(rows.map(q=>q[1]));
      let gx=0,gy=0;for(let pass=0;pass<4;pass++){let a=.6,c=0,d=.6,p=0,q=0;for(const [u,v,t] of rows){const e=t-mid-gx*(u-mx)-gy*(v-my),z=1/(1+(e/.3)**2)**2,U=u-mx,V=v-my;a+=z*U*U;c+=z*U*V;d+=z*V*V;p+=z*U*(t-mid);q+=z*V*(t-mid);}const D=a*d-c*c;gx=(p*d-q*c)/D;gy=(a*q-c*p)/D;}
      const ease=(now,to)=>now+(to-now)*.15;this.lean=[ease(this.lean[0],Math.max(-.6,Math.min(.6,gx))),ease(this.lean[1],Math.max(-.6,Math.min(.6,gy)))];
      return this.gain=ease(this.gain,Math.min(1.6,Math.max(.4,Math.exp((mid-this.lean[0]*mx-this.lean[1]*my)/2.2))));
    }
    /** Before the map is ready: from the tapped frame to now, or to key frame n, by the last outline and what
     *  has been seen closest to the object since. */
    carry(n=null){
      const f=this.follower,{n:from,m:start}=this.anchor,key=f.keys.find(k=>k.n===from),to=n===null?null:f.keys.find(k=>k.n===n);if(!key||n!==null&&!to)return null;if(n===from)return start;
      if(!this.origin)this.origin=new Map(key.ids.map((id,i)=>[id,key.at[i]]));
      const o=this.outline.box,c=[[o[0],o[1]],[o[2],o[1]],[o[2],o[3]],[o[0],o[3]]].map(([x,y])=>[start[0]*x+start[1]*y+start[2],start[3]*x+start[4]*y+start[5]]),b=[Math.min(...c.map(p=>p[0])),Math.min(...c.map(p=>p[1])),Math.max(...c.map(p=>p[0])),Math.max(...c.map(p=>p[1]))];
      const m=this.drift(this.origin,b,to?to.ids.map((id,i)=>({id,at:to.at[i]})):f.live);
      return m&&[m[0]*start[0]+m[1]*start[3],m[0]*start[1]+m[1]*start[4],m[0]*start[2]+m[1]*start[5]+m[2],m[3]*start[0]+m[4]*start[3],m[3]*start[1]+m[4]*start[4],m[3]*start[2]+m[4]*start[5]+m[5]];
    }
    /** How the picture around box b was turned, scaled and shifted since the corners were at `origin`, or null. */
    drift(origin,b,ends){
      const size=Math.max(b[2]-b[0],b[3]-b[1]),far=p=>Math.hypot(Math.max(b[0]-p[0],0,p[0]-b[2]),Math.max(b[1]-p[1],0,p[1]-b[3]));
      const pairs=ends.filter(l=>origin.has(l.id)).map(l=>({a:origin.get(l.id),b:l.at})).map(q=>({...q,d:far(q.a)})).sort((x,y)=>x.d-y.d).filter((q,i)=>i<12||q.d<.25*size);
      if(pairs.length<6)return null;let w=pairs.map(q=>1/(1+(q.d/(.1*size))**2)),m=null;
      for(let pass=0;pass<4;pass++){m=similar(pairs,w);if(!m)return null;w=pairs.map(q=>{const e=Math.hypot(m[0]*q.a[0]+m[1]*q.a[1]+m[2]-q.b[0],m[3]*q.a[0]+m[4]*q.a[1]+m[5]-q.b[1]);return 1/(1+(q.d/(.1*size))**2)/(1+(e/2)**2);});}
      return m;
    }
    /** While the camera's place is lost, the design moves on from where it last was, with the picture around it. */
    coast(){
      const k=this.kept,f=this.follower;if(!k)return null;
      // A newer outline shows where something round is by now. How far it had turned stays.
      if(this.body&&this.anchor.fixed&&this.anchor.n>k.n){const s=this.standing();if(s)return {...s,state:k.surface.kind==='cylinder'?turnedLike(s.state,k.state):s.state};}
      if(f.n-k.n>COAST)return null;const m=this.drift(k.from,k.box,f.live);if(!m)return null;
      const grown=Math.hypot(m[0],m[3]);if(grown<.5||grown>2)return null;
      if(k.surface.kind==='sheet')return {surface:k.surface,state:[...k.state.slice(0,12),...m]};
      if(k.surface.kind==='cylinder'){const g=Surface.fromSpec(k.surface);return {surface:k.surface,state:rolled(g,m,this.size,k.state)};}
      return {surface:k.surface,state:Surface.multiply([...m,0,0,1],k.state)};
    }
    /** Remember where the design is in this frame. */
    keep(out){
      const f=this.follower;if(f.n-(this.kept?.n??-99)<4||f.live.length<LEAST)return;const box=this.around(out);if(box)this.kept={n:f.n,surface:out.surface,state:out.state,from:new Map(f.live.map(l=>[l.id,l.at])),box};
    }
    /** The part of the picture where the object is, by the design's place. */
    around(out){
      const g=Surface.fromSpec(out.surface),o=this.outline.box,at=[[0,0],[1,0],[1,1],[0,1]].map(([a,b])=>{const uv=g.lift(o[0]+(.2+.6*a)*(o[2]-o[0]),o[1]+(.2+.6*b)*(o[3]-o[1]),g.start);return uv&&g.project(uv,out.state);}).filter(Boolean);
      if(at.length<2)return null;const x=at.map(p=>p[0]),y=at.map(p=>p[1]);return [Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)];
    }
    at(r,[x,y]){const f=Surface.fromSpec(r.surface),uv=f.lift(x,y,f.start),p=uv&&f.project(uv,r.state);return p?[p[0],p[1]]:null;}
    answer(state,reason,room=null,by=null){
      const p=this.print;return {valid:!!state,reason,state,surface:room?.surface||p.surface?.spec||null,outline:this.outline,gain:this.gain,by,key:this.keyed,ready:!!this.ready,
        diagnostics:{matches:this.follower?.live.length??0,share:this.follower?.agree??0,views:this.map?.shape?.views??0,shape:room?.surface?.kind??null,settled:!!room&&!room.rough,held:0}};
    }
  }
  /** A round body after the picture around it was turned, scaled and shifted by m. */
  function rolled(body,m,{width,height},s=body.start){
    const f=body.f,t=[s[9],s[10],s[11]],x=f*t[0]/t[2]+width/2,y=f*t[1]/t[2]+height/2,k=Math.hypot(m[0],m[3]),far=Math.hypot(...t)/k;
    const a=unit(t),b=unit([(m[0]*x+m[1]*y+m[2]-width/2)/f,(m[3]*x+m[4]*y+m[5]-height/2)/f,1]),n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],l=Math.hypot(...n),turn=Math.atan2(l,dot(a,b)),roll=Math.atan2(m[3],m[0]);
    const R=Surface.multiply(Surface.rotation(b.map(v=>v*roll)),Surface.rotation(l>1e-9?n.map(v=>v*turn/l):[0,0,0]));return [...Surface.multiply(R,s),...b.map(v=>v*far)];
  }
  /** A round body leaning away by `more`, with the near side of its rim, at height h, where it was. */
  function leaned(s,radius,h,more){
    const d=[s[1],s[4],s[7]],t=[s[9],s[10],s[11]],along=dot(t,d),out=unit(t.map((v,i)=>v-along*d[i])),near=t.map((v,i)=>v+d[i]*h-out[i]*radius),u=unit([d[1],-d[0],0]).map(v=>v*more),R=Surface.rotation(u),turn=v=>[0,1,2].map(i=>R[i*3]*v[0]+R[i*3+1]*v[1]+R[i*3+2]*v[2]);
    const back=turn(t.map((v,i)=>v-near[i]));return [...Surface.multiply(R,s),...back.map((v,i)=>v+near[i])];
  }
  /** A round body where s has it, turned about its axis as far as in state k. */
  function turnedLike(s,k){
    const c=i=>[s[i],s[3+i],s[6+i]],d=i=>[k[i],k[3+i],k[6+i]],x=c(0),z=c(2),a=Math.atan2(dot(x,d(2))-dot(z,d(0)),dot(x,d(0))+dot(z,d(2))),u=Math.cos(a),v=Math.sin(a),o=s.slice();
    for(let i=0;i<3;i++){o[i*3]=x[i]*u-z[i]*v;o[i*3+2]=x[i]*v+z[i]*u;}return o;
  }
  /** Least-squares turn, scale and shift taking a to b. */
  function similar(pairs,w){
    let W=0,ax=0,ay=0,bx=0,by=0;pairs.forEach((q,i)=>{W+=w[i];ax+=w[i]*q.a[0];ay+=w[i]*q.a[1];bx+=w[i]*q.b[0];by+=w[i]*q.b[1];});ax/=W;ay/=W;bx/=W;by/=W;
    let c=0,s=0,n=0;pairs.forEach((q,i)=>{const x=q.a[0]-ax,y=q.a[1]-ay,u=q.b[0]-bx,v=q.b[1]-by;c+=w[i]*(x*u+y*v);s+=w[i]*(x*v-y*u);n+=w[i]*(x*x+y*y);});if(!(n>1e-6))return null;c/=n;s/=n;
    return [c,-s,bx-c*ax+s*ay,s,c,by-s*ax-c*ay];
  }
  return {Follower,Mapper,Live,Look,place,roundness,rimOf,bottled,handled,turnedLike,oval,OVAL};
});
