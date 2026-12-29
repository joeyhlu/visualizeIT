/* Follows one tapped object through camera frames, using OpenCV.
 *
 * Each frame goes through three steps:
 *   1. optical flow from the previous frame gives a first position;
 *   2. the closest saved view is redrawn at that position and matched to the
 *      frame, which removes the drift that step 1 alone would build up;
 *   3. the match has to look like the saved view, or the design is hidden.
 * Once lost, every frame is searched for the object until it is found again.
 * Results are measured, never averaged over time: averaging makes a design slide. */
(function(root,factory){
  const api=factory(typeof module==='object'&&module.exports?require('./phone-surface.js'):root.PhoneSurface);
  if(typeof module==='object'&&module.exports)module.exports=api;else root.PhoneTracker=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(Surface){
  'use strict';
  const MAX_EDGE=480;
  const POINTS=130,MIN_MATCHES=12,MIN_SHARE=.35,LOOK=.6;      // step 2 and 3
  const HOLD=8;                                               // frames flow may carry a blurred view alone
  const VIEWS=10,NEW_VIEW=.3;                                 // saved views, and how much one must differ
  const FACING=.3;                                            // a cylinder point seen more edge-on is not used
  const SHAPE_VIEWS=4;

  class Tracker {
    constructor(cv){
      this.cv=cv;this.window=new cv.Size(21,21);this.small=new cv.Size(13,13);
      this.criteria=new cv.TermCriteria(cv.TermCriteria_EPS+cv.TermCriteria_COUNT,20,.03);
      this.orb=new cv.ORB(700,1.25,6,15,0,2,cv.ORB_HARRIS_SCORE,31,10);this.matcher=new cv.BFMatcher(cv.NORM_HAMMING,false);
      this.none=new cv.Mat();this.views=[];this.frame=null;this.first=null;this.reset();
    }
    reset(){
      for(const view of this.views)this.free(view);
      this.frame?.delete();this.first?.delete();
      Object.assign(this,{views:[],frame:null,first:null,surface:null,state:null,chain:null,held:0,lost:false,age:0,search:0,
        evidence:[],looks:0,next:0,settled:false,sided:false,model:0,forced:null,reason:'not-started',matches:0,share:0,gain:1,region:null,choices:null});
    }
    free(view){view.gray.delete();view.descriptors.delete();}
    close(){this.reset();for(const o of [this.none,this.orb,this.matcher])o.delete();}
    mat(gray){const m=new this.cv.Mat(this.height,this.width,this.cv.CV_8UC1);m.data.set(gray);return m;}

    /** Remember the tapped frame. The outline arrives later, through setMask. */
    start({gray,width,height}){
      const cv=this.cv;this.reset();this.width=width;this.height=height;
      this.first=this.mat(gray);this.frame=copy(cv,this.first);
      const all=this.corners(this.first,null,260,8);
      this.chain=all.map(p=>({from:p,at:p}));this.reason='awaiting-mask';
      return this.result();
    }

    /** `mask` belongs to the tapped frame. `shape` is auto, flat or round. */
    setMask({mask,width,height,point,shape='auto',likely=null,body=null}){
      if(!this.first)return this.fail('not-started');
      const cv=this.cv,big=new cv.Mat(height,width,cv.CV_8UC1),region=new cv.Mat();
      big.data.set(mask);cv.resize(big,region,new cv.Size(this.width,this.height),0,0,cv.INTER_AREA);cv.threshold(region,region,127,255,cv.THRESH_BINARY);big.delete();
      const inner=new cv.Mat(),kernel=cv.Mat.ones(9,9,cv.CV_8U);cv.erode(region,inner,kernel);kernel.delete();
      this.region=new Uint8Array(region.data);this.whole=this.region;
      const outline=describe(cv,region,point?[point.x*this.width,point.y*this.height]:null);region.delete();
      if(!outline){inner.delete();return this.fail('empty-mask');}
      // The long direction of a mug runs aslant through its handle. `body` has the sides without it, and its true axis.
      if(body&&!outline.quad){
        const [a,b]=outline.axis=body.axis,m=[0,1].map(i=>(body.left[i]+body.right[i])/2),wide=Math.hypot(body.right[0]-body.left[0],body.right[1]-body.left[1])/2,k=(outline.point[0]-m[0])*a+(outline.point[1]-m[1])*b,q=[m[0]+k*a,m[1]+k*b];
        // Most cups widen towards the top, so the width is taken where it was tapped, on the side without a handle.
        const run=way=>{let n=0;for(;n<2*wide;n++){const x=Math.round(q[0]-way*n*b),y=Math.round(q[1]+way*n*a);if(x<0||y<0||x>=this.width||y>=this.height)return Infinity;if(!this.region[y*this.width+x])break;}return n-.5;},here=Math.min(run(-1),run(1)),half=body.rim&&here>.6*wide&&here<1.6*wide?here:wide;
        outline.left=[q[0]-half*b,q[1]+half*a];outline.right=[q[0]+half*b,q[1]-half*a];outline.open=true;
      }
      if(!outline.quad)outline.across=squareTo(cv,this.first,outline,this.region);
      this.outline=outline;this.forced=shape==='flat'?'plane':shape==='round'?'cylinder':null;
      this.choices=candidates(outline,this.width,this.height);
      const round=this.choices.filter(s=>s.kind==='cylinder');
      // Any object looks flat over a small movement, so start there and let its movement tell.
      // `likely` is a lean read from the outline of something that looks round: begin with that, and let the print decide.
      const first=this.forced!=='plane'&&round.length&&Number.isFinite(likely)?leaning(outline,this.width,this.height,likely):null;if(first)this.choices.push(first);
      this.surface=first||(this.forced==='cylinder'&&round.length?round[0]:this.choices[0]);
      this.settled=this.forced==='plane'||!round.length;
      const pixels=this.corners(this.first,inner,POINTS,5),view=this.describe(this.first,inner);inner.delete();
      this.views=[{gray:copy(cv,this.first),state:this.surface.start,pixels,...view}];
      this.lift(this.views[0]);
      if(this.views[0].points.length<MIN_MATCHES)return this.fail('insufficient-features');
      // The camera kept moving while the outline was worked out: catch up.
      const inside=this.chain.filter(c=>this.region[Math.round(c.from[1])*this.width+Math.round(c.from[0])]);
      this.chain=null;
      const guess=inside.length>=8?this.fit(inside.map(c=>this.surface.lift(...c.from,this.surface.start)),inside.map(c=>c.at),this.surface.start,true):null;
      if(guess&&this.settle(guess.state)){
        // Keep following the tapped frame's own points until they have shown the shape.
        const to=this.views[0].points.map(p=>this.surface.project(p.uv,this.state));
        if(!this.settled||this.surface.kind==='plane')this.chain=this.views[0].points.map((p,i)=>({from:p.px,at:to[i]})).filter(c=>c.at).map(c=>({from:c.from,at:[c.at[0],c.at[1]]}));
        return this.result();
      }
      this.lost=true;this.reason='searching';this.find();
      return this.result();
    }

    /** Describe one flat side as another frame shows it. Tracking is not touched. */
    reshape({gray,mask}){
      const cv=this.cv,region=this.mat(mask),picture=this.mat(gray),kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,new cv.Size(9,9));
      for(const how of [cv.MORPH_CLOSE,cv.MORPH_OPEN])cv.morphologyEx(region,region,how,kernel);
      const m=cv.moments(region,true),outline=describe(cv,region,m.m00?[m.m10/m.m00,m.m01/m.m00]:null,true);
      if(outline&&!outline.quad)outline.across=squareTo(cv,picture,outline,new Uint8Array(region.data));
      for(const o of [region,picture,kernel])o.delete();return outline;
    }
    /** Go on from a frame whose position is known, keeping what has been learned. Without a state it is the tapped frame. */
    resume({gray,state,learn=false}){
      this.frame.delete();this.frame=this.mat(gray);this.state=state||this.surface.start;this.lost=false;this.held=0;this.reason='tracking';this.chain=null;
      if(learn&&!this.settled)this.chain=this.views[0].points.map(p=>({from:p.px,at:p.px}));else this.settled=true;
      return this.result();
    }

    update({gray,width,height}){
      if(!this.first)return this.fail('not-started');
      if(width!==this.width||height!==this.height)return this.fail('dimension-change');
      const next=this.mat(gray),previous=this.frame;this.frame=next;this.age++;
      if(!this.surface){this.follow(previous,next);previous.delete();return this.result();}
      if(this.reason==='insufficient-features'||this.reason==='empty-mask'){previous.delete();return this.result();}
      if(this.chain)this.follow(previous,next);
      if(!this.lost){
        const moved=this.flow(previous,next);
        if(!(moved&&this.settle(moved.state))){
          // A blurred frame can fail the look-alike check while its flow is still clear.
          if(moved&&moved.count>=20&&moved.share>.6&&this.held<HOLD){this.held++;this.state=moved.state;this.reason='held';}
          else{this.lost=true;this.reason='searching';}
        }
      }
      previous.delete();
      if(this.lost&&!this.patient)this.find();       // `patient`: there is no time for a long search now
      return this.result();
    }

    // ------------------------------------------------------------ steps
    // `swing`, when set from outside, is about how far the whole picture went since the one before.
    follow(previous,next){
      const {to,ok}=this.track(previous,next,this.chain.map(c=>c.at),this.window,3,this.swing);
      this.chain=this.chain.map((c,i)=>({from:c.from,at:to[i],ok:ok[i]&&alike(previous,next,c.at,to[i])>.6})).filter(c=>c.ok);
    }
    flow(previous,next){
      const view=this.nearest(this.state),{uvs,pixels}=this.visible(view,this.state);
      if(uvs.length<8)return null;
      const {to,ok}=this.track(previous,next,pixels,this.window,3,this.swing),keep=ok.map((v,i)=>v?i:-1).filter(i=>i>=0);
      return keep.length<8?null:this.fit(keep.map(i=>uvs[i]),keep.map(i=>to[i]),this.state);
    }
    /** Steps 2 and 3. On success the state is final for this frame. */
    settle(state,recognised=false){
      // Agreeing landmarks are evidence of their own, so a recognised object needs fewer matching points.
      const least=recognised?7:Math.min(MIN_MATCHES,Math.max(8,.4*this.views[0].points.length)),part=recognised?.2:MIN_SHARE;
      let best=null;
      for(let pass=0;pass<2;pass++){
        const view=this.nearest(state),{uvs,pixels}=this.visible(view,state);
        if(uvs.length<least)return false;
        const drawn=this.redraw(view,state,pixels);if(!drawn)return false;
        const {to,ok}=this.track(drawn,this.frame,pixels,this.small,2);
        const good=[];for(let i=0;i<to.length;i++)if(ok[i]&&alike(drawn,this.frame,pixels[i],to[i])>LOOK)good.push(i);
        const fit=good.length>=Math.max(8,least)?this.fit(good.map(i=>uvs[i]),good.map(i=>to[i]),state):null;
        if(fit&&this.sided)this.strike(view,uvs,good,fit,pixels);
        const light=fit?brightness(drawn,this.frame,good.map(i=>pixels[i]),good.map(i=>to[i])):1;drawn.delete();
        if(!fit||fit.count<least||fit.count<(fit.count>=20?.6:1)*part*uvs.length||!this.spread(fit.inliers.map(k=>pixels[good[k]]),pixels)||!this.plausible(fit.state))return false;
        const step=Math.max(...pixels.map(([x,y],i)=>{const p=this.surface.project(uvs[i],fit.state);return p?Math.hypot(p[0]-x,p[1]-y):99;}));
        best={fit,uvs,view,share:fit.count/uvs.length,light:light*view.light};state=fit.state;
        if(step<1.5)break;                       // already drawn where it belongs
      }
      const {fit,view}=best;
      this.state=fit.state;this.matches=fit.count;this.share=best.share;this.held=0;this.lost=false;this.search=0;this.reason='tracking';
      this.gain+=(Math.min(1.6,Math.max(.4,best.light))-this.gain)*.3;
      if(this.chain&&!this.patient)this.learnShape(best.share);
      this.learnView(best);
      return true;
    }
    /** After the outline was cut down to one side, points that are seen clearly but keep moving differently belong to another. */
    strike(view,uvs,good,fit,pixels){
      if(fit.count<20||fit.count<.5*good.length)return;
      const strikes=new Map(view.points.map(p=>[p.uv,p])),inside=new Set(fit.inliers);let gone=false;
      good.forEach((i,k)=>{const p=strikes.get(uvs[i]);p.strikes=inside.has(k)?0:(p.strikes||0)+1;gone||=p.strikes>5;});
      if(gone&&view.points.filter(p=>!(p.strikes>5)).length>=25)view.points=view.points.filter(p=>!(p.strikes>5));
    }
    /** Look for the object anywhere in the frame. */
    find(){
      const now=this.describe(this.frame,null);
      try{
        if(now.descriptors.rows<MIN_MATCHES)return;
        // The first view and the last one seen are the likeliest; the others take turns.
        if(!this.settled){
          const from=[],to=[];for(const [i,p] of this.pair(this.views[0],now,true)){from.push(this.views[0].keys[i]);to.push(p);}
          const best=from.length>=25?this.compare([{from,to}]):null;
          if(best&&best.cost<3.2&&best.surface.kind==='cylinder'&&best.surface!==this.surface&&this.adopt(best.surface,from,to)&&this.settle(this.state))return;
        }
        const n=this.views.length,order=n<4?this.views:[this.views[0],this.views[n-1],this.views[1+this.search%(n-2)]];this.search++;
        for(const view of new Set(order)){
          if(view.descriptors.rows<8)continue;
          const pairs=this.pair(view,now);if(pairs.length<9)continue;
          const uvs=pairs.map(p=>p[0]),pixels=pairs.map(p=>p[1]),fit=this.fit(uvs,pixels,view.state,true);
          if(fit&&fit.count>=9&&this.settle(fit.state,fit.count>=14&&fit.share>.5))return;
        }
        this.reason='searching';
      }finally{now.descriptors.delete();}
    }

    // ------------------------------------------------------------ learning
    /** Decide between flat and round, and how far a round object leans, from how its print has moved. */
    learnShape(share){
      if(this.chain.length<15){this.chain=null;return;}
      const from=this.chain.map(c=>c.from),to=this.chain.map(c=>c.at),change=this.change(from,to);
      // Look when the object has turned or grown enough, or when the present shape stops explaining it.
      const grown=change>=.12*(1+this.looks),failing=!grown&&share<.7&&this.surface.kind==='plane'&&change>.03&&this.age>=this.next;
      if(!grown&&!failing)return;
      if(failing)this.next=this.age+5;else this.looks++;
      if(this.evidence.length>=SHAPE_VIEWS)this.evidence.shift();
      this.evidence.push({from,to});
      const best=this.compare(this.evidence);
      if(this.looks>=SHAPE_VIEWS){this.settled=true;this.chain=null;}
      // Glare moves the points on a bottle about, so less exact agreement will do there.
      const clear=best.cost<(this.outline.bottle&&this.surface.kind==='plane'&&best.surface.kind==='cylinder'?4.2:2.5);                  // otherwise points slid, or the outline holds more than one side
      if(!clear)this.evidence.pop();
      if(clear&&best.surface!==this.surface)this.adopt(best.surface,from,to);
      else if(this.surface.kind==='plane'&&!failing){
        const side=this.keepSide(from,to);if(!side)return;
        // Start again from everything in the outline: an earlier, smaller movement may have picked the wrong side.
        const first=this.views[0],near=(ps,x,y)=>Math.min(...ps.map(p=>(p[0]-x)**2+(p[1]-y)**2)),on=(x,y)=>near(side.keep,x,y)<=near(side.drop,x,y);
        const points=first.all.filter(p=>on(...p.px));if(points.length<15)return;
        for(const view of this.views.splice(1))this.free(view);
        first.points=points;first.marks=first.keys.map(p=>on(...p)?p:null);
        this.region=this.whole.slice();
        for(let y=0;y<this.height;y+=4)for(let x=0;x<this.width;x+=4)if(!on(x+2,y+2))for(let j=y;j<Math.min(y+4,this.height);j++)this.region.fill(0,j*this.width+x,j*this.width+Math.min(x+4,this.width));
        this.state=side.state;this.sided=true;this.model++;
        // The second look has moved far enough to trust; later ones only add points that slid.
        if(this.looks>1){this.settled=true;this.chain=null;}
      }
    }
    /** An outline can hold several flat sides and some background. Keep the side around the tap. */
    keepSide(from,to){
      const o=this.outline,size=.25*Math.min(o.box[2]-o.box[0],o.box[3]-o.box[1]),vote=p=>Math.exp(-((p[0]-o.point[0])**2+(p[1]-o.point[1])**2)/(2*size*size));
      const plane=this.choices[0],sides=[];let left=from.map((p,i)=>i);
      while(left.length>=12&&sides.length<4){
        const fit=this.fit(left.map(i=>from[i]),left.map(i=>to[i]),plane.start,true,plane,1.5);if(!fit||fit.count<10)break;
        const own=fit.inliers.map(k=>left[k]);sides.push({state:fit.state,own,votes:own.reduce((s,i)=>s+vote(from[i]),0)});left=left.filter(i=>!own.includes(i));
      }
      if(sides.length<2)return null;
      const best=sides.reduce((a,b)=>b.votes>a.votes?b:a),error=(side,i)=>{const p=Surface.apply(side.state,...from[i]);return p?Math.hypot(p[0]-to[i][0],p[1]-to[i][1]):99;};
      const drop=from.filter((p,i)=>error(best,i)>2.5),keep=from.filter((p,i)=>error(best,i)<=2.5);
      return drop.length<.08*from.length?null:{drop,keep,state:best.state};
    }
    compare(evidence){
      const cost=surface=>{
        let sum=0,n=0;
        for(const e of evidence){
          const uvs=e.from.map(p=>surface.lift(...p,surface.start)),fit=this.fit(uvs,e.to,surface.start,true,surface);
          for(let i=0;i<uvs.length;i++){const p=fit&&uvs[i]&&surface.project(uvs[i],fit.state);sum+=p?Math.min(9,(p[0]-e.to[i][0])**2+(p[1]-e.to[i][1])**2):9;n++;}
        }
        return {surface,cost:sum/n};
      };
      const better=(a,b)=>!a||b.cost<a.cost?b:a,flat=this.forced==='cylinder'?null:cost(this.choices[0]);
      let round=null;
      if(this.forced!=='plane'){
        for(const c of this.choices)if(c.kind==='cylinder')round=better(round,cost(c));
        if(this.surface.kind==='cylinder')round=better(round,cost(this.surface));
        if(round)for(const lean of [-.15,.15]){const c=leaning(this.outline,this.width,this.height,round.surface.spec.tilt+lean);if(c)round=better(round,cost(c));}
      }
      // Keep to flat unless round explains the movement clearly better.
      return round&&(!flat||round.cost<(this.outline.round?.97:.85)*flat.cost)?round:flat||cost(this.choices[0]);
    }
    adopt(surface,from,to){
      const before=this.surface,fit=this.fit(from.map(p=>surface.lift(...p,surface.start)),to,surface.start,true,surface);
      if(!fit)return false;
      for(const view of this.views.splice(1))this.free(view);
      this.surface=surface;this.views[0].state=surface.start;this.lift(this.views[0]);
      if(this.views[0].points.length<MIN_MATCHES){this.surface=before;this.views[0].state=before.start;this.lift(this.views[0]);this.settled=true;return false;}
      this.state=fit.state;this.model++;return true;
    }
    learnView(best){
      if(this.matches<30||best.share<.35||this.views.length>=VIEWS&&this.age%5)return;
      // Fading matches mean the object already looks different, so save a view sooner.
      if(this.difference(best.view,this.state)<(best.share<.6?NEW_VIEW/6:NEW_VIEW))return;
      const {cv}=this,where=this.footprint(this.state),mask=new cv.Mat(this.height,this.width,cv.CV_8UC1);mask.data.set(where);
      const pixels=this.corners(this.frame,mask,POINTS,5);
      const view={gray:copy(cv,this.frame),state:this.state,pixels,light:best.light,...this.describe(this.frame,mask,best.light)};mask.delete();this.lift(view);
      if(view.points.length<25){this.free(view);return;}
      if(this.views.length>=VIEWS)this.free(this.views.splice(1,1)[0]);
      this.views.push(view);
    }
    lift(view){
      const lift=this.surface.lifter(view.state);
      view.points=view.pixels.map(p=>({uv:lift(...p),px:p})).filter(p=>p.uv&&this.surface.project(p.uv,view.state)[2]>FACING);
      view.all=view.points;view.marks=view.keys.map(p=>lift(...p));
    }
    /** Pixels of the current frame that show the tracked part of the object. */
    footprint(state){
      const {width:w,height:h,region,surface}=this,out=new Uint8Array(w*h),lift=surface.lifter(state),span=this.span();
      for(let y=2;y<h;y+=4)for(let x=2;x<w;x+=4){
        const uv=lift(x,y);if(!uv)continue;
        let inside;
        if(surface.kind==='plane'){const a=Math.round(uv[0]),b=Math.round(uv[1]);inside=a>=0&&b>=0&&a<w&&b<h&&region[b*w+a]>0;}
        else inside=uv[1]>span[0]&&uv[1]<span[1]&&surface.project(uv,state)[2]>.35;
        if(inside)for(let j=y-2;j<y+2;j++)out.fill(255,j*w+x-2,j*w+x+2);
      }
      return out;
    }
    /** Lowest and highest tracked point along a cylinder. */
    span(){
      if(this.surface.kind!=='cylinder')return null;
      const h=this.views[0].points.map(p=>p.uv[1]).sort((a,b)=>a-b),n=h.length;return [h[Math.floor(n*.02)],h[Math.floor(n*.98)]];
    }

    // ------------------------------------------------------------ measuring
    nearest(state){
      let best=this.views[0],least=Infinity;
      for(const view of this.views){const d=this.difference(view,state);if(d<least){least=d;best=view;}}
      return best;
    }
    /** How differently two frames show the surface: stretch, plus the turn of a cylinder. */
    difference(view,state){
      const uvs=view.points,from=[],to=[];
      for(let i=0;i<uvs.length;i+=Math.max(1,Math.floor(uvs.length/24))){const p=this.surface.project(uvs[i].uv,state);if(p&&p[2]>.15){from.push(uvs[i].px);to.push(p);}}
      const seen=from.length/Math.ceil(uvs.length/Math.max(1,Math.floor(uvs.length/24)));
      return from.length<5?9:this.change(from,to)+(1-seen)+(this.surface.kind==='cylinder'?.5*this.surface.turned(view.state,state):0);
    }
    change(from,to){
      // Singular values of the best affine map between the two sets.
      const n=from.length,mean=ps=>[ps.reduce((s,p)=>s+p[0],0)/n,ps.reduce((s,p)=>s+p[1],0)/n],a=mean(from),b=mean(to);
      let xx=1e-6,xy=0,yy=1e-6,ux=0,uy=0,vx=0,vy=0;
      for(let i=0;i<n;i++){const x=from[i][0]-a[0],y=from[i][1]-a[1],u=to[i][0]-b[0],v=to[i][1]-b[1];xx+=x*x;xy+=x*y;yy+=y*y;ux+=u*x;uy+=u*y;vx+=v*x;vy+=v*y;}
      const det=xx*yy-xy*xy||1e-6,A=(ux*yy-uy*xy)/det,B=(uy*xx-ux*xy)/det,C=(vx*yy-vy*xy)/det,D=(vy*xx-vx*xy)/det;
      const s=A*A+B*B+C*C+D*D,d=Math.abs(A*D-B*C),big=Math.sqrt(Math.max(0,(s+Math.sqrt(Math.max(0,s*s-4*d*d)))/2)),small=d/Math.max(big,1e-6);
      return Math.max(Math.abs(Math.log(Math.max(big,1e-3))),Math.abs(Math.log(Math.max(small,1e-3))));
    }
    visible(view,state){
      const uvs=[],pixels=[],edge=8;
      for(const {uv} of view.points){
        const p=this.surface.project(uv,state);
        if(p&&p[2]>FACING&&p[0]>edge&&p[1]>edge&&p[0]<this.width-edge&&p[1]<this.height-edge){uvs.push(uv);pixels.push([p[0],p[1]]);}
      }
      return {uvs,pixels};
    }
    /** Matches must cover the object: a cluster in one corner cannot fix its angle. */
    spread(found,all){
      const box=ps=>{const x=ps.map(p=>p[0]),y=ps.map(p=>p[1]);return [Math.max(...x)-Math.min(...x),Math.max(...y)-Math.min(...y)];},a=box(found),b=box(all);
      return a[0]>=.4*b[0]&&a[1]>=.4*b[1];
    }
    plausible(state){
      const pts=this.views[0].points;
      if(this.surface.kind==='cylinder'){const size=1/Math.hypot(state[9],state[10],state[11]);return size>.15&&size<8&&state[7]*0===0;}
      // A plane seen from the front keeps its orientation and never folds over.
      const o=this.outline.box,c=[[o[0],o[1]],[o[2],o[1]],[o[2],o[3]],[o[0],o[3]]].map(([x,y])=>Surface.apply(state,x,y));
      if(c.some(p=>!p))return false;
      let area=0;for(let i=0;i<4;i++){const a=c[i],b=c[(i+1)%4],d=c[(i+2)%4];if((b[0]-a[0])*(d[1]-b[1])-(b[1]-a[1])*(d[0]-b[0])<=0)return false;area+=a[0]*b[1]-a[1]*b[0];}
      const share=area/2/((o[2]-o[0])*(o[3]-o[1]));return share>.02&&share<40&&pts.length>0;
    }
    fit(uvs,pixels,start,wide=false,surface=this.surface,reach=wide?3:2){
      const cv=this.cv,usable=uvs.map((uv,i)=>uv?i:-1).filter(i=>i>=0);if(usable.length<8)return null;
      const a=usable.map(i=>uvs[i]),b=usable.map(i=>pixels[i]);let state;
      if(surface.kind==='plane'){
        const A=cv.matFromArray(a.length,1,cv.CV_32FC2,a.flat()),B=cv.matFromArray(b.length,1,cv.CV_32FC2,b.map(p=>[p[0],p[1]]).flat()),m=new cv.Mat();
        const H=cv.findHomography(A,B,cv.RANSAC,reach,m,wide?1500:300,.995);state=H.rows===3?facing(Array.from(H.data64F),a):null;for(const o of [A,B,m,H])o.delete();
      }else{
        let from=start;
        if(wide)from=this.consensus(surface,a,b)||start;
        state=Surface.fitPose(surface,a,b,from,wide?[30,12,6,3,3]:[24,10,5,3,3]);
      }
      if(!state||state.some(v=>!Number.isFinite(v)))return null;
      const inliers=[];usable.forEach((i,k)=>{const p=surface.project(a[k],state);if(p&&p[2]>0&&Math.hypot(p[0]-b[k][0],p[1]-b[k][1])<reach)inliers.push(i);});
      return {state,inliers,count:inliers.length,share:inliers.length/usable.length};
    }
    consensus(surface,uvs,pixels){
      const cv=this.cv,f=surface.f,n=uvs.length;
      const X=cv.matFromArray(n,1,cv.CV_32FC3,uvs.map(uv=>surface.point(uv)).flat()),x=cv.matFromArray(n,1,cv.CV_32FC2,pixels.map(p=>[p[0],p[1]]).flat());
      const K=cv.matFromArray(3,3,cv.CV_64F,[f,0,surface.cx,0,f,surface.cy,0,0,1]),D=new cv.Mat(),r=new cv.Mat(),t=new cv.Mat(),inl=new cv.Mat();let out=null;
      try{if(cv.solvePnPRansac(X,x,K,D,r,t,false,200,4,.99,inl,cv.SOLVEPNP_EPNP)&&t.data64F[2]>0)out=[...Surface.rotation(Array.from(r.data64F)),...t.data64F];}catch(error){/* degenerate points */}
      for(const o of [X,x,K,D,r,t,inl])o.delete();return out;
    }

    // ------------------------------------------------------------ pictures
    /** Corners spread over the whole mask, so bold print in one place cannot take every slot. */
    corners(gray,mask,count,gap){
      const cv=this.cv,out=new cv.Mat(),size=24,cells=new Map();cv.goodFeaturesToTrack(gray,out,count*4,.002,gap,mask||this.none,5,false,.04);
      const d=out.data32F,n=out.rows;
      for(let i=0;i<n;i++){const key=Math.floor(d[i*2]/size)+1000*Math.floor(d[i*2+1]/size);if(!cells.has(key))cells.set(key,[]);cells.get(key).push([d[i*2],d[i*2+1]]);}
      out.delete();const ps=[];
      for(let turn=0;ps.length<count&&ps.length<n;turn++)for(const cell of cells.values())if(cell[turn]&&ps.length<count)ps.push(cell[turn]);
      return ps;
    }
    describe(gray,mask,light=1){
      const cv=this.cv,k=new cv.KeyPointVector(),descriptors=new cv.Mat();this.orb.detectAndCompute(gray,mask||this.none,k,descriptors);
      const keys=[];for(let i=0;i<k.size();i++){const p=k.get(i).pt;keys.push([p.x,p.y]);}k.delete();return {keys,descriptors,light};
    }
    pair(view,now,index=false){
      if(view.descriptors.rows<2||now.descriptors.rows<2)return [];
      const cv=this.cv,m=new cv.DMatchVectorVector(),out=[],used=new Set();this.matcher.knnMatch(view.descriptors,now.descriptors,m,2);
      for(let i=0;i<m.size();i++){const pair=m.get(i);if(pair.size()>1){const a=pair.get(0),b=pair.get(1);
        if(a.distance<64&&a.distance<.8*b.distance&&(index||view.marks[a.queryIdx])&&!used.has(a.trainIdx)){used.add(a.trainIdx);out.push([index?a.queryIdx:view.marks[a.queryIdx],now.keys[a.trainIdx]]);}}pair.delete();}
      m.delete();return out;
    }
    track(a,b,points,window,levels,hint=null){
      if(!points.length)return {to:[],ok:[]};
      const cv=this.cv,p=cv.matFromArray(points.length,1,cv.CV_32FC2,points.flat()),q=hint?cv.matFromArray(points.length,1,cv.CV_32FC2,points.flatMap(([x,y])=>[x+hint[0],y+hint[1]])):copy(cv,p),status=new cv.Mat(),err=new cv.Mat();
      cv.calcOpticalFlowPyrLK(a,b,p,q,status,err,window,levels,this.criteria,cv.OPTFLOW_USE_INITIAL_FLOW,1e-4);
      const to=[],ok=[];for(let i=0;i<points.length;i++){const x=q.data32F[i*2],y=q.data32F[i*2+1];to.push([x,y]);ok.push(!!status.data[i]&&x>5&&y>5&&x<this.width-6&&y<this.height-6);}
      for(const o of [p,q,status,err])o.delete();return {to,ok};
    }
    /** The saved view as the camera would see it with the object at `state`. */
    redraw(view,state,near){
      const cv=this.cv,out=new cv.Mat(),size=new cv.Size(this.width,this.height);
      if(this.surface.kind==='plane'){
        const back=Surface.invert(view.state);if(!back){out.delete();return null;}
        const M=cv.matFromArray(3,3,cv.CV_64F,Surface.multiply(state,back));cv.warpPerspective(view.gray,out,M,size,cv.INTER_LINEAR,cv.BORDER_REPLICATE);M.delete();return out;
      }
      // Work out the lookup on a coarse grid and let OpenCV fill it in.
      const G=6,gw=Math.ceil(this.width/G)+1,gh=Math.ceil(this.height/G)+1,mx=new cv.Mat(gh,gw,cv.CV_32FC1),my=new cv.Mat(gh,gw,cv.CV_32FC1),lift=this.surface.lifter(state);
      mx.data32F.fill(-1e4);my.data32F.fill(-1e4);
      let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;for(const [x,y] of near){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
      for(let j=Math.max(0,Math.floor(y0/G)-3);j<=Math.min(gh-1,Math.ceil(y1/G)+3);j++)for(let i=Math.max(0,Math.floor(x0/G)-3);i<=Math.min(gw-1,Math.ceil(x1/G)+3);i++){
        const uv=lift(i*G,j*G),p=uv&&this.surface.project(uv,view.state);if(p){mx.data32F[j*gw+i]=p[0];my.data32F[j*gw+i]=p[1];}
      }
      const A=cv.matFromArray(2,3,cv.CV_64F,[1/G,0,0,0,1/G,0]),X=new cv.Mat(),Y=new cv.Mat(),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP;
      cv.warpAffine(mx,X,A,size,flags,cv.BORDER_REPLICATE);cv.warpAffine(my,Y,A,size,flags,cv.BORDER_REPLICATE);
      cv.remap(view.gray,out,X,Y,cv.INTER_LINEAR,cv.BORDER_REPLICATE);
      for(const o of [mx,my,A,X,Y])o.delete();return out;
    }

    fail(reason){this.lost=true;this.reason=reason;return this.result();}
    result(){
      const valid=!!this.surface&&!!this.state&&!this.lost;
      return {valid,reason:this.reason,model:this.model,state:valid?this.state:null,surface:this.surface?this.surface.spec:null,outline:this.outline||null,gain:this.gain,
        diagnostics:{matches:this.matches,share:this.share,views:this.views.length,shape:this.surface?.kind??null,settled:this.settled,held:this.held}};
    }
  }

  /** A homography is only known up to its sign: choose the one with the matched points in front of the camera. */
  function facing(H,points){let w=0;for(const p of points)w+=Math.sign(H[6]*p[0]+H[7]*p[1]+H[8]);return w<0?H.map(v=>-v):H;}
  // Mat.clone() shares its pixels in OpenCV.js, so copies are made by hand.
  function copy(cv,m){const out=new cv.Mat();m.copyTo(out);return out;}
  /** Similarity of the 9x9 patches around p in a and q in b, from -1 to 1. */
  function alike(a,b,p,q){
    const R=4,ax=Math.round(p[0]),ay=Math.round(p[1]),bx=Math.round(q[0]),by=Math.round(q[1]),w=a.cols,h=a.rows,A=a.data,B=b.data;
    if(ax<R||ay<R||bx<R||by<R||ax>=w-R||ay>=h-R||bx>=w-R||by>=h-R)return -1;
    let sa=0,sb=0,aa=0,bb=0,ab=0;
    for(let y=-R;y<=R;y++){let i=(ay+y)*w+ax-R,j=(by+y)*w+bx-R;for(let x=0;x<=2*R;x++){const u=A[i++],v=B[j++];sa+=u;sb+=v;aa+=u*u;bb+=v*v;ab+=u*v;}}
    const n=81,va=aa-sa*sa/n,vb=bb-sb*sb/n;return va<n*4||vb<n*2?-1:(ab-sa*sb/n)/Math.sqrt(va*vb);
  }
  /** How much brighter the frame is than the redrawn view, at matched points. */
  function brightness(a,b,ps,qs){
    let s=0,t=0;for(let i=0;i<ps.length;i++){s+=a.data[Math.round(ps[i][1])*a.cols+Math.round(ps[i][0])];t+=b.data[Math.round(qs[i][1])*b.cols+Math.round(qs[i][0])];}
    return (t+1)/(s+1);
  }

  /** Box, corners and proportions of the outline. */
  function describe(cv,region,point,loose=false){
    const list=new cv.MatVector(),tree=new cv.Mat();cv.findContours(region,list,tree,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);tree.delete();
    let best=null,most=0;for(let i=0;i<list.size();i++){const c=list.get(i),a=cv.contourArea(c);if(a>most){best?.delete();best=c;most=a;}else c.delete();}
    list.delete();if(!best)return null;
    const w=region.cols,h=region.rows,r=cv.boundingRect(best),m=cv.moments(best),hull=new cv.Mat();cv.convexHull(best,hull);
    const hullArea=cv.contourArea(hull),length=cv.arcLength(hull,true);let quad=null;
    for(let e=.02;e<=.08&&!quad;e+=.01){
      const poly=new cv.Mat();cv.approxPolyDP(hull,poly,e*length,true);
      if(poly.rows===4){
        const q=[0,1,2,3].map(i=>[poly.data32S[i*2],poly.data32S[i*2+1]]);
        const cut=q.some(([x,y])=>x<3||y<3||x>w-4||y>h-4);
        if(!cut&&cv.contourArea(poly)>.88*hullArea&&most>.93*hullArea)quad=order(q);
      }
      poly.delete();
    }
    if(!quad&&loose){
      const q=fourSides(Array.from({length:hull.rows},(_,i)=>[hull.data32S[i*2],hull.data32S[i*2+1]]));
      if(q&&most>.85*q.area&&!q.corners.some(([x,y])=>x<3||y<3||x>w-4||y>h-4))quad=order(q.corners);
    }
    best.delete();hull.delete();
    const cx=m.m10/m.m00,cy=m.m01/m.m00,at=point&&region.data[Math.round(point[1])*w+Math.round(point[0])]?point:[cx,cy];
    // Long direction of the outline, kept pointing down the picture.
    const long=.5*Math.atan2(2*m.mu11,m.mu20-m.mu02),strength=Math.hypot(2*m.mu11,m.mu20-m.mu02)/(m.mu20+m.mu02);
    let axis=[Math.cos(long),Math.sin(long)];if(strength<.25||Math.abs(axis[1])<.5)axis=[0,1];if(axis[1]<0)axis=[-axis[0],-axis[1]];
    // Edges either side of the tap, across that direction.
    const across=[axis[1],-axis[0]],inside=(x,y)=>{x=Math.round(x);y=Math.round(y);return x>=0&&y>=0&&x<w&&y<h&&region.data[y*w+x]>0;};
    const reach=(p,s)=>{let k=0;while(k<w+h&&(inside(p[0]+s*k*across[0],p[1]+s*k*across[1])||inside(p[0]+s*(k+3)*across[0],p[1]+s*(k+3)*across[1])))k++;return k-1;};
    const cuts=[];for(let k=-6;k<=6;k++){const p=[at[0]+axis[0]*k*r.height*.03,at[1]+axis[1]*k*r.height*.03];if(inside(...p))cuts.push([reach(p,-1),reach(p,1)]);}
    const middle=i=>{const v=cuts.map(c=>c[i]).sort((a,b)=>a-b);return v[v.length>>1]??0;},l=middle(0),g=middle(1),spread=cuts.map(c=>c[0]+c[1]);
    const left=[at[0]-l*across[0],at[1]-l*across[1]],right=[at[0]+g*across[0],at[1]+g*across[1]];
    const even=spread.length>8&&Math.max(...spread)-Math.min(...spread)<.2*(l+g),open=left[0]>3&&right[0]<w-4;
    const round=!quad&&even&&open&&r.height>.9*(l+g);
    // Straight sides that narrow to a neck.
    return {box:[r.x,r.y,r.x+r.width,r.y+r.height],quad,point:at,axis,left,right,open,round,bottle:round&&most<.945*hullArea};
  }
  /** The four-sided shape around a convex outline, found by dropping the side that adds the least area until four are left. */
  function fourSides(p){
    const area=q=>Math.abs(q.reduce((s,a,i)=>{const b=q[(i+1)%q.length];return s+a[0]*b[1]-a[1]*b[0];},0))/2;p=p.slice();
    while(p.length>4){
      const n=p.length;let least=Infinity,at=0,corner=null;
      for(let i=0;i<n;i++){
        // Side b-c goes when a-b and d-c meet beyond it.
        const [a,b,c,d]=[0,1,2,3].map(k=>p[(i+k)%n]),ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-d[0],vy=c[1]-d[1],det=ux*vy-uy*vx;if(Math.abs(det)<1e-6)continue;
        const t=((c[0]-b[0])*vy-(c[1]-b[1])*vx)/det,s=((c[0]-b[0])*uy-(c[1]-b[1])*ux)/det;if(t<0||s<0)continue;
        const x=[b[0]+t*ux,b[1]+t*uy],more=area([b,x,c]);if(more<least){least=more;at=i;corner=x;}
      }
      if(!corner)return null;
      const drop=[(at+1)%n,(at+2)%n];p[drop[0]]=corner;p.splice(drop[1],1);
    }
    return p.length===4?{corners:p,area:area(p)}:null;
  }
  /** Four corners as top-left, top-right, bottom-right, bottom-left. */
  function order(q){
    const c=[0,1].map(k=>(q[0][k]+q[1][k]+q[2][k]+q[3][k])/4),s=q.slice().sort((a,b)=>Math.atan2(a[1]-c[1],a[0]-c[0])-Math.atan2(b[1]-c[1],b[0]-c[0]));
    let top=0,best=Infinity;for(let i=0;i<4;i++){const v=s[i][0]+s[i][1];if(v<best){best=v;top=i;}}
    return [0,1,2,3].map(i=>s[(top+i)%4]);
  }
  /** Which way a flat side faces, from the direction of every edge around the tap:
   *  print and borders mostly run along two directions at right angles. Returns those
   *  directions in camera space as {right, down}, or null when the edges do not agree. */
  function squareTo(cv,gray,o,region){
    const w=gray.cols,h=gray.rows,f=Surface.FOCAL*Math.max(w,h),near=.35*Math.min(o.box[2]-o.box[0],o.box[3]-o.box[1]);
    if(o.bottle)return null;
    const soft=new cv.Mat(),gx=new cv.Mat(),gy=new cv.Mat();
    cv.GaussianBlur(gray,soft,new cv.Size(5,5),1.1);cv.Sobel(soft,gx,cv.CV_16S,1,0);cv.Sobel(soft,gy,cv.CV_16S,0,1);
    const X=gx.data16S,Y=gy.data16S;let edges=[];
    for(let y=Math.max(4,o.box[1]);y<Math.min(h-4,o.box[3]);y++)for(let x=Math.max(4,o.box[0]);x<Math.min(w-4,o.box[2]);x++){
      const i=y*w+x;if(!region[i])continue;
      const u=X[i],v=Y[i],m=Math.hypot(u,v);if(m<40)continue;
      // Only the crest of each edge, where its direction is cleanest.
      const k=Math.abs(u)>Math.abs(v)?1:w;if(m<Math.hypot(X[i-k],Y[i-k])||m<Math.hypot(X[i+k],Y[i+k]))continue;
      // The object's own border says more about its shape than its print does.
      const border=region[i-4]&&region[i+4]&&region[i-4*w]&&region[i+4*w]?1:3;
      edges.push({x:(x-w/2)/f,y:(y-h/2)/f,ux:-v/m,uy:u/m,weight:border*Math.min(m,250)*Math.exp(-((x-o.point[0])**2+(y-o.point[1])**2)/(2*near*near))});
    }
    for(const m of [soft,gx,gy])m.delete();
    if(edges.length<200)return null;
    edges=edges.sort((a,b)=>b.weight-a.weight).slice(0,2400);
    const few=edges.filter((e,i)=>i%6===0),ray=[(o.point[0]-w/2)/f,(o.point[1]-h/2)/f,1],eye=Surface.unit(ray);
    // Share of the edges that run along one of the two directions, allowing about four degrees.
    const agree=(R,list)=>{
      let x=0,y=0,all=0;
      for(const e of list){
        const px=R[0]-e.x*R[6],py=R[3]-e.y*R[6],qx=R[1]-e.x*R[7],qy=R[4]-e.y*R[7];all+=e.weight;
        const s=(px*e.uy-py*e.ux)**2/(px*px+py*py)/.005,t=(qx*e.uy-qy*e.ux)**2/(qx*qx+qy*qy)/.005;
        if(s<t){if(s<1)x+=e.weight*(1-s);}else if(t<1)y+=e.weight*(1-t);
      }
      return (x+y+Math.min(x,y))/all;
    };
    const facing=R=>Math.abs(R[2]*eye[0]+R[5]*eye[1]+R[8]*eye[2]),front=eyeToZ(eye),tries=[];
    for(let lean=0;lean<1.15;lean+=.16)for(let k=0,n=lean?Math.round(4+lean*18):1;k<n;k++){
      const a=k*2*Math.PI/n,tilt=Surface.multiply(front,Surface.rotation([Math.cos(a)*lean,Math.sin(a)*lean,0]));
      for(let roll=-Math.PI/4;roll<Math.PI/4;roll+=.1){const R=Surface.multiply(tilt,Surface.rotation([0,0,roll]));tries.push({R,s:agree(R,few)});}
    }
    tries.sort((a,b)=>b.s-a.s);let best=null;
    for(const start of tries.slice(0,6)){
      let {R}=start,s=agree(R,edges);
      for(const step of [.06,.03,.015,.007])for(let again=true,n=0;again&&n<10;n++){
        again=false;for(let k=0;k<6;k++){const turn=[0,0,0];turn[k>>1]=k&1?step:-step;const next=Surface.multiply(R,Surface.rotation(turn)),v=agree(next,edges);if(v>s&&facing(next)>.35){R=next;s=v;again=true;}}
      }
      if(!best||s>best.s)best={R,s};
    }
    const {R}=best;if(best.s<.25)return null;
    return {right:[R[0],R[3],R[6]],down:[R[1],R[4],R[7]],agree:best.s};
  }
  /** Rotation whose third column looks along `eye`, without added roll. */
  function eyeToZ(e){const x=Surface.unit(Surface.cross([0,1,0],e)),y=Surface.cross(e,x);return [x[0],y[0],e[0],x[1],y[1],e[1],x[2],y[2],e[2]];}
  const leaning=(o,width,height,tilt)=>Surface.cylinderFrom({width,height,left:o.left,right:o.right,axis:o.axis,tilt});
  function candidates(o,width,height){
    const list=[new Surface.Plane({kind:'plane',width,height})];
    if(o.open&&o.right[0]-o.left[0]>=12)for(const tilt of [0,.3,-.3,.6]){const c=leaning(o,width,height,tilt);if(c)list.push(c);}
    return list;
  }
  return {Tracker,MAX_EDGE,alike,order};
});
