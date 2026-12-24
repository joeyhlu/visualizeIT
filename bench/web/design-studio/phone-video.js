/* Puts a design on a recorded video inside the phone's browser. Answers the same requests as
 * bench/video_studio.py does on a computer, so bench/web/video/video.js works with either.
 *
 * The clip is read twice. First the tracker follows the tapped object from the tapped moment
 * forwards and backwards, then again where it was lost or where it had not yet learned the
 * object's shape. A flat side is then outlined in several frames, because only that side lines up in
 * all of them. Then every frame is drawn with its own measured position and encoded. */
(function(root){
  'use strict';
  const MAX_SECONDS=90,TRACK_EDGE=480,TAP_EDGE=960,OUT_EDGE=1920,CHUNK=45,FLASH=4,LOOKS=6;
  const Surface=root.PhoneSurface,Overlay=root.PhoneOverlay;
  const canvas=(w=1,h=1)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
  const PLAIN='There is too little print there to follow. Tap a printed part of the object.';
  let library=null;
  const media=()=>library||=import(new URL('phone-runtime/mediabunny.min.mjs',document.baseURI).href);
  class Cancelled extends Error {}
  const unplayable=codec=>Error(codec==='hevc'?'This browser cannot open HEVC (H.265) videos. Open the page in Chrome, or set your camera to H.264 and film again.':'This phone cannot play this kind of video. Try one from its own camera.');

  /** Trimmed videos keep earlier frames with times below zero, and some decoders stop at those. Theirs are moved up and back. */
  const Decoder=root.VideoDecoder;let early=0;
  if(Decoder)root.VideoDecoder=class extends Decoder {
    constructor({output,error}){
      const shift=early;
      super({error,output:shift?frame=>{const {timestamp,duration}=frame,moved=new VideoFrame(frame,{timestamp:timestamp-shift,duration:duration??undefined});frame.close();output(moved);}:output});
      this.shift=shift;
    }
    decode(chunk){
      if(!this.shift)return super.decode(chunk);
      const data=new Uint8Array(chunk.byteLength);chunk.copyTo(data);
      super.decode(new EncodedVideoChunk({type:chunk.type,timestamp:chunk.timestamp+this.shift,duration:chunk.duration??undefined,data}));
    }
  };

  /** Outlines the tapped object in phone-segment-worker.js. */
  class Segmenter {
    constructor(){this.serial=0;this.waiting=new Map();}
    open(){
      if(this.opened)return this.opened;
      const worker=this.worker=root.phoneSegmentWorker();
      const fail=()=>{for(const w of this.waiting.values())w.reject(Error('The object finder could not run. Reload the page.'));this.waiting.clear();worker.terminate();this.opened=null;};
      worker.onerror=fail;
      worker.onmessage=({data})=>{const w=this.waiting.get(data.id);if(!w)return;this.waiting.delete(data.id);data.type==='error'?w.reject(Error(data.error)):w.resolve(data);};
      this.opened=this.ask('initialize');this.opened.catch(fail);return this.opened;
    }
    ask(type,body={},transfer=[]){const id=++this.serial;return new Promise((resolve,reject)=>{this.waiting.set(id,{resolve,reject});this.worker.postMessage({id,type,epoch:1,...body},transfer);});}
    async outline(picture,point){
      await this.open();const image=await createImageBitmap(picture),tag={width:picture.width,height:picture.height};
      return new Uint8Array((await this.ask('process',{image,tag,strokes:[{points:[point]}]},[image])).mask);
    }
  }

  /** Works out the camera's path in phone-scene-worker.js. Optional: without it the object's own print is followed. */
  class Path {
    constructor(){this.serial=0;this.waiting=new Map();}
    ask(type,body={},transfer=[]){
      if(!this.worker){
        const worker=this.worker=new Worker('phone-scene-worker.js');
        worker.onmessage=({data:{id,answer,error}})=>{const w=this.waiting.get(id);this.waiting.delete(id);error?w?.reject(Error(error)):w?.resolve(answer);};
        worker.onerror=()=>this.close();
      }
      const id=++this.serial;return new Promise((resolve,reject)=>{this.waiting.set(id,{resolve,reject});this.worker.postMessage({id,type,...body},transfer);});
    }
    close(){this.worker?.terminate();this.worker=null;for(const w of this.waiting.values())w.reject(new Cancelled('Stopped.'));this.waiting.clear();}
  }

  const job={id:'phone',state:'ready',step:'',done:0,frames:1,seconds:0,solved:true,error:null,warning:null,version:0};
  const segmenter=new Segmenter(),tracker=new root.PhoneTrackerClient({alone:true});
  let clip=null,spot=null,serial=0,painter=null,result=null,handed=null,awake=null,making=null;

  // ---------------------------------------------------------------- the clip
  async function open(file,progress){
    if(!root.VideoDecoder||!root.VideoEncoder)throw Error(/Android/.test(navigator.userAgent)?'This browser cannot edit videos. Open the page in Chrome or Samsung Internet.':'This browser cannot edit videos. On an iPhone, update to iOS 16.4 or later.');
    stop();clip?.finder?.close();clip?.input.dispose?.();clip=null;progress('Opening the video');
    const M=await media(),input=new M.Input({source:new M.BlobSource(file),formats:M.ALL_FORMATS});
    let video;try{video=await input.getPrimaryVideoTrack();}catch(error){throw Error('This file could not be opened as a video.');}
    if(!video)throw Error('This file could not be opened as a video.');
    const codec=await video.getCodec();early=0;if(!await video.canDecode())throw unplayable(codec);
    // Times of all frames, read without decoding them.
    const times=[];let least=0;for await(const packet of new M.EncodedPacketSink(video).packets(undefined,undefined,{metadataOnly:true})){least=Math.min(least,packet.timestamp);if(packet.timestamp>=0)times.push(packet.timestamp);}
    early=Math.ceil(-least*1e6);
    if(times.length<2)throw Error('This video has no moving picture.');
    times.sort((a,b)=>a-b);const seconds=(times.at(-1)-times[0])*times.length/(times.length-1);
    if(seconds>MAX_SECONDS+1)throw Error(`This video is ${Math.round(seconds)} seconds long. Choose one of up to ${MAX_SECONDS} seconds.`);
    const width=await video.getDisplayWidth(),height=await video.getDisplayHeight();
    clip={M,input,video,audio:await input.getPrimaryAudioTrack(),sink:new M.VideoSampleSink(video),times,index:new Map(times.map((t,i)=>[Math.round(t*1e5),i])),width,height};
    // Some phones say yes to a video and then fail on it.
    try{await still(0,64);}catch(error){clip=null;throw unplayable(codec);}
    segmenter.open().catch(()=>{});tracker.open().catch(()=>{});
    Object.assign(job,{state:'ready',step:'',done:0,frames:times.length,seconds,error:null,warning:null});spot=null;
    return {...job};
  }
  const within=(edge,even=false)=>{const s=Math.min(1,edge/Math.max(clip.width,clip.height)),side=v=>even?2*Math.round(v*s/2):Math.round(v*s);return [side(clip.width),side(clip.height)];};
  /** Decoded frames first..last with their numbers. The caller's body must finish with a frame before the next. */
  async function*frames(first,last){
    const {sink,times,index}=clip;
    for await(const sample of sink.samples(times[first],last+1<times.length?times[last+1]:Infinity)){
      const n=index.get(Math.round(sample.timestamp*1e5));
      try{if(n!==undefined&&n>=first&&n<=last)yield [n,sample];}finally{sample.close();}
    }
  }
  async function still(n,edge){
    const c=canvas(...within(edge)),sample=await clip.sink.getSample(clip.times[n]+1e-5);if(!sample)throw Error('This moment could not be read.');
    try{sample.draw(c.getContext('2d'),0,0,c.width,c.height);}finally{sample.close();}
    return c;
  }
  const small=canvas(),smallContext=small.getContext('2d',{willReadFrequently:true});
  /** What the tracker looks at: a small grey copy. */
  function grey(draw){
    const [width,height]=within(TRACK_EDGE);if(small.width!==width||small.height!==height){small.width=width;small.height=height;}
    draw(smallContext,width,height);return {gray:greyOf(smallContext,width,height),width,height,timestamp:0};
  }
  function greyOf(context,width,height){
    const d=context.getImageData(0,0,width,height).data,gray=new Uint8Array(width*height);for(let i=0,j=0;i<gray.length;i++,j+=4)gray[i]=(d[j]*77+d[j+1]*150+d[j+2]*29)>>8;return gray;
  }

  // ---------------------------------------------------------------- following the object
  async function outline({x,y,frame}){
    const mine={frame,states:[],cancelled:false,waiting:[]};stop();spot=mine;
    const picture=await still(frame,TAP_EDGE);check(mine);
    const mask=await segmenter.outline(picture,{x,y});check(mine);
    await tracker.open();mine.first=grey((g,w,h)=>g.drawImage(picture,0,0,w,h));
    const copy=()=>({...mine.first,gray:mine.first.gray.slice()});mine.copy=copy;
    await tracker.start(copy(),++serial);check(mine);
    const taken=await tracker.setMask({mask,width:picture.width,height:picture.height,point:{x,y}});check(mine);
    // Without print of its own, the object can still be placed by its outline and the scene around it.
    mine.plain=!taken?.valid;if(!taken?.surface||!taken.outline)throw Error(PLAIN);
    if(mine.plain)taken.state=Surface.fromSpec(taken.surface).start;
    // The mask cuts the design to the object, so it is drawn at the tapped moment's size.
    mine.cut=mask;mine.mask=stencil(mask,picture.width,picture.height);mine.point={x,y};
    mine.places=new Map();mine.outline=taken.outline;record(mine,frame,{...taken,valid:true});job.solved=false;
    mine.path=survey(mine).catch(()=>null);
    // Reading the clip twice at once is quicker, but large frames could fill the memory of a phone.
    const tight=clip.width*clip.height>3e6||navigator.deviceMemory<4;
    mine.followed=(tight?mine.path.then(()=>{check(mine);return follow(mine);}):follow(mine)).then(()=>anchor(mine)).then(()=>{if(mine.plain&&!mine.anchored)throw Error(PLAIN);}).then(()=>refine(mine)).then(()=>{mine.done=1;job.solved=true;}).catch(error=>{mine.failed=error;for(const w of mine.waiting.splice(0))w.reject(error);if(mine===spot)job.solved=true;throw error;});mine.followed.catch(()=>{});
    return {outline:border(mask,picture.width,picture.height)};
  }
  function stencil(mask,width,height){
    const c=canvas(width,height),g=c.getContext('2d'),shape=g.createImageData(width,height);
    for(let i=0;i<mask.length;i++)shape.data[i*4+3]=mask[i];g.putImageData(shape,0,0);return c;
  }
  /** The camera's path through the clip, or null. The same clip gives the same path, whatever is tapped. */
  function survey(){
    const own=clip;if(own.path)return own.path;
    const path=own.finder=new Path();
    return own.path=(async()=>{
      const [width,height]=within(TRACK_EDGE),c=canvas(width,height),g=c.getContext('2d',{willReadFrequently:true});await path.ask('begin',{width,height});let pending=null;
      for await(const [,sample] of frames(0,own.times.length-1)){
        if(own!==clip)throw new Cancelled('Stopped.');sample.draw(g,0,0,width,height);const gray=greyOf(g,width,height);
        await pending;pending=path.ask('add',{gray},[gray.buffer]);
      }
      await pending;const r=await path.ask('solve');path.close();return r&&{...r,size:{width,height,f:r.f}};
    })().catch(error=>{path.close();throw error;});
  }
  /** Where the object's own print was not enough, place its shape in the scene and let the camera's path carry it. */
  async function anchor(mine){
    const path=await mine.path;check(mine);const {states,frame,point}=mine;if(!path||!path.cameras[frame])return;
    const {cameras,size}=path,{width:w,height:h}=size,held=[];states.forEach((s,n)=>{if(!s.lost&&cameras[n])held.push(n);});
    const outline=mine.outline,last=states[held.at(-1)??frame]?.surface||states[frame].surface,S=root.PhoneScene;
    const follow=(n,x,y)=>{const s=states[n],f=Surface.fromSpec(s.surface),uv=f.lift(x,y,f.start),p=uv&&f.project(uv,s.state);return p&&p[2]>.2?[p[0],p[1]]:null;};
    const place=(x,y)=>{const seen=[[cameras[frame],[x,y]]];for(let i=0;i<held.length;i+=Math.max(1,Math.floor(held.length/24))){const p=follow(held[i],x,y);if(p)seen.push([cameras[held[i]],p]);}return S.locate(size,seen);};
    const o=S.eye(cameras[frame]),far=X=>Math.hypot(X[0]-o[0],X[1]-o[1],X[2]-o[2]),tapped=place(point.x*w,point.y*h);
    // Fixed points inside the outline tell how far away it is when its print did not.
    const cut=mine.cut,wide=mine.mask.width,visible=path.points.filter(p=>p.from<=frame&&p.to>=frame).map(p=>p.X),inside=visible.filter(X=>{const p=S.spot(size,cameras[frame],X);if(!p||p[0]<0||p[1]<0||p[0]>=w||p[1]>=h)return false;return cut[Math.round(p[1]*(wide/w))*wide+Math.round(p[0]*(wide/w))]>0;});
    let depth=null;if(tapped&&tapped.angle>.04&&tapped.off<3)depth=far(tapped.X);else if(inside.length>4){const d=inside.map(far).sort((a,b)=>a-b);depth=d[Math.floor(d.length*.3)];}
    // What is seen around its foot stands about as far away as the object itself.
    const known=!!depth,near=(()=>{const b=outline.box,span=b[2]-b[0],d=visible.map(X=>[S.spot(size,cameras[frame],X),X]).filter(([p])=>p&&p[0]>b[0]-span&&p[0]<b[2]+span&&p[1]>b[3]-.25*span&&p[1]<b[3]+.4*span).map(([,X])=>far(X)).sort((x,y)=>x-y);return d.length>5?d[d.length>>1]:null;})();
    depth=depth||near;if(!depth)return;
    const beam=S.beam(size,cameras[frame],[point.x*w,point.y*h]);let found=null,flat=null,round=null;
    /** Outline the object in frames from all around, and fit the round shape those outlines share. */
    const around=async(depth,known)=>{
      const full={...outline,point:[point.x*w,point.y*h]},reach=known?[.8,1,1.2]:[.65,.8,1,1.2,1.5];let X=beam.map((v,i)=>o[i]+v*depth);
      const eligible=[];cameras.forEach((c,n)=>{const p=c&&S.spot(size,c,X);if(p&&p[0]>.12*w&&p[0]<.88*w&&p[1]>.1*h&&p[1]<.9*h)eligible.push(n);});
      const views=[{camera:cameras[frame],mask:cut,wide}],many=9;
      const choice=[...new Set(Array.from({length:many},(_,j)=>eligible[Math.floor((j+.5)*eligible.length/many)]))].filter(n=>n!==undefined&&Math.abs(n-frame)>=4).sort((a,b)=>Math.abs(a-frame)-Math.abs(b-frame));
      for(const n of choice){
        // A guessed distance is corrected from the nearest frames before the far ones are looked at.
        if(!known&&views.length===4){const s=S.roundShape(size,views,full,reach.map(k=>k*depth));if(s&&s.off<4)X=s.P;}
        const p=S.spot(size,cameras[n],X),view=await still(n,TAP_EDGE);check(mine);
        try{views.push({camera:cameras[n],mask:await segmenter.outline(view,{x:p[0]/w,y:p[1]/h}),wide:view.width});}catch(error){/* no outline from here */}check(mine);
      }
      return views.length>=3&&S.roundShape(size,views,full,reach.map(k=>k*depth));
    };
    if(!outline.quad||last.kind==='cylinder'){
      round=await around(depth,known);
      // Print seen through clear glass lies behind it, and then the outlines were taken beside the object.
      if(known&&near&&outline.round&&(!round||round.off>.8)){const again=await around(near,false);mine.again=again&&[again.off,again.k,again.used,again.turn,near/depth];if(again&&again.used>=7&&again.off<.8)round=again;}
    }
    {
      const points=[],weights=[],b=outline.box,span=.3*Math.min(b[2]-b[0],b[3]-b[1]),close=p=>Math.exp(-((p[0]-point.x*w)**2+(p[1]-point.y*h)**2)/(2*span*span));
      if(held.length>8)for(let i=1;i<8;i++)for(let j=1;j<8;j++){const x=b[0]+(b[2]-b[0])*i/8,y=b[1]+(b[3]-b[1])*j/8,q=place(x,y);if(q&&q.angle>.04&&q.off<2){points.push(q.X);weights.push(close([x,y]));}}
      for(const Y of inside){points.push(Y);weights.push(close(S.spot(size,cameras[frame],Y)));}
      const shape=S.flatShape(points,weights,.012*depth);flat=shape;
      if(shape&&shape.share>.35){const m=.15;found=S.flatStates(size,cameras,frame,shape,[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]].map(([x,y])=>[x+(m*(b[0]+b[2])/2-m*x),y+(m*(b[1]+b[3])/2-m*y)]));}
    }
    /** How a shape compares with the print that was followed. */
    const compare=(kind,made)=>{
      if(!made)return null;const f=Surface.fromSpec(made.surface),uv=f.lift(point.x*w,point.y*h,f.start),spot=n=>{const p=made.states[n]&&uv&&f.project(uv,made.states[n]);return p&&p[2]>.1&&p[0]>0&&p[1]>0&&p[0]<w&&p[1]<h?p:null;};
      const gaps=held.map(n=>{const a=follow(n,point.x*w,point.y*h),p=spot(n);return a?p?Math.hypot(a[0]-p[0],a[1]-p[1]):w:null;}).filter(v=>v!==null).sort((a,b)=>a-b);
      let missed=0,could=0;made.states.forEach((s,n)=>{if(spot(n)){could++;if(states[n].lost)missed++;}});
      return {kind,...made,gap:gaps.length>10?gaps[Math.floor(.7*gaps.length)]:null,missed,could};
    };
    // An outline that keeps one width from every side is round. Print that lies on one plane speaks against it, and the print's movement settles it.
    const sure=round&&round.used>=5&&round.off<4,flatOne=compare('flat',found),roundOne=compare('round',sure&&S.roundStates(size,cameras,frame,round,outline.axis));
    let pick=sure&&(outline.round||last.kind==='cylinder'||round.off<1.2&&!(flat?.share>.7))?roundOne:flatOne||(last.kind==='cylinder'?null:roundOne);
    if(flatOne&&roundOne&&flatOne.gap!==null){const [a,b]=flatOne.gap<roundOne.gap?[flatOne,roundOne]:[roundOne,flatOne];if(b.gap>2*a.gap+2)pick=a;}
    const proven=sure&&round.used>=7&&round.off<.8&&round.turn>1;if(proven)pick=roundOne;
    mine.report={round:round&&[round.off,round.k,round.used,round.turn],flat:flat?.share,gaps:[flatOne?.gap,roundOne?.gap],again:mine.again,pick:pick?.kind,missed:pick?.missed,could:pick?.could,looks:outline.round,quad:!!outline.quad,was:last.kind};
    if(!pick)return;const agreed=pick.gap===null||pick.gap<=.04*w||proven;if(agreed)mine.kind=pick.kind;
    // Both ways have to agree where the print was followed; if not, the object itself was moved.
    if(!agreed)return;
    // A round object's outlines measure it better than its print does, so they are used even when nothing was missed.
    const whole=held.every(n=>pick.states[n]);if(!(pick.kind==='round'&&whole&&round.off<1.5)&&pick.missed<Math.max(FLASH,.03*pick.could))return;found=pick;
    let gain=1;const gains=states.map(s=>s.lost?gain:gain=s.gain);
    found.states.forEach((state,n)=>{states[n]=state?{state,surface:found.surface,outline,gain:gains[n]}:{lost:true};});mine.anchored=true;mine.places.clear();
  }
  /** Outline the object again in other frames, keep what lies on the tapped flat side in most of them,
   *  and lay the design out where that side is seen best rather than where it was tapped. */
  async function refine(mine){
    const {states,frame,cut,point}=mine,{width:w,height:h}=mine.first,first=states[frame].surface,key=JSON.stringify(first),wide=mine.mask.width;
    if(first.kind!=='plane'||(mine.kind?mine.kind==='round':states[frame].outline.round))return;       // a bottle can look flat, but has no flat side
    const seen=[];states.forEach((s,n)=>{if(!s.lost&&JSON.stringify(s.surface)===key)seen.push(n);});
    // The best view shows the side largest around the tap: close and from the front.
    const where=n=>Surface.apply(states[n].state,point.x*w,point.y*h),inside=(p,m)=>p&&p[0]>m*w&&p[0]<(1-m)*w&&p[1]>m*h&&p[1]<(1-m)*h;
    const open=n=>{
      const H=states[n].state,p=where(n);if(!inside(p,.2))return 0;
      const a=Surface.apply(H,point.x*w+4,point.y*h),b=Surface.apply(H,point.x*w,point.y*h+4),ux=(a[0]-p[0])/4,uy=(a[1]-p[1])/4,vx=(b[0]-p[0])/4,vy=(b[1]-p[1])/4;
return Math.sqrt(Math.abs(ux*vy-uy*vx));
    };
    const best=seen.reduce((a,n)=>open(n)>1.05*open(a)?n:a,frame),back=Surface.invert(states[best].state);if(!back)return;
    const yes=new Uint8Array(w*h),known=new Uint8Array(w*h);let looks=0;
    const vote=(mask,n)=>{
      const M=Surface.multiply(states[n].state,back),k=wide/w,tall=mask.length/wide;looks++;
      for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){
        const q=M[6]*x+M[7]*y+M[8],u=Math.round((M[0]*x+M[1]*y+M[2])/q*k),v=Math.round((M[3]*x+M[4]*y+M[5])/q*k);
        if(q>0&&u>=0&&v>=0&&u<wide&&v<tall){known[i]++;if(mask[v*wide+u])yes[i]++;}
      }
    };
    vote(cut,frame);let picture=null;
    const spread=Array.from({length:LOOKS},(_,j)=>seen[Math.floor((j+.5)*seen.length/LOOKS)]);
    for(const n of new Set([best,...spread])){
      const p=where(n);if(n===frame||n===undefined||!inside(p,.05))continue;
      const view=await still(n,TAP_EDGE);check(mine);if(n===best)picture=view;
      try{vote(await segmenter.outline(view,{x:p[0]/w,y:p[1]/h}),n);}catch(error){/* no outline from here */}check(mine);
    }
    if(looks<3)return;
    const kept=new Uint8Array(w*h);let size=0;for(let i=0;i<kept.length;i++)if(known[i]&&yes[i]>=.75*known[i]){kept[i]=255;size++;}
    if(size<.01*kept.length)return;
    const gray=picture?grey((g,a,b)=>g.drawImage(picture,0,0,a,b)).gray:mine.first.gray.slice();
    const answer=await tracker.reshape({gray,mask:kept.slice()});check(mine);const side=answer?.side;if(!side)return;
    const place=new Overlay.Placement(Surface.fromSpec(first),side),to=states[best].state;
    mine.place={surface:place.surface,at:(a,b)=>{const p=place.at(a,b);return p&&Surface.apply(back,p[0],p[1]);}};
    // The design may cover the side as every frame showed it, so carry that outline to the tapped moment.
    const mask=new Uint8Array(cut.length),k=w/wide;
    for(let i=0;i<mask.length;i++){const p=Surface.apply(to,(i%wide)*k,Math.floor(i/wide)*k),x=p?Math.round(p[0]):-1,y=p?Math.round(p[1]):-1;if(x>=0&&y>=0&&x<w&&y<h&&kept[y*w+x])mask[i]=255;}
    mine.mask=stencil(mask,wide,cut.length/wide);
  }
  function check(mine){if(mine.cancelled||mine!==spot)throw new Cancelled('Stopped.');}
  function record(mine,n,r){
    mine.states[n]=r?.valid?{state:r.state,surface:r.surface,outline:r.outline,gain:r.gain,model:r.model}:{lost:true,model:r?.model};
    mine.model=r?.model??mine.model;mine.waiting=mine.waiting.filter(w=>w.n!==n||(w.resolve(),false));
  }
  /** Follow from frame `from`, whose position is known, to frame `to` in either direction. */
  async function run(mine,from,to,step){
    let pending=null;const seen=new Set(),settle=async()=>{if(!pending)return;const [n,answer]=pending;pending=null;seen.add(n);record(mine,n,await answer);check(mine);step?.();};
    if(to>from)for await(const [n,sample] of frames(from+1,to)){const g=grey((c,w,h)=>sample.draw(c,0,0,w,h));await settle();check(mine);pending=[n,tracker.update(g)];}
    else for(let end=from-1;end>=to;end-=CHUNK){
      // Video can only be decoded forwards, so go back in short pieces.
      const piece=[];for await(const [n,sample] of frames(Math.max(to,end-CHUNK+1),end)){piece.push([n,grey((c,w,h)=>sample.draw(c,0,0,w,h))]);check(mine);}
      for(const [n,g] of piece.reverse()){await settle();check(mine);pending=[n,tracker.update(g)];}
    }
    await settle();
    // Frames that the phone could not decode have no position.
    for(let n=Math.min(from,to);n<=Math.max(from,to);n++)if(n!==from&&!seen.has(n))record(mine,n,{model:mine.model});
  }
  async function resume(mine,n,learn=false){
    const s=mine.states[n];let g;
    if(n===mine.frame)g=mine.copy();else for await(const [,sample] of frames(n,n))g=grey((c,w,h)=>sample.draw(c,0,0,w,h));
    const r=await tracker.resume({...g,state:n===mine.frame?null:s.state,learn});check(mine);return r;
  }
  async function follow(mine){
    if(mine.plain){for(let n=0;n<clip.times.length;n++)if(n!==mine.frame)record(mine,n,null);return;}
    const last=clip.times.length-1,{states,frame}=mine;let steps=0;const step=()=>{steps++;mine.done=Math.min(.95,steps/(last+1));};
    if(frame<last)await run(mine,frame,last,step);
    if(frame>0){record(mine,frame,await resume(mine,frame,true));await run(mine,frame,0,step);}
    // Frames measured before the object's shape was known, or before it was cut down to the tapped side.
    const old=n=>states[n]&&states[n].model!==mine.model,model=mine.model;
    if(states.some((s,n)=>old(n))){
      let a=frame,b=frame;while(a>0&&old(a-1))a--;while(b<last&&old(b+1))b++;
      record(mine,frame,await resume(mine,frame));
      if(b>frame)await run(mine,frame,b,step);
      if(a<frame){await resume(mine,frame);await run(mine,frame,a,step);}
      states.forEach((s,n)=>{if(s.model!==model)states[n]={lost:true,model};});
    }
    // By now the object is known from more sides, so try the gaps again, coming from where it was found.
    const gaps=[];states.forEach((s,n)=>{if(s.lost){if(gaps.length&&gaps.at(-1)[1]===n-1)gaps.at(-1)[1]=n;else gaps.push([n,n]);}});
    for(const [a,b] of gaps){
      if(b<last){await resume(mine,b+1);await run(mine,b+1,a,step);}else if(a>0){await resume(mine,a-1);await run(mine,a-1,b,step);}
    }
    // A design that only flashes up is worse than none.
    for(let n=0;n<=last;){let e=n;while(e<=last&&!states[e].lost)e++;if(e-n<FLASH&&!(n<=frame&&frame<e))for(let i=n;i<e;i++)states[i]={lost:true,model};n=e+1;}
  }
  /** Resolves once frame n has been looked at. */
  function reached(mine,n){return mine.states[n]?Promise.resolve():mine.failed?Promise.reject(mine.failed):new Promise((resolve,reject)=>mine.waiting.push({n,resolve,reject}));}

  // ---------------------------------------------------------------- drawing
  async function artwork({design,design_b64}){
    const key=design||design_b64;if(artwork.key===key&&artwork.ready)return artwork.ready;
    const image=new Image();image.src=design==='studio'?handed:'data:image/png;base64,'+design_b64;await image.decode();
    const c=canvas(1024,1024),s=1024/Math.max(image.naturalWidth,image.naturalHeight),w=image.naturalWidth*s,h=image.naturalHeight*s;
    c.getContext('2d').drawImage(image,(1024-w)/2,(1024-h)/2,w,h);
    artwork.key=key;return artwork.ready={canvas:c,bounds:Overlay.content(c)};
  }
  function dress(mine,art){
    if(!painter||painter.lost)painter=new Overlay.Painter();
    painter.picture('design',art.canvas);painter.picture('mask',mine.mask);
  }
  function paint(mine,n,target,art,{scale,rotate,moved=[0,0]}){
    const s=mine.states[n];if(!s||s.lost)return;
    const key=JSON.stringify(s.surface);let place=mine.place||mine.places.get(key);
    if(!place)mine.places.set(key,place=new Overlay.Placement(Surface.fromSpec(s.surface),s.outline));
    const {width,height}=target.canvas;painter.begin(width,height);
    painter.draw('design',Overlay.designMesh(place,s.state,mine.first.width,mine.first.height,{x:moved[0],y:moved[1],scale:scale*125,rotation:rotate},art.bounds),{mask:'mask',light:s.gain,opacity:.96});
    target.drawImage(painter.canvas,0,0);
  }
  async function preview(wish){
    const mine=spot;if(!mine?.mask)throw Error('Tap the object first.');
    const n=wish.show;await reached(mine,n);check(mine);
    const c=await still(n,TAP_EDGE),art=await artwork(wish);check(mine);dress(mine,art);paint(mine,n,c.getContext('2d'),art,wish);
    return new Promise((resolve,reject)=>c.toBlob(blob=>blob?resolve(blob):reject(Error('This moment could not be drawn.')),'image/jpeg',.9));
  }
  async function make(mine,wish){
    const own=making={halted:false},going=()=>{check(mine);if(own.halted)throw new Cancelled('Stopped.');};
    const {M,times,audio}=clip,poll=setInterval(()=>{if(!own.halted&&mine.done<1)job.done=.5*mine.done;},300);
    let output=null;
    try{
      stayAwake();job.step='Following the object';const art=await artwork(wish);await Promise.race([mine.followed,new Promise((_,reject)=>{own.halt=()=>reject(new Cancelled('Stopped.'));})]);going();clearInterval(poll);
      job.step='Drawing the design';const [width,height]=within(OUT_EDGE,true),c=canvas(width,height),g=c.getContext('2d',{alpha:false});
      const quality=new M.Quality('high'),codec=await M.getFirstEncodableVideoCodec(['avc','hevc','vp9','av1'],{width,height,quality});
      if(!codec)throw Error('This phone cannot save videos from the browser.');
      const format=new M.Mp4OutputFormat({fastStart:'in-memory'});output=new M.Output({format,target:new M.BufferTarget()});
      const source=new M.CanvasSource(c,{codec,quality});output.addVideoTrack(source);
      const sound=audio&&await audio.getCodec(),keep=sound&&format.getSupportedAudioCodecs().includes(sound),track=keep?new M.EncodedAudioPacketSource(sound):null;
      if(track)output.addAudioTrack(track);
      await output.start();const start=times[0];
      const sing=async()=>{
        if(!track)return;const meta={decoderConfig:await audio.getDecoderConfig()};
        for await(const packet of new M.EncodedPacketSink(audio).packets()){if(mine.cancelled||own.halted)return;if(packet.timestamp>=start)await track.add(packet.clone({timestamp:packet.timestamp-start}),meta);}
        track.close();
      };
      const show=async()=>{
        dress(mine,art);let hidden=0;
        for await(const [n,sample] of frames(0,times.length-1)){
          going();if(painter.lost)dress(mine,art);
          sample.draw(g,0,0,width,height);paint(mine,n,g,art,wish);if(mine.states[n].lost)hidden++;
          await source.add(times[n]-start,(times[n+1]??times[n]+job.seconds/times.length)-times[n]);job.done=.5+.49*(n+1)/times.length;
        }
        source.close();return hidden;
      };
      const [hidden]=await Promise.all([show(),sing()]);going();await output.finalize();
      if(result)URL.revokeObjectURL(result);result=URL.createObjectURL(new Blob([output.target.buffer],{type:'video/mp4'}));
      const away=hidden*job.seconds/times.length,notes=[];
      if(away>=.5)notes.push(`The design is hidden for ${away.toFixed(away<9.5?1:0)} of ${Math.round(job.seconds)} seconds, where the object could not be followed or its side was out of view.`);
      if(sound&&!keep)notes.push('The sound could not be kept.');
      Object.assign(job,{state:'done',done:1,version:job.version+1,warning:notes.join(' ')||null});
    }catch(error){
      await output?.cancel().catch(()=>{});
      Object.assign(job,error instanceof Cancelled?{state:'ready'}:{state:'failed',error:String(error.message||error)});
    }finally{clearInterval(poll);awake?.release().catch(()=>{});awake=null;}
  }
  /** Phones pause the page when the screen goes dark. */
  function stayAwake(){navigator.wakeLock?.request('screen').then(lock=>{awake=lock;}).catch(()=>{});}
  function halt(){if(making){making.halted=true;making.halt?.();making=null;}}
  function stop(){halt();if(!spot)return;spot.cancelled=true;for(const w of spot.waiting.splice(0))w.reject(new Cancelled('Stopped.'));spot=null;}

  // ---------------------------------------------------------------- the requests video.js makes
  async function call(path,body){
    const what=path.split('/')[2]||'';
    if(!path){
      // The design that was last made or chosen, on whichever page.
      const design=await root.PhoneLink?.design();if(design&&!handed)handed=URL.createObjectURL(design.blob);
      return {max_seconds:MAX_SECONDS,studio_design:!!handed};
    }
    if(what==='outline')return outline(body);
    if(what==='preview')return preview(body);
    if(what==='start'){
      if(!spot?.mask)throw Error('Tap the object first.');
      Object.assign(job,{state:'working',step:'Following the object',done:0,error:null,warning:null});make(spot,body);return {...job};
    }
    if(what==='stop'){halt();return {...job};}
    return {...job,done:job.state==='ready'&&spot?.done?spot.done:job.done};
  }
  /** Border of the outline as shares of the picture, walked clockwise on a coarse grid. */
  function border(mask,width,height){
    const step=Math.max(1,Math.round(Math.max(width,height)/240)),w=Math.floor(width/step)+2,h=Math.floor(height/step)+2;
    const on=(x,y)=>x>0&&y>0&&x<w-1&&y<h-1&&mask[(y-1)*step*width+(x-1)*step]>0,around=[[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]];
    let best=[];const seen=new Set();
    for(let y=1;y<h;y++)for(let x=1;x<w;x++)if(on(x,y)&&!on(x-1,y)&&!seen.has(y*w+x)){
      const line=[];let px=x,py=y,d=6;
      do{line.push([px,py]);seen.add(py*w+px);let k=0;for(;k<8;k++){const e=(d+6+k)%8;if(on(px+around[e][0],py+around[e][1])){d=e;px+=around[e][0];py+=around[e][1];break;}}if(k===8)break;}while((px!==x||py!==y)&&line.length<8*(w+h));
      if(line.length>best.length)best=line;
    }
    return best.map(([x,y])=>[(x-1)*step/width,(y-1)*step/height]);
  }

  root.PhoneVideo={open,call,frame:async n=>(await still(n,TAP_EDGE)).toDataURL('image/jpeg',.9),result:()=>result,states:()=>spot?.states,spot:()=>spot};
})(globalThis);
