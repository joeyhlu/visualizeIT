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

  /** Outlines the tapped object in phone-segment-worker.js. */
  class Segmenter {
    constructor(){this.serial=0;this.waiting=new Map();}
    open(){
      if(this.opened)return this.opened;
      const worker=this.worker=new Worker('phone-segment-worker.js');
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

  const job={id:'phone',state:'ready',step:'',done:0,frames:1,seconds:0,solved:true,error:null,warning:null,version:0};
  const segmenter=new Segmenter(),tracker=new root.PhoneTrackerClient();
  let clip=null,spot=null,serial=0,painter=null,result=null,handed=null,awake=null,making=null;

  // ---------------------------------------------------------------- the clip
  async function open(file,progress){
    if(!root.VideoDecoder||!root.VideoEncoder)throw Error('This browser cannot edit videos. On an iPhone, update to iOS 16.4 or later.');
    stop();clip?.input.dispose?.();clip=null;progress('Opening the video');
    const M=await media(),input=new M.Input({source:new M.BlobSource(file),formats:M.ALL_FORMATS});
    let video;try{video=await input.getPrimaryVideoTrack();}catch(error){throw Error('This file could not be opened as a video.');}
    if(!video||!await video.canDecode())throw Error('This phone cannot play this kind of video. Try one from its own camera.');
    // Times of all frames, read without decoding them.
    const times=[];for await(const packet of new M.EncodedPacketSink(video).packets(undefined,undefined,{metadataOnly:true}))if(packet.timestamp>=0)times.push(packet.timestamp);
    if(times.length<2)throw Error('This video has no moving picture.');
    times.sort((a,b)=>a-b);const seconds=(times.at(-1)-times[0])*times.length/(times.length-1);
    if(seconds>MAX_SECONDS+1)throw Error(`This video is ${Math.round(seconds)} seconds long. Choose one of up to ${MAX_SECONDS} seconds.`);
    const width=await video.getDisplayWidth(),height=await video.getDisplayHeight();
    clip={M,input,video,audio:await input.getPrimaryAudioTrack(),sink:new M.VideoSampleSink(video),times,index:new Map(times.map((t,i)=>[Math.round(t*1e5),i])),width,height};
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
    draw(smallContext,width,height);const d=smallContext.getImageData(0,0,width,height).data,gray=new Uint8Array(width*height);
    for(let i=0,j=0;i<gray.length;i++,j+=4)gray[i]=(d[j]*77+d[j+1]*150+d[j+2]*29)>>8;
    return {gray,width,height,timestamp:0};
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
    if(!taken?.valid)throw Error(PLAIN);
    // The mask cuts the design to the object, so it is drawn at the tapped moment's size.
    mine.cut=mask;mine.mask=stencil(mask,picture.width,picture.height);mine.point={x,y};
    mine.places=new Map();record(mine,frame,taken);job.solved=false;
    mine.followed=follow(mine).then(()=>refine(mine)).then(()=>{mine.done=1;job.solved=true;}).catch(error=>{mine.failed=error;for(const w of mine.waiting.splice(0))w.reject(error);if(mine===spot)job.solved=true;throw error;});mine.followed.catch(()=>{});
    return {outline:border(mask,picture.width,picture.height)};
  }
  function stencil(mask,width,height){
    const c=canvas(width,height),g=c.getContext('2d'),shape=g.createImageData(width,height);
    for(let i=0;i<mask.length;i++)shape.data[i*4+3]=mask[i];g.putImageData(shape,0,0);return c;
  }
  /** Outline the object again in other frames, keep what lies on the tapped flat side in most of them,
   *  and lay the design out where that side is seen best rather than where it was tapped. */
  async function refine(mine){
    const {states,frame,cut,point}=mine,{width:w,height:h}=mine.first,first=states[frame].surface,key=JSON.stringify(first),wide=mine.mask.width;
    if(first.kind!=='plane'||states[frame].outline.round)return;       // a bottle can look flat, but has no flat side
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
    let pending=null;const settle=async()=>{if(!pending)return;const [n,answer]=pending;pending=null;record(mine,n,await answer);check(mine);step?.();};
    if(to>from)for await(const [n,sample] of frames(from+1,to)){const g=grey((c,w,h)=>sample.draw(c,0,0,w,h));await settle();check(mine);pending=[n,tracker.update(g)];}
    else for(let end=from-1;end>=to;end-=CHUNK){
      // Video can only be decoded forwards, so go back in short pieces.
      const piece=[];for await(const [n,sample] of frames(Math.max(to,end-CHUNK+1),end)){piece.push([n,grey((c,w,h)=>sample.draw(c,0,0,w,h))]);check(mine);}
      for(const [n,g] of piece.reverse()){await settle();check(mine);pending=[n,tracker.update(g)];}
    }
    await settle();
  }
  async function resume(mine,n,learn=false){
    const s=mine.states[n];let g;
    if(n===mine.frame)g=mine.copy();else for await(const [,sample] of frames(n,n))g=grey((c,w,h)=>sample.draw(c,0,0,w,h));
    const r=await tracker.resume({...g,state:n===mine.frame?null:s.state,learn});check(mine);return r;
  }
  async function follow(mine){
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
  function paint(mine,n,target,art,{scale,rotate}){
    const s=mine.states[n];if(!s||s.lost)return;
    const key=JSON.stringify(s.surface);let place=mine.place||mine.places.get(key);
    if(!place)mine.places.set(key,place=new Overlay.Placement(Surface.fromSpec(s.surface),s.outline));
    const {width,height}=target.canvas;painter.begin(width,height);
    painter.draw('design',Overlay.designMesh(place,s.state,mine.first.width,mine.first.height,{x:0,y:0,scale:scale*125,rotation:rotate},art.bounds),{mask:'mask',light:s.gain,opacity:.96});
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
    if(!path)return {max_seconds:MAX_SECONDS,studio_design:!!handed};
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

  // The camera page leaves its current design here.
  try{handed=sessionStorage.getItem('visualizeit_video_design');}catch(error){/* private browsing */}
  root.PhoneVideo={open,call,frame:async n=>(await still(n,TAP_EDGE)).toDataURL('image/jpeg',.9),result:()=>result,states:()=>spot?.states};
})(globalThis);
