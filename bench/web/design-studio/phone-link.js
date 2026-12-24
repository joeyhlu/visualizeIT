/* Joins the pages of the phone-only build: one design for the camera and for videos, a recording that
 * carries on in the video page, and a video that is still there after making a design for it.
 *
 * Everything stays in this browser's own storage. A video is kept for a day at most, or until
 * another one is chosen. The camera page is reached only through PhoneCamera.link. */
(function(root){
  'use strict';
  const DAY=864e5,MAX_SECONDS=90;
  const base=new Promise((resolve,reject)=>{const r=indexedDB.open('visualizeit-link',1);r.onupgradeneeded=()=>r.result.createObjectStore('link');r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});
  base.catch(()=>{/* private browsing: each page works on its own */});
  async function store(mode,act){
    const change=(await base).transaction('link',mode),request=act(change.objectStore('link'));
    return new Promise((resolve,reject)=>{change.oncomplete=()=>resolve(request.result);change.onerror=change.onabort=()=>reject(change.error);});
  }
  const get=key=>store('readonly',s=>s.get(key)).catch(()=>null),put=(key,value)=>store('readwrite',s=>s.put(value,key)).then(()=>true,()=>false);
  // Safari cannot keep files in private browsing, only plain bytes. Those have to fit in memory.
  const COPY=2e8;
  const putFile=async(key,file,about={})=>{
    if(await put(key,{...about,file}))return true;
    const bytes=file.size<COPY&&await file.arrayBuffer().catch(()=>null);
    return !!bytes&&put(key,{...about,name:about.name??file.name??'',type:file.type,bytes});
  };
  const getFile=async key=>{const kept=await get(key);return kept&&(kept.file||kept.bytes)?{...kept,file:kept.file||new File([kept.bytes],kept.name||key,{type:kept.type})}:null;};
  const drop=()=>store('readwrite',s=>{s.delete('place');return s.delete('clip');}).catch(()=>{});

  /** A large video takes a moment to save. What comes after waits for it. */
  let last=Promise.resolve();const inTurn=act=>last=last.then(act);

  const Link=root.PhoneLink={
    /** {blob, name, recipe?, prompt?}: a recipe is a pattern that the camera page can still change. */
    saveDesign:({blob,...about})=>putFile('design',blob,about),
    design:async()=>{const kept=await getFile('design');return kept&&{...kept,blob:kept.file};},
    /** Keep a video, and where the design belongs in it. Resolves to false when there is no room. */
    saveVideo:(file,place={})=>inTurn(async()=>{await drop();return await putFile('clip',file)&&put('place',{...place,at:Date.now()});}),
    savePlace:change=>inTurn(async()=>{const place=await get('place');return !!place&&put('place',{...place,...change});}),
    async video(){const place=await get('place');if(!place)return null;if(Date.now()-place.at>DAY){drop();return null;}const kept=await getFile('clip');return kept?{file:kept.file,place}:null;},
    dropVideo:()=>inTurn(drop),
  };

  // ---------------------------------------------------------------- the camera page
  const camera=root.PhoneCamera?.link,$=id=>document.getElementById(id);
  if(!camera)return;
  const picture=canvas=>new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
  let saving=Promise.resolve(),returning=false,recording=null;
  /** Saves are made one after the other, so that the newest design is the one that stays. */
  const save=()=>saving=saving.then(async()=>{const {canvas,...about}=camera.design();return Link.saveDesign({...about,blob:await picture(canvas)});}).catch(()=>false);
  async function restore(){
    const design=await Link.design();if(!design)return;
    try{const image=new Image(),url=URL.createObjectURL(design.blob);image.src=url;await image.decode();camera.adopt(image,design);URL.revokeObjectURL(url);}catch(error){/* the page keeps its own */}
  }
  const leave=async(where='video.html')=>{await save();location.assign(where);};
  document.addEventListener('visualizeit-design',save);
  $('video-link').onclick=event=>{event.preventDefault();leave();};

  // Before the camera is open, a video is the other way to begin.
  const begin=document.createElement('button');begin.type='button';begin.id='start-video';begin.className='start-button';begin.textContent='Use a video';begin.onclick=()=>leave();
  $('start').after(begin);

  // A finished design can go straight onto a video.
  const go=document.createElement('button');go.type='button';go.id='result-video';go.className='pill clear';go.append(Object.assign(document.createElement('span'),{textContent:'Use on a video'}));
  go.onclick=()=>leave(returning?'video.html#continue':'video.html');$('result-regenerate').parentNode.after(go);

  // Record takes the place of Ask, which stays in the corner.
  const dock=$('ask-button'),record=dock.cloneNode(true);record.id='record';record.removeAttribute('aria-controls');record.removeAttribute('aria-expanded');
  const label=record.querySelector('.dock-label');record.querySelector('.dock-circle').innerHTML='<span class="record-core"></span>';label.textContent='Record';
  dock.hidden=true;dock.after(record);
  const kind=()=>['video/mp4;codecs=avc1.640028','video/mp4;codecs=avc1','video/mp4','video/webm;codecs=vp9','video/webm'].find(type=>MediaRecorder.isTypeSupported(type));
  function start(){
    const stream=$('camera').srcObject;
    if(!stream?.active)return camera.status('Open the camera to record.');
    if(!root.MediaRecorder||!kind())return camera.status('This browser cannot record. Use a video from your phone.');
    const parts=[],recorder=new MediaRecorder(stream,{mimeType:kind(),videoBitsPerSecond:12e6}),own=recording={recorder,spot:null,begun:0,clock:0};
    recorder.ondataavailable=({data})=>{if(data.size)parts.push(data);};
    // Recording an outlined object means using it, also when its outline comes during the recording.
    recorder.onstart=()=>{own.begun=performance.now();look();};
    // The first place that is known, with its time in the clip, and the newest size, turn and position.
    const look=()=>{camera.use();const spot=camera.spot();if(!spot)return;own.last=spot;own.spot||={x:spot.x,y:spot.y,time:(performance.now()-own.begun)/1000};};
    own.clock=setInterval(()=>{
      const seconds=own.begun?(performance.now()-own.begun)/1000:0;label.textContent=`${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;
      if(own.begun)look();if(seconds>=MAX_SECONDS)stop();
    },250);
    // Also comes when the camera closes, for example because of a call.
    recorder.onstop=async()=>{
      clearInterval(own.clock);recording=null;record.classList.remove('on');label.textContent='Record';record.setAttribute('aria-label','Record');
      if(!own.begun||performance.now()-own.begun<700||!parts.length)return camera.status('Too short. Record again and walk around the object.');
      camera.status('Opening your recording');
      const {spot}=own,{scale,rotation,moved=[0,0]}=own.last||camera.placement();
      if(await Link.saveVideo(new Blob(parts,{type:recorder.mimeType.split(';')[0]}),{spot,scale:Math.round(.8*scale),rotate:Math.round(((rotation+180)%360+360)%360-180),moved}))leave('video.html#continue');
      else camera.status('There is no room on this phone for the recording.');
    };
    recorder.start(1000);record.classList.add('on');record.setAttribute('aria-label','Stop recording');camera.status('Recording. Walk around the object.');
  }
  const stop=()=>{if(recording?.recorder.state==='recording')recording.recorder.stop();};
  record.onclick=()=>recording?stop():start();

  root.addEventListener('pageshow',event=>{if(event.persisted)restore();});
  restore().then(()=>{
    if(location.hash!=='#design')return;
    // Came from a video to make a design for it.
    returning=true;go.className='pill vivid';go.firstChild.textContent='Back to my video';$('result-regenerate').className='pill clear';
    history.replaceState(null,'',location.pathname);root.PhoneCamera.openSurface('chooser');
  });
})(globalThis);
