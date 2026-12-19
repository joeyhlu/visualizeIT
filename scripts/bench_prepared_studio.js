// node scripts/bench_prepared_studio.js URL alias [60|30|source]
// Times the current design and a local prompt, then tests playback controls and placement.
async function run(){
  const [url,alias,rate='60']=process.argv.slice(2);
  if(!url || !alias || !['60','30','source'].includes(rate))
    throw Error('Usage: node scripts/bench_prepared_studio.js URL alias [60|30|source]');
  const browser=await require('playwright').chromium.launch({channel:'chrome'});
  try{
    const page=await browser.newPage();
    await page.goto(url);
    await page.waitForFunction(()=>!document.getElementById('prepare').disabled);
    await page.locator('#clips').selectOption(alias);
    const result=await page.evaluate(benchmark,rate==='source'?0:Number(rate));
    console.log(JSON.stringify(result,null,2));
  }finally{await browser.close();}
}
run().catch(error=>{console.error(error);process.exitCode=1;});

async function benchmark(rate){
  const el=id=>document.getElementById(id), checks=[], draws=[], replies=new Map();
  const check=(ok,label)=>{if(!ok)throw Error(label); checks.push(label);};
  const click=id=>el(id).click(), now=()=>performance.now();
  const wait=async (test,label,timeout=600000)=>{
    const start=now();
    while(!test()){
      if(el('notice').classList.contains('error') || now()-start>timeout)
        throw Error(`${label}: ${el('notice').textContent}`);
      await new Promise(requestAnimationFrame);
    }
  };
  const ready=()=>!el('snapshot').disabled;
  const canvas=el('view').getContext('2d'), originalDraw=canvas.drawImage, originalFetch=window.fetch;
  let started, canceled=0, appliedX, placementPosts=0;
  window.fetch=async (...args)=>{
    const x=appliedX;
    const response=await originalFetch(...args);
    if(String(args[0]).endsWith('/placement') && response.ok){
      appliedX=JSON.parse(args[1].body).offset_u_mm; placementPosts++;
    }
    if(String(args[0]).endsWith('/prepare_cancel') && response.ok)canceled++;
    if(String(args[0]).endsWith('/step_clip_bin')){
      const t=JSON.parse(response.headers.get('X-Studio-Telemetry'));
      if(t)replies.set(t.snapshot_id,{...JSON.parse(args[1].body),x});
    }
    return response;
  };
  canvas.drawImage=function(...args){
    originalDraw.apply(this,args);
    const at=now();
    queueMicrotask(()=>{
      const t=lastTelemetry;
      if(t?.prepared)draws.push({at,playing,index:t.frame_index,id:t.snapshot_id,request:replies.get(t.snapshot_id)});
    });
  };
  try{
    await wait(()=>!el('prepare').disabled,'Studio startup');
    const alias=el('clips').value;
    check(el('occ').checked && !el('split').checked && !el('useProvider').checked,'Masked, unsplit, local design');
    started=now();
    click('prepare');
    await wait(()=>!el('timeline').hidden,'Prepare');
    const prepMs=now()-started, n=+el('scrub').max+1, source=el('rate').selectedOptions[0].textContent;
    check(n>1 && el('rate').value==='0','Defaults to source speed');
    const input=(id,value,event='input')=>{el(id).value=value;el(id).dispatchEvent(new Event(event,{bubbles:true}));};
    input('rate',rate,'change');
    // No trial playback or seek before timing. Adjacent laps share only their
    // boundary timestamp, so each contains exactly n distinct source frames.
    await wait(()=>draws.length>=2*n+1,'First and warmed loops');
    check(+el('fps').textContent>0 && el('poseRate').textContent==='—',
      'Prepared playback reports redraws but no fresh pose Hz');
    check(el('cachedPose') && !el('cachedPose').hidden &&
      el('cachedPose').textContent.includes(lastTelemetry.recovery),'Cached tracking direction is labeled');
    click('play');
    function measure(start,label,firstIndex=0){
      const lap=draws.slice(start,start+n+1), distinct=lap.slice(0,-1);
      const distinctMaskedFrames=new Set(distinct.map(d=>d.index)).size;
      check(lap.every((d,i)=>d.playing && d.index===(firstIndex+i)%n && d.request?.index===d.index &&
        d.request.enable_occlusion===true && d.request.compare_split===false),`${label}: ordered masked draws`);
      check(distinctMaskedFrames===n && new Set(lap.map(d=>d.id)).size===n+1,`${label}: distinct frame and snapshot IDs`);
      const intervals=distinct.map((d,i)=>lap[i+1].at-d.at).sort((a,b)=>a-b);
      const elapsedMs=lap[n].at-lap[0].at, maskedFps=distinctMaskedFrames*1000/elapsedMs;
      return {distinctMaskedFrames,elapsedMs,maskedFps,targetMet:maskedFps>=30,
        medianMs:intervals[Math.floor(n*.5)],p95Ms:intervals[Math.floor(n*.95)]};
    }
    const firstPass=measure(0,'First pass'), warmedLoop=measure(n,'Warmed loop');
    const paused=lastTelemetry.snapshot_id;
    await new Promise(resolve=>setTimeout(resolve,120));
    const png=await fetch('/api/snapshot?snapshot_id='+encodeURIComponent(paused));
    check(paused===lastTelemetry.snapshot_id && png.ok && png.headers.get('Content-Type').startsWith('image/png'),'Pause retains visible PNG');
    const repaint=async (fn,label)=>{
      const {snapshot_id,frame_index}=lastTelemetry;
      fn(); await wait(()=>ready() && lastTelemetry.snapshot_id!==snapshot_id,label);
      check(lastTelemetry.frame_index===frame_index && replies.get(lastTelemetry.snapshot_id)?.index===frame_index,label);
    };
    // Edit startup is timed apart from the lap FPS: each span ends at the canvas draw it names.
    let generateClickAt;
    await repaint(()=>{el('prompt').value='golden star';generateClickAt=now();click('generate');},'Design repaints displayed frame despite lookahead');
    const generateToPausedMs=draws.at(-1).at-generateClickAt;
    // Exclude the paused edit and restart paints, not a trial lap. The first
    // advance is 1; frame 0 is counted at the wrap back to the beginning.
    const editedId=lastTelemetry.snapshot_id;
    const resetClickAt=now(), drawsBeforeReset=draws.length;
    click('reset');
    await wait(()=>ready() && lastTelemetry.frame_index===0 && lastTelemetry.snapshot_id!==editedId,'Restart edited clip');
    check(draws.length>drawsBeforeReset,'Restart painted a draw');
    const resetToRestartMs=draws.at(-1).at-resetClickAt;
    const editedStart=draws.length, playClickAt=now();
    click('play');
    await wait(()=>draws.length>=editedStart+2*n+1,'Edited first and warmed loops');
    const playToFirstAdvanceMs=draws[editedStart].at-playClickAt;
    check(draws[editedStart].index===1,'Edited play: first draw advances to frame 1');
    const editedStartup={generateToPausedMs,resetToRestartMs,playToFirstAdvanceMs};
    click('play');
    const editedFirst=measure(editedStart,'Edited first',1), editedWarm=measure(editedStart+n,'Edited warm',1);
    check(new Set(draws.map(d=>d.id)).size===draws.length,'Fresh snapshots across both designs and laps');
    input('scrub',0); input('scrub',n-1);
    check(!ready(),'Seeking disables old PNG');
    await wait(()=>ready() && lastTelemetry.frame_index===n-1,'Scrub');
    click('nextFrame'); await wait(()=>ready() && lastTelemetry.frame_index===0,'Step forward');
    click('prevFrame'); await wait(()=>ready() && lastTelemetry.frame_index===n-1,'Step backward');
    click('reset'); await wait(()=>ready() && lastTelemetry.frame_index===0,'Restart');
    click('prevFrame'); await wait(()=>ready() && lastTelemetry.frame_index===n-1,'Wrap after restart');
    const toggle=async (id,split,occ,label)=>{
      await repaint(()=>click(id),`${label} repaints paused frame`);
      const request=replies.get(lastTelemetry.snapshot_id);
      check(request.compare_split===split && request.enable_occlusion===occ,`${label} request flags`);
    };
    await toggle('split',true,true,'Split on');
    await toggle('split',false,true,'Split off');
    await toggle('occ',false,false,'Mask off');
    await toggle('occ',false,true,'Mask on');
    const x=+el('offset_u_mm').value;
    await repaint(()=>input('offset_u_mm',x===60?59:x+1),'Placement repaints paused frame');
    await repaint(()=>input('offset_u_mm',x),'Placement restored');
    async function drag(play){
      if(play)click('play');
      const from=draws.length, posts=placementPosts, mode=play?'Playing':'Paused';
      const initial=lastTelemetry.frame_index;
      let changes=0, exposed=false;
      const edit=()=>{
        input('offset_u_mm',-55+(changes++%100));
        exposed ||= ready();
      };
      edit();
      const timer=setInterval(edit,16);
      try{await new Promise(resolve=>setTimeout(resolve,1600));}finally{clearInterval(timer);}
      const during=draws.slice(from), samples=new Set(during.map(d=>d.request.x));
      samples.delete(x);
      const index=lastTelemetry.frame_index;
      if(play)click('play');
      input('offset_u_mm',x);
      await wait(()=>ready() && draws.at(-1).request.x===x,`${mode} placement settling`,5000);
      const final=draws.at(-1);
      const image=await fetch('/api/snapshot?snapshot_id='+encodeURIComponent(final.id));
      // The restored placement and a wrap before the first edit do not count as changed samples.
      const changed=during.filter(d=>d.request.x!==x), changedIndices=new Set(changed.map(d=>d.index));
      if(play){
        check(changedIndices.size>=2 && new Set(changed.map(d=>d.id)).size===changed.length &&
          changed.every(d=>d.playing && d.request.index===d.index && d.request.enable_occlusion===true &&
            d.request.compare_split===false),
          `Playing drag: changed samples span ${changedIndices.size} source indices with unique masked snapshots`);
        // Each paint advances exactly one source frame: none repeats, skips or replays a cached frame.
        check(during.every((d,i)=>d.index===((i?during[i-1].index:initial)+1)%n),'Playing drag: paints advance sequentially');
      } else check(during.every(d=>d.index===initial && !d.playing),'Paused drag: every paint pins the visible frame');
      check(samples.size>=2 && placementPosts-posts<changes,
        `${mode} sustained drag: ${samples.size} painted samples, ${placementPosts-posts} posts, ${changes} inputs`);
      check(!exposed && image.ok && final.id===lastTelemetry.snapshot_id && final.index===index &&
        (play?during.some(d=>d.index!==initial):during.every(d=>d.index===initial)),
        `${mode} drag settles on latest placement and displayed frame with valid PNG`);
    }
    await drag(true); await drag(false);
    click('reset'); await wait(()=>ready() && lastTelemetry.frame_index===0,'Reset after drag');
    click('prevFrame'); await wait(()=>ready() && lastTelemetry.frame_index===n-1,'Wrap after drag');
    input('rate',30,'change'); click('play');
    await wait(()=>lastTelemetry.frame_index===0,'30 fps playback');
    click('play');
    await wait(()=>queuedFrame?.done,'Paused lookahead decode',5000);
    const lookahead=queuedFrame.image;
    check(lookahead?.width>0,'Paused lookahead decoded');
    click('webTab');
    check(queuedFrame===null && lookahead.width===0,'Source change releases decoded lookahead');
    const count=draws.length;
    await new Promise(resolve=>setTimeout(resolve,150));
    check(draws.length===count && el('timeline').hidden && !ready(),'Source change rejects pending frame');
    click('cadTab');
    const beforeCancel=canceled;
    click('prepare'); click('cancelPrepare');
    await wait(()=>!el('prepare').disabled,'Cancel');
    check(canceled>beforeCancel && el('timeline').hidden,'Cancel releases session');
    return {alias,source,prepMs,firstPaintMs:draws[0].at-started,requestedFps:rate || 'source',
      firstPass,warmedLoop,editedFirst,editedWarm,editedStartup,warmupFrames:n,...warmedLoop,checks};
  }finally{window.fetch=originalFetch;canvas.drawImage=originalDraw;}
}
