/* AI drawing for the phone page. The computer that shows the QR code talks to OpenAI and keeps the
   key; this page sends it the description and gets pictures back. In the phone-only build,
   phone-ai-local.js answers instead. With neither,
   nothing here appears and the built-in patterns stay as they are. */
(function(root){
  'use strict';
  const camera=root.PhoneCamera,key=camera?.serverKey?.(),local=root.PhoneAI;   // PhoneAI: the phone-only build asks OpenAI itself
  if(!key&&!local)return;
  const $=id=>document.getElementById(id),form=$('phone-prompt-form'),submit=$('generate-artwork'),label=submit.querySelector('span');
  const KINDS=[['sticker','Shirt'],['sticker','Sticker'],['label','Bottle'],['cover','Book'],['pattern','Pattern']];
  const POLL_MS=1500,GIVE_UP_MS=6*60*1000;
  let on=false,drawing=false,kind=KINDS[0],count=2,chosen=null;

  async function call(path,body){
    if(local)return local.call(path,body);
    let response;
    try{
      response=await fetch('ai/'+path,{method:body?'POST':'GET',cache:'no-store',headers:{Authorization:`Bearer ${key}`,...(body?{'Content-Type':'application/json'}:{})},...(body?{body:JSON.stringify(body)}:{})});
    }catch(error){throw Object.assign(Error('Can’t reach the computer. Check that it is on and VisualizeIT is running.'),{offline:true});}
    if(response.status===401)throw Error('This code has expired. Scan the code on the computer again.');
    if(!response.ok)throw Error((await response.json().catch(()=>null))?.error?.message||'The computer could not do that. Try again.');
    return response;
  }
  function say(text,error=false){const el=$('prompt-status');el.textContent=text;el.classList.toggle('error',error);}
  function make(tag,className,text,parent){const el=document.createElement(tag);if(className)el.className=className;if(text)el.textContent=text;if(tag==='button')el.type='button';parent?.append(el);return el;}

  // ---------------------------------------------------------------- the extra controls
  const modes=make('div','ai-modes ai-choice'),extra=make('div','ai-extra');
  modes.setAttribute('role','group');modes.setAttribute('aria-label','How to draw it');
  const aiButton=make('button','','AI drawing',modes),patternButton=make('button','','Built-in patterns',modes);
  function row(title,items,pick,parent=extra){
    const heading=make('h3','ai-title',title,parent),box=make('div','ai-choice','',parent);
    heading.id=`ai-${title.toLowerCase().replace(/\W+/g,'-')}`;box.setAttribute('role','group');box.setAttribute('aria-labelledby',heading.id);
    items.forEach((text,i)=>{make('button','',text,box).onclick=()=>{pick(i);paint(i);};});
    const paint=selected=>[...box.children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===selected)));
    return paint;
  }
  row('What is it for?',KINDS.map(k=>k[1]),i=>{kind=KINDS[i];})(0);
  row('Options',['1','2','3','4'],i=>{count=i+1;},make('div','ai-inline','',extra))(1);
  const results=make('div','ai-results'),resultsTitle=make('h3','ai-title','',results),options=make('div','ai-options','',results);
  const change=make('div','ai-change ai-hidden','',results),changeText=make('input','','',change),changeButton=make('button','','Redraw',change);
  changeText.maxLength=500;changeText.placeholder='Change it: make it navy';changeText.setAttribute('aria-label','What to change in the chosen design');
  results.classList.add('ai-hidden');
  if(local)extra.append(local.keyRow());

  function sync(){
    submit.disabled=on&&drawing;changeButton.disabled=drawing;label.textContent=on?(drawing?'Drawing…':'Draw it'):'Generate image';
  }
  const plain={capability:$('generate-capability').textContent,placeholder:$('phone-prompt').placeholder};
  function setMode(ai){
    on=ai;aiButton.setAttribute('aria-pressed',String(ai));patternButton.setAttribute('aria-pressed',String(!ai));
    extra.classList.toggle('ai-hidden',!ai);results.classList.toggle('ai-hidden',!ai||!options.children.length);
    $('generate-capability').textContent=ai?'About 5¢ each, drawn by OpenAI. It never sees your camera.':plain.capability;
    for(const id of ['ideas-title','prompt-ideas'])$(id).classList.toggle('ai-hidden',ai);
    $('phone-prompt').placeholder=ai?'Coffee label with a sleepy owl, saying "Night Owl"':plain.placeholder;
    say('');sync();
  }
  aiButton.onclick=()=>setMode(true);patternButton.onclick=()=>setMode(false);

  // ---------------------------------------------------------------- pick a design
  async function choose(id,button){
    try{
      say('Opening the design…');
      const file=new File([await (await call('image/'+id)).blob()],'AI design.png',{type:'image/png'});
      if(!await camera.importFile(file))throw Error('This phone could not open the design.');
      for(const other of options.children)other.setAttribute('aria-pressed',String(other===button));
      chosen=id;change.classList.remove('ai-hidden');say('');$('result-title').textContent='Design ready';
    }catch(error){say(error.message,true);}
  }
  function show(designs,title){
    chosen=null;change.classList.add('ai-hidden');resultsTitle.textContent=title;options.replaceChildren();
    designs.forEach((design,i)=>{
      const button=make('button','','',options),image=make('img','','',button);
      image.src='data:image/png;base64,'+design.preview_b64;image.alt=`Option ${i+1}`;button.setAttribute('aria-pressed','false');
      button.onclick=()=>choose(design.id,button);
    });
    results.classList.toggle('ai-hidden',!on||!designs.length);
  }

  // ---------------------------------------------------------------- draw
  async function draw(body){
    if(drawing)return;
    drawing=true;sync();
    const started=Date.now(),tick=()=>{if(on)say(`Drawing… ${Math.round((Date.now()-started)/1000)} s. This can take a minute. You can close this and keep using the camera.`);};
    tick();const clock=setInterval(tick,1000);
    try{
      const {job}=await (await call('draw',body)).json();
      let result;
      do{
        if(Date.now()-started>GIVE_UP_MS)throw Error('This is taking too long. Reload the page later: finished designs are kept on the computer.');
        await new Promise(done=>setTimeout(done,POLL_MS));
        // A phone that slept or changed network drops a request; the drawing itself carries on.
        try{result=await (await call('job/'+job)).json();}catch(error){if(!error.offline)throw error;result={state:'drawing'};}
      }while(result.state==='drawing');
      if(result.state!=='done')throw Error(result.message);
      clearInterval(clock);show(result.designs,'Tap one to use it');say('');
      if(camera.surface()==='generate')results.scrollIntoView({block:'nearest'});
      else{const status=$('camera-status');if(status)status.textContent='Your designs are ready. Tap Design, then Generate.';}
    }catch(error){clearInterval(clock);say(error.message,true);}
    finally{clearInterval(clock);drawing=false;sync();}
  }
  // Runs before the built-in generator's own submit handler.
  document.addEventListener('submit',event=>{
    if(event.target!==form||!on)return;
    event.preventDefault();event.stopImmediatePropagation();
    const prompt=$('phone-prompt').value.trim();
    if(!prompt)return say('Describe the design first.',true);
    $('phone-prompt').blur();draw({prompt,kind:kind[0],count});
  },true);
  function redraw(){const prompt=changeText.value.trim();if(!prompt)return say('Say what to change first.',true);changeText.blur();draw({prompt,count:1,change_id:chosen});}
  changeButton.onclick=redraw;
  changeText.addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.isComposing){event.preventDefault();redraw();}});

  call('status').then(r=>r.json()).then(({ready,designs})=>{
    if(!ready)return;
    form.querySelector('.prompt-field').before(modes);$('ideas-title').before(extra);submit.after(results);
    show(designs,'Your latest designs');setMode(!local||local.hasKey());
  }).catch(()=>{});       // no computer to ask: leave the page as it was
})(globalThis);
