/* AI drawing for the phone-only build. Answers the same requests as tools/phone_designs.py, but asks
 * OpenAI straight from the phone with the person's own key. The key is typed in on the phone, kept
 * in this browser only and sent to nobody but OpenAI. Prompts match bench/design_ai.py. */
(function(root){
  'use strict';
  if(!document.body.classList.contains('hosted'))return;
  const API='https://api.openai.com/v1/images/',MODEL='gpt-image-2.6-flare',SLOT='visualizeit_openai_key',KEEP=12,WAIT_MS=240000;
  const FLAT='Flat, print-ready artwork seen straight on. Show only the artwork itself: no mockup, no product, no hands, no table, no drop shadow and no lighting effects around it. Spell any quoted words exactly and add no other words.';
  const KINDS={
    sticker:['1024x1024','transparent','A single die-cut sticker or shirt print, centred and complete, with crisp edges, on a transparent background.'],
    label:['1536x1024','opaque','A wide product label that fills the whole picture to every edge. Keep words and the main drawing in the middle half, because the sides curve away around a bottle.'],
    cover:['1024x1536','opaque','A tall front cover for a book or box that fills the whole picture to every edge, with important parts away from the edges.'],
    pattern:['1024x1024','opaque','An all-over surface pattern of evenly spread motifs that fills the whole picture to every edge, with no border and no single centre.'],
  };
  let key='';try{key=localStorage.getItem(SLOT)||'';}catch(error){/* private browsing: the key lasts until the page closes */}
  function setKey(value){key=value.trim();try{if(key)localStorage.setItem(SLOT,key);else localStorage.removeItem(SLOT);}catch(error){/* as above */}}

  // Every picture was paid for, so the latest ones stay on the phone.
  const base=new Promise((resolve,reject)=>{const r=indexedDB.open('visualizeit-designs',1);r.onupgradeneeded=()=>r.result.createObjectStore('designs',{keyPath:'id'});r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});base.catch(()=>{});
  const memory=new Map();
  async function store(mode,act){const s=(await base).transaction('designs',mode).objectStore('designs'),r=act(s);return new Promise((resolve,reject)=>{r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});}
  async function save(design){memory.set(design.id,design);try{await store('readwrite',s=>s.put(design));const ids=await store('readonly',s=>s.getAllKeys());for(const id of ids.sort().slice(0,-KEEP))await store('readwrite',s=>s.delete(id));}catch(error){/* still in memory */}}
  async function all(){let saved=[];try{saved=await store('readonly',s=>s.getAll());}catch(error){saved=[...memory.values()];}return saved.sort((a,b)=>a.id<b.id?1:-1);}
  async function find(id){const d=memory.get(id)||(await all()).find(x=>x.id===id);if(!d)throw Error('That design is no longer saved. Generate it again.');return d;}

  const bytes=b64=>Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
  async function small(b64){
    const image=new Image();image.src='data:image/png;base64,'+b64;await image.decode();const s=Math.min(1,320/Math.max(image.naturalWidth,image.naturalHeight)),c=document.createElement('canvas');
    c.width=Math.round(image.naturalWidth*s);c.height=Math.round(image.naturalHeight*s);c.getContext('2d').drawImage(image,0,0,c.width,c.height);return c.toDataURL('image/png').split(',')[1];
  }
  function explain(status,error){
    const reason=String(error?.code||error?.type||'');
    if(status===401)return 'OpenAI did not accept this key. Remove it below and paste it again in full.';
    if(/quota|billing/.test(reason))return 'The OpenAI account has no credit left or has reached its spending limit. Add credit, then try again.';
    if(status===429)return 'OpenAI is limiting how fast this account can draw. Wait a minute, or ask for fewer options.';
    if(/moderation|content_policy/.test(reason))return 'OpenAI declined to draw this description. Try different wording.';
    if(status>=500)return 'OpenAI is having trouble right now. Try again in a minute.';
    return `OpenAI could not draw this (${status}). ${String(error?.message||'').slice(0,300)}`.trim();
  }
  async function draw({prompt,kind,count,change_id}){
    const old=change_id?await find(change_id):null,[size,background,guidance]=KINDS[kind=old?.kind||kind];
    const body={model:MODEL,n:count,size,quality:'medium',output_format:'png',background,prompt:`${old?'Change this artwork as follows, and keep everything else the same: ':''}${prompt}\n\n${guidance} ${FLAT}`};
    if(old)body.images=[{image_url:'data:image/png;base64,'+old.b64}];
    const stop=new AbortController(),clock=setTimeout(()=>stop.abort(),WAIT_MS);let response,reply;
    try{
      response=await fetch(API+(old?'edits':'generations'),{method:'POST',signal:stop.signal,referrerPolicy:'no-referrer',headers:{Authorization:`Bearer ${key}`,'Content-Type':'application/json'},body:JSON.stringify(body)});
      reply=await response.json();
    }catch(error){throw Error(response&&!response.ok?explain(response.status):'The answer from OpenAI did not arrive. Check the connection and keep this page open while it draws. The drawing may still be charged.');}
    finally{clearTimeout(clock);}
    if(!response.ok)throw Error(explain(response.status,reply?.error));
    const pictures=(reply.data||[]).map(d=>d.b64_json).filter(Boolean),stamp=new Date().toISOString().replace(/\D/g,''),made=[];
    if(!pictures.length)throw Error('OpenAI sent no usable picture. Try again.');
    for(const [i,b64] of pictures.entries()){const design={id:`${stamp}-${pictures.length-i}`,kind,b64,preview_b64:await small(b64)};await save(design);made.push({id:design.id,preview_b64:design.preview_b64});}
    return made;
  }
  const jobs=new Map();
  async function call(path,body){
    const json=data=>({json:async()=>data}),[what,id]=path.split('/');
    if(what==='status')return json({ready:true,designs:(await all()).slice(0,4).map(({id:name,preview_b64})=>({id:name,preview_b64}))});
    if(what==='image'){const {b64}=await find(id);return {blob:async()=>new Blob([bytes(b64)],{type:'image/png'})};}
    if(what==='job')return json(jobs.get(id));
    if(!key)throw Error('Paste your OpenAI key first.');
    const job=String(jobs.size+1);jobs.set(job,{state:'drawing'});
    draw(body).then(designs=>jobs.set(job,{state:'done',designs}),error=>jobs.set(job,{state:'failed',message:error.message}));
    return json({job});
  }

  /** The place to paste or remove the key, added to the controls of phone-ai.js. */
  function keyRow(){
    const box=document.createElement('div');box.className='ai-key';
    const paint=()=>{
      box.replaceChildren();const note=document.createElement('p'),button=document.createElement('button');button.type='button';
      if(key){note.textContent='Uses the OpenAI key saved on this phone.';button.textContent='Remove key';button.onclick=()=>{setKey('');paint();};box.append(note,button);return;}
      const input=document.createElement('input');Object.assign(input,{type:'password',autocomplete:'off',placeholder:'OpenAI key (sk-…)'});input.setAttribute('aria-label','Your OpenAI key');input.setAttribute('autocapitalize','off');input.spellcheck=false;
      note.textContent='Drawing needs your own OpenAI key, with a spending limit set. It stays on this phone and goes only to OpenAI. Do not add it on a phone you share.';
      button.textContent='Save';const keep=()=>{if(input.value.trim()){setKey(input.value);paint();}};button.onclick=keep;
      input.addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();keep();}});
      const line=document.createElement('div');line.className='ai-change';line.append(input,button);box.append(line,note);
    };
    paint();return box;
  }
  root.PhoneAI={call,keyRow,hasKey:()=>!!key};
})(globalThis);
