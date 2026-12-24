'use strict';
/* The storage that joins the camera and the video page. Run: node tools/test_phone_link.js */
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'..','bench','web','design-studio','phone-link.js'),'utf8');

/** As much of IndexedDB as the page uses. `files`: whether it can keep files; Safari's private browsing cannot. */
function database(files){
  const kept=new Map();
  const transaction=()=>{
    const change={},done=value=>{const request={result:value};setImmediate(()=>change.oncomplete?.());return request;};
    change.objectStore=()=>({get:key=>done(kept.get(key)),delete:key=>done(kept.delete(key)),
      put(value,key){if(!files&&Object.values(value).some(v=>v instanceof Blob))throw new Error('DataCloneError');kept.set(key,value);return done(key);}});
    return change;
  };
  return {kept,open(){const request={result:{transaction,createObjectStore(){}}};setImmediate(()=>request.onsuccess());return request;}};
}
function load(indexedDB){const saved=globalThis.indexedDB;delete globalThis.PhoneLink;globalThis.indexedDB=indexedDB;(0,eval)(source);globalThis.indexedDB=saved;return globalThis.PhoneLink;}

(async()=>{
  for(const files of [true,false]){
    const base=database(files),link=load(base),clip=new File(['a clip'],'walk.mp4',{type:'video/mp4'});
    assert.equal(await link.design(),null);assert.equal(await link.video(),null);
    await link.saveDesign({name:'owl.png',prompt:'an owl',blob:new Blob(['a picture'],{type:'image/png'})});
    const design=await link.design();
    assert.deepEqual([design.name,design.prompt,design.blob.type,await design.blob.text()],['owl.png','an owl','image/png','a picture']);
    // The place is saved while the clip is still being written: it must not be lost.
    link.saveVideo(clip,{scale:80});await link.savePlace({spot:{x:.2,y:.3,frame:0}});
    const video=await link.video();
    assert.equal(await video.file.text(),'a clip');assert.equal(video.file.type,'video/mp4');
    assert.deepEqual([video.place.scale,video.place.spot],[80,{x:.2,y:.3,frame:0}]);
    base.kept.get('place').at-=25*3600e3;
    assert.equal(await link.video(),null,'a clip is forgotten after a day');
    await link.dropVideo();assert.equal(base.kept.has('clip'),false);
    assert.equal(await link.savePlace({scale:50}),false,'no place without a clip');
  }
  const none=load({open(){throw new Error('SecurityError');}});
  assert.equal(await none.saveVideo(new File(['x'],'x.mp4')),false);
  assert.equal(await none.video(),null);assert.equal(await none.design(),null);
  console.log('phone link: ok');
})().catch(error=>{console.error(error);process.exit(1);});
