/* What the phone pages do where a browser lacks something. Run: node tools/test_phone_fallbacks.js */
'use strict';
const assert=require('assert'),fs=require('fs'),path=require('path'),vm=require('vm');
const folder=path.join(__dirname,'..','bench','web','design-studio'),read=name=>fs.readFileSync(path.join(folder,name),'utf8');
const tick=()=>new Promise(resolve=>setTimeout(resolve,5));

function page(drawing){
  const made=[],loaded=[],context=vm.createContext({console,setTimeout,Promise,Error,performance,URL,location:{href:'https://phone.test/'},
    Worker:class{constructor(name){made.push(name);}},
    OffscreenCanvas:class{getContext(){return drawing?{}:null;}},
    document:{createElement:name=>({name}),head:{append(tag){loaded.push(tag.src);vm.runInContext(read(tag.src),context);setTimeout(tag.onload,1);}}}});
  context.self=context;vm.runInContext(read('phone-track-client.js'),context);
  return {context,made,loaded};
}

(async()=>{
  // Workers that can draw keep the object finder away from the page.
  const modern=page(true);modern.context.phoneSegmentWorker();
  assert.deepStrictEqual([modern.made,modern.loaded],[['phone-segment-worker.js'],[]]);

  // iPhones before iOS 17 cannot, so it runs in the page and answers in the same way.
  const older=page(false),answers=[];
  const worker=older.context.phoneSegmentWorker();worker.onmessage=({data})=>answers.push(data);
  worker.postMessage({id:1,type:'reset',epoch:7});worker.postMessage({id:2,type:'process',epoch:7});await tick();
  assert.deepStrictEqual([older.made,older.loaded],[[],['phone-segment-worker.js']]);
  assert.deepStrictEqual(answers.map(a=>[a.id,a.type,a.epoch]),[[1,'reset',7],[2,'error',7]]);
  // An ended one stays silent, and the next loads nothing again.
  worker.postMessage({id:3,type:'reset',epoch:8});worker.terminate();await tick();
  assert.strictEqual(answers.length,2);
  const next=older.context.phoneSegmentWorker(),later=[];next.onmessage=({data})=>later.push(data.id);
  next.postMessage({id:4,type:'reset',epoch:9});await tick();
  assert.deepStrictEqual([later,older.loaded.length],[[4],1]);
  console.log('Phone fallbacks: object finder in a worker and in the page passed.');
})().catch(error=>{console.error(error);process.exit(1);});
