/* Works out the room and the object's shape beside phone-track-worker.js, so the camera view never waits for it. */
'use strict';
let mapper=null,port=null,due=false;const waiting=[];
const words=error=>typeof error==='number'?self.cv.exceptionFromPtr(error).msg:String(error?.message||error);
function take(m){
  if(m.type==='begin'){mapper?.close();mapper=new PhoneLive.Mapper(self.cv,m);}
  else if(m.type==='reset'){mapper?.close();mapper=null;}
  else if(!mapper)return;
  else if(m.type==='forget')mapper.forget();
  else if(m.type==='key')mapper.add(m.key);
  else if(m.type==='spot')mapper.spot(m);
  else if(m.type==='tap')mapper.tapped(m);
  else if(m.type==='outline')mapper.outlined(m);
}
/** Everything that came in during the last round is worked through together. */
function work(){
  due=false;
  try{for(const m of waiting.splice(0))take(m);const soon=mapper?.quick();if(soon)port.postMessage({map:soon});const map=mapper?.update();if(map)port.postMessage({map});}
  catch(error){
    // One bad key frame must not end the map for good: begin again from the next ones.
    port.postMessage({error:words(error)});mapper=null;
  }
}
function later(){if(!due&&waiting.length){due=true;setTimeout(work);}}
let ready=false;
self.onmessage=({data})=>{port=data.port;port.onmessage=e=>{waiting.push(e.data);if(ready)later();};};
importScripts('phone-runtime/opencv.js','phone-surface.js','phone-tracker.js','phone-scene.js','phone-grip.js','phone-panel.js','phone-live.js');
const go=()=>{ready=true;later();};
if(self.cv.Mat)go();else self.cv.onRuntimeInitialized=go;
