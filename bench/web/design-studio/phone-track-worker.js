/* Runs the tracker away from the page, so the camera view stays smooth. */
'use strict';
const waiting=[];let tracker=null,live=null,port=null,outline=null,last=0;
const LEAST=50;                               // milliseconds
const reply=(id,type,body={})=>self.postMessage({id,type,...body});
const answer=(id,epoch,type)=>reply(id,'result',{epoch,result:tracker.result(),near:tracker.near?.()||null,ask:type==='outline'?null:tracker.ask?.()||null});
/** Taking in an outline is long work: it is done in parts, with the pictures that come meanwhile in between.
 *  Each gets about twice the time the last picture took: with less, a slow phone would show the design only after many seconds. */
function part(){
  if(!outline)return;const {id,epoch}=outline;
  try{if(live.more(Math.max(LEAST,2*last))){outline=null;answer(id,epoch,'mask');}else setTimeout(part);}
  catch(error){outline=null;live.taking=null;failed(id,epoch,error);}
}
function failed(id,epoch,error){
  // OpenCV throws numbers. One bad frame must not end the session: look again on the next.
  const print=live?live.print:tracker;if(print.surface){print.lost=true;print.reason='searching';}
  reply(id,'result',{epoch,result:tracker.result(),error:typeof error==='number'?self.cv.exceptionFromPtr(error).msg:String(error?.message||error)});
}
function handle({id,type,...data}){
  if(outline&&['start','mask','forget','reset'].includes(type)){answer(outline.id,outline.epoch,'mask');outline=null;}
  try{
    if(type==='watch')tracker.watch?.(data);
    else if(type==='start')tracker.start(data);
    else if(type==='mask'&&live){live.taking=live.took(data);outline={id,epoch:data.epoch};setTimeout(part);return;}
    else if(type==='mask')tracker.setMask(data);
    else if(type==='update'){const since=performance.now();tracker.update(data);last=performance.now()-since;}
    else if(type==='outline')tracker.outlined?.(data);
    else if(type==='forget')tracker.forget?tracker.forget():tracker.reset();
    else if(type==='reset')tracker.reset();
    answer(id,data.epoch,type);
  }catch(error){failed(id,data.epoch,error);}
}
self.onmessage=({data})=>{
  // The other end of this port is phone-map-worker.js, which works out the room.
  if(data.type==='map'){port=data.port;port.onmessage=({data})=>{if(data.map)live?.use(data.map);};return;}
  if(tracker)handle(data);else waiting.push(data);
};
// Browsers that work on several numbers at once get the OpenCV built for that, see tools/phone_opencv.
const OPENCV=WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]))?'phone-runtime/opencv-simd.js':'phone-runtime/opencv.js';
try{
  importScripts(OPENCV,'phone-surface.js','phone-tracker.js','phone-scene.js','phone-grip.js','phone-panel.js','phone-live.js');
  const ready=()=>{
    // Without a second worker the print alone is followed.
    tracker=port?live=new PhoneLive.Live(self.cv,m=>port.postMessage(m)):new PhoneTracker.Tracker(self.cv);
    reply(0,'ready');for(const m of waiting.splice(0))handle(m);
  };
  if(self.cv.Mat)ready();else self.cv.onRuntimeInitialized=ready;
}catch(error){reply(0,'failed',{error:'Tracking could not be loaded from the computer.'});}
