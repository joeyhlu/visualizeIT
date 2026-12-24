/* Runs the tracker away from the page, so the camera view stays smooth. */
'use strict';
const waiting=[];let tracker=null,live=null,port=null;
const reply=(id,type,body={})=>self.postMessage({id,type,...body});
function handle({id,type,...data}){
  try{
    if(type==='watch')tracker.watch?.(data);
    else if(type==='start')tracker.start(data);
    else if(type==='mask')tracker.setMask(data);
    else if(type==='update')tracker.update(data);
    else if(type==='resume')tracker.resume(data);
    else if(type==='reshape')return reply(id,'result',{epoch:data.epoch,result:{side:tracker.reshape(data)}});
    else if(type==='outline')tracker.outlined?.(data);
    else if(type==='forget')tracker.forget?tracker.forget():tracker.reset();
    else if(type==='reset')tracker.reset();
    reply(id,'result',{epoch:data.epoch,result:tracker.result(),ask:type==='outline'?null:tracker.ask?.()||null});
  }catch(error){
    // OpenCV throws numbers. One bad frame must not end the session: look again on the next.
    const print=live?live.print:tracker;if(print.surface){print.lost=true;print.reason='searching';}
    reply(id,'result',{epoch:data.epoch,result:tracker.result(),error:typeof error==='number'?self.cv.exceptionFromPtr(error).msg:String(error?.message||error)});
  }
}
self.onmessage=({data})=>{
  // The other end of this port is phone-map-worker.js, which works out the room.
  if(data.type==='map'){port=data.port;port.onmessage=({data})=>{if(data.map)live?.use(data.map);};return;}
  if(tracker)handle(data);else waiting.push(data);
};
try{
  importScripts('phone-runtime/opencv.js','phone-surface.js','phone-tracker.js','phone-scene.js','phone-live.js');
  const ready=()=>{
    // Without a second worker the print alone is followed.
    tracker=port?live=new PhoneLive.Live(self.cv,m=>port.postMessage(m)):new PhoneTracker.Tracker(self.cv);
    reply(0,'ready');for(const m of waiting.splice(0))handle(m);
  };
  if(self.cv.Mat)ready();else self.cv.onRuntimeInitialized=ready;
}catch(error){reply(0,'failed',{error:'Tracking could not be loaded from the computer.'});}
