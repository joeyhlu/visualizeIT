/* The page's side of phone-track-worker.js. Frames are answered one at a time and in order. */
(function(root){
  'use strict';
  class PhoneTrackerClient {
    /** A recorded video is followed `alone`: phone-video.js works out the room from the whole clip. */
    constructor({alone=false}={}){this.alone=alone;this.serial=0;this.waiting=new Map();this.busy=false;this.epoch=0;this.stamp=0;this.worker=null;this.map=null;this.opened=null;this.onask=null;}
    /** Resolves once OpenCV is running. */
    open(){
      if(this.opened)return this.opened;
      const worker=this.worker=new Worker('phone-track-worker.js');
      if(!this.alone)try{const {port1,port2}=new MessageChannel();this.map?.terminate();this.map=new Worker('phone-map-worker.js');this.map.postMessage({port:port1},[port1]);worker.postMessage({type:'map',port:port2},[port2]);}catch(error){this.map=null;}
      return this.opened=new Promise((resolve,reject)=>{
        const fail=message=>{worker.terminate();if(this.worker!==worker)return;this.map?.terminate();this.map=null;this.worker=null;this.opened=null;this.busy=false;const all=[...this.waiting.values()];this.waiting.clear();reject(Error(message));for(const w of all)w.reject(Error(message));};
        worker.onerror=()=>fail('Tracking stopped unexpectedly.');
        worker.onmessage=({data})=>{
          if(data.type==='ready')return resolve();
          if(data.type==='failed')return fail(data.error);
          const w=this.waiting.get(data.id);if(!w)return;this.waiting.delete(data.id);if(w.type==='update'||w.type==='watch')this.busy=false;
          if(data.ask&&data.epoch===this.epoch)this.onask?.(data.ask);
          // An answer for an earlier selection is dropped.
          w.resolve(data.epoch===this.epoch?{...data.result,timestamp:w.stamp,ms:performance.now()-w.sent,error:data.error}:null);
        };
      });
    }
    send(type,body={},transfer=[]){
      if(!this.worker)return Promise.reject(Error('Tracking is not running.'));
      const id=++this.serial;
      return new Promise((resolve,reject)=>{this.waiting.set(id,{type,resolve,reject,stamp:this.stamp,sent:performance.now()});this.worker.postMessage({id,type,epoch:this.epoch,...body},transfer);});
    }
    start({gray,width,height,timestamp},epoch){this.epoch=epoch;this.stamp=timestamp;return this.send('start',{gray,width,height},[gray.buffer]);}
    /** A picture from before any tap: the room is learned from it. */
    watch({gray,width,height,timestamp}){this.stamp=timestamp;this.busy=true;return this.send('watch',{gray,width,height},[gray.buffer]);}
    update({gray,width,height,timestamp}){this.stamp=timestamp;this.busy=true;return this.send('update',{gray,width,height},[gray.buffer]);}
    setMask({mask,width,height,point}){const copy=mask.slice();return this.send('mask',{mask:copy,width,height,point},[copy.buffer]);}
    resume({gray,width,height,state,learn}){return this.send('resume',{gray,width,height,state,learn},[gray.buffer]);}
    reshape({gray,mask}){return this.send('reshape',{gray,mask},[gray.buffer,mask.buffer]);}
    /** The outline that `onask` asked for, or null when there was none. */
    outline({n,mask,wide}){return this.send('outline',{n,mask,wide},mask?[mask.buffer]:[]);}
    /** Drop the object and keep what is known of the room. */
    forget(){this.epoch=-1;if(this.worker)this.send('forget').catch(()=>{});}
    reset(){this.epoch=-1;if(this.worker)this.send('reset').catch(()=>{});}
  }
  root.PhoneTrackerClient=PhoneTrackerClient;

  /** The object finder draws with WebGL, which workers of older iPhones do not have. There it runs in the page. */
  let workersDraw=null,script=null;
  root.phoneSegmentWorker=()=>{
    if(workersDraw===null)try{workersDraw=!!new OffscreenCanvas(1,1).getContext('webgl2');}catch(error){workersDraw=false;}
    if(workersDraw)return new Worker('phone-segment-worker.js');
    const inner={postMessage:data=>{if(!ended)outer.onmessage?.({data});},close(){ended=true;}};let ended=false;
    const outer={postMessage(data){load.then(()=>{if(!ended||data.type==='close')inner.onmessage({data});}).catch(error=>outer.onerror?.(error));},
      // Frees the model, which a real worker's end would do.
      terminate(){if(!ended){ended=true;load.then(()=>inner.onmessage({data:{type:'close'}})).catch(()=>{});}}};
    script||=new Promise((resolve,reject)=>{const tag=document.createElement('script');tag.src='phone-segment-worker.js';tag.onload=resolve;tag.onerror=()=>{script=null;reject(Error('The object finder could not be loaded.'));};document.head.append(tag);});
    const load=script.then(()=>root.phoneSegmenter(inner,document.createElement('canvas')));
    return outer;
  };
})(typeof globalThis!=='undefined'?globalThis:this);
