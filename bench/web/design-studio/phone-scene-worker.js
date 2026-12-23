/* Runs phone-scene.js away from the page. */
'use strict';
let scene=null;const waiting=[];let ready=false;
const words=error=>typeof error==='number'?self.cv.exceptionFromPtr(error).msg:String(error?.message||error);
function handle({id,type,...data}){
  try{
    let answer=null;
    if(type==='begin'){scene?.close();scene=new PhoneScene.Scene(self.cv,data);}
    else if(type==='add')scene.add(data.gray);
    else if(type==='solve'){
      const found=scene.solve();if(found)answer={found,f:scene.f,cameras:scene.cameras,points:scene.points()};
      scene.close();scene=null;
    }
    self.postMessage({id,answer});
  }catch(error){self.postMessage({id,error:words(error)});}
}
self.onmessage=({data})=>{if(ready)handle(data);else waiting.push(data);};
importScripts('phone-runtime/opencv.js','phone-surface.js','phone-scene.js');
const go=()=>{ready=true;for(const m of waiting.splice(0))handle(m);};
if(self.cv.Mat)go();else self.cv.onRuntimeInitialized=go;
