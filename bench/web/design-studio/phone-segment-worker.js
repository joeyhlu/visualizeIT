/* Outlines the tapped object on this device. No camera frame leaves this worker. */
'use strict';
let segmenter=null,activeEpoch=null;
self.onmessage=async({data})=>{
  const {id,type,epoch}=data;
  try{
    if(type==='initialize'){
      segmenter?.close();segmenter=null;activeEpoch=epoch;
      const response=await fetch(new URL('phone-runtime/touch.tflite',self.location.href));
      if(!response.ok)throw Error('The outline model is not installed on the computer.');
      const model=new Uint8Array(await response.arrayBuffer());
      const runtime=await import(new URL('phone-runtime/vision_bundle.mjs',self.location.href).href);
      const files=await runtime.FilesetResolver.forVisionTasks(new URL('phone-runtime/wasm',self.location.href).href);
      segmenter=await runtime.InteractiveSegmenterLegacy.createFromOptions(files,{baseOptions:{modelAssetBuffer:model,delegate:'CPU'},outputConfidenceMasks:true,outputCategoryMask:false});
      self.postMessage({id,type:'ready',epoch});
    }else if(type==='process'){
      try{
        if(!segmenter||epoch!==activeEpoch)throw Error('Selection session is no longer active.');
        const {width,height}=data.tag,point=data.strokes[0].points[0];
        const outline=at=>{let mask=null;segmenter.segment(data.image,{keypoint:{x:at.x,y:at.y}},result=>{
          const found=result.confidenceMasks?.at(-1);
          if(found&&found.width===width&&found.height===height)mask=clicked(found.getAsFloat32Array(),width,height,at);
        });return mask;};
        const mask=data.tap?aimed(outline,width,height,point):outline(point);
        if(!mask)throw Error('No object was selected. Tap another point on the object.');
        self.postMessage({id,type:'mask',epoch,tag:data.tag,mask:mask.buffer},[mask.buffer]);
      }finally{data.image?.close();}
    }else if(type==='reset'){activeEpoch=epoch;self.postMessage({id,type:'reset',epoch});}
    else if(type==='close'){segmenter?.close();segmenter=null;activeEpoch=null;self.close();}
  }catch(error){self.postMessage({id,type:'error',epoch,tag:data.tag,error:String(error.message||error)});}
};
/** The connected part of the outline under the tap, with holes left by print filled in. Null when there is none. */
function clicked(values,width,height,point){
  const n=width*height,label=new Uint8Array(n),stack=new Int32Array(n),px=Math.min(width-1,Math.round(point.x*width)),py=Math.min(height-1,Math.round(point.y*height));
  let seed=-1,nearest=(Math.min(width,height)*.03)**2;const r=Math.ceil(Math.sqrt(nearest));
  for(let y=Math.max(0,py-r);y<=Math.min(height-1,py+r);y++)for(let x=Math.max(0,px-r);x<=Math.min(width-1,px+r);x++){const d=(x-px)**2+(y-py)**2;if(d<=nearest&&values[y*width+x]>.5){nearest=d;seed=y*width+x;}}
  if(seed<0)return null;
  const flood=(start,test,mark)=>{
    let top=0,count=0;if(!test(start)||label[start])return 0;stack[top++]=start;label[start]=mark;
    while(top){const i=stack[--top],x=i%width;count++;
      if(x>0&&!label[i-1]&&test(i-1)){label[i-1]=mark;stack[top++]=i-1;}
      if(x<width-1&&!label[i+1]&&test(i+1)){label[i+1]=mark;stack[top++]=i+1;}
      if(i>=width&&!label[i-width]&&test(i-width)){label[i-width]=mark;stack[top++]=i-width;}
      if(i<n-width&&!label[i+width]&&test(i+width)){label[i+width]=mark;stack[top++]=i+width;}
    }
    return count;
  };
  const size=flood(seed,i=>values[i]>.5,1);if(size<n*.001)return null;
  const outside=i=>label[i]!==1;
  for(let x=0;x<width;x++){flood(x,outside,2);flood(n-width+x,outside,2);}
  for(let y=0;y<height;y++){flood(y*width,outside,2);flood(y*width+width-1,outside,2);}
  const mask=new Uint8Array(n);for(let i=0;i<n;i++)mask[i]=label[i]===2?0:255;
  return mask;
}
/** The outline for a finger's tap. In a moving picture it easily lands just beside a slim object, on the wall or the
 *  table. When what it hit runs out of the picture and two spots around it agree on something whole, that was meant. */
function aimed(outline,width,height,point){
  const first=outline(point),index=(x,y)=>Math.floor(y*height)*width+Math.floor(x*width),until=performance.now()+700;if(first&&whole(first,width,height))return first;
  const r=.05*Math.min(width,height),seen=[];
  for(const i of [0,3,1,4,2,5]){
    const at={x:point.x+r*Math.cos(i*Math.PI/3)/width,y:point.y+r*Math.sin(i*Math.PI/3)/height};if(at.x<0||at.y<0||at.x>=1||at.y>=1)continue;
    const mask=outline(at);if(mask&&!mask[index(point.x,point.y)]&&whole(mask,width,height)){if(seen.some(m=>same(m,mask)))return mask;seen.push(mask);}
    if(performance.now()>until)break;
  }
  return first;
}
/** Whether an outline is a thing of some size that the picture shows nearly all of. */
function whole(mask,width,height){
  let area=0,x0=0,x1=0,y0=0,y1=0;for(let i=0;i<mask.length;i++)if(mask[i])area++;
  for(let y=0;y<height;y++){if(mask[y*width+1])x0++;if(mask[y*width+width-2])x1++;}for(let x=0;x<width;x++){if(mask[width+x])y0++;if(mask[(height-2)*width+x])y1++;}
  return area>.004*mask.length&&(x0+x1)/height+(y0+y1)/width<=.12;
}
function same(a,b){let both=0,any=0;for(let i=0;i<a.length;i++){if(a[i]&&b[i])both++;if(a[i]||b[i])any++;}return both>.7*any;}
