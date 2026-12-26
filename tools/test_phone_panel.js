// A panel followed by its four edges: a screen whose picture changes in front of a background that changes too.
// Checks that it is found round the tap, kept while the pictures play, kept while one side is covered, and placed
// by the camera alone once it was seen from several places. All on drawn scenes.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js'));
const file=process.env.PHONE_OPENCV||path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js'),W=360,H=480,F=384;
const LID=[60,130,300,300],SCREEN=[[72,142],[288,142],[288,288],[72,288]],TAP=[180,215];
const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);

/** What the camera sees of the laptop from one place. `i` changes the picture on the screen and the room behind it. */
function scene(cv){
  return (M,i,cover)=>{
    let seed=7+i;const next=()=>(seed=seed*16807%2147483647)/2147483647,flat=new cv.Mat(H,W,cv.CV_8UC1,new cv.Scalar(150));
    const box=([a,b,c,d],v)=>cv.rectangle(flat,new cv.Point(a,b),new cv.Point(c,d),new cv.Scalar(v),-1);next();
    box(LID,95);box([...SCREEN[0],...SCREEN[2]],22);
    // The film: blots that are somewhere else in every picture, none of them right at the edge.
    for(let k=0;k<12;k++)cv.circle(flat,new cv.Point(95+next()*170|0,165+next()*100|0),4+next()*10|0,new cv.Scalar(10+next()*60|0),-1);
    if(cover)box(cover,190);cv.GaussianBlur(flat,flat,new cv.Size(3,3),.8);
    const m=cv.matFromArray(3,3,cv.CV_64FC1,M),out=new cv.Mat();cv.warpPerspective(flat,out,m,new cv.Size(W,H),cv.INTER_LINEAR,cv.BORDER_CONSTANT,new cv.Scalar(150));m.delete();flat.delete();return out;
  };
}
/** The camera's place against the first one, and how the flat screen, one unit away, looks from there. */
function camera(turn,t){
  const R=S.rotation(turn),h=[0,1,2].flatMap(i=>[0,1,2].map(j=>R[3*i+j]+(j===2?t[i]:0))),K=[F,0,W/2,0,F,H/2,0,0,1],back=[1/F,0,-W/2/F,0,1/F,-H/2/F,0,0,1];
  return {R,t,f:F,M:S.multiply(S.multiply(K,h),back)};
}
// The farthest corner from its true place, of those in the picture.
const worst=(panel,M)=>Math.max(...panel.corners().map((p,i)=>[p,S.apply(M,...panel.quad[i])]).filter(([,q])=>q[0]>2&&q[1]>2&&q[0]<W-3&&q[1]<H-3).map(([p,q])=>gap(p,q)));

function follows(cv,{find,Panel}){
  const seen=scene(cv),first=seen([1,0,0,0,1,0,0,0,1],0),mask=new Uint8Array(W*H);for(let y=LID[1];y<LID[3];y++)for(let x=LID[0];x<LID[2];x++)mask[y*W+x]=255;
  const all=find(cv,first,mask,W,TAP,6),got=all.find(o=>o.quad.every((p,i)=>gap(p,SCREEN[i])<3));assert(got,`the screen is found round the tap: ${JSON.stringify(all.map(o=>o.quad))}`);
  assert.equal(find(cv,first,new Uint8Array(W*H),W,TAP).length,0,'nothing is found where there is no object');
  const panel=new Panel(first.data,W,H,got.quad),cameras=new Map(),still=[1,0,0,0,1,0];let far=0,last={M:[1,0,0,0,1,0,0,0,1]};first.delete();
  for(let i=1;i<=24;i++){
    // How the picture moved is known to about two pixels, and nothing of how it turned.
    const now=camera([.012*i,-.016*i,.006*i],[.012*i,-.006*i,.004*i]),[a,b]=[last,now].map(c=>S.apply(c.M,...TAP));last=now;
    const pic=seen(last.M,i);assert(panel.step(pic.data,[1,0,b[0]-a[0]+(i%2?2:-2),0,1,b[1]-a[1]-1],null,i),`picture ${i} is found`);pic.delete();
    cameras.set(i,{R:last.R,t:last.t});far=Math.max(far,worst(panel,last.M));
  }
  assert(far<1.5,`the corners stay on the screen while its picture changes: ${far.toFixed(2)} px`);
  // A hand over most of one side: the other three hold it, and it does not get narrower.
  let hidden=0;for(let i=25;i<=28;i++){const pic=seen(last.M,i,[250,150,330,280]);panel.step(pic.data,still,null);pic.delete();hidden=Math.max(hidden,worst(panel,last.M));}
  assert(hidden<4,`a covered side does not move it: ${hidden.toFixed(2)} px`);
  // Seen from many places it is known where it is, also with nothing of it in the picture.
  assert(panel.settle(cameras,F)&&!panel.bent&&panel.room.off<1.5,'it is one flat side of the room');
  const there=camera([-.1,.12,-.05],[-.1,.05,.02]),blank=new Uint8Array(W*H).fill(150);panel.step(blank,null,{R:there.R,t:there.t,f:F});
  assert(!panel.sure&&panel.by==='room','without edges it says that it is not seen');assert(worst(panel,there.M)<4,`the camera alone places it: ${worst(panel,there.M).toFixed(2)} px`);
  // Walked round behind it there is nothing to show, whatever else has four edges there.
  const R=S.rotation([0,Math.PI,0]),t=[0,1,2].map(i=>(i===2?1:0)-R[3*i+2]);panel.step(blank,null,{R,t:[t[0],t[1],t[2]+.4],f:F});assert(panel.away&&!panel.sure,'from behind it is turned away');
  const pic=seen(there.M,40);assert(panel.step(pic.data,null,{R:there.R,t:there.t,f:F}),'and it is found again');pic.delete();assert(worst(panel,there.M)<1.5,'in the right place');
}

/** An edge of the lid and one of the wall behind it are no panel, though they make a rectangle in the tapped picture. */
function twoThings({Panel}){
  const panel=new Panel(new Uint8Array(W*H).fill(90),W,H,SCREEN.map(p=>[...p])),cameras=new Map();
  for(let i=1;i<=16;i++){
    const near=camera([0,0,0],[.02*i,.01*i,0]),far=camera([0,0,0],[.006*i,.003*i,0]);cameras.set(i,{R:near.R,t:near.t});
    panel.seen.set(i,S.quadMap(SCREEN,SCREEN.map((p,k)=>S.apply((k<2?far:near).M,...p))));
  }
  const flat=panel.settle(cameras,F);assert(!flat||panel.bent||Math.abs(flat.n[1])>.5,'two things one behind the other are not a side that faces the camera');
}

/** A line in the table that happens to lie along the edge of a lid runs on past its corners: that rectangle comes last. */
function runsOn(cv,{find}){
  const pic=new cv.Mat(H,W,cv.CV_8UC1,new cv.Scalar(150)),box=([a,b,c,d],v)=>cv.rectangle(pic,new cv.Point(a,b),new cv.Point(c,d),new cv.Scalar(v),-1);
  const lid=[110,180,250,300];box(lid,60);box([0,308,W,H],95);cv.GaussianBlur(pic,pic,new cv.Size(3,3),.8);
  const mask=new Uint8Array(W*H);for(let y=lid[1];y<310;y++)for(let x=lid[0];x<lid[2];x++)mask[y*W+x]=255;
  const all=find(cv,pic,mask,W,[180,240],6);pic.delete();assert(all.length&&Math.abs(all[0].quad[2][1]-lid[3])<4,`the edge of the lid and not the line behind it: ${JSON.stringify(all.map(o=>[o.quad,o.past]))}`);
  assert(!(all[0].past>.5),'whose edges end at its corners');for(const o of all)if(o.quad[2][1]>305)assert(o.past>.9,'the line is known to run on');
}

async function main(){
  if(!fs.existsSync(file)){console.log('NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  const api=require(path.join(web,'phone-panel.js'));follows(cv,api);twoThings(api);runsOn(cv,api);console.log('Panel: found round the tap, followed while its picture changes, covered, out of sight and found again passed.');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
