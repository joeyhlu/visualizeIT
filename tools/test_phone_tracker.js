// Tracks printed objects through drawn camera moves whose true position is known.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js'));
const file=process.env.PHONE_OPENCV||path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js');
const W=360,H=480;

function geometry(){
  const round=S.cylinderFrom({width:W,height:H,left:[120,240],right:[240,240],axis:[0,1],tilt:.2});
  for(const [x,y] of [[180,240],[140,200],[225,300]]){const p=round.project(round.lift(x,y,round.start),round.start);assert(Math.hypot(p[0]-x,p[1]-y)<1e-9,'a point on the cylinder comes back to its pixel');}
  assert.equal(round.lift(60,240,round.start),null,'beside the cylinder there is no surface');
  const bent=S.fromSpec({...round.spec,taper:.12,swell:-.3});for(const [x,y] of [[180,240],[150,205],[210,280]]){const uv=bent.lift(x,y,bent.start),p=uv&&bent.project(uv,bent.start);assert(p&&Math.hypot(p[0]-x,p[1]-y)<1e-6,'nor does it move on one that widens and bends in');}
  const H1=[1.1,.05,4,-.03,.95,8,1e-4,2e-4,1],q=S.apply(H1,100,200),back=S.apply(S.invert(H1),...q);assert(Math.hypot(back[0]-100,back[1]-200)<1e-9);
  const quad=S.quadMap([[0,0],[1,0],[1,1],[0,1]],[[10,20],[200,30],[190,300],[5,280]]);assert(Math.hypot(S.apply(quad,1,1)[0]-190,S.apply(quad,1,1)[1]-300)<1e-9);
}
let seed=7;const random=()=>(seed=Math.imul(seed^seed>>>15,2246822519)+0x9e3779b9|0,(seed>>>0)/2**32);
/** Blocks of random grey: print with corners of many sizes. */
function print(){
  const out=new Float32Array(W*H).fill(150);
  for(let i=0;i<900;i++){const x=random()*W|0,y=random()*H|0,w=4+random()*22|0,h=4+random()*22|0,v=30+random()*200;for(let b=y;b<Math.min(H,y+h);b++)out.fill(v,b*W+x,b*W+Math.min(W,x+w));}
  return out;
}
const table=print(),label=print();
const sample=(img,x,y)=>{const i=Math.max(0,Math.min(W-2,Math.floor(x))),j=Math.max(0,Math.min(H-2,Math.floor(y))),a=Math.min(1,Math.max(0,x-i)),b=Math.min(1,Math.max(0,y-j)),k=j*W+i;return (img[k]*(1-a)+img[k+1]*a)*(1-b)+(img[k+W]*(1-a)+img[k+W+1]*a)*b;};
/** One camera picture: the object at `state` over a dim background that moves by itself. */
function draw(surface,state,inside,shift=0){
  const out=new Uint8Array(W*H),lift=surface.lifter(state);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const uv=lift(x,y),p=uv&&surface.project(uv,surface.start);
    out[y*W+x]=(p&&inside(p[0],p[1])?sample(label,p[0],p[1]):60+.2*sample(table,(x+shift)%W,y))+4*(random()-.5);
  }
  return {gray:out,width:W,height:H};
}
const maskOf=inside=>{const m=new Uint8Array(W*H);for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(inside(x,y))m[y*W+x]=255;return m;};
/** Largest pixel error over a grid on the object, or null while hidden. */
function error(result,surface,state,points){
  if(!result.valid)return null;const found=S.fromSpec(result.surface);
  return Math.max(...points.map(([x,y])=>{const a=surface.project(surface.lift(x,y,surface.start),state),uv=found.lift(x,y,found.start),b=uv&&found.project(uv,result.state);return b?Math.hypot(a[0]-b[0],a[1]-b[1]):99;}));
}
const grid=(x0,y0,x1,y1)=>[0,.5,1].flatMap(a=>[0,.5,1].map(b=>[x0+(x1-x0)*a,y0+(y1-y0)*b]));

async function main(){
  geometry();
  if(!fs.existsSync(file)){console.log('Phone geometry passed. Tracking was NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  const {Tracker}=require(path.join(web,'phone-tracker.js'));

  { // A flat card that turns, tilts and comes closer, leaves the picture, and returns somewhere else.
    const card=(x,y)=>x>90&&x<270&&y>120&&y<360,plane=new S.Plane({kind:'plane',width:W,height:H}),points=grid(110,140,250,340);
    const at=t=>{const a=.5*t,s=1+.35*t,c=Math.cos(a)*s,n=Math.sin(a)*s;return [c,-n,180-180*c+240*n+30*t,n,c,240-180*n-240*c,4e-4*t,2e-4*t,1];};
    const tracker=new Tracker(cv);tracker.start(draw(plane,plane.start,card));
    let result=tracker.setMask({mask:maskOf(card),width:W,height:H,point:{x:.5,y:.5}});assert(result.valid&&result.outline.quad,'a card is found as a four-sided shape');
    for(let i=1;i<=30;i++){const state=at(i/30);result=tracker.update(draw(plane,state,card,i));const e=error(result,plane,state,points);assert(e!==null&&e<1.5,`card, frame ${i}: ${e} px`);}
    for(let i=0;i<12;i++)result=tracker.update(draw(plane,plane.start,()=>false,i*3));
    assert.equal(result.valid,false,'nothing is shown while the object is out of view');assert.equal(result.reason,'searching');
    const state=at(.4);for(let i=0;i<3;i++)result=tracker.update(draw(plane,state,card,50));
    const e=error(result,plane,state,points);assert(e!==null&&e<1.5,`card after returning: ${e} px`);tracker.close();
  }
  { // A can that turns by 45 degrees: the design has to follow it round, not slide across.
    const round=S.cylinderFrom({width:W,height:H,left:[110,240],right:[250,240],axis:[0,1],tilt:0}),can=(x,y)=>x>110&&x<250&&y>110&&y<370,points=grid(150,170,210,310);
    const at=t=>{const R=S.multiply(round.start.slice(0,9),S.rotation([0,.8*t,0]));return [...R,...round.start.slice(9)];};
    const tracker=new Tracker(cv);tracker.start(draw(round,round.start,can));let result=tracker.setMask({mask:maskOf(can),width:W,height:H,point:{x:.5,y:.5}});assert(result.valid);
    let late=0;for(let i=1;i<=40;i++){const state=at(i/40);result=tracker.update(draw(round,state,can,i));if(i>25)late=Math.max(late,error(result,round,state,points)??99);}
    assert.equal(result.surface.kind,'cylinder','turning shows that the can is round');assert(late<4,`can, last frames: ${late} px`);tracker.close();
  }
  { // Too plain to follow: say so rather than guess.
    const tracker=new Tracker(cv),plain={gray:new Uint8Array(W*H).fill(128),width:W,height:H};tracker.start(plain);
    const result=tracker.setMask({mask:maskOf((x,y)=>x>90&&x<270&&y>120&&y<360),width:W,height:H,point:{x:.5,y:.5}});assert.equal(result.valid,false);assert.equal(result.reason,'insufficient-features');
    assert.equal(tracker.setMask({mask:new Uint8Array(W*H),width:W,height:H}).reason,'empty-mask');assert.equal(tracker.update({gray:new Uint8Array(100),width:10,height:10}).reason,'dimension-change');
    tracker.reset();assert.equal(tracker.update(plain).reason,'not-started');tracker.close();
  }
  console.log('Phone tracker: flat, round, lost-and-found and plain objects passed.');
}
main().catch(error=>{console.error(typeof error==='number'?`OpenCV error ${error}`:error.stack.slice(0,1500));process.exit(1);});
