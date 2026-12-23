// Films a drawn room with a camera whose true path is known, and checks phone-scene.js against it.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js')),P=require(path.join(web,'phone-scene.js'));
const file=path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js');
const W=270,H=360,F=.8*H,size={width:W,height:H,f:F};
let seed=5;const random=()=>(seed=Math.imul(seed^seed>>>15,2246822519)+0x9e3779b9|0,(seed>>>0)/2**32);
const print=Array.from({length:512},()=>new Float32Array(512).fill(130));
for(let i=0;i<2600;i++){const x=random()*512|0,y=random()*512|0,w=4+random()*24|0,h=4+random()*24|0,v=30+random()*200;for(let b=y;b<Math.min(512,y+h);b++)print[b].fill(v,x,Math.min(512,x+w));}
const ink=(u,v)=>{u=(u*90%512+512)%512;v=(v*90%512+512)%512;const i=u|0,j=v|0,a=u-i,b=v-j,p=print[j],q=print[(j+1)%512],k=(i+1)%512;return (p[i]*(1-a)+p[k]*a)*(1-b)+(q[i]*(1-a)+q[k]*a)*b;};
/** Camera at angle t round the origin, looking at it from a little above. Down is +y. */
function camera(t){
  const eye=[3*Math.sin(t),-1.4+.3*Math.sin(3*t),-3*Math.cos(t)],z=S.unit(eye.map((v,i)=>[0,-.4,0][i]-v)),x=S.unit(S.cross([0,1,0],z)),y=S.cross(z,x);
  return [...x,...y,...z,-S.dot(x,eye),-S.dot(y,eye),-S.dot(z,eye)];
}
// A plain white cup that gets wider towards the top, standing on a printed floor in front of printed walls.
const cup={r:y=>.35-.2*(y+.4),low:0,high:-.9};
function film(c){
  const gray=new Uint8Array(W*H),mask=new Uint8Array(W*H),o=P.eye(c);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const d=P.beam(size,c,[x,y]);let t=1e9,v=0;
    for(const [axis,at,a,b] of [[1,0,0,2],[2,3,0,1],[0,4,2,1],[0,-4,2,1],[2,-4,0,1]]){const s=(at-o[axis])/d[axis];if(s>.01&&s<t){t=s;v=ink(o[a]+s*d[a]+axis*3,o[b]+s*d[b]);}}
    const g=-.2,e=.35+g*(o[1]+.4),A=d[0]*d[0]+d[2]*d[2]-g*g*d[1]*d[1],B=o[0]*d[0]+o[2]*d[2]-g*e*d[1],q=B*B-A*(o[0]*o[0]+o[2]*o[2]-e*e);
    if(q>0){const s=(-B-Math.sqrt(q))/A,at=o[1]+s*d[1];if(s>0&&s<t&&at<cup.low&&at>cup.high){v=235;mask[y*W+x]=255;}}
    gray[y*W+x]=Math.max(0,Math.min(255,v+4*(random()-.5)));
  }
  return {gray,mask};
}
const between=(a,b)=>{const R=S.multiply(b.slice(0,9),[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]]);return Math.acos(Math.min(1,(R[0]+R[4]+R[8]-1)/2))*180/Math.PI;};

async function main(){
  if(!fs.existsSync(file)){console.log('The scene solver was NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  const truth=Array.from({length:60},(_,i)=>camera(i/59*1.2)),shots=truth.map(film),scene=new P.Scene(cv,{width:W,height:H});
  for(const s of shots)scene.add(s.gray);const found=scene.solve();
  assert(found&&found.placed===60,`every frame gets a camera: ${JSON.stringify(found)}`);assert(found.error<.6,`points agree: ${found.error} px`);assert(Math.abs(found.f-.8)<.04,`focal length ${found.f}`);
  // Only relative movement can be known: compare turns, and distances after matching their scale.
  const own=scene.cameras,step=(cs,i)=>Math.hypot(...P.eye(cs[i]).map((v,k)=>v-P.eye(cs[0])[k])),scale=step(truth,59)/step(own,59);
  for(const i of [10,25,40,59]){
    assert(Math.abs(between(own[0],own[i])-between(truth[0],truth[i]))<1,`turn at frame ${i}`);assert(Math.abs(step(own,i)*scale/step(truth,i)-1)<.05,`distance at frame ${i}`);
  }
  // The plain cup has nothing to follow. Its outlines alone have to give its place, width and slant.
  const true0={...size,f:scene.f},views=[0,12,24,36,48,59].map(n=>({camera:own[n],mask:shots[n].mask,wide:W})),spot=P.spot(size,truth[0],[0,-.4,0]).map(Math.round),row=shots[0].mask.subarray(spot[1]*W,(spot[1]+1)*W),left=[row.indexOf(255),spot[1]],right=[row.lastIndexOf(255),spot[1]];
  const s=P.roundShape(true0,views,{point:spot,left,right,axis:[0,1]},[.8,1,1.2].map(k=>k*2.9/scale));
  assert(s&&s.used===6&&s.off<1,`the cup's outlines fit: ${s&&s.off} px`);assert(Math.abs(s.r*scale-.35)<.02,`radius ${s.r*scale}`);assert(Math.abs(Math.abs(s.k)-.2)<.05,`slant ${s.k}`);
  const {surface,states}=P.roundStates(true0,own,0,s,[0,1]),round=S.fromSpec(surface),uv=round.lift(...spot,round.start),o=P.eye(truth[0]),d=P.beam(size,truth[0],spot);
  // The tapped spot, carried through the clip.
  let t=2;for(let i=0;i<60;i++){const y=o[1]+t*d[1];t+=Math.hypot(o[0]+t*d[0],o[2]+t*d[2])-cup.r(y);}
  const X=o.map((v,i)=>v+t*d[i]);for(const i of [10,25,40]){const a=P.spot(size,truth[i],X),b=round.project(uv,states[i]);assert(b&&Math.hypot(a[0]-b[0],a[1]-b[1])<2.5,`design at frame ${i}: ${a} and ${b}`);}
  scene.close();
  { // A flat side keeps its place, also when the camera goes to the far side of the picture's origin.
    const n=S.unit([.03,-1,.05]),points=Array.from({length:60},()=>{const x=random()-.5,z=random()-.5;return [x,(-.3-n[0]*x-n[2]*z)/n[1],z];}).concat([[0,-1.5,.2],[.3,-1,.1]]),shape=P.flatShape(points,points.map(()=>1),.02);
    assert(shape.share>.9&&Math.abs(Math.abs(S.dot(shape.n,n))-1)<1e-4,'the plane is found among strays');
    const around=[0,1,2,3,4,5,6].map(i=>camera(i*.9)),made=P.flatStates(size,around,0,shape,[[90,175],[180,175],[180,230],[90,230]]),v=P.beam(size,around[0],[130,205]),e=P.eye(around[0]),k=(shape.d-S.dot(shape.n,e))/S.dot(shape.n,v),Y=e.map((q,i)=>q+k*v[i]);
    around.forEach((c,i)=>{const a=P.spot(size,c,Y),b=made.states[i]&&S.apply(made.states[i],130,205);assert(b&&Math.hypot(a[0]-b[0],a[1]-b[1])<.01,`flat side from camera ${i}`);});
  }
  console.log('Phone scene: camera path, plain tapered cup and flat side passed.');process.exit();
}
main().catch(error=>{console.error(typeof error==='number'?`OpenCV error ${error}`:error.stack.slice(0,1500));process.exit(1);});
