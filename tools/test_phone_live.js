// Walks a drawn camera round a plain board in a printed room. The board has no print to follow, so only the
// room can say where it is. The true position is known in every picture.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js'));
const file=path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js');
const W=360,H=480,LATE=12;                                   // frames until the first outline is ready
let seed=11;const random=()=>(seed=Math.imul(seed^seed>>>15,2246822519)+0x9e3779b9|0,(seed>>>0)/2**32);
const SIZE=3072,print=new Float32Array(SIZE*SIZE).fill(140);
for(let i=0;i<81000;i++){const x=random()*SIZE|0,y=random()*SIZE|0,w=5+random()*26|0,h=5+random()*26|0,v=50+random()*160;for(let b=y;b<Math.min(SIZE,y+h);b++)print.fill(v,b*SIZE+x,b*SIZE+Math.min(SIZE,x+w));}
const ink=(u,v)=>{const x=((u*170+1536)%SIZE+SIZE)%SIZE,y=((v*170+1536)%SIZE+SIZE)%SIZE,i=x|0,j=y|0,a=x-i,b=y-j,at=(p,q)=>print[(q%SIZE)*SIZE+p%SIZE];return (at(i,j)*(1-a)+at(i+1,j)*a)*(1-b)+(at(i,j+1)*(1-a)+at(i+1,j+1)*a)*b;};
const unit=v=>{const l=Math.hypot(...v);return v.map(a=>a/l);},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
/** A camera at `turn` radians round the board, looking at it (or beside it). y points down. */
function camera(turn,f,aside=0){
  const e=[2.3*Math.sin(turn),-1.1,-2.3*Math.cos(turn)],z=unit([aside-e[0],-.4-e[1],-e[2]]),x=unit(cross([0,1,0],z));return {e,x,y:cross(z,x),z,f};
}
const ray=(c,px,py)=>{const a=(px-W/2)/c.f,b=(py-H/2)/c.f;return [0,1,2].map(i=>c.x[i]*a+c.y[i]*b+c.z[i]);};
const onBoard=(c,px,py)=>{const d=ray(c,px,py),t=-c.e[2]/d[2];return t>0?[c.e[0]+t*d[0],c.e[1]+t*d[1],0]:null;};
const board=p=>p&&Math.abs(p[0])<.36&&p[1]>-.85&&p[1]<0;
const spot=(c,p)=>{const d=p.map((v,i)=>v-c.e[i]),z=dot(d,c.z);return [c.f*dot(d,c.x)/z+W/2,c.f*dot(d,c.y)/z+H/2];};
/** One picture. `light` is what the phone's exposure does to it. */
function draw(c,light=v=>v){
  const gray=new Uint8Array(W*H),mask=new Uint8Array(W*H);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const d=ray(c,x,y),p=onBoard(c,x,y),ground=d[1]>1e-6?-c.e[1]/d[1]:Infinity;let v;
    if(board(p)){v=205;mask[y*W+x]=255;}
    else if(ground<9){v=ink(c.e[0]+ground*d[0],c.e[2]+ground*d[2]);}
    else{const t=9;v=255-ink((c.e[1]+t*d[1])*.4+3,(c.e[0]+t*d[0])*.4);}
    gray[y*W+x]=Math.max(0,Math.min(255,light(v)+4*(random()-.5)));
  }
  return {gray,mask};
}

/** Plays a walk to the live tracker the way the page does, the mapper a third of a second behind.
 *  Returns the largest pixel error on the board per frame, null where nothing is shown. */
function play(cv,{Live,Mapper},{f,frames,at,light=()=>v=>v}){
  let map=null;const jobs=[],due=[],errors=[],old=[];
  const live=new Live(cv,m=>{if(m.type==='begin')map=new Mapper(cv,m);else if(m.type!=='reset')jobs.push(m);});
  let truth=null,first=null;
  const step=i=>{
    while(due.length&&due[0][0]<=i)due.shift()[1]();
    if(i%10===0&&map){while(jobs.length){const j=jobs.shift();({key:()=>map.add(j.key),forget:()=>map.forget(),spot:()=>map.spot(j),tap:()=>map.tapped(j),outline:()=>map.outlined(j)})[j.type]();}const m=map.update();if(m)due.push([i+10,()=>live.use(m)]);}
    const a=live.ask();if(a)due.push([i+8,()=>live.outlined({n:a.n,mask:old[a.n],wide:W})]);due.sort((p,q)=>p[0]-q[0]);
  };
  for(let i=0;i<frames;i++){
    const c=camera(...at(i,f)),{gray,mask}=draw(c,light(i)),frame={gray,width:W,height:H};old.push(mask);step(i);
    if(i<20){live.watch(frame);continue;}
    if(i===20){
      live.start(frame);first={mask,width:W,height:H};const [px,py]=spot(c,[0,-.45,0]);first.point={x:px/W,y:py/H};
      truth=[[-25,-25],[0,0],[25,-25],[25,25],[-25,25]].map(([a,b])=>[[px+a,py+b],onBoard(c,px+a,py+b)]);continue;
    }
    if(i===20+LATE)live.setMask(first);
    const r=live.update(frame);if(i<20+LATE)continue;
    if(!r.valid){errors.push(null);continue;}
    const found=S.fromSpec(r.surface);errors.push(Math.max(...truth.map(([[x,y],p])=>{const uv=found.lift(x,y,found.start),q=uv&&found.project(uv,r.state),t=spot(c,p);return q?Math.hypot(q[0]-t[0],q[1]-t[1]):99;})));
  }
  live.close();return errors;
}
const share=(e,most)=>e.filter(v=>v!==null&&v<most).length/e.length;

if(process.env.SEED)seed=Number(process.env.SEED);
async function main(){
  if(!fs.existsSync(file)){console.log('NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  const L=require(path.join(web,'phone-live.js')),walk=(i,f)=>[-.45+.0085*i,f];
  const say=(name,e)=>console.log(name,`within 12 px ${(100*share(e,12)).toFixed(0)}%, hidden ${e.filter(v=>v===null).length} of ${e.length}, at the end ${e.at(-1)?.toFixed(1)} px`);

  const usual=play(cv,L,{f:.8*H,frames:110,at:walk});say('A usual lens:',usual);
  assert(share(usual,12)>.85,'a plain board keeps its design while the camera walks round it');assert(usual.at(-1)<8);

  const long=play(cv,L,{f:1.3*H,frames:110,at:walk});say('A long lens:',long);
  assert(share(long,12)>.8,'a phone with another lens works too');assert(long.at(-1)<12);

  // Phones change the exposure all the time, often in one step. On faint print, like plain cloth,
  // that changes the picture more than the print does.
  const flicker=play(cv,L,{f:.8*H,frames:110,at:walk,light:i=>{const down=i>=60&&i<85;return v=>.2*v+(down?70:130);}});say('Exposure steps:',flicker);
  assert(share(flicker,12)>.85,'a change of exposure does not lose the design');

  // Look away from the board and back.
  const away=play(cv,L,{f:.8*H,frames:130,at:(i,f)=>{const s=i<75?0:i<90?(i-75)/15:i<100?1:i<115?(115-i)/15:0;return [-.45+.0085*Math.min(i,75),f,2.6*s];}});say('Looking away:',away);
  assert(away.slice(-10).every(v=>v!==null&&v<12),'the design is back where it was after looking away');
  console.log('Live room tests passed.');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
