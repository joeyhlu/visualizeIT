// The design held on the look of the object under it: slides taken out in the same frame, no false corrections after
// a quick turn, bent sides, and a design that stays put when the shape is measured again. All on drawn scenes.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js')),O=require(path.join(web,'phone-overlay.js'));
const file=process.env.PHONE_OPENCV||path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js'),W=360,H=480,SPOT=[180,240];
const SHEET={kind:'sheet',width:W,height:H,focal:384,at:SPOT,reach:80,bend:[.03,-.02,.05,.01,.02]},MOVED=[...S.rotation([.05,-.3,.08]),.2,-.03,.05];
const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);

function bent(){
  const g=S.fromSpec(SHEET);
  for(const [x,y] of [[180,240],[130,200],[220,300],[240,180]]){const p=g.project([x,y],MOVED),q=g.lift(p[0],p[1],MOVED);assert(gap(q,[x,y])<.1,'a bent side goes to the picture and back');}
  const start=g.project([130,200],g.start);assert(gap(start,[130,200])<1e-6,'in the tapped picture everything is where it was tapped');
  const p=S.apply(g.flat(MOVED),...SPOT);assert(gap(p,g.project(SPOT,MOVED))<1e-3,'the flat side touches it at the spot');
}

/** A picture of blots, and what the camera sees of it through a homography. */
function scene(cv,PhoneGrip){
  let seed=7;const next=()=>(seed=seed*16807%2147483647)/2147483647,flat=new cv.Mat(H,W,cv.CV_8UC1,new cv.Scalar(128));
  for(let i=0;i<500;i++)cv.circle(flat,new cv.Point(next()*W|0,next()*H|0),2+next()*7|0,new cv.Scalar(40+next()*180|0),-1);cv.GaussianBlur(flat,flat,new cv.Size(3,3),.8);
  const mask=new Uint8Array(W*H);for(let y=60;y<420;y++)for(let x=60;x<300;x++)mask[y*W+x]=255;
  const seen=M=>{const m=cv.matFromArray(3,3,cv.CV_64FC1,M),o=new cv.Mat();cv.warpPerspective(flat,o,m,new cv.Size(W,H),cv.INTER_LINEAR,cv.BORDER_CONSTANT,new cv.Scalar(128));m.delete();return {mat:o,x:0,y:0,k:1};};
  const grip=()=>{const g=new PhoneGrip.Grip(cv,{width:W,height:H});g.start({mat:PhoneGrip.copy(cv,flat),x:0,y:0,k:1},{n:0,mask,wide:W,spot:SPOT,reach:70});assert(g.looks.length===1&&g.looks[0].spots.length>=20,'the tapped look has marks');return g;};
  return {seen,grip};
}
const plane=state=>({surface:{kind:'plane',width:W,height:H},state}),shifted=(M,x,y)=>S.multiply([1,0,x,0,1,y,0,0,1],M);
const off=(out,M)=>gap(S.apply(out.state,...SPOT),S.apply(M,...SPOT));

function slides(cv,PhoneGrip){
  const {seen,grip}=scene(cv,PhoneGrip),g=grip();let far=0,M;
  for(let i=1;i<=12;i++){
    // The room says where the object is, but ever more to the side: the object is not as far away as was thought.
    M=[1-.004*i,.003*i,2*i,-.002*i,1+.002*i,-i,0,0,1];const image=seen(M),out=g.hold(image,plane(shifted(M,.6*i,-.4*i)),1,null);image.mat.delete();far=Math.max(far,off(out,M));
  }
  // What the drawing is told about the object's own movement, so that no correction shows as a wobble.
  const M2=shifted(M,14,-9),pic=seen(M2),next=g.hold(pic,plane(shifted(M2,16,5)),2,null,null),at=S.apply([...next.flow,0,0,1],...S.apply(M,...SPOT));pic.mat.delete();
  assert(gap(at,S.apply(M2,...SPOT))<1,`the drawing goes with the object itself: ${gap(at,S.apply(M2,...SPOT)).toFixed(1)} px`);M=M2;
  assert(far<.6,`a slow slide is taken out in the same frame: ${far.toFixed(2)} px`);
  // A new map in the middle of a quick turn, when what is around the object seems to have gone somewhere else.
  const N=shifted(M,30,12),image=seen(N),out=g.hold(image,plane(N),3,[.68,-.2,95,.2,.75,70]);image.mat.delete();
  assert(off(out,N)<1,`no correction that the object itself does not bear out: ${off(out,N).toFixed(1)} px`);g.close();
}

/** The room is suddenly wrong by more than the marks can bridge: the spot is looked for around there. */
function found(cv,PhoneGrip){
  const {seen,grip}=scene(cv,PhoneGrip),g=grip(),M=[1.02,.05,-6,-.04,.98,9,0,0,1];let out;
  for(let i=0;i<8;i++){const image=seen(M);out=g.hold(image,plane(i<3?M:shifted(M,34,-20)),1,null);image.mat.delete();}
  assert(off(out,M)<1,`a lost spot is found again: ${off(out,M).toFixed(1)} px`);g.close();
}

/** The movement of the object itself, from picture to picture, whatever the measured place says. */
function glued(cv,PhoneGrip){
  const {seen,grip}=scene(cv,PhoneGrip),g=grip(),glue=new PhoneGrip.Glue(g);let M=[1,0,0,0,1,0,0,0,1],far=0,sum=0;
  for(let i=1;i<=20;i++){
    const N=[1-.002*i,.004*i,4*i,-.003*i,1+.001*i,-2*i,0,0,1],image=seen(N),shake=i%2?3:-3,m=glue.step(image,plane(shifted(N,shake,-shake)),[1,0,4+shake,0,1,-2]);image.mat.delete();
    if(i>1){assert(m&&glue.info.by==='print','the print says how it moved');const d=gap(S.apply([...m,0,0,1],...S.apply(M,...SPOT)),S.apply(N,...SPOT));far=Math.max(far,d);sum+=d;}M=N;
  }
  assert(far<.35&&sum/19<.15,`movement of the object from picture to picture: ${(sum/19).toFixed(2)} px off, ${far.toFixed(2)} at most`);
  // Nothing to see: what is around it leads.
  const blank={mat:new cv.Mat(H,W,cv.CV_8UC1,new cv.Scalar(90)),x:0,y:0,k:1},around=[1,0,5,0,1,1];assert.deepEqual(glue.step(blank,plane(M),around),around,'without print the movement around it counts');assert.equal(glue.info.by,'around');
  blank.mat.delete();glue.close();g.close();
}

function stays(){
  const outline={box:[100,120,260,400],quad:null,point:[...SPOT],left:[100,240],right:[260,240],axis:[0,1],round:false},seen=(p,a,b)=>p.surface.project(p.at(a,b),p.surface.start);
  const drum=S.cylinderFrom({width:W,height:H,left:[100,240],right:[260,240],axis:[0,1],tilt:.2}),first=new O.Placement(S.fromSpec({...drum.spec,band:[-1.2*drum.radius,.6*drum.radius]}),outline);
  for(const spec of [{...drum.spec,band:[-.4*drum.radius,1.4*drum.radius]},SHEET,{kind:'plane',width:W,height:H}]){
    const p=new O.Placement(S.fromSpec(spec),outline,first),size=q=>gap(seen(q,.05,0),seen(q,-.05,0))*gap(seen(q,0,.05),seen(q,0,-.05));
    assert(gap(seen(p,0,0),seen(first,0,0))<.5,`the design stays where it is when the shape turns out ${spec.kind}`);assert(Math.abs(size(p)/size(first)-1)<.05,'and as large');
    const uv=p.at(.2,-.1),back=p.from(uv);assert(gap(back,[.2,-.1])<1e-6,'fingers still find it');
  }
}

/** Measured in turn as a whole side and as one with an edge close by, the design does not shrink step by step. */
function keepsSize(){
  const outline={box:[60,100,300,400],quad:null,point:[...SPOT],left:[60,250],right:[300,250],axis:[0,1],round:false},seen=(p,a,b)=>p.surface.project(p.at(a,b),p.surface.start);
  const side=(size,more)=>S.fromSpec({kind:'plane',width:W,height:H,lay:{right:[1,0,0],down:[0,1,0],at:[...SPOT],size,...more}}),whole=side(.4,{whole:true,true:true,snug:true}),part=side(.25,{snug:true});
  let p=new O.Placement(whole,outline);const width=q=>gap(seen(q,.5,0),seen(q,-.5,0)),first=width(p);
  for(const next of [part,whole,part,whole,part])p=new O.Placement(next,outline,p);
  assert(Math.abs(width(p)/first-1)<.02,'the design keeps its size once the whole side has been measured');
  assert(width(new O.Placement(part,outline,new O.Placement(side(.4,{}),outline)))<.7*first,'but gets smaller when it turns out to lie across an edge');
}

function uneven(cv){
  const {roundness}=require(path.join(web,'phone-live.js')),m=new Uint8Array(W*H);
  // A camera on its round foot: wider to one side at the top.
  for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(y>150&&y<260&&x>125&&x<235-(y>200?(y-200)*.7:0)&&y>190-.35*(x-125)||Math.hypot((x-165)/42,(y-290)/45)<1)m[y*W+x]=255;
  const r=roundness(cv,m,W,W);assert(!r||r.sure<.6,'a camera on a round foot is not a round thing');
}

async function main(){
  if(!fs.existsSync(file)){console.log('NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  bent();stays();keepsSize();const grip=require(path.join(web,'phone-grip.js'));slides(cv,grip);found(cv,grip);glued(cv,grip);uneven(cv);console.log('Grip: slides, the print from picture to picture, quick turns, a lost spot, bent sides and a design that stays put passed.');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
