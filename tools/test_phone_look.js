// Whether a design looks as if it belongs to the object: round things told from boxes by their outline, a place
// that fits the object, the light of the scene, corrections that glide instead of jump, and a drawing that does not tremble. All on drawn scenes.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js')),Light=require(path.join(web,'phone-light.js'));
const file=process.env.PHONE_OPENCV||path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js'),W=360,H=480;
const blank=()=>new Uint8Array(W*H),fill=inside=>{const m=blank();for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(inside(x,y))m[y*W+x]=255;return m;};
/** A bottle seen from a little above: a neck, shoulders, and a body on a curved foot. */
const bottle=fill((x,y)=>{const a=Math.abs(x-180);if(y<90||y>400)return false;if(y<170)return a<18;if(y<210)return a<18+42*(y-170)/40;return a<60&&y<370+28*Math.sqrt(Math.max(0,1-(a/60)**2));});
const box=fill((x,y)=>x>110&&x<250&&y>120&&y<360);

function outlines(cv){
  const {roundness,Live}=require(path.join(web,'phone-live.js')),b=roundness(cv,bottle,W,W),q=roundness(cv,box,W,W);
  assert(b.sure>.6,'a bottle is taken for round from its outline alone');assert(q.sure<.6,'a book is not');
  assert(Math.abs(b.left[0]-120)<4&&Math.abs(b.right[0]-240)<4,'its sides are the sides of its body');
  const drum=S.cylinderFrom({width:W,height:H,...b}),band=S.bandOf(drum,bottle,W);assert(band,'the body has a straight part');
  const [top,foot]=band.map(h=>drum.project([0,h],drum.start)[1]);assert(top>185&&foot<415&&foot-top>110,`the design stays on the body, off the neck: ${top} to ${foot}`);
  assert.equal(S.bandOf(drum,fill((x,y)=>Math.hypot(x-180,y-300)<20),W),null,'where nothing is straight there is no place');
  // The next measurement finds another band. The design must not climb or drop for that.
  const live={pin:null,outline:{point:[180,300]}},steady=(g,range)=>Live.prototype.steady.call(live,g,range),mid=r=>(r[0]+r[1])/2,r=drum.radius;
  steady(drum,[-1.05*r,1.05*r]);const kept=steady(drum,[-1.6*r,.9*r]);assert(Math.abs(mid(kept))<.06*r,'the design keeps its height on the object');
  const moved=steady(drum,[1.5*r,3.5*r]);assert(moved.every((v,i)=>Math.abs(v-[1.5*r,3.5*r][i])<1e-9),'unless that place is no longer on it');
  const fresh=(point,range)=>mid(Live.prototype.steady.call({pin:null,outline:{point}},drum,range))/r;
  assert(Math.abs(fresh([180,300],[-2.4*r,2*r])+.2)<.02,'it starts in the middle of the straight part');
  assert(fresh([180,300],[-.3*r,5*r])<.9,'but not when the tap was near an end');
}

/** The picture of a flat thing with lines on it, turned by `turn` on its side, seen by a camera leaning over. */
function grains(){
  const f=S.FOCAL*H,a=.8,n=[0,-Math.sin(a),-Math.cos(a)],p=[0,0,1],right=[1,0,0],down=S.cross(right,n).map(v=>-v),size={width:W,height:H,focal:f};
  const at=(x,y)=>{const q=[(x-W/2)/f,(y-H/2)/f,1],k=S.dot(n,p)/S.dot(n,q),d=q.map((v,i)=>v*k-p[i]);return [S.dot(d,right),S.dot(d,down)];};
  for(const turn of [-.6,-.2,0,.35,.7]){
    const c=Math.cos(turn),s=Math.sin(turn),gray=new Uint8Array(W*H),mask=new Uint8Array(W*H);
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){const [u,v]=at(x,y),i=c*u+s*v,j=-s*u+c*v,on=Math.abs(i)<.25&&Math.abs(j)<.32;mask[y*W+x]=on?255:0;if(!on){gray[y*W+x]=120;continue;}
      let sum=0;for(let k=0;k<16;k++)sum+=Math.floor((at(x-.4+.2*(k%4),y-.4+.2*(k>>2)).reduce((q,v,i)=>q+v*[-s,c][i],0))/.05)%2?70:180;gray[y*W+x]=sum/16;}
    const g=S.grain(n,size,{box:[0,0,W,H],point:[W/2,H/2]},gray,mask,W),want=[-s*right[0]+c*down[0],-s*right[1]+c*down[1],-s*right[2]+c*down[2]],off=Math.acos(Math.min(1,Math.abs(S.dot(g.down,want))));
    assert(Math.min(off,Math.PI/2-off)<.04,`a design is turned like the lines on a flat thing: ${turn}, off by ${off}`);
    const lay=S.layOn(n,size,{point:[W/2+12,H/2-9],across:g},mask,W);assert(lay.whole&&Math.hypot(lay.at[0]-W/2,lay.at[1]-H/2)<6,'and goes to the middle of the side');
  }
  const wall=[0,.3,-.954],up=S.unit([.26,-.93,-.26]),plain=S.grain(wall,size,{box:[60,60,300,420],point:[W/2,H/2]},new Uint8Array(W*H).fill(9),box,W,up);
  assert(Math.abs(S.dot(plain.down,S.unit(S.cross(up,wall))))<1e-6&&S.dot(plain.down,up)<-.9,'a plain thing that stands is as upright as the room');
}

function flat(){
  // A square board turned 40 degrees to the side: what is laid on it must be a square on the board, not in the picture.
  const f=384,t=40*Math.PI/180,n=[Math.sin(t),0,Math.cos(t)],across=[Math.cos(t),0,-Math.sin(t)],see=(u,v)=>{const p=[across[0]*u,v,3+across[2]*u];return [f*p[0]/p[2]+W/2,f*p[1]/p[2]+H/2];};
  const back=S.invert(S.quadMap([[0,0],[1,0],[1,1],[0,1]],[see(-.8,-.8),see(.8,-.8),see(.8,.8),see(-.8,.8)])),mask=fill((x,y)=>{const p=S.apply(back,x,y);return p&&p[0]>0&&p[0]<1&&p[1]>0&&p[1]<1;});
  const lay=S.layOn(n,{width:W,height:H,focal:f},{point:see(.1,.1)},mask,W),middle=see(0,0);
  assert(Math.hypot(lay.at[0]-middle[0],lay.at[1]-middle[1])<4,'the design sits in the middle of the board');
  assert(Math.abs(S.dot(lay.right,lay.down))<1e-6&&Math.abs(S.dot(lay.right,n))<1e-6&&Math.abs(S.dot(lay.down,n))<1e-6,'square, and flat on the board');
  assert(Math.abs(Math.abs(lay.down[1])-1)<.03,'and true to its edges');
  const depth=3*(1/((lay.at[0]-W/2)/f*Math.tan(t)+1));assert(Math.abs(lay.size*depth-.82*1.6)<.08,`about four fifths of its width: ${lay.size*depth}`);
}

function light(){
  // A grey room under a warm lamp, brighter on the left. White paper would look warm there, and brighter on the left.
  const scene=(warm,shade)=>{const d=new Uint8ClampedArray(W*H*4);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const g=(box[y*W+x]?.45:.12+.25*((x*7+y*13)%17)/17)*shade(x);for(let c=0;c<3;c++)d[(y*W+x)*4+c]=255*Math.min(1,g*warm[c])**(1/2.2);d[(y*W+x)*4+3]=255;}return Light.measure(d,W,H,box,W,H);};
  const plain=scene([1,1,1],()=>1),lamp=scene([1.35,1,.6],x=>1.5-x/W);
  assert(Math.abs(plain.white[0]/plain.white[2]-1)<.05,'grey light leaves white white');assert(lamp.white[0]>1.4*lamp.white[2],'a warm lamp makes it warm');
  assert(Math.max(...plain.sheet.map(Math.abs))<.05,'even light has no slope');assert(lamp.sheet[0]<-.05,'the design gets darker on the far side of the lamp');
}

function relief(){
  // Folds in one colour show through the design, the object's own print does not.
  const read=(ink)=>{const d=new Uint8ClampedArray(W*H*4);for(let y=0;y<H;y++)for(let x=0;x<W;x++)for(let c=0;c<3;c++)d[(y*W+x)*4+c]=ink(x,y)[c];return Light.measure(d,W,H,box,W,H).relief;};
  const folds=read(x=>{const g=120*(1+.12*Math.sin(x/9));return [g,g*.9,g*.8];}),print=read((x,y)=>(x>>3)+(y>>3)&1?[230,220,60]:[20,40,120]);
  assert(folds>.8,`folds show: ${folds}`);assert.equal(print,0,'print does not');
}

function cover(){
  // The outline of a printed box often misses a piece of its picture. The design must not get a hole there.
  const {whole}=require(path.join(web,'phone-overlay.js')),bitten=box.slice();for(let y=310;y<360;y++)for(let x=160;x<185;x++)bitten[y*W+x]=0;
  const full=whole(bitten,W,H),count=m=>m.reduce((n,v)=>n+(v>0),0);assert(Math.abs(count(full)-count(box))<.01*count(box),'a bite out of a box is filled, and nothing outside it');
  assert(whole(bottle,W,H)===bottle,'the space beside the neck of a bottle is not the bottle');
}

/** A square of 2 by 2 points as the drawing gets it. In a picture 2 wide, 1 step in the drawing is 1 step in the picture. */
const drawn=x=>Float32Array.from([[0,0],[.2,0],[0,.2],[.2,.2]].flatMap(([a,b])=>[x+a,b,a/.2,b/.2,0,0,1])),RIDE=[1,0,.01,0,1,0];
const steps=seen=>seen.slice(1).map((v,i)=>v-seen[i]),largest=a=>Math.max(...a.map(Math.abs));

function glide(){
  // The object moves by .01 a picture. In picture 3 a better measurement puts the design .1 to the right.
  const {Settle}=require(path.join(web,'phone-overlay.js')),settle=new Settle(),seen=[],N=240;
  for(let i=0;i<N;i++)seen.push(settle.ease(drawn(.01*i+(i>2?.1:0)),i>2?'b':'a',null,RIDE,[2,2])[0]);
  const s=steps(seen);assert(largest(s.slice(0,2).map(v=>v-.01))<1e-6,'the movement of the object shows at once');
  assert(largest(s.map(v=>v-.01))<.003,'the correction is spread too thin to be seen');
  assert(largest(steps(s))<.0015,'and starts and ends gently');
  assert(Math.abs(seen.at(-1)-.01*(N-1)-.1)<.005,'and it arrives');
}

function glued(){
  // The measured place trembles, while the print of the object says how it really moved.
  const {Settle}=require(path.join(web,'phone-overlay.js'));let seed=5;const noise=()=>((seed=seed*16807%2147483647)/2147483647-.5)*.02;
  for(const held of [false,true]){
    const settle=new Settle(),off=[];for(let i=0;i<150;i++)off.push(settle.ease(drawn(.01*i+noise()),'a',null,RIDE,[2,2],held)[0]-.01*i);
    assert(largest(steps(off))<.0045,`the design does not tremble along with its measurements: ${largest(steps(off)).toFixed(4)}`);assert(largest(off)<.02,'and does not wander off');
  }
  // The print is always read a little short, as on a shiny side. The look of the object still holds the design in place.
  const settle=new Settle();let x=0;for(let i=0;i<150;i++)x=settle.ease(drawn(.01*i),'a',null,[1,0,.0085,0,1,0],[2,2],true)[0]-.01*i;assert(Math.abs(x)<.004,`no lag builds up: ${x.toFixed(4)}`);
  // Far off for a second, then right again: the drawing hardly follows.
  // A jerk: for one picture only the surroundings say how things moved, and wrongly, while the object's own look has found its place.
  const jerk=new Settle();let left=0;for(let i=0;i<40;i++){const x=jerk.ease(drawn(.01*i),i<20?'a':'b',null,i===20?[1,0,.3,0,1,0]:RIDE,[2,2],true,i===20)[0]-.01*i;if(i>=20)left=Math.max(left,Math.abs(x));}assert(left<.09,`a jerk does not throw it off: ${left.toFixed(3)}`);
  const calm=new Settle(),far=[];for(let i=0;i<100;i++)far.push(calm.ease(drawn(.01*i+(i>20&&i<50?.4:0)),'a',null,RIDE,[2,2])[0]-.01*i);assert(largest(far)<.09,`a place that is wrong for a second does not take the design along: ${largest(far).toFixed(3)}`);
}

function dragged(){
  const {Settle}=require(path.join(web,'phone-overlay.js')),settle=new Settle();settle.ease(drawn(0),'a',null,RIDE,[2,2]);settle.ease(drawn(.05),'a',null,RIDE,[2,2]);
  const before=settle.last[0],after=settle.put(drawn(.35))[0];assert(Math.abs(after-before-.3)<1e-6,'a finger moves the design at once');
}

async function main(){
  if(!fs.existsSync(file)){console.log('NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  outlines(cv);grains();flat();light();relief();cover();glide();glued();dragged();console.log('Look of the design: outlines, place, light, folds, cover, corrections and a steady drawing passed.');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
