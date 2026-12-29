// Walks a drawn camera round a plain board in a printed room. The board has no print to follow, so only the
// room can say where it is. The true position is known in every picture.
// Needs the pinned OpenCV.js: python -m tools.phone_runtime --prepare
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const web=path.join(__dirname,'..','bench','web','design-studio'),S=require(path.join(web,'phone-surface.js')),{Ride}=require(path.join(web,'phone-ride.js'));
const file=process.env.PHONE_OPENCV||path.join(__dirname,'..','.cache','phone-camera-runtime','v2','opencv.js');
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
 *  `every`: a slow phone manages only every so many pictures, and takes in the outline in parts between them.
 *  Returns the largest pixel error on the board per frame, null where nothing is shown. */
function play(cv,{Live,Mapper},{f,frames,at,light=()=>v=>v,every=1}){
  let map=null;const jobs=[],due=[],errors=[],old=[];
  const live=new Live(cv,m=>{if(m.type==='begin')map=new Mapper(cv,m);else if(m.type!=='reset')jobs.push(m);});
  let truth=null,first=null,parts=0,ticks=0;if(every>1)live.pace.clock=()=>ticks+=every*1000/60;       // every picture takes long
  const step=i=>{
    while(due.length&&due[0][0]<=i)due.shift()[1]();
    if(i%10===0&&map){while(jobs.length){const j=jobs.shift();({key:()=>map.add(j.key),forget:()=>map.forget(),spot:()=>map.spot(j),tap:()=>map.tapped(j),outline:()=>map.outlined(j)})[j.type]();}const m=map.update();if(m)due.push([i+10,()=>live.use(m)]);}
    const a=live.ask();if(a)due.push([i+8,()=>live.outlined({n:a.n,mask:old[a.n],wide:W})]);due.sort((p,q)=>p[0]-q[0]);
  };
  for(let i=0;i<frames;i++){
    const c=camera(...at(i,f)),{gray,mask}=draw(c,light(i)),frame={gray,width:W,height:H,...every>1&&{timestamp:i*1000/30}};old.push(mask);step(i);if(i!==20&&i%every)continue;
    if(i<20){live.watch(frame);continue;}
    if(i===20){
      live.start(frame);first={mask,width:W,height:H};const [px,py]=spot(c,[0,-.45,0]);first.point={x:px/W,y:py/H};
      truth=[[-25,-25],[0,0],[25,-25],[25,25],[-25,25]].map(([a,b])=>[[px+a,py+b],onBoard(c,px+a,py+b)]);continue;
    }
    if(!first.taken&&i>=20+LATE){first.taken=true;if(every>1)live.taking=live.took(first);else live.setMask(first);}
    const r=live.update(frame);if(live.taking){parts++;if(live.more())assert(parts>4,'the outline is taken in between the pictures');continue;}if(i<20+LATE)continue;
    if(!r.valid){errors.push(null);continue;}
    const found=S.fromSpec(r.surface);errors.push(Math.max(...truth.map(([[x,y],p])=>{const uv=found.lift(x,y,found.start),q=uv&&found.project(uv,r.state),t=spot(c,p);return q?Math.hypot(q[0]-t[0],q[1]-t[1]):99;})));
  }
  live.close();return errors;
}
const share=(e,most)=>e.filter(v=>v!==null&&v<most).length/e.length;

/** The outline of a cup seen from above: rim `rx` by `ry`, foot of half width `base`, with or without a handle. */
function cup({rx=60,ry=24,base=48,tall=120,handle=true}={}){
  const m=new Uint8Array(W*H),x0=180,y0=160;
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const u=x-x0,v=y-y0,k=v/tall,r=rx+(base-rx)*Math.max(0,Math.min(1,k)),q=ry*base/rx,h=Math.hypot((u-rx-6)/26,(v-tall*.45)/36);
    if((u/rx)**2+(v/ry)**2<1||v>=0&&v<=tall&&Math.abs(u)<r||v>tall&&(u/base)**2+((v-tall)/q)**2<1||handle&&u>0&&h<1&&h>.6)m[y*W+x]=1;
  }
  return m;
}
function shapes({rimOf,bottled,handled,roundness,turnedLike,Live,Look,oval,OVAL},cv){
  for(const handle of [false,true]){
    const rim=rimOf(cup({handle}),W,[0,1],W);assert(rim?.sure,'a cup is known by its rim, with a handle and without');
    assert(Math.abs(rim.axis[0])<.06,'the handle does not tip the cup');assert(Math.abs(rim.at[1]-184)<10&&Math.abs(rim.at[0]-180)<8,'the near side of the rim is found');
    assert(Math.abs(rim.deep-.4)<.1,'how far it leans is read from the rim');assert(rim.foot[1]>270,'the design may use the side down to the foot');
  }
  assert(!rimOf(cup({base:26,tall:50,handle:false}),W,[0,1],W)?.sure,'a bowl is not a cup');
  const box=new Uint8Array(W*H);for(let y=140;y<300;y++)box.fill(1,y*W+120,y*W+240);assert(!rimOf(box,W,[0,1],W)?.sure,'a box is not a cup');

  // An outline says where a cup is, the room how far it has turned.
  // A bottle has straight sides, a shoulder and a neck in the middle; a bag beside it is left out.
  const glass=(bag=false,neck=22)=>{const m=new Uint8Array(W*H);for(let y=90;y<380;y++){const r=y<190?neck:y<220?neck+(60-neck)*(y-190)/30:60;m.fill(1,y*W+180-Math.round(r),y*W+180+Math.round(r));}if(bag)for(let y=280;y<340;y++)m.fill(1,y*W+240,y*W+320);return m;};
  assert(bottled(glass(),W,[180,300]),'a bottle is known by its neck');const clean=bottled(glass(true),W,[180,300]);assert(clean&&clean[310*W+180]&&!clean[310*W+300],'and what is behind it is left out');
  assert(!bottled(box,W,[180,220]),'a box is no bottle');assert(!bottled(cup({handle:true}),W,[180,240]),'nor is a mug');
  // A handle that is filled in, as many outlines have it, hides that a mug is round. It is left out, and nothing is cut off a box.
  const mug=cup({handle:false});for(let y=195;y<255;y++)mug.fill(1,y*W+180,y*W+276);const bare=handled(cv,mug,W,[180,240]);
  assert(bare&&bare[240*W+180]&&!bare[225*W+272],'a filled handle is left out');assert(roundness(cv,bare,W,W).rim?.sure,'and the rim shows');
  assert(!handled(cv,box,W,[180,220]),'a box keeps its outline');
  // The outline of a real glass mug, from row 252 down: its handle is filled in and its foot is wider than its body, so no straight cut leaves it whole.
  const jar=new Uint8Array(W*H);'191-207 183-208 178-209 176-211 171-213 167-215 163-217 161-220 159-222 159-224 157-225 156-226 155-228 155-229 154-230 153-230 152-231 152-231 151-232 150-233 149-233 148-233 147-233 147-233 147-234 146-234 146-234 146-234 146-234 145-235 145-235 145-235 144-235 143-235 143-235 142-235 133-235 126-235 123-235 122-235 120-235 115-235 112-235 111-235 111-235 110-235 110-235 110-235 109-235 109-235 109-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-235 108-236 108-236 108-236 108-236 109-236 109-235 109-235 109-235 109-235 109-235 109-235 109-236 109-236 110-236 110-236 110-236 111-236 111-236 111-236 112-236 112-236 112-236 112-236 113-236 113-236 113-236 113-236 114-237 114-237 114-237 115-237 115-237 115-237 116-237 116-237 116-237 117-237 118-238 118-238 119-238 119-238 120-238 121-238 122-238 124-238 125-239 128-136,148-239 148-239 148-239 149-240 149-240 149-240 149-240 149-240 149-240 149-240 150-240 150-239 150-239 151-239 151-239 151-239 152-239 152-239 152-238 153-237 153-236 153-235 154-235 154-234 155-234 155-233 155-232 156-232 156-231 157-230 157-230 158-229 159-228 159-227 160-224 161-222 163-221 167-218 169-216 170-214 173-208 175-205 193-201'.split(' ').forEach((row,y)=>{for(const run of row.split(',')){const [a,b]=run.split('-').map(Number);jar.fill(1,(y+252)*W+a,(y+252)*W+b);}});
  const tidy=handled(cv,jar,W,[188,324]);assert(tidy&&jar[320*W+124]&&!tidy[320*W+124]&&tidy[320*W+200],'the handle of a glass mug goes');assert(roundness(cv,tidy,W,W).sure>.85,'and it is known to be round');
  // Two sides in one outline: the four corners stay those of the front unless a real part of it lies past the edge.
  const cuts=line=>{const t=Object.create(Live.prototype);Object.assign(t,{size:{width:W,height:H},mask:{mask:box,width:W},outline:{quad:[[120,140],[240,140],[240,300],[120,300]]}});t.cut(line);return !t.outline.quad;};
  assert(!cuts([1,0,-128]),'a strip along the border changes nothing');assert(cuts([1,0,-160]),'a second side does');
  const spin=a=>[Math.cos(a),0,Math.sin(a),0,1,0,-Math.sin(a),0,Math.cos(a),0,0,5],seen=turnedLike(spin(0),spin(.7));seen.forEach((v,i)=>assert(Math.abs(v-spin(.7)[i])<1e-9));

  // A chair: its whole outline is nearly a rectangle, but the design was put near the top and stays there.
  const size={width:W,height:H,focal:380},n=unit([.5,.2,.84]),spot=[180,170],lay=stay=>S.layOn(n,size,{point:spot,box:[120,140,240,300],stay},box,W);
  assert(Math.hypot(lay(false).at[0]-spot[0],lay(false).at[1]-spot[1])<30,'a design stays near the tap');
  const centre=S.layOn(n,size,{point:[185,215],box:[120,140,240,300]},box,W);assert(Math.hypot(centre.at[0]-180,centre.at[1]-220)<12,'a tap near the middle puts it in the middle');
  assert(Math.hypot(lay(true).at[0]-spot[0],lay(true).at[1]-spot[1])<16&&lay(true).size>0,'a design on show does not wander to the middle');

  // A newly measured shape that would throw the design off the marks it is held by is not believed.
  const held=Object.create(Live.prototype),I=[1,0,0,0,1,0,0,0,1],flat={kind:'flat',data:{n:[0,0,1],d:5},corners:[[120,140],[240,140],[240,300],[120,300]],camera:[...I,0,0,0]};
  Object.assign(held,{size:{width:W,height:H},first:{area:120*160},outline:{point:[180,220]},grip:{info:{n:30}},out:{valid:true,grip:true,surface:{kind:'plane',width:W,height:H},state:I}});
  const denied=(x,n=30)=>{held.follower={camera:[...I,x,0,0]};held.grip.info.n=n;return held.denies({f:400,shape:flat});};        // it would move the design by 80 x
  assert(!denied(.2),'a small correction is taken');assert(denied(1.5),'a shape that puts the design elsewhere is refused');assert(!denied(1.5,4),'without marks nothing speaks against it');
  // Without marks of its own a place can hop: a correction to glide over. Something behind it that moves differently, but evenly, is none.
  const loose=Object.create(Live.prototype);Object.assign(loose,{size:{width:360,height:480},outline:{point:[180,240]},corrected:0,passed:()=>[1,0,2,0,1,0]});
  const step=x=>{const out={valid:true,surface:{kind:'plane',width:360,height:480},state:[1,0,x,0,1,0,0,0,1]},was=loose.corrected;loose.leap(out,null);return loose.corrected>was&&!!out.flow;};
  assert(!step(0)&&!step(2)&&!step(4),'going along with the picture is no correction');assert(step(30),'a hop is');step(32);
  assert.deepEqual([39,46,53,60].map(step).slice(1),[false,false,false],'an even difference is not');
  // A screen above a keyboard: the tapped side is measured on its own, and only when two flat sides explain the object.
  const see=Object.create(Look.prototype);Object.assign(see,{c0:[...I.slice(0,9),0,0,0],f:400,w:360,h:480,x0:180,y0:200,half:100});
  const marks=[];for(let i=0;i<10;i++)for(let j=0;j<10;j++){const u=(i-4.5)*.05,v=(j-4.5)*.05,z=v<0?2:2/(1+2*v);marks.push([[180+400*u,240+400*v],[u*z,v*z,z]]);}
  const edge=see.edge(marks,.01);assert(edge,'the edge is found');assert(edge.on(180,200)&&!edge.on(180,280),'and which side was tapped');assert(Math.hypot(edge.p[0]-.5,edge.p[1],edge.p[2])<.01,`the tapped side faces the camera: ${edge.p}`);
  assert(!see.edge(marks.map(([p,[x,y,z]])=>[p,[x,y,2]]),.01),'one flat side has no edge');
  // The tapped spot lies within every newer outline. A place that does not gives way to that outline.
  const check=Object.create(Live.prototype),wide=36,mask=new Uint8Array(36*48);for(let i=10;i<30;i++)for(let j=10;j<20;j++)mask[i*wide+j]=1;
  Object.assign(check,{size:{width:360,height:480},outline:{point:[150,200]},home:0,anchor:{n:5},follower:{n:9,live:[]},first:{area:300*200},keyed:null,outside:0,print:{},body:null,held:()=>[1,0,20,0,1,0]});
  assert(check.away([150,200],mask,wide)<15,'inside an outline');assert(Math.abs(check.away([260,200],mask,wide)-80)<=20,'and beside it');
  const far={valid:true,by:'guess',surface:{kind:'plane',width:360,height:480},state:[1,0,150,0,1,0,0,0,1]};
  assert.equal(check.checked(far),far,'a place that no outline speaks against stays');check.outside=2;const put=check.checked(far);assert.equal(put.by,'nearby');assert(Math.abs(check.at(put,[150,200])[0]-170)<1,'else the outline says where it is');
  assert.deepEqual(check.nearest([260,200],mask,wide).map(v=>Math.round(v/20)*20),[180,200],'the place of the outline nearest to a spot');
  // A round thing that the camera has gone round: a spot that leaves the outline is on the far side, not elsewhere on the near one.
  check.gone=()=>1;assert.equal(check.checked(far).reason,'turned-away','behind the object nothing is drawn');
  // Tapped partly outside the picture, an object still has its spot within every later outline. One of a neighbour, lighter
  // and elsewhere, is not taken for it.
  const part=(was,like)=>{const l=Object.create(Live.prototype);Object.assign(l,{size:{width:360,height:480},outline:{point:[150,200]},home:0,anchor:{n:0,m:[1,0,0,0,1,0]},follower:{n:9,keys:[]},body:null,maybe:null,first:was,carry:()=>[1,0,150,0,1,0],alike:()=>like,send(){},asking:true});l.outlined({n:5,mask,wide});return l;};
  const whole={x:150,y:200,area:200*100,cut:false},cut=part({...whole,cut:true},true);assert.equal(cut.anchor.n,5,'an outline counts although the tapped one was cut off');
  assert(cut.away([150+cut.anchor.m[2],200+cut.anchor.m[5]],mask,wide)<30,'and the spot is moved into it');
  // A design hangs in the air when two outlines in a row have the object elsewhere, and is back once one has it within.
  const hung=l=>{l.asking=true;l.outlined({n:5,mask,wide});return l.aloof;},lone=part(whole,true);Object.assign(lone,{ended:new Map([[5,[330,200]]]),aloof:0});hung(lone);assert.equal(hung(lone),2,'a design beside the object is noticed');
  lone.ended.set(5,lone.nearest([150,200],mask,wide));assert.equal(hung(lone),0,'and shown again when it is on it');lone.ended.set(5,[330,200]);lone.alike=()=>false;assert.equal(hung(lone),0,'the outline of something else does not count');
  assert.equal(part(whole,true).anchor.n,5,'the same object, moved');assert.equal(part(whole,false).anchor.n,0,'another one beside it');
  // A measured flat side stands in for a guess, but only when it fits its print and lies within the newest outline.
  const side=(flat,x)=>{const l=Object.create(Live.prototype);Object.assign(l,{size:{width:360,height:480},outline:{point:[180,240]},anchor:{n:5,seen:{mask:mask.map((v,i)=>+(Math.abs(i%wide-18)<5&&Math.abs((i/wide|0)-24)<8)),wide,span:15}},follower:{keys:[{n:5,camera:[...I,x,0,0]}]},map:{f:400,shape:{kind:'flat',camera:[...I,0,0,0],data:{n:[0,0,1],d:2},corners:[[120,160],[240,160],[240,320],[120,320]],notes:{flat,inside:40,round:null}}}});return l.fitting();};
  assert(side(.9,0),'a side that fits is used');assert(!side(.5,0),'a poor fit is not');assert(!side(.9,1),'nor one that lies beside the newest outline');
  console.log('Cups, bowls and places on the object passed.');
}

if(process.env.SEED)seed=Number(process.env.SEED);
/** A mug whose handle shows from every side it is seen from: its width is that of the body, not of body and handle. */
/** The seat of a stool is a flat disc, whatever way it is seen; a cup with its round rim and foot is not. */
function discs({oval,OVAL}){
  const seat=(rx,ry,lean)=>{const m=new Uint8Array(W*H),c=Math.cos(lean),s=Math.sin(lean);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const u=(x-W/2)*c+(y-H/2)*s,v=(y-H/2)*c-(x-W/2)*s;if((u/rx)**2+(v/ry)**2<1)m[y*W+x]=255;}return m;};
  for(const [rx,ry,lean] of [[90,70,0],[100,35,.2],[60,50,-.6]])assert(oval(seat(rx,ry,lean),W)>OVAL,`a round seat of ${rx} by ${ry} is a disc`);
  for(const q of [{handle:false},{handle:false,base:60},{handle:false,tall:60},{handle:true}])assert(oval(cup(q),W)<OVAL,'a cup is no disc');
}

/** When the tracker had to leave out pictures, those still tell how far it has to look for its corners. */
function told(cv,{Follower}){
  const at=k=>camera(-.3+.01*k,.8*H,.16*k),ride=new Ride(),kept=[];for(let k=0;k<=8;k++)ride.add(draw(at(k)).gray,W,H,k);
  for(const went of [null,ride.went(0)]){const f=new Follower(cv,{width:W,height:H});f.next(draw(at(0)).gray);const n=f.live.length;f.next(draw(at(8)).gray,false,8,went);kept.push(f.live.filter(l=>l.was).length/n);f.close();}
  console.log('Corners kept over 8 pictures left out: not told',kept[0].toFixed(2),'told',kept[1].toFixed(2));assert(kept[1]>.4&&kept[1]>1.5*kept[0],'corners are found again after pictures that were left out');
}

/** A clear glass shows the table behind it. The place of its foot on the table tells how far away it really is. */
function glass({Live}){
  const f=400,mask=new Uint8Array(W*H);for(let y=100;y<300;y++)for(let x=W/2-40;x<W/2+40;x++)mask[y*W+x]=255;
  // The camera looks down at a table .8 below it; `up` points from the table to the camera, seen from the camera.
  const up=[0,-Math.cos(.5),-Math.sin(.5)],drum={start:[1,0,0,0,1,0,0,0,1,0,0,2],lift:(x,y)=>[x,y],point:()=>[0,0,0]};
  const me={upward(){this.above={d:-.8};return up;},mask:{mask,width:W},size:{width:W,height:H},map:{f},outline:{point:[W/2,200]},body:{axis:[0,1],left:[W/2-40,200],right:[W/2+40,200],low:[W/2,299]}};
  const y=(299-H/2)/f,true_=.8/(Math.cos(.5)*y+Math.sin(.5)),got=Live.prototype.footed.call(me,null,drum);assert(Math.abs(got*2/true_-1)<.02,`the foot stands on the table: ${got*2} for ${true_}`);
  me.upward=()=>null;assert.equal(Live.prototype.footed.call(me,null,drum),null,'without a table nothing is said');
}

function handled(){
  const {roundShape}=require(path.join(web,'phone-scene.js')),R=.3,TALL=.7,f=470,size={width:W,height:H,f},views=[],sides=[];
  for(const turn of [0,.12,.25,.38,.5]){
    const c=camera(-turn,f),mask=new Uint8Array(W*H);
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){
      const d=ray(c,x,y),[a,b,g]=c.e,A=d[0]**2+d[2]**2,B=a*d[0]+g*d[2],D=B*B-A*(a*a+g*g-R*R);let hit=false;if(D>0){const t=(-B-Math.sqrt(D))/A,h=b+t*d[1];hit=h>-TALL&&h<0;}
      // The handle is a flat board that sticks out to the right.
      const t=-g/d[2],u=a+t*d[0],h=b+t*d[1];if(!hit)hit=u>0&&u<R+.22&&h>-TALL+.03&&h<-.03;if(hit)mask[y*W+x]=255;
    }
    views.push({camera:[...c.x,...c.y,...c.z,...[c.x,c.y,c.z].map(q=>-dot(q,c.e))],mask,wide:W});
  }
  const c=camera(0,f),far=Math.hypot(c.e[0],c.e[2]),y=-TALL/2;for(const k of [-1,1])sides.push(spot(c,[k*R*Math.sqrt(1-(R/far)**2),y,-R*R/far]));
  const at=[(sides[0][0]+sides[1][0])/2,sides[0][1]],s=roundShape(size,views,{point:at,left:sides[0],right:sides[1],axis:[0,1]},[.8,1,1.2].map(k=>k*far),null,true);
  assert(s&&Math.abs(s.r/R-1)<.12,`a mug is as wide as its body: ${(s?.r/R).toFixed(2)}`);
}

async function main(){
  if(!fs.existsSync(file)){console.log('NOT tested: run python -m tools.phone_runtime --prepare');process.exitCode=1;return;}
  handled();const cv=require(file);if(!cv.Mat)await new Promise(done=>{cv.onRuntimeInitialized=done;});
  const L=require(path.join(web,'phone-live.js')),walk=(i,f)=>[-.45+.0085*i,f];
  const say=(name,e)=>console.log(name,`within 12 px ${(100*share(e,12)).toFixed(0)}%, hidden ${e.filter(v=>v===null).length} of ${e.length}, at the end ${e.at(-1)?.toFixed(1)} px`);

  shapes(L,cv);discs(L);glass(L);told(cv,L);

  const usual=play(cv,L,{f:.8*H,frames:110,at:walk});say('A usual lens:',usual);
  assert(share(usual,12)>.85,'a plain board keeps its design while the camera walks round it');assert(usual.at(-1)<8);

  const long=play(cv,L,{f:1.3*H,frames:110,at:walk});say('A long lens:',long);
  assert(share(long,12)>.8,'a phone with another lens works too');assert(long.at(-1)<12);

  // Phones change the exposure all the time, often in one step. On faint print, like plain cloth,
  // that changes the picture more than the print does.
  const flicker=play(cv,L,{f:.8*H,frames:110,at:walk,light:i=>{const down=i>=60&&i<85;return v=>.2*v+(down?70:130);}});say('Exposure steps:',flicker);
  assert(share(flicker,12)>.85,'a change of exposure does not lose the design');

  // A slow phone: a third of the pictures, and the long jobs wait their turn.
  const slow=play(cv,L,{f:.8*H,frames:140,at:walk,every:3});say('Every third picture:',slow);
  assert(slow.length>14&&share(slow,12)>.8,'a slow phone holds the design as well');assert(slow.at(-1)<8);
  // The same in a shaking hand: up to 85 pixels from one picture to the next, too far to follow a corner without a hint.
  const shaken=play(cv,L,{f:.8*H,frames:140,at:(i,f)=>[...walk(i,f),.45*Math.sin(i/3.2)],every:4});say('Every fourth picture, shaken:',shaken);
  assert(shaken.length>7&&share(shaken,14)>.8,'a slow phone holds it in a shaking hand');

  // Look away from the board and back.
  const away=play(cv,L,{f:.8*H,frames:130,at:(i,f)=>{const s=i<75?0:i<90?(i-75)/15:i<100?1:i<115?(115-i)/15:0;return [-.45+.0085*Math.min(i,75),f,2.6*s];}});say('Looking away:',away);
  assert(away.slice(-10).every(v=>v!==null&&v<12),'the design is back where it was after looking away');
  console.log('Live room tests passed.');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
