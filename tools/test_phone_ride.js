/* The design riding along between the tracker's answers. Run: node tools/test_phone_ride.js */
'use strict';
const assert=require('assert/strict'),{Ride}=require('../bench/web/design-studio/phone-ride.js');
const W=270,H=480,after=(a,b)=>[a[0]*b[0]+a[1]*b[3],a[0]*b[1]+a[1]*b[4],a[0]*b[2]+a[1]*b[5]+a[2],a[3]*b[0]+a[4]*b[3],a[3]*b[1]+a[4]*b[4],a[3]*b[2]+a[4]*b[5]+a[5]];
const go=(M,x,y)=>[M[0]*x+M[1]*y+M[2],M[3]*x+M[4]*y+M[5]],undo=(M,x,y)=>{const d=M[0]*M[4]-M[1]*M[3],u=x-M[2],v=y-M[5];return [(M[4]*u-M[1]*v)/d,(M[0]*v-M[3]*u)/d];};
const waves=seed=>{let s=seed;const r=()=>(s=(s*16807)%2147483647)/2147483647;return Array.from({length:40},()=>{const a=r()*6.28,k=.03+r()*.25;return [Math.cos(a)*k,Math.sin(a)*k,r()*6.28,1.5/(1+6*k)];});};
const paint=(set,x,y)=>{let v=0;for(const [a,b,c,d] of set)v+=d*Math.sin(a*x+b*y+c);return v;},ROOM=waves(7),THING=waves(99),R=70;
/** The room moved by `M`, and the round object in the middle of it by `N`. */
function picture(M,N,gain=1){
  const o=new Uint8Array(W*H);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const q=undo(N,x,y),on=Math.hypot(q[0]-W/2,q[1]-H/2)<R,p=on?q:undo(M,x,y);o[y*W+x]=Math.max(0,Math.min(255,gain*(120+14*paint(on?THING:ROOM,...p))));}return o;
}
/** A design of 10 by 10 squares on the object. */
function design(size=40){const o=[],v=(i,j)=>[(W/2-size+i*size/5+.5)/W*2-1,1-(H/2-size+j*size/5+.5)/H*2,i/10,j/10,0,0,1];for(let j=0;j<10;j++)for(let i=0;i<10;i++)o.push(...v(i,j),...v(i+1,j),...v(i,j+1),...v(i+1,j),...v(i+1,j+1),...v(i,j+1));return new Float32Array(o);}
const px=(m,i)=>[(m[i]+1)/2*W-.5,(1-m[i+1])/2*H-.5];
function far(shown,start,N){let worst=0;for(let i=0;i<start.length;i+=7){const a=px(shown,i),b=go(N,...px(start,i));worst=Math.max(worst,Math.hypot(a[0]-b[0],a[1]-b[1]));}return worst;}
const I=[1,0,0,0,1,0],turn=(a,s,dx,dy)=>{const c=Math.cos(a)*s,n=Math.sin(a)*s,x=W/2,y=H/2;return [c,-n,x-c*x+n*y+dx,n,c,y-n*x-c*y+dy];};

{ // A shaking hand, changing light, and an object that goes a little differently from the room.
  const ride=new Ride(),mesh=design();ride.add(picture(I,I),W,H,0);ride.show(mesh,0);let M=I,N=I,shown;
  for(let i=1;i<=8;i++){const s=i%2?1:-1;M=after(turn(.01*s,1.004,9*s,-6*s),M);N=after(turn(.013*s,1.006,10*s,-5.5*s),N);ride.add(picture(M,N,1+.02*s),W,H,i);shown=ride.show(mesh,0);}
  const off=far(shown,mesh,N);assert.ok(off<1.5,`after 8 shaken pictures the design is ${off.toFixed(2)} px off`);
  const p=go(N,W/2,H/2),q=ride.back(...p,0);assert.ok(Math.hypot(q[0]-W/2,q[1]-H/2)<1.5,'a finger is put back to where the older picture had it');
  assert.equal(ride.show(mesh,-5),null,'an answer for a picture that is not known is not drawn');
}
{ // A correction is made up for over some pictures, and one thing never turns into another.
  const ride=new Ride(),a=design(),b=a.map((v,i)=>i%7===0?v+20/W:v),still=picture(I,I);ride.add(still,W,H,0);ride.show(a,0);ride.add(still,W,H,1);
  let left=far(ride.show(b,1),b,I);assert.ok(left>5&&left<9.5,`first picture after a correction of 10 px: ${left.toFixed(1)} px left`);
  const same=far(ride.show(b,1),b,I);assert.ok(Math.abs(same-left)<.1,'drawing the same picture again changes nothing');
  for(let i=2;i<24;i++){ride.add(still,W,H,i);const now=far(ride.show(b,1),b,I);assert.ok(now<=left+.1);left=now;}assert.ok(left<.6);
  assert.ok(far(ride.show(a,1,'outline'),a,I)<.1,'the outline does not start from where the design was');
}
{ // Right after a tap nothing is drawn yet, and what lies around the finger is followed.
  const ride=new Ride(),mesh=design(30);ride.add(picture(I,I),W,H,0);ride.tap(W/2,H/2);let N=I,M=I;
  for(let i=1;i<=10;i++){M=after(turn(0,1,3,0),M);N=after(turn(0,1,5,1),N);ride.add(picture(M,N),W,H,i);}
  const off=far(ride.show(mesh,0,'tapped'),mesh,N);assert.ok(off<2,`the outline of the tapped object is ${off.toFixed(2)} px off`);
}
{ // A long walk: the object keeps turning and growing while the room goes the other way. Small errors must not add up.
  const ride=new Ride(),mesh=design();ride.add(picture(I,I),W,H,0);ride.show(mesh,0);let M=I,N=I,shown;
  for(let i=1;i<=40;i++){M=after(turn(.002,1.001,-1.3,.6),M);N=after(turn(-.004,1.003,.9,-.5),N);ride.add(picture(M,N),W,H,i);shown=ride.show(mesh,0);}
  const off=far(shown,mesh,N);assert.ok(off<1,`after 40 pictures the design is ${off.toFixed(2)} px off`);
}
{ // Nothing to see under the design: what is around it on the same side says how it goes, not the room.
  const ride=new Ride(),mesh=design(22),ring=[];for(let y=-66;y<=66;y+=5)for(let x=-66;x<=66;x+=5)if(Math.hypot(x,y)<64)ring.push(W/2+x,H/2+y);
  const bare=(M,N)=>{const p=picture(M,N);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const q=undo(N,x,y);if(Math.hypot(q[0]-W/2,q[1]-H/2)<38)p[y*W+x]=200;}return p;};
  const run=side=>{ride.reset();ride.add(bare(I,I),W,H,0);ride.show(mesh,0,'design',side);let M=I,N=I,shown;for(let i=1;i<=12;i++){M=after(turn(0,1,2,0),M);N=after(turn(0,1,3.5,1),N);ride.add(bare(M,N),W,H,i);shown=ride.show(mesh,0,'design',side);}return far(shown,mesh,N);};
  const off=run(new Float32Array(ring)),blind=run(null);assert.ok(off<1&&blind>5,`${off.toFixed(2)} px off with what is around it, ${blind.toFixed(2)} without`);
}
{ // The person drags the design: that shows at once.
  const ride=new Ride(),a=design(),b=a.map((v,i)=>i%7===0?v+20/W:v),still=picture(I,I);ride.add(still,W,H,0);ride.show(a,0);ride.add(still,W,H,1);ride.put();assert.ok(far(ride.show(b,1),b,I)<.1);
}
{ // Nothing to see round the finger and the object growing: once its outline is known, the whole of it is looked for in the newest picture.
  const ride=new Ride(),mesh=design(45),all=[];for(let y=-66;y<=66;y+=5)for(let x=-66;x<=66;x+=5)if(Math.hypot(x,y)<66)all.push(W/2+x,H/2+y);
  const bare=(M,N)=>{const p=picture(M,N);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const q=undo(N,x,y);if(Math.hypot(q[0]-W/2,q[1]-H/2)<48)p[y*W+x]=200;}return p;};
  const run=side=>{ride.reset();ride.add(bare(I,I),W,H,0);ride.tap(W/2,H/2);let M=I,N=I;for(let i=1;i<=15;i++){M=after(turn(0,1,1.5,0),M);N=after(turn(.004,1.006,2.2,.5),N);ride.add(bare(M,N),W,H,i);}return far(ride.show(mesh,0,'tapped',side),mesh,N);};
  const off=run(new Float32Array(all)),blind=run(null);assert.ok(off<1.2&&blind>3,`the outline is ${off.toFixed(2)} px off, ${blind.toFixed(2)} without looking for it`);
}
{ // The camera moved a lot between two pictures right after the tap: the outline is looked for, and not drawn where it does not belong.
  const ride=new Ride(),mesh=design(45),all=[];for(let y=-66;y<=66;y+=5)for(let x=-66;x<=66;x+=5)if(Math.hypot(x,y)<66)all.push(W/2+x,H/2+y);const side=new Float32Array(all);
  let N=turn(.15,1.1,55,-70);ride.add(picture(I,I),W,H,0);ride.tap(W/2,H/2);ride.add(picture(after(N,turn(0,1,8,3)),N),W,H,1);
  const shown=ride.show(mesh,0,'tapped',side);assert.ok(shown,'found again');assert.ok(far(shown,mesh,N)<2,`found again ${far(shown,mesh,N).toFixed(2)} px off`);
  const none=new Uint8Array(W*H);for(let i=0;i<none.length;i++)none[i]=100+(i*7919%97);ride.reset();ride.add(picture(I,I),W,H,0);ride.tap(W/2,H/2);ride.add(none,W,H,1);assert.equal(ride.show(mesh,0,'tapped',side),null,'and nothing is drawn when it is gone');
}
{ // A design whose first place is wrong is seen through, a right one is not.
  const ride=new Ride(),seen=design().map((v,i,m)=>i%7===4?(m[i-4]+1)/2:i%7===5?(1-m[i-4])/2:v),N=turn(.05,1.05,6,4);ride.add(picture(I,I),W,H,0);ride.tap(W/2,H/2);ride.add(picture(N,N,1.1),W,H,1);
  const at=T=>seen.map((v,i,m)=>{if(i%7>1)return v;const j=i-i%7,q=go(T,...px(m,j));return i%7?1-(q[1]+.5)/H*2:(q[0]+.5)/W*2-1;});
  assert.ok(ride.fits(at(N),1));assert.ok(!ride.fits(at(turn(.05,1.05,40,30)),1));
}
{ // Something plain looks the same a little beside. There the whole object, followed from the tap on, tells a wrong first place.
  const ride=new Ride(),mesh=design(45),seen=mesh.map((v,i,m)=>i%7===4?(m[i-4]+1)/2:i%7===5?(1-m[i-4])/2:v),all=[];for(let y=-66;y<=66;y+=5)for(let x=-66;x<=66;x+=5)if(Math.hypot(x,y)<66)all.push(W/2+x,H/2+y);
  const bare=(M,N)=>{const p=picture(M,N);for(let y=0;y<H;y++)for(let x=0;x<W;x++){const q=undo(N,x,y);if(Math.hypot(q[0]-W/2,q[1]-H/2)<48)p[y*W+x]=200;}return p;};
  let N=I;ride.add(bare(I,I),W,H,0);ride.tap(W/2,H/2);
  for(let i=1;i<=12;i++){N=after(turn(.004,1.004,2,.5),N);ride.add(bare(N,N),W,H,i);if(i===3)ride.show(mesh,0,'tapped',new Float32Array(all));}
  const at=T=>seen.map((v,i,m)=>{if(i%7>1)return v;const j=i-i%7,q=go(T,...px(m,j));return i%7?1-(q[1]+.5)/H*2:(q[0]+.5)/W*2-1;});
  assert.ok(ride.fits(at(N),12)&&ride.gone<.05,`right place is ${ride.gone} off`);ride.fits(at(after(turn(0,1,45,0),N)),12);assert.ok(ride.gone>.35,`half a design beside is ${ride.gone} off`);
  ride.fits(at(after(turn(0,1.6,0,0),N)),12);assert.ok(ride.gone>.35,`far too large is ${ride.gone} off`);
}
{ // Clear glass: what is seen in it stands still while the tracker has the glass moving on. The steady slip is learnt.
  const run=learn=>{const ride=new Ride(),still=picture(I,I),base=design();if(!learn)ride.learn=()=>{};let worst=0;
    for(let i=0;i<40;i++){ride.add(still,W,H,i);const j=Math.max(0,i-3)-Math.max(0,i-3)%4,shown=ride.show(run[j]||=base.map((v,k)=>k%7===0?v+2*3*j/W:v),j,'design');if(i>24)worst=Math.max(worst,Math.abs((shown[0]-base[0])*W/2-3*i));}
    return worst;};
  const a=run(true),b=run(false);assert.ok(a<.6*b,`${a.toFixed(1)} px behind, ${b.toFixed(1)} without learning`);
}
console.log('phone ride: OK');
