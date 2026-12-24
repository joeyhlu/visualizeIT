/* Reads the light of the scene from the tapped picture, so that a design looks printed on the object and not
 * pasted over it: how bright a white print would be there, the colour of the light, how the light falls off
 * across the object, and the darkest and richest colours around. phone-overlay.js draws with it.
 * The same idea as bench/shading.py, from one picture and quick enough for a phone.
 * All arithmetic is on linear values, not on stored pixel values. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.PhoneLight=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const LUMA=[.2126,.7152,.0722],SIDE=200;
  const LINEAR=Float32Array.from({length:256},(_,i)=>(i/255)**2.2);
  const luma=(r,g,b)=>LUMA[0]*r+LUMA[1]*g+LUMA[2]*b,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
  const share=(list,p)=>{const s=Float64Array.from(list).sort();return s.length?s[Math.min(s.length-1,Math.floor(p*s.length))]:0;};
  /** How colourful a linear colour is, from 0 for grey to 1. */
  const richness=(r,g,b)=>{const top=Math.max(r,g,b);return (top-Math.min(r,g,b))/Math.max(top,.02)*Math.min(top/.1,1);};
  const PLAIN=Object.freeze({white:[1,1,1],black:[0,0,0],rich:1,relief:0,sheet:[0,0,0,0,0],middle:0,centre:[.5,.5],half:[1,1]});

  /** `data` is RGBA, `mask` covers the same picture at mw by mh and is above 0 on the object. */
  function measure(data,width,height,mask,mw,mh){
    const n=width*height,on=new Uint8Array(n),lin=new Float32Array(n*3),level=new Float32Array(n);let x0=width,y0=height,x1=-1,y1=-1;
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
      const i=y*width+x;for(let c=0;c<3;c++)lin[i*3+c]=LINEAR[data[i*4+c]];level[i]=luma(lin[i*3],lin[i*3+1],lin[i*3+2]);
      if(mask[Math.min(mh-1,Math.floor((y+.5)*mh/height))*mw+Math.min(mw-1,Math.floor((x+.5)*mw/width))]>0){on[i]=1;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
    }
    if(x1-x0<6||y1-y0<6)return PLAIN;
    // The object says most about its light, then what is around it, then the rest of the scene.
    const px=.5*(x1-x0),py=.5*(y1-y0),group=[[],[],[]];
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){const i=y*width+x;if(on[i])group[0].push(i);if(x>=x0-px&&x<=x1+px&&y>=y0-py&&y<=y1+py)group[1].push(i);group[2].push(i);}
    const near=group[1],bright=Math.sqrt(share(near.map(i=>level[i]),.95)*share(near.map(i=>Math.max(lin[i*3],lin[i*3+1],lin[i*3+2])),.95)),top=clamp(bright,.3,.95);
    let tint=colour(lin,level,group);
    // Coloured things nearby throw some of their own colour back.
    const mean=[0,1,2].map(c=>near.reduce((s,i)=>s+lin[i*3+c],0)/near.length+group[2].reduce((s,i)=>s+lin[i*3+c],0)/n),m=Math.max(1e-6,luma(...mean));
    tint=tint.map((v,c)=>clamp(v*clamp(mean[c]/m/v,.3,3)**.1,.45,1.8));const t=luma(...tint);tint=tint.map(v=>v/t);
    const most=Array.from({length:n},(_,i)=>Math.max(lin[i*3],lin[i*3+1],lin[i*3+2])),low=share(most,.01),dark=[0,0,0];let count=0;for(let i=0;i<n;i++)if(most[i]<=low){count++;for(let c=0;c<3;c++)dark[c]+=lin[i*3+c];}
    const white=tint.map(v=>top*v),floor=dark.map((v,c)=>v/count/white[c]),grey=luma(...floor),black=floor.map(v=>clamp(.5*v+.5*grey,0,.04));
    const rich=share(near.map(i=>richness(lin[i*3]/tint[0],lin[i*3+1]/tint[1],lin[i*3+2]/tint[2])),.97);
    return {white,black,rich,relief:relief(lin,level,on,width,height),...falloff(level,on,width,height,[x0,y0,x1,y1])};
  }
  /** Colour of the light, at a brightness of 1. White and grey things show it, but a coloured light also colours
   *  them, so bright pixels vote for the colour most of them agree on, among colours that lamps and daylight have. */
  function colour(lin,level,group){
    const B=61,R=1.2,votes=new Float64Array(B*B),pixels=[];let total=0;
    group.forEach((list,g)=>{const w=[.45,.35,.2][g]/Math.max(1,list.length);for(const i of list){
      const r=lin[i*3],q=lin[i*3+1],b=lin[i*3+2];if(Math.max(r,q,b)>.97||Math.min(r,q,b)<.002)continue;
      const u=Math.log(b/q),v=Math.log(r/q),k=w*level[i]**1.5;if(Math.abs(u)>=R||Math.abs(v)>=R)continue;pixels.push([u,v,k]);votes[Math.floor((u+R)/(2*R)*B)*B+Math.floor((v+R)/(2*R)*B)]+=k;total+=k;}});
    if(pixels.length<50||!(total>0))return [1,1,1];
    const kernel=[];for(let i=-7;i<=7;i++)kernel.push(Math.exp(-.5*(i/2.5)**2));const sum=kernel.reduce((a,b)=>a+b),blur=(from,step)=>{const o=new Float64Array(B*B);for(let i=0;i<B;i++)for(let j=0;j<B;j++){let s=0;for(let k=-7;k<=7;k++){const a=step?i:i+k,b=step?j+k:j;if(a>=0&&b>=0&&a<B&&b<B)s+=from[a*B+b]*kernel[k+7];}o[i*B+j]=s/sum;}return o;};
    const soft=blur(blur(votes,0),1);let best=-1,at=[0,0];
    for(let i=0;i<B;i++)for(let j=0;j<B;j++){const u=-R+(i+.5)*2*R/B,v=-R+(j+.5)*2*R/B,s=(soft[i*B+j]/total+2e-4)*Math.exp(-.5*((((v-u)/Math.SQRT2)/.42)**2+(((v+u)/Math.SQRT2)/.16)**2));if(s>best){best=s;at=[u,v];}}
    let w=0,a=0,b=0;for(const [u,v,k] of pixels){const q=k*Math.exp(-.5*((u-at[0])**2+(v-at[1])**2)/.01);w+=q;a+=q*u;b+=q*v;}
    if(!(w>0))return [1,1,1];const c=[Math.exp(b/w),1,Math.exp(a/w)],l=luma(...c);return c.map(v=>v/l);
  }
  /** How far the object's own small light and dark can be trusted to be folds and shine, from 0 to 1. Strong steps and
   *  changes of colour mean print, which must not show through the design. */
  function relief(lin,level,on,width,height){
    const r=Math.max(3,Math.round(Math.max(width,height)/28)),steps=[],tones=[];
    for(let y=r;y<height-r;y+=2)for(let x=r;x<width-r;x+=2){
      const i=y*width+x;if(!on[i]||!on[i-r]||!on[i+r]||!on[i-r*width]||!on[i+r*width])continue;let s=0,n=0,c=[0,0,0];
      for(let b=-r;b<=r;b+=2)for(let a=-r;a<=r;a+=2){const j=i+b*width+a;if(on[j]){s+=level[j];n++;for(let k=0;k<3;k++)c[k]+=lin[j*3+k];}}
      const own=level[i]+.012,all=s/n+.012;steps.push(Math.abs(Math.log(own/all)));tones.push(Math.hypot(...c.map((v,k)=>lin[i*3+k]/own-v/n/all)));
    }
    if(steps.length<40)return 0;const print=Math.max(share(steps,.85)/.55,share(tones,.85)/.3);return print>1.3?0:clamp(1.5-print,.25,1);
  }
  /** The gentle change of light across the object. Print changes brightness in sharp steps and light does not, so a
   *  curved sheet is fitted to the gentle slopes alone: x, y, x², y², xy, over the object's box. */
  function falloff(level,on,width,height,[x0,y0,x1,y1]){
    const centre=[(x0+x1+1)/2,(y0+y1+1)/2],half=[(x1-x0+1)/2,(y1-y0+1)/2],soft=new Float32Array(level.length),r=2;
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){if(!on[y*width+x])continue;let s=0,n=0;for(let j=-r;j<=r;j++)for(let i=-r;i<=r;i++){const a=x+i,b=y+j;if(a<0||b<0||a>=width||b>=height||!on[b*width+a])continue;const w=Math.exp(-(i*i+j*j)/4);s+=w*level[b*width+a];n+=w;}soft[y*width+x]=Math.log(s/n+.004);}
    const rows=[],inner=(x,y)=>{for(const [i,j] of [[3,0],[-3,0],[0,3],[0,-3]]){const a=x+i,b=y+j;if(a<0||b<0||a>=width||b>=height||!on[b*width+a])return false;}return !!on[y*width+x];};
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++)if(inner(x,y)){const i=y*width+x,u=(x+.5-centre[0])/half[0],v=(y+.5-centre[1])/half[1];rows.push([1,0,2*u,0,v,(soft[i+1]-soft[i-1])/2*half[0],u,v],[0,1,0,2*v,u,(soft[i+width]-soft[i-width])/2*half[1],u,v]);}
    let c=[0,0,0,0,0];if(rows.length<80)return {sheet:c,middle:0,centre:[centre[0]/width,centre[1]/height],half:[half[0]/width,half[1]/height]};
    for(let pass=0;pass<10;pass++){
      const A=Array.from({length:5},(_,i)=>{const a=new Array(6).fill(0);a[i]=.02*rows.length;return a;});
      for(const q of rows){let e=q[5];for(let i=0;i<5;i++)e-=q[i]*c[i];const w=1/(1+(e/.35)**2)**2;for(let i=0;i<5;i++){if(!q[i])continue;for(let j=0;j<5;j++)A[i][j]+=w*q[i]*q[j];A[i][5]+=w*q[i]*q[5];}}
      c=solve(A);
    }
    const at=(u,v)=>c[0]*u+c[1]*v+c[2]*u*u+c[3]*v*v+c[4]*u*v,all=[];for(let i=0;i<rows.length;i+=2)all.push(at(rows[i][6],rows[i][7]));
    return {sheet:c,middle:share(all,.5),centre:[centre[0]/width,centre[1]/height],half:[half[0]/width,half[1]/height]};
  }
  function solve(m){const n=m.length;for(let c=0;c<n;c++){let p=c;for(let r=c+1;r<n;r++)if(Math.abs(m[r][c])>Math.abs(m[p][c]))p=r;[m[c],m[p]]=[m[p],m[c]];for(let r=0;r<n;r++)if(r!==c){const k=m[r][c]/m[c][c];for(let j=c;j<=n;j++)m[r][j]-=k*m[c][j];}}return m.map((r,i)=>r[n]/r[i]);}
  /** How colourful a design is: the richest tenth of what is not see-through. */
  function strength(data){const all=[];for(let i=0;i<data.length;i+=4)if(data[i+3]>200)all.push(richness(LINEAR[data[i]],LINEAR[data[i+1]],LINEAR[data[i+2]]));return share(all,.9);}

  const small=(picture,side)=>{const w=picture.width,h=picture.height,k=Math.min(1,side/Math.max(w,h)),c=document.createElement('canvas');c.width=Math.max(1,Math.round(w*k));c.height=Math.max(1,Math.round(h*k));const x=c.getContext('2d',{willReadFrequently:true});x.drawImage(picture,0,0,c.width,c.height);return x.getImageData(0,0,c.width,c.height);};
  /** Light of a picture in which `mask` (mw by mh) marks the object. */
  function read(picture,mask,mw,mh){const p=small(picture,SIDE);return measure(p.data,p.width,p.height,mask,mw,mh);}
  /** How much of a design's colour to take away so that it is not far richer than the scene. Only part of the way,
   *  so that the design keeps its character. */
  function fade(light,design){const own=strength(small(design,96).data);return clamp(.6*(1-light.rich/Math.max(own,.05)),0,.35);}
  return {PLAIN,measure,read,fade,strength};
});
