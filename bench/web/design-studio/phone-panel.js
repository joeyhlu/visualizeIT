/* Follows a panel by its four edges: the screen of a laptop, a framed picture, a sign.
 *
 * What is seen in a screen does not belong to it. Switched off it shows the room behind the person, switched on it shows
 * pictures that change. Everything that phone-grip.js would hold on to there goes its own way. The edges of the screen
 * stay, so they alone say where it is. */
(function(root,factory){
  const node=typeof module==='object'&&module.exports,api=factory(node?require('./phone-surface.js'):root.PhoneSurface);
  if(node)module.exports=api;else root.PhonePanel=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(Surface){
  'use strict';
  const FAINT=11;                  // slope from which on something is an edge
  const THIN=.26;                  // seen from almost beside it, no panel can be followed
  const PAST=.5;                   // how far past a corner that is looked at, in lengths of the side
  const LINES=64;                  // straight lines looked at for the sides
  const ROUND=.05;                 // how far within a corner the object has to begin, in sizes of it
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1],gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);

  /** How far from square the corners are of what is seen as this, for a common lens: 0 for a rectangle. */
  function askew(q,width,height){
    const f=Surface.FOCAL*Math.max(width,height),H=Surface.quadMap([[0,0],[1,0],[1,1],[0,1]],q);if(!H)return 1;
    const [a,b]=[0,1].map(k=>[(H[k]-width/2*H[k+6])/f,(H[k+3]-height/2*H[k+6])/f,H[k+6]]);return Math.abs(a[0]*b[0]+a[1]*b[1]+a[2]*b[2])/Math.hypot(...a)/Math.hypot(...b);
  }

  /** The clearest rectangles around the tapped spot, best first: four corners each, clockwise from the upper left.
     *  `gray` is the tapped picture as a matrix, `mask` the outline of the object, `wide` across. */
  function find(cv,gray,mask,wide,tap,most=1){
    const W=gray.cols,H=gray.rows,k=wide/W,tall=mask.length/wide,soft=new cv.Mat(),gx=new cv.Mat(),gy=new cv.Mat(),edge=new cv.Mat(),found=new cv.Mat();
    const at=(x,y)=>{const i=Math.round(y*k),j=Math.round(x*k);return i>=0&&j>=0&&i<tall&&j<wide&&mask[i*wide+j]>0;},inside=(x,y,r=0)=>at(x,y)||r>0&&(at(x+r,y)||at(x-r,y)||at(x,y+r)||at(x,y-r));
    let area=0;for(let i=0;i<mask.length;i+=4)if(mask[i])area++;area*=4/k/k;const size=Math.sqrt(area);
    cv.GaussianBlur(gray,soft,new cv.Size(3,3),0);cv.Sobel(soft,gx,cv.CV_16S,1,0);cv.Sobel(soft,gy,cv.CV_16S,0,1);cv.Canny1(gx,gy,edge,8,26,true);
    const E=edge.data;for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(E[y*W+x]&&!inside(x,y,5))E[y*W+x]=0;
    cv.HoughLinesP(edge,found,1,Math.PI/180,Math.round(.08*size),.14*size,.05*size);
    let lines=[];for(let i=0;i<found.rows;i++){
      const [a,b,c,d]=found.data32S.subarray(4*i,4*i+4),l=Math.hypot(c-a,d-b),u=[(c-a)/l,(d-b)/l],n=[-u[1],u[0]];lines.push({u,n,c:dot(n,[a,b]),l,p:[(a+c)/2,(b+d)/2]});
    }
    const GX=gx.data16S,GY=gy.data16S;
    /** How much of the way from a to b is an edge along that way: 0 to 1, and how strong it is. */
    const borne=(a,b)=>{
      const l=gap(a,b),m=Math.max(8,Math.min(60,Math.round(l/3))),n=[-(b[1]-a[1])/l,(b[0]-a[0])/l];let on=0,seen=0;
      for(let i=0;i<m;i++){const t=(i+.5)/m,x=a[0]+t*(b[0]-a[0]),y=a[1]+t*(b[1]-a[1]);if(x<2||y<2||x>W-3||y>H-3)continue;seen++;let best=0;
        for(let q=-1;q<=1;q++){const j=Math.round(y+q*n[1])*W+Math.round(x+q*n[0]),u=GX[j],v=GY[j],g=Math.abs(u*n[0]+v*n[1]);if(g>best&&g*g>.7225*(u*u+v*v))best=g;}
        if(best>FAINT)on+=Math.min(1,best/(2*FAINT));}
      return seen>.5*m?on/seen:0;
    };
    // The same edge comes in pieces and more than once.
    lines.sort((a,b)=>b.l-a.l);const kept=[];
    for(const q of lines){if(kept.some(o=>Math.abs(dot(o.u,q.u))>.9985&&Math.abs(dot(o.n,q.p)-o.c)<2))continue;kept.push(q);if(kept.length>=LINES)break;}
    lines=kept.map(q=>{const s=dot(q.n,tap)-q.c;return s<0?{...q,n:q.n.map(v=>-v),c:-q.c,d:-s}:{...q,d:s};}).filter(q=>q.d>.05*size);
    const cross=(a,b)=>{const D=a.n[0]*b.n[1]-a.n[1]*b.n[0];return Math.abs(D)<.35?null:[(a.c*b.n[1]-b.c*a.n[1])/D,(a.n[0]*b.c-b.n[0]*a.c)/D];};
    // Two sides that face each other have the tap between them.
    const pairs=[];for(let i=0;i<lines.length;i++)for(let j=i+1;j<lines.length;j++){const c=dot(lines[i].n,lines[j].n);if(c<-.8)pairs.push([lines[i],lines[j]]);}
    const good=[],seen=new Map(),side=(a,b)=>{const key=((Math.round(a[0])+1e3)*4e3+Math.round(a[1])+1e3)*16e6+(Math.round(b[0])+1e3)*4e3+Math.round(b[1])+1e3;if(!seen.has(key))seen.set(key,borne(a,b));return seen.get(key);};
    for(let i=0;i<pairs.length;i++)for(let j=i+1;j<pairs.length;j++){
      const [a,c]=pairs[i],[b,d]=pairs[j];if(Math.abs(dot(a.n,b.n))>.8)continue;const q=[cross(a,b),cross(b,c),cross(c,d),cross(d,a)];if(!q.every(Boolean))continue;
      if(!q.every(([x,y])=>x>-.1*W&&y>-.1*H&&x<1.1*W&&y<1.1*H))continue;
      const A=Math.abs((q[2][0]-q[0][0])*(q[3][1]-q[1][1])-(q[2][1]-q[0][1])*(q[3][0]-q[1][0]))/2;if(A<.12*area||A>1.1*area)continue;
      // The corners of a lid are rounded, and those of its outline all the more.
      const mid=[0,1].map(i=>(q[0][i]+q[1][i]+q[2][i]+q[3][i])/4);if(!q.every(([x,y])=>{const l=gap([x,y],mid),r=Math.min(1,ROUND*size/l);return x<0||y<0||x>=W||y>=H||inside(x+r*(mid[0]-x),y+r*(mid[1]-y),5);}))continue;
      const s=[];for(let i=0;i<4&&!(s[i-1]<.5);i++)s.push(side(q[i],q[(i+1)%4]));if(s.length<4)continue;const least=Math.min(...s),mean=(s[0]+s[1]+s[2]+s[3])/4;if(least<.5||mean<.72)continue;
      if(A<THIN*Math.max(...q.map((p,i)=>gap(p,q[(i+1)%4])))**2)continue;let on=0,of=0;
      // The object reaches up to its own edges. Up to a line on the table behind it, it does not.
      q.forEach((p,i)=>{const e=q[(i+1)%4];for(let t=.1;t<.95;t+=.1){const x=p[0]+t*(e[0]-p[0]),y=p[1]+t*(e[1]-p[1]),l=gap([x,y],mid),u=x+4*(mid[0]-x)/l,v=y+4*(mid[1]-y)/l;if(u<0||v<0||u>=W||v>=H)continue;of++;if(inside(u,v))on++;}});
      // An edge that goes on past both of its corners belongs to what is behind the object, and will not go with it.
      const past=Math.max(...q.map((p,i)=>{const e=q[(i+1)%4],on=(a,b)=>{const c=[a[0]+PAST*(a[0]-b[0]),a[1]+PAST*(a[1]-b[1])],d=[a[0]+.05*(a[0]-b[0]),a[1]+.05*(a[1]-b[1])];return borne(d,c);};return Math.min(on(p,e),on(e,p));}));
      const cos=askew(q,W,H),score=.4*(of?on/of-1:0)+mean+.5*least+.03*Math.log(A/area)-Math.max(0,cos-.1)-8*Math.max(0,past-.9);good.push({score,past,q,s,cos,share:A/area});
    }
    for(const m of [soft,gx,gy,edge,found])m.delete();
    good.sort((a,b)=>b.score-a.score);const out=[];
    for(const best of good){
      // Clockwise from the upper left.
      let q=best.q;const turn=(q[1][0]-q[0][0])*(q[2][1]-q[1][1])-(q[1][1]-q[0][1])*(q[2][0]-q[1][0]);if(turn<0)q=q.slice().reverse();
      let from=0;for(let i=1;i<4;i++)if(q[i][0]+q[i][1]<q[from][0]+q[from][1])from=i;q=[0,1,2,3].map(i=>q[(from+i)%4]);
      if(out.some(o=>o.quad.every((p,i)=>gap(p,q[i])<.07*size)))continue;out.push({quad:q,score:best.score,sides:best.s,past:best.past,cos:best.cos,share:best.share});if(out.length>=most)break;
    }
    return out;
  }

  const ALONG=24;                  // places looked at along each side
  const DEEP=6,FAR=9;              // how far across a side it is compared, and looked for, in pixels of the tapped picture
  const WIDE=24;                   // how far it is looked for when it is not there
  const HALF=.85;                  // what the look of only one way of an edge counts
  const EVEN=.25;                  // about how much slope there is anywhere
  const STAYS=.04;                 // how much the shape may change from one picture to the next while a side is not found, in half sizes
  const TRUE=.65;                  // the same for a side that has the last word against the print
  const HELD=.45;                  // the same while it is being followed
  const SIDES=5,FLAT=2.5;          // places it was seen from, and pixels it may be off a flat side then
  const LIKE=.55;                  // how much a side must look like it did
  const PULL=.35,LEARN=.07;        // how much of what is left the drawing is moved to the edges in a picture, and is learnt of it
  const TOPS=3,NEAR=.05;           // places for a side that are looked at closely, and what one at the end of the reach loses
  const SAME=[1,0,0,0,1,0,0,0,1];
  const apply=(H,x,y)=>{const w=H[6]*x+H[7]*y+H[8];return w>1e-6?[(H[0]*x+H[1]*y+H[2])/w,(H[3]*x+H[4]*y+H[5])/w]:null;};
  class Panel {
    /** `gray` is the tapped picture and `quad` the four corners found in it. */
    constructor(gray,width,height,quad){
      Object.assign(this,{width,height,quad,H:SAME,sure:true,missed:0,seen:new Map(),room:null,info:null});
      const m=this.middle=[0,1].map(i=>quad.reduce((s,p)=>s+p[i],0)/4);this.half=Math.sqrt(Math.abs((quad[2][0]-quad[0][0])*(quad[3][1]-quad[1][1])-(quad[2][1]-quad[0][1])*(quad[3][0]-quad[1][0]))/2)/2;
      this.sides=quad.map((a,i)=>{
        const b=quad[(i+1)%4],l=gap(a,b),u=[(b[0]-a[0])/l,(b[1]-a[1])/l];let n=[u[1],-u[0]];if((m[0]-a[0])*n[0]+(m[1]-a[1])*n[1]>0)n=[-n[0],-n[1]];
        const at=[];for(let j=0;j<ALONG;j++){const t=.06+.88*(j+.5)/ALONG;at.push({p:[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])],t:2*t-1});}
        const s={n,u,at,step:.88*l/ALONG};s.first=s.was=this.strip(gray,s,SAME,DEEP);s.late=null;return s;
      });
    }
    /** The slopes across a side, `reach` pixels to either way, in the picture that H leads to. What the slope is counts more
     *  than how strong it is. A row is null where it is out of the picture. */
    strip(gray,{n,u,at,step},H,reach){
      const W=this.width,h=this.height,look=(x,y)=>{const p=apply(H,x,y);if(!p||p[0]<1||p[1]<1||p[0]>W-2||p[1]>h-2)return NaN;const i=p[0]|0,j=p[1]|0,a=p[0]-i,b=p[1]-j,k=j*W+i;return (gray[k]*(1-a)+gray[k+1]*a)*(1-b)+(gray[k+W]*(1-a)+gray[k+W+1]*a)*b;};
      return at.map(({p})=>{
        const v=[];for(let o=-reach-1;o<=reach+1;o++){let s=0;for(const e of [-.3,0,.3])s+=look(p[0]+o*n[0]+e*step*u[0],p[1]+o*n[1]+e*step*u[1]);v.push(s/3);}
        const g=new Float32Array(2*reach+1);for(let o=0;o<g.length;o++){const d=(v[o+2]-v[o])/2;if(Number.isNaN(d))return null;g[o]=d/(Math.abs(d)+6);}return g;
      });
    }
    /** Where a side is against where H has it: how far off across it in its middle and how that changes along it.
     *  What lies beyond the edge of a thing changes when the person walks, and what is seen in a screen does as well. So
     *  a side may look like it did on either way of its edge alone. */
    match(gray,side,H,far){
      const now=this.strip(gray,side,H,DEEP+far+1),n=2*DEEP+1,rows=[];side.was.forEach((a,i)=>{if(a&&now[i])rows.push([a,now[i],side.at[i].t]);});if(rows.length<ALONG/3)return null;
      // Every row against every shift first, then all of them together for each slant.
      const S=2*(far+1)+1,N=rows.length,part=[0,1,2,3].map(()=>new Float32Array(3*S*N));
      rows.forEach(([a,b],i)=>{for(let s=0;s<S;s++)for(let o=0;o<n;o++){const x=a[o]*b[o+s],y=b[o+s]*b[o+s],z=a[o]*a[o],k=3*(i*S+s);for(let h=0;h<3;h++)if(!h||(h===1?o>=DEEP-1:o<=DEEP+1)){const q=part[h];q[k]+=x;q[k+1]+=y;q[k+2]+=z;}
        // Where the background turns from darker to lighter than the object, the edge is still an edge.
        const u=Math.abs(a[o])-EVEN,v=Math.abs(b[o+s])-EVEN,q=part[3];q[k]+=u*v;q[k+1]+=v*v;q[k+2]+=u*u;}});
      const of=(q,d,k)=>{let ab=0,bb=1,aa=1;for(let i=0;i<N;i++){const x=d+k*rows[i][2]+far+1,s=Math.floor(x),f=x-s;if(s<0||s+1>=S)return -1;const j=3*(i*S+s);ab+=q[j]*(1-f)+q[j+3]*f;bb+=q[j+1]*(1-f)+q[j+4]*f;aa+=q[j+2];}return ab/Math.sqrt(aa*bb);};
      const score=(d,k)=>Math.max(of(part[0],d,k),HALF*of(part[1],d,k),HALF*of(part[2],d,k),HALF*of(part[3],d,k));
      // The frame of a screen has an edge on either side that look alike. Only at its exact place does each show how well it fits, and then the nearer one is taken.
      const K=Math.min(5,.7*far),all=[];for(let a=-far;a<=far;a++)for(let b=-K;b<=K;b++)if(Math.abs(a)+Math.abs(b)<=far)all.push({d:a,k:b,s:score(a,b)});all.sort((a,b)=>b.s-a.s);
      const tops=[];for(const c of all){if(c.s<all[0].s-.12||tops.length>=TOPS)break;if(tops.every(o=>Math.abs(o.from-c.d)>2.5))tops.push({...c,from:c.d});}
      for(const c of tops)for(let e=.5;e>.05;e/=2)for(let more=true;more;){more=false;for(const [x,y] of [[e,0],[-e,0],[0,e],[0,-e]]){const s=score(c.d+x,c.k+y);if(s>c.s+1e-6&&Math.abs(c.d+x)+Math.abs(c.k+y)<=far){c.s=s;c.d+=x;c.k+=y;more=true;}}}
      const worth=c=>c.s-NEAR*(Math.abs(c.d)+Math.abs(c.k))/far,{d,k}=tops.reduce((a,b)=>worth(b)>worth(a)?b:a);
      return {d,k,like:score(d,k),share:N/ALONG};
    }
    /** The place of the panel near H, or null: {H,sides,like}. `tight` when H is known well apart from a shift. */
    fit(gray,H,far=FAR,tight=false){
      const [cx,cy]=this.middle,L=this.half,least=this.missed<3?HELD:LIKE;let got=null;
      for(const reach of far>FAR?[far,FAR,4,2]:[far,Math.min(far,4),2]){
        const M=new Array(8).fill(0).map(()=>new Array(9).fill(0)),spread=tight?[3,3,.6,.6,.6,.6,.3,.3]:[2*far,2*far,.12*L,.12*L,.12*L,.12*L,.05*L,.05*L];spread.forEach((s,i)=>{M[i][i]=1/s/s;});let sides=0,sum=0;const each=[];
        let hidden=0;for(const s of this.sides){
          const m=this.match(gray,s,H,reach);if(m&&m.like<least)hidden++;each.push(m?+m.like.toFixed(2):null);if(!m||m.like<least)continue;sides++;sum+=m.like;const w=m.share*((m.like-least+.1)/.3)**2/.3;
          for(const t of [-.8,0,.8]){
            const a=s.at[0],b=s.at.at(-1),f=(t-a.t)/(b.t-a.t),x=(a.p[0]+f*(b.p[0]-a.p[0])-cx)/L,y=(a.p[1]+f*(b.p[1]-a.p[1])-cy)/L,[p,q]=s.n,o=p*x+q*y;
            const J=[p,q,p*x,p*y,q*x,q*y,-o*x,-o*y],e=m.d+m.k*t;for(let i=0;i<8;i++){for(let j=0;j<8;j++)M[i][j]+=w*J[i]*J[j];M[i][8]+=w*J[i]*e;}
          }
        }
        this.tell=each;
        // What a side that is covered or misread leaves open stays as it was: the panel does not get narrower for it.
        if(hidden)for(let i=2;i<8;i++)M[i][i]+=1/(STAYS*L)**2;if(sides<2)return null;const z=Surface.solve(M);if(!z||!z.every(Number.isFinite))return null;const [c,f,a,b,d,e,g,h]=z.map(v=>v/L);
        // As a map of the tapped picture onto itself, about the middle of the panel.
        const G=Surface.multiply(Surface.multiply([L,0,cx,0,L,cy,0,0,1],[1+a,b,c,d,1+e,f,g,h,1]),[1/L,0,-cx/L,0,1/L,-cy/L,0,0,1]);H=Surface.multiply(H,G);H=this.even(H);if(!H)return null;got={H,sides,like:sum/4,each};
      }
      // Once more where it came to lie, so that what is reported is what is seen there.
      const last=this.sides.map(s=>this.match(gray,s,H,1)),good=last.filter(m=>m&&m.like>=least);got.sides=good.length;got.like=good.reduce((s,m)=>s+m.like,0)/4;got.each=last.map(m=>m?+m.like.toFixed(2):null);
      return this.sound(H)?got:null;
    }
    /** Light and view change what an edge looks like. Half of what it is compared with is how it looked lately. */
    learn(gray){
      for(const s of this.sides){
        const now=this.strip(gray,s,this.H,DEEP);s.late=s.first.map((a,i)=>{const b=now[i],l=s.late?.[i]||a;return b&&l?l.map((v,k)=>v+.15*(b[k]-v)):b||l;});s.was=s.late.map((l,i)=>l&&s.first[i]?l.map((v,k)=>(v+s.first[i][k])/2):l);
      }
    }
    /** The same map with 1 as the depth of the middle of the panel. The corner of the picture can lie beyond the horizon of its plane. */
    even(H){const d=H[6]*this.middle[0]+H[7]*this.middle[1]+H[8];return Math.abs(d)>1e-9&&H.every(Number.isFinite)?H.map(v=>v/d):null;}
    /** Whether every side still looks as it did when it was tapped. On a thick book the edge of the cover gives way to that of the pages, which looks much the same. */
    original(gray){return this.sides.every(s=>{const was=s.was;s.was=s.first;const m=this.match(gray,s,this.H,1);s.was=was;return !m||m.like>=TRUE;});}
    /** Whether every side that is in the picture was found there. */
    whole(got){return got.each.every(v=>v===null||v>=HELD+.05);}
    /** Where to draw it. The edges say where it is, but each time a little off to another side, and drawn like that it
     *  trembles. How the picture around it moved, `flow`, is smooth but does not know how far away the panel is. So the
     *  drawing goes with the picture and is drawn to the edges, and what the picture misses all the time is learnt. */
    drawn(flow){
      const now=this.corners();if(!now.every(Boolean))return this.H;
      if(!flow||!this.calm){this.calm=now.map(p=>({at:p,v:[0,0]}));return this.H;}
      this.calm=this.calm.map(({at:[x,y],v},i)=>{const to=[flow[0]*x+flow[1]*y+flow[2]+v[0],flow[3]*x+flow[4]*y+flow[5]+v[1]],r=[now[i][0]-to[0],now[i][1]-to[1]];return {at:to.map((q,k)=>q+PULL*r[k]),v:v.map((q,k)=>q+LEARN*Math.max(-2,Math.min(2,r[k])))};});
      const q=this.calm.map(c=>c.at),H=Surface.quadMap(this.quad,q);if(H&&this.sound(H))return H;this.calm=null;return this.H;
    }
    corners(H=this.H){return this.quad.map(([x,y])=>apply(H,x,y));}
    /** Whether it is still the same side of a rectangle, of a size that can be. */
    sound(H){
      const q=this.corners(H);if(!q.every(Boolean))return false;let area=0;for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4],c=q[(i+2)%4];if((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])<=0)return false;area+=(a[0]*b[1]-a[1]*b[0])/2;}
      return area>150&&area<9*this.width*this.height;
    }
    /** The next picture. `flow` is how the picture around the panel moved, `room` the camera's place as {R,t,f} against that
     *  of the tapped picture, `other` where the panel would be by what else is known of the object, `key` the number of the picture if it is one of those that measure the room. */
    step(gray,flow,room,key=null,other=null){
      const was=this.H,tries=[],from=room&&this.place(room);other=other&&this.even(other);if(flow)tries.push([Surface.multiply([...flow,0,0,1],was),false]);if(this.missed<4&&!flow)tries.push([was,false]);if(from)tries.push([from,!!this.room&&this.room.off<2.5]);if(other&&(!this.sure||!flow))tries.push([other,false]);
      let best=null;
      // Known in the room from many places, it is there: its edges only say how far that is out. With few of them in the picture they are easily mistaken.
      const known=from&&this.room.off<2.5&&this.room.count>=8,firm=known&&this.sound(from)?this.fit(gray,from,FAR,true):null;if(firm&&firm.sides>=2)best=firm;
      if(!best||best.sides<3)for(const [H,tight] of tries){if(!this.sound(H))continue;const g=this.fit(gray,H,FAR,tight);if(g&&(!best||g.sides+g.like>best.sides+best.like+.05)&&(!known||g.sides>=3))best=g;}
      // Not found where it was due: farther around, in the first pictures after that.
      if((!best||best.sides<3)&&this.missed<6)for(const [H] of tries){if(!this.sound(H))continue;const g=this.fit(gray,H,WIDE);if(g&&g.sides>=3&&(!best||g.sides+g.like>best.sides+best.like+.05))best=g;}
      // From behind there is no panel to be found: what looks like it there is something else.
      this.away=!!known&&!this.sound(from);if(this.away)best=null;
      const good=best&&(best.sides>=3||best.sides===2&&best.like>.4&&this.missed<6);
      if(good){this.H=best.H;this.missed=0;this.sure=true;if(best.sides>3)this.learn(gray);if(key!==null&&best.sides>=3&&this.whole(best)){this.seen.set(key,this.H);if(this.seen.size>40)this.seen.delete([...this.seen.keys()][1]);}}
      else{this.missed++;this.sure=false;const h=from||this.missed<30&&flow&&tries[0]?.[0]||other||tries[0]?.[0];if(h&&this.sound(h))this.H=h;}
      this.by=good?'panel':from?'room':other?'object':'flow';this.info={sides:best?.sides||0,each:best?.each||this.tell,like:best?.like||0,by:this.by,whole:!!good&&this.whole(best)};return this.sure;
    }
    /** Which side of the room the panel is, from its places in the pictures of `cameras`: Map of number to {R,t}, against the
     *  camera of the tapped picture. Every corner seen from a second place says how far away it is. */
    settle(cameras,f){
      const M=[0,1,2].map(()=>[0,0,0,0]),rows=[],cx=this.width/2,cy=this.height/2;
      for(const [n,H] of this.seen){const c=cameras.get(n);if(!c)continue;const {R,t}=c;
        for(const [x,y] of this.quad){const q=apply(H,x,y);if(!q)continue;const p=[(x-cx)/f,(y-cy)/f,1],r=[0,1,2].map(i=>R[3*i]*p[0]+R[3*i+1]*p[1]+R[3*i+2]);rows.push({n,p,r,t,q:[(q[0]-cx)/f,(q[1]-cy)/f]});}}
      this.room=null;this.bent=false;if(rows.length<12)return null;let z=null,w=rows.map(()=>1);
      for(let pass=0;pass<4;pass++){
        for(const m of M)m.fill(0);rows.forEach(({p,r,t,q},i)=>{for(const k of [0,1]){const a=t[k]-q[k]*t[2],b=(q[k]*r[2]-r[k]),v=w[i];for(let j=0;j<3;j++){for(let l=0;l<3;l++)M[j][l]+=v*a*a*p[j]*p[l];M[j][3]+=v*a*p[j]*b;}}});
        const top=M[0][0]+M[1][1]+M[2][2];for(let j=0;j<3;j++)M[j][j]+=1e-7*top;z=Surface.solve(M);if(!z||!z.every(Number.isFinite))return null;
        const e=rows.map(({p,r,t,q})=>{const s=z[0]*p[0]+z[1]*p[1]+z[2],d=r[2]+t[2]*s;return d>.05?f*Math.hypot((r[0]+t[0]*s)/d-q[0],(r[1]+t[1]*s)/d-q[1]):99;});w=e.map(v=>1/(1+(v/3)**2));this.off=e.slice().sort((a,b)=>a-b)[e.length>>1];
      }
      // Edges of two things, one behind the other, go together in the picture for a while, but not as one flat side of the room.
      this.bent=rows.length>=4*SIDES&&this.off>FLAT;if(this.off>5||!this.quad.every(([x,y])=>z[0]*(x-cx)/f+z[1]*(y-cy)/f+z[2]>0))return null;return this.room={n:z,off:this.off,count:rows.length/4};
    }
    /** Where the camera's place alone has the panel, or null. */
    place({R,t,f}){
      if(!this.room)return null;const {n}=this.room,cx=this.width/2,cy=this.height/2,h=[0,1,2].flatMap(i=>[0,1,2].map(j=>R[3*i+j]+t[i]*n[j])),H=Surface.multiply(Surface.multiply([f,0,cx,0,f,cy,0,0,1],h),[1/f,0,-cx/f,0,1/f,-cy/f,0,0,1]);
      return this.even(H);
    }
  }
  return {find,Panel};
});
