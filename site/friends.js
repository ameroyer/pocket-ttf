{
const $=i=>document.getElementById(i),clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),mix=(a,b,t)=>a+(b-a)*t,tx=$('text'),Q=new URLSearchParams(location.search),N=24,ZERO=new Float32Array(N);
const level=x=>clamp((20*Math.log10(x+1e-6)+42)/30);   // loudness 0..1, as in the demo
//            cat hot cup bed big see day go moon, then every other sound: same colours as the demo
const VOWEL=[['c','a','t',[255,102,92]],['h','o','t',[255,150,54]],['c','u','p',[247,200,52]],['b','e','d',[246,112,186]],['b','i','g',[92,198,240]],['s','ee','',[52,132,240]],['d','ay','',[146,114,246]],['g','o','',[128,206,82]],['m','oo','n',[36,186,150]]];
// eight vowel Pockets in 2 columns of 4, neighbours sound alike: see big day bed, then moon go hot cat. 'cup' goes with 'hot': the voice reader mixes them up most
const GROUPS=[[5],[4],[6],[3],[8],[7],[2,1],[0]].map(k=>({k,word:VOWEL[k.at(-1)],col:VOWEL[k.at(-1)][3]}));
// how each vowel looks on a PocketPal mouth: [jaw, wide, round]. A drawing choice; which vowel, when and how loud come from the voice
const LOOK=[[1,.5,0],[1,.1,.25],[.8,.25,0],[.8,.55,0],[.6,.65,0],[.45,1,0],[.6,.8,0],[.8,0,.8],[.55,0,1],[.35,.25,.15]];
let typedAt=-9,T=0,ac,voice='anna',lives=[],pals=[];

// ---------- one font, listening to what is typed. Every new letter goes through its model; the answer moves a mouth
class Live{
 constructor(font){this.font=font;this.words=[];this.take=null;this.ready=this.busy=false;this.id=0;this.told=0;this.head=null;
  const w=this.wk=new Worker('voice.js');w.onmessage=({data:m})=>this.hear(m);fetch(`../fonts/Pocket TTF - ${{Light:'small',Regular:'medium',Bold:'large'}[font]}/PocketTTF-${font}.ttf`).then(r=>r.arrayBuffer()).then(buf=>w.postMessage({type:'font',name:font,buf},[buf]))}
 split(t){return(t.match(/\S+/g)||[])}
 set(t,quiet){this.stop();const old=this.words,W=this.split(t);this.text=W.join(' ');this.at=T;
  this.words=W.map((t,i)=>{const o=old[i]||{},a=[...t],b=[...o.t||''];let n=0;while(n<a.length&&a[n]===b[n])n++;return{t,loud:n?o.loud:0,wide:n?o.wide||0:0,cols:(o.cols||[]).slice(0,n),born:a.map((_,j)=>j<n?o.born[j]:quiet?T-1:T),told:a.map((_,j)=>j<n?o.told[j]:!!quiet),typed:a.map((_,j)=>j<n?o.typed[j]:T)}});
  this.pump()}
 pump(){if(!this.ready)return;const k=voice+this.text,idle=T-this.at>.35;if(!this.text){this.take=null;return}
  if(this.busy&&!(this.full&&this.key!==k))return;if(this.take?.key===k&&(this.take.full||!idle))return;
  this.busy=true;this.key=k;this.full=idle;this.f=[];this.cut=[];this.wk.postMessage({type:'say',id:++this.id,font:this.font,voice,seed:1,quick:!idle,words:this.split(this.text).map(t=>({t}))})}
 hear(m){if(m.type==='ready'){this.ready=true;label();return this.pump()}if(m.type==='error'){this.busy=false;$('play').textContent='Oops';return console.error(m.message)}if(m.id!==this.id)return;
  if(m.type==='frame')this.f[m.i]=m;if(m.type==='cut')for(const c of m.words)this.cut[c[0]]=c;if(m.type==='done'){this.busy=false;this.f.length=m.n;this.learn();this.pump()}}
 learn(){const f=this.f,W=this.split(this.key.slice(voice.length)),k={key:this.key,full:this.full,f,slot:i=>{const q=f[i>>3];return q?level(q.env[8+(i&7)]):0},w:[]};if(!this.key.startsWith(voice))return;
  // Anna: the new reader, and every letter where it is really heard. George: the first reader, letters shared out evenly
  const fine=voice==='anna'&&this.font==='Regular'&&f.length&&f.every(x=>x?.lat);const snd=fine?readSounds(f.map(x=>x.lat)):null;k.V=snd&&snd.map(mouthSounds);const lay=fine&&W.every((_,i)=>this.cut[i])?layLetters(snd,k.slot,W.map((t,i)=>({t,a:this.cut[i][1],b:this.cut[i][2]}))):null;
  W.forEach((t,i)=>{const c=this.cut[i];if(!c)return;const a=[];for(let s=c[1];s<c[2];s++)a.push(k.slot(s));while(a.length>4&&a[a.length-1]<.2)a.pop();const n=a.length,L=[...t].length,quiet=a.findIndex(x=>x>.2),s0=c[1]+Math.max(0,quiet),m=c[1]+n-s0;   // s0, m: where the word is really heard
   const loud=Float32Array.from({length:N},(_,j)=>{const p=j/N*n,q=Math.max(p+1,(j+1)/N*n);let s=0,z=0;for(let b=p|0;b<q&&b<n;b++){s+=a[b];z++}return z?s/z:0});
   const wide=(()=>{const l=(t.match(/[\p{L}\p{N}]/gu)||[]).length,p={anna:[50,40],george:[45,33]}[voice];if(!l||n<2)return 0;const r=clamp(n*10/(p[0]+p[1]*l),.82,2);return(r-1)/(r>1?.36:.18)})();
   const v=Array.from({length:L},(_,j)=>{const q=Array(10).fill(0);let z=1e-6;for(let s=s0+j/L*m|0;s<s0+(j+1)/L*m;s++){const r=f[s>>3];if(!r)continue;const g=k.slot(s);z+=g;r.vowel.forEach((x,i)=>q[i]+=x*g)}return q.map(x=>x/z)});
   const sp=lay?.[i],on=sp?.filter(Boolean)||[];
   if(on.length){const A=on[0][0],E=on.at(-1)[1];let e=A;const at=[],vv=sp.map(p=>{if(!p){at.push(e);return[...Array(12).fill(0),1]}at.push(p[0]);e=p[1];return letterVowel(snd,k.slot,p[0],p[1])});k.w[i]={t,a:A,n:E-A,loud,wide,v:vv,at}}
   else k.w[i]={t,a:s0,n:m,loud,wide,v}});
  this.take=k;
  // letters not said yet: the mouth says them now
  let t0=null,t1=0;this.words.forEach((w,i)=>{const q=k.w[i];if(!q)return;const same=w.t===q.t;if(!same&&!w.t.startsWith(q.t))return;w.loud=q.loud;w.wide=q.wide;const L=q.v.length;
   for(let j=0;j<L;j++){if(w.told[j])continue;const s=q.a+j/L*q.n;t0??=s;t1=q.a+(j+1)/L*q.n;w.told[j]=true}
   w.cols=q.v.map(v=>{const n=v.reduce((a,x)=>a+x,0),g=matchMedia('(prefers-color-scheme: dark)').matches?242:28;if(q.at)return`rgb(${letterTint(v)||[g,g,g]})`;if(n<.5||v[9]>.97)return`rgb(${g},${g},${g})`;const s=1-v[9]*.8,c=[0,1,2].map(d=>GROUPS.reduce((a,g)=>a+g.k.reduce((z,k)=>z+v[k],0)*g.col[d],0)/(1-v[9]+1e-6)|0);return`rgb(${c.map(x=>mix(g,x,s)|0)})`});w.v=q.v});
  if(t0!==null&&!this.now){const rate=clamp((t1-t0)/38,1,5);this.head={t0,t1,at:T,rate};}}
 // where the voice is, in 10 ms steps
 time(){if(this.now){const t=(ac.currentTime-this.now.t0)*100+this.now.skip;if(t<this.take.f.length*8)return Math.max(0,t);this.stop();return-1}if(this.head){const t=this.head.t0+(T-this.head.at)*100*this.head.rate;if(t<this.head.t1)return t;this.head=null}return-1}
 speak(){const go=()=>{const f=this.take.f,skip=Math.max(0,(this.take.w[0]?.a||0)-5),a=new Float32Array(f.length*1920);f.forEach((q,i)=>a.set(q.pcm,i*1920));const b=ac.createBuffer(1,a.length-skip*240,24000);b.copyToChannel(a.subarray(skip*240),0);   // starts at the first sound, not at the silence before it
  const g=ac.createGain(),s=ac.createBufferSource();g.connect(ac.destination);s.buffer=b;s.connect(g);const t0=ac.currentTime+.03;s.start(t0);this.now={g,t0,skip};for(const l of lives)l.head=null;for(const w of this.words)w.born.fill(Infinity);label()};
  this.wait=go;for(const l of lives){l.at=-9;l.pump()}}
 stop(){const n=this.now;this.now=this.wait=null;if(n){n.g.disconnect();for(const w of this.words)w.born=w.born.map(b=>Math.min(b,T));label();}}
 tick(){if(!this.busy)this.pump();if(this.wait&&lives.every(l=>l.take?.full&&l.take.key===voice+l.text)){const g=this.wait;this.wait=null;g()}
  const t=this.t=this.time(),F=this.take?.f,f=t>=0&&F?.[t>>3];
  // spoken aloud: each letter appears when the voice reaches it
  if(this.now&&t>=0)this.take.w.forEach((q,i)=>{const b=this.words[i]?.born;if(b)for(let j=0;j<b.length;j++)if(b[j]===Infinity&&t>=(q.at?q.at[j]:q.a+j/b.length*q.n))b[j]=T});
  if(!f)return this.v=null;const g=F[Math.min(F.length-1,(t>>3)+1)]||f,u=(t%8)/8;this.loud=this.take.slot(t|0);const V=this.take.V;if(V){const i=Math.min(V.length-1,t>>1),h=V[Math.min(V.length-1,i+1)],e=(t%2)/2;this.v=V[i].map((x,k)=>mix(x,h[k],e));return}this.v=f.vowel.map((x,k)=>mix(x,g.vowel[k],u))}
}
function mouth(l,only){if(!l.v)return{o:0,w:0,r:0,up:0};let o=0,w=0,r=0;l.v.forEach((p,k)=>{if(only&&!only.includes(k))return;o+=p*LOOK[k][0];w+=p*LOOK[k][1];r+=p*LOOK[k][2]});const g=clamp(l.loud*1.25-.15);if(only){const p=only.reduce((a,k)=>a+l.v[k],0);return{o:o*g,w:w/(p+1e-3),r:r/(p+1e-3),up:p*g}}return{o:o*g,w,r,up:g*.8}}

// ---------- the stage: one big PocketPal says everything, a small one joins in when its vowel is heard
const stage=$('stage'),cv=$('cv'),c=cv.getContext('2d');const tall=makeTall(c);let W=0,H=0;
function spot(kind,color,name){const b=document.createElement('button');b.className='spot';b.setAttribute('aria-label',name);$('pals').append(b);const p=new Pal(b,kind,color);p.b=b;b.onclick=say;return p}
function show(){$('pals').textContent='';pals=[spot($('who').value,null,'Say it'),...GROUPS.map(g=>{const[a,b,d]=g.word,p=spot('pocket',g.col,'Say it, vowel of '+a+b+d);p.bob[0].insertAdjacentHTML('beforeend',`<text x="105" y="148" text-anchor="middle" class="chin">${a}<tspan>${b}</tspan>${d}</text>`);return p})];W=0}
function place(){const small=W<700||W<H*1.2,put=(p,x,y,w)=>Object.assign(p.b.style,{left:x-w/2+'px',top:y-w*.953+'px',width:w+'px',height:w*1.095+'px'});
 // the big one, then the small ones right next to it (4 rows, 2 columns), then the text
 const P=.84,tallest=small?H*.5:H,u=Math.min(W*(small?.21:.135),(tallest-16)/(3*P+.86)),big=small?Math.min(W*.54,tallest*.95):Math.min(H*.92,W*.34),gh=u*(3*P+.86),top=small?8:(H-gh)/2,mid=top+gh/2,off=small?Math.max(0,(W-big-u*2.1)/2):0,gx=off+big+(small?u*.55:u*.6);
 put(pals[0],off+big/2,mid+big*.44,big);for(let i=0;i<8;i++)put(pals[i+1],gx+(i>>2)*u*1.02,top+u*.84+(i%4)*u*P,u);
 const x=small?6:gx+u*1.62,y=small?top+gh+6:0;box={x,y,w:W-x-6,h:H-y,size:small?clamp(W*.11,36,74):74,max:1.7,mid:small}}
let box={},last=0;
function tick(ms){requestAnimationFrame(tick);const dt=clamp((ms-last)/1000,0,.1);last=ms;T+=dt;const w=cv.clientWidth,h=cv.clientHeight,D=Math.min(2,devicePixelRatio||1);if(w!==W||h!==H){W=w;H=h;place()}if(cv.width!==Math.round(w*D)||cv.height!==Math.round(h*D)){cv.width=Math.round(w*D);cv.height=Math.round(h*D)}
 c.setTransform(D,0,0,D,0,0);c.clearRect(0,0,W,H);for(const l of lives)l.tick();
 const l=lives[0];pals.forEach((p,i)=>{const m=mouth(l,i?GROUPS[i-1].k:null);p.move({...m,look:[0,0],t:T,talk:0,still:true,hop:i?9:3,blink:1},dt)});   // nobody moves without speaking
 const all=l.words.flatMap(w=>w.born),before=tx.value.slice(0,tx.selectionStart),recent=Math.max(-9,typedAt,...all.filter(b=>b<=T)),n=l.now?all.filter(b=>b<=T).length:(before.match(/\S/g)||[]).length;
 box.caret={n,gap:!l.now&&/\s$/.test(before),on:(T-recent)%1.06<.53};tall(l.words.map(w=>w.loud?w:Object.assign(w,{loud:ZERO})),box,-1,0,T)}

// ---------- buttons
function label(){const b=$('play'),on=lives.some(l=>l.now||l.wait),r=lives.length&&lives.every(l=>l.ready);b.disabled=!r;b.textContent=!r?'Waking up':on?'Stop':'Say it'}
function halt(){for(const l of lives)l.stop();label()}
const sound=()=>{ac??=new AudioContext({sampleRate:24000});ac.resume()};
function say(){sound();if(lives.some(l=>l.now||l.wait))return halt();if(!lives[0].words.length)return tx.focus();lives.at(-1).speak()}
$('play').onclick=say;
$('pals').addEventListener('click',sound,true);
tx.oninput=()=>{typedAt=T;const t=tx.value,n=t.length-(lives[0].text||'').length;for(const l of lives)l.set(t,n>12)};tx.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();if(!e.repeat)$('play').click()}};
$('voice').onchange=e=>{voice=e.target.value;halt();for(const l of lives)l.pump()};$('who').onchange=show;
tx.value=Q.get('text')??'Hello, I am a font and I have a face!';document.fonts.load('600 20px Letters').then(()=>{lives=[new Live(Q.get('font')||'Regular')];show();lives[0].set(tx.value,true);requestAnimationFrame(tick)});
self.talk={get lives(){return lives},get pals(){return pals},get T(){return T},show};
}
