"""Writes the sound reader and the letter table for the demo with the friends. usage: export3.py READER.pt TABLE.json OUT.js (the table comes from DUMP=TABLE.json letters3.py)"""
import sys,torch,numpy as np,json,base64,pickle,glob
from reader3 import *
n=R();n.load_state_dict(torch.load(sys.argv[1]));n.eval();d=json.load(open(sys.argv[2]));o=dict(m=[round(float(x),4) for x in n.m],d=[round(float(x),4) for x in n.d],L=[])
for l in(n.f[0],n.f[3],n.f[6]):
    W_=l.weight.detach().numpy();s=np.abs(W_).max(1)/127;q=np.rint(W_/s[:,None]).astype('i1');o['L'].append(dict(r=W_.shape[0],c=W_.shape[1],s=[float('%.4g'%x) for x in s],b=[float('%.4g'%x) for x in l.bias.detach().numpy()],w=base64.b64encode(q.tobytes()).decode()))
o.update(d3=d,g=[GROUP.get(p,12) for p in PH],sil=PH.index('SIL'));
open(sys.argv[3],'w').write('''// The sound reader: five latents in a row -> which of 39 sounds is heard in each 20 ms of the middle one (reader3.py). Trained on Anna.
// d3: how often each letter, and each letter between its two neighbours, goes with each sound (also with two neighbours on each side), counted from the recordings (letters3.py). g: sound -> one of 12 vowel colours, 12 = no vowel
const READER='''+json.dumps(o,separators=(',',':'),ensure_ascii=False)+''';
// see big day bed cat hot cup go moon my out boy: the colours of the font
const TINT=[[52,132,240],[92,198,240],[146,114,246],[246,112,186],[255,102,92],[255,150,54],[247,200,52],[128,206,82],[36,186,150],[208,64,224],[184,116,58],[212,165,245]];
{const g=x=>.5*x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+.044715*x*x*x)));for(const l of READER.L){const b=atob(l.w),q=new Float32Array(b.length);for(let i=0;i<q.length;i++)q[i]=(b.charCodeAt(i)<<24>>24)*l.s[i/l.c|0];l.W=q}
const NP=READER.g.length,pi=READER.d3.pi;
self.readSounds=lat=>{const o=[],n=lat.length;for(let t=0;t<n;t++){let x=[];for(let k=-2;k<=2;k++)x.push(...lat[Math.max(0,Math.min(n-1,t+k))]);x=x.map((v,i)=>(v-READER.m[i])/READER.d[i]);
 READER.L.forEach((l,z)=>{const y=new Array(l.r);for(let r=0;r<l.r;r++){let s=l.b[r];for(let c=0;c<l.c;c++)s+=l.W[r*l.c+c]*x[c];y[r]=z<2?g(s):s}x=y});
 for(let s=0;s<4;s++){const p=x.slice(s*NP,s*NP+NP),m=Math.max(...p),e=p.map(v=>Math.exp(v-m)),q=e.reduce((a,b)=>a+b);o.push(e.map(v=>v/q))}}return o};
// the ten sounds the Pockets' mouths know (cat hot cup bed big see day go moon, none). Sliding sounds use the two they pass through
const M=[[5],[4],[6],[3],[0],[1],[2],[7],[8],[1,4],[1,8],[7,4],[9]];
self.mouthSounds=p=>{const q=Array(10).fill(0);p.forEach((x,i)=>{const m=M[READER.g[i]];if(m[1]===undefined)q[m[0]]+=x;else{q[m[0]]+=x*.65;q[m[1]]+=x*.35}});return q};
const key=c=>{const d=c.normalize('NFD')[0];return({'\\u2019':"'",'\\u2018':"'",'\\u201c':'"','\\u201d':'"','\\u2013':'-','\\u2014':'-','\\u2026':'.'})[d]||d};
const row=(a,b,c,y,z)=>{const{one,three,five}=READER.d3,q=Array(NP).fill(0),u=Array(NP).fill(0);(one[b]||one[b.toLowerCase()]||[]).forEach(([i,v])=>u[i]=v);const t=three[a+b+c]||three[a+b.toLowerCase()+c],n=t?t[0]:0;if(t)t[1].forEach(([i,v])=>q[i]=v);const r=q.map((v,i)=>(v*n+u[i]*2)/(n+2)),f=five[(y+a+b+c+z).toLowerCase()],m=f?f[0]:0,w=Array(NP).fill(0);if(f)f[1].forEach(([i,v])=>w[i]=v);return r.map((v,i)=>(w[i]*m+v*2)/(m+2)+.002*pi[i])};
// lays the letters of a sentence along what is heard, in order. P: shares per 20 ms, loud(i): loudness per 10 ms, words:[{t,a,b}] with a rough start and end -> per word, per character: [from,to] in 10 ms, or null
self.layLetters=(P,loud,words)=>{const N=[],all=[...words.map(w=>w.t).join(' ')].map(key);let at=0;words.forEach((w,i)=>{let f=true;const c=[...w.t];c.forEach((ch,j)=>{if(/\\p{L}/u.test(ch)){const x=at+j;N.push({i,j,f,a:w.a,b:w.b,q:row(...[x-1,x,x+1,x-2,x+2].map(k=>all[k]??'^')).map((v,k)=>v/pi[k])});f=false}});at+=c.length+1});
 const T=P.length*2,n=N.length,S=READER.sil;if(!n||T<=n)return null;const K=3*n+1,I=-1e9;   // per letter: pause before it, first 10 ms, the rest
 let d=new Float64Array(K).fill(I);const B=[],cost=1.2;
 const em=t=>{const r=P[t>>1],soft=loud(t)<.2,E=N.map(z=>{let s=0;for(let k=0;k<NP;k++)s+=r[k]*z.q[k];return Math.log(s+.01)-(soft?1:0)-.08*Math.min(60,Math.max(0,z.a-10-t,t-z.b-25))}),G=Math.log(r[S]/pi[S]+.01)-(soft?0:1.5);return k=>k%3===0?G:E[k/3|0]};
 {const e=em(0);d[0]=e(0);d[1]=e(1)}
 for(let t=1;t<T;t++){const e=em(t),v=new Float64Array(K),b=new Int16Array(K);for(let k=0;k<K;k++){const j=k/3|0,z=k%3;if(z===0&&j<n&&!N[j].f){v[k]=I;b[k]=k;continue}let m=d[k],h=k;const go=(x,c)=>{if(x>=0&&d[x]-c>m){m=d[x]-c;h=x}};if(z===0){go(k-1,0);go(k-2,cost)}else if(z===1){if(N[j].f)go(k-1,0);go(k-2,0);go(k-3,cost)}else go(k-1,0);v[k]=m+e(k);b[k]=h}d=v;B[t]=b}
 const o=words.map(w=>[...w.t].map(()=>null));let k=K-1;for(const [x,c] of[[K-2,0],[K-3,cost]])if(d[x]-c>d[k])k=x;for(let t=T-1;t>=0;t--){if(k%3){const z=N[k/3|0],y=o[z.i][z.j];o[z.i][z.j]=y?[t,y[1]]:[t,t+1]}if(t)k=B[t][k]}return o};
// one letter's share of each of the twelve vowels and of none, weighed by loudness; a colour when vowels are more than 40 % of it, as in the font
self.letterVowel=(P,loud,a,b)=>{const q=Array(13).fill(0);let z=0;for(let t=a;t<b;t++){const l=loud(t)+.05;z+=l;P[t>>1].forEach((x,i)=>q[READER.g[i]]+=x*l)}return q.map(x=>x/(z||1))};
self.letterTint=v=>{let b=0;for(let k=1;k<12;k++)if(v[k]>v[b])b=k;return 1-v[12]>.4?TINT[b]:null}}
''')
