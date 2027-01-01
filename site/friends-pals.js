// A PocketPal that can be moved by a voice. new Pal(box, kind, colour) ; pal.move({o, w, r, up, look, t, blink, talk})
let palCount=0;
class Pal{
 constructor(box,kind,color){const n='p'+palCount++;let s=PAL_ART[kind].replace(/\bid="(\w+)"/g,(_,i)=>`id="${n}${i}" data-id="${i}"`).replace(/url\(#(\w+)\)/g,`url(#${n}$1)`).replace(/href="#(\w+)"/g,`href="#${n}$1"`);
  if(color){const m=(a,t)=>'#'+color.map((v,i)=>Math.round(v+(a[i]-v)*t).toString(16).padStart(2,'0')).join(''),W=[255,255,255],K=[14,18,26],map={'9ff0d6':m(W,.5),'43cea5':m(W,0),'dcfcf0':m(W,.84),'7fe8c6':m(W,.45),'49c9a8':m(W,.08),'5fdcb8':m(W,.22),'16403c':m(K,.76)};s=s.replace(/#([0-9a-f]{6})\b/gi,(h,x)=>map[x.toLowerCase()]||h)}
  const e=this.el=document.createElement('div');e.className='pal';e.innerHTML=s;box.append(e);this.kind=kind;this.svg=e.firstChild;const q=x=>[...this.svg.querySelectorAll(x)];
  this.open=q('.m-open');this.smile=q('.m-smile');this.beak=q('.beak-up');this.eyes=q('.eyes');this.brow=q('.brow');this.bob=q('.bobg');this.wings=q('.wing');this.arm=q('[data-id=armR]');this.cy=this.open.map(m=>+m.getAttribute('cy'));this.C={o:0,w:0,r:0,up:0,x:0,y:0}}
 move(V,dt){const C=this.C,k=s=>1-Math.exp(-dt*s);C.o+=(V.o-C.o)*k(34);C.w+=(V.w-C.w)*k(26);C.r+=(V.r-C.r)*k(26);C.up+=((V.up||0)-C.up)*k(13);C.x+=((V.look?.[0]||0)-C.x)*k(9);C.y+=((V.look?.[1]||0)-C.y)*k(9);
  // the same mouth as in PocketPal (wide "ee", round "oo", jaw follows the loudness), a little bigger
  const big=1.35,rx=Math.max(2,6+5.5*C.w+2*C.o-3*C.r)*big,ry=Math.max(1,1.2+11*C.o*(1-.55*C.w)+3.5*C.r*C.o)*big,on=C.o>.07;
  this.open.forEach((m,i)=>{m.style.display=on?'block':'none';m.setAttribute('rx',rx.toFixed(2));m.setAttribute('ry',ry.toFixed(2));m.setAttribute('cy',(this.cy[i]+ry*.22).toFixed(2))});for(const m of this.smile)m.style.display=on?'none':'block';
  for(const b of this.beak)b.setAttribute('transform',`translate(0,${(-7*C.o).toFixed(2)})`);
  const t=V.t,fast=V.talk?1:0;this.p=V.still?0:(this.p??Math.random()*9)+dt*(1+fast*1.4);const p=this.p;
  for(const e of this.eyes)e.style.transform=`translate(${(C.x*4).toFixed(2)}px,${(C.y*3).toFixed(2)}px) scaleY(${V.blink<.5?.08:1})`;
  for(const b of this.brow)b.style.transform=`translateY(${(-6*C.o).toFixed(2)}px)`;
  for(const b of this.bob)b.style.transform=`translateY(${(-2.5+2.5*Math.cos(p*1.96)).toFixed(2)}px)`;
  this.wings.forEach((w,i)=>{w.style.transformOrigin=i?'160px 92px':'52px 92px';w.style.transform=`rotate(${((i?1:-1)*(-3.5+3.5*Math.cos(p*3.9)+9*C.up)).toFixed(2)}deg)`});
  for(const a of this.arm){a.style.transformOrigin='154px 126px';a.style.transform=`rotate(${(-6+8*Math.sin(p*2.4)-12*C.up).toFixed(2)}deg)`}
  this.svg.style.transform=`translateY(${(-C.up*(V.hop??5)).toFixed(2)}%) scale(${(1-.03*C.up).toFixed(4)},${(1+.07*C.up).toFixed(4)})`}
 mouth(){const m=(this.C.o>.07?this.open:this.smile.length?this.smile:this.beak)[0].getBoundingClientRect();return[m.left+m.width/2,m.top+m.height/2]}
}
