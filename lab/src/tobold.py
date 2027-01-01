"""the Bold: heights from one network, widths from a second one, in one font. usage: tobold.py HEIGHTS WIDTHS OUT.ttf [debug]
Every character becomes J hidden zero-width slots + the letter. Slot j is the memory of reader j.
 1 backward: slot glyph in_j(c), next letter's slot holds memory s  -> b_j(c,s')           (reverse chaining rule: one table per s)
 2 forward:  slot glyph b_j(c,b), previous letter's slot holds memory s -> f_j(s',share)   (chaining rule: one table per s)
 3 sum:      shares are added from slot to slot: a(total)
 4 height:   letter after a(total) -> the letter drawn at that height
 5 width:    the width slots have their own total, which picks the narrow or wide shape of that letter"""
import sys,json,subprocess,unicodedata,itertools,os
name,wname,out=sys.argv[1:4];DEBUG='debug' in sys.argv;S=__import__('os').environ.get('POCKET_WORK','work');P=__import__('os').environ.get('POCKET_ROOT','.')
sizes=[json.load(open(f'{S}/t/d2/{q}.res'))['size'] for q in(name,wname)];sys.argv=['x',name,'fsm',sizes[0],'1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0])
from fontTools.ttLib import TTFont,newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._g_l_y_f import Glyph
from fontTools.varLib.instancer import instantiateVariableFont
CAL=[float(v) for v in os.environ.get('CAL','1.25,.54,1.36,-.06').split(',')];cal=lambda v,g,m:m+g*(v-m)   # gain and middle for all heights, then for all widths: gives the font the spread of one real reading
LEVELS=14;STRETCH=1500;TOPV=.95;WT=[-.29,-.14,0,.15,.3,.45,.6,.8,1];W0=WT.index(0);UT=[(2**t-1)/(.36 if t>0 else .18) for t in WT];   # WT: time per letter, in doublings. UT: the setting of the font's width axis that makes a letter exactly 2**t times as wide (its narrow end is -1)
WG=int(os.environ.get('WG','600'))
def tables(nm,sz):
    net=FSM(*map(int,sz.split('x')));net.load_state_dict(torch.load(f'{S}/t/d2/{nm}.pt'));net.eval();J,U=net.J,net.U;K=4**U;st=torch.tensor(list(itertools.product(range(4),repeat=U)),dtype=torch.float32)/3;num=lambda h:(torch.round(h*3).long()*torch.tensor([4**(U-1-i) for i in range(U)])).sum(-1).numpy();C=NC-1
    with torch.no_grad():
        e=net.e[:,1:];eB=e[:,:,None].expand(-1,-1,K,-1).reshape(J,C*K,-1);sB=st.repeat(C,1)[None].expand(J,-1,-1);TB=num(net.B(eB,sB)).reshape(J,C,K);TF=np.zeros((J,C,K,K),int);TO=np.zeros((J,C,K,K),int);z=torch.cat([eB,sB*2-1],-1)
        for s in range(K):f=net.F(z,st[s].expand(J,C*K,-1));TF[:,:,:,s]=num(f).reshape(J,C,K);TO[:,:,:,s]=torch.round(net.out(eB,sB,f)*32).numpy().reshape(J,C,K)
    return J,K,TB,TF,TO,int(round(float(net.c)*32))
(J1,K,B1,F1,O1,c1),(J2,K2,B2,F2,O2,c2)=tables(name,sizes[0]),tables(wname,sizes[1]);assert K==K2
C=NC-1;J=J1+J2;TB=np.concatenate([B1,B2]);TF=np.concatenate([F1,F2]);TO=np.concatenate([O1,O2]);wide=lambda j:j>=J1
# ---- letters
src=lambda wd:instantiateVariableFont(TTFont(P+'/site/PocketTTF-Letters.woff2'),{'wght':WG,'wdth':wd});F0=src(100);FN,FW=src(75),src(125)
for t in('GSUB','GPOS','GDEF','STAT','HVAR','avar','MVAR','prep','gasp','fvar'):
    if t in F0:del F0[t]
cm=F0.getBestCmap();gl=F0['glyf'];hm=F0['hmtx'];order=list(F0.getGlyphOrder())
js='var self=this,devicePixelRatio=1;'+open(P+'/site/letters.js').read().replace('return Object.assign(function draw','self.tall={glyph};return Object.assign(function draw')+"self.makeTall({getContext:function(){return{}},parentNode:{}});JSON.stringify(Object.fromEntries([...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?()'].map(c=>[c,self.tall.glyph(c).p.map(q=>{const o=[];for(let i=0;i<q.length;i+=7)o.push([q[i+1],q[i+2]]);return o}).flat()])))"
YM=json.loads(subprocess.run(['osascript','-l','JavaScript','-'],input=js,text=True,capture_output=True,check=True).stdout)
def ymap(ch):
    d=unicodedata.normalize('NFD',ch)[0];d={'ı':'i','ł':'l','Ł':'L','ø':'o','Ø':'O','ß':'b','æ':'a','œ':'o'}.get(d,d)
    if d not in YM:return None
    a=np.array(sorted(map(tuple,YM[d])));y,i=np.unique(a[:,0],return_index=True);m=np.maximum.accumulate(a[i,1]);return lambda v:np.interp(v,y,m)
glyphs={g:gl[g] for g in order};adv={g:tuple(hm[g]) for g in order};letters=[];char={}
for cp,g in cm.items():char.setdefault(g,chr(cp))
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from strokes import split,isy
gs=F0.getGlyphSet();gsN,gsW=FN.getGlyphSet(),FW.getGlyphSet();var={};wvar={}   # wvar[g][l][k]: letter g, height l, width k
def add(n,g,w,l=0):order.append(n);glyphs[n]=g;adv[n]=(w,l)
signs=[]
for g,ch in char.items():
    m=ymap(ch) if ch.isalpha() or ch in '!?()' else (lambda v:1.) if ch in '\'"‘’“”*' else None
    if m is None:continue
    rp=DecomposingRecordingPen(gs);gs[g].draw(rp);(letters if ch.isalpha() else signs).append(g);var[g]=[g]
    alt=[]
    for o in(gsN,gsW):q=DecomposingRecordingPen(o);o[g].draw(q);assert [(a,len(b)) for a,b in q.value]==[(a,len(b)) for a,b in rp.value];alt.append(q.value)
    if isy(ch):rp.value,*alt=split([rp.value,*alt])
    def draw(l,t):
        E=STRETCH*l/(LEVELS-1);pen=TTGlyphPen(None);A=alt[t>0];u=abs(t)
        for (op,a),(_,b) in zip(rp.value,A):getattr(pen,op)(*[(round(p[0]+u*(q[0]-p[0])),round(p[1]+u*(q[1]-p[1])+E*float(m(p[1])))) if p else None for p,q in zip(a,b)])
        z=pen.glyph();z.recalcBounds(None);aw=(FN if t<0 else FW)['hmtx'][g][0];return z,round(adv[g][0]+u*(aw-adv[g][0])),getattr(z,'xMin',0)
    if ch.isalpha():wvar[g]=[]
    for l in range(LEVELS):
        n=f'{g}.{l}' if l else g
        if l:z,w,b=draw(l,0);add(n,z,adv[g][0]+(l if DEBUG else 0),b);var[g].append(n)
        if ch.isalpha():
            V=[]
            for k,t in enumerate(WT):
                if k==W0:V.append(n);continue
                z,w,b=draw(l,UT[k]);q=f'{g}.{l}w{k}';add(q,z,adv[g][0]+l+100*((k-W0)%len(WT)) if DEBUG else w,b);V.append(q)
            wvar[g].append(V)
if DEBUG:   # letters at level 0..13 get wider by level, so a browser can be asked which level it chose
    pass
emp=lambda:Glyph()
inn=[[f'i{j}.{c}' for c in range(C)] for j in range(J)];bn=[[[f'b{j}.{s}.{c}' for s in range(K)] for c in range(C)] for j in range(J)]
for j in range(J):
    for n in inn[j]:add(n,emp(),0)
    for s in range(K):
        for c in range(C):add(bn[j][c][s],emp(),0)
pairs=[sorted({(int(a),int(b)) for a,b in zip(TF[j].ravel(),TO[j].ravel())}) for j in range(J)];fn=[{p:f'f{j}.{p[0]}.{p[1]}' for p in pairs[j]} for j in range(J)]
for j in range(J):
    for p in pairs[j]:add(fn[j][p],emp(),0)
def totals(js,c0):
    q=[pairs[j] for j in js];lo=c0+min(0,min(np.cumsum([min(o for _,o in x) for x in q])));hi=c0+max(0,max(np.cumsum([max(o for _,o in x) for x in q])));return sorted({o for x in q for _,o in x}),list(range(int(lo),int(hi)+1))
kinds=[('',range(J1),c1),('w',range(J1,J),c2)];SH={};TOT={}
for a,js,c0 in kinds:
    SH[a],TOT[a]=totals(js,c0)
    for o in SH[a]:add(f'{a}share.{o}',emp(),0)
    for v in TOT[a]:add(f'{a}sum.{v}',emp(),0)
tot=TOT['']
gid={g:i for i,g in enumerate(order)}
# ---- rules
def cov(gs_):c=ot.Coverage();c.glyphs=sorted(set(gs_),key=gid.get);return c
cc={}
def covc(key,f):
    if key not in cc:cc[key]=cov(f())
    return cc[key]
L=[]
def lookup(t,subs,ext=True):
    l=ot.Lookup();l.LookupFlag=0;l.LookupType=7 if ext else t;l.SubTable=[]
    for s in subs:
        if ext:x=ot.ExtensionSubst();x.Format=1;x.ExtensionLookupType=t;x.ExtSubTable=s;s=x
        l.SubTable.append(s)
    l.SubTableCount=len(l.SubTable);L.append(l);return len(L)-1
def single(m):s=ot.SingleSubst();s.mapping=m;return s
def chain(back,inp,look,ref):
    s=ot.ChainContextSubst();s.Format=3;s.BacktrackCoverage=back;s.InputCoverage=[inp];s.LookAheadCoverage=look;s.BacktrackGlyphCount=len(back);s.InputGlyphCount=1;s.LookAheadGlyphCount=len(look);r=ot.SubstLookupRecord();r.SequenceIndex=0;r.LookupListIndex=ref;s.SubstLookupRecord=[r];s.SubstCount=1;return s
main=list(char);anyslot=lambda j:covc(('any',j),lambda:inn[j]+[g for q in bn[j] for g in q]+list(fn[j].values()));lets=covc('main',lambda:main);run=[]
ms=ot.MultipleSubst();ms.mapping={g:[inn[j][cls(char[g])-1] for j in range(J)]+[g] for g in main};run.append(lookup(2,[ms]))
def between(j):   # what sits between slot j of one letter and slot j of the next, nearest first when looking ahead
    return [anyslot(k) for k in range(j+1,J)]+[lets]+[anyslot(k) for k in range(j)]
for j in range(J):
    subs=[]
    for s in list(range(K))+[None]:
        r=ot.ReverseChainSingleSubst();r.Format=1;r.Coverage=covc(('in',j),lambda:inn[j]);r.BacktrackCoverage=[];r.BacktrackGlyphCount=0;r.LookAheadCoverage=[] if s is None else between(j)+[covc(('bs',j,s),lambda:[bn[j][c][s] for c in range(C)])];r.LookAheadGlyphCount=len(r.LookAheadCoverage);r.Substitute=[bn[j][c][TB[j,c,s or 0]] for c in range(C)];r.GlyphCount=C;subs.append(r)
    run.append(lookup(8,subs))
nested=[]
for j in range(J):
    tb=[lookup(1,[single({bn[j][c][b]:fn[j][(int(TF[j,c,b,s]),int(TO[j,c,b,s]))] for c in range(C) for b in range(K)})]) for s in range(K)]
    byf={}
    for p in pairs[j]:byf.setdefault(p[0],[]).append(fn[j][p])
    ib=covc(('b',j),lambda:[g for q in bn[j] for g in q])
    # looking back: slots before j of this letter, the previous letter, its slots after j, then its slot j
    back=[anyslot(k) for k in range(j-1,-1,-1)]+[lets]+[anyslot(k) for k in range(J-1,j,-1)]
    run.append(('F',[chain(back+[cov(byf[s])],ib,[],tb[s]) for s in sorted(byf)]+[chain([],ib,[],tb[0])]))
run=[lookup(6,x[1]) if isinstance(x,tuple) else x for x in run]
run.append(lookup(1,[single({g:f"{'w' if wide(j) else ''}share.{p[1]}" for j in range(J) for p,g in fn[j].items()})]))
for a,js,c0 in kinds:
    T_,H_=TOT[a],SH[a];oc=cov([f'{a}share.{o}' for o in H_]);sm=lambda v:single({f'{a}share.{o}':f'{a}sum.{max(T_[0],min(T_[-1],v+o))}' for o in H_});first=lookup(1,[sm(c0)]);adds=[lookup(1,[sm(v)]) for v in T_]
    run.append(lookup(6,[chain([cov([f'{a}sum.{v}'])],oc,[],adds[i]) for i,v in enumerate(T_)]+[chain([],oc,[],first)]))
sums=lambda a:covc((a,'sums'),lambda:[f'{a}sum.{v}' for v in TOT[a]])
lev=lambda v:int(np.clip(np.floor(cal(v/32,*CAL[:2])/TOPV*(LEVELS-1)+.5),0,LEVELS-1));lk=covc('letters',lambda:letters);bl={}
for v in tot:bl.setdefault(lev(v),[]).append(f'sum.{v}')
sl={l:lookup(1,[single({g:var[g][l] for g in letters})]) for l in bl if l};run.append(lookup(6,[chain([sums('w')]*J2+[cov(bl[l])],lk,[],sl[l]) for l in sl]))
# signs like ' and ! follow the letter before them, or the one after
pv=lambda:[sums('w')]*J2+[sums('')]*J1;nx=lambda:[sums('')]*J1+[sums('w')]*J2;sg=covc('signs',lambda:signs);sl2={l:lookup(1,[single({g:var[g][l] for g in signs})]) for l in range(1,LEVELS)}
atl=lambda l:covc(('at',l),lambda:[var[g][l] for g in letters+signs])
run.append(lookup(6,[chain(pv()+[atl(l)],sg,[],sl2[l]) for l in sl2]))
low=covc('low',lambda:signs)   # still low: the sign opens a word, so it looks ahead
run.append(lookup(8,[(lambda r:(setattr(r,'Format',1),setattr(r,'Coverage',low),setattr(r,'BacktrackCoverage',[]),setattr(r,'BacktrackGlyphCount',0),setattr(r,'LookAheadCoverage',nx()+[atl(l)]),setattr(r,'LookAheadGlyphCount',J+1),setattr(r,'Substitute',[var[g][l] for g in sorted(signs,key=gid.get)]),setattr(r,'GlyphCount',len(signs)),r)[-1])(ot.ReverseChainSingleSubst()) for l in range(1,LEVELS)]))
# width, last: the total of the width slots, right before the letter
wl=lambda v:int(np.abs(np.array(WT)-cal(v/32,*CAL[2:])).argmin());bw={}
for v in TOT['w']:bw.setdefault(wl(v),[]).append(f'wsum.{v}')
al=covc('drawn',lambda:[g for q in letters for g in var[q]]);ws={k:lookup(1,[single({wvar[g][l][W0]:wvar[g][l][k] for g in letters for l in range(LEVELS)})]) for k in bw if k!=W0}
run.append(lookup(6,[chain([cov(bw[k])],al,[],ws[k]) for k in ws]))
# ---- put the font together
F0.setGlyphOrder(order);gl.glyphs=glyphs;gl.glyphOrder=order;hm.metrics=adv
G=ot.GSUB();G.Version=0x00010000;G.LookupList=ot.LookupList();G.LookupList.Lookup=L;G.LookupList.LookupCount=len(L)
fr=ot.FeatureRecord();fr.FeatureTag='calt';fr.Feature=ot.Feature();fr.Feature.FeatureParams=None;fr.Feature.LookupListIndex=sorted(run);fr.Feature.LookupCount=len(run);G.FeatureList=ot.FeatureList();G.FeatureList.FeatureRecord=[fr];G.FeatureList.FeatureCount=1
G.ScriptList=ot.ScriptList();G.ScriptList.ScriptRecord=[]
for tag in('DFLT','latn'):
    r=ot.ScriptRecord();r.ScriptTag=tag;r.Script=ot.Script();r.Script.LangSysRecord=[];r.Script.LangSysCount=0;d=ot.DefaultLangSys();d.LookupOrder=None;d.ReqFeatureIndex=0xFFFF;d.FeatureIndex=[0];d.FeatureCount=1;r.Script.DefaultLangSys=d;G.ScriptList.ScriptRecord.append(r)
t=newTable('GSUB');t.table=G;F0['GSUB']=t
asc=780+STRETCH;F0['hhea'].ascent=F0['OS/2'].sTypoAscender=F0['OS/2'].usWinAscent=asc;F0['hhea'].descent=F0['OS/2'].sTypoDescender=-236;F0['OS/2'].usWinDescent=236;F0['hhea'].lineGap=F0['OS/2'].sTypoLineGap=0;F0['post'].formatType=3
F0['name'].names=[];F0['OS/2'].usWeightClass=700;F0['OS/2'].fsSelection=F0['OS/2'].fsSelection&~0x40|0x20;F0['head'].macStyle|=1
for i,x in{0:'Letters: Copyright 2016 The Fredoka Project Authors, SIL OFL 1.1.',1:'Pocket TTF Tall',2:'Bold',3:'PocketTTF-Tall-Bold-0.3',4:'Pocket TTF Tall Bold',5:'Version 0.300',6:'PocketTTF-Tall-Bold',13:'This Font Software is licensed under the SIL Open Font License, Version 1.1.',14:'https://openfontlicense.org'}.items():F0['name'].setName(x,i,3,1,0x409)
if not DEBUG:   # black to green, climbing with the height. Apps without colour gradients draw the plain letter
    from fontTools.colorLib.builder import buildCOLR,buildCPAL
    from fontTools.ttLib.tables import otTables as o2
    top=.72*1000+STRETCH;line=dict(Extend='pad',ColorStop=[dict(StopOffset=0,PaletteIndex=0xFFFF,Alpha=1),dict(StopOffset=.3,PaletteIndex=0xFFFF,Alpha=1),dict(StopOffset=.62,PaletteIndex=0,Alpha=1),dict(StopOffset=1,PaletteIndex=1,Alpha=1)])
    grad=dict(Format=o2.PaintFormat.PaintLinearGradient,ColorLine=line,x0=0,y0=0,x1=0,y1=int(top),x2=1000,y2=0)
    F0['COLR']=buildCOLR({n:dict(Format=o2.PaintFormat.PaintGlyph,Glyph=n,Paint=grad) for g in letters+signs for n in (var[g][1:]+[x for V in wvar.get(g,[]) for x in V if x not in var[g]])},version=1,glyphMap=F0.getReverseGlyphMap());F0['CPAL']=buildCPAL([[(0x1f/255,0xae/255,0x7c/255,1),(0x39/255,0xf2/255,0xae/255,1)]])
F0.flavor=None;F0.save(out);print(name,'J',J1,'+',J2,'| glyphs',len(order),'| rules (lookups)',len(L),'| swaps',J*C*K+J*C*K*K,'| totals',len(tot),len(TOT['w']),'| GSUB %.2f MB, file %.2f MB'%(len(TTFont(out).reader['GSUB'])/1e6,os.path.getsize(out)/1e6))
