"""Pocket TTF Tall with vowel colours and a PocketPal at the end of the text. usage: tocolor.py HEIGHTS VOWELS OUT.ttf [debug]
 1 colours: every character gets a hidden slot that walks down the learned tree (tree.py), one lookup per level: "is the letter 2 places later one of these?"
   It ends on one of 12 colour slots, or on "no vowel" (the letter keeps the colour of the text).
 2 heights: the same network as Pocket TTF Tall, as in tofont.py
 3 the letter is drawn at its height, in its colour; the last character of the text also gets a PocketPal: mouth = vowel (shape) and height (opening) of that letter"""
import sys,json,subprocess,unicodedata,itertools,os
name,vname,out=sys.argv[1:4];DEBUG='debug' in sys.argv;S=__import__('os').environ.get('POCKET_WORK','work');P=__import__('os').environ.get('POCKET_ROOT','.')
size=json.load(open(f'{S}/t/d2/{name}.res'))['size'];sys.argv=['x',name,'fsm',size,'1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0])
from fontTools.ttLib import TTFont,newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._g_l_y_f import Glyph
from fontTools.varLib.instancer import instantiateVariableFont
CAL=[float(v) for v in os.environ.get('CAL','1.25,.54,1.36,-.06').split(',')];cal=lambda v,g,m:m+g*(v-m)   # gain and middle for all heights, then for all widths: gives the font the spread of one real reading
LEVELS=14;STRETCH=1500;TOPV=.95
net=build()
if os.path.exists(f'{S}/t/d2/{name}.pt'):net.load_state_dict(torch.load(f'{S}/t/d2/{name}.pt'))
net.eval();J,U=net.J,net.U;K=4**U;st=torch.tensor(list(itertools.product(range(4),repeat=U)),dtype=torch.float32)/3;num=lambda h:(torch.round(h*3).long()*torch.tensor([4**(U-1-i) for i in range(U)])).sum(-1).numpy()
C=NC-1   # classes 1..C
with torch.no_grad():
    e=net.e[:,1:];eB=e[:,:,None].expand(-1,-1,K,-1).reshape(J,C*K,-1);sB=st.repeat(C,1)[None].expand(J,-1,-1);TB=num(net.B(eB,sB)).reshape(J,C,K)      # [j,c,s]->b
    TF=np.zeros((J,C,K,K),int);TO=np.zeros((J,C,K,K),int)   # [j,c,b,s] -> f, share*32
    z=torch.cat([eB,sB*2-1],-1)
    for s in range(K):
        f=net.F(z,st[s].expand(J,C*K,-1));TF[:,:,:,s]=num(f).reshape(J,C,K);TO[:,:,:,s]=torch.round(net.out(eB,sB,f)*32).numpy().reshape(J,C,K)
exec(open(S+'/t/treelib.py').read());TR=load_tree(f'{S}/t/d2/{vname}.json');NV=12;J1=J;KS=[K]*J
# ---- letters
F0=instantiateVariableFont(TTFont(P+'/site/PocketTTF-Letters.woff2'),{'wght':600,'wdth':100}) if 'fvar' in TTFont(P+'/site/PocketTTF-Letters.woff2') else TTFont(P+'/site/PocketTTF-Letters.woff2')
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
gs=F0.getGlyphSet();var={}
def add(n,g,w,l=0):order.append(n);glyphs[n]=g;adv[n]=(w,l)
signs=[]
for g,ch in char.items():
    m=ymap(ch) if ch.isalpha() or ch in '!?()' else (lambda v:1.) if ch in '\'"‘’“”*' else None
    if m is None:continue
    rp=DecomposingRecordingPen(gs);gs[g].draw(rp);rp.value=split([rp.value])[0] if isy(ch) else rp.value;(letters if ch.isalpha() else signs).append(g);var[g]=[g]
    for l in range(1,LEVELS):
        E=STRETCH*l/(LEVELS-1);pen=TTGlyphPen(None)
        for op,a in rp.value:getattr(pen,op)(*[(p[0],p[1]+E*float(m(p[1]))) if p else None for p in a])
        n=f'{g}.{l}';add(n,pen.glyph(),adv[g][0]+(l if DEBUG else 0),adv[g][1]);var[g].append(n)
if DEBUG:   # letters at level 0..13 get wider by level, so a browser can be asked which level it chose
    pass
emp=lambda:Glyph()
inn=[[f'i{j}.{c}' for c in range(C)] for j in range(J)];bn=[[[f'b{j}.{s}.{c}' for s in range(KS[j])] for c in range(C)] for j in range(J)]
for j in range(J):
    for n in inn[j]:add(n,emp(),0)
    for s in range(KS[j]):
        for c in range(C):add(bn[j][c][s],emp(),0)
pairs=[sorted({(int(a),int(b)) for a,b in zip(TF[j].ravel(),TO[j].ravel())}) for j in range(J)];fn=[{p:f'f{j}.{p[0]}.{p[1]}' for p in pairs[j]} for j in range(J)]
for j in range(J):
    for p in pairs[j]:add(fn[j][p],emp(),0)
hp=pairs[:J1];sh=sorted({o for q in hp for _,o in q});c0=int(round(float(net.c)*32));lo,hi=-8,40;clip=lambda v:max(lo,min(hi,v))   # total in 1/32, held between -.25 and 1.25
# keep running totals unclipped in the middle: range wide enough for every order of adding
LO=c0+min(0,min(np.minimum.accumulate(np.cumsum([min(o for _,o in q) for q in hp]))));HI=c0+max(0,max(np.cumsum([max(o for _,o in q) for q in hp])));tot=list(range(int(LO),int(HI)+1));
for o in sh:add(f'share.{o}',emp(),0)
for v in tot:add(f'sum.{v}',emp(),0)
LV=levels(TR);wid=max(len(q) for q in LV);node=[[f'n{p}.{i}' for i in range(wid)] for p in(0,1)];col=[f'col.{v}' for v in range(NV+1)]   # slot glyphs: where a letter is in the tree, then its colour
for n in node[0]+node[1]+col:add(n,emp(),0)
exec(open(S+'/t/colorart.py').read())   # coloured letters and the PocketPals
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
main=list(char);colany=covc('colany',lambda:col);anyslot=lambda j:covc(('any',j),lambda:inn[j]+[g for q in bn[j] for g in q]+list(fn[j].values()));lets=covc('main',lambda:main);run=[]
chars={c:[g for g in main if cls(char[g])==c] for c in range(1,NC)};anyT=covc('anyT',lambda:node[0]+node[1]+col);setc={}
def charset(q):
    q=tuple(q)
    if q not in setc:setc[q]=cov([g for c in q for g in chars[c]])
    return setc[q]
gl_=lambda d,i:(col[LV[d][i][1]] if LV[d][i][0]=='leaf' else node[d%2][i]);m0=ot.MultipleSubst();m0.mapping={g:[gl_(0,0),g] for g in main};run.append(lookup(2,[m0]))
for d,lv_ in enumerate(LV):
    Q=[(i,z) for i,z in enumerate(lv_) if z[0]=='ask']
    if not Q:continue
    yes=lookup(1,[single({node[d%2][i]:gl_(d+1,z[3]) for i,z in Q})]);sub=[]
    for i,(_,o,st_,y,n) in Q:
        sub.append(chain([lets,anyT]*(-o-1)+[charset(st_)] if o<0 else [],cov([node[d%2][i]]),[lets,anyT]*o+[charset(st_)] if o>=0 else [],yes))
    run.append(lookup(6,sub));run.append(lookup(1,[single({node[d%2][i]:gl_(d+1,z[4]) for i,z in Q})]))
ms=ot.MultipleSubst();ms.mapping={g:[inn[j][cls(char[g])-1] for j in range(J)]+[g] for g in main};run.append(lookup(2,[ms]))
def between(j):   # what sits between slot j of one letter and slot j of the next, nearest first when looking ahead
    return [anyslot(k) for k in range(j+1,J)]+[lets,colany]+[anyslot(k) for k in range(j)]
for j in range(J):
    subs=[]
    for s in list(range(KS[j]))+[None]:
        r=ot.ReverseChainSingleSubst();r.Format=1;r.Coverage=covc(('in',j),lambda:inn[j]);r.BacktrackCoverage=[];r.BacktrackGlyphCount=0;r.LookAheadCoverage=[] if s is None else between(j)+[covc(('bs',j,s),lambda:[bn[j][c][s] for c in range(C)])];r.LookAheadGlyphCount=len(r.LookAheadCoverage);r.Substitute=[bn[j][c][TB[j][c,s or 0]] for c in range(C)];r.GlyphCount=C;subs.append(r)
    run.append(lookup(8,subs))
nested=[]
for j in range(J):
    tb=[lookup(1,[single({bn[j][c][b]:fn[j][(int(TF[j][c,b,s]),int(TO[j][c,b,s]))] for c in range(C) for b in range(KS[j])})]) for s in range(KS[j])]
    byf={}
    for p in pairs[j]:byf.setdefault(p[0],[]).append(fn[j][p])
    ib=covc(('b',j),lambda:[g for q in bn[j] for g in q])
    # looking back: slots before j of this letter, the previous letter, its slots after j, then its slot j
    back=[anyslot(k) for k in range(j-1,-1,-1)]+[colany,lets]+[anyslot(k) for k in range(J-1,j,-1)]
    run.append(('F',[chain(back+[cov(byf[s])],ib,[],tb[s]) for s in sorted(byf)]+[chain([],ib,[],tb[0])]))
run=[lookup(6,x[1]) if isinstance(x,tuple) else x for x in run]
run.append(lookup(1,[single({g:f'share.{p[1]}' for j in range(J) for p,g in fn[j].items()})]))
oc=covc('o',lambda:[f'share.{o}' for o in sh]);sm=lambda v:single({f'share.{o}':f'sum.{max(tot[0],min(tot[-1],v+o))}' for o in sh})
first=lookup(1,[sm(c0)]);adds=[lookup(1,[sm(v)]) for v in tot];run.append(lookup(6,[chain([cov([f'sum.{v}'])],oc,[],adds[i]) for i,v in enumerate(tot)]+[chain([],oc,[],first)]))
sumany=covc('sums',lambda:[f'sum.{v}' for v in tot]);lev=lambda v:int(np.clip(np.floor(cal(v/32,*CAL[:2])/TOPV*(LEVELS-1)+.5),0,LEVELS-1));lk=covc('letters',lambda:letters);bl={}
for v in tot:bl.setdefault(lev(v),[]).append(f'sum.{v}')
sl={l:lookup(1,[single({g:var[g][l] for g in letters})]) for l in bl if l};run.append(lookup(6,[chain([cov(bl[l])],lk,[],sl[l]) for l in sl]))
# signs like ' and ! follow the letter before them, or the one after
nx=lambda:[colany]+[sumany]*J;pv=lambda:[sumany]*J+[colany];sg=covc('signs',lambda:signs);sl2={l:lookup(1,[single({g:var[g][l] for g in signs})]) for l in range(1,LEVELS)}
atl=lambda l:covc(('at',l),lambda:[var[g][l] for g in letters+signs])
run.append(lookup(6,[chain(pv()+[atl(l)],sg,[],sl2[l]) for l in sl2]))
low=covc('low',lambda:signs)   # still low: the sign opens a word, so it looks ahead
run.append(lookup(8,[(lambda r:(setattr(r,'Format',1),setattr(r,'Coverage',low),setattr(r,'BacktrackCoverage',[]),setattr(r,'BacktrackGlyphCount',0),setattr(r,'LookAheadCoverage',nx()+[atl(l)]),setattr(r,'LookAheadGlyphCount',J+1),setattr(r,'Substitute',[var[g][l] for g in sorted(signs,key=gid.get)]),setattr(r,'GlyphCount',len(signs)),r)[-1])(ot.ReverseChainSingleSubst()) for l in range(1,LEVELS)]))
# colour: the last vote picks it. Signs after a letter take its colour
tall=covc('tall',lambda:[x for g in letters for x in var[g]]);tsig=covc('tsig',lambda:[x for g in signs for x in var[g]]+pts)
cs={v:lookup(1,[single({x:cvar[x][v] for x in [x for g in letters+signs for x in var[g]]+pts})]) for v in range(NV)}
run.append(lookup(6,[chain([sumany]*J+[cov([col[v]])],tall,[],cs[v]) for v in range(NV)]))
run.append(lookup(6,[chain(pv()+[cov([cvar[x][v] for x in [x for g in letters+signs for x in var[g]]+pts])],tsig,[],cs[v]) for v in range(NV)]))
# the PocketPal after the last character: mouth = vowel and height of that letter, closed (a smile) when no vowel is heard
last=[x for g in letters for x in var[g]];colored=[cvar[x][v] for x in [x for g in letters+signs for x in var[g]]+pts for v in range(NV)];every=list(dict.fromkeys(main+[x for g in letters+signs for x in var[g]]+colored))
pm={x:[x,quiet] for x in every}
for g in letters:
    for l,x in enumerate(var[g]):
        for v in range(NV):pm[cvar[x][v]]=[cvar[x][v],mouths[v][opening(l)]]
mp=[]
for q in range(0,len(every),4000):m=ot.MultipleSubst();m.mapping={x:pm[x] for x in sorted(every,key=gid.get)[q:q+4000]};mp.append(m)
pi=lookup(2,mp);ec=cov(every);stop=chain([],ec,[cov(every+col)],0);stop.SubstLookupRecord=[];stop.SubstCount=0
run.append(lookup(6,[stop,chain([],ec,[],pi)]))
# ---- put the font together
F0.setGlyphOrder(order);gl.glyphs=glyphs;gl.glyphOrder=order;hm.metrics=adv
G=ot.GSUB();G.Version=0x00010000;G.LookupList=ot.LookupList();G.LookupList.Lookup=L;G.LookupList.LookupCount=len(L)
fr=ot.FeatureRecord();fr.FeatureTag='calt';fr.Feature=ot.Feature();fr.Feature.FeatureParams=None;fr.Feature.LookupListIndex=sorted(run);fr.Feature.LookupCount=len(run);G.FeatureList=ot.FeatureList();G.FeatureList.FeatureRecord=[fr];G.FeatureList.FeatureCount=1
G.ScriptList=ot.ScriptList();G.ScriptList.ScriptRecord=[]
for tag in('DFLT','latn'):
    r=ot.ScriptRecord();r.ScriptTag=tag;r.Script=ot.Script();r.Script.LangSysRecord=[];r.Script.LangSysCount=0;d=ot.DefaultLangSys();d.LookupOrder=None;d.ReqFeatureIndex=0xFFFF;d.FeatureIndex=[0];d.FeatureCount=1;r.Script.DefaultLangSys=d;G.ScriptList.ScriptRecord.append(r)
t=newTable('GSUB');t.table=G;F0['GSUB']=t
asc=780+STRETCH;F0['hhea'].ascent=F0['OS/2'].sTypoAscender=F0['OS/2'].usWinAscent=asc;F0['hhea'].descent=F0['OS/2'].sTypoDescender=-236;F0['OS/2'].usWinDescent=236;F0['hhea'].lineGap=F0['OS/2'].sTypoLineGap=0;F0['post'].formatType=3
F0['name'].names=[];F0['OS/2'].usWeightClass=400
for i,x in{0:'Letters: Copyright 2016 The Fredoka Project Authors, SIL OFL 1.1.',1:'Pocket TTF PocketPal',2:'Regular',3:'PocketTTF-PocketPal-0.3',4:'Pocket TTF PocketPal',5:'Version 0.300',6:'PocketTTF-PocketPal',13:'This Font Software is licensed under the SIL Open Font License, Version 1.1.',14:'https://openfontlicense.org'}.items():F0['name'].setName(x,i,3,1,0x409)
from fontTools.colorLib.builder import buildCOLR,buildCPAL
rgb=lambda h:tuple(int(h[i:i+2],16)/255 for i in(0,2,4))+(1,)
F0['COLR']=buildCOLR(colr,version=0,glyphMap=F0.getReverseGlyphMap());F0['CPAL']=buildCPAL([[rgb(h) for h in VCOL]+[rgb(PA.COL[i]) for i in range(8)]])
json.dump(order,open(out+'.names.json','w'))
F0.cfg["fontTools.ttLib.tables.otBase:USE_HARFBUZZ_REPACKER"]=False;import time;t9=time.time();F0.flavor=None;F0.save(out);print("packing %.0fs"%(time.time()-t9));print(name,vname,'| tree levels',len(LV),'widest',wid,'questions',sum(z[0]=='ask' for q in LV for z in q),'| glyphs',len(order),'| rules (lookups)',len(L),'| totals',len(tot),'| GSUB %.2f MB, file %.2f MB'%(len(TTFont(out).reader['GSUB'])/1e6,os.path.getsize(out)/1e6))
