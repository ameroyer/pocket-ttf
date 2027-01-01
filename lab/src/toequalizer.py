"""Pocket TTF Equalizer: the letters stay as they are, with the lights of an old equalizer above and below them. usage: toequalizer.py HEIGHTS VOWELS OUT.ttf
 how many lights are on: how loud the letter is said, from the same network as Pocket TTF Tall (tofont.py). Their colour: the vowel heard, from the same tree as Pocket TTF PocketPal (tocolor.py)"""
import sys,json,subprocess,unicodedata,itertools,os
name,vname,out=sys.argv[1:4];S=__import__('os').environ.get('POCKET_WORK','work');P=__import__('os').environ.get('POCKET_ROOT','.')
size=json.load(open(f'{S}/t/d2/{name}.res'))['size'];sys.argv=['x',name,'fsm',size,'1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0])
from fontTools.ttLib import TTFont,newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables._g_l_y_f import Glyph,GlyphComponent
from fontTools.varLib.instancer import instantiateVariableFont
CAL=[float(v) for v in os.environ.get('CAL','1.25,.54,1.36,-.06').split(',')];cal=lambda v,g,m:m+g*(v-m)   # gain and middle for all heights, then for all widths: gives the font the spread of one real reading
LEVELS=14;LIGHTS=7;TOPV=.95   # 14 steps of loudness, two for each light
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
glyphs={g:gl[g] for g in order};adv={g:tuple(hm[g]) for g in order};letters=[];char={}
for cp,g in cm.items():char.setdefault(g,chr(cp))
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
gs=F0.getGlyphSet();var={};cvar={};colr={}
def add(n,g,w,l=0):order.append(n);glyphs[n]=g;adv[n]=(w,l)
# ---- the lights: rows of rounded bars as wide as the letter, above (from UP) and below (from DOWN)
VCOL=['3484f0','5cc6f0','9272f6','f670ba','ff665c','ff9636','f7c834','80ce52','24ba96','d040e0','b8743a','d4a5f5'];ON,OFF=12,13   # see big day bed cat hot cup go moon my out boy, then: on without a vowel, and off
BAR,STEP,UP,DOWN,SIDE,R_=92,126,800,-262,20,42
def bar(pen,x0,x1,y0):
    y1=y0+BAR;q=min(R_,(x1-x0)/2);k=q*.45;P=lambda *a:tuple(round(v) for v in a)
    pen.moveTo(P(x0+q,y0));pen.qCurveTo(P(x0+k*.6,y0+k*.6),P(x0,y0+q));pen.lineTo(P(x0,y1-q));pen.qCurveTo(P(x0+k*.6,y1-k*.6),P(x0+q,y1));pen.lineTo(P(x1-q,y1));pen.qCurveTo(P(x1-k*.6,y1-k*.6),P(x1,y1-q));pen.lineTo(P(x1,y0+q));pen.qCurveTo(P(x1-k*.6,y0+k*.6),P(x1-q,y0));pen.closePath()
def rows(pen,w,a,b):
    for i in range(a,b):bar(pen,SIDE,w-SIDE,UP+i*STEP);bar(pen,SIDE,w-SIDE,DOWN-i*STEP-BAR)
stack={}
def lights(w,a,b):   # lights a..b of a letter of width w; letters of the same width share them
    if (w,a,b) not in stack:pen=TTGlyphPen(None);rows(pen,w,a,b);n=f'led{w}.{a}.{b}';g=pen.glyph();g.recalcBounds(None);add(n,g,w,g.xMin);stack[w,a,b]=n
    return stack[w,a,b]
letters=[g for g,ch in char.items() if ch.isalpha()];fit={}
for g in letters:
    rp=DecomposingRecordingPen(gs);gs[g].draw(rp);w=adv[g][0];var[g]=[g];t=getattr(gl[g],'yMax',0)
    if t>790:   # capitals with an accent: a little shorter, to stay under the lights
        rp.value=[(op,tuple(p and (p[0],round(p[1]*790/t)) for p in a)) for op,a in rp.value];pen=TTGlyphPen(None);[getattr(pen,op)(*a) for op,a in rp.value];fit[g]=pen.glyph()
    for k in range(1,LIGHTS+1):
        pen=TTGlyphPen(None)
        for op,a in rp.value:getattr(pen,op)(*a)
        rows(pen,w,0,k);n=f'{g}.{k}';o=pen.glyph();o.recalcBounds(None);add(n,o,w,o.xMin);var[g].append(n)   # the outline is for programs without colour: the letter and the lights that are on
        off=[(lights(w,k,LIGHTS),OFF)] if k<LIGHTS else [];colr[n]=[(g,0xFFFF),(lights(w,0,k),ON)]+off;cvar[n]=[]
        for v in range(len(VCOL)):c=GlyphComponent();c.glyphName=n;c.x=c.y=0;c.flags=0x204;z=Glyph();z.numberOfContours=-1;z.components=[c];m=f'{n}:{v}';add(m,z,w,o.xMin);cvar[n].append(m);colr[m]=[(g,0xFFFF),(lights(w,0,k),v)]+off
glyphs.update(fit)   # after the loop: accented letters are drawn from the plain ones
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
sumany=covc('sums',lambda:[f'sum.{v}' for v in tot]);lev=lambda v:int(np.clip(np.floor(cal(v/32,*CAL[:2])/TOPV*(LEVELS-1)+.5),0,LEVELS-1))//2+1;lk=covc('letters',lambda:letters);bl={}
for v in tot:bl.setdefault(lev(v),[]).append(f'sum.{v}')
sl={k:lookup(1,[single({g:var[g][k] for g in letters})]) for k in bl};run.append(lookup(6,[chain([cov(bl[k])],lk,[],sl[k]) for k in sl]))
lit=covc('lit',lambda:[x for g in letters for x in var[g][1:]]);cs={v:lookup(1,[single({x:cvar[x][v] for g in letters for x in var[g][1:]})]) for v in range(NV)}
run.append(lookup(6,[chain([sumany]*J+[cov([col[v]])],lit,[],cs[v]) for v in range(NV)]))
# ---- put the font together
F0.setGlyphOrder(order);gl.glyphs=glyphs;gl.glyphOrder=order;hm.metrics=adv
G=ot.GSUB();G.Version=0x00010000;G.LookupList=ot.LookupList();G.LookupList.Lookup=L;G.LookupList.LookupCount=len(L)
fr=ot.FeatureRecord();fr.FeatureTag='calt';fr.Feature=ot.Feature();fr.Feature.FeatureParams=None;fr.Feature.LookupListIndex=sorted(run);fr.Feature.LookupCount=len(run);G.FeatureList=ot.FeatureList();G.FeatureList.FeatureRecord=[fr];G.FeatureList.FeatureCount=1
G.ScriptList=ot.ScriptList();G.ScriptList.ScriptRecord=[]
for tag in('DFLT','latn'):
    r=ot.ScriptRecord();r.ScriptTag=tag;r.Script=ot.Script();r.Script.LangSysRecord=[];r.Script.LangSysCount=0;d=ot.DefaultLangSys();d.LookupOrder=None;d.ReqFeatureIndex=0xFFFF;d.FeatureIndex=[0];d.FeatureCount=1;r.Script.DefaultLangSys=d;G.ScriptList.ScriptRecord.append(r)
t=newTable('GSUB');t.table=G;F0['GSUB']=t
asc=UP+LIGHTS*STEP+20;desc=-DOWN+LIGHTS*STEP+20;F0['hhea'].ascent=F0['OS/2'].sTypoAscender=F0['OS/2'].usWinAscent=asc;F0['hhea'].descent=F0['OS/2'].sTypoDescender=-desc;F0['OS/2'].usWinDescent=desc;F0['hhea'].lineGap=F0['OS/2'].sTypoLineGap=0;F0['post'].formatType=3
F0['name'].names=[];F0['OS/2'].usWeightClass=400
for i,x in{0:'Letters: Copyright 2016 The Fredoka Project Authors, SIL OFL 1.1.',1:'Pocket TTF Equalizer',2:'Regular',3:'PocketTTF-equalizer-0.1',4:'Pocket TTF Equalizer',5:'Version 0.100',6:'PocketTTF-equalizer',13:'This Font Software is licensed under the SIL Open Font License, Version 1.1.',14:'https://openfontlicense.org'}.items():F0['name'].setName(x,i,3,1,0x409)
from fontTools.colorLib.builder import buildCOLR,buildCPAL
rgb=lambda h:tuple(int(h[i:i+2],16)/255 for i in(0,2,4))+(1,)
F0['COLR']=buildCOLR(colr,version=0,glyphMap=F0.getReverseGlyphMap());F0['CPAL']=buildCPAL([[rgb(h) for h in VCOL]+[rgb('a3abb0'),rgb('8a9298')[:3]+(.2,)]])
json.dump(order,open(out+'.names.json','w'))
F0.cfg["fontTools.ttLib.tables.otBase:USE_HARFBUZZ_REPACKER"]=False;import time;t9=time.time();F0.flavor=None;F0.save(out);print("packing %.0fs"%(time.time()-t9));print(name,vname,'| tree levels',len(LV),'widest',wid,'questions',sum(z[0]=='ask' for q in LV for z in q),'| glyphs',len(order),'| rules (lookups)',len(L),'| totals',len(tot),'| GSUB %.2f MB, file %.2f MB'%(len(TTFont(out).reader['GSUB'])/1e6,os.path.getsize(out)/1e6))
