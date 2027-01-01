import sys,os,json,numpy as np
S=__import__('os').environ.get('POCKET_WORK','work');FACE=os.environ.get('FACE','Light');FONT=os.environ.get('POCKET_ROOT','.')+f"/fonts/Pocket TTF - {dict(Light='small',Regular='medium',Bold='large')[FACE]}/PocketTTF-{FACE}.ttf"
wb,ab,seed=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);tag=sys.argv[4];sys.argv=['x',FONT];sys.path.insert(0,os.environ.get('POCKET_ROOT','.')+'/build')
import check;from check import *
from tokenizers import Tokenizer
B0=check.B;GR=int(os.environ.get('GR','0'));ONLY=os.environ.get('ONLY','');SKIP=os.environ.get('SKIP','');NS=int(os.environ.get('NS','40'))
wasm=open(S+'/q/engine.wasm','rb').read();cf=H['cfg']
def names():
    n=['emb']+(['prj'] if cf[10] else [])+['bos','std','mean','LATIN']
    for i in range(cf[2]):n+=['n1w','n1b','Q ip','Q op','n2w','n2b','Q l1','Q l2']
    n+=['onw','onb','Q zp','eosw','eosb','Q cw','cb','LATIN2','ib']
    for i in range(cf[8]):n+=['a','b','Q r2','c','Q r4','d','Q r6','e']
    return n+['Q fa','fab','LATOUT','flb']
NM=names()
def quant(W,b):   # per row, the scale with the least squared error
    if b==1:return np.sign(W+1e-12)*np.abs(W).mean(1,keepdims=True)
    L=2**(b-1)-1;mx=np.abs(W).max(1,keepdims=True)+1e-12;best=np.full((len(W),1),1e30);out=W*0
    for g in np.linspace(.15,1,60):
        s=mx*g/L;q=np.clip(np.rint(W/s),-L,L)*s;e=((q-W)**2).sum(1,keepdims=True);out=np.where(e<best,q,out);best=np.minimum(e,best)
    return out
class E2(Eng):
    def __init__(s):
        e=wasmtime.Engine();s.st=wasmtime.Store(e);s.x=wasmtime.Instance(s.st,wasmtime.Module(e,wasm),[]).exports(s.st);s.m=s.x['memory'];ps=[];s.nq=0;s.err=[]
        for i,(r,c,k,o) in enumerate(H['t']):
            p=s.c('alloc',r*c*4+16);ps.append(p)
            if k:
                sc=np.frombuffer(B0[o:o+4*r],'<f4');W=np.frombuffer(B0[o+4*r:o+4*r+r*c],'i1').reshape(r,c)*sc[:,None]
                if i<len(NM) and NM[i][0]=='Q':
                    s.nq+=r*c
                    if (wb!=8) and (not ONLY or i in map(int,ONLY.split(','))) and not (SKIP and i in map(int,SKIP.split(','))):W2=quant(W.reshape(-1,GR),wb).reshape(W.shape) if GR and W.shape[1]%GR==0 else quant(W,wb);s.err.append(((W2-W)**2).sum()/(W**2).sum());W=W2
                s.m.write(s.st,W.astype('<f4').tobytes(),p)
            else:s.m.write(s.st,B0[o:o+4*r*c],p)
        s.c('init',s.up(np.array(cf,'<i4').tobytes()),s.up(np.array(ps,'<i4').tobytes()));s.c('setbits',ab)
T='''The little boat sailed far away over the quiet blue sea.|My grandmother always kept a jar of cookies on the top shelf.|I really want to see the mountains before winter comes.|Please close the door when you leave the house.|She was not angry, she was just very tired.|We found an old map under the kitchen floor.|The train to the city leaves in ten minutes.|He never told anyone what happened that night.|Can you believe that this is only a font?|There is a small garden behind the red house.|The children ran down the hill and laughed.|It was the best soup I have ever tasted.|You should call your brother before dinner.|The storm broke three windows and a big tree.|I think we are going to need more paper.|Nobody knows where the cat goes in the morning.|A good story does not need a happy ending.|The moon was bright enough to read a book.|They sold the car and bought two bicycles.|Do not forget to water the plants on Sunday.|The museum is closed, but the park is open.|He speaks slowly because he wants to be clear.|I heard a strange noise coming from the roof.|Every summer we drive to the ocean with friends.|This letter was written almost a hundred years ago.|The baker wakes up before everyone else in town.|My favorite color changes with the seasons.|If it rains tomorrow, we will stay at home.|The answer was hidden in the last chapter.|She plays the piano better than anyone I know.|Time moves faster when you are having fun.|The dog waited at the window all afternoon.|We need to finish this work before Friday.|A cold wind blew through the empty streets.|He opened the box and found nothing inside.|The teacher smiled and gave the book back.|I would love to learn how to paint.|Most people never notice the little bird.|The coffee is too hot to drink right now.|Tell me everything, and start from the beginning.'''.split('|')
def lv(v):return np.clip((20*np.log10(v+1e-6)+42)/30,0,1)
def cuts(A,env):
    T_,K=A.shape;E=np.log(A+.02);Q=np.full(K,-1e9);Q[0]=E[0,0];B=np.zeros((T_,K),bool)
    for t in range(1,T_):u=np.r_[-1e9,Q[:-1]];B[t]=u>Q;Q=np.maximum(Q,u)+E[t]
    at=[0]*K;k=K-1
    for t in range(T_-1,0,-1):
        if B[t,k]:at[k]=t*8;k-=1
    db=20*np.log10(env+1e-3)
    for k in range(1,K):i=np.arange(max(at[k-1]+2,at[k]-5),min(T_*8-1,at[k]+5)+1);at[k]=int(i[(db[i]+.5*np.abs(i-at[k])).argmin()]) if len(i) else at[k]
    return at+[T_*8]
def heights(env,at,ws):   # same recipe as site/letters.js
    WH=[];LH=[]
    for k,w in enumerate(ws):
        n=sum(c.isalpha() for c in w);a,b=at[k],max(at[k+1],at[k]+1);e=b
        l=lv(env[a:b])
        while e-a>5 and l[e-a-1]<.2:e-=1
        v=[l[int(j/24*(e-a)):max(int(j/24*(e-a))+1,int(np.ceil((j+1)/24*(e-a))))].mean() for j in range(24)]
        n=max(n,1);g=np.array([max(v[int(j/n*24):max(int(j/n*24)+1,int(np.ceil((j+1)/n*24)))]) for j in range(n)]);W=np.clip((np.sort(v)[::-1][:8].mean()-.3)/.67,0,1)**1.5
        p=np.r_[g[:1],g,g[-1:]];WH.append(W);LH.append(W*(.45+.55*((2*g+p[:-2]+p[2:])/4/max(.01,g.max()))**1.3))
    return WH,LH
if __name__=='__main__':
    e=E2();tk=Tokenizer.from_file(S+'/dl/english_2m_refl_2026-10/tokenizer.json');lp,buf,pp,ap=e.c('latp'),e.c('alloc',128),e.c('pcmp'),e.c('attp');al=H['align'];out=[]
    for si,text in enumerate(T[:NS]):
        ws=text.split();en=tk.encode(text);k=-1;wi=[]
        for t in en.tokens:k+=t.startswith('▁');wi.append(k)
        rng=np.random.default_rng(1000*seed+si);e.voice('anna');e.c('text',e.up(np.array(en.ids,'<i4').tobytes()),len(wi));last=bytes(128);eos=None;P=[];A=[]
        for i in range(100):
            e.m.write(e.st,last,buf);e.m.write(e.st,rng.normal(0,.3**.5,32).astype('<f4').tobytes(),lp);sc=e.c('frame',buf,int(i==0),1)
            if sc>-1 and eos is None and i>=6:eos=i
            if eos is not None and i>=eos+3:break
            l=np.nan_to_num(e.rd(lp,32));last=l.tobytes();A.append(np.bincount(wi,e.rd(ap+(al[0]*cf[1]+al[1])*2048,len(wi)),len(ws)));e.m.write(e.st,last,buf);e.c('decode',buf);P.append(e.rd(pp,1920).copy())
        pcm=np.concatenate(P);env=np.sqrt((pcm.reshape(-1,240)**2).mean(1));A=np.array(A);ok=len(A)>len(ws);at=cuts(A,env) if ok else [0]*(len(ws)+1);WH,LH=heights(env,at,ws)
        out.append(dict(T=len(P),eos=eos is not None,wh=[float(x) for x in WH],lh=[[float(y) for y in x] for x in LH],focus=float(A.max(1).mean())))
        if si==0:
            import soundfile as sf;sf.write(f'{S}/q/{tag}.wav',pcm,24000)
    json.dump(dict(nq=e.nq,err=float(np.mean(e.err)) if e.err else 0,words=[t.split() for t in T],r=out),open(f'{S}/q/{tag}.json','w'))
