"""Finds when each sound is spoken: a phoneme HMM learned on Anna's recordings, with the pronunciations of the CMU dictionary. Where the dictionary has several, the recording decides. usage: align3.py OUT.pkl [MAX]"""
import sys,glob,pickle,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from cmu import *
from path import best
PH='AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH SIL'.split();ID={p:i for i,p in enumerate(PH)};K=len(PH)*3;SIL=ID['SIL']
def graph(ws):
    st=[];wd=[];into=[];prev=[]
    def add(p,w,pre):
        for j in range(3):into.append([(x,0.) for x in pre] if j==0 else [(len(st)-1,0.)]);st.append(p*3+j);wd.append(w)
        return [len(st)-1]
    s0=add(SIL,-1,[]);start=[0];prev=s0
    for k,w in enumerate(ws):
        ends=[]
        for v in CMU[norm(w)][:4]:
            e=prev
            for q,p in enumerate(v):
                if q==0 and k==0:start.append(len(st))
                e=add(ID[p],k,e)
            ends+=e
        sl=add(SIL,-1,ends);prev=ends+sl
    n=len(st);a=np.full(n,-1e9);a[start]=0;b=np.full(n,-1e9);b[prev]=0;return np.array(st),np.array(wd),into,a,b
def work(a):
    x,g,M,V=a;s,_,into,st,en=g;iv=1/V;B=-.5*((x**2)@iv.T-2*x@(M*iv).T+(M**2*iv).sum(1)[None]+np.log(V).sum(1)[None]);return best(B[:,s],into,st,en)
def chunk(a):M,V,U=a;return [work((x,g,M,V)) for x,g in U]
if __name__=='__main__':
    U=[];t0=time.time();mx=int((sys.argv+['999999'])[2])
    for f in sorted(glob.glob('../ph/lat_*.pkl')):
        for kind,text,take,ws,at,L,LA,F in pickle.load(open(f,'rb')):
            if F is not None and kind=='train' and known(ws):U.append(dict(text=text,ws=ws,at=at,LA=LA,x=F.astype('f4')))
    U=U[:mx];a=np.vstack([u['x'] for u in U[::4]]);mu,sd=a.mean(0),a.std(0);E=[]
    for u in U:
        u['x']=(u['x']-mu)/sd;u['g']=graph(u['ws']);T=len(u['x']);r=np.zeros(T,'i4');b=[2*z for z in u['at']]+[T];s,w,_,_,_=u['g']
        for k,x in enumerate(u['ws']):
            i=np.flatnonzero(w==k)[:3*len(CMU[norm(x)][0])];n=min(b[k+1],T)-b[k]
            if n>0:r[b[k]:b[k]+n]=i[(np.arange(n)*len(i)/n).astype(int)]
        e=u['x'][:,0];r[e<np.quantile(e,.12)]=1;u['r']=r
    print(len(U),'sentences',len({norm(w) for u in U for w in u['ws']}),'words %.0fs'%(time.time()-t0),flush=True);C=[U[i:i+120] for i in range(0,len(U),120)]
    with ProcessPoolExecutor(6) as ex:
        for it in range(9):
            use=U if it>3 else U[::3];cs=C if it>=3 else C[::3] ;S=np.concatenate([u['g'][0][u['r']] for c in (C if it>3 else C[::3] if it else C) for u in c]);X=np.concatenate([u['x'] for c in (C if it>3 else C[::3] if it else C) for u in c])
            n=np.bincount(S,minlength=K);M=np.stack([np.bincount(S,X[:,d],K) for d in range(26)],1)/(n[:,None]+1e-9);V=np.maximum((np.stack([np.bincount(S,X[:,d]**2,K) for d in range(26)],1)+2)/(n[:,None]+2)-M**2,.06);l=0;z=0
            for c,R in zip(cs,ex.map(chunk,[(M,V,[(u['x'],u['g']) for u in c]) for c in cs])):
                for u,(r,v) in zip(c,R):u['r']=r;l+=v/len(r);z+=1
            print(it,'%.3f'%(l/z),'%.0fs'%(time.time()-t0),flush=True)
    for u in U:s,w,_,_,_=u['g'];u['ph']=np.stack([s[u['r']]//3,w[u['r']]],1)
    pickle.dump(dict(PH=PH,U=[{k:u[k] for k in('text','ws','at','LA','ph')} for u in U]),open(sys.argv[1],'wb'))
    c=collections.defaultdict(collections.Counter)
    for u in U:
        for k,w in enumerate(u['ws']):
            if norm(w) in('the','a','to','and','for','of','your','our','was'):p=u['ph'][u['ph'][:,1]==k,0];c[norm(w)][' '.join(PH[q] for q in p[np.r_[True,np.diff(p)!=0]])]+=1
    print({w:x.most_common(3) for w,x in c.items()})
