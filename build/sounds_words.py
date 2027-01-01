"""usage: sounds_words.py ALIGNED.npz RAW0.npz ... : which attention heads, read as one best path through the words, follow the voice"""
import sys,numpy as np
d=np.load(sys.argv[1]);P=[np.load(p) for p in sys.argv[2:]];n=int(P[0]['n']);U=[]
for k in np.unique(d['s']):
    m=d['s']==k;a=P[k//n][f'a{k%n}'];assert len(a)==m.sum();U.append((a,d['wd'][m].ravel()))
def path(E):
    """E[t,word] log evidence -> monotone path, one word at a time"""
    T,K=E.shape;D=np.full(K,-1e9);D[0]=E[0,0];B=np.zeros((T,K),bool)
    for t in range(1,T):
        up=np.r_[-1e9,D[:-1]];B[t]=up>D;D=np.maximum(D,up)+E[t]
    r=np.zeros(T,int);j=K-1
    for t in range(T-1,-1,-1):r[t]=j;j-=B[t,j]
    return r
def score(heads,lag,U=U,eps=.02):
    ok=t=0
    for a,b in U:
        if len(a)<a.shape[2]:continue
        r=path(np.log(a[:,heads].mean(1)+eps));q=np.r_[np.zeros(lag,int),np.repeat(r,16)][:len(b)];g=b>=0;ok+=(q[g]==b[g]).sum();t+=g.sum()
    return 100*ok/t
H=U[0][0].shape[1];small=U[::6];one=sorted(((max((score([h],l,small),l) for l in(0,8,16,24)),h) for h in range(H)),reverse=True)[:6];print('single heads',[(h,l,round(s,1)) for (s,l),h in one])
best=(0,);pick=[]
for _ in range(4):
    c=max(((max((score(pick+[h],l,small),l) for l in(0,8,16)),h) for (_,h) in one if h not in pick));
    if c[0][0]<=best[0]+.2:break
    best=c[0];pick.append(c[1])
print('picked heads',pick,'lags',{l*5:round(score(pick,l),1) for l in(0,4,8,12,16,20,24)})
