"""A decision tree learned from Pocket TTS: which vowel is heard on a letter, from the letters around it. usage: tree.py NAME MAXLEAVES MINWEIGHT [KEEP]
Every question ("is the letter 2 places later one of these?") is chosen from the data: the offset and the set of letters that best separate the vowels. Saves the KEEP most useful questions (7000: more does not fit in a font)."""
import sys,heapq;nm,ML,MW,KEEP=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int((sys.argv+['7000'])[4]);from vowels import *
_d=[np.load(f) for f in sorted(glob.glob(S+'/t/labels_*.npz'))];d={k:np.concatenate([x[k] for x in _d]) for k in 'XYM'};OFF=[int(x) for x in os.environ.get('OFF','0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8,-8').split(',')];PADN=8;cm=CM.numpy();isc=np.isin(np.arange(NC),CAPS)
def feats(X):   # letters around each place; capitals count as small letters, but the tree can also ask whether one is a capital
    Z=np.pad(cm[X],((0,0),(PADN,PADN)));C_=np.pad(isc[X],((0,0),(PADN,PADN)));return np.stack([Z[:,PADN+o:PADN+o+X.shape[1]] for o in OFF]+[C_[:,PADN+o:PADN+o+X.shape[1]] for o in CAPO],-1).astype('u1')
X=d['X'].astype(int);M=d['M'];on=M>0;FE=feats(X)[on];w=M[on].astype('f8');Y=d['Y'][on].astype('f8');Y/=Y.sum(1,keepdims=True);YW=(Y*w[:,None]);n=len(w);t0=time.time();print(n,'letters')
FT=FE.T.copy();K8=np.arange(NV)
ent=lambda c:-(c*np.log(np.maximum(c,1e-12)/np.maximum(c.sum(-1,keepdims=True),1e-12))).sum(-1)
def best(idx):
    y=YW[idx];tot=y.sum(0);e0=ent(tot);b=(0,)
    if tot.sum()<2*MW:return b
    for q in range(len(OFF)+len(CAPO)):
        c=FT[q][idx].astype(np.int64);h=np.stack([np.bincount(c,y[:,k],NCV) for k in range(NV)],1);s=h.sum(1);u=np.nonzero(s>0)[0]
        if len(u)<2:continue
        p=h[u]/s[u,None];m=p-(tot/tot.sum());C=(m*s[u,None]).T@m;v=np.linalg.eigh(C)[1]
        for a in(-1,-2):
            o=u[np.argsort(m@v[:,a])];L=np.cumsum(h[o],0)[:-1];Rr=tot-L;g=e0-ent(L)-ent(Rr);g[(L.sum(1)<MW)|(Rr.sum(1)<MW)]=-1;i=int(g.argmax())
            if g[i]>b[0]:b=(float(g[i]),q,o[:i+1].copy())
    return b
nodes=[dict(p=YW.sum(0))];hp=[];
def push(i,idx):
    b=best(idx)
    if b[0]>0:heapq.heappush(hp,(-b[0],i,b,idx))
push(0,np.arange(n));leaves=1
D=loadv();va=tens([(t,o) for (k,t),o in D.items() if k=='val']);te=tens([(t,o) for (k,t),o in D.items() if k=='test' and len(o)>1])
def run(X):
    f=feats(X.numpy());B,T_,_=f.shape;f=f.reshape(B*T_,-1);at=np.zeros(B*T_,int);P=np.stack([z['p'] for z in nodes]);q=np.array([z.get('q',-1) for z in nodes]);yes=np.array([z.get('y',0) for z in nodes]);no=np.array([z.get('n',0) for z in nodes]);S_=np.zeros((len(nodes),NCV),bool)
    for i,z in enumerate(nodes):
        if 'q' in z:S_[i,z['s']]=True
    while True:
        g=q[at]>=0
        if not g.any():break
        j=np.nonzero(g)[0];a=at[j];at[j]=np.where(S_[a,f[j,q[a]]],yes[a],no[a])
    return P[at].reshape(B,T_,NV)
nxt=250
while hp and leaves<ML:
    _,i,b,idx=heapq.heappop(hp);_,q,s=b;m=np.isin(FT[q][idx],s);l,r=idx[m],idx[~m];nodes[i].update(q=q,s=s.tolist(),y=len(nodes),n=len(nodes)+1);nodes+=[dict(p=YW[l].sum(0)),dict(p=YW[r].sum(0))];push(nodes[i]['y'],l);push(nodes[i]['n'],r);leaves+=1
    if leaves>=nxt or leaves==ML:nxt*=2;print(nm,leaves,'leaves  val',[round(float(z),3) for z in scorev(run(va[0]),va)],'test',[round(float(z),3) for z in scorev(run(te[0]),te)],'%ds'%(time.time()-t0),flush=True)
cnt=lambda z:0 if z[0]=='leaf' else 1+cnt(z[3])+cnt(z[4])
MOST=int(os.environ.get('MOST','4700'))   # more questions than this do not fit in a font: the least useful go first
while True:
    z=prune(nodes,OFF,KEEP)
    if cnt(z)<=MOST:break
    KEEP=int(KEEP*.97)
print('questions',cnt(z),'from the first',KEEP,'splits');json.dump(z,open(f'{S}/t/d2/{nm}.json','w'),separators=(',',':'))
