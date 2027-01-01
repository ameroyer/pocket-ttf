"""The vowel colours of Pocket TTF PocketPal: which vowel is heard on each letter when Pocket TTS reads. Steps, in this order:
 vowels.py teach SEED [STEPS]   a normal network (two-way GRU) learns from the recordings (rec_sounds.py, letters3.py). Run with seeds 1 and 2
 vowels.py label                the two networks label all training sentences; real recordings are mixed in where they exist
 vowels.py more SEED COUNT      the same for new sentences. Used: seeds 1 to 4, 25000 each
 tree.py vowels 16000 15        learns the decision tree from all the labels"""
import sys,os,json,glob,re
MODE=sys.argv[1] if __name__=='__main__' else '';ARG=[int(x) for x in sys.argv[2:]] if MODE else [];S=os.environ['POCKET_WORK']
sys.argv=['x','vowels','fsm','4x3','1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0]);exec(open(S+'/t/treelib.py').read())
GR8=[[i] for i in range(13)];VN='see big day bed cat hot cup go moon my out boy -'.split();NV=13   # the last one: no vowel on this letter
def loadv():
    d={}
    for f in glob.glob(S+'/t/vo/*.jsonl'):
        for l in open(f):
            if l.endswith('\n'):k,t,q,o=json.loads(l);d.setdefault((k,t),[]).append(o)
    return d
def tens(T):   # text -> class numbers; targets: share of each vowel, and of no vowel
    X=np.zeros((len(T),LM),int);Y=np.zeros((len(T),LM,NV),'f4');M=np.zeros((len(T),LM),'f4');W=np.full((len(T),LM),-1)
    for r,(t,tk) in enumerate(T):
        e=enc(t);X[r,1:len(e)+1]=e;p=0;Z=[np.array([x for w in o for x in w],float)[:,:13]/99 for o in tk];Z=np.mean(Z,0);k=0
        for wi,w in enumerate(t.split()):
            i=t.index(w,p);p=i+len(w)
            for j,c in enumerate(w):
                v=Z[k];k+=1
                if c.isalpha():g=np.array([v[q].sum() for q in GR8]);Y[r,i+j+1]=g/(g.sum()+1e-6);M[r,i+j+1]=1;W[r,i+j+1]=wi
    return [torch.tensor(z) for z in(X,Y,M,W)]
def predict(net,X):
    with torch.no_grad():return net(X).numpy()
def scorev(P,D):   # share of letters with the same colour as the real voice , and of words with the same main vowel
    Y,M,W=[z.numpy() for z in D[1:]];on=M>0;a=P.argmax(-1);b=Y.argmax(-1);let=((a==b)*M)[on].sum()/M[on].sum();ok=n=0;part=(np.take_along_axis(Y,a[...,None],-1)[...,0]*M)[on].sum()/M[on].sum()
    for r in range(len(a)):
        for w in range(W[r].max()+1):
            m=W[r]==w
            if m.any():
                sa=np.bincount(a[r][m],M[r][m],NV)[:-1];sa=sa.argmax() if sa.any() else 12;sb=np.bincount(b[r][m],M[r][m],NV)[:-1];sb=sb.argmax() if sb.any() else 12;ok+=sa==sb;n+=1
    return let,ok/max(n,1),part
class T(nn.Module):
    def __init__(s,H=160):super().__init__();s.e=nn.Embedding(NC,48);s.r=nn.GRU(48,H,2,batch_first=True,bidirectional=True,dropout=.3);s.d=nn.Dropout(.3);s.o=nn.Linear(2*H,NV)
    def forward(s,X):return s.o(s.d(s.r(s.d(s.e(X)))[0]))
def ask(X):   # what the two teachers answer together
    N=[]
    for s_ in(1,2):n=T();n.load_state_dict(torch.load(f'{S}/t/d2/teacher{s_}.pt'));n.eval();N.append(n)
    o=[]
    with torch.no_grad():
        for i in range(0,len(X),256):o.append(sum(F.softmax(n(X[i:i+256]),-1) for n in N).numpy()/len(N))
    return np.concatenate(o)
def places(T_):   # sentences -> class numbers, and where the letters are; shortest sentences first
    X=np.zeros((len(T_),LM),int);al=np.zeros((len(T_),LM),'f4')
    for r,t in enumerate(T_):e=enc(t);X[r,1:len(e)+1]=e;al[r,1:len(e)+1]=[c.isalpha() for c in t]
    o=np.argsort((X>0).sum(1));return o,X[o],al[o]
if MODE=='teach':
    sd=ARG[0];steps=(ARG+[1800])[1];torch.set_num_threads(2);torch.manual_seed(sd);np.random.seed(sd)
    D=loadv();ho={t for k,t in D if k!='train'};tr=[(t,o) for (k,t),o in D.items() if k=='train' and t not in ho];va=tens([(t,o) for (k,t),o in D.items() if k=='val']);te=tens([(t,o) for (k,t),o in D.items() if k=='test' and len(o)>1])
    X,Y,M,W=tens(tr);n=len(X);net=T();opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-2);ln=(X>0).sum(1).numpy();order=np.argsort(ln+np.random.normal(0,6,n));best=-1;t0=time.time()
    for it in range(steps):
        for g in opt.param_groups:g['lr']=3e-3*min(1,(it+1)/100)*(.5+.5*math.cos(math.pi*it/steps))+1e-6
        a=np.random.randint(0,n-48);i=torch.tensor(order[a:a+48].copy());L=min(LM,int((X[i]>0).nonzero()[:,1].max())+3);p=net(X[i,:L]);m=M[i,:L];l=(-(Y[i,:L]*F.log_softmax(p,-1)).sum(-1)*m).sum()/m.sum();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if (it+1)%(steps//8)==0:
            net.eval();v=scorev(predict(net,va[0]),va);net.train()
            if v[0]>best:best=v[0];torch.save(net.state_dict(),f'{S}/t/d2/teacher{sd}.pt')
            print(it+1,'%.3f'%l.item(),[round(float(x),3) for x in v],'%ds'%(time.time()-t0),flush=True)
    net.load_state_dict(torch.load(f'{S}/t/d2/teacher{sd}.pt'));net.eval();print('teacher test',[round(float(x),3) for x in scorev(predict(net,te[0]),te)],'sentences',n)
if MODE=='label':
    D=loadv();ho={t for k,t in D if k!='train'};T_=sorted({j[1] for j in json.load(open(S+'/t/jobs.json')) if j[0]=='train'}|{t for k,t in D if k=='train'}-ho);T_=[t for t in T_ if len(t)<LM-4 and t not in ho];te=tens([(t,o) for (k,t),o in D.items() if k=='test' and len(o)>1]);print('both teachers together, test',[round(float(z),3) for z in scorev(ask(te[0]),te)])
    o,X,al=places(T_);P=ask(torch.tensor(X));W=al*1.
    for r,k in enumerate(o):
        q=D.get(('train',T_[k]))
        if q:x,y,m,_=tens([(T_[k],q)]);m=m[0].numpy();on=m>0;P[r][on]=.5*P[r][on]+.5*y[0].numpy()[on];W[r][on]=m[on]
    np.savez(S+'/t/labels_0.npz',X=X.astype('u1'),Y=np.round(P*255).astype('u1'),M=W);print(len(T_),'sentences labelled')
def initials(r,T_,ho):   # some sentences get initials (BBC ...), as in the recordings. Never TTF or TTS
    R=json.load(open(S+'/t/initials.json'));A='ABCDEFGHIJKLMNOPQRSTUVWXYZ';C=[c for c in A if c not in 'AEIOU'];o=[]
    for t in T_:
        if r.random()<.12:
            w=t.split();i=r.randrange(len(w));x=r.choice(R['pool']) if r.random()<.4 else ''.join(r.choice(C if r.random()<.8 else A) for _ in range(r.choice([2,3,3,3,4])))
            if x not in R['hold']:w[i]=x+re.search(r"[^\w']*$",w[i])[0];t=' '.join(w[max(0,i-2):i+3]) if r.random()<.3 else ' '.join(w)
        o.append(t)
    return o
if MODE=='more':
    import sents2,random;sd,cnt=ARG;r=random.Random(sd);ho={t for k,t in loadv() if k!='train'};import words;T_=[t for t in sents2.make(cnt*2//3,500000+sd)+words.mix(r,words.known,max(1,cnt*5//3//len(words.known)),.5) if t not in ho];T_=[(' '.join(w.upper() if r.random()<.15 else w for w in t.split()) if r.random()<.1 else t) for t in T_];import everyday;T_=[t for t in everyday.mix(r,cnt) if t not in ho] if sd>4 else T_;T_=initials(r,T_,ho);T_=[t for t in T_ if len(t)<LM-4]
    _,X,al=places(T_);np.savez(f'{S}/t/labels_{sd}.npz',X=X.astype('u1'),Y=np.round(ask(torch.tensor(X))*255).astype('u1'),M=al*1.);print(sd,len(T_),'sentences labelled')
