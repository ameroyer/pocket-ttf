"""usage: train2.py NAME ARCH SIZE STEPS SEED.  ARCH cnn: the 2-bit network as before, SIZE wide.
ARCH fsm: SIZE=JxU, J tracks, each a backward then a forward reader whose memory is U numbers of 2 bits: this shape turns exactly into font rules."""
import os,sys,json,glob,math,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
S=__import__('os').environ.get('POCKET_WORK','work');name,arch,size=sys.argv[1:4];steps,seed=int(sys.argv[4]),int(sys.argv[5]);torch.manual_seed(seed);torch.set_num_threads(1)
CH=" abcdefghijklmnopqrstuvwxyz.,?!'\"()-:;ABCDEFGHIJKLMNOPQRSTUVWXYZ";MAP={'—':'-','–':'-','“':'"','”':'"','‘':"'",'’':"'",'…':'.'};ix={c:i+1 for i,c in enumerate(CH)};NC=len(CH)+1;LM=136
import unicodedata
def cls(c):   # every character gets one of the known classes; 0 is only for "no text here"
    c=MAP.get(c,c);d=unicodedata.normalize('NFD',c)[0];d=d if d in ix else unicodedata.normalize('NFD',c.lower())[0]
    return ix[d] if d in ix else ix[' '] if c.isspace() else ix['n'] if c.isalnum() else ix['-']
enc=lambda t:[cls(c) for c in t]
def pack(rows):
    X=np.zeros((len(rows),LM),int);Y=np.zeros((len(rows),LM),'f4');M=np.zeros((len(rows),LM),bool);W=np.full((len(rows),LM),-1)
    for r,(t,lh) in enumerate(rows):
        e=enc(t);X[r,1:len(e)+1]=e;p=0
        for wi,wd in enumerate(t.split()):
            i=t.index(wd,p);p=i+len(wd);j=0
            for q,c in enumerate(wd):
                if c.isalpha():Y[r,i+q+1]=lh[wi][j];M[r,i+q+1]=1;W[r,i+q+1]=wi;j+=1
    return [torch.tensor(z) for z in(X,Y,M,W)]
def load(k):
    d={}
    for f in sorted(glob.glob(f'{S}/t/d2/{k}_*.json')):
        for t,_,_,lh in json.load(open(f)):d.setdefault(t,[]).append(lh)
    return [(t,[[float(np.mean([l[w][j] for l in L])) for j in range(len(L[0][w]))] for w in range(len(L[0]))]) for t,L in d.items()]
class R(torch.autograd.Function):
    @staticmethod
    def forward(c,x):return x.round()
    @staticmethod
    def backward(c,g):return g
def qw(w):a=w.abs().mean(-1,keepdim=True).detach()+1e-6;s=a*1.5;return s*R.apply((w/s).clamp(-1,1))
def qa(x):y=(x*.25+.5).clamp(0,1);return R.apply(y*3)/3
class Lin(nn.Linear):
    def forward(s,x):return F.linear(x,qw(s.weight),s.bias)
class Conv(nn.Conv1d):
    def forward(s,x):return F.conv1d(x,qw(s.weight.flatten(1)).view_as(s.weight),s.bias,1,s.padding,s.dilation)
class CNN(nn.Module):
    def __init__(s,H):
        super().__init__();s.e=nn.Embedding(NC,H);s.b0=nn.BatchNorm1d(H);s.c=nn.ModuleList();s.n=nn.ModuleList()
        for d in(1,1,2,4,8,4):s.c.append(Conv(H,H,3,padding=d,dilation=d));s.n.append(nn.BatchNorm1d(H))
        s.o=Lin(H,1)
    def forward(s,X):
        h=s.b0(s.e(X).transpose(1,2));x=qa(h)
        for c,n in zip(s.c,s.n):h=h*.7+n(c(x));x=qa(h)
        return s.o(x.transpose(1,2))[...,0]
class Cell(nn.Module):   # next memory = f(input, memory), any small function: in the font it becomes one table per track
    def __init__(s,J,I,U,H=48):
        super().__init__();p=lambda a,b:nn.Parameter(torch.randn(J,a,b)*(1/a)**.5);s.a=p(I+U,H);s.ab=nn.Parameter(torch.randn(J,1,H)*.3);s.b=p(H,U);s.bb=nn.Parameter(torch.zeros(J,1,U));s.g=p(H,U);s.gb=nn.Parameter(torch.zeros(J,1,U)-1.)
    def forward(s,x,h):   # J,B,I  J,B,U in 0..1
        z=torch.tanh(torch.baddbmm(s.ab,torch.cat([x,h*2-1],-1),s.a));n=torch.sigmoid(2*torch.baddbmm(s.bb,z,s.b));g=torch.sigmoid(2*torch.baddbmm(s.gb,z,s.g));return R.apply((h+g*(n-h))*3)/3
class FSM(nn.Module):
    def __init__(s,J,U):
        super().__init__();E=12;s.J,s.U=J,U;s.e=nn.Parameter(torch.randn(J,NC,E)*.6);s.B=Cell(J,E,U);s.F=Cell(J,E+U,U);s.o1=nn.Parameter(torch.randn(J,E+2*U,32)*.2);s.o1b=nn.Parameter(torch.randn(J,1,32)*.3);s.o2=nn.Parameter(torch.randn(J,32,1)*.1);s.c=nn.Parameter(torch.tensor(.5))
    def parts(s,X):
        J=s.J;e=s.e[:,X];n=X.shape[1];on=(X>0).float()[None,:,:,None];h=e.new_zeros(J,len(X),s.U);b=[0]*n;f=[0]*n   # e: J,B,T,E
        for t in range(n-1,-1,-1):h=b[t]=s.B(e[:,:,t],h)*on[:,:,t]
        b=torch.stack(b,2);z=torch.cat([e,b*2-1],-1);h=h*0
        for t in range(n):h=f[t]=s.F(z[:,:,t],h)*on[:,:,t]
        return e,b,torch.stack(f,2)
    def out(s,e,b,f):   # each track adds its share, rounded to 1/32 so the font can count it
        z=torch.cat([e,b*2-1,f*2-1],-1);q=z.shape;y=torch.bmm(torch.tanh(torch.baddbmm(s.o1b,z.reshape(s.J,-1,q[-1]),s.o1)),s.o2).reshape(q[:-1]);return R.apply(y*32)/32
    def forward(s,X):return s.out(*s.parts(X)).sum(0)+s.c
corr=lambda a,b:float(np.corrcoef(a,b)[0,1])
def score(net,D,sel=None):
    net.eval()
    with torch.no_grad():P=net(D[0]).numpy()
    net.train();Y,M,W=[z.numpy() for z in D[1:]];a=[];b=[]
    for r in range(len(P)) if sel is None else sel:
        for w in range(int(W[r].max())+1):
            m=W[r]==w
            if m.any():a.append(P[r][m].max());b.append(Y[r][m].max())
    a,b=np.array(a),np.array(b);return corr(a,b),float(abs(a-b).mean()),P
def build():
    if arch=='cnn':return CNN(int(size))
    return FSM(*map(int,size.split('x')))
if __name__=='__main__':
    import sents2;va=pack(load('val'));tr_=load('test');te=pack(tr_);txt=[t for t,_ in tr_];ho=set(txt)|set(sents2.VAL);kind=[sents2.KIND[sents2.TEST.index(t)] if t in sents2.TEST else 'plain' for t in txt]
    rows=[r for r in load('train') if r[0] not in ho];X,Y,M,W=pack(rows);n=len(X);net=build();lr=3e-3 if arch=='cnn' else float(os.environ.get('LR','4e-3'))
    if os.environ.get('WARM'):   # start from networks that did not know capitals: a capital begins as a copy of its small letter
        o=torch.load(f"{S}/t/d2/{os.environ['WARM']}.pt");k=o['e'].shape[1];o['e']=torch.cat([o['e'],o['e'][:,2:28]],1) if k<NC else o['e'];net.load_state_dict(o)
    opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=1e-3);best=(-1,);t0=time.time();ln=(X>0).sum(1).numpy()
    order=np.argsort(ln+np.random.default_rng(seed).normal(0,6,n))   # batches of similar length waste less time
    for it in range(steps):
        for g in opt.param_groups:g['lr']=lr*min(1,(it+1)/150)*(.5+.5*math.cos(math.pi*it/steps))+1e-6
        a=np.random.randint(0,n-64);i=torch.tensor(order[a:a+64].copy());L=min(LM,int((X[i]>0).nonzero()[:,1].max())+3);x=X[i,:L];m=M[i,:L];p=net(x);l=((p-Y[i,:L])**2)[m].mean();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if (it+1)%max(1,steps//10)==0:
            v=score(net,va)
            if v[0]>best[0]:best=(v[0],it+1);torch.save(net.state_dict(),f'{S}/t/d2/{name}.pt')
    net.load_state_dict(torch.load(f'{S}/t/d2/{name}.pt'));v=score(net,va);t=score(net,te);np.save(f'{S}/t/d2/{name}_test.npy',t[2]);pc={k:round(score(net,te,[i for i,q in enumerate(kind) if q==k])[0],2) for k in dict.fromkeys(kind)}
    par=sum(p.numel() for p in net.parameters());json.dump(dict(name=name,arch=arch,size=size,params=par,val=v[:2],test=t[:2],kinds=pc,best=best[1]),open(f'{S}/t/d2/{name}.res','w'))
    print('%-10s %6d params | val %.3f | TEST %.3f MAE %.3f | %s | %ds best@%d n=%d'%(name,par,v[0],t[0],t[1],pc,time.time()-t0,best[1],n),flush=True)
