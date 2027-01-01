"""The sound reader: from five latents in a row (400 ms) to the sound heard in each 20 ms of the middle one, all 39 sounds of the dictionary. usage: reader3.py ALIGNED.pkl OUT.pt [HOLD]
HOLD=1 leaves one word in six out of training, to see how it does on words it never heard."""
import sys,pickle,time,zlib,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from cmu import *
PH='AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH SIL'.split();NC=len(PH);W=2
def ctx(L):Z=np.pad(L,((W,W),(0,0)),mode='edge');return np.hstack([Z[i:i+len(L)] for i in range(2*W+1)]).astype('f4')
class R(nn.Module):
    def __init__(s,n=32*(2*W+1),h=384):super().__init__();s.register_buffer('m',torch.zeros(n));s.register_buffer('d',torch.ones(n));s.f=nn.Sequential(nn.Linear(n,h),nn.GELU(),nn.Dropout(.2),nn.Linear(h,h),nn.GELU(),nn.Dropout(.2),nn.Linear(h,4*NC))
    def forward(s,x):return s.f((x-s.m)/s.d).view(-1,4,NC)
def read(net,L):
    with torch.no_grad():return F.softmax(net(torch.tensor(ctx(np.asarray(L)))),-1).numpy().reshape(-1,NC)
if __name__=='__main__':
    torch.set_num_threads(4);d=pickle.load(open(sys.argv[1],'rb'));U=d['U'];HO=len(sys.argv)>3;torch.manual_seed(1);np.random.seed(1);held=lambda w:zlib.crc32(norm(w).encode())%6==0;X=[];Y=[];Tr=[];tok=[];off=0;t0=time.time()
    for k,u in enumerate(U):
        g,w=u['ph'][:,0],u['ph'][:,1];te=zlib.crc32(u['text'].encode())%12==0;n=min(len(g)//16,len(u['LA']));g=g[:n*16];w=w[:n*16];hw=np.array([held(x) for x in u['ws']]+[False]);X.append(ctx(u['LA'])[:n]);Y.append(np.eye(NC,dtype='f4')[g].reshape(n,4,4,NC).mean(2));Tr.append(np.zeros(n,bool) if te else ~hw[w].reshape(n,16).any(1) if HO else np.ones(n,bool))
        if te:
            e=np.flatnonzero(np.r_[True,(np.diff(g)!=0)|(np.diff(w)!=0),True])
            for a,b in zip(e[:-1],e[1:]):
                if PH[g[a]] in VOW and b-a>=6 and (not HO or hw[w[a]]):tok.append((off*4+a/4,off*4+b/4,PH[g[a]]))
        off+=n
    X,Y,Tr=torch.tensor(np.concatenate(X)),torch.tensor(np.concatenate(Y)),np.concatenate(Tr);f=Y[Tr].mean((0,1));wt=(1/f.clamp(1e-4))**.5;wt/=(wt*f).sum();net=R();net.m[:]=X[Tr].mean(0);net.d[:]=X[Tr].std(0)+1e-3;ix=np.flatnonzero(Tr);opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=.02);ST=4500
    for it in range(ST):
        for g in opt.param_groups:g['lr']=2e-3*min(1,(it+1)/100)*(.5+.5*np.cos(np.pi*it/ST))+1e-6
        i=torch.tensor(np.random.choice(ix,768));l=-(Y[i]*wt*F.log_softmax(net(X[i]),-1)).sum(-1).mean();opt.zero_grad();l.backward();opt.step()
    net.eval();Xt=X[~Tr]
    with torch.no_grad():Q=torch.cat([F.softmax(net(x),-1) for x in X.split(20000)]).numpy().reshape(-1,NC)
    y=Y.numpy()[~Tr].reshape(-1,NC);q=Q.reshape(-1,4,NC)[~Tr].reshape(-1,NC);m=y.max(1)>.9;vi=[PH.index(v) for v in VOW];G=[GROUP[v] for v in VOW];C=np.zeros((12,12));ok=0
    for a,b,v in tok:
        r=Q[int(a):max(int(a)+1,int(np.ceil(b)))][:,vi].sum(0);o=int(r.argmax());ok+=VOW[o]==v;c=np.bincount(G,r,12);C[GROUP[v],c.argmax()]+=1
    print('%.0fs'%(time.time()-t0),len(X),'frames',('words' if HO else 'sentences')+' never heard: all sounds %.0f%%, %d vowels: 15 sounds %.0f%%, 12 colours %.0f%%'%(100*(y[m].argmax(1)==q[m].argmax(1)).mean(),len(tok),100*ok/len(tok),100*np.trace(C)/C.sum()))
    print('       '+' '.join('%4s'%n for n in NAMES));[print('%5s '%n+' '.join('%4s'%('' if x<.5 else '%.0f'%x) for x in 100*C[i]/max(1,C[i].sum())),int(C[i].sum())) for i,n in enumerate(NAMES)];torch.save(net.state_dict(),sys.argv[2])
