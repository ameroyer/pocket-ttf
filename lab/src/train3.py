"""The width network: how slowly each word is said, learned from the real voice's timing. usage: train3.py NAME SIZE STEPS SEED   (SIZE=JxU, see train2.py)
Target: log2(time spent on the word / usual time for a word of that length), the same for all letters of the word, held between -1 and 1.8 as in the demo."""
import sys
_a=sys.argv[1:];sys.argv=['x',_a[0],'fsm']+_a[1:];exec(open(__import__('os').environ.get('POCKET_WORK','work')+'/t/train2.py').read().split("if __name__=='__main__'")[0])
rd=lambda k:[r for f in sorted(glob.glob(f'{S}/t/d3/{k}_*.json')) for r in json.load(open(f))]
cnt=lambda w:sum(c.isalnum() for c in w)
def pace(rows):   # least absolute error in log time, on all training words
    n=np.array([cnt(w) for r in rows for w in r[0].split()]);d=np.array([x for r in rows for x in r[2]],float);k=(n>0)&(d>10);n,d=n[k],d[k];best=(9,)
    for a in range(0,125,5):
        for b in range(15,71):best=min(best,(float(np.abs(np.log(d/(a+b*n))).mean()),a,b))
    return best
rel=lambda d,w,p:float(np.clip(np.log2(max(d,10)/(p[1]+p[2]*max(1,cnt(w)))),-1,1.8))
def rows3(R_,p):
    d={}
    for r in R_:d.setdefault(r[0],[]).append([rel(x,w,p) for x,w in zip(r[2],r[0].split())])
    return [(t,[[float(np.mean(v))]*len(w) for v,w in zip(zip(*L),t.split())]) for t,L in d.items()],d
def score3(net,D):
    net.eval()
    with torch.no_grad():P=net(D[0]).numpy()
    net.train();Y,M,W=[z.numpy() for z in D[1:]];a=[];b=[];sp=[];key=[]
    for r in range(len(P)):
        for w in range(int(W[r].max())+1):
            m=W[r]==w
            if m.any():a.append(P[r][m].mean());b.append(Y[r][m].mean());sp.append(np.ptp(P[r][m]));key.append((r,w))
    a,b=np.array(a),np.array(b);return corr(a,b),float(abs(a-b).mean()),float(np.mean(sp)),a,b,key
if __name__=='__main__':
    import sents2;tr=rd('train');p=(0,65,46);   # pace(tr) on the 10,000 plain sentences
    va,_=rows3(rd('val'),p);te,raw=rows3(rd('test'),p);ho={t for t,_ in va+te};rows,_=rows3([r for r in tr if r[0] not in ho],p);VA,TE=pack(va),pack(te);X,Y,M,W=pack(rows);n=len(X)
    ln_=torch.zeros_like(Y)   # every word counts the same, whatever its length
    for r in range(n):
        w=W[r];k=w>=0;ln_[r][k]=1/torch.bincount(w[k])[w[k]].float()
    net=build();net.c.data.fill_(0.);lr=float(os.environ.get('LR','4e-3'))
    if os.environ.get('WARM'):   # start from networks that did not know capitals: a capital begins as a copy of its small letter
        o=torch.load(f"{S}/t/d2/{os.environ['WARM']}.pt");k=o['e'].shape[1];o['e']=torch.cat([o['e'],o['e'][:,2:28]],1) if k<NC else o['e'];net.load_state_dict(o)
    opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=1e-3);best=(-1,);t0=time.time();ln=(X>0).sum(1).numpy();order=np.argsort(ln+np.random.default_rng(seed).normal(0,6,n));np.random.seed(seed)
    for it in range(steps):
        for g in opt.param_groups:g['lr']=lr*min(1,(it+1)/150)*(.5+.5*math.cos(math.pi*it/steps))+1e-6
        a=np.random.randint(0,n-64);i=torch.tensor(order[a:a+64].copy());L=min(LM,int((X[i]>0).nonzero()[:,1].max())+3);q=net(X[i,:L]);w=ln_[i,:L];l=(((q-Y[i,:L])**2)*w).sum()/w.sum();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if (it+1)%max(1,steps//10)==0:
            v=score3(net,VA)
            if v[0]>best[0]:best=(v[0],it+1);torch.save(net.state_dict(),f'{S}/t/d2/{name}.pt')
    net.load_state_dict(torch.load(f'{S}/t/d2/{name}.pt'));v=score3(net,VA);t=score3(net,TE)
    one=[];oth=[]   # one real reading against the average of the others
    for L in raw.values():
        A=np.array(L)
        for k in range(len(A)):
            if len(A)>1:one+=list(A[k]);oth+=list(np.delete(A,k,0).mean(0))
    json.dump(dict(name=name,arch='fsm',size=size,params=sum(q.numel() for q in net.parameters()),pace=p[1:],val=v[:3],test=t[:3],one=corr(one,oth),best=best[1],n=n),open(f'{S}/t/d2/{name}.res','w'))
    print('%-8s n=%d pace %s | val %.3f | TEST %.3f MAE %.2f, spread inside a word %.2f | one real reading %.3f | predictions %s real %s | %ds best@%d'%(name,n,p,v[0],t[0],t[1],t[2],corr(one,oth),np.round(np.percentile(t[3],[2,25,50,75,98]),2),np.round(np.percentile(t[4],[2,25,50,75,98]),2),time.time()-t0,best[1]),flush=True)
