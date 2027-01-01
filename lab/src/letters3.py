"""Which sound belongs to which letter. The reader says which of 39 sounds is heard every 20 ms; the letters of a sentence are laid along it, in order, so that letters in similar places get similar sounds.
Learned in turns: guess, lay out, count, lay out again. No spelling rules, and the dictionary is not used here. Neighbouring letters can share a sound. usage: letters3.py READER.pt OUT.jsonl [ROUNDS] [MAX]
Saves for each letter: how much of each of the twelve vowel colours and of no vowel is heard, weighed by loudness"""
import sys,os,glob,json,pickle,time,math,re,numpy as np
from concurrent.futures import ProcessPoolExecutor
from path import best
EPS=.01;CUT=(1-.4)/.4   # a letter has a colour when vowels are more than 40% of what is heard on it: the cut that agrees best with the dictionary
HURRY=float(os.environ.get('HURRY','1.2'));SUB=int(os.environ.get('SUB','2'))
def layout(a):   # every letter takes SUB steps of 10 ms; leaving earlier costs a little. Pauses only between words
    E,G,op=a;T,N=E.shape;n=N*SUB;B=np.repeat(E,SUB,1);into=[];pz={}
    for j in range(N):
        for s in range(SUB):into.append([(j*SUB+s-1,0.)] if s else [])
    st=np.full(n+int(op.sum())+1,-1e9,'f4');en=st.copy();k=n;cols=[]
    out=lambda j:[(j*SUB+s,-HURRY*(SUB-1-s)) for s in range(SUB)]
    for j in range(N):
        if op[j]:
            into.append(out(j-1) if j else []);into[j*SUB]=[(k,0.)]+(out(j-1) if j else [])
            if j==0:st[k]=0;st[0]=0
            k+=1
        else:into[j*SUB]=out(j-1)
    into.append(out(N-1));en[k]=0
    for x,c in out(N-1):en[x]=c
    B=np.hstack([B,np.repeat(G[:,None],k+1-n,1)]);r,_=best(B,into,st,en);return np.where(r<n,r//SUB,-1)
def main():
    import torch,torch.nn as nn,torch.nn.functional as F;A=sys.argv[:];torch.set_num_threads(4);torch.manual_seed(1);np.random.seed(1)
    from reader3 import R,read,PH,NC as NP;from cmu import VOW,GROUP
    net=R();net.load_state_dict(torch.load(A[1]));net.eval();U=[];seen=set();SIL=PH.index('SIL');mx=int((A+['9999999']*3)[4]);rounds=int((A+['7'])[3]) if len(A)>3 else 7;t0=time.time()
    sys.argv=['x','v','fsm','4x3','1','0'];g={'__name__':'q'};exec(open(os.environ['POCKET_WORK']+'/t/train2.py').read().split("if __name__=='__main__'")[0],g);enc,NC,LM=g['enc'],g['NC'],g['LM'];torch.set_num_threads(4)
    for f in sorted(glob.glob('../ph/lat_*.pkl')):
        if len(U)>=mx:break
        for kind,text,take,ws,at,L,LA,_ in pickle.load(open(f,'rb')):
            if (kind,text,take) in seen or len(text)>=LM-2:continue
            seen.add((kind,text,take));p=np.repeat(read(net,LA),2,0);T=min(len(p),len(L));pos=[];op=[];wi=[];i=0
            for w,x in enumerate(ws):
                i=text.index(x,i);f1=True
                for j,c in enumerate(x):
                    if c.isalpha():pos.append(i+j);op.append(f1);wi.append(w);f1=False
                i+=len(x)
            if not pos or len(pos)>=T:continue
            wi=np.array(wi);b=list(at)+[T];t=np.arange(T)[:,None];lo=np.array([b[w] for w in wi]);hi=np.array([b[w+1] for w in wi]);U.append(dict(k=kind,t=text,n=take,ws=ws,at=at,L=L[:T].astype('f4'),p=p[:T],pos=np.array(pos),op=np.array(op),wi=wi,e=np.array(enc(text)),win=(-.08*np.maximum(0,np.maximum(lo-10-t,t-hi-25)).clip(0,60)).astype('f4')))
    U=U[:mx];pi=np.concatenate([u['p'] for u in U[::5]]).mean(0);print(len(U),'readings %.0fs'%(time.time()-t0),flush=True)
    for u in U:
        b=list(u['at'])+[len(u['L'])];z=[]
        for w in range(len(u['ws'])):
            m=int((u['wi']==w).sum());a,e=b[w],max(b[w+1],b[w]+1);z+=[u['p'][min(int(a+(j+.5)/max(m,1)*(e-a))+5,len(u['p'])-1)] for j in range(m)]
        u['y']=np.array(z)
    class T_(nn.Module):
        def __init__(s,H=160):super().__init__();s.e=nn.Embedding(NC,48);s.r=nn.GRU(48,H,2,batch_first=True,bidirectional=True,dropout=.2);s.o=nn.Linear(2*H,NP)
        def forward(s,X):return s.o(s.r(s.e(X))[0])
    def pad(ix):
        m=max(len(U[i]['e']) for i in ix)+2;X=np.zeros((len(ix),m),int);Y=np.zeros((len(ix),m,NP),'f4');M=np.zeros((len(ix),m),'f4')
        for r,i in enumerate(ix):u=U[i];X[r,1:len(u['e'])+1]=u['e'];Y[r,u['pos']+1]=u['y'];M[r,u['pos']+1]=1
        return map(torch.tensor,(X,Y,M))
    ex=ProcessPoolExecutor(int(os.environ.get('CPU','5')));order=np.argsort([len(u['e']) for u in U]);net2=None;vi=np.array([PH.index(v) for v in VOW]);gi=np.array([GROUP[v] for v in VOW])
    def jobs(Q):
        for u,q in zip(U,Q):
            soft=u['L']<.2;E=np.log((u['p']/pi)@q.T+EPS)-1.*soft[:,None]+u['win'];yield E.astype('f4'),(np.log(u['p'][:,SIL]/pi[SIL]+EPS)+np.where(soft,0,-1.5)).astype('f4'),u['op']
    for it in range(rounds):
        if it<4:   # first one guess per letter, with its two neighbours from the third round on
            C={};N={};key=lambda u,x:(int(u['e'][x]),) if it<2 else (int(u['e'][x-1]) if x else 0,int(u['e'][x]),int(u['e'][x+1]) if x+1<len(u['e']) else 0)
            for u in U:
                for i,x in enumerate(u['pos']):k=key(u,x);C[k]=C.get(k,0)+u['y'][i];N[k]=N.get(k,0)+1
            Q=[np.array([(C[key(u,x)]+2*pi)/(N[key(u,x)]+2) for x in u['pos']]) for u in U]
        else:      # then a small network that sees the whole sentence
            net2=net2 or T_();st=700 if it==4 else 350;opt=torch.optim.AdamW(net2.parameters(),3e-3,weight_decay=.02);net2.train()
            for s in range(st):
                for g_ in opt.param_groups:g_['lr']=3e-3*min(1,(s+1)/50)*(.5+.5*math.cos(math.pi*s/st))+1e-5
                a=np.random.randint(0,max(1,len(U)-64));X,Y,M=pad(order[a:a+64]);l=(-(Y*F.log_softmax(net2(X),-1)).sum(-1)*M).sum()/M.sum();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net2.parameters(),1.);opt.step()
            net2.eval();Q=[None]*len(U)
            with torch.no_grad():
                for a in range(0,len(U),256):
                    ix=order[a:a+256];X,_,_=pad(ix);o=F.softmax(net2(X),-1).numpy()
                    for r,i in enumerate(ix):Q[i]=o[r,U[i]['pos']+1]
        for u,r in zip(U,ex.map(layout,jobs(Q),chunksize=32)):
            N=len(u['pos']);m=r>=0;j=r[m];lw=u['L'][m]+.05;y=np.zeros((N,NP));np.add.at(y,j,u['p'][m]*lw[:,None]);c=np.bincount(j,lw,N);n=np.bincount(j,minlength=N);u['y']=y/np.maximum(c,1e-6)[:,None];u['y'][n==0,SIL]=1;u['l']=np.bincount(j,u['L'][m],N)/np.maximum(n,1);u['d']=n
        v=collections_(U,vi);print('round',it,'letters that carry a vowel, %:',' '.join(f'{c}{100*a:.0f}' for c,a in v),'%.0fs'%(time.time()-t0),flush=True)
    if os.environ.get('DUMP'):   # what the demo needs: how often each letter, and each letter between its two neighbours, goes with each sound
        CH=g['CH'];ch=lambda k:CH[k-1] if k else '';o=[{},{},{}];n=[{},{},{}];at=lambda e,x:ch(e[x]) if 0<=x<len(e) else '^'
        for u in U:
            e=u['e']
            for i,x in enumerate(u['pos']):
                for z,k in enumerate((ch(e[x]),at(e,x-1)+at(e,x)+at(e,x+1),(at(e,x-2)+at(e,x-1)+at(e,x)+at(e,x+1)+at(e,x+2)).lower())):o[z][k]=o[z].get(k,0)+u['y'][i];n[z][k]=n[z].get(k,0)+1
        sp=lambda v,c:[[int(i),round(float(v[i]/c),3)] for i in np.flatnonzero(v/c>.012)]
        json.dump(dict(pi=[round(float(x),5) for x in pi],one={k:sp(v,n[0][k]) for k,v in o[0].items()},three={k:[n[1][k],sp(v,n[1][k])] for k,v in o[1].items() if n[1][k]>2},five={k:[n[2][k],sp(v,n[2][k])] for k,v in o[2].items() if n[2][k]>3}),open(os.environ['DUMP'],'w'),separators=(',',':'))
    with open(A[2],'w') as fo:
        for u in U:
            V=np.zeros((len(u['pos']),13));np.add.at(V.T,gi,u['y'][:,vi].T);v_=V[:,:12].sum(1).clip(0,1);b_=V[:,:12].argmax(1);v_=v_*CUT/(v_*CUT+1-v_);V[:]=0;V[np.arange(len(V)),b_]=v_;V[:,12]=1-v_;o=[];k=0
            for w in u['ws']:
                r=[]
                for c in w:
                    if c.isalpha():r.append([int(round(max(0,z)*99)) for z in V[k]]+[int(round(float(u['l'][k])*99))]);k+=1
                    else:r.append([0]*12+[99,0])
                o.append(r)
            fo.write(json.dumps([u['k'],u['t'],u['n'],o],ensure_ascii=False,separators=(',',':'))+'\n')
def collections_(U,vi):
    a={};b={}
    for u in U:
        for x,y in zip(u['pos'],u['y']):c=u['t'][x].lower();a[c]=a.get(c,0)+(y[vi].sum()>.5);b[c]=b.get(c,0)+1
    return sorted(((c,a[c]/b[c]) for c in b if c.isascii()),key=lambda z:-z[1])
if __name__=='__main__':main()
