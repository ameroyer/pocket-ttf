"""usage: sounds_align.py OUT.npz IN.npz... : finds when each phoneme is spoken (classic phoneme HMM trained on this audio, 5 ms steps)
OUT holds per 80 ms latent frame: latent, voice, sentence, attention word, and per 5 ms: phoneme and true word"""
import sys,numpy as np
from lexicon import LEX
HOP=120;SR=24000;PH=sorted({p for x in LEX.values() for p in x})+['SIL'];ST=3;ID={p:i for i,p in enumerate(PH)}
mel=lambda f:2595*np.log10(1+f/700);pts=700*(10**(np.linspace(mel(60),mel(8000),28)/2595)-1);fr=np.fft.rfftfreq(1024,1/SR)
FB=np.array([np.clip(np.minimum((fr-a)/(b-a),(c-fr)/(c-b)),0,None) for a,b,c in zip(pts,pts[1:],pts[2:])]);D=np.cos(np.pi*np.arange(13)[:,None]*(np.arange(26)+.5)/26)
def feat(y):
    n=len(y)//HOP;z=np.pad(y,(240,1024));X=np.stack([z[i*HOP:i*HOP+600]*np.hanning(600) for i in range(n)]);m=np.log(np.abs(np.fft.rfft(X,1024))**2@FB.T+1e-5)@D.T
    d=np.gradient(m,axis=0);return np.hstack([m,np.convolve(np.ones(1),1)*0+d*2])
U=[]
for vi,p in enumerate(sys.argv[2:]):
    d=np.load(p);F=[feat(d[f'p{i}']) for i in range(int(d['n']))];a=np.vstack(F);mu,sd=a.mean(0),a.std(0)
    for i,f in enumerate(F):U.append(dict(x=(f-mu)/sd,l=d[f'l{i}'],w=d[f'w{i}'],t=[str(q) for q in d[f't{i}']],v=vi,s=i))
for u in U:   # state chain; silences are skippable
    c=[(ID['SIL'],-1)]
    for k,w in enumerate(u['t']):c+=[(ID[p],k) for p in LEX[w]]+[(ID['SIL'],-1)]
    u['c']=c;u['st']=np.array([p*ST+j for p,_ in c for j in range(ST)]);u['sk']=np.array([p==ID['SIL'] for p,_ in c for j in range(ST)])
K=len(PH)*ST
def vit(u,M,Vr):
    x=u['x'];s=u['st'];n=len(s);T=len(x);B=-.5*(((x[:,None]-M[s][None])**2/Vr[s][None]).sum(2)+np.log(Vr[s]).sum(1)[None]);d=np.full(n,-1e18);d[0]=B[0,0];d[ST]=B[0,ST];bp=np.zeros((T,n),'i4');first=np.arange(n)%ST==0
    can=np.array([first[i] and i>=2*ST and u['sk'][i-1] for i in range(n)]);idx=np.arange(n)
    for t in range(1,T):
        a=d;b=np.r_[-1e18,d[:-1]];c=np.where(can,np.r_[np.full(ST+1,-1e18),d[:-ST-1]],-1e18);q=np.stack([a,b,c]);k=q.argmax(0);bp[t]=idx-np.array([0,1,ST+1])[k];d=q[k,idx]+B[t]
    j=n-1 if d[n-1]>d[n-1-ST] else n-1-ST;r=np.zeros(T,'i4')
    for t in range(T-1,-1,-1):r[t]=j;j=bp[t,j]
    return r,d.max()
# start: spread each word's phonemes evenly over its attention span
for u in U:
    T=len(u['x']);r=np.zeros(T,'i4');wf=np.repeat(u['w'],16)[:T];e=np.abs(u['x'][:,0]*0)
    for k in range(len(u['t'])):
        tt=np.where(wf==k)[0];ss=[i for i,(p,w) in enumerate(u['c']) for _ in range(ST) if w==k];st=[i*ST+j for i,(p,w) in enumerate(u['c']) if w==k for j in range(ST)]
        if len(tt):r[tt]=[st[int(q*len(st)/len(tt))] for q in range(len(tt))]
    en=np.array([u['x'][t,0] for t in range(T)]);quiet=en<np.quantile(en,.12);r[quiet]=0;u['r']=r
for it in range(14):
    n=np.zeros(K);m=np.zeros((K,26));v=np.zeros((K,26))
    for u in U:
        s=u['st'][u['r']];np.add.at(n,s,1);np.add.at(m,s,u['x']);np.add.at(v,s,u['x']**2)
    M=(m)/(n[:,None]+1e-9);Vr=np.maximum((v+2)/(n[:,None]+2)-M**2,.06);tot=0
    for u in U:u['r'],l=vit(u,M,Vr);tot+=l
    if it in(0,6,13):print(it,round(tot/sum(len(u['x']) for u in U),3),file=sys.stderr)
c=lambda k:np.concatenate([u[k] for u in U]);out=dict(l=c('l'),w=c('w'),v=np.concatenate([[u['v']]*len(u['l']) for u in U]),s=np.concatenate([[i]*len(u['l']) for i,u in enumerate(U)]),hold=np.concatenate([[u['s']%4==3]*len(u['l']) for u in U]))
ph=[];wd=[]
for u in U:
    a=np.array(u['c'])[u['r']//ST];n=len(u['l'])*16;ph.append(a[:n,0].reshape(-1,16));wd.append(a[:n,1].reshape(-1,16))
np.savez(sys.argv[1],ph=np.vstack(ph),wd=np.vstack(wd),PH=np.array(PH),texts=np.array([' '.join(u['t']) for u in U]),**out)
