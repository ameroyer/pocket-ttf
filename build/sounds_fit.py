"""usage: sounds_fit.py ALIGNED.npz [OUT.json] : a tiny linear reader from one latent (32 numbers) to vowel groups.
Prints how it does on words and voices it never saw."""
import sys,json,numpy as np
# diphthongs glide, so their first part and last part are taught as the vowel they pass through
CL=['AE','AA','AH','EH','IH','IY','EY','OW','UW','CON']
def label(d):
    PH=list(d['PH']);ph=d['ph'].ravel();y=np.full(len(ph),CL.index('CON'));y[ph==PH.index('SIL')]=-1
    for c in CL[:-1]:y[ph==PH.index(c)]=CL.index(c)
    ay=PH.index('AY');e=np.flatnonzero(np.diff(np.r_[0,(ph==ay).astype(int),0]))
    for a,b in e.reshape(-1,2):y[a:b]=CL.index('AA');y[a+int((b-a)*.65):b]=CL.index('EY')
    return y.reshape(d['ph'].shape)
def soft(d):
    y=label(d);Q=np.stack([(y==k).mean(1) for k in range(len(CL))],1);return Q
def fit(X,Q,w,lam=3e-3,it=400):
    """softmax regression, full batch with momentum"""
    n,m=X.shape;W=np.zeros((m,Q.shape[1]));b=np.zeros(Q.shape[1]);vW=0;vb=0;w=w/w.sum()
    for i in range(it):
        p=X@W+b;p=np.exp(p-p.max(1,keepdims=True));p/=p.sum(1,keepdims=True);g=(p-Q)*w[:,None];vW=.9*vW-1.5*(X.T@g+lam*W);vb=.9*vb-1.5*g.sum(0);W=W+vW;b=b+vb
    return W,b
def prep(d):
    Q=soft(d);s=Q.sum(1);ok=s>.5;return d['l'],Q/np.maximum(s,1e-9)[:,None],ok
def weight(Q):
    f=Q.sum(0);return Q@(1/f**.8)
if __name__=='__main__':
    d=np.load(sys.argv[1]);X,Q,ok=prep(d);v=d['v'];h=d['hold'];mu=np.array([X[(v==k)&ok].mean(0) for k in range(6)]);sd=X[ok].std(0);sd[sd<1e-3]=1
    pr=lambda X,W,b:(lambda p:np.exp(p-p.max(1,keepdims=True)))(X@W+b)
    A=[];B=[]
    for te in range(6):   # leave one voice out, and test only on left-out words. voice centre = plain mean of that voice, needs no labels
        Z=(X-mu[v])/sd;tr=(v!=te)&~h&ok;W,b=fit(Z[tr],Q[tr],weight(Q[tr]));m=(v==te)&h&ok&(Q.max(1)>.7);A.append(Q[m].argmax(1));B.append((Z[m]@W+b).argmax(1))
    a=np.concatenate(A);b_=np.concatenate(B);C=np.zeros((len(CL),)*2);np.add.at(C,(a,b_),1);print('new voice + new words, right group: %.0f%% of %d; vowels %.0f%%'%(100*(a==b_).mean(),len(a),100*(a==b_)[a<9].mean()));print('      '+' '.join('%4s'%c for c in CL))
    for i,c in enumerate(CL):print('%4s '%c,' '.join('%4d'%(100*x/max(1,C[i].sum())) for x in C[i]),' n',int(C[i].sum()))
    if len(sys.argv)>2:
        Z=(X-mu[v])/sd;W,b=fit(Z[ok],Q[ok],weight(Q[ok]));W=(W/sd[:,None]).T;names=['alba','anna','vera','eve','charles','george'];r=lambda x:[round(float(q),3) for q in x]
        json.dump(dict(w=[r(x) for x in W],b=r(b),v={n:r(mu[i]) for i,n in enumerate(names)}),open(sys.argv[2],'w'),separators=(',',':'))
