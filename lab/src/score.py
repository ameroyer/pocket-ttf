"""usage: score.py HEIGHTS WIDTHS   how well the fonts follow the average real reading (correlation): ordinary, stretched and CAPITAL sentences"""
import sys,json,glob,os
C=[float(v) for v in os.environ.get('CAL','1.25,.54,1.36,-.06').split(',')]
A=sys.argv[1:3];sys.argv=['x','x','fsm','4x3','1','0'];exec(open('train2.py').read().split("if __name__=='__main__'")[0])
rel=lambda d,w:float(np.clip(np.log2(max(d,10)/(65+46*max(1,sum(c.isalnum() for c in w)))),-1,1.8));N=[]
for a in A:
    z=json.load(open(f'd2/{a}.res'))['size'];o=torch.load(f'd2/{a}.pt');q=FSM(*map(int,z.split('x')))
    if o['e'].shape[1]<NC:o['e']=torch.cat([o['e'],o['e'][:,2:28]],1)
    q.load_state_dict(o);q.eval();N.append(q)
def ev(k):
    D={};a=[];b=[];c=[];d=[];cap=[]
    for f in glob.glob(f'd3/{k}_*.json'):
        for r in json.load(open(f)):D.setdefault(r[0],[]).append((r[2],r[4] or None))
    H={}
    for f in glob.glob(f'd2/{k}_*.json'):
        for r in json.load(open(f)):H.setdefault(r[0],[]).append(r[3])
    for t,L in D.items():
        with torch.no_grad():h,w=[q(torch.tensor([[0]+enc(t)+[0]*3]))[0].numpy()[1:] for q in N]
        hs=H.get(t) or [x[1] for x in L];p=0
        for n,wd in enumerate(t.split()):
            i=t.index(wd,p);p=i+len(wd);z=[j for j in range(i,p) if t[j].isalpha()]
            if not z:continue
            a.append(h[z].max());b.append(np.mean([max(x[n]) for x in hs]));c.append(w[z].mean());d.append(np.mean([rel(x[0][n],wd) for x in L]));u=[y for y in wd if y.isalpha()];cap.append(len(u)>1 and all(y.isupper() for y in u))
    return [np.array(x) for x in(a,b,c,d,cap)]
for k in('test','stretchedtest','capstest'):
    a,b,c,d,u=ev(k);a=np.clip(np.floor((C[1]+C[0]*(a-C[1]))/.95*13+.5),0,13);c=np.clip(C[3]+C[2]*(c-C[3]),-.29,1);d=np.clip(d,-.29,1);print('%-14s height %.3f width %.3f'%(k,corr(a,b),corr(c,d)),'| capitals: real width %.2f font %.2f'%(d[u].mean(),c[u].mean()) if k=='capstest' else '')
