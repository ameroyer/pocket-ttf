"""python's answer for each test sentence: height level + 100 * width step of every letter. usage: parity2.py HEIGHTS WIDTHS"""
import sys,json
S=__import__('os').environ.get('POCKET_WORK','work');A=sys.argv[1:3];sz=[json.load(open(f'{S}/t/d2/{q}.res'))['size'] for q in A];sys.argv=['x',A[0],'fsm',sz[0],'1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0])
import re,os,sents2;CAL=[float(v) for v in os.environ.get('CAL','1.25,.54,1.36,-.06').split(',')];cal=lambda v,g,m:m+g*(v-m);WT=np.array(eval(re.search(r'WT=(\[.*?\])',open(S+'/t/tobold.py').read())[1]));N=[]
for q,z in zip(A,sz):n=FSM(*map(int,z.split('x')));n.load_state_dict(torch.load(f'{S}/t/d2/{q}.pt'));n.eval();N.append((n,round(float(n.c.detach())*32)))
out=[]
for t in sents2.TEST+sents2.VAL+json.load(open(S+'/t/stretched-test.json'))+json.load(open(S+'/t/caps-test.json')):
    X=torch.tensor([[0]+enc(t)+[0]*3])
    with torch.no_grad():h,w=[(torch.round(n.out(*n.parts(X))*32).sum(0)[0]+c).numpy()[1:len(t)+1] for n,c in N]
    out.append([t,[int(np.clip(np.floor(cal(x/32,*CAL[:2])/.95*13+.5),0,13))+100*((int(np.abs(WT-cal(y/32,*CAL[2:])).argmin())-list(WT).index(0))%len(WT)) if c.isalpha() else -9999 for x,y,c in zip(h,w,t)]])
json.dump(out,open(f'{S}/t/fnt/bold.json','w'));json.dump([[t,[v%100 if v>-9999 else v for v in q]] for t,q in out],open(f'{S}/t/fnt/regular.json','w'));from collections import Counter;print('width steps used',sorted(Counter(round((v+50)//100) for _,q in out for v in q if v>-9999).items()))
