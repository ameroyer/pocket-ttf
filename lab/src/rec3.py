import sys,os,json,numpy as np
kind,shard,n,takes=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]);os.environ['GR']='0';os.environ['FACE']='Regular'
S=__import__('os').environ.get('POCKET_WORK','work');sys.path.insert(0,S+'/q');sys.argv=['x','8','0','0','x'];import quant;from quant import *
sys.path.insert(0,S+'/t');import sents2
tx={'val':lambda:sents2.VAL,'test':lambda:sents2.TEST+T,'train':lambda:sents2.make(n,9000+shard),'stretched':lambda:json.load(open(S+'/t/xtr.json')),'caps':lambda:json.load(open(S+'/t/xcaps.json')),'capstest':lambda:json.load(open(S+'/t/caps-test.json')),'stretchedtest':lambda:json.load(open(S+'/t/stretched-test.json'))}[kind]()
if kind!='train':tx=tx[shard::int(os.environ.get('SHARDS','4'))]
def dur(l,a,b):   # ms spent on a word, without the silence around it: same recipe as the demo
    b=min(max(b,a+1),len(l))
    while b-a>5 and not l[a]>.15:a+=1
    while b-a>4 and l[b-1]<.2:b-=1
    return int(b-a)*10
e=E2();tk=Tokenizer.from_file(S+'/dl/english_7m_refl_2026-10/tokenizer.json');lp,buf,pp,ap=e.c('latp'),e.c('alloc',128),e.c('pcmp'),e.c('attp');al=H['align'];idp=e.c('alloc',4096);out=[];bad=0
for si,text in enumerate(tx):
    ws=text.split();en=tk.encode(re.sub('[–—]','-',text) if (re:=__import__('re')) else 0);k=-1;wi=[]
    pos=0;ends=[]   # word of each token, from its place in the text (some words start with a lone '▁')
    for w in ws:i=text.index(w,pos);pos=i+len(w);ends.append(pos)
    for t in en.tokens:k+=t.startswith('▁');wi.append(k)
    if k+1!=len(ws):bad+=1;continue
    for take in range(takes):
        rng=np.random.default_rng([3,shard,si,take]);e.voice('anna');e.m.write(e.st,np.array(en.ids,'<i4').tobytes(),idp);e.c('text',idp,len(wi));last=bytes(128);eos=None;P=[];A=[]
        for i in range(170):
            e.m.write(e.st,last,buf);e.m.write(e.st,rng.normal(0,.3**.5,32).astype('<f4').tobytes(),lp);sc=e.c('frame',buf,int(i==0),1)
            if sc>-1 and eos is None and i>=6:eos=i
            if eos is not None and i>=eos+3:break
            l=e.rd(lp,32);last=l.tobytes();A.append(np.bincount(wi,e.rd(ap+(al[0]*cf[1]+al[1])*2048,len(wi)),len(ws)));e.m.write(e.st,last,buf);e.c('decode',buf);P.append(e.rd(pp,1920).copy())
        if eos is None or len(A)<=len(ws):bad+=1;continue
        env=np.sqrt((np.concatenate(P).reshape(-1,240)**2).mean(1));at=cuts(np.array(A),env);WH,LH=heights(env,at,ws);D=[dur(lv(env),at[k],at[k+1]) for k in range(len(ws))]
        out.append([text,take,D,[int(x) for x in at],[[round(float(y),3) for y in x] for x in LH]])
json.dump(out,open(f'{S}/t/d3/{kind}_{shard}.json','w'));print(kind,shard,len(out),'bad',bad,flush=True)
