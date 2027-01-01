"""Pocket TTS Regular (Anna) reads sentences and keeps what the sound reader needs: the latents, the loudness, where each word starts, and the spectrum.
usage: rec_sounds.py SHARD SHARDS SECONDS JOBS. JOBS is jobs (made by setup.sh), jobsinit (mkinit.py) or jobsev (mkev.py). Writes ../ph/lat_JOBS_SHARD_*.pkl, stops by itself after SECONDS."""
import sys,os,json,re,time,numpy as np
shard,shards,secs=map(int,sys.argv[1:4]);JOBS=sys.argv[4];os.environ['GR']='0';os.environ['FACE']='Regular';S=os.environ['POCKET_WORK'];sys.path.insert(0,S+'/q');sys.argv=['x','8','0','0','x'];import quant;sys.path.insert(0,S+'/t');from cmu import *;from mfcc import feat;from quant import *
SND=json.loads(re.search(r'const SOUND = (\{.*?\});?\n',open(os.environ['POCKET_ROOT']+'/site/voice.js').read())[1])['Regular'];VW,VB,VM=np.array(SND['w']),np.array(SND['b']),np.array(SND['v']['anna'])
def vow(l):p=VW@(l-VM)+VB;q=np.exp(p-p.max());return q/q.sum()
import glob,pickle;done={tuple(x[:3]) for f in glob.glob(f'{S}/ph/lat_{JOBS}_{shard}_*.pkl') for x in pickle.load(open(f,'rb'))};N0=len(done);RAW=[];jobs=[tuple(j) for j in json.load(open(f'{S}/t/{JOBS}.json'))[shard::shards]];t0=time.time()
VB0,VN=H['vocab'];VOC={};[VOC.setdefault(p,(i,q)) for i,(p,q) in enumerate(json.loads(bytes(B0[VB0:VB0+VN])))];LONG=max(map(len,VOC))
def pieces(w):   # best-scoring split of a word, as in site/voice.js
    w='▁'+w;n=len(w);best=[0]+[-1e9]*n;back=[None]*(n+1)
    for i in range(n):
        for j in range(i+1,min(n,i+LONG)+1):
            v=VOC.get(w[i:j])
            if v and v[0]>3 and best[i]+v[1]>best[j]:best[j]=best[i]+v[1];back[j]=(i,[v[0]])
        if best[i]-30>best[i+1]:best[i+1]=best[i]-30;back[i+1]=(i,[4+x for x in w[i].encode()])
    o=[];j=n
    while j:i,k=back[j];o=k+o;j=i
    return o
e=E2();tk=pieces;lp,buf,pp,ap=e.c('latp'),e.c('alloc',128),e.c('pcmp'),e.c('attp');al=H['align'];idp=e.c('alloc',4096);n=bad=0
for kind,text,take in jobs:
    if (kind,text,take) in done:continue
    if time.time()-t0>secs:break
    ws=text.split();T_=[tk(re.sub('[–—]','-',w)) for w in ws];ids=[k for t in T_ for k in t];wi=[i for i,t in enumerate(T_) for _ in t]
    import zlib;rng=np.random.default_rng([7,zlib.crc32(text.encode()),take]);e.voice('anna');e.m.write(e.st,np.array(ids,'<i4').tobytes(),idp);e.c('text',idp,len(wi));last=bytes(128);eos=None;P=[];A=[];V=[];LA=[]
    for i in range(170):
        e.m.write(e.st,last,buf);e.m.write(e.st,rng.normal(0,.3**.5,32).astype('<f4').tobytes(),lp);sc=e.c('frame',buf,int(i==0),1)
        if sc>-1 and eos is None and i>=6:eos=i
        if eos is not None and i>=eos+3:break
        l=e.rd(lp,32).copy();last=l.tobytes();LA.append(l);V.append(vow(l));A.append(np.bincount(wi,e.rd(ap+(al[0]*cf[1]+al[1])*2048,len(wi)),len(ws)));e.m.write(e.st,last,buf);e.c('decode',buf);P.append(e.rd(pp,1920).copy())
    if eos is None or len(A)<=len(ws):bad+=1;continue
    env=np.sqrt((np.concatenate(P).reshape(-1,240)**2).mean(1));at=cuts(np.array(A),env);L=lv(env);out=[]
    RAW.append((kind,text,take,ws,[int(x) for x in at],np.array(L,'f2'),np.array(LA,'f4'),feat(np.concatenate(P)).astype('f2') if known(ws) and kind=='train' else None))
    n+=1
    if len(RAW)>=100:pickle.dump(RAW,open(f'{S}/ph/lat_{JOBS}_{shard}_{N0+n}.tmp','wb'));os.rename(f'{S}/ph/lat_{JOBS}_{shard}_{N0+n}.tmp',f'{S}/ph/lat_{JOBS}_{shard}_{N0+n}.pkl');RAW=[]
print(shard,'new',n,'bad',bad,'%.0fs'%(time.time()-t0),flush=True)
if RAW:pickle.dump(RAW,open(f'{S}/ph/lat_{JOBS}_{shard}_{N0+n}.pkl','wb'))
