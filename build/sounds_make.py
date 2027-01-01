"""usage: sounds_make.py FONT TOKENIZER VOICE_INDEX COUNT OUT.npz : speaks random sentences, saves latents, audio, word index per frame"""
import sys,random,numpy as np
from check import *
from tokenizers import Tokenizer
from lexicon import *
tk=Tokenizer.from_file(sys.argv[2]);vi=int(sys.argv[3]);n=int(sys.argv[4]);e=Eng();cf=H['cfg'];lp,buf,pp,ap=e.c('latp'),e.c('alloc',128),e.c('pcmp'),e.c('attp');al=H['align'];v=list(H['voices'])[vi];rng=np.random.default_rng(vi);r=random.Random(vi*97+5);out={}
for si in range(n):
    hold=si%4==3;ws=sentence(r,hold);text=' '.join(ws).capitalize()+'.';en=tk.encode(text);ids=en.ids;wi=[];k=-1
    for t in en.tokens:k+=t.startswith('▁');wi.append(k)
    e.voice(v);q=e.up(np.array(ids,'<i4').tobytes());e.c('text',q,len(ids));e.c('resetdec');eos=None;cur=0;L=[];P=[];W=[];Q=[];nh=cf[2]*cf[1];wk=np.array(wi);last=bytes(128)
    for i in range(110):
        e.m.write(e.st,last,buf);e.m.write(e.st,rng.normal(0,.3**.5,32).astype('<f4').tobytes(),lp);s=e.c('frame',buf,int(i==0),1)
        if s>-1 and eos is None and i>=6:eos=i
        if eos is not None and i>=eos+3:break
        l=e.rd(lp,32);last=l.tobytes();a=e.rd(ap+(al[0]*cf[1]+al[1])*2048,len(ids));AA=e.rd(ap,nh*512).reshape(nh,512)[:,:len(ids)];Q.append(np.stack([AA[:,wk==z].sum(1) for z in range(k+1)],1));cur=max(cur,min(wi[int(a.argmax())],cur+5));e.m.write(e.st,last,buf);e.c('decode',buf);L.append(l.copy());P.append(e.rd(pp,1920).copy());W.append(cur)
    out[f'l{si}']=np.array(L,'f4');out[f'p{si}']=np.concatenate(P).astype('f4');out[f'w{si}']=np.array(W);out[f't{si}']=np.array(ws);out[f'a{si}']=np.array(Q,'f4')
np.savez(sys.argv[5],n=n,**out)
