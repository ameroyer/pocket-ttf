"""Runs the engine out of a finished font and compares it with the official PyTorch model, same noise.
usage: python check.py FONT.ttf MODEL_NAME MODELS_DIR"""
import sys,json,struct,time,copy,numpy as np,torch,wasmtime,soundfile as sf
from fontTools.ttLib import TTFont
b=TTFont(sys.argv[1])['PTTS'].data;hl=struct.unpack('<I',b[4:8])[0];H=json.loads(b[8:8+hl]);B=b[8+hl:]
class Eng:
    def __init__(s):
        e=wasmtime.Engine();s.st=wasmtime.Store(e);o,n=H['wasm'];s.x=wasmtime.Instance(s.st,wasmtime.Module(e,B[o:o+n]),[]).exports(s.st);s.m=s.x['memory']
        ps=[]
        for r,c,k,o in H['t']:
            p=s.c('alloc',r*c*4+16);ps.append(p)
            if k:q=s.up(B[o:o+4*r+r*c]);s.c('unpack',q,q+4*r,p,r,c)
            else:s.m.write(s.st,B[o:o+4*r],p)
        s.c('init',s.up(np.array(H['cfg'],'<i4').tobytes()),s.up(np.array(ps,'<i4').tobytes()))
    def c(s,f,*a):return s.x[f](s.st,*a)
    def up(s,d):p=s.c('alloc',len(d));s.m.write(s.st,bytes(d),p);return p
    def rd(s,p,n):return np.frombuffer(s.m.read(s.st,p,p+4*n),'<f4').copy()
    def voice(s,v):
        n,dh,o=H['voices'][v];cf=H['cfg'];L,G,cap=cf[2],cf[4],cf[13];R=L*2*G*n;q=s.up(B[o:o+4*R+R*dh]);i=0
        for l in range(L):
            for k in(0,1):
                p=s.c('kv',l,k)
                for g in range(G):s.c('unpack',q+4*i,q+4*R+i*dh,p+g*cap*dh*4,n,dh);i+=n
        s.c('setpos',n);s.c('resetdec')
if __name__=='__main__':
    from pocket_tts import TTSModel
    torch.manual_seed(1);m=TTSModel.load_model(language=sys.argv[2],temp=0.3) if 0 else TTSModel.load_model(sys.argv[2]);text='Hello there, I am a tiny font, and I can talk to you about the sea.'
    st=m.get_state_for_audio_prompt('anna');fl=m.flow_lm;ids=fl.conditioner.tokenizer.encode(text)
    e=Eng();e.voice('anna');ip=e.up(np.array(ids,'<i4').tobytes());lp=e.c('latp');buf=e.c('alloc',128)
    st=copy.deepcopy(st);m._expand_kv_cache(st,1000);N=60;noise=np.random.default_rng(0).normal(0,.3**.5,(N,32)).astype('f4')
    torch.set_grad_enabled(False);cur=[None];orig=torch.nn.init.normal_
    torch.nn.init.normal_=lambda t,mean=0,std=1:t.copy_(torch.tensor(cur[0])[None]) if cur[0] is not None and t.shape==(1,32) else orig(t,mean,std)
    cur[0]=noise[0]*0;m._run_flow_lm_and_increment_step(st,text_tokens=torch.tensor([ids]));e.c('text',ip,len(ids))
    ref=[];x=torch.full((1,1,32),float('nan'));mx=0;eo=[]
    for i in range(N):   # teacher-forced on the reference latents, so errors can't pile up
        cur[0]=noise[i];e.m.write(e.st,x.numpy().astype('<f4').tobytes() if i else bytes(128),buf);e.m.write(e.st,noise[i].tobytes(),lp);eo.append(e.c('frame',buf,int(i==0),1));z=e.rd(lp,32)
        x,_=m._run_flow_lm_and_increment_step(st,backbone_input_latents=x);r=x[0,0].numpy();ref.append(r);mx+=np.sqrt(((z-r)**2).mean())/N
    from pocket_tts.modules.stateful_module import init_states
    ms=init_states(m.mimi,1,2000);y=m.mimi.decode_from_latent(torch.tensor(np.array(ref))[None]*fl.emb_std+fl.emb_mean,ms)[0,0].numpy();out=[];pp=e.c('pcmp');t0=time.time()
    for r in ref:e.m.write(e.st,r.astype('<f4').tobytes(),buf);e.c('decode',buf);out.append(e.rd(pp,1920))
    td=time.time()-t0;o=np.concatenate(out);print(sys.argv[2],'latent rms error %.4f of rms %.3f'%(mx,np.std(ref)),'| audio SNR %.1f dB'%(10*np.log10((y**2).sum()/((o-y)**2).sum())),'| decode %.1fx realtime'%(N*.08/td))
