"""Builds PocketTTF-{Light,Regular,Bold}.ttf: Fredoka letters + a whole Pocket TTS model in a 'PTTS' table.
usage: python font.py MODELS_DIR OUT_DIR   (MODELS_DIR has english_{2m,7m,18m}_refl_2026-10/ and Fredoka.ttf)"""
import sys,json,struct,os,yaml,numpy as np,pocket_tts
from safetensors.numpy import load_file
from fontTools.ttLib import TTFont,newTable
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools import subset
SRC,OUT=sys.argv[1:3];HERE=os.path.dirname(os.path.abspath(__file__));CAP=1024
# align: [layer, head] whose attention follows the word being spoken (measured against Whisper word times)
STYLES=[('Light','2m',300),('Regular','7m',500),('Bold','18m',700)]
VOICES=os.environ.get('VOICES','anna,george').split(',')  # CC BY 4.0 recordings. The vowel scripts (sounds_*.py) need a font built with VOICES=alba,anna,vera,eve,charles,george
def q8(a):
    s=np.abs(a).max(1)/127;s[s==0]=1;return s.astype('<f4').tobytes()+np.rint(a/s[:,None]).astype('i1').tobytes()
def pack(m):
    d=f'{SRC}/english_{m}_refl_2026-10';w=load_file(d+'/model.safetensors')
    c=yaml.safe_load(open(os.path.join(os.path.dirname(pocket_tts.__file__),'config',f'english_{m}_refl_2026-10.yaml')))
    f,t,md=c['flow_lm'],c['flow_lm']['transformer'],c['mimi']
    A=t.get('attn_dim') or t['d_model'];G=t.get('num_kv_heads') or t['num_heads'];ff=t.get('dim_feedforward') or int(t['d_model']*t['hidden_scale'])
    cfg=[t['d_model'],t['num_heads'],t['num_layers'],A,G,ff,f['z_dim'],f['flow']['dim'],f['flow']['depth'],int(f['flow']['type']=='pointwise'),f['lookup_table'].get('rank') or 0,md['decoder_seanet']['n_filters'],md['decoder_transformer']['num_layers'],CAP]
    blob=bytearray();T=[]
    def put(b):
        while len(blob)%4:blob.append(0)
        o=len(blob);blob.extend(b);return o
    def add(k,a=None):
        a=w[k] if a is None else a
        a=np.asarray(a,'f4')
        if a.ndim==1 or a.size<4096:T.append([a.size,1,0,put(a.astype('<f4').tobytes())])
        else:T.append([a.shape[0],a.shape[1],1,put(q8(a))])
    wb=lambda p:(add(p+'.weight'),add(p+'.bias'))
    def layers(p,n,ls):
        for i in range(n):
            q=f'{p}.layers.{i}.';wb(q+'norm1');add(q+'self_attn.in_proj.weight');add(q+'self_attn.out_proj.weight')
            if ls:add(q+'layer_scale_1.scale')
            wb(q+'norm2');add(q+'linear1.weight');add(q+'linear2.weight')
            if ls:add(q+'layer_scale_2.scale')
    L='flow_lm.'
    add(L+'conditioner.embed.weight')
    if cfg[10]:add(L+'conditioner.proj.weight')
    for k in('bos_emb','emb_std','emb_mean','input_linear.weight'):add(L+k)
    layers(L+'transformer',cfg[2],0);wb(L+'out_norm');add(L+'z_proj.weight');wb(L+'out_eos');N=L+'flow_net.';wb(N+'cond_embed');wb(N+'input_proj')
    for i in range(cfg[8]):
        for k in('in_ln','mlp.0','mlp.2','adaLN_modulation.1'):wb(f'{N}res_blocks.{i}.{k}')
    wb(N+'final_layer.adaLN_modulation.1');wb(N+'final_layer.linear')
    add('mimi.quantizer.output_proj.weight',w['mimi.quantizer.output_proj.weight'][:,:,0]);add('',w['mimi.upsample.convtr.convtr.weight'][:,0])
    layers('mimi.decoder_transformer.transformer',cfg[12],1)
    def conv(i):  # [out,in,k] -> [out, k*in], frames next to each other
        p=f'mimi.decoder.model.{i}.conv.';a=w[p+'weight'];add('',a.transpose(0,2,1).reshape(a.shape[0],-1));add(p+'bias')
    def ctr(i):   # [in,out,2s] -> [s*out, (previous frame, current frame)*in]
        p=f'mimi.decoder.model.{i}.convtr.';a=w[p+'weight'];s=a.shape[2]//2;g=lambda x:x.transpose(2,1,0).reshape(s*a.shape[1],-1)
        add('',np.concatenate([g(a[:,:,s:]),g(a[:,:,:s])],1));add(p+'bias')
    conv(0)
    for b in(2,5,8):ctr(b);conv(f'{b+1}.block.1');conv(f'{b+1}.block.3')
    conv(11)
    V={}
    for v in VOICES:
        s=load_file(f'{d}/{v}.safetensors');k0=s['transformer.layers.0.self_attn/cache'];n=int(s['transformer.layers.0.self_attn/offset'][0])
        a=np.concatenate([s[f'transformer.layers.{i}.self_attn/cache'][:,0,:n].transpose(0,2,1,3).reshape(-1,k0.shape[-1]) for i in range(cfg[2])])
        V[v]=[n,a.shape[1],put(q8(a))]   # rows: layer, key|value, head, time
    vocab=json.load(open(d+'/tokenizer.json'))['model']['vocab'];vj=json.dumps(vocab,ensure_ascii=False,separators=(',',':')).encode()
    wasm=open(HERE+'/engine.wasm','rb').read()
    head=dict(model=f'english_{m}_refl_2026-10',params=sum(r*c for r,c,_,_ in T),cfg=cfg,align=dict(zip(('2m','7m','18m'),([5,2],[5,3],[5,3])))[m],t=T,voices=V,vocab=[put(vj),len(vj)],wasm=[put(wasm),len(wasm)])
    h=json.dumps(head,separators=(',',':')).encode();h+=b' '*(-len(h)%4);return struct.pack('<4sI',b'PTTS',len(h))+h+bytes(blob),head
for style,m,wg in STYLES:
    f=TTFont(f'{SRC}/Fredoka.ttf');f=instantiateVariableFont(f,{'wght':wg,'wdth':100})
    o=subset.Options();o.layout_features=['*'];o.name_IDs=['*'];o.notdef_outline=True;s=subset.Subsetter(o);s.populate(unicodes=[*range(32,127),*range(160,384),*range(0x2010,0x2027),0x20ac]);s.subset(f)
    f['name'].names=[]
    for i,x in{0:'Letters: Copyright 2016 The Fredoka Project Authors, SIL OFL 1.1. Voice model: Pocket TTS by Kyutai, CC BY 4.0. Voices: VCTK, CC BY 4.0.',1:'Pocket TTF' if style in('Regular','Bold') else 'Pocket TTF '+style,2:style if style in('Regular','Bold') else 'Regular',3:'PocketTTF-1.0-'+style,4:'Pocket TTF '+style,5:'Version 1.000',6:'PocketTTF-'+style,16:'Pocket TTF',17:style,13:'This Font Software is licensed under the SIL Open Font License, Version 1.1. The PTTS table is licensed under CC BY 4.0.',14:'https://openfontlicense.org'}.items():
        f['name'].setName(x,i,3,1,0x409)
    f['OS/2'].usWeightClass={'Light':300,'Regular':400,'Bold':700}[style];f['OS/2'].fsSelection=(f['OS/2'].fsSelection&~0x61)|(0x20 if style=='Bold' else 0x40);f['head'].macStyle=int(style=='Bold')
    if 'STAT' in f:del f['STAT']
    t=newTable('PTTS');t.data,h=pack(m);f['PTTS']=t;p=f'{OUT}/PocketTTF-{style}.ttf';f.save(p);print(style,m,h['params'],f'{os.path.getsize(p)/1e6:.1f} MB',h['cfg'],{v:x[0] for v,x in h['voices'].items()})
