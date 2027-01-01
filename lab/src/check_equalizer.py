"""does the font show as many lights as the height network says, in the colour the vowel tree says? usage: check_equalizer.py FONT HEIGHTS VOWELS [n]"""
import sys,json;font,hn,vn_=sys.argv[1:4];lim=int((sys.argv+['150'])[4]);import os,uharfbuzz as hb
S=os.environ['POCKET_WORK'];sz=json.load(open(f'{S}/t/d2/{hn}.res'))['size'];sys.argv=['x',hn,'fsm',sz,'1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0]);exec(open(S+'/t/treelib.py').read());TR=load_tree(f'{S}/t/d2/{vn_}.json')
H=FSM(*map(int,sz.split('x')));H.load_state_dict(torch.load(f'{S}/t/d2/{hn}.pt'));H.eval()
T=sorted({j[1] for j in json.load(open(S+'/t/jobs.json')) if j[0]!='train'},key=lambda x:hash(x)%9973)[:lim];T+=[t.rstrip('.!?')[:k] for t in T[:40] for k in(5,12,20)];T=[t for t in T if t.strip()]
names=json.load(open(font+'.names.json'));f=hb.Font(hb.Face(hb.Blob.from_file_path(font)));n=ok=oc=0;bad=[]
for t in T:
    b=hb.Buffer();b.add_str(t);b.guess_segment_properties();hb.shape(f,b);by={}
    for i in b.glyph_infos:by.setdefault(i.cluster,[]).append(names[i.codepoint])
    X=torch.tensor([[0]+enc(t)+[0]*3])
    with torch.no_grad():h=(torch.round(H.out(*H.parts(X))*32).sum(0)[0]+round(float(H.c)*32)).numpy()[1:len(t)+1];v=colours(TR,enc(t))
    for k,c in enumerate(t):
        if not c.isalpha():continue
        want=int(np.clip(np.floor((.54+1.25*(h[k]/32-.54))/.95*13+.5),0,13))//2+1;g,_,col=by[k][-1].partition(':');n+=1;a=g.rsplit('.',1)[-1]==str(want);z=(int(col) if col else 12)==v[k];ok+=a;oc+=z
        if not(a and z) and len(bad)<4:bad.append((t,k,by[k][-1],want,v[k]))
print(f'lights {ok}/{n}  colours {oc}/{n}',bad)
