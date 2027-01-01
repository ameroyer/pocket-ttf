"""does the font give the same heights, colours and mouth as the height network and the vowel tree? usage: check_pocketpal.py FONT HEIGHTS VOWELS [n]"""
import sys,json,re;font,hn,vn_=sys.argv[1:4];lim=int((sys.argv+['150'])[4]);import os,uharfbuzz as hb
S=os.environ['POCKET_WORK'];sz=json.load(open(f'{S}/t/d2/{hn}.res'))['size'];sys.argv=['x',hn,'fsm',sz,'1','0'];exec(open(S+'/t/train2.py').read().split("if __name__=='__main__'")[0]);exec(open(S+'/t/treelib.py').read());TR=load_tree(f'{S}/t/d2/{vn_}.json')
H=FSM(*map(int,sz.split('x')));H.load_state_dict(torch.load(f'{S}/t/d2/{hn}.pt'));H.eval()
T=sorted({j[1] for j in json.load(open(S+'/t/jobs.json')) if j[0]!='train'},key=lambda x:hash(x)%9973)[:lim];T+=[t.rstrip('.!?')[:k] for t in T[:40] for k in(5,12,20)]
T=[t for t in T if t.strip()]
names=json.load(open(font+'.names.json'));f=hb.Font(hb.Face(hb.Blob.from_file_path(font)));cal=lambda v,g,m:m+g*(v-m);nl=ok=oc=om=0;bad=[]
for t in T:
    b=hb.Buffer();b.add_str(t);b.guess_segment_properties();hb.shape(f,b);by={}
    for i in b.glyph_infos:by.setdefault(i.cluster,[]).append(names[i.codepoint])
    X=torch.tensor([[0]+enc(t)+[0]*3])
    with torch.no_grad():h=(torch.round(H.out(*H.parts(X))*32).sum(0)[0]+round(float(H.c)*32)).numpy()[1:len(t)+1];v=colours(TR,enc(t))
    pals=[(k,n) for k,g in by.items() for n in g if n.startswith('pal.')];lv=0
    for k,c in enumerate(t):
        if not c.isalpha():continue
        g=[n for n in by[k] if ':' in n];lv=int(np.clip(np.floor(cal(h[k]/32,1.25,.54)/.95*13+.5),0,13));nl+=1
        if v[k]==12:   # no vowel: a plain letter at the right height
            p=[n for n in by[k] if re.search(r'\.\d+$',n) and not re.match(r'(pal|i\d|b\d|f\d|n\d|sum|share|col)',n)];oc+=not g;ok+=int(p[0].rsplit('.',1)[1])==lv if p else lv==0;continue
        if len(g)!=1:bad.append((t,k,by[k][-3:]));continue
        m=re.match(r'.*?(?:\.(\d+))?:(\d+)$',g[0]);ok+=int(m[1] or 0)==lv;oc+=int(m[2])==v[k]
    want=f'pal.{v[-1]}.{min(3,int(lv*4/14))}' if t[-1].isalpha() and v[-1]<12 else 'pal.quiet';om+=pals==[(len(t)-1,want)]
    if pals!=[(len(t)-1,want)] and len(bad)<4:bad.append((t,pals,want))
print(f'heights {ok}/{nl}  colours {oc}/{nl}  Pocket {om}/{len(T)}',bad[:3])
