"""Sentences with stretched words (sooooo, waaaay), for rec3.py. Which word, which letter and how long are random; how they sound is up to the voice."""
import random,re,json,sys,sents2
r=random.Random(77);out=[];OPEN='so no yes well wow hey oh hello please wait okay right hmm ah yeah come stop sorry really what why nice cool'.split();held=set(json.load(open('stretched-test.json')))
def st(w):
    v=[i for i,c in enumerate(w) if c.lower() in 'aeiouy'] or [len(w)-1]
    if r.random()<.2:v=[i for i,c in enumerate(w) if c.isalpha() and c.lower() in 'mnlsrzfh'] or v
    i=r.choice(v);return w[:i]+w[i]*r.randint(2,11)+w[i+1:]
for t in sents2.make(4000,99001):
    ws=t.split()
    if r.random()<.45:
        o=st(r.choice(OPEN));o=o.capitalize() if r.random()<.8 else o;o+=r.choice([',',',','...','!','.','']);ws=[o]+([ws[0]]+ws[1:] if o[-1] in '.!' else [ws[0] if ws[0]=='I' or ws[0].startswith("I'") else ws[0][0].lower()+ws[0][1:]]+ws[1:])
    else:
        c=[i for i,w in enumerate(ws) if 2<=len(re.sub('[^A-Za-z]','',w))<=7]
        for i in r.sample(c,min(len(c),r.choice([1,1,2]))):ws[i]=st(ws[i])
    x=' '.join(ws)
    if len(x)<=125 and x not in held:out.append(x)
out=out[:2400];json.dump(out,open('xtr.json','w'));print(len(out),*out[:12],sep='\n')
