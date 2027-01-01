"""Sentences with words in CAPITALS, for rec3.py. Which words is random; how they sound is up to the voice."""
import random,re,json,sents2
r=random.Random(78);out=[];held=set(json.load(open('caps-test.json')))
up=lambda w:w.upper()
for t in sents2.make(3600,99002):
    ws=t.split();c=[i for i,w in enumerate(ws) if len(re.sub('[^A-Za-z]','',w))>1];k=r.random()
    if not c:continue
    if k<.62:g=[r.choice(c)]
    elif k<.8:g=r.sample(c,min(2,len(c)))
    elif k<.9:a=r.choice(c);g=range(a,min(len(ws),a+r.randint(2,4)))
    else:g=range(len(ws))
    for i in g:ws[i]=up(ws[i])
    x=' '.join(ws)
    if len(x)<=110 and x not in held and x!=t:out.append(x)
out=out[:3200];json.dump(out,open('xcaps.json','w'));print(len(out),*out[:10],sep='\n')
