"""Sentences with initials (BBC, USA ...) for Pocket TTS to read. TTF and TTS are left out: they are the test."""
import json,random,re
from cmu import *
from vowels import loadv
REAL='BBC CNN FBI CIA USA UK EU UN NBA NFL NHL MIT UCLA NYU PC TV DVD CD USB HTML CSS PDF GPS GPU CPU RAM ROM SQL API URL HTTP FTP SSH VPN DNS IP AI ML NLP LLM OK PhD MBA BA MD DNA RNA HIV ICU ER IQ ID VIP CEO CFO CTO HR PR FAQ DIY RSVP ASAP FYI BTW LOL OMG IRS ATM BMW VW IBM HP AMD LG GM KFC MTV HBO ABC CBS NBC PBS WWF FIFA NATO NASA SUV RV AC DC AM PM BC AD LA DC NY SF JFK LED LCD XL XS MP GB KB TB KG KM CM MM FM DJ MC PS TTL CLI GUI IDE SDK PNG JPG GIF SVG CSV JSON XML RGB HDMI WIFI UFO SOS PE CV GPT RNN CNN LSTM OCR QR PIN SIM SMS MMS UV XYZ BBQ BLT DMV EPA FDA FCC NSA DOJ LAPD NYPD UPS USPS DHL TGV RER SNCF MVP NGO GDP VAT'.split()
r=random.Random(11);D=loadv();base=[t for k,t in D if k=='train' and 3<=len(t.split())<=9 and not re.search('[A-Z]{2}',t)];A='ABCDEFGHIJKLMNOPQRSTUVWXYZ';C=[c for c in A if c not in 'AEIOU'];used={t for _,t in D}
hold=set(r.sample(sorted(set(REAL)),14))|{'TTF','TTS'};pool=[x for x in sorted(set(REAL)) if x not in hold];O=[]
def rnd():
    while True:
        x=''.join(r.choice(C if r.random()<.8 else A) for _ in range(r.choice([2,3,3,3,4])))
        if norm(x) not in CMU and x not in hold or len(x)==2 and x not in hold:return x
def sent(w):
    if r.random()<.25:return r.choice(['{}','The {}','{}.','My {}','A {}, please','{} and {}','What is {}?','I like {}','Is it {}?','We use {} here']).replace('{}',w)
    t=r.choice(base).split();i=r.randrange(len(t));p=re.search(r"[^\w']*$",t[i])[0];t[i]=w+p;return ' '.join(t)
for i in range(1560):O.append(['train',sent(r.choice(pool) if r.random()<.5 else rnd()),0])
for i in range(140):O.append(['val' if i%2 else 'test',sent(r.choice(sorted(hold)) if i%4<2 else rnd()),0])
O+=[['test',t,k] for t in('We use TTF here','Is it a TTF file?','Pocket TTF','I like TTF fonts','Pocket TTS','Try Pocket TTS today') for k in range(3)]
s=set();J=[j for j in O if (j[1],j[2]) not in s and not s.add((j[1],j[2])) and j[1] not in used];r.shuffle(J);json.dump(J,open('jobsinit.json','w'));print(len(J),[j[1] for j in J[:12]],'held out:',sorted(hold))
