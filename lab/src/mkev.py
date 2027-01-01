"""Sentences with everyday words, contractions and rarer words for Pocket TTS to read."""
import json,random
from everyday import *
r=random.Random(21);print(len(CON),len(DAY),len(WIDE));bag=[w for w in CON for _ in range(13)]+[w for w in DAY for _ in range(5)]+r.sample(WIDE,2600);r.shuffle(bag);J=[]
while bag:
    k=r.randint(3,5);s=[]
    for w in bag[:k]:s+=([r.choice(SMALL)] if r.random()<.45 else [])+[w]
    bag=bag[k:];s=' '.join(s);J.append(['train' if len(J)%40 else ('val' if len(J)%80 else 'test'),s[0].upper()+s[1:]+r.choice(['.','','','!','?']),0])
json.dump(J,open('jobsev.json','w'));print(len(J),[j[1] for j in J[:5]])
