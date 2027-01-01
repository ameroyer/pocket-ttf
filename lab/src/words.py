"""Mixes of common words: every whole word Pocket TTS knows (its own word list), each at least TIMES times, with small words in between."""
import random,sents
small='the a and of to in is was with for that this on at my your his her our it you we they I he she not but or from by are were be have has had'.split()
def mix(r,words,times,n):
    bag=[w for w in words for _ in range(times)];r.shuffle(bag);o=[]
    while bag:
        k=r.randint(4,6);s=[]
        for w in bag[:k]:s+=([r.choice(small)] if r.random()<n else [])+[w]
        bag=bag[k:];s=' '.join(s);o.append(s[0].upper()+s[1:]+r.choice(['.','.','','!','?']))
    return o
known=sorted(set(sents.tok))
