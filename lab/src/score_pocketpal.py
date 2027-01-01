"""How often are the font's colours right? Scored with the CMU dictionary. usage: score_pocketpal.py TREE.json"""
import sys,json;tf=sys.argv[1]
from vowels import *
import words3 as w3
tr=load_tree(tf);D=loadv();ho=sorted({t for k,t in D if k in('val','test')})
for nm,T_ in(('everyday sentences',[l.strip() for l in open('natural.txt')]),('sentences kept out of training',ho)):
    A=[]
    for t in T_:
        c=[int(v) for v in colours(tr,enc(t))];p=0
        for w in t.split():i=t.index(w,p);p=i+len(w);A.append((w,c[i:p]))
    print(nm,len(T_),end=' ');w3.score(A,nm[0]=='e')
