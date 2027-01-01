"""How good are the colours of each letter? Against the dictionary, which the font never saw. usage: words3.py DATA.jsonl, or imported"""
import json,sys,re,collections
from cmu import *
GL='aeiouyw'
def ali(p,c):   # vowels of the word against the heard colours, in order -> what each vowel got
    n,m=len(p),len(c);I=9e9;d=[[i+j for j in range(m+1)] for i in range(n+1)]
    for i in range(n):
        for j in range(m):d[i+1][j+1]=min(d[i][j]+(0 if p[i]==c[j] else 1.2),d[i][j+1]+1,d[i+1][j]+1)
    i,j=n,m;o=[None]*n
    while i:
        if j and abs(d[i][j]-d[i-1][j-1]-(0 if p[i-1]==c[j-1] else 1.2))<1e-9:o[i-1]=c[j-1];i-=1;j-=1
        elif abs(d[i][j]-d[i-1][j]-1)<1e-9:i-=1
        else:j-=1
    return d[n][m],o
def score(rows,show=True):   # rows: (word, [colour per character, 12 = none])
    R=collections.defaultdict(collections.Counter);con=collections.Counter();tot=collections.Counter();bad=collections.Counter();ok=n=0;pair=collections.defaultdict(list)
    for w,c in rows:
        q=norm(w);L=[(a.lower(),b) for a,b in zip(w,c) if a.isalpha()]
        if q not in CMU or not L or (len(L)>1 and re.sub('[^A-Za-z]','',w).isupper() and len(q)<5):continue
        col=[b for k,(a,b) in enumerate(L) if b<12 and (k==0 or L[k-1][1]!=b)];P={tuple(GROUP[x] for x in p if x in VOW) for p in CMU[q]};(e,o),p=min(((ali(p,col),p) for p in sorted(P)),key=lambda z:z[0][0]);ok+=e<1e-9;n+=1;bad[q]+=e>=1e-9
        for a,b in zip(p,o):R[a]['missing' if b is None else 'right' if a==b else NAMES[b]]+=1
        for a,b in L:
            tot[a]+=1;con[a]+=b<12
        s=''.join(a for a,_ in L)
        for m in re.finditer('(?=(ea|ee|ai|ay|oo|ou|ey|oi|ow))',s):i=m.start();pair[m[1]].append((L[i][1]<12)+2*(L[i+1][1]<12))
    A=sum(map(collections.Counter,R.values()),collections.Counter());z=sum(A.values());cc=[x for x in tot if x not in GL and x.isascii()];res=dict(words=100*ok/n,vowels=100*A['right']/z,missing=100*A['missing']/z,wrong=100*(z-A['right']-A['missing'])/z,consonants=100*sum(con[x] for x in cc)/sum(tot[x] for x in cc))
    print({k:round(v,1) for k,v in res.items()},'words',n)
    if show:
        for a in range(12):x=R[a];y=max(1,sum(x.values()));print('  %-4s n%5d '%(NAMES[a],y),' '.join('%s %.0f%%'%(k,100*v/y) for k,v in x.most_common(4)))
        print('  coloured consonants %:',' '.join('%s%.0f'%(x,100*con[x]/tot[x]) for x in sorted(cc,key=lambda x:-con[x]/tot[x])[:14] if tot[x]>20));print('  pairs (only 1st / only 2nd / both):',' '.join('%s %s'%(k,'/'.join('%.0f'%(100*sum(x==q for x in v)/len(v)) for q in(1,2,3))) for k,v in pair.items()));print('  most often off:',bad.most_common(25))
    return res
def rows(f,kinds=None):
    for l in open(f):
        k,t,_,o=json.loads(l)
        if kinds is None or k in kinds:
            for w,x in zip(t.split(),o):
                if len(x)==len(w):yield w,[max(range(13),key=lambda i:y[i]) for y in x]
if __name__=='__main__':score(rows(sys.argv[1]))
