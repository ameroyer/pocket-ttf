"""The CMU Pronouncing Dictionary (cmudict.dict). Only used to teach the sound reader, and to score the font."""
import re,os,collections
FILE=os.environ.get('CMUDICT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'cmudict.dict'))
CMU=collections.defaultdict(list)
for _l in open(FILE):
    _p=_l.split(' #')[0].split();_q=[x.rstrip('012') for x in _p[1:]];_w=re.sub(r'\(\d\)$','',_p[0])
    if _q not in CMU[_w]:CMU[_w].append(_q)
CMU=dict(CMU);norm=lambda w:re.sub(r"[^a-z']",'',w.lower().replace('’',"'")).strip("'")
VOW='IY IH EY EH AE AA AO AH ER OW UW UH AY AW OY'.split()
# the twelve colours
NAMES='see big day bed cat hot cup go moon my out boy'.split()
GROUP=dict(IY=0,IH=1,EY=2,EH=3,AE=4,AA=5,AO=5,AH=6,ER=6,OW=7,UW=8,UH=8,AY=9,AW=10,OY=11)
known=lambda ws:all(norm(w) in CMU and not(len(re.sub('[^A-Za-z]','',w))>1 and re.sub('[^A-Za-z]','',w).isupper() and len(norm(w))<5) for w in ws)
