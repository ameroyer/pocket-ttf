import random,json,re

S=__import__('os').environ.get('POCKET_WORK','work')
w=lambda s:s.split()
N=w('cat dog bird horse fish mouse child baby teacher doctor farmer singer king queen neighbor friend sister brother mother father grandfather stranger artist baker driver sailor window door kitchen table chair lamp mirror clock bottle basket blanket pillow garden river mountain forest island beach ocean lake village city street bridge station airport market museum library school office castle church theater train bus car bicycle boat ship plane truck letter book story song picture photograph newspaper computer telephone camera guitar violin piano drum coat hat shirt shoe dress ring watch umbrella bag wallet key coin apple orange banana lemon tomato potato carrot onion bread cheese sandwich soup cake cookie coffee tea milk juice sugar honey idea problem question answer secret dream plan game party meeting holiday morning evening night winter summer storm cloud rainbow star planet moon candle fire stone tree flower leaf branch root feather egg nest rope ladder hammer box map machine engine robot magazine ticket passport envelope calendar')
A=w('small big old new young red blue green yellow white black quiet loud happy sad angry tired hungry beautiful ugly strange funny serious careful lazy clever simple difficult expensive cheap broken empty full heavy light dark bright warm cold hot wet dry soft hard sharp round tall short long narrow wide deep famous secret lovely ordinary extraordinary mysterious wonderful terrible ancient modern enormous tiny gentle wild frozen golden wooden invisible delicious dangerous comfortable')
V=w('found lost saw heard bought sold opened closed broke fixed painted cleaned carried dropped followed remembered forgot loved hated wanted needed watched kept hid moved touched washed borrowed returned photographed described ordered finished started missed ignored noticed collected destroyed discovered')
VB=w('find lose see hear buy sell open close break fix paint clean carry drop follow remember forget love hate want need watch keep hide move touch wash borrow return describe order finish start miss ignore notice collect destroy discover')
I=w('slept laughed cried waited smiled danced sang ran walked jumped fell disappeared arrived left whispered shouted listened swam worked rested stopped')
IB=w('sleep laugh cry wait smile dance sing run walk jump fall disappear arrive leave whisper shout listen swim work rest stop')
D=w('quickly slowly quietly loudly carefully suddenly finally usually always never often sometimes really almost certainly probably immediately gently happily sadly again together alone outside upstairs')
TM=['yesterday','today','tomorrow','last night','this morning','every day','on Monday','in the summer','after lunch','before dinner','at midnight','two weeks ago','for a long time','all afternoon','once a year','in the end','next week','on Sunday morning']
PL=['in the','on the','under the','behind the','near the','inside the','next to the','across the','over the','around the','through the','above the','between the houses and the']
P=['I','you','he','she','we','they'];O=['me','you','him','her','us','them','it'];PO=['my','your','his','her','our','their'];DT=['the','a','this','that','every','another','the','the','some','no']
NM=w('Anna George Maria Peter Alice Thomas Julia Oliver Emma Lucas Sophie Daniel Paris London America Africa')
NU=w('two three four five six seven eight nine ten twelve twenty hundred')
M=w('can could should would must might will')
import json as _j;VOC=_j.load(open(S+'/t/vocab.json'))
tok=[t[1:] for t in VOC if re.fullmatch(r'▁[a-z]{3,}',t)]
def gen(r):
    c=r.choice
    rare=lambda:c(tok)
    n=lambda:rare() if r.random()<.22 else c(N)
    a=lambda:rare() if r.random()<.1 else c(A)
    np=lambda:c([lambda:f'{c(DT)} {n()}',lambda:f'the {a()} {n()}',lambda:f'{c(PO)} {n()}',lambda:f'{c(NU)} {a()} {n()}s',lambda:f'{c(PO)} {a()} {n()}',lambda:c(NM),lambda:f'the {n()} and the {n()}',lambda:f'a {n()} of {n()}s'])()
    su=lambda:c([lambda:c(P),lambda:c(P),np])();pp=lambda:f'{c(PL)} {r.choice([a()+" ",""])}{n()}'
    past=lambda:c([lambda:f'{c(V)} {np()}',lambda:c(I),lambda:f'{c(V)} {c(O)}',lambda:f'{c(I)} {pp()}',lambda:f'{c(D)} {c(V)} {np()}',lambda:f'{c(V)} {np()} {pp()}',lambda:f'did not {c(VB)} {np()}',lambda:f'was {a()}',lambda:f'was {c(["very","so","too","not","just","quite","really"])} {a()}',lambda:f'had {np()}',lambda:f'gave {c(O)} {np()}',lambda:f'said that {su()} {c(I)}'])()
    cl=lambda:f'{su()} {past()}'
    base=lambda:c([lambda:f'{c(VB)} {np()}',lambda:c(IB),lambda:f'{c(VB)} {c(O)}',lambda:f'{c(IB)} {pp()}'])()
    F=[cl,cl,lambda:f'{cl()} {c(TM)}',lambda:f'{c(TM)}, {cl()}',lambda:f'{cl()}, {c(["but","and","so","because","while","although"])} {cl()}',lambda:f'{c(["when","if","because","after","before","while"])} {cl()}, {cl()}',
     lambda:f'{su()} {c(M)} {c(["","not ","never ","always "])}{base()}',lambda:f'there {c(["is","was","will be"])} {np()} {pp()}',lambda:f'there are {c(NU+["many","some","no"])} {n()}s {pp()}',lambda:f'{c(["please ","do not ","never ","always ","let us ",""])}{base()}',
     lambda:f'{np()} is {c(["","not ","very ","more ","less "])}{a()}',lambda:f'I {c(["think","know","believe","hope","heard"])} {cl()}',lambda:f'it is {a()} to {base()}',lambda:f'this is {np()} that {su()} {c(V)}',lambda:f'{su()} {c(["want","need","like","have","try","love"])} to {base()} {c(TM)}',
     lambda:f'{c(["hello","well","oh","yes","no","okay","thank you","sorry"])}, {cl()}',lambda:f'{np()}, {np()}, and {np()} {past()}',lambda:f'{c(NM)} is {a()}er than {c(NM)}' if 0 else f'{c(NM)} is as {a()} as {np()}',lambda:n(),lambda:f'{a()} {n()}',lambda:f'{c(D)}, {cl()}',lambda:f'the {n()} {pp()} is {a()}']
    Q=[lambda:f'{c(["did","can","will","should","could"])} {su()} {base()}',lambda:f'{c(["where","when","why","how"])} did {su()} {base()}',lambda:f'what is {np()}',lambda:f'who {c(V)} {np()}',lambda:f'do you {base()}',lambda:f'is {np()} {a()}',lambda:f'are you {a()}']
    if r.random()<.15:s=c(Q)();e='?'
    else:s=c(F)();e='.' if r.random()<.93 else '!'
    return s[0].upper()+s[1:]+e
def make(n,seed):
    r=random.Random(seed);o=set()
    while len(o)<n:
        s=gen(r)
        if len(s.split())<=15 and len(s)<=100:o.add(s)
    return sorted(o,key=lambda x:r.random())
# hand-written, for choosing settings (the 40 of quant.py are the final test and are never used here)
VAL='''My phone died in the middle of the call.|Would you like some more tea?|They promised to come back before sunrise.|The window rattled whenever a truck went by.|Nothing makes sense until you read the last page.|I forgot my umbrella at the restaurant again.|Our plane lands at a quarter past nine.|The old man fed the pigeons every single day.|Why does the sky turn orange in the evening?|She laughed so hard that she spilled her drink.|You can stay here as long as you need.|This soup needs a little more salt.|The kids built a castle out of cardboard.|Honestly, I never liked that painting.|The road gets narrow after the second bridge.|A stranger helped me carry my suitcase.|Winter arrived earlier than we expected.|The secret ingredient is a spoonful of honey.|He keeps every ticket from every concert.|Could someone turn down the music, please?|The river was frozen from one side to the other.|It takes courage to ask for help.|We danced in the kitchen until midnight.|The library smells like dust and old paper.|Her voice was calm, but her hands were shaking.|Put the keys back where you found them.|Somewhere far away, a bell was ringing.|The recipe is simple, yet nobody gets it right.|I will write to you as soon as I arrive.|Dogs understand more than we think.'''.split('|')
if __name__=='__main__':
    for s in make(25,1):print(s)
    print(len(tok),'token words')
