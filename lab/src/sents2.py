import random,re,sents
from sents import gen,NM,P,V,I,tok,N,A
CON=[('did not',"didn't"),('was not',"wasn't"),('do not',"don't"),('Do not',"Don't"),('it is',"it's"),('It is',"It's"),('are not',"aren't"),('there is',"there's"),('There is',"There's"),('let us',"let's"),('Let us',"Let's"),('will not',"won't"),('can not',"can't"),('could not',"couldn't"),('would not',"wouldn't"),('should not',"shouldn't"),('This is',"That's"),('is not',"isn't"),('Are you',"You're"),('I think',"I've heard"),('they will',"they'll"),('she will',"she'll"),('I will',"I'll"),('you will',"you'll"),('we will',"we'll")]
SP=['as you know','I think','by the way','of course','maybe','in secret','just kidding','whatever that means','the red one','or so they say','at least I hope so','not that it matters','very quietly','finally','if you ask me','my favorite','between you and me','for once','again','who knows why','the best one','no really','sort of','as always']
INT=['Oh','Well','Hey','Wow','Yes','No','Look','Okay','Hmm','Please','Wait','Listen','Sorry','Hello','Stop','Really','Now','Finally','However','Anyway']
low=lambda s:s if s.split()[0].strip(".,!?") in NM or s.startswith(("I ","I'")) else s[0].lower()+s[1:]
def core(r):
    s=gen(r)
    if r.random()<.45:
        for a,b in r.sample(CON,len(CON)):
            if re.search(r'\b'+a+r'\b',s):s=re.sub(r'\b'+a+r'\b',b,s,count=1);break
    if r.random()<.15:s=re.sub(r'\b(my|your|his|her|their|our) (\w+)\b',lambda m:f"{m[1]} {r.choice(['sister','neighbor','teacher','brother','friend','cat','mother'])}'s {m[2]}",s,count=1)
    return s
def span(r,ws,l,o,c):   # wrap some words, keeping punctuation outside
    k=min(len(ws),r.choice([1,1,2,2,3,3,4,5]));i=r.randrange(len(ws)-k+1);ws=ws[:];m=re.match(r"^(.*?)([.,!?]*)$",ws[i+k-1]);ws[i+k-1]=m[1]+c+m[2];ws[i]=o+ws[i];return ws
def one(r):
    s=core(r);ws=s.split();x=r.random();c=r.choice
    if x<.16:return s
    if x<.27:return ' '.join(span(r,ws,0,'(',')'))
    if x<.35:   # an aside in brackets, inside or at the end
        i=r.randrange(1,len(ws)+1);a='('+(c(SP) if r.random()<.6 else low(core(r))[:-1])+')'
        if i==len(ws):return s[:-1]+' '+a+s[-1]
        return ' '.join(ws[:i]+[a]+ws[i:])
    if x<.38:return '('+s+')'
    if x<.46:return ' '.join(span(r,ws,0,'"','"'))
    if x<.49:return ' '.join(span(r,ws,0,"'","'"))
    if x<.56:   # someone speaks
        w=c(['said','asked','whispered','shouted','answered','replied']);n=c(NM+['she','he','they','my mother','the teacher'])
        return c([lambda:f'"{s[:-1]}{c([",",",","!","?"])}" {n} {w}.',lambda:f'{n[0].upper()+n[1:]} {w}, "{s}"',lambda:f'"{s}"'])()
    if x<.63:
        i=r.randrange(1,len(ws)+1);a=c(SP)
        return s[:-1]+', '+a+s[-1] if i==len(ws) else ' '.join(ws[:i-1]+[ws[i-1].rstrip(',')+',',a+',']+ws[i:])
    if x<.68:return ' '.join(w+',' if r.random()<.25 and w[-1].isalpha() and i<len(ws)-1 else w for i,w in enumerate(ws))
    if x<.73:return f'{c(INT)}{c([",",",","!",".","...","?"])} {s if r.random()<.5 else low(s)}'
    if x<.78:return s[:-1]+c([' - ',' - ',' — ',': ','; ','; ','... '])+low(core(r))
    if x<.82:
        i=r.randrange(1,max(2,len(ws)));return ' '.join(ws[:i])+c(['... ',' - ',': ',', '])+' '.join(ws[i:])
    if x<.86:return s[:-1]+c(['!','?','...','!!','?!','!'])
    if x<.90:return s[:-1]
    if x<.94:return s.lower() if r.random()<.5 else s[:-1].lower()
    return ', '.join(c(tok if r.random()<.3 else N) for _ in range(r.randint(2,6)))+c(['.','...','!',''])
def make(n,seed):
    r=random.Random(seed);o=set()
    while len(o)<n:
        s=one(r)
        while r.random()<.3 and len(s)<70:s+=('' if s[-1] in '.!?")' else '.')+' '+one(r)
        s=re.sub(r'\s+',' ',s).strip()
        if len(s)<=130 and len(s.split())<=22 and re.search('[a-z]',s):o.add(s)
    return sorted(o,key=lambda x:r.random())
# hand-written. VAL picks settings, TEST is only for the final score
VAL=sents.VAL+'''He finally called (after three weeks).|My cousin (the tall one) plays the drums.|I bought milk, eggs, bread, and butter.|"Come here," she said, "and look at this."|It's late; we should go.|Wait... did you hear that?|She said "maybe", not "yes".|There's only one rule: have fun!|We were lost (again) in the old town.|Don't touch that! It's hot.|The book's cover, faded and torn, was beautiful.|No. Not today.|I'd say it's fine - but ask her first.|(This part is a secret.)|Everyone's asleep, so be quiet.|Is it raining? I can't tell.|the quick brown fox jumps over the lazy dog|They've never met, have they?|Red, green, blue.|He isn't "lost", he's "exploring".'''.split('|')
TEST='''I love this song (even if nobody else does).|The mayor (a former clown) opened the new bridge.|We could leave now (or wait for the rain to stop).|She smiled (barely) and walked away.|(Please don't tell anyone about this.)|My plan is simple (well, almost simple).|The word "home" means something different to everyone.|"Where are you going?" he asked.|He called it a "small" problem.|My sister whispered, "Don't look behind you."|She calls her car "the beast".|"Never again," said the captain.|After dinner, we played cards, told stories, and laughed.|Paris, London, and Rome are lovely in spring.|My friend, who hates flying, took the train.|Yes, no, maybe, I don't know.|If you're hungry, there's soup on the stove.|Slowly, very slowly, the door opened.|I came. I saw. I left.|It was cold. The wind howled. Nobody spoke.|He's here. Hide the cake!|Stop. Think. Try again.|The show is over. You can go home now.|One day it snowed. The next day it was gone.|I can't believe it's already over.|They're sure we won't notice.|It's my brother's guitar, isn't it?|You shouldn't've eaten the whole cake.|The dog's bowl is empty, and he's not happy.|Who's there? What do you want?|There are two choices: stay or go.|I was tired - really tired - but I kept walking.|The lights went out; everyone screamed.|Well... that didn't work.|Wow! What a view!|can you help me find my glasses'''.split('|')
KIND=['brackets']*6+['quotes']*6+['commas']*6+['several sentences']*6+['apostrophes']*6+['other signs']*6
if __name__=='__main__':
    for s in make(40,3):print(s)
    assert len(TEST)==len(KIND)
