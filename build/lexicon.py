"""Small hand-made pronunciation list and a sentence maker, used to check sound colours."""
import random
LEX={w:p.split() for w,p in (l.split(':') for l in '''the:DH AH|a:AH|and:AE N D|on:AA N|in:IH N|with:W IH DH|by:B AY|to:T UW|my:M AY|his:HH IH Z
cat:K AE T|mat:M AE T|hat:HH AE T|bag:B AE G|map:M AE P|van:V AE N|lamb:L AE M|cab:K AE B|black:B L AE K|flat:F L AE T|sad:S AE D|mad:M AE D|tan:T AE N|sat:S AE T|ran:R AE N|had:HH AE D|grabbed:G R AE B D
bee:B IY|tree:T R IY|sheep:SH IY P|leaf:L IY F|cheese:CH IY Z|queen:K W IY N|green:G R IY N|neat:N IY T|sweet:S W IY T|cheap:CH IY P|sees:S IY Z|needs:N IY D Z|keeps:K IY P S
moon:M UW N|boot:B UW T|spoon:S P UW N|goose:G UW S|shoe:SH UW|roof:R UW F|blue:B L UW|cool:K UW L|new:N UW|rude:R UW D|moved:M UW V D|used:Y UW Z D|chews:CH UW Z
bed:B EH D|hen:HH EH N|desk:D EH S K|bell:B EH L|nest:N EH S T|web:W EH B|red:R EH D|wet:W EH T|best:B EH S T|left:L EH F T|held:HH EH L D|met:M EH T|sends:S EH N D Z
fish:F IH SH|pig:P IH G|ship:SH IH P|king:K IH NG|brick:B R IH K|lid:L IH D|big:B IH G|thin:TH IH N|pink:P IH NG K|quick:K W IH K|hid:HH IH D|kicked:K IH K T|fills:F IH L Z
boat:B OW T|goat:G OW T|nose:N OW Z|stone:S T OW N|coat:K OW T|bowl:B OW L|cold:K OW L D|slow:S L OW|old:OW L D|low:L OW|chose:CH OW Z|knows:N OW Z|drove:D R OW V
kite:K AY T|bike:B AY K|pie:P AY|mice:M AY S|knife:N AY F|slide:S L AY D|white:W AY T|nice:N AY S|bright:B R AY T|shy:SH AY|likes:L AY K S|finds:F AY N D Z|rides:R AY D Z
cake:K EY K|snake:S N EY K|train:T R EY N|plate:P L EY T|snail:S N EY L|whale:W EY L|grey:G R EY|great:G R EY T|late:L EY T|brave:B R EY V|made:M EY D|takes:T EY K S|paints:P EY N T S
dog:D AA G|fox:F AA K S|clock:K L AA K|frog:F R AA G|rock:R AA K|box:B AA K S|hot:HH AA T|odd:AA D|soft:S AA F T|long:L AA NG|got:G AA T|dropped:D R AA P T|wants:W AA N T S
duck:D AH K|cup:K AH P|bus:B AH S|nut:N AH T|truck:T R AH K|bun:B AH N|fun:F AH N|young:Y AH NG|dull:D AH L|lucky:L AH K IY|cut:K AH T|loves:L AH V Z|jumps:JH AH M P S'''.replace('\n','|').split('|'))}
G=[w.split() for w in ['the cat mat hat bag map van lamb cab','bee tree sheep leaf cheese queen','moon boot spoon goose shoe roof','bed hen desk bell nest web','fish pig ship king brick lid','boat goat nose stone coat bowl','kite bike pie mice knife slide','cake snake train plate snail whale','dog fox clock frog rock box','duck cup bus nut truck bun']];G[0]=G[0][1:]
A=[w.split() for w in ['black flat sad mad tan','green neat sweet cheap','blue cool new rude','red wet best left','big thin pink quick','cold slow old low','white nice bright shy','grey great late brave','hot odd soft long','fun young dull lucky']]
V=[w.split() for w in ['sat ran had grabbed','sees needs keeps','moved used chews','held met sends','hid kicked fills','chose knows drove','likes finds rides','made takes paints','got dropped wants','cut loves jumps']]
VOW='AE IY UW EH IH OW AY EY AA AH'.split()
def sentence(r,hold=False):
    """hold=False leaves out the last word of each list; hold=True uses only those left out."""
    p=lambda X:(lambda L:r.choice([w for i,w in enumerate(L) if (i==len(L)-1)==hold]))(r.choice(X))
    s=[r.choice(['the','my','his','a']),p(A),p(G),p(V),r.choice(['the','my','a']),p(A),p(G)]
    if r.random()<.5:s+=[r.choice(['on','in','with','by']),r.choice(['the','his']),p(G)]
    return s
