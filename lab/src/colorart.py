# run inside tocolor.py: the coloured letters and the PocketPals, added as glyphs
import pocketart as PA
from fontTools.ttLib.tables._g_l_y_f import GlyphComponent
VCOL=['3484f0','5cc6f0','9272f6','f670ba','ff665c','ff9636','f7c834','80ce52','24ba96','d040e0','b8743a','d4a5f5']   # see big day bed cat hot cup go moon my out boy
colr={};cvar={}   # cvar[glyph][v]: the same letter in colour v
def same(g):   # a glyph that reuses another one's outline
    c=GlyphComponent();c.glyphName=g;c.x=c.y=0;c.flags=0x204;z=Glyph();z.numberOfContours=-1;z.components=[c];return z
for g in letters+signs:
    for l,x in enumerate(var[g]):
        cvar[x]=[]
        for v in range(NV):n=f'{x}:{v}';add(n,same(x),adv[x][0]+(100*(v+1) if DEBUG else 0),adv[x][1]);cvar[x].append(n);colr[n]=[(x,v)]
pts=[g for g,ch in char.items() if ch in '.,;:…-–—']   # these only take a colour, not a height
for x in pts:
    cvar[x]=[]
    for v in range(NV):n=f'{x}:{v}';add(n,same(x),adv[x][0]+(100*(v+1) if DEBUG else 0),adv[x][1]);cvar[x].append(n);colr[n]=[(x,v)]
OPEN=4;PSC=11;PDX=70-2*PSC;LAY=[]
pl=lambda p:PA.outline(p,PSC,PDX,187)
def put(n,p):g=pl(p);g.recalcBounds(None);add(n,g,0,g.xMin)   # drawn to the right of the text without taking room, so the cursor stays next to the letter
for i,(p,c) in enumerate(PA.body()):put(f'pal{i}',p);LAY.append((f'pal{i}',NV+c))
from pathops import op,PathOp
sil=PA.join(*[p for p,c in PA.body() if c==PA.DARK]);hole=PA.rect(62.5,66.5,85,85,14.5);eyes=PA.join(PA.ell(86,97,6.6,6.6),PA.ell(124,97,6.6,6.6))
def pal(n,m):   # plain version for apps without colour: a silhouette with a face cut out
    put('m'+n,m);put(n,PA.join(op(sil,hole,PathOp.DIFFERENCE),eyes,m));colr[n]=LAY+[('m'+n,NV+PA.DARK)];return n
opening=lambda l:min(OPEN-1,int(l*OPEN/LEVELS));mouths=[[pal(f'pal.{v}.{o}',PA.mouth(v,[.3,.55,.8,1.05][o])) for o in range(OPEN)] for v in range(NV)];quiet=pal('pal.quiet',PA.smile())
