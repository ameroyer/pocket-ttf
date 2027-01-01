"""PocketPal (github.com/ameroyer/pocketpal, MIT) as flat font layers: [(outline, colour)], back to front. Same shapes as its ui.html, gradients become flat colours."""
import math
from pathops import Path,LineCap,LineJoin,union,simplify
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import parse_path
from fontTools.pens.transformPen import TransformPen
DARK,BODY,LIMB,WING,STUB,SCREEN,WHITE,CHEEK=range(8)
COL={DARK:'16403c',BODY:'6fdfbd',LIMB:'43cea5',WING:'49c9a8',STUB:'5fdcb8',SCREEN:'b2f3dd',WHITE:'ffffff',CHEEK:'a7d4f5'}
K=.5523
def ell(cx,cy,rx,ry):
    p=Path();q=p.getPen();q.moveTo((cx+rx,cy))
    for a,b,c in[((cx+rx,cy+K*ry),(cx+K*rx,cy+ry),(cx,cy+ry)),((cx-K*rx,cy+ry),(cx-rx,cy+K*ry),(cx-rx,cy)),((cx-rx,cy-K*ry),(cx-K*rx,cy-ry),(cx,cy-ry)),((cx+K*rx,cy-ry),(cx+rx,cy-K*ry),(cx+rx,cy))]:q.curveTo(a,b,c)
    q.closePath();return p
def rect(x,y,w,h,r):
    p=Path();q=p.getPen();k=r*(1-K);q.moveTo((x+r,y));q.lineTo((x+w-r,y));q.curveTo((x+w-k,y),(x+w,y+k),(x+w,y+r));q.lineTo((x+w,y+h-r));q.curveTo((x+w,y+h-k),(x+w-k,y+h),(x+w-r,y+h));q.lineTo((x+r,y+h));q.curveTo((x+k,y+h),(x,y+h-k),(x,y+h-r));q.lineTo((x,y+r));q.curveTo((x,y+k),(x+k,y),(x+r,y));q.closePath();return p
def svg(d,t=(1,0,0,1,0,0)):
    p=Path();parse_path(d,TransformPen(p.getPen(),t))
    if t[0]<0:p.reverse()   # a mirrored shape turns the other way round
    return p
def join(*ps):
    o=Path();union([c for p in ps for c in p.contours],o.getPen());return o
def stroke(p,w,cap=LineCap.ROUND_CAP):
    q=Path(p);q.stroke(w,cap,LineJoin.ROUND_JOIN,4);q.convertConicsToQuads();q.simplify(fix_winding=True);return q
def fat(p,w):return join(p,stroke(p,w))      # shape plus its outline
def body():
    L=[];W=['M0,4 Q-34,2 -50,-16 Q-26,-20 -6,-8 Z','M0,-4 Q-28,-18 -36,-42 Q-12,-34 2,-16 Z','M6,-10 Q-2,-34 8,-54 Q18,-34 14,-12 Z'];T=[(1,0,0,1,52,88),(-1,0,0,1,158,88)]
    for t in T:
        for d in W:p=svg(d,t);L+=[(fat(p,4.5),DARK),(stroke_in(p,4.5),WING)]
    for a in[(72,34,11,18),(100,30,11,22),(127,34,11,18),(30,84,20,11),(30,108,20,11),(160,84,20,11),(160,108,20,11)]:r=rect(*a,3);L+=[(fat(r,4),DARK),(rect(a[0]+2,a[1]+2,a[2]-4,a[3]-4,1),STUB)]
    for d in['M85,162 q-2,14 -6,18','M124,162 q2,14 6,18','M56,124 Q36,138 40,154','M154,126 Q180,118 188,98']:p=svg(d);L+=[(stroke(p,13),DARK),(stroke(p,6),LIMB)]
    L+=[(rect(45.25,49.25,119.5,119.5,28.75),DARK),(rect(50.75,54.75,108.5,108.5,23.25),BODY),(rect(59.5,63.5,91,91,17.5),DARK),(rect(62.5,66.5,85,85,14.5),SCREEN)]
    L+=[(join(ell(76,79,6.4,6.4),ell(88,72,2.7,2.7)),WHITE),(join(ell(76,112,8.5,5),ell(134,112,8.5,5)),CHEEK),(join(ell(86,97,6.6,6.6),ell(124,97,6.6,6.6)),DARK),(join(ell(88.3,94.6,2,2),ell(126.3,94.6,2,2)),WHITE)]
    return L
def stroke_in(p,w):   # the coloured part left inside the outline
    from pathops import op,PathOp;return op(p,stroke(p,w),PathOp.DIFFERENCE)
LOOK=[[.45,1,0],[.6,.65,0],[.6,.8,0],[.8,.55,0],[1,.5,0],[.95,.15,.15],[.8,.25,0],[.8,0,.8],[.55,0,1],[1,.4,0],[1,0,.35],[.7,0,.75]]   # see big day bed cat hot cup go moon my out boy: jaw, wide, round, as in the demo
def smile():return stroke(svg('M95,112 Q105,123 115,112'),4.5)
def mouth(v,g):   # v: which vowel, g: how open 0..1. PocketPal's own formula, as in the demo
    o,w,r=LOOK[v];o*=g;rx=max(2,6+5.5*w+2*o-3*r)*1.35;ry=max(1,1.2+11*o*(1-.55*w)+3.5*r*o)*1.35;return ell(105,117+ry*.22,rx,ry)
def outline(p,scale,dx,base):   # svg units -> font units, y up. base: the svg y of the feet
    from fontTools.pens.cu2quPen import Cu2QuPen
    g=TTGlyphPen(None);p=Path(p);p.convertConicsToQuads();p.draw(TransformPen(Cu2QuPen(g,1,reverse_direction=False),(scale,0,0,-scale,dx,base*scale)));return g.glyph()
if __name__=='__main__':
    from fontTools.pens.svgPathPen import SVGPathPen
    def d(p):q=SVGPathPen(None);p.draw(q);return q.getCommands()
    B=body();print(len(B),'layers');o=[]
    for n in range(9*3):
        m=mouth(n%9,[.35,.7,1][n//9]);o.append(f'<g transform="translate({n%9*215},{n//9*200-20})">'+''.join(f'<path fill="#{COL[c]}" d="{d(p)}"/>' for p,c in B+[(m,DARK)])+'</g>')
    open('pocket.html','w').write(f'<body style="margin:0;background:#1e1e1e"><svg viewBox="0 0 1935 600" width="1600">{"".join(o)}</svg>')
