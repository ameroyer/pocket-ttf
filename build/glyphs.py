"""Outlines for the tall letters (GLYPHS in site/letters.js), with the font's own narrow and wide shapes.
usage: python build/glyphs.py site/PocketTTF-Letters.woff2 site/letters.js
Each glyph: [width, contours, narrow width - width, wide width - width]. A contour is x, y, narrow dx, narrow dy, wide dx, wide dy per point, x and y stored as steps."""
import sys, json, re, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../lab/src'))
from strokes import split, isy
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.basePen import decomposeQuadraticSegment
VAL = {}
def outlines(wd):
    f = instancer.instantiateVariableFont(TTFont(sys.argv[1]), {'wght': 600, 'wdth': wd}); cm = f.getBestCmap(); gs = f.getGlyphSet(); out = {}
    for u, n in cm.items():
        p = DecomposingRecordingPen(gs); gs[n].draw(p); C = []; VAL.setdefault(u, {})[wd] = p.value
        if isy(chr(u)): p.value = split([VAL[u][100], p.value])[1]; cur = None
        for op, a in p.value:
            if op == 'moveTo': C.append([a[0]]); cur = a[0]
            elif op == 'lineTo': C[-1].append(a[0]); cur = a[0]
            elif op == 'qCurveTo':
                if a[-1] is None: raise SystemExit('contour without on-curve point: ' + n)
                for c, e in decomposeQuadraticSegment(a):
                    for t in (.5, 1): C[-1].append(tuple((1-t)**2*cur[k] + 2*t*(1-t)*c[k] + t*t*e[k] for k in (0, 1)))
                    cur = e
        out[chr(u)] = (f['hmtx'][n][0], C)
    return out
s = open(sys.argv[2]).read(); i = s.index('const GLYPHS=') + 13; old, n = json.JSONDecoder().raw_decode(s[i:])
A, B, D = outlines(100), outlines(75), outlines(125); G = {}
for c in old:
    (w, P), (wn, N), (ww, W) = A[c], B[c], D[c]; cs = []
    for p, q, r in zip(P, N, W, strict=True):
        o = []; x = y = 0
        for a, b, d in zip(p, q, r, strict=True):
            X, Y = round(a[0]), round(a[1]); o += [X-x, Y-y, *(round(k[j]-a[j]) for k in (b, d) for j in (0, 1))]; x, y = X, Y
        cs.append(o)
    G[c] = [w, cs, wn-w, ww-w]
open(sys.argv[2], 'w').write(s[:i] + json.dumps(G, separators=(',', ':'), ensure_ascii=False) + s[i+n:]); print(len(G), 'glyphs, widths same as before:', all(abs(G[c][0]-old[c][0]) <= 1 for c in old))
