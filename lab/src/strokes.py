import unicodedata
CUT=(125,375)   # on the long strokes of a y: where stretching starts and ends, so its two strokes stay joined when it grows
def split(vals):
    """vals: the same outline at several widths. Adds points to the long straight strokes, at the same place in each."""
    out=[[] for _ in vals];cur=start=None
    for ops in zip(*vals):
        op=ops[0][0];ends=[a[1][-1] for a in ops] if op in('moveTo','lineTo','qCurveTo') else start
        if op=='moveTo':start=ends
        if op in('lineTo','closePath') and abs(ends[0][1]-cur[0][1])>300:
            for t in sorted((Y-cur[0][1])/(ends[0][1]-cur[0][1]) for Y in CUT):
                if 0<t<1:
                    for o,c,e in zip(out,cur,ends):o.append(('lineTo',(tuple(c[k]+t*(e[k]-c[k]) for k in(0,1)),)))
        for o,x in zip(out,ops):o.append(x)
        cur=ends
    return out
isy=lambda ch:unicodedata.normalize('NFD',ch)[0]=='y'
