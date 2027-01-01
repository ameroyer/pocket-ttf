# the tree of vowel colours: loading, and reading it letter by letter
CM=torch.cat([torch.zeros(1,dtype=torch.long),torch.tensor([ix[CH[i-1].lower()] if CH[i-1].isupper() else i for i in range(1,NC)])]);NCV=int(CM.max())+1   # for vowels a capital is read like its small letter
CAPO=[0,1,-1,2,-2];CAPS=[i for i in range(1,NC) if CH[i-1].isupper()]   # where the tree may ask: is this letter a capital?
load_tree=lambda f:json.load(open(f))
def prune(N,off,keep):   # the first `keep` questions (the most useful come first), without questions whose answers all lead to the same colour
    def go(i):
        z=N[i];c=int(np.argmax(z['p']))
        if 'q' not in z or z['y']>2*keep:return ['leaf',c]
        y,n=go(z['y']),go(z['n'])
        if y[0]=='leaf' and y==n:return y
        s=z['s']
        if z['q']>=len(off):   # a question about capitals
            if 0 in s:y,n=n,y
            return ['ask',CAPO[z['q']-len(off)],CAPS,y,n]
        if 0 in s:s=[c for c in range(1,NCV) if c not in s];y,n=n,y   # 0 = no letter there: a font can only ask about letters that exist
        return ['ask',off[z['q']],[x for x in range(1,NC) if int(CM[x]) in s],y,n]
    return go(0)
def levels(t):   # level by level: ('leaf',colour) or ('ask',offset,letters,index of yes,index of no) in the next level
    L=[];cur=[t]
    while cur:
        nx=[];o=[]
        for z in cur:
            if z[0]=='leaf':o.append(z);continue
            o.append([*z[:3],len(nx),len(nx)+1]);nx+=[z[3],z[4]]
        L.append(o);cur=nx
    return L
def colours(t,codes):   # the tree's answer for each character
    c=[int(x) for x in codes];o=[]
    for i in range(len(c)):
        z=t
        while z[0]=='ask':j=i+z[1];z=z[3] if 0<=j<len(c) and c[j] in z[2] else z[4]
        o.append(z[1])
    return o
