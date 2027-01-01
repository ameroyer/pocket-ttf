# the C part is compiled by setup.sh
import ctypes,numpy as np,os
_l=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'bestpath.lib'));_l.best.restype=ctypes.c_float;_p=lambda a:a.ctypes.data_as(ctypes.c_void_p)
def best(B,into,start,end):   # into[j]: [(state before, cost)]
    T,n=B.shape;B=np.ascontiguousarray(B,'f4');fr=np.r_[0,np.cumsum([len(x) for x in into])].astype('i4');a=np.array([y[0] for x in into for y in x]+[0],'i4');c=np.array([y[1] for x in into for y in x]+[0],'f4');s=np.ascontiguousarray(start,'f4');e=np.ascontiguousarray(end,'f4');o=np.zeros(T,'i4')
    v=_l.best(T,n,_p(B),_p(fr),_p(a),_p(c),_p(s),_p(e),_p(o));return o,v
