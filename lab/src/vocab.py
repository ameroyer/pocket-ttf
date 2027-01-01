import sys,os,json;S=os.environ['POCKET_WORK'];os.environ['FACE']='Regular';sys.path.insert(0,S+'/q');sys.argv=['x','8','0','0','x'];from quant import *
a,n=H['vocab'];json.dump([p for p,_ in json.loads(bytes(B0[a:a+n]))],open(S+'/t/vocab.json','w'))
