import sys; sys.path.insert(0,'/home/claude/dbs')
import numpy as np, pickle
from sim import *
# one illustrative virtual patient (original-prior-like), 12 s, untreated / continuous / threshold
sw=np.array([12.0]); K=kc(sw)*1.2; D=np.array([3.0])
out={}
for name,c in (('none',NoStim()),('cont',Continuous(np.array([0.5]))),('thr',Threshold(np.array([0.40]),np.array([0.5])))):
    o=simulate(K,D,sw,c,T=12.0,seed=11,keep=True)
    out[name]=dict(R=o['R'][:,0],A=o['A'][:,0] if 'A' in o else None,energy=o['energy'][0],burst=o['burst'][0])
    print(name,round(o['burst'][0],3),round(o['energy'][0],4))
pickle.dump(out,open('/home/claude/comic/traces.pkl','wb'))
