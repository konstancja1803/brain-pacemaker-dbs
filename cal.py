import numpy as np, pickle
from sim import *
import red
r=pickle.load(open('results.pkl','rb'))
Ktr,Dtr,Str=r['Ktr'],r['Dtr'],r['Str']
As=[0.1,0.2,0.3]
full={A:simulate(Ktr,Dtr,Str,Continuous(A*np.ones(60)),T=32,seed=21)['burst'] for A in As}
best=None
for eta in [0.3,0.4,0.5,0.6,0.7,0.8,1.0]:
    red.ETA=eta; e=0; line=[]
    for A in As:
        b,_=red.sim_red(Ktr,Dtr,Str,A=A,T=32,seed=23); e+=(b.mean()-full[A].mean())**2; line.append((round(full[A].mean(),3),round(b.mean(),3)))
    print(eta,round(e,5),line)
    if best is None or e<best[1]: best=(eta,e)
print('best',best)
pickle.dump(best[0],open('eta.pkl','wb'))
