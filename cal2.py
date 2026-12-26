import numpy as np, pickle, itertools
from sim import *
import red
r=pickle.load(open('results.pkl','rb'))
K,D,S=r['Ktr'],r['Dtr'],r['Str']
As=[0.0,0.1,0.2,0.3]
full={A:simulate(K,D,S,Continuous(A*np.ones(60)) if A>0 else NoStim(),T=32,seed=21)['burst'] for A in As}
tab=[]
for zeta,eta in itertools.product([1,1.5,2,3,4],[0.35,0.5,0.65,0.8]):
    red.ZETA=zeta; red.ETA=eta; e=0; line=[]
    for A in As:
        b,_=red.sim_red(K,D,S,A=A,T=32,seed=23); e+=(b.mean()-full[A].mean())**2+0.3*(np.corrcoef(b,full[A])[0,1]-0.7 if A<0.3 else 0)**2*0; line.append(round(b.mean(),3))
    tab.append((e,zeta,eta,line)); 
tab.sort(key=lambda x:x[0])
print('full',[round(full[A].mean(),3) for A in As])
for t in tab[:6]: print(t)
pickle.dump(tab[0][1:3],open('zeta_eta.pkl','wb'))
