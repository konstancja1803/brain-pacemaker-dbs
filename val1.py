import numpy as np, pickle
from sim import *
from red import *
r=pickle.load(open('results.pkl','rb'))
K,D,S=r['Ktr'],r['Dtr'],r['Str']
full=simulate(K,D,S,NoStim(),T=32,seed=5)
print('train full: burst',full['burst'].mean(),'meanR',full['meanR'].mean())
for b in [0.6,0.8,1.0,1.25,1.5,2.0]:
    bb,m=sim_red(K,D,S,T=32,seed=7,b=b)
    print('b',b,'corr',round(np.corrcoef(bb,full['burst'])[0,1],3),'burst red',round(bb.mean(),3),'meanR red',round(m.mean(),3),'rmse',round(np.sqrt(((bb-full['burst'])**2).mean()),3))
