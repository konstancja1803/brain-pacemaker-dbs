import numpy as np, pickle
from sim import *
from red import *
r=pickle.load(open('results.pkl','rb'))
K,D,S=r['Kte'],r['Dte'],r['Ste']
out={}
f1=simulate(K,D,S,NoStim(),T=32,seed=5)['burst']; f2=simulate(K,D,S,NoStim(),T=32,seed=6)['burst']
print('ceiling: full vs full other seed corr',round(np.corrcoef(f1,f2)[0,1],3),'rmse',round(np.sqrt(((f1-f2)**2).mean()),3))
out['ceil']=(np.corrcoef(f1,f2)[0,1],np.sqrt(((f1-f2)**2).mean()))
rows=[]
for A in [0.0,0.1,0.2,0.3,0.4]:
    fb=simulate(K,D,S,Continuous(A*np.ones(60)),T=32,seed=11)['burst'] if A>0 else f1
    rb,_=sim_red(K,D,S,A=A,T=32,seed=13)
    rows.append((A,fb.mean(),rb.mean(),np.corrcoef(fb,rb)[0,1],np.sqrt(((fb-rb)**2).mean()),(fb<=0.1).mean(),(rb<=0.1).mean()))
    print('A=%.1f full %.3f red %.3f corr %.3f rmse %.3f  controlled full %.2f red %.2f'%rows[-1])
pickle.dump(dict(rows=rows,ceil=out['ceil']),open('val_red.pkl','wb'))
