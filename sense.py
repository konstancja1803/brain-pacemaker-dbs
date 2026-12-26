"""Sensing ablation: how much energy is lost because the controller sees a filtered, noisy signal?
Every threshold setting of the paper's grid is run on the 60 test patients in four sensing conditions."""
import numpy as np, pickle, sys, itertools
from multiprocessing import Pool
import sim
from sim import *
r=pickle.load(open('results.pkl','rb')); K,D,S=r['Kte'],r['Dte'],r['Ste']
TH=[0.15,0.20,0.25,0.30,0.35,0.40]; AM=[0.2,0.3,0.4,0.5,0.6,0.8]
COND={'baseline':(0.04,0.02),'no_noise':(0.04,0.0),'no_filter':(0.02,0.02),'ideal':(0.02,0.0)}
def job(a):
    c,th,am=a; sim.TAU_OBS,sim.OBS_NOISE=COND[c]
    o=sim.simulate(K,D,S,Threshold(th*np.ones(60),am*np.ones(60)),T=32,seed=9200)
    return (c,th,am,o['burst'],o['energy'])
if __name__=='__main__':
    jobs=[(c,th,am) for c in COND for th in TH for am in AM]
    with Pool(2) as p: out=p.map(job,jobs,chunksize=1)
    pickle.dump(out,open('sense.pkl','wb')); print('done')
