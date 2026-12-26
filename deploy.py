import numpy as np, pickle, time
from sim import *
import opt, red
r=pickle.load(open('results.pkl','rb'))
Kte,Dte,Ste=r['Kte'],r['Dte'],r['Ste']
Ktw,Dtw,Stw=r['Kt'],r['Dt'],r['St']
M=60; MARG=[0.2,0.4,0.6,0.8,1.0,1.25,1.6]; TGT=0.05

class TableCtrl:
    def __init__(self,tab): self.tab=tab   # (B,J) amplitude per state
    def reset(self,B): pass
    def act(self,robs,R=None):
        idx=np.clip((robs/opt.H).astype(int),0,opt.J-1); return self.tab[np.arange(robs.size),idx]
class ThresholdTrue(Threshold):
    def act(self,robs,R=None): return super().act(R,R)

def tune(K,D,S):
    tabs={m:np.zeros((M,opt.J)) for m in MARG}; thr={m:np.zeros((M,2)) for m in MARG}; keep=np.ones(M,bool)
    for i in range(M):
        P,dt,pts,pols=opt.pareto_opt(K[i],D[i],S[i]); b0,_=opt.evaluate(P,np.zeros(opt.J,int))
        for m in MARG:
            tg=m*TGT
            ok=[k for k,p in enumerate(pts) if p[0]<=tg]
            if b0<=tg or not ok:
                pol=np.zeros(opt.J,int)       # model says: no treatment needed
            else:
                k=min(ok,key=lambda k:pts[k][1]); pol=pols[k]
            pol=np.maximum.accumulate(pol)    # monotone: more synchrony -> at least as much stimulation
            tabs[m][i]=opt.AG[pol]
            tp=opt.best_threshold_params(P,tg) if b0>tg else None
            thr[m][i]=tp if tp is not None else (9.9,0.0)
    return tabs,thr
def evaluate_set(tabs,thr,tag):
    out={}
    for m in MARG:
        o=simulate(Kte,Dte,Ste,TableCtrl(tabs[m]),T=32,seed=9100); out[('opt',m)]=(o['burst'],o['energy'])
        o=simulate(Kte,Dte,Ste,Threshold(thr[m][:,0],thr[m][:,1]),T=32,seed=9100); out[('thr',m)]=(o['burst'],o['energy'])
        o=simulate(Kte,Dte,Ste,ThresholdTrue(thr[m][:,0],thr[m][:,1]),T=32,seed=9100); out[('thrTrue',m)]=(o['burst'],o['energy'])
        print(tag,m,{k:(round(float((v[0]<=0.10).mean()),2),round(float(v[1].mean()),4)) for k,v in out.items() if k[1]==m},flush=True)
    return out
t0=time.time()
res={}
for tag,(K,D,S) in {'oracle':(Kte,Dte,Ste),'twin':(Ktw,Dtw,Stw)}.items():
    tabs,thr=tune(K,D,S); print(tag,'tuned',round(time.time()-t0),flush=True)
    res[tag]=evaluate_set(tabs,thr,tag)
pickle.dump(res,open('deploy.pkl','wb'))
