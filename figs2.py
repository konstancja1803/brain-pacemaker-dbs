import numpy as np, pickle, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import opt, red
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
BL,OR,GR,PU='#1f4e79','#d35400','#1e8449','#7d3c98'
r=pickle.load(open('results.pkl','rb')); K,D,S=r['Kte'],r['Dte'],r['Ste']
# ---- Fig 5: validation of the reduced model
v=pickle.load(open('val_red.pkl','rb'))['rows']
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
A=[x[0] for x in v]; ax[0].plot(A,[x[1] for x in v],'o-',c=BL,label='full simulation'); ax[0].plot(A,[x[2] for x in v],'s--',c=OR,label='reduced model')
ax[0].set_xlabel('constant stimulation amplitude A (rad)'); ax[0].set_ylabel('mean burst fraction'); ax[0].legend(frameon=False); ax[0].set_title('Average over 60 test patients')
ax[1].plot(A,[x[5] for x in v],'o-',c=BL); ax[1].plot(A,[x[6] for x in v],'s--',c=OR)
ax[1].set_xlabel('constant stimulation amplitude A (rad)'); ax[1].set_ylabel('share of patients controlled'); ax[1].set_title('Burst fraction $\\leq$ 0.10')
plt.tight_layout(); plt.savefig('fig5_reduced.png',dpi=200); plt.close()
# ---- Fig 6: optimal control in the reduced model
res=pickle.load(open('opt1.pkl','rb')); b0=np.array([x['b0'] for x in res])
i=int(np.argmin(abs(b0-np.median(b0))))
P,dt,pts,pols=opt.pareto_opt(K[i],D[i],S[i])
fig,ax=plt.subplots(1,3,figsize=(7.4,2.7))
k=min(range(len(pts)),key=lambda k:abs(pts[k][0]-0.05)); pol=np.maximum.accumulate(pols[k])
ax[0].step(opt.RG,opt.AG[pol],where='mid',c=BL,lw=2); ax[0].axvline(0.4,c='#c0392b',ls=':'); ax[0].set_xlabel('synchrony R'); ax[0].set_ylabel('optimal amplitude A (rad)'); ax[0].set_title('Optimal feedback rule'); ax[0].set_xlim(0,0.9)
bo=np.array([[p[0],p[1]] for p in pts]); bo=bo[np.argsort(bo[:,0])]
ax[1].plot(bo[:,0],bo[:,1],'-',c=BL,lw=2,label='optimal (lower bound)')
th=[];
for t in np.arange(0.1,0.46,0.02):
    for m in range(1,opt.AG.size):
        th.append(opt.evaluate(P,np.where(opt.RG>t,m,0)))
th=np.array(th); 
# Pareto front of threshold family
order=np.argsort(th[:,0]); f=[];best=1e9
for b,e in th[order]:
    if e<best: f.append((b,e)); best=e
f=np.array(f); ax[1].plot(f[:,0],f[:,1],'-',c=GR,lw=2,label='best threshold')
cc=np.array([opt.evaluate(P,np.full(opt.J,m)) for m in range(opt.AG.size)]); ax[1].plot(cc[:,0],cc[:,1],'-',c=OR,lw=2,label='constant')
ax[1].set_xlim(0,0.5); ax[1].set_ylim(0,0.2); ax[1].set_xlabel('burst fraction'); ax[1].set_ylabel('energy (rad$^2$/pulse)'); ax[1].legend(frameon=False,fontsize=7); ax[1].set_title('One patient')
t=np.array([x[('thr',0.05)]/x[('opt',0.05)] for x in res if x['b0']>0.05 and x[('opt',0.05)]>0])
ax[2].hist(t,bins=np.arange(1,1.9,0.05),color=GR); ax[2].axvline(np.median(t),c='k',ls='--'); ax[2].set_xlabel('threshold energy / optimal energy'); ax[2].set_ylabel('patients'); ax[2].set_title('60 patients, target 0.05')
plt.tight_layout(); plt.savefig('fig6_optimal.png',dpi=200); plt.close()
# ---- Fig 7: deployment in the full simulator
dep=pickle.load(open('deploy.pkl','rb')); MARG=[0.2,0.4,0.6,0.8,1.0,1.25,1.6]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for a,tag in zip(ax,['oracle','twin']):
    for kind,col,lab,mk in [('opt',PU,'model-optimal policy','s'),('thr',GR,'threshold (tuned on model)','o'),('thrTrue',BL,'threshold, sees true R','^')]:
        xs=[(dep[tag][(kind,m)][0]<=0.10).mean()*100 for m in MARG]; ys=[dep[tag][(kind,m)][1].mean() for m in MARG]
        a.plot(xs,ys,mk+'-',c=col,label=lab,ms=4)
    a.set_title('parameters from the '+('patient' if tag=='oracle' else 'twin')); a.set_xlabel('patients controlled (%)')
ax[0].set_ylabel('mean energy (rad$^2$/pulse)'); ax[0].legend(frameon=False,fontsize=7)
plt.tight_layout(); plt.savefig('fig7_deploy.png',dpi=200); plt.close()
print('ok',i,np.median(t),np.percentile(t,[25,75]))
