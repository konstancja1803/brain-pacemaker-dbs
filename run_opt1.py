import numpy as np, pickle, time
import opt, red
r=pickle.load(open('results.pkl','rb'))
K,D,S=r['Kte'],r['Dte'],r['Ste']
res=[]
for i in range(60):
    P,dt,pts,pols=opt.pareto_opt(K[i],D[i],S[i])
    b0,_=opt.evaluate(P,np.zeros(opt.J,int))
    row=dict(i=i,b0=b0)
    for tgt in (0.05,0.10):
        row[('opt',tgt)]=opt.hull_bound(np.vstack([pts,[b0,0,0]]),tgt) if b0>tgt else 0.0
        row[('det',tgt)]=opt.cheapest(pts,tgt) if b0>tgt else 0.0
        row[('cont',tgt)]=opt.best_continuous(P,tgt) if b0>tgt else 0.0
        row[('thr',tgt)]=opt.best_threshold(P,tgt) if b0>tgt else 0.0
    res.append(row)
pickle.dump(res,open('opt1.pkl','wb'))
b0=np.array([x['b0'] for x in res])
print('untreated burst (reduced chain): median',np.median(b0),'n>0.10',(b0>0.10).sum(),'n>0.05',(b0>0.05).sum())
for tgt in (0.05,0.10):
    m=b0>tgt
    o=np.array([x[('opt',tgt)] for x in res])[m];t=np.array([x[('thr',tgt)] for x in res])[m];c=np.array([x[('cont',tgt)] for x in res])[m];d=np.array([x[('det',tgt)] for x in res])[m]
    print('target',tgt,'n',m.sum(),'median opt %.4f det %.4f thr %.4f cont %.4f'%(np.median(o),np.median(d),np.median(t),np.median(c)),
      '| thr/opt median %.3f (IQR %.3f-%.3f) max %.3f | opt/cont %.3f | thr<opt violations %d'%(np.median(t/o),*np.percentile(t/o,[25,75]),(t/o).max(),np.median(o/c),(t<o*0.999).sum()))
