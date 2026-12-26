import numpy as np, pickle
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
out=pickle.load(open('sense.pkl','rb'))
conds=['baseline','no_noise','no_filter','ideal']
pts={c:[] for c in conds}
for c,th,am,b,e in out: pts[c].append((th,am,(b<=0.10).mean()*100,e.mean(),b,e))
def front(c):
    p=sorted([(x[2],x[3]) for x in pts[c]],key=lambda t:(-t[0],t[1])); f=[]; best=1e9
    # cheapest energy for at least s% controlled
    levels=sorted(set(x[2] for x in pts[c]))
    return [(s,min(x[3] for x in pts[c] if x[2]>=s-1e-9)) for s in levels]
def cheapest(c,lv): 
    v=[x[3] for x in pts[c] if x[2]>=lv-1e-9]; return min(v) if v else np.nan
tab={}
for lv in (80,90,95,98,100):
    tab[lv]={c:cheapest(c,lv) for c in conds}; print(lv,{c:round(tab[lv][c],4) for c in conds})
cols={'baseline':'#c0392b','no_noise':'#d68910','no_filter':'#1f4e79','ideal':'#1e8449'}
lab={'baseline':'filter 40 ms + noise (baseline)','no_noise':'filter, no noise','no_filter':'noise, no filter','ideal':'ideal sensor'}
fig,ax=plt.subplots(figsize=(4.6,3.1))
for c in conds:
    f=front(c); xs=[a for a,b in f]; ys=[b for a,b in f]
    ax.step(xs,ys,where='post',c=cols[c],lw=2,label=lab[c])
ax.set_xlabel('patients controlled (%) (one setting for all)'); ax.set_ylabel('cheapest energy (rad$^2$/pulse)'); ax.set_xlim(40,101); ax.legend(frameon=False,fontsize=7)
plt.tight_layout(); plt.savefig('fig8_sensing.png',dpi=200)
pickle.dump(tab,open('sense_tab.pkl','wb'))
for c in conds: print(c,'best success',max(x[2] for x in pts[c]))
