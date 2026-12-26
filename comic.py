import numpy as np, pickle, textwrap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from scipy.interpolate import splprep, splev
plt.rcParams['font.family']='serif'; plt.rcParams['font.serif']=['TeX Gyre Termes','Liberation Serif','DejaVu Serif']
plt.rcParams['mathtext.fontset']='stix'
tr=pickle.load(open('/home/claude/comic/traces.pkl','rb'))
INK='#111111'; BLUE='#1f6fa8'; PAPER='#fbf9f4'; GREY='#5f5f5f'
W,H=6.4,5.05; GAP=0.12; BAN=0.26
PW=(W-2*GAP)/3; PH=(H-GAP-BAN-0.04)/2
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
def panel_origin(i):
    r,c=divmod(i,3); return c*(PW+GAP), H-0.02-(r+1)*PH-r*GAP
CAPW=40
def frame(i,title,cap):
    x0,y0=panel_origin(i)
    ax.add_patch(FancyBboxPatch((x0,y0),PW,PH,boxstyle='round,pad=0,rounding_size=0.05',fc=PAPER,ec=INK,lw=1.1,zorder=1))
    ax.add_patch(Circle((x0+0.17,y0+PH-0.17),0.095,fc=INK,ec=INK,zorder=3))
    ax.text(x0+0.17,y0+PH-0.172,str(i+1),color='white',ha='center',va='center',fontsize=8,fontweight='bold',zorder=4)
    ax.text(x0+0.32,y0+PH-0.17,title,ha='left',va='center',fontsize=9,fontweight='bold',zorder=4)
    ax.plot([x0+0.08,x0+PW-0.08],[y0+PH-0.31,y0+PH-0.31],color=INK,lw=0.5,zorder=2)
    ax.text(x0+0.1,y0+0.07,'\n'.join(textwrap.wrap(cap,CAPW)),ha='left',va='bottom',fontsize=7,linespacing=1.18,zorder=4)
    return x0,y0
ART_Y=0.80; TOP=PH-0.36            # art area: y0+ART_Y .. y0+TOP
def head(cx,cy,s,lw=1.0,col=INK):
    p=np.array([(0.30,0.0),(0.28,0.22),(0.18,0.42),(0.12,0.60),(0.15,0.80),(0.30,0.95),(0.52,1.0),(0.72,0.95),(0.86,0.80),(0.90,0.66),(0.98,0.52),(0.90,0.47),(0.92,0.40),(0.88,0.34),(0.85,0.27),(0.74,0.21),(0.62,0.19),(0.60,0.0)])
    t,u=splprep([p[:,0],p[:,1]],s=0.0005,k=3)[0:2]
    xs,ys=splev(np.linspace(0,1,200),t)
    ax.plot(cx+(xs-0.5)*s,cy+(ys-0.5)*s,color=col,lw=lw,zorder=5,solid_capstyle='round')
    return lambda fx,fy:(cx+(fx-0.5)*s,cy+(fy-0.5)*s)
def battery(x,y,frac,w=0.34,h=0.15,col=INK):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.02',fc='white',ec=col,lw=1,zorder=5))
    ax.add_patch(Rectangle((x+w,y+h*0.3),0.03,h*0.4,fc=col,ec=col,zorder=5))
    ax.add_patch(Rectangle((x+0.02,y+0.02),(w-0.04)*frac,h-0.04,fc=BLUE if frac>0.4 else INK,ec='none',zorder=6))
def trace(x,y,w,h,R,col=INK,lw=0.8,shade=True,thr=True,lo=0.0,hi=0.9):
    n=len(R); xs=x+np.linspace(0,w,n); ys=y+(np.clip(R,lo,hi)-lo)/(hi-lo)*h
    yt=y+(0.4-lo)/(hi-lo)*h
    if shade: ax.fill_between(xs,yt,np.maximum(ys,yt),color=INK,alpha=0.25,lw=0,zorder=4)
    ax.plot(xs,ys,color=col,lw=lw,zorder=6)
    if thr: ax.plot([x,x+w],[yt]*2,color=GREY,lw=0.5,ls=(0,(3,2)),zorder=5)
    return xs
def ticks(x1,x2,y,h,col=BLUE,step=0.028,mask=None,xs=None):
    for xx in np.arange(x1,x2,step):
        if mask is not None:
            k=int(np.clip(np.searchsorted(xs,xx),0,len(mask)-1))
            if not mask[k]: continue
        ax.plot([xx,xx],[y,y+h],color=col,lw=0.7,zorder=6)
def lab(x,y,s,col=GREY,ha='left',va='bottom',fs=6.5,**k): ax.text(x,y,s,fontsize=fs,color=col,style='italic',ha=ha,va=va,zorder=7,**k)
seg=slice(60,300)
Rn=tr['none']['R'][seg]; Rc=tr['cont']['R'][seg]; Rt=tr['thr']['R'][seg]; At=tr['thr']['A'][seg]
# 1
x0,y0=frame(0,'A crowd falling into step',"In Parkinson’s disease, nerve cells of the subthalamic nucleus sometimes beat together in bursts (13–30 Hz). Long bursts go with slow, stiff movement.")
m=head(x0+0.62,y0+TOP-0.40,0.72)
sx,sy=m(0.52,0.60); ax.add_patch(Circle((sx,sy),0.032,fc=INK,ec=INK,zorder=7))
ax.plot([sx,sx+0.03],[sy+0.03,m(0.57,0.99)[1]],color=INK,lw=0.8,zorder=6)
cx,cy=x0+PW-0.50,y0+TOP-0.36
ax.add_patch(Circle((cx,cy),0.32,fc='white',ec=INK,lw=0.9,zorder=5))
ax.plot([sx+0.03,cx-0.30],[sy,cy-0.10],color=INK,lw=0.4,ls=':',zorder=5)
rng=np.random.default_rng(3)
for k in range(16):
    a=rng.uniform(0,2*np.pi); r=0.23*np.sqrt(rng.uniform()); px,py=cx+r*np.cos(a),cy+r*np.sin(a)
    right=px>=cx
    ph=1.0+rng.normal(0,0.1) if right else rng.uniform(0,2*np.pi)
    ax.add_patch(Circle((px,py),0.030,fc='white',ec=INK,lw=0.6,zorder=6))
    ax.plot([px,px+0.030*np.cos(ph)],[py,py+0.030*np.sin(ph)],color=BLUE if right else INK,lw=0.7,zorder=7)
ax.plot([cx,cx],[cy-0.30,cy+0.30],color=GREY,lw=0.5,ls=(0,(2,2)),zorder=6)
lab(cx-0.16,cy-0.36,'alone',ha='center',va='top'); lab(cx+0.16,cy-0.36,'in step',ha='center',va='top')
trace(x0+0.1,y0+ART_Y+0.04,PW-0.2,0.28,Rn)
lab(x0+0.1,y0+ART_Y-0.01,'beta signal (model); dark = burst',va='top')
# 2
x0,y0=frame(1,'The pacemaker that never rests',"Standard deep brain stimulation sends pulses all day long, whether a burst is there or not. It works, but it drains the battery and can cause side effects.")
trace(x0+0.1,y0+ART_Y+0.48,PW-0.2,0.30,Rc,shade=False)
lab(x0+0.1,y0+ART_Y+0.81,'beta signal')
ticks(x0+0.1,x0+PW-0.1,y0+ART_Y+0.04,0.28)
lab(x0+0.1,y0+ART_Y+0.34,'pulses',col=BLUE)
battery(x0+PW-0.64,y0+TOP-0.15,0.18); lab(x0+PW-0.68,y0+TOP-0.075,'battery',ha='right',va='center')
# 3
x0,y0=frame(2,'Listen first, then act',"Adaptive stimulation switches on only when a burst begins. The first commercial system was approved in the USA in February 2025 [20].")
trace(x0+0.1,y0+ART_Y+0.48,PW-0.2,0.30,Rt)
lab(x0+0.1,y0+ART_Y+0.81,'beta signal')
ticks(x0+0.1,x0+PW-0.1,y0+ART_Y+0.04,0.28,mask=At>0.01,xs=np.linspace(x0+0.1,x0+PW-0.1,len(At)))
lab(x0+0.1,y0+ART_Y+0.34,'pulses',col=BLUE)
battery(x0+PW-0.64,y0+TOP-0.15,0.82); lab(x0+PW-0.68,y0+TOP-0.075,'battery',ha='right',va='center')
# 4
x0,y0=frame(3,'A twin made from 20 seconds',"A short untreated recording (black) is enough to fit a virtual copy of the patient (blue): three numbers set its coupling, noise and spread.")
a=tr['none']['R'][300:420]; b=np.roll(tr['none']['R'][420:540],7)
by=y0+ART_Y+0.22; bh=0.78
ax.add_patch(FancyBboxPatch((x0+0.1,by),0.78,bh,boxstyle='round,pad=0,rounding_size=0.03',fc='white',ec=INK,lw=0.8,zorder=5))
trace(x0+0.14,by+0.07,0.70,bh-0.14,a,thr=False,shade=False,lw=0.7)
lab(x0+0.49,by-0.03,'patient, 20 s',col=INK,ha='center',va='top')
ax.add_patch(FancyBboxPatch((x0+PW-0.88,by),0.78,bh,boxstyle='round,pad=0,rounding_size=0.03',fc='white',ec=BLUE,lw=0.8,zorder=5))
trace(x0+PW-0.84,by+0.07,0.70,bh-0.14,b,col=BLUE,thr=False,shade=False,lw=0.7)
lab(x0+PW-0.49,by-0.03,'twin',col=BLUE,ha='center',va='top')
ax.add_patch(FancyArrowPatch((x0+0.92,by+bh/2),(x0+PW-0.92,by+bh/2),arrowstyle='-|>',mutation_scale=7,lw=0.9,color=INK,zorder=6))
lab(x0+PW/2,by+bh/2+0.05,'fit',ha='center',col=INK)
ax.text(x0+PW/2,y0+TOP-0.10,r'coupling $\kappa$,   noise $D$,   spread $\sigma$',fontsize=7.5,ha='center',va='center',zorder=6)
# 5
x0,y0=frame(4,'Rehearsing at night',"The twin tries stimulation rules while the patient sleeps. On the model, listening needs a fraction of the energy; a check on real recordings made this estimate more cautious.")
ax.add_patch(Circle((x0+0.22,y0+TOP-0.15),0.10,fc=INK,ec=INK,zorder=6)); ax.add_patch(Circle((x0+0.265,y0+TOP-0.12),0.092,fc=PAPER,ec=PAPER,zorder=7))
bars=[('always\non',1.00,INK),('adaptive,\nmodel',0.37,BLUE),('adaptive,\nreal-data check',0.46,BLUE)]
bx=x0+0.52; base=y0+ART_Y+0.22; bh=0.56
for k,(lb,v,col) in enumerate(bars):
    xx=bx+k*0.52
    ax.add_patch(Rectangle((xx,base),0.30,bh*v,fc=col if col==INK else 'white',ec=col,lw=1.0,hatch='' if col==INK else '////',zorder=6))
    ax.text(xx+0.15,base+bh*v+0.02,'%.2f'%v,fontsize=7,ha='center',va='bottom',zorder=6)
    ax.text(xx+0.15,base-0.03,lb,fontsize=6.5,ha='center',va='top',linespacing=1.0,zorder=6)
lab(bx-0.06,base+bh*0.5,'energy\nused',ha='right',va='center')
ax.plot([bx-0.03,bx+1.38],[base]*2,color=INK,lw=0.8,zorder=6)
# 6
x0,y0=frame(5,'Does the twin match reality?',"Tested on 75 + 26 open human recordings. Without being fitted to it, the model predicted bursts 6% shorter under stimulation; patients showed 7%.")
O=np.load('/home/claude/comic/dr.npy')
cx0=x0+0.50; cw=0.60; yb=y0+ART_Y+0.02; hh=TOP-ART_Y-0.22; lo,hi=0.70,1.20
yy=lambda v: yb+(v-lo)/(hi-lo)*hh
ax.add_patch(Rectangle((cx0-0.05,yy(0.909)),cw+0.1,yy(0.977)-yy(0.909),fc=BLUE,alpha=0.25,lw=0,zorder=5))
ax.plot([cx0-0.05,cx0+cw+0.05],[yy(0.94)]*2,color=BLUE,lw=1.2,ls=(0,(4,2)),zorder=6)
jit=np.random.default_rng(1).uniform(0,cw,len(O))
ax.scatter(cx0+jit,yy(O),s=7,color=INK,lw=0,zorder=7)
ax.plot([cx0,cx0+cw],[yy(np.median(O))]*2,color=INK,lw=2,zorder=8)
ax.plot([cx0-0.12,cx0-0.12],[yy(0.7),yy(1.2)],color=INK,lw=0.6,zorder=6)
for v in (0.8,0.9,1.0,1.1):
    ax.plot([cx0-0.15,cx0-0.12],[yy(v)]*2,color=INK,lw=0.6,zorder=6); ax.text(cx0-0.17,yy(v),'%.1f'%v,fontsize=6.5,ha='right',va='center',zorder=6)
ax.text(cx0+cw+0.10,yy(0.94)+0.07,'twin 0.94',fontsize=7,color=BLUE,ha='left',va='center',zorder=6)
ax.text(cx0+cw+0.10,yy(np.median(O))-0.07,'patients %.2f'%np.median(O),fontsize=7,color=INK,ha='left',va='center',zorder=6)
lab(x0+0.1,y0+TOP-0.04,'burst length: stimulated ÷ before',va='top')
ax.text(0.01,0.12,'Black: patient.   Blue: twin.   Traces are drawn from the model; every number comes from the results of this paper.',fontsize=7.5,style='italic',va='center',ha='left',color=INK)
fig.savefig('comic_strip.png',dpi=300,facecolor='white',bbox_inches=None)
