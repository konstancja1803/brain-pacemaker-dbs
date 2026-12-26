"""Optimal feedback control of the reduced model by dynamic programming (average-cost policy iteration).
State: synchrony R on a grid (cell centres). Action: stimulation amplitude A from a grid.
Cost rate:  1[R > 0.4] + lam * A^2   (burst time + energy).   Full state (true R) observed, control updated continuously."""
import numpy as np
import red
RB=0.40
H=0.02; RG=(np.arange(50)+0.5)*H; J=RG.size
AG=np.arange(0,0.801,0.05)

def build(K,D,sw):
    """returns P[m] (J x J) transition matrices per action, dt"""
    N=red.N; a,c3,Dt=[],[],[]
    mu=np.zeros((AG.size,J)); s2=np.zeros(AG.size)
    for m,A in enumerate(AG):
        am,c3m,Dtm=red.coefs(K,D,sw,A,1.0)
        mu[m]=am*RG-c3m*RG**3+red.ZETA*Dtm/(2*N*RG); s2[m]=red.ZETA*Dtm/N
    dt=0.9/np.max(s2[:,None]/H**2+np.abs(mu)/H)
    P=np.zeros((AG.size,J,J))
    for m in range(AG.size):
        up=s2[m]*dt/(2*H**2)+np.maximum(mu[m],0)*dt/H
        dn=s2[m]*dt/(2*H**2)+np.maximum(-mu[m],0)*dt/H
        up[-1]=0; dn[0]=0
        idx=np.arange(J)
        P[m,idx,idx]=1-up-dn
        P[m,idx[:-1],idx[:-1]+1]=up[:-1]
        P[m,idx[1:],idx[1:]-1]=dn[1:]
    return P,dt

def stationary(Pp):
    A=np.vstack([Pp.T-np.eye(J),np.ones(J)]); b=np.zeros(J+1); b[-1]=1
    return np.linalg.lstsq(A,b,rcond=None)[0]

def evaluate(P,pol):
    Pp=P[pol,np.arange(J),:]; pi=stationary(Pp)
    return float(pi[RG>RB].sum()), float((pi*AG[pol]**2).sum())

def solve(P,dt,lam,pol0=None):
    burst=(RG>RB).astype(float)
    cost=(burst[None,:]+lam*(AG**2)[:,None])*dt          # (m,J)
    pol=np.zeros(J,int) if pol0 is None else pol0.copy()
    for it in range(100):
        Pp=P[pol,np.arange(J),:]; c=cost[pol,np.arange(J)]
        M=np.zeros((J+1,J+1)); M[:J,:J]=np.eye(J)-Pp; M[:J,J]=1; M[J,0]=1   # unknowns: h(0..J-1), g ; h(0)=0
        rhs=np.concatenate([c,[0]]); sol=np.linalg.solve(M,rhs); h=sol[:J]
        Q=cost+np.einsum('mjk,k->mj',P,h)
        new=np.argmin(Q,0)
        # keep current action on ties
        keep=np.isclose(Q[pol,np.arange(J)],Q.min(0),rtol=1e-12,atol=1e-14)
        new=np.where(keep,pol,new)
        if np.array_equal(new,pol): break
        pol=new
    return pol

LAMS=np.geomspace(0.05,400,70)
def pareto_opt(K,D,sw):
    P,dt=build(K,D,sw); pts=[]; pol=None; pols=[]
    for lam in LAMS[::-1]:          # high lam first (little stimulation)
        pol=solve(P,dt,lam,pol); b,e=evaluate(P,pol); pts.append((b,e,lam)); pols.append(pol.copy())
    return P,dt,np.array(pts),pols

def cheapest(pts,target):
    ok=pts[pts[:,0]<=target]
    return ok[:,1].min() if len(ok) else np.nan

def best_continuous(P,target):
    best=np.nan
    for m,A in enumerate(AG):
        b,e=evaluate(P,np.full(J,m))
        if b<=target and (np.isnan(best) or e<best): best=e
    return best
def best_threshold(P,target,thetas=np.arange(0.10,0.46,0.02)):
    best=np.nan
    for th in thetas:
        for m in range(1,AG.size):
            pol=np.where(RG>th,m,0); b,e=evaluate(P,pol)
            if b<=target and (np.isnan(best) or e<best): best=e
    return best

def hull_bound(pts,target):
    """Lowest energy reachable with burst fraction <= target when two policies may be mixed in time
    (randomisation): lower convex envelope of the (burst, energy) points of the Lagrangian family."""
    p=sorted(set((float(b),float(e)) for b,e,_ in pts))
    h=[]
    for q in p:
        while len(h)>=2 and (h[-1][0]-h[-2][0])*(q[1]-h[-2][1])-(h[-1][1]-h[-2][1])*(q[0]-h[-2][0])<=0: h.pop()
        h.append(q)
    for (b1,e1),(b2,e2) in zip(h[:-1],h[1:]):
        if b1<=target<=b2: return e1+(e2-e1)*(target-b1)/(b2-b1) if b2>b1 else e1
    return h[0][1] if target<h[0][0] else (h[-1][1] if target>h[-1][0] else np.nan)

def best_threshold_params(P,target,thetas=np.arange(0.10,0.46,0.02)):
    best=(np.inf,None)
    for th in thetas:
        for m in range(1,AG.size):
            pol=np.where(RG>th,m,0); b,e=evaluate(P,pol)
            if b<=target and e<best[0]: best=(e,(th,AG[m]))
    return best[1]
