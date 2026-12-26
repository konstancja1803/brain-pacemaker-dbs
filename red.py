"""Reduced model of the Kuramoto population (one equation for the synchrony R).
Linear growth rate from the exact noisy-Gaussian onset condition, cubic saturation from the Gaussian normal form (Crawford): c3 = sigma (2 pi)^{3/2} / (2 pi^3),
finite-size noise from N oscillators:
  dR = [ a(Dt) R - b c3 R^3 + Dt/(2 N R) ] dt + sqrt(Dt/N) dW
  a(Dt) = (K - Kc_eff(Dt))/2,  Kc_eff = 2 sigma sqrt(2/pi) / (exp(y^2) erfc(y)),  y = Dt/(sqrt(2) sigma)
  Dt = D + A^2 f / 2  (pulse kicks of std A at rate f act as extra phase diffusion)"""
import numpy as np
from scipy.special import erfcx
N=100; F=125.0; RB=0.40
def kc_eff(Dt,sw): return 2*sw*np.sqrt(2/np.pi)/erfcx(Dt/(np.sqrt(2)*sw))
ZETA=3.0
ETA=0.8
def coefs(K,D,sw,A,b=1.0):
    Dt=D+ETA*np.asarray(A)**2*F/2
    return (K-kc_eff(Dt,sw))/2, b*sw*(2*np.pi)**1.5/(2*np.pi**3), Dt
def sim_red(K,D,sw,A=0.0,T=30.0,dt=0.002,seed=0,b=1.0,burn=2.0):
    rng=np.random.default_rng(seed); K=np.asarray(K,float); D=np.asarray(D,float); sw=np.asarray(sw,float); B=K.size
    a,c3,Dt=coefs(K,D,sw,np.asarray(A)*np.ones(B),b)
    R=np.full(B,0.3); cnt=np.zeros(B); n=0; sumR=np.zeros(B)
    for s in range(int(T/dt)):
        Rs=np.maximum(R,1e-3)
        R=np.abs(R+(a*Rs-c3*Rs**3+ZETA*Dt/(2*N*Rs))*dt+np.sqrt(ZETA*Dt/N*dt)*rng.standard_normal(B))
        if s*dt>=burn: cnt+=(R>RB); sumR+=R; n+=1
    return cnt/n, sumR/n
