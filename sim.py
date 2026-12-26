"""Digital twin of a pathological beta-synchronised basal-ganglia population
(Kuramoto network, rotating frame) + stimulation controllers.
Batched numpy: B independent simulations are integrated in parallel."""
import numpy as np

DT = 0.002          # s, integration step
PULSE_EVERY = 4     # steps -> 125 Hz stimulation
CTRL_EVERY = 10     # steps -> 20 ms control interval
N = 100
BURN = 2.0          # s discarded
RB = 0.40           # R above this = "pathological burst"
TAU_OBS = 0.04      # s, low-pass of observed mean field
OBS_NOISE = 0.02


def kc(sw):
    """critical coupling of a Gaussian frequency distribution (Kuramoto)"""
    return 2.0 * sw * np.sqrt(2 * np.pi) / np.pi


class Threshold:
    """hysteretic on/off controller (adaptive DBS as used clinically)"""
    def __init__(self, theta, amp, gap=0.05):
        self.hi = np.asarray(theta, float); self.amp = np.asarray(amp, float); self.gap = gap
    def reset(self, B):
        self.on = np.zeros(B, bool)
    def act(self, robs, R=None):
        self.on = np.where(robs > self.hi, True, np.where(robs < self.hi - self.gap, False, self.on))
        return np.where(self.on, self.amp, 0.0)


class Continuous:
    def __init__(self, amp):
        self.amp = np.asarray(amp, float)
    def reset(self, B): pass
    def act(self, robs, R=None):
        return self.amp * np.ones_like(robs)


class NoStim:
    def reset(self, B): pass
    def act(self, robs, R=None): return np.zeros_like(robs)


def simulate(K, D, sw, ctrl, T=12.0, seed=0, keep=False):
    K = np.asarray(K, float); B = K.size
    rng = np.random.default_rng(seed)
    om = sw[:, None] * rng.standard_normal((B, N))
    th = rng.uniform(0, 2 * np.pi, (B, N))
    nsteps = int(T / DT)
    ctrl.reset(B)
    robs = np.zeros(B); A = np.zeros(B)
    alpha = DT * CTRL_EVERY / TAU_OBS
    Rtr, Atr = [], []
    e = np.zeros(B); eT = 0.0
    sq = np.sqrt(2 * D * DT)[:, None]
    for s in range(nsteps):
        z = np.exp(1j * th).mean(1)
        R = np.abs(z); psi = np.angle(z)
        th += (om + (K * R)[:, None] * np.sin(psi[:, None] - th)) * DT + sq * rng.standard_normal((B, N))
        if s % PULSE_EVERY == 0 and A.any():
            th += A[:, None] * rng.standard_normal((B, N))
            if s * DT >= BURN:
                e += A ** 2
        if s % CTRL_EVERY == 0:
            z = np.exp(1j * th).mean(1); R = np.abs(z)
            robs = (1 - alpha) * robs + alpha * (R + OBS_NOISE * rng.standard_normal(B))
            A = ctrl.act(robs, R)
            if s * DT >= BURN:
                Rtr.append(R.copy())
                if keep: Atr.append(A.copy())
    Rtr = np.array(Rtr)                 # (steps, B)
    npulse = (T - BURN) / (PULSE_EVERY * DT)
    out = dict(burst=(Rtr > RB).mean(0), meanR=Rtr.mean(0), energy=e / npulse)   # energy = mean A^2 per pulse
    if keep: out['R'] = Rtr; out['A'] = np.array(Atr)
    return out


def sample_patients(M, seed):
    r = np.random.default_rng(seed)
    sw = r.uniform(9, 16, M)
    K = kc(sw) * r.uniform(1.05, 1.35, M)
    D = r.uniform(1.0, 6.0, M)
    return K, D, sw


if __name__ == "__main__":
    import time
    K, D, sw = sample_patients(40, 1)
    t = time.time()
    o = simulate(K, D, sw, NoStim(), T=12, seed=5)
    print('time', time.time() - t)
    print('untreated burst frac: min %.2f med %.2f max %.2f' % (o['burst'].min(), np.median(o['burst']), o['burst'].max()))
    print('mean R: min %.2f med %.2f max %.2f' % (o['meanR'].min(), np.median(o['meanR']), o['meanR'].max()))
    o2 = simulate(K, D, sw, Continuous(np.full(40, 0.4)), T=12, seed=5)
    print('A=0.4 burst med %.2f meanR med %.2f' % (np.median(o2['burst']), np.median(o2['meanR'])))
    o3 = simulate(K, D, sw, Continuous(np.full(40, 0.8)), T=12, seed=5)
    print('A=0.8 burst med %.2f meanR med %.2f' % (np.median(o3['burst']), np.median(o3['meanR'])))
