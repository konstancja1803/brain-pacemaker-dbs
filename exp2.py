import numpy as np, pickle, time, sys
from scipy import stats
from sim import *

t0 = time.time()
def log(*a):
    print('[%5.0fs]' % (time.time() - t0), *a, flush=True)

TARGET = 0.05      # burst-fraction target used when tuning
SUCCESS = 0.10     # held-out success criterion
TUNE_T, EVAL_T = 12.0, 32.0
M_TEST, M_TRAIN = 60, 60
THETAS = np.array([0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
AMPS = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.80])
CA = np.arange(0.05, 0.81, 0.05)
COMBO_TH = np.repeat(THETAS, len(AMPS)); COMBO_A = np.tile(AMPS, len(THETAS))
C = len(COMBO_TH)


def patients(M, seed):
    K, D, SW = [], [], []; s = seed
    while len(K) < M:
        k, d, sw = sample_patients(2 * M, s); s += 1
        o = simulate(k, d, sw, NoStim(), T=12, seed=s + 777)
        m = o['burst'] >= 0.3
        K += list(k[m]); D += list(d[m]); SW += list(sw[m])
    return np.array(K[:M]), np.array(D[:M]), np.array(SW[:M])


def feats(R, seed):
    r = np.random.default_rng(seed)
    x = R + OBS_NOISE * r.standard_normal(R.shape)
    xc = x - x.mean(0)
    lag = 10
    acf = (xc[:-lag] * xc[lag:]).mean(0) / (xc.var(0) + 1e-9)
    return np.stack([x.mean(0), x.std(0), (x > RB).mean(0), acf, np.percentile(x, 90, axis=0)], 1)


def grid_thr(K, D, sw, T, seed):
    P = len(K)
    o = simulate(np.repeat(K, C), np.repeat(D, C), np.repeat(sw, C),
                 Threshold(np.tile(COMBO_TH, P), np.tile(COMBO_A, P)), T=T, seed=seed)
    return o['burst'].reshape(P, C), o['energy'].reshape(P, C)


def grid_cont(K, D, sw, T, seed):
    P = len(K); nA = len(CA)
    o = simulate(np.repeat(K, nA), np.repeat(D, nA), np.repeat(sw, nA), Continuous(np.tile(CA, P)), T=T, seed=seed)
    return o['burst'].reshape(P, nA), o['energy'].reshape(P, nA)


def pick(burst, energy, thr):
    """per-row: cheapest option with burst<=thr; fallback = lowest burst"""
    ok = burst <= thr
    e = np.where(ok, energy, np.inf)
    idx = e.argmin(1)
    none = ~ok.any(1)
    idx[none] = burst[none].argmin(1)
    return idx


def pick_generic(burst, energy, thr, q=0.9):
    frac = (burst <= thr).mean(0)
    feas = frac >= q
    if feas.any():
        return int(np.where(feas, energy.mean(0), np.inf).argmin())
    return int(frac.argmax())



import pickle as pk
old = pk.load(open('results.pkl','rb'))
qres = old['qres']

EDGES = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50])
ACTS = np.array([0.0, 0.2, 0.35, 0.5, 0.7])


class QCtrl:
    def __init__(self, Q, eps, lam, train, alpha=0.1, gamma=0.97, seed=0):
        self.Q, self.eps, self.lam, self.train, self.al, self.ga = Q, eps, lam, train, alpha, gamma
        self.r = np.random.default_rng(seed)
    def reset(self, B):
        self.s = None; self.a = None
    def act(self, robs, R=None):
        s = np.digitize(robs, EDGES)
        if self.train and self.s is not None:
            rew = -(R > RB).astype(float) - self.lam * ACTS[self.a] ** 2
            td = rew + self.ga * self.Q[s].max(1) - self.Q[self.s, self.a]
            num = np.zeros_like(self.Q); cnt = np.zeros_like(self.Q)
            np.add.at(num, (self.s, self.a), td); np.add.at(cnt, (self.s, self.a), 1)
            self.Q += self.al * num / np.maximum(cnt, 1)
        a = self.Q[s].argmax(1)
        if self.train:
            rnd = self.r.random(len(s)) < self.eps
            a = np.where(rnd, self.r.integers(0, len(ACTS), len(s)), a)
        self.s, self.a = s, a
        return ACTS[a]



Ktr, Dtr, Str = patients(M_TRAIN, 100)
Kte, Dte, Ste = patients(M_TEST, 200)
assert np.allclose(Kte, old['Kte']) and np.allclose(Ktr, old['Ktr'])
Kt, Dt, St = old['Kt'], old['Dt'], old['St']
log('cohorts + twins reloaded (identical to run 1)')

GRID = {}
log('generic grids'); GRID['thr_tr'] = grid_thr(Ktr, Dtr, Str, TUNE_T, 301); GRID['cont_tr'] = grid_cont(Ktr, Dtr, Str, TUNE_T, 302)
log('oracle grids, 2 seeds')
a = grid_thr(Kte, Dte, Ste, TUNE_T, 311); b = grid_thr(Kte, Dte, Ste, TUNE_T, 331)
GRID['thr_or'] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
a = grid_cont(Kte, Dte, Ste, TUNE_T, 312); b = grid_cont(Kte, Dte, Ste, TUNE_T, 332)
GRID['cont_or'] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
log('twin grids, 2 seeds')
a = grid_thr(Kt, Dt, St, TUNE_T, 321); b = grid_thr(Kt, Dt, St, TUNE_T, 322)
GRID['thr_tw'] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
a = grid_cont(Kt, Dt, St, TUNE_T, 323); b = grid_cont(Kt, Dt, St, TUNE_T, 324)
GRID['cont_tw'] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
pickle.dump(GRID, open('grids.pkl', 'wb'))

def ev_thr(idx):
    return simulate(Kte, Dte, Ste, Threshold(COMBO_TH[idx], COMBO_A[idx]), T=EVAL_T, seed=991)
def ev_cont(amp):
    return simulate(Kte, Dte, Ste, Continuous(amp), T=EVAL_T, seed=991)

MARG = [0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6]
curves = {}
log('evaluating tuning-margin curves')
for fam in ('thr', 'cont'):
    for strat in ('tw', 'or'):
        b, e = GRID[fam + '_' + strat]
        for m in MARG:
            idx = pick(b, e, m * TARGET)
            o = ev_thr(idx) if fam == 'thr' else ev_cont(CA[idx])
            curves[(fam, strat, m)] = o
    btr, etr = GRID[fam + '_tr']
    for q in (0.5, 0.7, 0.9, 1.0):
        for tg in (0.02, 0.05, 0.10):
            gi = pick_generic(btr, etr, tg, q)
            o = ev_thr(np.full(M_TEST, gi)) if fam == 'thr' else ev_cont(np.full(M_TEST, CA[gi]))
            curves[(fam, 'ge', (q, tg))] = o
    log('family done', fam)

none = simulate(Kte, Dte, Ste, NoStim(), T=EVAL_T, seed=991)
qev = {}
for lam, Q in qres.items():
    qev[lam] = simulate(Kte, Dte, Ste, QCtrl(Q, 0, lam, False), T=EVAL_T, seed=991)
pickle.dump(dict(curves=curves, none=none, qev=qev, MARG=MARG, old=old), open('results2.pkl', 'wb'))
log('done')
