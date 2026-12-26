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
# ---- heterogeneous prior (sensitivity analysis)
def sample_patients(M, seed):
    r = np.random.default_rng(seed)
    sw = r.uniform(6, 22, M)
    K = kc(sw) * r.uniform(1.03, 1.70, M)
    D = r.uniform(0.5, 8.0, M)
    return K, D, sw
AMPS = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])
COMBO_TH = np.repeat(THETAS, len(AMPS)); COMBO_A = np.tile(AMPS, len(THETAS)); C = len(COMBO_TH)
CA = np.arange(0.05, 1.21, 0.075)

Ktr, Dtr, Str = patients(M_TRAIN, 1100)
Kte, Dte, Ste = patients(M_TEST, 1200)
log('heterogeneous cohorts made; test kappa range %.2f-%.2f' % ((Kte / kc(Ste)).min(), (Kte / kc(Ste)).max()))
obs = simulate(Kte, Dte, Ste, NoStim(), T=22, seed=131, keep=True)
Fobs = feats(obs['R'], 15); ub = obs['burst']
NL = 1500
rl = np.random.default_rng(177)
sw_l = rl.uniform(6, 22, NL); K_l = kc(sw_l) * rl.uniform(1.03, 1.70, NL); D_l = rl.uniform(0.5, 8, NL)
lib = simulate(K_l, D_l, sw_l, NoStim(), T=22, seed=141, keep=True)
Flib = feats(lib['R'], 16); sd = Flib.std(0)
dist = (((Fobs[:, None, :] - Flib[None, :, :]) / sd) ** 2).sum(2)
best = dist.argmin(1); Kt, Dt, St = K_l[best], D_l[best], sw_l[best]
rho = [stats.spearmanr(Kte / kc(Ste), Kt / kc(St))[0], stats.spearmanr(Ste, St)[0], stats.spearmanr(Dte, Dt)[0]]
tw_un = simulate(Kt, Dt, St, NoStim(), T=22, seed=151)['burst']
log('twin spearman kappa %.2f sw %.2f D %.2f ; untreated burst corr %.2f' % (*rho, np.corrcoef(ub, tw_un)[0, 1]))

GRID = {}
log('generic grids'); GRID['thr_tr'] = grid_thr(Ktr, Dtr, Str, TUNE_T, 1301); GRID['cont_tr'] = grid_cont(Ktr, Dtr, Str, TUNE_T, 1302)
def avg2(f, K_, D_, S_, s1, s2):
    a = f(K_, D_, S_, TUNE_T, s1); b = f(K_, D_, S_, TUNE_T, s2)
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
log('oracle grids'); GRID['thr_or'] = avg2(grid_thr, Kte, Dte, Ste, 1311, 1331); GRID['cont_or'] = avg2(grid_cont, Kte, Dte, Ste, 1312, 1332)
log('twin grids'); GRID['thr_tw'] = avg2(grid_thr, Kt, Dt, St, 1321, 1322); GRID['cont_tw'] = avg2(grid_cont, Kt, Dt, St, 1323, 1324)

def ev_thr(idx): return simulate(Kte, Dte, Ste, Threshold(COMBO_TH[idx], COMBO_A[idx]), T=EVAL_T, seed=1991)
def ev_cont(a): return simulate(Kte, Dte, Ste, Continuous(a), T=EVAL_T, seed=1991)
MARG = [0.2, 0.4, 0.8, 1.25]
curves = {}
for fam in ('thr', 'cont'):
    for strat in ('tw', 'or'):
        b, e = GRID[fam + '_' + strat]
        for m in MARG:
            idx = pick(b, e, m * TARGET)
            curves[(fam, strat, m)] = ev_thr(idx) if fam == 'thr' else ev_cont(CA[idx])
    btr, etr = GRID[fam + '_tr']
    for q, tg in ((0.9, 0.05), (0.7, 0.05), (0.9, 0.10), (0.5, 0.05), (1.0, 0.05)):
        gi = pick_generic(btr, etr, tg, q)
        curves[(fam, 'ge', (q, tg))] = ev_thr(np.full(M_TEST, gi)) if fam == 'thr' else ev_cont(np.full(M_TEST, CA[gi]))
    log('family done', fam)
none = simulate(Kte, Dte, Ste, NoStim(), T=EVAL_T, seed=1991)
pickle.dump(dict(curves=curves, none=none, rho=rho, ub=ub, tw_un=tw_un, Kte=Kte, Dte=Dte, Ste=Ste, Kt=Kt, Dt=Dt, St=St,
                 untreated_corr=float(np.corrcoef(ub, tw_un)[0, 1])), open('results3.pkl', 'wb'))
log('done')
