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


# ---------------------------------------------------------------- patients
Ktr, Dtr, Str = patients(M_TRAIN, 100)
Kte, Dte, Ste = patients(M_TEST, 200)
log('patients made; test K/Kc median %.2f' % np.median(Kte / kc(Ste)))

# untreated observation of the test patients (20 s) -> features
obs = simulate(Kte, Dte, Ste, NoStim(), T=22, seed=31, keep=True)
Fobs = feats(obs['R'], 5)
untreated_burst = obs['burst']

# ---------------------------------------------------------------- twin library
NL = 900
rl = np.random.default_rng(77)
sw_l = rl.uniform(9, 16, NL); K_l = kc(sw_l) * rl.uniform(1.05, 1.35, NL); D_l = rl.uniform(1, 6, NL)
lib = simulate(K_l, D_l, sw_l, NoStim(), T=22, seed=41, keep=True)
Flib = feats(lib['R'], 6)
sd = Flib.std(0)
dist = (((Fobs[:, None, :] - Flib[None, :, :]) / sd) ** 2).sum(2)
best = dist.argmin(1)
Kt, Dt, St = K_l[best], D_l[best], sw_l[best]
rho_K = stats.spearmanr(Kte / kc(Ste), Kt / kc(St))[0]
rho_S = stats.spearmanr(Ste, St)[0]
rho_D = stats.spearmanr(Dte, Dt)[0]
log('twin identification spearman  K/Kc %.2f  sw %.2f  D %.2f' % (rho_K, rho_S, rho_D))
# how well does the twin reproduce the patient's untreated burst fraction?
tw_untreated = simulate(Kt, Dt, St, NoStim(), T=22, seed=51)['burst']
log('untreated burst: patient vs twin corr %.2f' % np.corrcoef(untreated_burst, tw_untreated)[0, 1])

# ---------------------------------------------------------------- tuning
log('generic training grids')
bt_tr, et_tr = grid_thr(Ktr, Dtr, Str, TUNE_T, 301)
bc_tr, ec_tr = grid_cont(Ktr, Dtr, Str, TUNE_T, 302)
gi_thr = pick_generic(bt_tr, et_tr, TARGET); gi_cont = pick_generic(bc_tr, ec_tr, TARGET)
log('generic thr', COMBO_TH[gi_thr], COMBO_A[gi_thr], 'generic cont A', CA[gi_cont])

log('oracle grids (tuned on true patient)')
bt_or, et_or = grid_thr(Kte, Dte, Ste, TUNE_T, 311)
bc_or, ec_or = grid_cont(Kte, Dte, Ste, TUNE_T, 312)
oi_thr = pick(bt_or, et_or, TARGET); oi_cont = pick(bc_or, ec_or, TARGET)

log('twin grids (tuned on identified twin, 2 seeds)')
b1, e1 = grid_thr(Kt, Dt, St, TUNE_T, 321); b2, e2 = grid_thr(Kt, Dt, St, TUNE_T, 322)
ti_thr = pick((b1 + b2) / 2, (e1 + e2) / 2, 0.8 * TARGET)
c1, f1 = grid_cont(Kt, Dt, St, TUNE_T, 323); c2, f2 = grid_cont(Kt, Dt, St, TUNE_T, 324)
ti_cont = pick((c1 + c2) / 2, (f1 + f2) / 2, 0.8 * TARGET)

# ---------------------------------------------------------------- Q-learning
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


def train_q(lam, iters=60, seed=0):
    Q = np.zeros((len(EDGES) + 1, len(ACTS)))
    for it in range(iters):
        eps = max(0.05, 0.5 * (1 - it / (0.7 * iters)))
        simulate(Ktr, Dtr, Str, QCtrl(Q, eps, lam, True, seed=seed + it), T=10, seed=900 + it)
    return Q

qres = {}
for lam in (2.0, 6.0):
    log('train Q-learning lambda', lam)
    Q = train_q(lam)
    qres[lam] = Q
    log('Q greedy actions per state', ACTS[Q.argmax(1)])

# ---------------------------------------------------------------- held-out evaluation (fresh noise, 32 s)
def eval_thr(idx_per_patient):
    th = COMBO_TH[idx_per_patient]; am = COMBO_A[idx_per_patient]
    return simulate(Kte, Dte, Ste, Threshold(th, am), T=EVAL_T, seed=991)

def eval_cont(amp):
    return simulate(Kte, Dte, Ste, Continuous(amp), T=EVAL_T, seed=991)

log('held-out evaluation')
res = {}
res['none'] = simulate(Kte, Dte, Ste, NoStim(), T=EVAL_T, seed=991)
res['cont_oracle'] = eval_cont(CA[oi_cont])
res['cont_generic'] = eval_cont(np.full(M_TEST, CA[gi_cont]))
res['cont_twin'] = eval_cont(CA[ti_cont])
res['thr_generic'] = eval_thr(np.full(M_TEST, gi_thr))
res['thr_twin'] = eval_thr(ti_thr)
res['thr_oracle'] = eval_thr(oi_thr)
for lam, Q in qres.items():
    res['q_lam%g' % lam] = simulate(Kte, Dte, Ste, QCtrl(Q, 0, lam, False), T=EVAL_T, seed=991)

ref = res['cont_oracle']['energy']
summ = {}
for k, o in res.items():
    ok = o['burst'] <= SUCCESS
    rel = o['energy'] / ref
    summ[k] = dict(success=ok.mean(), burst_med=float(np.median(o['burst'])), burst_mean=float(o['burst'].mean()),
                   meanR=float(o['meanR'].mean()), rel_energy_med=float(np.median(rel)),
                   rel_energy_mean=float(rel.mean()), rel_energy_ok_med=float(np.median(rel[ok])) if ok.any() else None,
                   energy_mean=float(o['energy'].mean()))
    log(k, {a: (round(b, 3) if b is not None else None) for a, b in summ[k].items()})

# paired tests (patients where both methods succeed)
def paired(a, b):
    ok = (res[a]['burst'] <= SUCCESS) & (res[b]['burst'] <= SUCCESS)
    x, y = res[a]['energy'][ok], res[b]['energy'][ok]
    w = stats.wilcoxon(x, y) if ok.sum() > 5 else None
    return dict(n=int(ok.sum()), med_ratio=float(np.median(x / y)), p=float(w.pvalue) if w else None)
tests = dict(twin_vs_generic=paired('thr_twin', 'thr_generic'), thr_twin_vs_cont_oracle=paired('thr_twin', 'cont_oracle'),
             thr_generic_vs_cont_oracle=paired('thr_generic', 'cont_oracle'), thr_oracle_vs_cont_oracle=paired('thr_oracle', 'cont_oracle'),
             q2_vs_cont_oracle=paired('q_lam2', 'cont_oracle'), q6_vs_cont_oracle=paired('q_lam6', 'cont_oracle'))
log('tests', tests)

# bootstrap CI of median relative energy for successful patients
rb = np.random.default_rng(3)
def boot(k):
    o = res[k]; ok = o['burst'] <= SUCCESS
    rel = (o['energy'] / ref)[ok]
    if len(rel) < 5: return None
    m = [np.median(rb.choice(rel, len(rel))) for _ in range(2000)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
ci = {k: boot(k) for k in res if k not in ('none', 'cont_oracle')}

# ---------------------------------------------------------------- pareto (population-mean) for threshold & continuous grids on test patients
pb_thr, pe_thr = grid_thr(Kte, Dte, Ste, EVAL_T, 995)
pb_con, pe_con = grid_cont(Kte, Dte, Ste, EVAL_T, 996)

# ---------------------------------------------------------------- demo traces (median patient)
med = int(np.argsort(untreated_burst)[len(untreated_burst) // 2])
sl = lambda x: np.array([x[med]])
dem = {}
dem['none'] = simulate(sl(Kte), sl(Dte), sl(Ste), NoStim(), T=12, seed=61, keep=True)
dem['cont'] = simulate(sl(Kte), sl(Dte), sl(Ste), Continuous(sl(CA[oi_cont])), T=12, seed=61, keep=True)
dem['thr'] = simulate(sl(Kte), sl(Dte), sl(Ste), Threshold(sl(COMBO_TH[ti_thr]), sl(COMBO_A[ti_thr])), T=12, seed=61, keep=True)
dem['qlearn'] = simulate(sl(Kte), sl(Dte), sl(Ste), QCtrl(qres[2.0], 0, 2.0, False), T=12, seed=61, keep=True)

out = dict(summ=summ, tests=tests, ci=ci, rho=dict(K=rho_K, sw=rho_S, D=rho_D),
           untreated_burst=untreated_burst, tw_untreated=tw_untreated,
           Kte=Kte, Dte=Dte, Ste=Ste, Kt=Kt, Dt=Dt, St=St, Ktr=Ktr, Dtr=Dtr, Str=Str,
           res={k: {a: b for a, b in o.items()} for k, o in res.items()},
           gen=dict(thr=(float(COMBO_TH[gi_thr]), float(COMBO_A[gi_thr])), cont=float(CA[gi_cont])),
           oi_cont=CA[oi_cont], oi_thr=(COMBO_TH[oi_thr], COMBO_A[oi_thr]),
           ti_cont=CA[ti_cont], ti_thr=(COMBO_TH[ti_thr], COMBO_A[ti_thr]),
           pareto=dict(pb_thr=pb_thr, pe_thr=pe_thr, pb_con=pb_con, pe_con=pe_con, th=COMBO_TH, am=COMBO_A, CA=CA),
           qres=qres, acts=ACTS, edges=EDGES, demo=dem, med=med,
           consts=dict(TARGET=TARGET, SUCCESS=SUCCESS, TUNE_T=TUNE_T, EVAL_T=EVAL_T, RB=RB, N=N, DT=DT,
                       PULSE_EVERY=PULSE_EVERY, CTRL_EVERY=CTRL_EVERY, M_TEST=M_TEST, M_TRAIN=M_TRAIN, NL=NL))
pickle.dump(out, open('results.pkl', 'wb'))
log('done')
