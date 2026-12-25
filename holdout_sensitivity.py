"""Section 6.12 of the paper: hold-out test, global sensitivity analysis and posterior threshold simulations.

Run from the repository root:  python real_data/holdout_sensitivity.py <stage>
  stage 'stats'   : burst statistics of the 75 open STN recordings, whole and in halves -> real_stats_halves.csv
  stage 'library' : 1500 free-running twins (about 6 min on one core)                  -> .cache/lib_ext.pkl
  stage 'holdout' : cross-recording and split-half prediction tests                     -> holdout_test1.csv, holdout_test2.csv
  stage 'sobol'   : Saltelli design, 896 parameter sets x 3 simulations                -> sobol_indices.csv
  stage 'posterior': 24 nearest twins per OFF recording, 6 controller settings (about 6 min) -> threshold_recommendation.csv
The raw recordings are not redistributed (see README for the two datasets); set DATA to the folder that holds dataset_1 and dataset_2.
"""
import os, sys, glob, numpy as np, pandas as pd, scipy.io as sio, scipy.signal as ss
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'simulation'))
import sim

DATA = os.environ.get('DATA', 'data')
os.makedirs('.cache', exist_ok=True)
FS = {1: 5000, 2: 5000, 3: 5000, 4: 5000, 5: 10417, 6: 10417, 7: 10204, 8: 10417, 9: 10417, 10: 10417, 11: 10417,
      12: 10417, 13: 10417, 14: 10417, 15: 10417, 16: 10417, 17: 10417, 18: 8333, 19: 10417, 20: 5000, 21: 10417}


# ---------------------------------------------------------------- real recordings
def envelope(x, fs):
    q = int(round(fs / 1000)); y = ss.decimate(x - x.mean(), q, ftype='fir', zero_phase=True) if q > 1 else x - x.mean(); f = fs / q
    fr, P = ss.welch(y, f, nperseg=int(f * 2)); sel = (fr >= 5) & (fr <= 60) & ~((fr >= 10) & (fr <= 45))
    A = np.polyfit(np.log10(fr[sel]), np.log10(P[sel]), 1); b = (fr >= 13) & (fr <= 35)
    res = np.log10(P[b]) - np.polyval(A, np.log10(fr[b])); i = np.argmax(res); fp = fr[b][i]
    z = ss.sosfiltfilt(ss.butter(3, [fp - 3, fp + 3], btype='band', fs=f, output='sos'), y)
    env = np.abs(ss.hilbert(z))[int(f):-int(f)]
    return env[::20], f / 20, fp, res[i]          # 50 Hz envelope, like the model


def burst_stats(env, fsr):
    a = env > np.percentile(env, 75); d = np.diff(np.r_[0, a.astype(int), 0])
    dur = (np.where(d == -1)[0] - np.where(d == 1)[0]) / fsr
    return dict(cv=env.std() / env.mean(), mean_dur=dur.mean(), p90r=np.percentile(dur, 90) / np.median(dur), sd_dur=dur.std(), n_b=len(dur))


def stage_stats():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, 'dataset_[12]', '*.mat'))):
        b = os.path.basename(f)[:-4]; p, ds, med, side = b.split('_'); m = sio.loadmat(f); k = [k for k in m if not k.startswith('__')][0]
        env, fsr, fp, prom = envelope(m[k].ravel().astype(float), FS[int(p[1:])]); h = len(env) // 2
        for part, e in [('all', env), ('A', env[:h]), ('B', env[h:])]:
            rows.append(dict(id=b, pat=int(p[1:]), ds=int(ds), med=med, side=side, part=part, fpeak=fp, prom=prom, **burst_stats(e, fsr)))
    pd.DataFrame(rows).to_csv('real_stats_halves.csv', index=False)


# ---------------------------------------------------------------- twin library (free-running)
def free(K, D, sw, T=70.0, seed=0):
    K = np.asarray(K); B = K.size; rng = np.random.default_rng(seed); N = sim.N; DT = sim.DT
    om = sw[:, None] * rng.standard_normal((B, N)); th = rng.uniform(0, 2 * np.pi, (B, N)); sq = np.sqrt(2 * D * DT)[:, None]; Z = []
    for s in range(int(T / DT)):
        z = np.exp(1j * th).mean(1); R = np.abs(z); psi = np.angle(z)
        th += (om + (K * R)[:, None] * np.sin(psi[:, None] - th)) * DT + sq * rng.standard_normal((B, N))
        if s % sim.CTRL_EVERY == 0 and s * DT >= sim.BURN: Z.append(np.exp(1j * th).mean(1))
    return np.array(Z)


def model_stats(Z, bw=3.0):
    fsr = 1 / (sim.DT * sim.CTRL_EVERY); sos = ss.butter(3, bw, btype='low', fs=fsr, output='sos'); out = []
    for j in range(Z.shape[1]):
        z = Z[:, j]; zf = ss.sosfiltfilt(sos, z.real) + 1j * ss.sosfiltfilt(sos, z.imag); env = np.abs(zf)[50:-50]
        a = env > np.percentile(env, 75); d = np.diff(np.r_[0, a.astype(int), 0]); dur = (np.where(d == -1)[0] - np.where(d == 1)[0]) / fsr
        out.append(dict(cv=env.std() / env.mean(), mean_dur=dur.mean(), p90r=np.percentile(dur, 90) / np.median(dur), sd_dur=dur.std()))
    return out


def stage_library():
    rng = np.random.default_rng(2026); M = 1500
    sw = rng.uniform(9, 45, M); kap = rng.uniform(0.6, 1.4, M); D = rng.uniform(1, 10, M); K = sim.kc(sw) * kap; parts = []
    for i in range(0, M, 500):
        parts += model_stats(free(K[i:i + 500], D[i:i + 500], sw[i:i + 500], seed=100 + i))
    L = pd.DataFrame(parts); L['kappa'] = kap; L['sw'] = sw; L['D'] = D; L.to_pickle('.cache/lib_ext.pkl')


# ---------------------------------------------------------------- hold-out tests
def stage_holdout():
    L = pd.read_pickle('.cache/lib_ext.pkl'); R = pd.read_csv('real_stats_halves.csv')
    feat = ['cv', 'mean_dur']; sd = L[feat].std().values; X = L[feat].values
    allr = R[(R.part == 'all') & (R.med == 'OFF')]
    print('share of OFF recordings with cv above the library 99th percentile / maximum:', (allr.cv > L.cv.quantile(.99)).mean(), (allr.cv > L.cv.max()).mean())

    def twin_predict(cv, md, k=30):
        d = (((X - np.array([cv, md])) / sd) ** 2).sum(1); return L.iloc[np.argsort(d)[:k]][['cv', 'mean_dur', 'p90r']].median()

    def evaluate(pairs, label):
        rows = []
        for _, r in pairs.iterrows():
            tr = pairs[pairs.pat != r.pat]; tw = twin_predict(r.cv, r.mean_dur)       # leave-one-patient-out references
            Xr = np.c_[np.ones(len(tr)), tr.cv, tr.mean_dur]; beta = np.linalg.lstsq(Xr, tr.t_p90r.values, rcond=None)[0]
            rows.append(dict(pat=r.pat, obs=r.t_p90r, twin=tw.p90r, pop=tr.t_p90r.median(), reg=beta @ np.array([1, r.cv, r.mean_dur]),
                             tw_md=tw.mean_dur, obs_md=r.t_md, pop_md=tr.t_md.median(), obs_cv=r.t_cv, tw_cv=tw.cv, pop_cv=tr.t_cv.median()))
        E = pd.DataFrame(rows)

        def summ(E):
            o = {'MAE_' + m: np.mean(np.abs(E[m] - E.obs)) for m in ['twin', 'pop', 'reg']}
            o.update(rho_twin=spearmanr(E.twin, E.obs)[0], rho_reg=spearmanr(E.reg, E.obs)[0],
                     md_MAE_twin=np.mean(np.abs(E.tw_md - E.obs_md)), md_MAE_pop=np.mean(np.abs(E.pop_md - E.obs_md)), md_rho=spearmanr(E.tw_md, E.obs_md)[0]); return o
        pts = E.pat.unique(); rng = np.random.default_rng(0)
        bs = pd.DataFrame([summ(pd.concat([E[E.pat == p] for p in rng.choice(pts, len(pts))])) for _ in range(2000)]); pt = summ(E)
        print('\n==', label, len(E), 'predictions,', len(pts), 'patients')
        for k_, v in pt.items(): print(f'{k_:12s} {v:.3f}  95% CI [{bs[k_].quantile(.025):.3f}, {bs[k_].quantile(.975):.3f}]')
        return E
    w = allr.pivot_table(index=['pat', 'side'], columns='ds', values=['cv', 'mean_dur', 'p90r']).dropna(); w.columns = [f'{a}_{b}' for a, b in w.columns]; w = w.reset_index()
    P = pd.concat([pd.DataFrame(dict(pat=w.pat, cv=w[f'cv_{a}'], mean_dur=w[f'mean_dur_{a}'], t_cv=w[f'cv_{b}'], t_md=w[f'mean_dur_{b}'], t_p90r=w[f'p90r_{b}'])) for a, b in [(1, 2), (2, 1)]], ignore_index=True)
    evaluate(P, 'cross-recording').to_csv('holdout_test1.csv', index=False)
    h = R[(R.med == 'OFF') & (R.part.isin(['A', 'B']))].pivot_table(index=['id', 'pat'], columns='part', values=['cv', 'mean_dur', 'p90r']).dropna(); h.columns = [f'{a}_{b}' for a, b in h.columns]; h = h.reset_index()
    P2 = pd.concat([pd.DataFrame(dict(pat=h.pat, cv=h[f'cv_{a}'], mean_dur=h[f'mean_dur_{a}'], t_cv=h[f'cv_{b}'], t_md=h[f'mean_dur_{b}'], t_p90r=h[f'p90r_{b}'])) for a, b in [('A', 'B'), ('B', 'A')]], ignore_index=True)
    evaluate(P2, 'split-half').to_csv('holdout_test2.csv', index=False)


# ---------------------------------------------------------------- Sobol sensitivity
def stage_sobol():
    names = ['kappa', 'sigma', 'D', 'amp', 'theta']; lo = np.array([0.8, 9, 1, 0.2, 0.25]); hi = np.array([1.4, 45, 10, 0.6, 0.60]); k = 5; N = 128
    rng = np.random.default_rng(5); A = rng.random((N, k)); B = rng.random((N, k))
    X = np.vstack([A, B] + [np.where(np.arange(k) == i, B, A) for i in range(k)]) * (hi - lo) + lo
    kap, sg, D, amp, th = X.T; K = sim.kc(sg) * kap; T = 12.0
    res = pd.DataFrame(X, columns=names)
    res['b0'] = sim.simulate(K, D, sg, sim.NoStim(), T=T, seed=1)['burst']; res['bc'] = sim.simulate(K, D, sg, sim.Continuous(amp), T=T, seed=2)['burst']
    ot = sim.simulate(K, D, sg, sim.Threshold(th, amp), T=T, seed=3); res['bt'] = ot['burst']; res['duty'] = ot['energy'] / np.maximum(amp ** 2, 1e-9); res['excess'] = res.bt - res.bc

    def sobol(f, nboot=500):
        f = np.asarray(f); fa = f[:N]; fb = f[N:2 * N]; fab = [f[(2 + i) * N:(3 + i) * N] for i in range(k)]
        def est(ix):
            a = fa[ix]; b = fb[ix]; v = np.var(np.r_[a, b])
            return np.array([np.mean(b * (fab[i][ix] - a)) / v for i in range(k)]), np.array([0.5 * np.mean((a - fab[i][ix]) ** 2) / v for i in range(k)])
        s1, st = est(np.arange(N)); bs = [est(np.random.default_rng(j).integers(0, N, N)) for j in range(nboot)]
        return s1, st, 1.96 * np.std([b[0] for b in bs], 0), 1.96 * np.std([b[1] for b in bs], 0)
    out = []
    for col in ['bt', 'duty', 'excess']:
        s1, st, e1, et = sobol(res[col].values)
        out += [dict(output=col, param=n, S1=s1[i], S1_ci=e1[i], ST=st[i], ST_ci=et[i]) for i, n in enumerate(names)]
    pd.DataFrame(out).to_csv('sobol_indices.csv', index=False)


# ---------------------------------------------------------------- posterior draws and threshold recommendation
def stage_posterior():
    L = pd.read_pickle('.cache/lib_ext.pkl'); R = pd.read_csv('real_stats_halves.csv'); allr = R[(R.part == 'all') & (R.med == 'OFF')].reset_index(drop=True)
    feat = ['cv', 'mean_dur']; sd = L[feat].std().values; X = L[feat].values; k = 24; rows = []
    for h, r in allr.iterrows():
        idx = np.argsort((((X - np.array([r.cv, r.mean_dur])) / sd) ** 2).sum(1))[:k]
        rows += [dict(h=h, id=r.id, pat=r.pat, draw=j, kappa=L.kappa[i], sw=L.sw[i], D=L.D[i]) for j, i in enumerate(idx)]
    Dr = pd.DataFrame(rows); K = sim.kc(Dr.sw.values) * Dr.kappa.values; sg = Dr.sw.values; D = Dr.D.values; A = 0.37; T = 12.0; n = len(Dr)
    Dr['b0'] = sim.simulate(K, D, sg, sim.NoStim(), T=T, seed=11)['burst']; Dr['bc'] = sim.simulate(K, D, sg, sim.Continuous(np.full(n, A)), T=T, seed=12)['burst']
    ths = [0.2, 0.3, 0.4, 0.5]
    for th in ths:
        o = sim.simulate(K, D, sg, sim.Threshold(np.full(n, th), np.full(n, A)), T=T, seed=13); Dr[f'b_{th}'] = o['burst']; Dr[f'e_{th}'] = o['energy'] / A ** 2
    Dr.to_pickle('.cache/thr_draws.pkl')
    sync = Dr.b0 > 0.05; S = Dr[sync].copy()
    for th in ths: S[f'ok_{th}'] = S[f'b_{th}'] <= 0.2 * S.b0          # at least 80 % burst reduction
    def rec(df, minp=0.8):
        ok = [t for t in ths if df[f'ok_{t}'].mean() >= minp]; return max(ok) if ok else None
    res = []
    for h in S.groupby('h').filter(lambda g: len(g) >= 6).h.unique():
        g = S[S.h == h]; tr = g[g.draw % 2 == 0]; te = g[g.draw % 2 == 1]; pop = S[S.pat != g.pat.iloc[0]]; tp = rec(tr); tq = rec(pop)
        f = lambda t, d: (d[f'ok_{t}'].mean(), d[f'e_{t}'].mean()) if t is not None else (np.nan, np.nan)
        res.append(dict(h=h, theta_pers=tp, theta_pop=tq, ok_pers=f(tp, te)[0], ok_pop=f(tq, te)[0], duty_pers=f(tp, te)[1], duty_pop=f(tq, te)[1]))
    pd.DataFrame(res).to_csv('threshold_recommendation.csv', index=False)


if __name__ == '__main__':
    globals()['stage_' + sys.argv[1]]()
