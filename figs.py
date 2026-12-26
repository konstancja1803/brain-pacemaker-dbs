import pickle, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .25, 'figure.dpi': 150})
C = {'none': '#6b7280', 'cont': '#c2410c', 'thr': '#1d4ed8', 'twin': '#047857', 'q': '#7c3aed'}

r1 = pickle.load(open('results.pkl', 'rb'))
r2 = pickle.load(open('results2.pkl', 'rb'))
cur = r2['curves']; none = r2['none']; qev = r2['qev']; MARG = r2['MARG']
K = r1['consts']; RB = K['RB']; SUCC = K['SUCCESS']

# ----------------------------------------------------------------- Fig 1 time series
d = r1['demo']
fig, ax = plt.subplots(4, 1, figsize=(7.2, 6.4), sharex=True)
t = np.arange(d['none']['R'].shape[0]) * 0.02 + 2
lab = [('none', 'No stimulation', C['none']), ('cont', 'Continuous (tuned on the patient)', C['cont']),
       ('thr', 'Threshold controller (tuned on twin)', C['thr']), ('qlearn', 'Q-learning controller', C['q'])]
for a, (k, name, col) in zip(ax, lab):
    a.plot(t, d[k]['R'][:, 0], color=col, lw=1)
    a.axhline(RB, color='k', ls=':', lw=.8)
    a.set_ylim(0, 1); a.set_ylabel('R')
    a.set_title(name + '  (burst fraction %.2f)' % d[k]['burst'][0], fontsize=9, loc='left')
    if k != 'none':
        A = d[k]['A'][:, 0]
        a2 = a.twinx(); a2.fill_between(t[:len(A)], 0, A, color=col, alpha=.18, step='post')
        a2.set_ylim(0, 1.6); a2.set_yticks([]); a2.grid(False); a2.spines['right'].set_visible(False)
ax[-1].set_xlabel('time (s)')
fig.suptitle('Synchrony R(t) of one virtual patient under four conditions (shaded: stimulation amplitude)', fontsize=9, y=.995)
fig.tight_layout(); fig.savefig('fig1_timeseries.png'); plt.close(fig)

# ----------------------------------------------------------------- Fig 2 twin identification
fig, ax = plt.subplots(1, 3, figsize=(9, 3))
kk = r1['Kte'] / (2 * r1['Ste'] * np.sqrt(2 * np.pi) / np.pi); kt = r1['Kt'] / (2 * r1['St'] * np.sqrt(2 * np.pi) / np.pi)
for a, (x, y, nm) in zip(ax, [(kk, kt, 'coupling ratio κ'), (r1['Ste'], r1['St'], 'frequency spread σ (rad/s)'),
                              (r1['untreated_burst'], r1['tw_untreated'], 'untreated burst fraction')]):
    a.scatter(x, y, s=14, color=C['twin'], alpha=.8)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    a.plot([lo, hi], [lo, hi], 'k--', lw=.8)
    rho = stats.spearmanr(x, y)[0]
    a.set_title('%s\nSpearman ρ = %.2f' % (nm, rho), fontsize=9)
    a.set_xlabel('patient'); a.set_ylabel('twin')
fig.tight_layout(); fig.savefig('fig2_twin.png'); plt.close(fig)

# ----------------------------------------------------------------- helper: curves
def point(o):
    return (o['burst'] <= SUCC).mean(), o['energy'].mean(), np.median(o['burst'])

def series(fam, strat):
    if strat == 'ge':
        keys = [k for k in cur if k[0] == fam and k[1] == 'ge']
    else:
        keys = [(fam, strat, m) for m in MARG]
    pts = [point(cur[k]) for k in keys]
    return np.array(pts)

# ----------------------------------------------------------------- Fig 3 energy vs success tradeoff
fig, ax = plt.subplots(1, 1, figsize=(6.6, 4.3))
style = {('cont', 'or'): ('Continuous, tuned on patient', C['cont'], 'o', '-'),
         ('cont', 'tw'): ('Continuous, tuned on twin', C['cont'], 's', '--'),
         ('cont', 'ge'): ('Continuous, one setting for all', C['cont'], '^', ':'),
         ('thr', 'or'): ('Threshold, tuned on patient', C['thr'], 'o', '-'),
         ('thr', 'tw'): ('Threshold, tuned on twin', C['twin'], 's', '--'),
         ('thr', 'ge'): ('Threshold, one setting for all', C['thr'], '^', ':')}
for k, (name, col, mk, ls) in style.items():
    p = series(*k)
    # lower-left frontier: for each success level keep min energy
    idx = np.argsort(p[:, 0]); p = p[idx]
    ax.plot(p[:, 0] * 100, p[:, 1], color=col, marker=mk, ls=ls, lw=1.2, ms=4.5, label=name, alpha=.9)
for lam, o in qev.items():
    s, e, _ = point(o); ax.scatter(s * 100, e, marker='*', s=130, color=C['q'], zorder=5,
                                   label='Q-learning (λ=%g)' % lam if lam == 2.0 else 'Q-learning (λ=%g)' % lam)
ax.set_xlabel('patients controlled (burst fraction ≤ %.2f), %%' % SUCC)
ax.set_ylabel('mean stimulation energy (rad² per pulse)')
ax.legend(fontsize=7, frameon=False, loc='upper left')
ax.set_title('Energy needed to control a given share of the 60 test patients', fontsize=9, loc='left')
fig.tight_layout(); fig.savefig('fig3_tradeoff.png'); plt.close(fig)

json.dump(dict(ok=True), open('figs_ok.json', 'w'))
print('figures done')
