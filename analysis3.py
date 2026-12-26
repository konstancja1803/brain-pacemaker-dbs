import pickle, numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r = pickle.load(open('results3.pkl', 'rb')); cur = r['curves']; SUCC = 0.10
def pt(o): return (o['burst'] <= SUCC).mean(), o['energy'].mean()
print('rho', r['rho'], 'untreated burst corr', r['untreated_corr'])
n = r['none']; print('untreated success %.3f median burst %.3f meanR %.3f' % (pt(n)[0], np.median(n['burst']), n['meanR'].mean()))
print('all points:')
for k, o in sorted(cur.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
    s, e = pt(o); print(k, 'succ %.2f en %.4f' % (s, e))
print('--- cheapest reaching level')
strats = {'cont_or': ('cont', 'or'), 'cont_tw': ('cont', 'tw'), 'cont_ge': ('cont', 'ge'), 'thr_or': ('thr', 'or'), 'thr_tw': ('thr', 'tw'), 'thr_ge': ('thr', 'ge')}
for nm, (f, s) in strats.items():
    pts = [(k,) + pt(o) for k, o in cur.items() if k[0] == f and k[1] == s]
    row = []
    for lvl in (0.8, 0.9, 0.95):
        ok = [p for p in pts if p[1] >= lvl - 1e-9]
        if ok:
            b = min(ok, key=lambda p: p[2]); row.append('%.0f%%@%.4f' % (b[1] * 100, b[2]))
        else: row.append('-')
    print(nm, row)
def dominated(f, k):
    s, e = pt(cur[k])
    return any(os >= s - 1e-9 and oe <= e + 1e-9 for kk, o in cur.items() if kk[0] == f and kk[1] == 'ge' for os, oe in [pt(o)])
ms = sorted({k[2] for k in cur if k[1] == 'tw'})
for f in ('thr', 'cont'):
    print(f, 'twin points dominated by a population setting: %d of %d' % (sum(dominated(f, (f, 'tw', m)) for m in ms), len(ms)))
    print(f, 'twin points dominated by patient-tuned: %d of %d' % (sum(
        any(pt(cur[(f, 'or', m2)])[0] >= pt(cur[(f, 'tw', m)])[0] - 1e-9 and pt(cur[(f, 'or', m2)])[1] <= pt(cur[(f, 'tw', m)])[1] + 1e-9 for m2 in ms) for m in ms), len(ms)))
fig, ax = plt.subplots(figsize=(6.6, 4.2))
sty = {('cont', 'or'): ('Continuous, tuned on patient', '#c2410c', 'o', '-'), ('cont', 'tw'): ('Continuous, tuned on twin', '#c2410c', 's', '--'),
       ('cont', 'ge'): ('Continuous, one setting for all', '#c2410c', '^', ':'), ('thr', 'or'): ('Threshold, tuned on patient', '#1d4ed8', 'o', '-'),
       ('thr', 'tw'): ('Threshold, tuned on twin', '#047857', 's', '--'), ('thr', 'ge'): ('Threshold, one setting for all', '#1d4ed8', '^', ':')}
for (f, s), (nm, col, mk, ls) in sty.items():
    p = np.array([pt(o) for k, o in cur.items() if k[0] == f and k[1] == s]); p = p[np.argsort(p[:, 0])]
    ax.plot(p[:, 0] * 100, p[:, 1], color=col, marker=mk, ls=ls, lw=1.2, ms=4.5, label=nm)
ax.set_xlabel('patients controlled (burst fraction ≤ 0.10), %'); ax.set_ylabel('mean stimulation energy (rad² per pulse)')
ax.grid(alpha=.25); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(fontsize=7, frameon=False); ax.set_title('Heterogeneous population: energy needed to control a given share of patients', fontsize=9, loc='left')
fig.tight_layout(); fig.savefig('fig4_hetero.png', dpi=150)
def paired(a, b):
    ok = (a['burst'] <= SUCC) & (b['burst'] <= SUCC); x, y = a['energy'][ok], b['energy'][ok]
    rat = x / y; rb = np.random.default_rng(1); m = [np.median(rb.choice(rat, len(rat))) for _ in range(4000)]
    return int(ok.sum()), float(np.median(rat)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(stats.wilcoxon(x, y).pvalue)
