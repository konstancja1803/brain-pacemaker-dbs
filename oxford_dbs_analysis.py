"""Section 6.11: effect of 130 Hz stimulation on subthalamic beta in the 26 Oxford hemispheres (Figure 9).

For each hemisphere the script compares the recording before (base) and during (dbs) stimulation:
  * stimulation artefacts are removed with notch filters at 130 Hz, its harmonics and subharmonics,
  * the beta peak (13-35 Hz) is found in the baseline spectrum after removing the aperiodic 1/f part,
  * beta power in a band of 3 Hz either side of that peak is compared (power ratio, during / before),
  * burst duration (Hilbert envelope above its own 75th percentile) is compared (duration ratio).
Outputs: oxford_beta_power.csv (per hemisphere), oxford_duration_ratio.npy and a printed summary.

Usage:  DATA=/path/to/folder python oxford_dbs_analysis.py
DATA must hold the Oxford dataset file  .../DBS/MATRIX_DBS.mat  (see README for the download).
Requires NumPy >= 2.0 (np.trapezoid), SciPy, pandas, h5py.
"""
import os
import numpy as np, pandas as pd, h5py, scipy.signal as ss
from scipy.stats import wilcoxon

DATA = os.environ.get('DATA', 'data')
MAT = os.environ.get('MATRIX_DBS', os.path.join(DATA, 'DBS', 'MATRIX_DBS.mat'))
NOTCH = [130, 260, 390, 520, 65, 195, 325]


def load(path):
    f = h5py.File(path, 'r')
    M = f['MATRIX_DBS']
    fs = M['fs'][:].ravel()
    base = [np.array(f[M['signal_base'][i, 0]]).ravel() for i in range(26)]
    dbs = [np.array(f[M['signal_dbs'][i, 0]]).ravel() for i in range(26)]
    return fs, base, dbs


def clean(x, fs):
    y = x - x.mean()
    for h in NOTCH:
        if h < fs / 2 - 3:
            b, a = ss.iirnotch(h, 30, fs=fs)
            y = ss.filtfilt(b, a, y)
    return y


def bandpow(y, fs, lo, hi):
    fr, P = ss.welch(y, fs, nperseg=int(fs * 2))
    m = (fr >= lo) & (fr <= hi)
    return np.trapezoid(P[m], fr[m]), fr, P


def burst_durations(env, f):
    a = env > np.percentile(env, 75)
    d = np.diff(np.r_[0, a.astype(int), 0])
    return (np.where(d == -1)[0] - np.where(d == 1)[0]) / f


def mean_duration(y, fs, fp):
    q = int(round(fs / 1024))
    y2 = ss.decimate(y, q, ftype='fir', zero_phase=True) if q > 1 else y
    ff = fs / q
    sos = ss.butter(3, [fp - 3, fp + 3], btype='band', fs=ff, output='sos')
    env = np.abs(ss.hilbert(ss.sosfiltfilt(sos, y2)))[int(ff):-int(ff)]
    return burst_durations(env, ff).mean()


def main():
    fs, base, dbs = load(MAT)
    rows, dur_ratio = [], []
    for i in range(26):
        f_ = fs[i]
        yb, yd = clean(base[i], f_), clean(dbs[i], f_)
        pb, fr, Pb = bandpow(yb, f_, 13, 35)
        pd_, _, _ = bandpow(yd, f_, 13, 35)
        sel = (fr >= 5) & (fr <= 60) & ~((fr >= 10) & (fr <= 45))
        A = np.polyfit(np.log10(fr[sel]), np.log10(Pb[sel]), 1)          # aperiodic 1/f fit
        b = (fr >= 13) & (fr <= 35)
        res = np.log10(Pb[b]) - np.polyval(A, np.log10(fr[b]))
        fp = fr[b][np.argmax(res)]                                       # beta peak of the baseline
        pbp = bandpow(yb, f_, fp - 3, fp + 3)[0]
        pdp = bandpow(yd, f_, fp - 3, fp + 3)[0]
        dur_b, dur_d = mean_duration(yb, f_, fp), mean_duration(yd, f_, fp)
        dur_ratio.append(dur_d / dur_b)
        rows.append(dict(i=i, fs=f_, fpeak=fp, prominence=res.max(), power_base=pbp, power_dbs=pdp,
                         power_ratio=pdp / pbp, power_ratio_wideband=pd_ / pb, duration_ratio=dur_d / dur_b))
    O = pd.DataFrame(rows)
    O.to_csv('oxford_beta_power.csv', index=False)
    np.save('oxford_duration_ratio.npy', np.array(dur_ratio))
    print(len(O), 'hemispheres')
    print('median power ratio (peak band) %.3f; beta reduced in %d of %d' %
          (O.power_ratio.median(), (O.power_ratio < 1).sum(), len(O)))
    print('Wilcoxon p (log power ratio) = %.2g' % wilcoxon(np.log10(O.power_ratio)).pvalue)
    print('median burst-duration ratio %.3f' % np.median(dur_ratio))


if __name__ == '__main__':
    main()
