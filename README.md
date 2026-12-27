# Adaptive deep brain stimulation: a digital twin of beta synchronisation

Code, cached results and the interactive demo for the project report *Adaptive deep brain stimulation: a digital twin of beta synchronisation in Parkinson's disease* (Konstancja Król, 2026).

The study is computational. A Kuramoto model of 100 phase oscillators generates virtual patients with burst-like synchrony; continuous, threshold (adaptive) and Q-learning stimulation controllers are compared; a reduced one-equation model gives the best possible feedback rule; and the model is tested against open human subthalamic recordings. No patient was treated.

## Authorship and use of AI

The research question, the design of the project, the choice of model and data, and the interpretation of the results are mine. The code for the simulations, the analyses and the figures was written with the help of an AI assistant (Claude, Anthropic). I checked the results against the data and the literature and asked for corrections where they were wrong. The report discloses this as well.

## Layout

All files are in this folder.

| File | Content |
|---|---|
| `sim.py` | Virtual-patient model (batched NumPy), controllers (`NoStim`, `Continuous`, `Threshold`), simulator |
| `exp.py`, `exp2.py`, `exp3.py` | Main experiment, corrected protocol with trade-off curves, heterogeneous population |
| `red.py`, `cal.py`, `cal2.py`, `val1.py`, `val2.py` | Reduced model, calibration of its two constants, validation against the full simulation |
| `opt.py`, `run_opt1.py` | Optimal feedback rule by dynamic programming (average-cost policy iteration) |
| `deploy.py` | Optimal rule deployed in the full simulator |
| `sense.py`, `an_sense.py` | Sensing ablation (delay, filtering, noise) |
| `figs.py`, `figs2.py`, `analysis3.py` | Figures and summary statistics of Sections 6.1 to 6.9 |
| `oxford_dbs_analysis.py` | Stimulation effect on beta power and burst duration in the 26 Oxford hemispheres (Section 6.11, Figure 9) |
| `holdout_sensitivity.py` | Burst statistics of the 75 Zenodo recordings, twin library, hold-out tests, Sobol analysis, posterior simulations (Sections 6.11 and 6.12) |
| `comic.py`, `traces.py` | Graphical abstract (traces are drawn from the model) |
| `real_burst_stats.csv`, `real_twin_fit.csv` | Per-recording burst statistics and the twin fit used in Figure 9 |
| `*.pkl` (all `.pkl` files) | Cached outputs of the long runs, so the figures can be redrawn without re-simulating |
| `demo.html` | The interactive simulator ("Brain pacemaker lab") as one self-contained page |

## Requirements

Python 3.11, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, pandas 3.0, h5py (real data only). Versions are those used for the report; nearby versions should work.

## Reproducing the simulation results

Run the scripts from this folder (they read and write the `.pkl` files in the current folder, so keep the `*.pkl` files here if you want to skip the long runs). Order used for the report:

1. `python exp.py` creates the virtual cohorts and the first results (`results.pkl`).
2. `python exp2.py`, `python exp3.py` run the corrected protocol and the heterogeneous population (`results2.pkl`, `results3.pkl`, `grids.pkl`).
3. `python cal.py`, `python cal2.py`, then `python val1.py`, `python val2.py` calibrate and validate the reduced model.
4. `python run_opt1.py`, `python deploy.py`, `python sense.py`, `python an_sense.py` run the optimal rule, its deployment and the sensing ablation.
5. `python figs.py`, `python figs2.py`, `python analysis3.py` redraw the figures and print the statistics.

All random number generators are seeded; held-out test patients use seeds never used for tuning. Each script takes minutes to tens of minutes on two CPU cores. A short check that the model runs:

```python
import numpy as np, sim
K, D, sw = sim.sample_patients(4, seed=1)
out = sim.simulate(K, D, sw, sim.NoStim(), T=8, seed=0)
print(out["burst"], out["meanR"])
```

## Real data

The report uses two open datasets, which are not redistributed here:

* Pardo-Valencia J, Fernández-García C, Alonso-Frech F, Foffani G. Oscillatory vs. non-oscillatory subthalamic beta activity in Parkinson's disease [dataset]. Zenodo 2023, v1.0.0, <https://zenodo.org/records/10078352> (CC BY 4.0).
* Wiest C, Torrecillos F, Pogosyan A, Baig F, Pereira EA, Morgante F, Ashkan K, Tan H. STN local field potential recordings from awake patients with Parkinson's, ON and OFF meds, and during 130 Hz DBS [dataset]. University of Oxford 2022, doi:10.5287/bodleian:mzJ7YwXvo (CC BY-SA 4.0).

Download them and set the environment variable `DATA` to the folder that holds them (`dataset_1`, `dataset_2` for the Zenodo recordings; the Oxford file is expected at `$DATA/DBS/MATRIX_DBS.mat`, or set `MATRIX_DBS` to its path). Then:

* `python oxford_dbs_analysis.py` compares the 26 hemispheres before and during stimulation (notch filters at the stimulation frequency and harmonics, a band of 3 Hz either side of each recording's own beta peak, Hilbert envelope; a burst is the envelope above its own 75th percentile).
* `python holdout_sensitivity.py stats|library|holdout|sobol|posterior` (in that order) reproduces the burst statistics, the hold-out tests of Section 6.12, the Sobol analysis and the posterior threshold simulations. The resulting tables are `real_stats_halves.csv`, `holdout_test1.csv`, `holdout_test2.csv`, `sobol_indices.csv`, `threshold_recommendation.csv` and `posterior_summary.csv`; Figure 10 is `fig10_holdout.png`.

## Limits

The model is phenomenological (no spiking neurons, no basal-ganglia loop). The report lists what the simulations and the open recordings can and cannot show; please read Sections 6.11 and 8 before reusing a number.

## Licence and citation

Code: MIT licence (see `LICENSE`). Data: see the licences of the two datasets above. If you use this work, cite the report (Król K., 2026).
