# Adaptive deep brain stimulation: a digital twin of beta synchronisation

Code, cached results and the interactive demo for the project report *Adaptive deep brain stimulation: a digital twin of beta synchronisation in Parkinson's disease* (Konstancja Król, 2026).

The study is computational. A Kuramoto model of 100 phase oscillators generates virtual patients with burst-like synchrony; continuous, threshold (adaptive) and Q-learning stimulation controllers are compared; a reduced one-equation model gives the best possible feedback rule; and the model is tested against open human subthalamic recordings. No patient was treated.

## Layout

| Path | Content |
|---|---|
| `simulation/sim.py` | Virtual-patient model (batched NumPy), controllers (`NoStim`, `Continuous`, `Threshold`), simulator |
| `simulation/exp.py`, `exp2.py`, `exp3.py` | Main experiment, corrected protocol with trade-off curves, heterogeneous population |
| `simulation/red.py`, `cal.py`, `cal2.py`, `val1.py`, `val2.py` | Reduced model, calibration of its two constants, validation against the full simulation |
| `simulation/opt.py`, `run_opt1.py` | Optimal feedback rule by dynamic programming (average-cost policy iteration) |
| `simulation/deploy.py` | Optimal rule deployed in the full simulator |
| `simulation/sense.py`, `an_sense.py` | Sensing ablation (delay, filtering, noise) |
| `simulation/figs.py`, `figs2.py`, `analysis3.py` | Figures and summary statistics of Sections 6.1 to 6.9 |
| `simulation/comic.py`, `traces.py` | Graphical abstract (traces are drawn from the model) |
| `real_data/notebook.ipynb`, `log.md` | Analysis of the open recordings (Section 6.11): every cell as it was run, with its output |
| `real_data/real_burst_stats.csv`, `real_twin_fit.csv` | Per-recording burst statistics and the twin fit used in Figure 9 |
| `results_cache/*.pkl` | Cached outputs of the long runs, so the figures can be redrawn without re-simulating |
| `demo.html` | The interactive simulator ("Brain pacemaker lab") as one self-contained page |

## Requirements

Python 3.11, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, pandas 3.0, h5py (real data only). Versions are those used for the report; nearby versions should work.

## Reproducing the simulation results

Run the scripts from inside `simulation/` (they read and write the `.pkl` files in the current folder, so copy `results_cache/*.pkl` there first if you want to skip the long runs). Order used for the report:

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

Download them, then open `real_data/notebook.ipynb`. The notebook still contains the absolute paths of the machine it was run on (`/home/claude/data/...`); change them to your download folder. The cell that computes the burst statistics is documented in the report (notch filters at the stimulation frequency and harmonics, a band of 3 Hz either side of each recording's own beta peak, Hilbert envelope, a burst is the envelope above its own 75th percentile).

## Limits

The model is phenomenological (no spiking neurons, no basal-ganglia loop). The report lists what the simulations and the open recordings can and cannot show; please read Sections 6.11 and 8 before reusing a number.

## Licence and citation

Code: MIT licence (see `LICENSE`). Data: see the licences of the two datasets above. If you use this work, cite the report (Król K., 2026).

## Section 6.12 (hold-out, sensitivity and posterior tests)

`real_data/holdout_sensitivity.py` reproduces the hold-out tests, the Sobol analysis and the posterior threshold simulations
(`python real_data/holdout_sensitivity.py stats|library|holdout|sobol|posterior`, in that order; the raw recordings must be
downloaded separately, see above). The resulting tables are in `real_data/` (`holdout_test1.csv`, `holdout_test2.csv`,
`sobol_indices.csv`, `threshold_recommendation.csv`, `posterior_summary.csv`, `real_stats_halves.csv`) and Figure 10 is `fig10_holdout.png`.
