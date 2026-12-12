# Galactic Drift

**No credible detection.** A distance-dependent acceleration survives subtraction of shared timing errors in this sample. Its expected signal is too small to isolate in the data. Free intrinsic period derivatives make it unidentifiable even with noiseless clocks.

We matched detached Kepler and TESS candidates to Gaia. The seven pairs have similar directions and observing windows. A fixed Galactic field predicts 1.66–6.95 milliseconds of differential delay over ten years before fitting epochs and periods. The two methods time 8,497 eclipses. A joint fit to 728 shared-window measurements retains 1.96% of the initial information. Its formal error is 1,062 times the field amplitude. The estimated amplitude changes sign after matched differencing and between missions. A withheld-season prediction fails. No confidence bound on gravity is justified by these errors.

| Question | Evidence |
| --- | --- |
| Which targets and data? | [Identifiers, coordinates, distances and transverse acceleration](data/design/geometry.csv) · [Product IDs and hashes](data/design/products.csv) · [Sources](SOURCES.md) |
| What was fixed before the late fluxes? | [Protocol](PROTOCOL.md) · [Forecast](data/design/forecast.json) · [Expected contrasts](data/design/projected_predictions.csv) · [Holdout result](results/holdout.json) |
| Where are the measurements? | [Eclipse times](data/observations/times.csv) · [Rejected events](data/observations/rejects.csv) · [Matched means](data/observations/matched.csv) · [Published comparison](results/external.csv) |
| How fragile are the estimates? | [Fits](results/fits.csv) · [Projection](results/projection.csv) · [Distance slope](results/distance_slopes.csv) · [Uncertainty budget](results/uncertainty_budget.csv) |
| What was injected? | [Timing scenarios](simulations/recovery.csv) · [Interpolated flux](simulations/flux_recovery.csv) · [Translated timestamps](simulations/timewarp.csv) · [Noise calibration](simulations/variance_audit.csv) |
| Which epoch helps? | [Equal-hours comparison](results/schedules.csv) · [Nonoverlapping slots](results/nonoverlap.csv) · [One cadence experiment](simulations/pilot_epoch.csv) |

## Verify from a clean checkout

Python 3.12 with the pinned NumPy and SciPy releases is sufficient. The tests and masked replays work offline after dependencies are installed. Run the following from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check PYTHON=.venv/bin/python
```

Use `make quick PYTHON=.venv/bin/python` for the timing-level replay alone. The full check refits reduced exposure-integrated light curves for both controls and can take several minutes. It checks the data manifest before and after, verifies both commitments, predicts under masked labels, compares with the committed predictions and tests numerical bounds on the recovered changes. It writes only under ignored `work/`. Scored cases use shared noise. Reproducing an injection checks the analysis, it does not establish an astronomical detection.

The [lock](https://github.com/nazeeh111/Galactic-Drift/commit/aedc9aff684d03c13299483390783175f28e011f) preceded access to the reserved fluxes. [Flux predictions](https://github.com/nazeeh111/Galactic-Drift/commit/9ffd7247825779a5cb1162c682e066baf6318ca3) and [timing predictions](https://github.com/nazeeh111/Galactic-Drift/commit/b799454496d90120724ff46f7621910132264f3f) preceded the [first disclosure](https://github.com/nazeeh111/Galactic-Drift/commit/56f618d). The interpolated-flux clock control leaked. The supplemental timestamp test has its own commitment and [predictions before disclosure](https://github.com/nazeeh111/Galactic-Drift/commit/bc47026dd78f4ae430e26095cbb95c2e1b7add5a). The random seeds are now public. This was analyst masking with an auditable sequence. It cannot become a fresh blind by rerunning it.

## Interpret the files

* `data/design/` holds identifiers, sample selection, coverage, prereveal estimates and predictions. KIC, TIC and Gaia source IDs are integers. Read them as strings to avoid precision loss. `early_*.npy` holds the fitted coefficients, noise root and null space. The observable predictions are the contrasts. The unconstrained raw coefficients depend on a choice of gauge.
* `data/observations/` contains derived measurements. In `times.csv`, P and S follow the Kepler epoch. `bkjd` is the **calculated** eclipse time in BJD minus 2454833. `bjd_a` and `bjd_b` are the estimated full barycentric dates, assuming the corrected TDB scale. `a_s` and `b_s` are observed minus calculated in seconds. `sa_s` and `sb_s` are conditional timing errors. A uses an integrated spline, B uses reflected wings. They share photons. Depth and noise are fractional, `n` counts samples, `width_d` is the extraction width parameter in days and `exposure_s` the adopted effective exposure. In window tables `n` counts eclipses, `second` is the mean squared time in decades from BKJD 700, and calendar labels do not denote official sectors. The `template` rows also contribute to the early fit.
* `data/exploratory/` keeps post-reveal reductions separate. None replace the locked measurements. `simulations/` contains synthetic effects and their recovery. `results/` contains conditional fits, diagnostics and schedules. Acceleration is positive away from the Solar System, in units of 10⁻¹⁰ m s⁻² where labeled A0. Field scale 1 is the illustrative source-minus-Solar-System prediction. Only the rows marked conditional independent in the budget combine in quadrature.
* The best single added campaign in the tested range is 2036. For one second per eclipse, 2027, 2028, 2035 and 2036 outperform uniform 2027, 2030, 2033 and 2036 at equal time. The nonoverlapping plan lowers the formal error by 12.3%, still leaving 60 model units. Dates are nominal barycentric ephemerides. Check contemporary eclipse phases, visibility, spacecraft constraints and clock ties before observing.

## Recompute

`make results PYTHON=.venv/bin/python` regenerates the main fit, diagnostics, Monte Carlo and schedules from included measurements. It rewrites numerical outputs. Use a throwaway clone when testing platform-dependent numerical changes. `make fetch` and `make reduce` are optional online and raw-data steps described in [the source inventory](SOURCES.md). The original raw data are obtained from their providers. No restricted material, personal credentials or complete archive light curves are needed for the offline replay.
