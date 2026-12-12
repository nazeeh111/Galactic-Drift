# Galactic Drift

**No credible detection.** A distance-dependent pattern survives removal of shared clock errors in the measurement model. Its expected size is too small to isolate in these data. Free intrinsic period derivatives make it unidentifiable even with noiseless clocks.

We matched detached Kepler and TESS candidates to Gaia. The seven pairs have similar directions and observing windows. A fixed Galactic field predicts 1.66–6.95 milliseconds of differential delay over ten years before fitting epochs and periods. The two methods time 8,497 eclipses. A joint fit to 728 shared-window measurements retains 1.96% of the initial information. Its formal error is 1,062 times the field amplitude. The estimated amplitude changes sign after matched differencing and between missions. A withheld-season prediction fails. The pair jackknife gives a spread of 32,031 model units. These figures describe sensitivity under different assumptions. None gives a defensible confidence bound on gravity.

[Reproduction guide](REPRODUCE.md) · [Measurement catalog](data/observations/times.csv) · [Uncertainty budget](results/uncertainty_budget.csv) · [Follow-up visits](results/nonoverlap.csv)

| Question | Evidence |
| --- | --- |
| Which targets and data? | [Identifiers, coordinates, distances and transverse acceleration](data/design/geometry.csv) · [Product IDs and hashes](data/design/products.csv) · [Sources](SOURCES.md) |
| What was fixed before the late fluxes? | [Protocol](PROTOCOL.md) · [Forecast](data/design/forecast.json) · [Expected contrasts](data/design/projected_predictions.csv) · [Holdout result](results/holdout.json) |
| Where are the measurements? | [Eclipse times](data/observations/times.csv) · [Rejected events](data/observations/rejects.csv) · [Matched means](data/observations/matched.csv) · [Published comparison](results/external.csv) |
| How fragile are the estimates? | [Fits](results/fits.csv) · [Projection](results/projection.csv) · [Distance slope](results/distance_slopes.csv) · [Uncertainty budget](results/uncertainty_budget.csv) |
| What was injected? | [Timing scenarios](simulations/recovery.csv) · [Interpolated flux](simulations/flux_recovery.csv) · [Translated timestamps](simulations/timewarp.csv) · [Noise calibration](simulations/variance_audit.csv) |
| Which epoch helps? | [Equal-hours comparison](results/schedules.csv) · [Nonoverlapping slots](results/nonoverlap.csv) · [One cadence experiment](simulations/pilot_epoch.csv) |

## What the forecast and follow-up show

* [Chakrabarti et al.](https://arxiv.org/abs/2112.08231) proposed a measurement at about 0.1 seconds over a decade. Integrating their illustrative 10 cm/s per decade gives 0.05263 seconds before fitting the ephemeris. The two scales differ. Our independent optical reconstruction of the proposed KIC 4144236 Hubble visit gives a median 0.352 seconds and the historical Kepler prediction has a 6.09 second formal error. The original infrared simulation and visual sample were unavailable. The [catalog screens](results/windemuth_counts.csv) are assumption-dependent.
* [Von Essen et al.](https://arxiv.org/abs/2005.07203) report TESS ahead by 5.8 ± 2.5 seconds, or 3.8 ± 2.5 seconds after a two-second correction. Their 0.009 ± 0.015 seconds per day tests a rate. Neither number measures inter-mission curvature. We fit clock terms and do not subtract a universal step from the data.
* We checked the 518 data IDs of [HST program 17505](data/followup/hst_ids.csv) and extracted [374 G141 spatial scans](data/observations/hst_photometry.csv) from four nonfailed visits. The four targets differ from the seven pairs. [Measured primary midpoints](results/hst_midpoints.csv) shift by tens to thousands of seconds with the assumed profile or baseline. [Aperture checks](results/hst_aperture_checks.csv) show one particularly unstable visit. [Separate visit clocks](results/hst_contrasts.csv) absorb all four new contrasts. The independent photons cannot establish the acceleration.

## What the blinded checks show

The first [full survey test](simulations/SURVEY.md) revealed a severe clock leak. Wing reflection shifted by 1,383 field units for a clock alone at fixed weights. Subtracting the clock-only answer would have hidden the failure. Of [21 affected events](simulations/reflection_branches.csv), 18 involved a local minimum above the global optimum with unchanged masks. An exhaustive fit resolves those translation failures, but [56 timings](data/exploratory/global_reflection.csv) differ by over one second between two solutions on the full common sample.

We fixed the [new test](https://github.com/nazeeh111/Galactic-Drift/commit/b3a00852888aad1409ca58982e53614a1823d8ce), then committed [predictions](https://github.com/nazeeh111/Galactic-Drift/commit/66acc242455989a57ae6a2be5b4d2630e80060d3) before [disclosure](https://github.com/nazeeh111/Galactic-Drift/commit/af3e9bf70b57736cc74153cf094296371a939358). Centering the sample coordinates and computing scatter around a line gives a clock-only change below one millionth of a field unit. Both methods recover −1 within 0.00006, including after reweighting. The same photons and fixed event membership are used in the difference. [A simulated companion](simulations/local_clock_recovery.csv) still produces large false signals. The [17 rejections](data/exploratory/local_losses.csv) and all original errors remain in the record. The withheld seasons are spent.

## Verify from a clean checkout

Python 3.12 with the pinned NumPy and SciPy releases is sufficient. The tests and masked replays work offline after dependencies are installed. Run the following from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check PYTHON=.venv/bin/python
```

Use `make quick PYTHON=.venv/bin/python` for the timing-level replay alone. The full check refits two sets of real light-curve windows, audits all 21 extreme reflection failures and replays the survey from 8,480 individual measured events. It can take several minutes. It checks the data manifest before and after, verifies the mask commitments, predicts under masked labels, compares with the committed predictions and tests numerical bounds on the recovered changes. It writes only under ignored `work/`. Scored cases use shared noise. Reproducing an injection checks the analysis. It does not establish an astronomical detection.

The [lock](https://github.com/nazeeh111/Galactic-Drift/commit/aedc9aff684d03c13299483390783175f28e011f) preceded access to the reserved fluxes. [Flux predictions](https://github.com/nazeeh111/Galactic-Drift/commit/9ffd7247825779a5cb1162c682e066baf6318ca3) and [timing predictions](https://github.com/nazeeh111/Galactic-Drift/commit/b799454496d90120724ff46f7621910132264f3f) preceded the [first disclosure](https://github.com/nazeeh111/Galactic-Drift/commit/56f618d). The interpolated-flux clock control leaked. The supplemental timestamp test has its own commitment and [predictions before disclosure](https://github.com/nazeeh111/Galactic-Drift/commit/bc47026dd78f4ae430e26095cbb95c2e1b7add5a). The random seeds are now public. This was analyst masking with an auditable sequence. It cannot become a fresh blind by rerunning it.

## Interpret the files

* `data/design/` holds identifiers, sample selection, coverage, prereveal estimates and predictions. KIC, TIC and Gaia source IDs are integers. Read them as strings to avoid precision loss. `early_*.npy` holds the fitted coefficients, noise root and null space. The observable predictions are the contrasts. The unconstrained raw coefficients depend on a choice of gauge.
* `data/observations/` contains derived measurements. The HST [reduction and timing conventions](REPRODUCE.md#file-conventions-for-the-new-hst-data) are separate. In `times.csv`, P and S follow the Kepler epoch. `bkjd` is the **calculated** eclipse time in BJD minus 2454833. `bjd_a` and `bjd_b` are the estimated full barycentric dates, assuming the corrected TDB scale. `a_s` and `b_s` are observed minus calculated in seconds. `sa_s` and `sb_s` are conditional timing errors. A uses an integrated spline, B uses reflected wings. They share photons. Depth and noise are fractional, `n` counts samples, `width_d` is the extraction width parameter in days and `exposure_s` the adopted effective exposure. In window tables `n` counts eclipses, `second` is the mean squared time in decades from BKJD 700, and calendar labels do not denote official sectors. The `template` rows also contribute to the early fit.
* `data/exploratory/` keeps post-reveal reductions separate. None replace the locked measurements. `simulations/` contains synthetic effects and their recovery. `results/` contains conditional fits, diagnostics and schedules. Acceleration is positive away from the Solar System, in units of 10⁻¹⁰ m s⁻² where labeled A0. Field scale 1 is the illustrative source-minus-Solar-System prediction. Only the rows marked conditional independent in the budget combine in quadrature.
* The best single added campaign in the tested range is 2036. For one second per eclipse, 2027, 2028, 2035 and 2036 outperform uniform 2027, 2030, 2033 and 2036 at equal time. The nonoverlapping plan lowers the formal error by 12.3%, still leaving 60 model units. Dates are nominal barycentric ephemerides. Check contemporary eclipse phases, visibility, spacecraft constraints and clock ties before observing.

## Recompute

`make results PYTHON=.venv/bin/python` regenerates the main fit, diagnostics, Monte Carlo and schedules from included measurements. It rewrites numerical outputs. Use a separate clone when testing platform-dependent numerical changes. `make fetch` and `make reduce` are optional online and raw-data steps described in [the source inventory](SOURCES.md). The original raw data are obtained from their providers. No restricted material, personal credentials or complete archive light curves are needed for the offline replay.
