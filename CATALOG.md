# Measurement and simulation guide

The [locked study](PROTOCOL.md) has 14 catalog candidates. The later image and timing experiments have their own samples and acceptance criteria. Do not pool the tables as independent measurements. KIC, TIC, Gaia and detector identifiers should be read as strings. The same sky object may occur in more than one product.

## From a target to a measured time

1. Look up KIC, TIC, Gaia DR3 source ID, equatorial and Galactic coordinates in [geometry](data/design/geometry.csv). Use [the selection table](data/design/selection.csv) for the original 72-way match. [Pairing](data/design/pairs.csv) uses the original selection distances. The default field model uses DR3, under which the first pair is on the same side of the bin boundary. [Rematching](results/dr3_rematch.csv) is a separate exercise.
2. Find the raw product names, provider URLs and hashes in [products](data/design/products.csv) and the shared TESS calendar in [tess_windows](data/design/tess_windows.csv). A 27-day window may straddle a sector boundary. It is not a mission sector identifier.
3. In [times](data/observations/times.csv), join on KIC, eclipse kind, cycle and window. There are two estimates of each of 8,497 accepted events. P and S follow the Kepler reference epoch, even when the apparent depth order changes in another bandpass. [Rejects](data/observations/rejects.csv) records failed extracted events. An empty gap provides no event for a timing fit.
4. The primary regression uses only the [matched calibration windows](data/observations/matched.csv). Each row is an arithmetic mean of individual dates of one kind for one binary. The two members of a pair have measurements of that kind in the same window. It does not require identical midpoints. The full set of [window means](data/observations/windows.csv) is available separately.
5. The conditional [holdout result](results/holdout.json) and [innovations](results/innovation.csv) compare later measurements to the locked model after eliminating uncalibrated modes. Individual unprojected residuals depend on a gauge. Use the fitted contrasts.

### Main columns and units

| Field | Convention |
| --- | --- |
| `bkjd` | Calculated event date in BJD TDB minus 2454833 under the adopted archive convention |
| `bjd_a`, `bjd_b` | Two observed dates in full BJD TDB |
| `a_s`, `b_s` | Observed minus calculated in seconds, positive for a later arrival |
| `sa_s`, `sb_s` | Conditional single-method standard errors in seconds. The methods share data |
| `width_d`, `exposure_s` | Nominal extraction width in days and adopted rectangular integration interval in seconds |
| `depth`, `noise` | Fractional flux estimates |
| `second` | Mean squared elapsed time in Julian decades relative to BKJD 700 |
| `n` | Number of exposures in an individual event, or number of events in a window |
| `gal`, `shk` | Model source-minus-Solar acceleration and positive transverse acceleration in units of 10⁻¹⁰ m s⁻² |
| `d16`, `d50`, `d84` | Quantiles of the adopted distance distribution, in kpc |
| `mu_ra`, `mu_dec` | Proper motions in mas per year, including the cosine factor for right ascension |

[Single-system estimates](results/single.csv) use the acceleration unit above. In [joint estimates](results/fits.csv), unit scale means the specified field. In [the direct distance regression](results/distance_slopes.csv) the coefficient is acceleration units per kpc. [Summary](results/summary.json) distinguishes formal, residual-rescaled and pair-deletion uncertainty. None gives a calibrated confidence limit.

## Correlations and prediction

* [Season scores](results/temporal_covariance.csv) use the original test seasons again, with Gaussian covariance amplitudes estimated from the early means. The models were chosen after disclosure. `white_factor` multiplies the quoted standard errors, `curvature_s` is an intrinsic dispersion in seconds of delay after a decade, and `common_s` and `opposite_s` set the common and opposite timing scatter in seconds. Zero denotes an excluded term. An amplitude of 0.0001 s is at the lower search boundary.
* [Pair tests](results/pair_predictions.csv) omit all TESS observations of one pair at a time. The `free` specification adds arbitrary source quadratics. This eliminates any field estimate. [Correlated pair tests](results/temporal_pairs.csv) also omit that pair’s TESS data in variance fitting. A rank of zero gives no test. These folds share targets. Nominal tail probabilities condition on the resulting errors and can underflow to zero.
* [Schedule sensitivity](results/temporal_schedule.csv) and [the full search](results/temporal_schedule_search.csv) propagate each stated covariance to future visits with one second of new, independent measurement noise. Clock and sky parameters are shared within each campaign. The same [nonoverlapping slots](results/nonoverlap.csv) are used at equal total hours.
* [Timing risk](results/visit_risk.csv) records offsets relative to the nominal date in seconds for 280 candidate visits. A positive shift means a later event. Read `selected` or `uniform` to select the 112 scheduled rows. [Lost targets](results/visit_losses.csv) quantifies formal errors after losing a star or pair, retaining all archival measurements. These files contain scenarios only.

## Additional observed times

| Product | Scope and interpretation |
| --- | --- |
| [Pilot](data/observations/kepler34.csv) and [controls](data/observations/controls.csv) | Kepler-34 and KIC 6131659. Published-date comparisons can share the original observations |
| [Proposal example](data/observations/proposal_target.csv) | Kepler primaries of KIC 4144236. The HST experiment for that specific target is a forecast |
| [Other reductions](data/exploratory/) | Timing and aperture sensitivity tests after the original reveal. The local timing experiment has its own [losses](data/exploratory/local_losses.csv) |
| [Missing-light dates](data/exploratory/moment_dates.csv) | Third estimator C on the real observations. `c_s` and `sc_s` are the residual and formal uncertainty in seconds, `area_s` is the time integral of the tapered flux deficit and `bjd_c` is a full barycentric date. [Exclusions](data/exploratory/moment_losses.csv) count losses after the local timing cuts |
| [GO-17505 Kepler](data/observations/go17505_kepler.csv) | Historical primaries and secondaries of the four targets actually observed by HST |
| [HST scans](data/observations/hst_photometry.csv) and [read differences](data/observations/hst_differences.csv) | Measured detector rates in electrons per second and integrated counts in electrons. HST detector table dates use BJD TDB minus 2451545 |
| [HST times](results/hst_midpoints.csv) and [disk fits](results/hst_disks.csv) | One HST primary per target with alternative fits. A denotes an optical shape, B a free even infrared shape here. Inspect the flags and orbit-deletion scales |
| [TESS image products](data/followup/ffi_products.csv) and [windows](data/observations/ffi_samples.csv) | Brightness and sky rates from TESS cutouts. Delivered and recomputed `btjd` use BJD minus 2457000. The latter incorporates the target-specific barycentric correction |
| [TESS image timings](data/observations/ffi_times.csv) | 94 event opportunities. Check `a_flag` and `b_flag` before using a date. A fits the optical profile and B exhaustively minimizes the reflection loss. Both reference the fixed Kepler A prediction |
| [Inter-mission residuals](results/intermission.csv) | Combines both new timing uncertainties and the shared historical ephemeris covariance. An absolute-clock model is an assumption. A per-visit HST clock offset consumes the contrast |

## Simulations and designs

All injections and their recovery are under [simulations](simulations/). The masked window products include a reference case to define the responses, with separate unperturbed measurements under `data/`. Synthetic differences never enter the observation catalog. [Figures measured from the proposal](data/verification/) contain binned numerical readouts. They confer no access to posterior samples. [HST observing times and forecasts](data/followup/) and [nominal future schedules](results/nonoverlap.csv) do not constitute observations at the predicted dates.

The [physical challenge](simulations/FORWARD.md) changes integrated flux and reported time separately. [Response by method](simulations/forward_recovery.csv) and [per-event transfer](simulations/physical_event_response.csv) retain the failed reflection test. [Interpolation intervals](simulations/reflection_groups.csv) diagnose where it failed. The signs and amplitudes in a paired test are not estimates of the Galactic signal in the data.

The [second shape challenge](simulations/SHAPE.md) includes a third estimator and physical shifts of the orbital origin. [Masked estimates](simulations/shape_estimates.csv) and [scores](simulations/shape_recovery.csv) use the same 722 matched means for each method. `affine` is the fitted line within the unit field injection. `residual` is what remains after removing that line, and `offsets` is a larger independent line per star. The test of a clock alone is distinct.

[External timing offsets](data/verification/von_essen.csv) are rounded published measurements in seconds, with dates of the local night. [Clock-rate cases](simulations/tess_rate_alias.csv) are injections in seconds per day. `identity_residual_s` measures numerical error in the expected rescaling of the same measured residuals.

## Additional DR3 sample

[Pair geometry](data/validation/pair_geometry.csv) identifies KIC 10091257 and KIC 10686876. Recomputed pair numbers differ from the original order. Use KIC, eclipse kind, integer cycle and window as the event key. Times and uncertainties ending in `_s` are seconds. The `bjd_a`, `bjd_b` and `bjd_g` columns are absolute barycentric dates assuming TDB. Compute them as 2454833 plus `bkjd` plus the fitted shift divided by 86400. A is the integrated template, B local reflection and G exhaustive reflection. Missing G values have a diagnostic flag.

| Stage | Files and interpretation |
| --- | --- |
| Training | [Kepler measured times](data/validation/kepler_times.csv) and [exclusions](data/validation/kepler_exclusions.csv). The three conditioning tables include means of the historical controls. |
| Prediction | [Potential events](data/validation/forecast_events.csv), [expected window means](data/validation/expected.csv), [projected forecast](data/validation/predictions_a.csv) and [noise predictions](data/validation/noise_predictions.csv). Zero time entries in the expected table are placeholders. The saved projection, covariance, coefficients, noise root and null directions use those row and column orders. |
| TESS | [Measured times](data/validation/tess_times.csv), [exclusions](data/validation/tess_exclusions.csv) and [event counts](results/pair_support.csv). The prescribed comparison has no late pairs. Blank estimates in [the decision table](results/new_pair_holdout.csv) are unavailable. |
| Exploratory recovery | [Far times](data/exploratory/pair_recentered.csv) and [exclusions](data/exploratory/pair_rejections.csv) with a shifted search center. The timings already include `recenter_s`. [Joint and matched fits](results/pair_recentered.csv) combine them with the near timings and earlier data. |
| Separate QLP blocks | [Predictions](data/validation/additional_predictions.csv), [dates](data/exploratory/additional_times.csv), [losses](data/exploratory/additional_losses.csv) and [chronology](results/additional_by_window.csv). Only two of eight losses are forecast dates. Fields labeled `mae_s` are median absolute errors. The earlier-only refits are retrospective. |
| Orbit comparison | [Timing residuals](results/pair_orbit.csv) use rounded v1 elements. [Field sensitivities](results/orbit_sensitivity.csv) use zero, positive and reversed subtraction of the geometric delay. |
| Simulations | [Masked means](simulations/rematch_masked.csv), [predictions](simulations/rematch_estimates.csv), [scores](simulations/rematch_scores.csv), [change decomposition](simulations/rematch_transfer.csv) and [contributions by source](simulations/rematch_sources.csv). Individual contributions depend on the reference epoch and shared clock realization. Sum them before interpreting a field response. |
