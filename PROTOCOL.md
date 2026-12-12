# Analysis plan and scope of the lock

This is a retrospective sensitivity study. The test is whether the geometry of a
specified relative Galactic field has any observable component after timing
calibration. The decision unit is a binary. A primary and a secondary eclipse
do not constitute independent evidence for a Galactic cause.

## What was known during design

The public Kepler and TESS catalog ephemerides, morphology, stellar coordinates
and Gaia cross-matches were open. Dates and gaps may be used for forecasting.
Kepler-34 before BKJD 1100 and KIC 6131659 in Kepler and early TESS are
development and positive-control data. They are outside the field sample.
The second method has been exercised on the development targets.
Published summary ephemerides and the two reductions of one light curve do
not count as independent follow-up. There was no external preregistration.

## What is reserved

* The matched targets' later TESS fluxes at BTJD >= 2000 are reserved until
  a commit records this plan, source product digests, pairs, time windows,
  nominal information, analysis code and a challenge commitment. Only the dates,
  data structure and availability are used for the forecast. The matched
  targets' Kepler data and earlier TESS may be used to develop the fit.
* Reserve Kepler-34 at BKJD >= 1100 for a temporal check. Its early duration
  and phase choices are fixed in the control script. Calendar coverage can
  be inspected throughout. The public full-catalog ephemeris has seen
  Kepler seasons, so this is not a fresh external validation.
* The blind uses a random secret commitment. Fit masked cases and commit the
  predictions before releasing their assignment. This is procedural
  analyst masking within a single project, not a third-party blind.

## Sample and estimands

Match in position to 2 arcsec and relative period to 0.002, requiring
0 <= Kepler morphology < 0.5 and unique identifiers after period filtering.
Use the published Gaia DR2 by KIC, S/N at least 10, RUWE below 1.4, two
positive polyfit widths and depths in the TESS export, and separation
strictly between 0.49 and 0.51. Separation is a screen for projected
eccentricity. It does not prove a circular or synchronized orbit.

Use a geometric posterior with p(d) proportional to d² exp(-d/L), L = 1.35
kpc, the supplied parallax and 0.020 mas added in quadrature. Retain bin
probability at least 0.95 on one side of 0.75 kpc. Maximize disjoint pair
count, then minimize separation in degrees plus 0.5 times absolute log period
ratio and 0.25 times the absolute Kepler magnitude difference. Require angle
at most 3.5 degrees, identical TESS catalog sector lists and nonoverlapping
central 95% distance intervals. Fix the seven pair identities in
data/design/pairs.csv. Pair 1 straddles the adopted cut only in DR2.
Estimate on continuous DR3 distances, with the same likelihood model.
Propagate positions from 2016 to 2000 for the TIC match and require
agreement to 0.5 arcsec. Report DR2, alternative length scales, +/-30
microarcsecond offsets and every pair omission. No target substitutions.

Use a benchmark flat circular speed of 232 km/s at 8.2 kpc plus a vertical
harmonic frequency of 74 km/s/kpc, with coefficient one as the design
alternative. These are scenario choices, not estimates of those parameters.
Primary statistic is the fitted dimensionless multiplier on its signed
source-minus-Solar-System line-of-sight projection. Secondary statistics
include a constant slope in distance, the individual quadratic fits,
primary-only, secondary-only, reflection timing and matched differences.

## Timing and loss of information

Follow the Kepler primary label even if the deeper bandpass changes. Fold
the TESS pair separation as appropriate for the catalog half-cycle swap.
Compute epochs in BKJD, assume corrected BJD_TDB for both archives with
mission-specific additive origins and test cycle alternatives. Disallow
alias repair using late residuals. Use the Kepler template subset before
BKJD 700, a centered exposure average and independent reflection timing.
Reject missing wings, invalid fits or edge solutions using the implemented
rules. Use one common TESS provider and cadence per matched time block,
favoring shortest cadence, then SPOC, TESS-SPOC and QLP. Exclude TASOC
after signed fluxes and negative error values in the development file.
Use only common windows and eclipse types. Record counts and all rejection
reasons. Missing or unusable coverage is an outcome.

Aggregate unweighted inside each window. Propagate the mean first and second
powers of time. Adopt the larger of the mean squared formal error and
sample variance divided by event count, plus a one second window term in
quadrature. Sensitivity is evaluated before measurements with an integrated
slope approximation, Kepler 400 ppm, TESS 1800 ppm at two minutes with
inverse square root exposure scaling, and the same window term.

Subtract transverse acceleration using proper motions and distances. Project
epoch and slope separately per binary and eclipse kind, an offset per
shared calendar window, instrument linear trends, and three components
of an angular dipole per window. Compare reduced designs, higher sky
order and personal instrument ties. The model is conditional on the selected
binaries' remaining intrinsic accelerations having no mean component
parallel to the residualized field. Allowing arbitrary intrinsic drifts
must produce a rank failure. Jitter estimates, a residual rescaling and a
seven-pair jackknife are diagnostics, not guaranteed-coverage uncertainty
intervals. Enumerate the 128 within-pair distance permutations. Do not
interpret these dependent permutations as 128 independent realizations.

## Decision and follow-up

No detection claim without independent clocks or observations, credible
control of intrinsic evolution, both timing methods and eclipse kinds in
agreement, stability to pair removal and calibration, and a field estimate
at least five empirical standard errors from zero. Any failure suffices to
withhold a detection. Neither recovering a known additive difference nor
a small formal standard error demonstrates calibration.

Optimize a fixed-cost set of observing campaigns over 2027–2036 against
uniform timing with the same targets, exposure budget and nuisance treatment.
Report the most informative single added campaign under the specified
model. The calendar is conditional on visibility, phase connectivity and
available instruments. Additional timing alone never resolves free intrinsic
quadratic terms. Report what independent measurements could do so.

## Decisions before the late data

Independent review found a period imbalance. Every far star in the original
matching has a longer period. Add the projected log-period and solar-star
unsynchronized tidal-decay columns separately and jointly, with and without
a common quadratic. Report retained information and distance-label swaps
as diagnostics. Do not treat the latter as an exchangeable randomization
test. Fit an antisymmetric eclipse template together with the main field
and unmodified nuisance matrix. Check its response to clock and sky terms
at the observed unequal weights.

The time-domain holdout score uses the conditional early fit at zero field
and its response to changing the field. Save the fitted coefficients,
covariance square root, null space and expected late calendar. Applying
the saved mapping at actual accepted times is permitted. Late observations
can drop out through the predeclared coverage and estimator rules. Late
calibration may vary only within the image of the early null space.
Reject the white error model for nominal held-out chi-square p below 0.01.
A loss of rank disqualifies the score. The joint information must equal
early plus conditional late information to relative tolerance 0.00002.
This is a prospective score on later flux conditioned on an archive-selected
cohort, with nuisance freedom and covariance estimated from observed scatter.

For calibration, generate 64 groups of 32 new noise realizations on the
actual accepted windows. Keep selection fixed, vary fitted variances using
the Gaussian sample-variance law in each group, and evaluate absolute
estimates at zero, unit and five nominal standard errors. Compare nominal
95 percent coverage, three- and five-sigma false positives and the 95th
percentile of absolute error. Treat coverage below 90 percent or five-sigma
false alarms above one percent in any plausible stress arm as additional
grounds to reject a detection. The simulated populations in src/stress.py
are illustrative. These thresholds do not validate a physical detection.
No independence of all 2048 trials is assumed for Monte Carlo errors.

Mask differential timing additions in eight cases and shift integrated
fluxes in five separate cases on two control binaries. Include a zero
addition, an artificial 3.8-second step, a signed unit Galactic field with
the same step, a 10000-fold field, and asymmetric shape changes. The
flux input is locally detrended integrated photometry. PCHIP interpolation
shifts it at the original cadence. Compare both estimators with an
ephemeris and the clock step refitted. The label-matched differences share
the original noise. They test signal transfer only. A known injected shift
does not supply an independent validation datum.

A calendar experiment uses a network with a fixed allowance of 2.7 adopted
durations per event, one primary and one secondary for each target per
campaign. Use the closest nominal events to 15 July TDB each year. Test
2027 through 2036 singly and all 210 four-year subsets. Compare to 2027,
2030, 2033 and 2036. Primary planning assumption is one second per event,
a new instrument slope and annual common offsets plus Cartesian dipoles.
The calendar is a design comparison, not a visibility or scheduling guarantee.
