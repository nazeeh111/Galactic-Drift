# Independent shape and ephemeris experiment

The first physical shift used an overlap profile calibrated to method A. The missing-light moment C was proposed after those assignments were public. This is a new masked transfer test on the same stars, after all observational seasons have been examined. It is independent of the first case assignment. It cannot count as independent evidence of a Galactic effect. The measurements, controls and original rejection decision stay frozen.

## Analysis fixed before scoring

Use the 8,392 events with local A and B and a valid unperturbed moment C. C measures the first moment of missing light relative to a fitted outer baseline. No estimator can contribute a time to the new sample unless all three succeed for every case. Record exclusions with their first failed anonymous tag. Average dates, errors and the first two powers of time over identical events, use the same matched windows, fit a separate epoch and period for each binary and minimum, subtract transverse acceleration, and jointly remove window offsets, instrument slopes and window dipoles. Fit all three methods separately. Compare each to its own unperturbed fit at fixed weights and with newly estimated errors.

For the injection only, fit an even profile with a flat core and cosine shoulders to phase-bin medians of linearly detrended Kepler data from BKJD 700 onward. Use the selected exposures and predicted orbital phase. The calibration uses neither a learned timing template nor an individual measured date. Integrate analytically over each rectangular exposure. Independently fit a center and depth to each event with that profile and a line. Keep observed flux residuals exactly at the sample positions. For a physical delay, add the difference between delayed and undelayed mean fluxes. A clock error only changes reported times.

## Masked conditions

Commit a SHA-256 digest of a random key before generating the assignment. Withhold both the common sign and the assignment until the anonymous estimates have been published. The clock contains a random 2–5 second TESS offset, a rate between −0.002 and +0.002 seconds per day, and offsets and each dipole coefficient between −1 and +1 seconds per calendar window.

* Use a blank and a pure clock control.
* Apply the clock and a signed unit Galactic field at the event dates.
* Repeat with the affine part of the true delay removed. Fit an unweighted intercept and slope to all supported dates of each star. This has the same projected truth as the preceding test.
* Apply the clock and only the fitted affine part. Its projected truth is zero.
* Apply the clock and independent uniform stellar offsets and slopes bounded by two seconds and two seconds per decade. This is a larger physical displacement with zero projected truth. It does not reassign cycles.
* Repeat the unit field with the same sign and clock, stretching only the TESS injection widths by five percent before differencing the two integrated profiles. This is a sensitivity test for color dependence. It does not assert such a measured difference.

Require each unit response to lie within 0.10 of its signed truth and each zero response within 0.02 of zero in field units. Record individual verdicts, including failures. Do not subtract any clock leakage. Agreement between paired responses has much higher precision than the observations because the same noise appears twice. Counts and verdicts apply only to this fixed sample and these specified perturbations.
