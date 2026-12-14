PYTHON ?= python3
GITHUB ?=
ERFA ?= work/libdrifttime.dylib
export VECLIB_MAXIMUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export PYTHONPATH = src
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: check test replay quick results fetch reduce paper figures
check: test replay
test:
	"$(PYTHON)" -m unittest discover -v -s tests
quick:
	"$(PYTHON)" -u src/replay.py --quick
replay:
	"$(PYTHON)" -u src/replay.py

# These targets regenerate derived products in this checkout.
results:
	"$(PYTHON)" src/pilot.py
	"$(PYTHON)" src/precision.py
	"$(PYTHON)" src/holdout.py score
	"$(PYTHON)" src/inference.py
	"$(PYTHON)" src/confounding.py
	"$(PYTHON)" src/systematics.py
	"$(PYTHON)" src/modes.py
	"$(PYTHON)" src/explore.py --offline
	"$(PYTHON)" src/published.py
	"$(PYTHON)" src/stress.py
	"$(PYTHON)" src/errors.py
	"$(PYTHON)" src/schedule.py
	"$(PYTHON)" src/realization.py
	"$(PYTHON)" src/visit_risk.py
	"$(PYTHON)" src/calibration_span.py
	"$(PYTHON)" src/coobserve.py
	"$(PYTHON)" src/budget.py
	"$(PYTHON)" src/cycles.py
	"$(PYTHON)" src/companion.py
	"$(PYTHON)" src/go17505.py summarize
	"$(PYTHON)" src/go_effect.py
	"$(PYTHON)" src/hst_sampling.py
	"$(PYTHON)" src/population.py
	"$(PYTHON)" src/forecast_figures.py
	"$(PYTHON)" src/figure3.py
	"$(PYTHON)" src/clock_comparison.py
	"$(PYTHON)" src/planets.py
	"$(PYTHON)" src/stellar_audit.py --offline
	"$(PYTHON)" src/clock_diagnostic.py --summary
	"$(PYTHON)" src/reflection_audit.py
	"$(PYTHON)" src/global_reflection.py
	"$(PYTHON)" src/repaired_check.py
	"$(PYTHON)" src/scan_timing.py
	"$(PYTHON)" src/scan_disk.py
	"$(PYTHON)" src/hst_contrasts.py
	"$(PYTHON)" src/scan_recenter.py summary
	"$(PYTHON)" src/ffi_timing.py
	"$(PYTHON)" src/ffi_interpret.py
	"$(PYTHON)" src/ffi_consistency.py
	"$(PYTHON)" src/astrometric_check.py
	"$(PYTHON)" src/forward_audit.py
	"$(PYTHON)" src/reflection_response.py
	"$(PYTHON)" src/moment.py
	"$(PYTHON)" src/past_pairs.py
	"$(PYTHON)" src/correlated.py
	"$(PYTHON)" src/correlated.py --pairs
	"$(PYTHON)" src/temporal_calendar.py
	"$(PYTHON)" src/gaia_full.py
	"$(PYTHON)" src/dr3_validation.py score
	"$(PYTHON)" src/pair_noise.py score
	"$(PYTHON)" src/pair_follow.py score
	"$(PYTHON)" src/pair_diagnostics.py
	"$(PYTHON)" src/pair_orbit_fit.py
	"$(PYTHON)" src/rematch_audit.py

fetch:
	"$(PYTHON)" src/catalog.py fetch $(GITHUB)
	"$(PYTHON)" src/auxiliary.py
	"$(PYTHON)" src/photometry.py --fetch
	"$(PYTHON)" src/windemuth.py --fetch
	"$(PYTHON)" src/kepler_screen.py --fetch
	"$(PYTHON)" src/go17505.py fetch
	"$(PYTHON)" src/hst_inventory.py --fetch

JOBS ?= 2
reduce:
	"$(PYTHON)" src/pilot.py --extract
	"$(PYTHON)" src/forecast.py
	"$(PYTHON)" src/hst.py
	"$(PYTHON)" src/control.py --reveal
	"$(PYTHON)" src/reduce.py train --jobs $(JOBS)
	"$(PYTHON)" src/reduce.py full --jobs $(JOBS)
	"$(PYTHON)" src/validation.py
	"$(PYTHON)" src/flux.py export
	"$(PYTHON)" src/reduce.py corr --jobs $(JOBS)
	"$(PYTHON)" src/explore.py --corr
	"$(PYTHON)" src/explore.py
	"$(PYTHON)" src/go17505.py measure
	"$(PYTHON)" src/go17505.py summarize
	"$(PYTHON)" src/go_effect.py --identify
	"$(PYTHON)" src/hst_sampling.py --train
	"$(PYTHON)" src/targeting.py

figures:
	"$(PYTHON)" src/figures.py
	"$(PYTHON)" src/fig_hst.py
	"$(PYTHON)" src/fig_ffi.py
	"$(PYTHON)" src/fig_pair.py
paper:
	"$(PYTHON)" src/bundle.py


# Supply the 28 digest-checked public survey products in work/photometry.
.PHONY: raw-check
raw-check:
	"$(PYTHON)" -u src/local_clock.py replay --jobs $(JOBS) --no-cache
	"$(PYTHON)" src/local_losses.py --verify
	"$(PYTHON)" -u src/forward.py replay --jobs $(JOBS)
	"$(PYTHON)" -u src/shape_test.py replay --jobs $(JOBS)

.PHONY: pair-raw rematch-raw
pair-raw:
	"$(PYTHON)" -u src/rebuild_pair.py
rematch-raw:
	"$(PYTHON)" -u src/rematch_blind.py replay --jobs $(JOBS)

.PHONY: history
history:
	"$(PYTHON)" src/history.py
