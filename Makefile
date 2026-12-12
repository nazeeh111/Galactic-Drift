PYTHON ?= python3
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
	"$(PYTHON)" src/budget.py

fetch:
	"$(PYTHON)" src/catalog.py fetch
	"$(PYTHON)" src/auxiliary.py
	"$(PYTHON)" src/photometry.py --fetch
	"$(PYTHON)" src/windemuth.py --fetch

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

figures:
	"$(PYTHON)" src/figures.py
paper:
	"$(PYTHON)" src/bundle.py
