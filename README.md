# Galactic Drift

Can eclipse clocks distinguish a distance-dependent line-of-sight acceleration from a timing error shared across the sky?

This first reproducible calculation uses Kepler-34 coverage, a detached Kepler–TESS catalog match and Gaia parallaxes. It is a sensitivity experiment. No injected value is an astronomical measurement.

Run with Python 3.12 from the repository root.

```sh
python -m pip install -r requirements.txt
python src/design.py
python src/pilot.py
PYTHONPATH=src python -m unittest discover -s tests
```

`python src/catalog.py fetch` checks the pinned public Git blobs and reconstructs the catalog match under a networked environment. Follow with `python src/pilot.py --extract` to reconstruct the real sampling windows. Derived coverage and summary metadata are included for offline use. Raw files stay in ignored `work/`. See [sources](SOURCES.md).

The clock test assigns an illustrative 3.8 s step to two simultaneous series, one synthetic reference and one using the projected field at KIC 8572936. The control and drift runs share the same coverage. The paper's historical clock comparison is not a correction for current TESS data. All estimates use positive acceleration away from the Solar System barycenter and A0 = 10^-10 m/s².
## Forecast and blind

The sample, nuisance columns, eligibility rules, predicted timing contrasts and failure criteria are in [the analysis plan](PROTOCOL.md). The holdout boundary is BTJD 2000. The raw coefficients of the early fit use a minimum-norm convention. Only calibrated contrasts in data/design/projected_predictions.csv and the conditional test are meaningful. The random assignment is committed by digest in data/design/blind.sha256. The forecasts and the 4144236 development-target measurements are separate from any later outcome.
