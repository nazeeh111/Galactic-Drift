# Reproduction guide

Use a separate clone for regeneration. The release holds exactly one locked analysis plus later sensitivity checks. The original public commits establish what was known before each reveal. Recomputing the experiment today cannot recreate analyst ignorance or turn any used season back into an independent observation.

## Offline checks

Use a Python 3.12 environment and the pinned numerical dependencies. No local paths, archive accounts, third-party source trees or hidden random keys are required.

```sh
git clone https://github.com/nazeeh111/Galactic-Drift.git
cd Galactic-Drift
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check PYTHON=.venv/bin/python
git status --short
```

The check verifies input hashes, the original masked estimates and the public random commitments. It builds challenge inputs under ignored `work/`, fits masked cases, then scores them. It also retimes actual integrated Kepler measurements. The blank, clock-only, field, intrinsic alias and amplification have numerical checks. A failure of interpolation as a physical clock test is an expected scientific result. `make quick` runs the fastest timing challenge alone. For a direct run without make, set `PYTHONPATH=src` for test discovery, limit BLAS to one thread, then run `python -m unittest discover -s tests -v` and `python src/replay.py`. Do not disable Python assertions.

```sh
make results PYTHON=.venv/bin/python
```

This regenerates numerical fits and conditional diagnostics from reduced data. Linear algebra and nonlinear optimizer details can vary slightly across BLAS implementations. The exact checksums describe the archived files. Compare numerical changes with the tests and use a new clone for the replay if you have regenerated files on another platform. Forced rewrites of the locked forecasts are unnecessary.

## Rebuild from public archive products

Sources and limitations are in [SOURCES.md](SOURCES.md). Store all caches under `work/`. If a provider has replaced a product, obtain the recorded version or document the difference before using a new version. A digest failure is intentional. Never pass off an updated archive version as the original.

1. Run `python src/catalog.py fetch` or `python src/catalog.py fetch --github`. The latter calls the GitHub CLI for the four pinned blobs. This rebuilds the match and the Kepler-34 pilot slice. The program checks the complete materialized match byte for byte.
2. Run `python src/auxiliary.py` and `python src/photometry.py --fetch`. The manifests supply the official product URLs. With an existing cache these steps verify it. The first step also checks the four HST target associations. If direct HTTP is unavailable, the public catalog sites can supply the named files to `work/photometry/` and the one-to-one Gaia file to `work/kepler_dr3_good.fits`.
3. Run `python src/windemuth.py --fetch`, `python src/kepler_screen.py --fetch`, `python src/go17505.py fetch` and `python src/hst_inventory.py --fetch`. The [HST inventory](data/followup/hst_ids.csv) can also be confirmed from the STScI gzip catalog saved to `work/paec.cat.gz`. For a manually obtained KEBC file use `kepler_screen.filter_export` on the complete CSV text from the URL in the module. The working slice contains the nine named fields after the declared cuts.
4. The combined `make fetch PYTHON=.venv/bin/python GITHUB=--github` runs steps 1–3. Then use `make reduce PYTHON=.venv/bin/python JOBS=2`. This is compute-intensive. It runs the primary, corrected and early reductions, including spot checks on the controls. Individual stellar checkpoints are keyed by input and code digests. Use `cmp work/train/matched.csv data/design/early.csv` to compare the regenerated early sample before any refit of the lock. The versioned conditional score uses the committed early null space and covariance root.
5. Use `python src/welsh_source.py --fetch` and `python src/companion.py --fetch` for direct source checks. The archives can also be saved to `work/welsh.tar.gz` and `work/triples.tar.gz`. Only a named source member is read. No external TeX is executed.

For the sample design in isolation, `src/design.py`, `src/balance.py`, `src/forecast.py` and `src/confounding.py --forecast` reconstruct the cuts and tests on the forecast. The last two need time coverage or the saved forecast. `src/systematics.py --metadata` checks the input time conventions and compares the pilot dates. The original `src/holdout.py freeze` command writes early predictions and is for an isolated reconstruction only. The public score command is `python src/holdout.py score`. All these scripts run from the repository root using the numerical environment above.

## Hubble reconstruction

The exposure tables and reduced optical templates are included. The original ZIP files and compiled libraries are excluded. Rebuilding celestial timing from scratch needs the public MAST table with all 518 rows, NASA Horizons and ERFA. The released corrections allow reuse without network access.

* In [MAST HST Search](https://mast.stsci.edu/search/ui/#/hst), enter program 17505. Export all science rows as CSV to `work/mast17505.csv`. Select the program rows and use Download, Choose Files. Restrict to calibrated readouts with the regular expression `if8l02..q_ima[.]fits$` for visit 02. Save as `work/hst/v02.zip`. Repeat with 01, 03 and 05. This also selects acquisition frames. Only G141 members in the inventory are read. There are 117, 61, 72 and 124 science scans respectively in visits 01, 02, 03 and 05. No login was required for these released data. Do not substitute the standard FLT products. The detector procedure requires the individual non-destructive reads.
* For the optional timing rebuild, compile the two ERFA functions at the pinned version. The command below uses macOS. On Linux substitute `-shared -fPIC` for `-dynamiclib`, use a .so file and pass its path to the script. The wrapper checks the library against ERFA test vectors. The spacecraft contribution uses an independent query for each visit. Each request covers the observation interval and brackets every used exposure. Raw Horizons text is stored locally. The reported interpolation test is a check of sampling, separate from the accuracy of the orbit and clock.

```sh
git clone --depth 1 --branch v2.0.1 https://github.com/liberfa/erfa.git work/erfa
git -C work/erfa rev-parse HEAD
cc -dynamiclib -O2 work/erfa/src/epv00.c work/erfa/src/dtdb.c -o work/libdrifttime.dylib
.venv/bin/python src/hst_sampling.py --erfa work/libdrifttime.dylib --train
.venv/bin/python src/hst_orbit.py --fetch
```

With the ZIP files, the following steps replay the reductions. The first also checks each FITS name, detector, dimensions, read order and units. Individual uncompressed member SHA-256 hashes are in the [photometry catalog](data/observations/hst_photometry.csv). The original analysis used [visit 02 for development](data/followup/REDUCTION.md). The rest of the timing analysis can be rerun using the derived photometry, without the external detector files. Only use `--train` when rebuilding the optical templates from the Kepler fluxes.

```sh
.venv/bin/python src/scan_flux.py all
.venv/bin/python src/scan_timing.py
.venv/bin/python src/scan_disk.py
.venv/bin/python src/hst_contrasts.py
```

## Build the manuscript

All required TeX source files and vector figures are bundled. The source does not require network access, BibTeX, shell escape or report generation at compile time. Use an installed LaTeX distribution and run `make paper PYTHON=.venv/bin/python`. The packager whitelists the inputs, creates a deterministic source archive, reads it back in a fresh isolated directory, compiles the unpacked copy, checks the log and copies the resulting PDF to `output/pdf/`. It chooses pdfLaTeX if available and otherwise uses Tectonic. The verified build uses Tectonic 0.17.0. Use `python src/bundle.py --engine tectonic --offline` with a populated TeX cache. Optional figure regeneration needs ReportLab 4.4.9 and can be done with `make figures` in that environment. Figure PDFs already ship inside the source bundle.

The manuscript is intentionally unbranded and contains no invented authorship. Authorship, affiliation, archive acknowledgments, final scientific approval and submission metadata remain with the investigators. No manuscript was submitted to an external journal or to arXiv.

## Survey-level calibration and the clock repair

The [first full survey test](simulations/SURVEY.md) used independent blinded perturbations at fixed event membership with Kepler and TESS archive profiles. The [local-coordinate test](simulations/LOCAL_CLOCK.md) uses its own assignment, re-extracts the unperturbed event times, and estimates weights from scatter about a line. These are supplemental analyses after the first scientific decision. Both test translation of a fixed window. They do not demonstrate that reassigning individual observations to other events, windows or cycles would be harmless.

For a compact replay use the committed masked window tables. The combined command also builds the second masked calculation from individual measured times, checks the accepted windows and compares the summary to the archived results. Each row contains a method A and B result and uncertainty. Baseline and unsigned case labels are grouped separately. The online replays reconstruct individual exposure-level fits from the pinned source files. A new result that differs from the stored ones does not replace them.

```sh
.venv/bin/python src/survey_replay.py
.venv/bin/python src/field_challenge.py verify
.venv/bin/python src/local_clock.py verify
.venv/bin/python src/reflection_audit.py
```

With all 28 public field light curves in `work/photometry/`, run the longer checks below. The original six-case survey remeasures every estimator each time. The local-coordinate replay can re-use a fit only when the centered coordinates within a single event have identical bytes and the flux and error vectors are unchanged. The last command independently recomputes those fits even for identical inputs.

```sh
.venv/bin/python src/field_challenge.py replay --jobs 2
.venv/bin/python src/local_clock.py replay --jobs 2 --no-cache
.venv/bin/python src/local_losses.py --verify
.venv/bin/python src/global_reflection.py --rebuild
```

`src/clock_diagnostic.py` reads the original anonymous per-event measurements from an ignored working directory. To regenerate the event diagnostics from a full replay use `PYTHONPATH=src python -c "from clock_diagnostic import audit,WORK; audit(WORK/'survey_replay')"`. The restricted set of affected windows in `data/exploratory/` can then be regenerated by running `python src/reflection_audit.py --acquire`. These are deliberately selected failures, so no occurrence rate should be estimated from that subset.

## File conventions for the new HST data

* The exposure keys in `hst_photometry.csv` and `hst_differences.csv` are the nine-character Hubble dataset names. The former holds one entry per G141 exposure, the latter one entry per accepted read interval. The integration lengths are in seconds. Pixel positions are zero based. Rates are background-subtracted electrons per second summed over the specified aperture, without a wavelength-dependent flux calibration.
* The time column in the detector photometry is BJD TDB minus 2451545. The laboratory test of interpolation accuracy in the orbit code does not establish absolute time accuracy. The full-midpoint shift is the rate-weighted mean using subinterval centers compared with the scheduled full-exposure midpoint. In the sensitivity fit we account for the omitted short first interval.
* In `hst_midpoints.csv` and `hst_disks.csv`, changes in seconds are relative to the same method A Kepler reference. A and B label the optical shape and independent even basis in this context. B in the Kepler and TESS catalog instead uses wing reflection. An `ok` flag simply means that none of the implemented numerical diagnostics failed. The local derivative errors assume that model and scatter. Competing minima, flexible baseline terms and discrepancies between shapes dominate interpretation.
* `src/scan_recenter.py extract`, `combine` and `summary` assess an alternative trace location after reviewing the development results. The alternative data remain under `data/exploratory/`. Only `summary` is needed to recompute the table from the saved data. The primary reduction is unchanged.

## Reproducible reference checks

The Windemuth and KEBC selection tests save canonical digest files for scientific validation across query dates. The Kelvin and magnitude metadata in the four-target sample are used only for identification. The third-party catalog corrected time convention is an assumption. A changed file served from the same URL should not be used in an exact replay.

Use `python src/stellar_audit.py` with the Gaia and two external catalogs for the external flags, or pass `--offline` to reproduce the exclusion comparisons from those flags. The audit names any overlap with a confirmed planet host in the input table. It does not independently certify the other sources. The [prospective pair search](src/targeting.py) holds the old field data fixed and tests recruitment for new schedules. A row with `veto_KOI12=1` is a catalog coincidence rejected by external identification.
