# Reproduction guide

Use a separate clone for regeneration. The release holds the original locked analysis, separate predictions for additional observations and later sensitivity checks. Git records the order of the artifacts. It cannot prove when someone accessed a public archive. Recomputing the experiment today cannot recreate analyst ignorance or turn any used season back into an independent observation.

## Offline checks

### Check the publication record before regeneration

Use a full clone. From its root, run `python3 -S src/history.py`. You
should see 11 observation sequences and 8 masked sequences covering
133 scored rows. The command compares working file bytes with the
recorded Git tree using [ls-tree](https://git-scm.com/docs/git-ls-tree)
and [hash-object](https://git-scm.com/docs/git-hash-object) without filters.
It then checks first-parent order, commitments and the exact transition
from each masked table to the [scored rows](HISTORY.md#masked-additions).
For instance, the revised DR3 table must preserve each of 5 tags for
both methods and both sample definitions, giving 20 rows. Dropping the
same row from both tables fails the check.

This is read-only. If a file differs, preserve the edited checkout and
run the check in a separate full clone with original line endings.
The check cannot establish who saw the labels or when they saw them.
The numerical replay below verifies the shared table structure and
recomputes challenge responses without needing Git history.

### Refit the released challenges

Use a Python 3.12 environment and the pinned numerical dependencies. No local paths, archive accounts, third-party source trees or hidden random keys are required.

```sh
git clone https://github.com/nazeeh111/Galactic-Drift.git
cd Galactic-Drift
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check PYTHON=.venv/bin/python
git status --short
```

In a full clone `make history PYTHON=.venv/bin/python` also checks the [evidence sequence](HISTORY.md) against ancestry. The ordinary replay needs no Git history. The check verifies input hashes, the original masked estimates and the public random commitments. It builds challenge inputs under ignored `work/`, fits masked cases, then scores them. It also retimes actual integrated Kepler measurements. The blank, clock-only, field, intrinsic alias and amplification have numerical checks. A failure of interpolation as a physical clock test is an expected scientific result. `make quick` runs the fastest timing challenge alone. For a direct run without make, set `PYTHONPATH=src` for test discovery, limit BLAS to one thread, then run `python -m unittest discover -s tests -v` and `python src/replay.py`. Do not disable Python assertions.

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

The [source archive](output/galactic-drift-source.tar.gz) includes all required TeX files and vector figures. Its entry point is `main.tex`. The [PDF](output/pdf/galactic-drift.pdf) is the result of compiling the unpacked archive. The source does not require network access, BibTeX, shell escape or report generation at compile time. Use an installed LaTeX distribution and run `make paper PYTHON=.venv/bin/python`. The packager whitelists the inputs, creates a deterministic source archive, reads it back in a fresh isolated directory, compiles the unpacked copy, checks the log and copies the resulting PDF to `output/pdf/`. It chooses pdfLaTeX if available and otherwise uses Tectonic. The verified build uses Tectonic 0.17.0. Use `python src/bundle.py --engine tectonic --offline` with a populated TeX cache. This passes `--only-cached`. We observed that default bundle discovery could still contact the package relay in a restricted environment. To avoid discovery, use `python src/bundle.py --resource-bundle /path/to/local/tex-resources` with an existing Tectonic resource bundle or directory. This selects the local resource path and forces cached-only operation. The path points to a TeX installation resource, separate from the paper source archive. We verified the local-directory route with the version 33 resources and the associated format cache. A TeX distribution is not redistributed with the paper. Optional figure regeneration needs ReportLab 4.4.9 and can be done with `make figures` in that environment. Figure PDFs already ship inside the source bundle.

`python src/pdf_audit.py` checks the PDF text, font embedding and external link schemes with pypdf 6.21.4. The optional PDF dependencies are in [requirements-paper.txt](requirements-paper.txt). The delivered proof has 36 pages, 21 embedded font faces and 29 numbered references. The bundle check compares each member byte-for-byte with the source tree and validates the citation, figure and input references. The 29-member source archive has deterministic order, timestamps and mode bits. The build script uses UTC and defaults to the first public manuscript commit's timestamp, 1797107096, for `SOURCE_DATE_EPOCH`. Different engines, caches or a supplied epoch may change the PDF bytes. The checked Tectonic toolchain produces identical files on repeated builds.

To inspect a new rendering, use `pdftoppm -scale-to 1080 -png output/pdf/galactic-drift.pdf work/proof/page` after creating `work/proof/`. We inspected all 36 rendered pages, including the revised astrometry, two added pages and figure 7. The final edit changed only pages 28 and 30 by pixel comparison with the preceding proof. We checked both again. The archived PDF has SHA-256 `a43eea6f02cba1c5ea5554b98d3aed11b8332f0e0595ddb1024f370680fb51c0`.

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

## Physical delays and reported times

The [timing protocol](simulations/FORWARD.md) separates a clock translation of reported dates from an eclipse moving through fixed exposure boundaries. The reduced replay works offline from the saved window measurements. The longer replay needs the 28 catalog products for the 14 matched stars under `work/photometry/`. Run the last three commands after acquiring those inputs. The raw check remeasures the repaired clock experiment, the uniform-disk experiment and the independent shape test. For the latter only, use `python src/shape_test.py replay --jobs 2`. It requires the 28 original survey products and checks the clock, affine and physical verdicts from individual exposures. The optional audits recompute the transfer for each event and the analytic response of the reflection fit.

```sh
.venv/bin/python src/forward.py verify
.venv/bin/python src/shape_test.py verify
make raw-check PYTHON=.venv/bin/python JOBS=2
.venv/bin/python src/forward_audit.py --replay --exhaustive --jobs 2
.venv/bin/python src/reflection_response.py --extract
```

The [field error decomposition](simulations/physical_leakage.csv) uses the fitted weights. A large variation in B can arise with an unchanged reflection minimum branch. The [physical predictions](simulations/forward_recovery.csv) include the wrong-sign response and the zero-field contaminant cases. The scoring program checks the archived verdict, including expected failures. No trial is discarded because it gave the wrong sign.

## File conventions for the new HST data

* The exposure keys in `hst_photometry.csv` and `hst_differences.csv` are the nine-character Hubble dataset names. The former holds one entry per G141 exposure, the latter one entry per accepted read interval. The integration lengths are in seconds. Pixel positions are zero based. Rates are background-subtracted electrons per second summed over the specified aperture, without a wavelength-dependent flux calibration.
* The time column in the detector photometry is BJD TDB minus 2451545. The laboratory test of interpolation accuracy in the orbit code does not establish absolute time accuracy. The full-midpoint shift is the rate-weighted mean using subinterval centers compared with the scheduled full-exposure midpoint. In the sensitivity fit we account for the omitted short first interval.
* In `hst_midpoints.csv` and `hst_disks.csv`, changes in seconds are relative to the same method A Kepler reference. A and B label the optical shape and independent even basis in this context. B in the Kepler and TESS catalog instead uses wing reflection. An `ok` flag simply means that none of the implemented numerical diagnostics failed. The local derivative errors assume that model and scatter. Competing minima, flexible baseline terms and discrepancies between shapes dominate interpretation.
* `src/scan_recenter.py extract`, `combine` and `summary` assess an alternative trace location after reviewing the development results. The alternative data remain under `data/exploratory/`. Only `summary` is needed to recompute the table from the saved data. The primary reduction is unchanged.

## Reproducible reference checks

The Windemuth and KEBC selection tests save canonical digest files for scientific validation across query dates. The Kelvin and magnitude metadata in the four-target sample are used only for identification. The third-party catalog corrected time convention is an assumption. A changed file served from the same URL should not be used in an exact replay.

Use `python src/stellar_audit.py` with the Gaia and two external catalogs for the external flags, or pass `--offline` to reproduce the exclusion comparisons from those flags. The audit names any overlap with a confirmed planet host in the input table. It does not independently certify the other sources. The [prospective pair search](src/targeting.py) holds the old field data fixed and tests recruitment for new schedules. A row with `veto_KOI12=1` is a catalog coincidence rejected by external identification.

## Checks using the proposal figures

The offline step `python src/forecast_figures.py` recomputes the moments of the released binned measurement. No original figures are redistributed. For a direct readout, use the published version 1 source archive and `work/wind.tsv` from the Windemuth step. The optional readout environment also needs pypdf 6.21.4 and Pillow 13.0.0. The script checks the three archive members and reads the numerical vector and raster information only. It does not compile third-party TeX or extract other files.

```sh
python src/forecast_figures.py --fetch
python src/forecast_figures.py --extract
```

The second command works with the public download cached as `work/proposal.tar.gz`. The exact equal-width-bin calculation and pixel conventions are documented in the code. The 20 heights in each of four readouts are digitized measurements of the same figure. They are not posterior draws. Scope the comparison to the original arXiv version.

### Plotted cadence and numerical HST forecast

`python src/figure3.py` uses the [derived sampling information](data/verification/proposal_sampling.csv) and the integrated Kepler template. It evaluates [1,024 Gaussian realizations](simulations/proposal_marginal.csv) per design and baseline choice. Repeat the optional input extraction with `python src/figure3.py --extract` using Pillow and the checked source archive and `python src/figure3.py --train` with the Kepler file for KIC 4144236. The training output is a 120 s integration of the fitted template on 8,001 positions spanning plus or minus 0.21 day. Run the no-argument command again to score it. No WFC3 data for this example enter these simulations.

Fig. 3a shows five groups. We measure timing slopes over the visible grid. An extra visit outside the plot is a sensitivity check. The calculation cannot identify the exposure list used by the authors. The graphical slope diagnostic uses the geometry of the points at 104 ppm assumed noise. The graphic itself lacks the vertical resolution for a direct noise estimate. The numerical posterior uses an independently measured optical shape. Its free baseline and depth are marginalized analytically.

## Recompute the TESS check of the four Hubble targets

The [supplemental lock](https://github.com/nazeeh111/Galactic-Drift/commit/981f3ba40a549ced8c80cf0b1fd6489871d71caa) covers 1,115 primary and secondary predictions across the four systems. The original timings and historical templates must be retained when comparing new photometry. All 38 FITS identifiers and source URLs are in [the cutout inventory](data/followup/ffi_products.csv). The source files are large, and the MAST service may regenerate creation headers. The script checks the product selection and scientific tables before accepting a different byte representation.

```sh
python src/tess_reference.py
python src/ffi_cut.py --fetch
python src/ffi_cut.py --extract --erfa work/libdrifttime.dylib
python src/ffi_timing.py --train
python src/ffi_interpret.py
python src/ffi_consistency.py
```

* The supplied binary library name is an example. Build ERFA as for Hubble above. For a manual acquisition, use the public URL in the inventory once per KIC, or fill the coordinates and 11 by 11 pixel dimensions in TESScut and select all sectors. Save each returned ZIP as `work/ffi/KIC.zip` with the actual numeric KIC. Save the five TDB vector tables from the URLs in [the orbit checks](results/ffi_orbit.csv) as `work/ffi/jpl14.txt`, `jpl40.txt`, `jpl54.txt`, `jpl74.txt` and `jpl81.txt`. The reader accepts complete output or just the geometric vector records delimited by the Horizons markers.
* The 34 usable target–sector files exclude four pointings outside the science footprint of the comparison aperture. One had only the first row of the cutout, the others had finite collateral pixels. The 94-row [opportunity index](data/observations/ffi_index.csv) preserves excluded footprints and gaps. The derived [window samples](data/observations/ffi_samples.csv) give the FFI identifier, delivered and recomputed barycentric times relative to BJD 2457000, total adjustment and satellite term in seconds, and background and aperture rates. Missing uncertainty estimates use the local baseline scatter. The calibration change is a deterministic direction correction and is separate from an unknown instrument clock.
* `python src/ffi_timing.py` without training and `python src/ffi_interpret.py` work offline. A fits the exposure-integrated historical shape. B uses the global reflection minimum. Both are referenced to the same old A ephemeris, with its covariance propagated. The TESS fit in [ffi_comparison.csv](results/ffi_comparison.csv) estimates the shift at the epoch of the Hubble primary due to a persistent common curvature. Hubble differences appear as hypotheses only. Any clock terms in this file concern the TESS epochs. The independent image check overlaps the earlier 6131659 TESS control in epochs and photons.

The [conditional comparison](results/intermission.csv) includes the covariance due to the same historical linear prediction in both later measurements. Its absolute-clock assumption is stronger than the one in the main field fit. A freely fitted offset for each HST visit eliminates that target's additional constraint.

## Historical TESS offset and the clock-rate alias

`python src/clock_comparison.py` works offline. It tests the rounded simultaneous [offsets](data/verification/von_essen.csv), allowing an overall error rescaling or additional random scatter. The [omission table](results/tess_clock_influence.csv) removes one occasion or an entire source. The independent rate experiment injects a constant drift into our observed TESS primaries and refits each binary's epoch and period. Its results refer to our data and retain the original authors' posterior as a separate, quoted result.

## Astrometric sensitivity

`python src/astrometric_check.py` uses the published marginal errors, a separate parallax floor and an envelope over possible within-source correlations. It also uses the archived Gaia parallax and proper-motion correlations. The two runs share distance draws and the added 0.020 mas floor. The conditional draw of proper motion uses the parallax residual and full covariance. Local bounds exclude population selection and systematic bias. Use `python src/gaia_full.py` to reconstruct all 20 positive definite submatrices and the far-minus-near uncertainty table. To recheck the provider, run `python src/gaia_full.py --urls`, save the two ESA CSV responses in order to `work/esa.csv` and `work/orbit.csv`, then run `python src/gaia_full.py --ingest work/esa.csv work/orbit.csv`. The ingest rejects changed IDs, schema or prior values before writing.

## A second sample under the DR3 cuts

[The supplemental protocol](data/validation/DR3_TEST.md) fixed the replacement pair before either new light curve was measured. [The history](HISTORY.md) distinguishes the sample lock, the 248-date forecast before TESS timing and the later unpaired forecast. The [five noise families](data/validation/NOISE_TEST.md) were frozen before the paired comparison. Its rank is zero, so the covariance scores have only a header. The original field decision stands. No release step can recreate a fresh holdout.

Run these offline commands after installing the pinned numerical packages. They rewrite only derived results. Use a separate clone to check numerical differences on another platform.

```sh
python src/dr3_validation.py score
python src/pair_noise.py score
python src/pair_follow.py score
python src/pair_diagnostics.py
python src/pair_orbit_fit.py
python src/rematch_blind.py verify
python src/rematch_audit.py
```

For the optional direct check of the rounded orbital elements, put the arXiv v1 source at `work/triples.tar.gz` as for the original companion test and use `python src/pair_diagnostics.py --validate`. The period and projected geometric delay are evaluated at each nominal cycle. The timing comparison fixes the median intercept on Kepler. The joint sensitivity analysis subtracts the mean geometric delay of the actual members in each bin with unchanged weights. Free linear ephemerides already remove the period correction.

### Rebuild from observed fluxes

The [new product list](data/validation/products.csv) adds four files to `work/photometry/`. Use `python src/dr3_validation.py fetch` to request them or provide the exact listed products. For a local reduction use the following commands in the Python environment used for the other raw checks.

```sh
make pair-raw PYTHON=.venv/bin/python
make rematch-raw PYTHON=.venv/bin/python JOBS=3
```

The first target needs only these four raw products and the included control measurements. It creates an isolated copy under `work/pair-check-*`, retains it for inspection, rebuilds Kepler timings, predictions and TESS timings in order, then checks 45 regenerated files byte for byte. Byte comparisons require the same numerical environment. It leaves the published locks untouched. A filesystem supporting local symlinks is required. The second target also needs the two original files for each of the twelve retained stars. Use `python src/photometry.py --fetch` for the original collection. The replay creates the perturbations from the released key in `work/rematch_replay/`, fits both timing methods on every event and compares the published predictions and decisions. We also verified byte equality of the masked means, profiles, exclusions, estimates and scores in a clean clone at [e100423](https://github.com/nazeeh111/Galactic-Drift/commit/e1004238e42ca49f1c09fa84ad71a7c450da23a7). The numerical tolerances in the portable replay allow small differences in linear algebra. Use `make check` for the shorter offline replay using included masked means.

## Schedule and observed-data robustness

`python src/calibration_span.py` searches all 210 subsets under shorter calibration intervals. `python src/coobserve.py` tries additional parallel scheduling under a different hardware assumption. The choice of years is optimized for each candidate calendar. The ordering of individual visits is heuristic. For a shared network with daily calibration use [network_times.csv](results/network_times.csv), retaining `chosen=1`. For a serial instrument with full-campaign calibration use [nonoverlap.csv](results/nonoverlap.csv), retaining `selected=1`. These are nominal BJD TDB cycle predictions with no visibility or allocation guarantee. Update the ephemerides before any observations.

Run `python src/visit_risk.py` to reproduce [per-visit timing scenarios](results/visit_risk.csv) and [lost-target comparisons](results/visit_losses.csv). For each star and eclipse kind, fit the accepted window means with linear or quadratic ephemerides using the same moments and errors as the two methods. This extrapolation ignores unknown future variability and is intended only to flag dates that need independent checks. For KIC 3335816 the separate orbit scenario uses the uncertain published elements and the median Kepler A intercept. A slot of 2.7 adopted durations leaves 0.85 durations of displacement for a complete event, or 0.50 for an additional 0.35 of baseline on each side. The catalog uncertainty column adds absolute epoch and accumulated period error at fixed phase as a conservative bound for those two terms alone. It does not include a companion, cycle error or unknown secondary phase. The loss calculation holds all historical data and the campaign calibration model fixed. With no time reassignment it compares the same 210 four-year schedules after losing all new events of one star or one pair.

`python src/repaired_check.py` starts from the unmodified local and exhaustive timings. The two reductions share 8,480 events. It keeps the original 14-star fit and the original decision separate from all corrected fits. Its alternative distance shuffles remain diagnostics in the presence of period imbalance.

The [moment timing](src/moment.py) requires no fitted shape to measure a date. It uses only real event windows already in the local sample. `python src/moment.py` computes summary fits, and adding `--extract --jobs 2` also rebuilds the observed dates and the post-disclosure checks from the survey products. These checks reuse the first physical assignment.

`python src/past_pairs.py` tests each known pair by withholding all of its TESS records. `python src/correlated.py` compares early-trained Gaussian covariance models at fixed zero field on the original season split. Use `--pairs` to refit the noise amplitudes for each pair fold. These analyses were designed after the original observations were opened. The model called `activity` has a four-year Matérn-3/2 covariance for like-sign shifts and a half-year exponential covariance for opposite shifts within a binary. It is a sensitivity model. It cannot identify a physical cause. The script uses only the early contrasts to fit the covariance amplitudes, retains the cross-covariance with the test contrasts and checks the joint likelihood independently.

`python src/temporal_calendar.py` recomputes planning sensitivities from those early amplitudes. It treats the new one-second measurement error as already calibrated. Astrophysical covariance persists across the archive and the future visits. Every tested schedule uses the same per-target time budget. A direct full design calculation using pivoted QR checks the conditional forecasts for the best single visit year, the best four years and the uniform comparison.
