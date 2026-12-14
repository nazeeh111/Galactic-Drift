"""Offline replay of the committed masked challenges. No archive or Git access."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from catalog import ROOT, WORK, read
from field import SIM, DESIGN
import blind
import flux
import timewarp


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_paths():
    """Check all frozen inputs before writing to work/. Refuse silent edits."""
    manifest = ROOT/'checksums.sha256'
    seen = set()
    for line in manifest.read_text().splitlines():
        expected, name = line.split('  ',1)
        path = ROOT/name
        if not path.is_file() or name in seen or not path.resolve().is_relative_to(ROOT):
            raise ValueError('unexpected input path '+name)
        seen.add(name)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, 'digest mismatch '+name)
    required = {'data/observations/matched.csv','data/observations/flux_windows.csv',
                'data/design/early.csv','data/design/pairs.csv','data/design/forecast.json',
                'simulations/flux_masked.csv','simulations/masked_estimates.csv',
                'simulations/timewarp_masked.csv','simulations/local_clock_masked.csv',
                'simulations/local_clock_estimates.csv','simulations/local_clock.sha256',
                'data/exploratory/local_times.csv','data/observations/hst_photometry.csv',
                'simulations/survey_recovery.csv','simulations/reflection_branches.csv',
                'simulations/forward.sha256','simulations/forward_masked.csv',
                'simulations/forward_estimates.csv','simulations/forward_recovery.csv',
                'simulations/physical_global_response.csv','simulations/shape.sha256',
                'simulations/shape_estimates.csv','simulations/shape_masked.csv',
                'simulations/shape_recovery.csv','simulations/shape-seed.txt',
                'data/exploratory/moment_dates.csv','data/verification/von_essen.csv',
                'data/validation/products.csv','data/validation/forecast.json',
                'data/validation/kepler_times.csv','data/validation/tess_times.csv',
                'data/validation/additional_predictions.csv','data/exploratory/additional_times.csv',
                'data/verification/gaia_five.csv','data/verification/gaia_sb1.csv',
                'simulations/rematch_masked.csv','simulations/rematch.sha256',
                'simulations/rematch_estimates.csv','simulations/rematch_scores.csv',
                'simulations/rematch-seed.txt','simulations/rematch_transfer.csv'}
    for folder in ('data','results','simulations'):
        required.update(str(f.relative_to(ROOT)) for f in (ROOT/folder).rglob('*')
                        if f.suffix in ('.csv','.json','.npy','.npz','.txt','.sha256') and f.is_file())
    require(required <= seen,'incomplete checksum manifest')
    print('Verified',len(seen),'frozen inputs and archived predictions',flush=True)


def check_predictions(scores, masked):
    # Before and after files must agree for every pre-unblinding column.
    for a,b in zip(read(scores),read(masked),strict=True):
        require(all(a[k]==v for k,v in b.items()), 'archived prediction changed at reveal')


def check_timing():
    check_predictions(SIM/'recovery.csv',blind.PRED)
    rows = {r['case']:r for r in read(WORK/'replay/recovery.csv') if r['mode']=='sky'}
    require(len(rows)==8,'missing timing cases')
    for case,truth in [('blank',0),('clock',0),('sky_only',0),('drift_clock',-1),
                       ('amplified',-10000),('intrinsic',-1)]:
        np.testing.assert_allclose(float(rows[case]['delta']),truth,rtol=0,atol=1.e-5)
    require(float(rows['intrinsic']['galactic_scale_injected'])==0,'intrinsic case mislabeled')
    require(abs(float(rows['companion_spot']['delta']))>10,'contamination control missing')


def check_flux():
    check_predictions(SIM/'flux_recovery.csv',flux.PRED)
    rows = read(WORK/'flux_replay/scores.csv')
    for method in 'ab':
        r = {q['case']:q for q in rows if q['method']==method}
        require(len(r)==5 and all(int(q['n'])==217 for q in r.values()),'flux event coverage changed')
        require(float(r['cosmic']['truth'])==1.,'wrong drift sign')
        require(.85 < float(r['cosmic']['relative_to_clock']) < .99,'flux attenuation changed')
        require(abs(float(r['clock']['paired_delta'])) > 25.,'interpolation leakage missing')
    print('Reproduced the biased flux interpolation challenge. It fails a clock-null test.',flush=True)


def check_timewarp():
    check_predictions(SIM/'timewarp.csv',timewarp.PRED)
    rows = read(WORK/'warp_replay/scores.csv')
    for mode in ('fixed','local'):
        for method in 'ab':
            r = {q['case']:q for q in rows if q['method']==method and q['mode']==mode}
            require(len(r)==4 and all(int(q['kept'])==217 for q in r.values()),'timestamp event coverage changed')
            for case,truth in [('blank',0),('clock',0),('drift_clock',-1),('strong',-10000)]:
                require(float(r[case]['truth'])==truth,'wrong timestamp assignment')
                # Numerical transfer bounds, not discovery criteria.
                np.testing.assert_allclose(float(r[case]['delta']),truth,rtol=0,atol=.02)
            print('Timestamp',mode,method,'drift',r['drift_clock']['delta'],
                  'shared clock only',r['clock']['delta'],flush=True)


def replay(quick=False):
    if not __debug__:
        raise RuntimeError('run the replay with Python assertions enabled')
    verify_paths()
    blind.main('replay')
    check_timing()
    if not quick:
        for task,check in [(flux,check_flux),(timewarp,check_timewarp)]:
            print('Refitting integrated data for',task.__name__,flush=True)
            task.main('replay')
            check()
        import survey_replay
        survey_replay.verify()
        import forward
        print('Refitting physical-flux and clock cases from the saved anonymous survey windows',flush=True)
        forward.main('verify',1)
        import shape_test
        print('Refitting masked alternate-shape and affine cases with A, B and C',flush=True)
        shape_test.run('verify',1)
        import rematch_blind
        print('Replaying DR3 clock, physical, affine and companion cases on both samples',flush=True)
        rematch_blind.main('verify',1)
    verify_paths()
    print('PASS','timing level only' if quick else 'all timing, flux and survey checks',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true',help='only the timing-level challenge')
    replay(parser.parse_args().quick)
