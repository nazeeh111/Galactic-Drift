"""Check detector accounting, inference rank and the reflection counterexamples."""
import unittest
import numpy as np

from catalog import read, WORK
from field import OBS, OUT, SIM, vec
from reflection_audit import exact, run


class ExposureAccounting(unittest.TestCase):
    def test_sum_and_duration(self):
        scans=read(OBS/'hst_photometry.csv')
        parts=read(OBS/'hst_differences.csv')
        self.assertEqual((len(scans),len(parts)),(374,2704))
        self.assertEqual(len({q['dataset'] for q in scans}),374)
        self.assertEqual(len({(q['dataset'],q['read']) for q in parts}),2704)
        self.assertEqual(set(q['dataset'] for q in parts),set(q['dataset'] for q in scans))
        self.assertEqual(set(q['flag'] for q in scans),{'INDETERMINATE'})
        for q in scans:
            r=[p for p in parts if p['dataset']==q['dataset']]
            self.assertTrue(all((p['visit'],p['kic'])==(q['visit'],q['kic']) for p in r))
            total=float(q['usable_s'])
            self.assertAlmostEqual(sum(vec(r,'integration_s')),total,places=5)
            for a in ('center','wide','blue','red'):
                rate=sum(vec(r,a+'_e'))/total
                self.assertAlmostEqual(rate,float(q[a+'_rate']),places=5)
        diagnostics=read(OUT/'hst_quality.csv')
        self.assertEqual(sum(int(r['clipped']) for r in diagnostics),659)
        shifts=read(SIM/'hst_translation.csv')
        self.assertEqual(len(shifts),16)
        self.assertLess(np.max(abs(vec(shifts,'error_s'))),1.e-4)
        self.assertTrue(all(q['original_flag']==q['new_flag'] for q in shifts))

    def test_absolute_clock_rank(self):
        contrasts=read(OUT/'hst_contrasts.csv')
        self.assertGreater(len(contrasts),20)
        for r in contrasts:
            if r['assumption'] in ('visits','offset_dipole'):
                self.assertEqual(r['scale'],'alias')
                self.assertTrue(np.isinf(float(r['formal_se'])))
            else:
                self.assertEqual(int(r['dof']),3 if r['assumption']=='absolute' else 2)
                self.assertTrue(np.isfinite(float(r['scale'])))
        b=next(r for r in contrasts if r['method']=='B' and r['baseline']=='orbit'
               and r['assumption']=='offset')
        self.assertEqual(int(b['bad_profile_fits']),2)


class ReflectionBranches(unittest.TestCase):
    def test_real_windows(self):
        WORK.mkdir(exist_ok=True)
        rows=run(WORK/'test_reflection.csv')
        fixed=[q for q in rows if not int(q['wing']) and not int(q['background'])]
        self.assertEqual((len(rows),len(fixed)),(21,18))
        self.assertLess(np.max(abs(vec(fixed,'global_error_s'))),1.e-4)
        self.assertGreater(np.max(abs(vec(rows,'global_error_s'))),1.)
        self.assertLess(np.max(abs(vec(rows,'local_error_s'))),1.e-4)
        self.assertTrue(all(max(r['base_above_global'],r['translated_above_global'])>1.e-13
                            for r in fixed))
        self.assertEqual(sum(abs(vec(rows,'base_local_minus_global_s'))>1.),9)
        np.testing.assert_allclose(vec(rows,'bracket_error_s'),vec(rows,'original_error_s'),
                                   atol=.001,rtol=0.)

    def test_direct_search(self):
        # A nonuniform sample and asymmetric perturbation produce many interpolation
        # knots. The exhaustive answer must beat an independently evaluated grid.
        rng=np.random.default_rng(738603)
        for i in range(5):
            x=np.sort(rng.uniform(-1.33,1.33,49))
            f=1.-.15*np.maximum(0.,1.-abs(x-.04)/.45)+rng.normal(0.,.012,len(x))
            position,cost,evaluate=exact(x,f)
            self.assertAlmostEqual(cost,evaluate(position))
            grid=min(evaluate(d) for d in np.linspace(-.17,.17,1701))
            self.assertLessEqual(cost,grid+1.e-12)
