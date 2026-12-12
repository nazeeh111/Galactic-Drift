"""Scientific invariants and findings raised during independent review."""
import json
import unittest
import numpy as np
from field import Panel,BASE,Q0,OBS,SIM,OUT,vec
from catalog import read
from projection import fit
from ffi_consistency import OUTPUT,innovation
from astrometric_check import extrema
from forward import SCORED
from forward_audit import PRED
from reflection_response import CHECK
from scipy.linalg import block_diag


class Normalization(unittest.TestCase):
    def test_origin(self):
        p=Panel(read(OBS/'matched.csv'))
        prior=p.solve('ephemeris')
        ref=p.solve()
        table=json.loads((OUT/'summary.json').read_text())
        self.assertEqual(table['raw_reference_bkjd'],BASE)
        ratio=(prior['se']/ref['se'])**2
        self.assertAlmostEqual(ratio,table['joint_information_over_ephemerides'])
        self.assertAlmostEqual(ratio,.09621428796)
        for offset in (-.31,.42,1.19):
            # E[(t-D)^2] uses the original second moment, not the squared mean.
            q=p.tau+Q0*(offset**2-2.*offset*p.t)
            x=q*p.star('gal')
            new=p.solve(override=x)
            new_ephem=p.solve('ephemeris',override=x)
            self.assertAlmostEqual(new['se']/ref['se'],1.,places=8)
            self.assertAlmostEqual(new['theta']/ref['theta'],1.,places=8)
            self.assertAlmostEqual((new_ephem['se']/new['se'])**2,ratio,places=8)
            self.assertGreater(abs(new['retained']-ref['retained']),.0003)

    def test_distance_scale(self):
        a=json.loads((OUT/'summary.json').read_text())
        t=read(OUT/'distance_slopes.csv')
        self.assertEqual(len(t),8)
        leave=vec(t[1:],'slope_A0_per_kpc')
        sigma=np.sqrt(6./7.*sum((leave-leave.mean())**2))
        self.assertAlmostEqual(a['pair_jackknife_A0_per_kpc'],sigma,places=5)
        self.assertAlmostEqual(a['sensitivity_scale_A0_per_kpc'],sigma,places=5)
        self.assertGreater(sigma,5*a['residual_scaled_A0_per_kpc'])
        self.assertLess(abs(a['implied_A0_per_kpc'])/sigma,1.25)
        self.assertNotIn('empirical_A0_per_kpc',a)

    def test_bounds(self):
        self.assertEqual(extrema(np.array([1.,-2.,1.])),(0.,4.))
        self.assertEqual(extrema(np.array([3.,.25,-1.])),(1.75,4.25))
        g=read(OUT/'astrometry_covariance.csv')
        for r in g:
            self.assertLess(float(r['within_star_min']),float(r['linear']))
            self.assertLess(float(r['linear']),float(r['within_star_max']))
            self.assertLess(float(r['all_correlations_upper']),.11)
        m=read(OUT/'dr3_rematch.csv')
        self.assertEqual((len(m),sum(vec(m,'same_pair')),sum(vec(m,'far_longer'))),(7,6,6))


class SharedForecast(unittest.TestCase):
    def test_correlated_prediction(self):
        # Construct a cross-covariance outside the mean-model column space.
        a=np.arange(1.,6.)
        y=np.array([2.,1.,4.,6.,5.])
        c=np.eye(5)*2.5
        k=np.array([-.8,.26,.3,.06,.12])
        z=np.ones((5,1))
        r=innovation(a,y,c,z,k,3.,2.)
        x=np.column_stack((a,z))
        # Independently solve the constrained minimum-variance problem.
        m=np.block([[c,x],[x.T,np.zeros((2,2))]])
        w=np.linalg.solve(m,np.r_[k,1.,0.])[:5]
        self.assertAlmostEqual(r['predicted_s'],w@y)
        self.assertAlmostEqual(r['innovation_formal_s']**2,3.+w@c@w-2*w@k)
        self.assertLess(r['innovation_formal_s'],r['formal_difference_s'])
        self.assertNotAlmostEqual(r['predicted_s'],r['tess_s'])
        r=innovation(a,y,c,z,np.zeros(len(a)),3.,2.)
        self.assertAlmostEqual(r['tess_s'],r['predicted_s'])
        self.assertAlmostEqual(r['innovation_formal_s'],r['formal_difference_s'])

    def test_joint_statistic(self):
        data=read(OUTPUT)
        self.assertGreater(len(data),100)
        for r in data:
            self.assertAlmostEqual(float(r['chi2_increment']),float(r['conditional_score'])**2,places=5)
        a={r['hst_model']:r for r in data if r['kic']=='6131659' and r['method']=='a'
           and r['stream']=='PS' and r['tess_clock']=='absolute'}
        self.assertGreater(float(a['disk_center']['conditional_score']),2.)
        self.assertLess(float(a['disk_new']['conditional_score']),-2.)
        self.assertLess(abs(float(a['optical']['conditional_score'])),1.)


class PhysicalInjections(unittest.TestCase):
    def test_failed_transfer_is_preserved(self):
        rows=read(SCORED)
        for m in 'ab':
            r={q['case']:q for q in rows if q['method']==m}
            self.assertEqual(len(r),6)
            for case in ('blank','clock'):
                self.assertLess(abs(float(r[case]['fixed'])),.00001)
                self.assertLess(abs(float(r[case]['refit'])),.00001)
            for case in ('physical','strong'):
                for mode in ('fixed','refit'):
                    self.assertEqual(r[case][mode+'_criterion'],'pass' if m=='a' else 'fail')
            self.assertGreater(float(r['orbit_spots']['fixed']),10000.)
        self.assertLess(float(r['physical']['fixed']),-.7)
        self.assertLess(float(read(PRED)[0]['fixed']),-.7)

    def test_reflection_segment(self):
        rows=read(CHECK)
        self.assertEqual(len(rows),1183)
        self.assertEqual(sum(vec(rows,'within_branch')),1183)
        self.assertGreater(min(vec(rows,'nearest_knot_s')),1.e-6)
        np.testing.assert_allclose(vec(rows,'branch_prediction_s'),vec(rows,'observed_s'),atol=1.e-6)
        self.assertAlmostEqual(sum(vec(rows,'error')),-1.81698565,places=5)
