import unittest
import numpy as np
from catalog import read
from figure3 import OPTICAL,RASTER,RESULT,timing
from field import SIM


class Sampling(unittest.TestCase):
    def test_digits(self):
        tab=read(RASTER)
        self.assertEqual(len(tab),9)
        for q in tab:
            self.assertEqual((q['visible_groups'],q['markers_per_group']),('5','28'))
            self.assertLess(abs(float(q['center_spacing_s'])-122.),1.)
            self.assertLess(abs(float(q['interval_s'])-5760.),3.)
            self.assertLess(float(q['known_s']),float(q['baseline_s']))
            self.assertLess(float(q['baseline_s']),float(q['per_orbit_s']))
            self.assertGreater(float(q['known_s']),.22)
            self.assertAlmostEqual(float(q['known_s'])*float(q['needed_ppm_known']),10.4,places=7)

    def test_simulation(self):
        rows=read(RESULT)
        self.assertEqual(len(rows),6)
        for q in rows:
            self.assertEqual(q['replicates'],'1024')
            self.assertLess(float(q['max_edge_log_ratio']),-44.)
            self.assertLess(abs(float(q['posterior_sd_s'])/float(q['fisher_s'])-1.),.01)
            self.assertLess(abs(float(q['scatter_s'])/float(q['fisher_s'])-1.),.07)
        ref=next(q for q in read(SIM/'hst_profile.csv') if q['knots']=='20' and q['phase_s']=='0')
        for mode,key in [('linear','baseline_s'),('orbit','orbit_s')]:
            q=next(q for q in rows if q['mode']==mode and q['design']=='six')
            self.assertAlmostEqual(float(ref[key]),float(q['fisher_s']),places=8)

    def test_refined_grid(self):
        # Independent of the released 1024 draws. Halve the quadrature step
        # and widen the allowed shifts. Use identical photon noise twice.
        g=np.repeat(np.arange(6),28)
        t=(g-2.5)*5760.+(np.tile(np.arange(28),6)-13.5)*120
        shape=np.load(OPTICAL,allow_pickle=False)
        for mode in ('linear','orbit'):
            def evaluate(step,duration):
                return timing(t,shape,g,mode,np.random.default_rng(12863),8,step,duration)
            lo=evaluate(.02,24.)
            hi=evaluate(.01,30.)
            self.assertLess(abs(lo['posterior_sd_s']-hi['posterior_sd_s']),2.e-5)
            self.assertLess(abs(lo['mean_bias_s']-hi['mean_bias_s']),2.e-5)
