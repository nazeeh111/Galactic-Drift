"""Independent checks of later analysis products and timing coordinates."""
import unittest
import numpy as np
from catalog import read
from field import IDS,DESIGN,OBS,OUT,SIM,Panel,vec
from go17505 import FOLLOW
from projection import basis
from physical import DAY,Q0
from precision import contact_sigma
from kepler_screen import timing_error
from scan_disk import overlap,deficit,NODES
from population import decompose,weights,information,factors


class Forecast(unittest.TestCase):
    def test_contacts_and_smearing(self):
        for t,exp in [(55.,120.),(600.,120.),(400.,1765.5),(3600.,1765.5)]:
            ideal=contact_sigma(t,exp,exp,.25,.000104)
            # Contact-to-contact width far in excess of both integration and ingress.
            self.assertAlmostEqual(timing_error(50000,t,.25,.000104,exp),ideal,places=10)
        # When the smeared edges overlap the isolated-edge formula is optimistic.
        self.assertGreater(timing_error(1000.,450.,.25,.000104,1765.5),
                           contact_sigma(450.,1765.5,1765.5,.25,.000104))

    def test_population_information(self):
        p=Panel(read(OBS/'matched.csv'))
        s,v=decompose(factors(p.rows,p.stars))
        g=np.array([p.stars[k]['gal'] for k in IDS])
        z=information(weights(s,v,0.),g)**-.5
        self.assertAlmostEqual(z,p.solve()['se'],places=4)
        prior=1000.
        self.assertLessEqual(information(weights(s,v,prior),g),g@g/prior**2)
        expected=float(next(r['current_sigma'] for r in read(OUT/'population_schedules.csv') if
            r['population_mean']=='zero' and float(r['intrinsic_sd_A0'])==prior))
        self.assertAlmostEqual(information(weights(s,v,prior),g)**-.5,expected,places=4)
        self.assertLessEqual(expected,float(read(OUT/'intrinsic_prior.csv')[4]['fixed_estimator_sigma']))

    def test_cycles(self):
        tests=read(OUT/'cycle_alternatives.csv')
        a=[r for r in tests if int(r['nT']) and r['mission_freedom']=='none']
        self.assertEqual(len(a),156)
        self.assertGreater(np.min(vec(a,'min_delta')),1.e7)
        b=[r for r in tests if r['mission_freedom']=='lower_powers']
        self.assertLess(max(abs(float(r[k]))/max(1.,float(r['chi2']))
                     for r in b for k in ('delta_minus','delta_plus')),1.e-6)

    def test_screen(self):
        rows=read(OUT/'recruitment.csv')
        p=next(x for x in rows if float(x['min_period'])==25 and float(x['max_angle'])==3.5
               and float(x['max_period_ratio'])==1.25)
        self.assertEqual((int(p['edges']),int(p['pairs']),int(p['pairs_without_KOI12'])),(2,1,0))
        self.assertNotIn('5812701',IDS)
        k=next(x for x in read(OUT/'kepler_counts.csv') if x['ppm']=='lower'
               and float(x['ingress_fraction'])==.25)
        self.assertEqual(int(k['single_le_1']),73)
        self.assertEqual(int(k['n']),424)


class SpaceTelescope(unittest.TestCase):
    def test_inventory_and_orbit(self):
        entries=read(FOLLOW/'hst_ids.csv')
        cadence=read(FOLLOW/'go17505_cadence.csv')
        orbit=read(FOLLOW/'hst_orbit.csv')
        self.assertEqual(len(entries),518)
        self.assertEqual(len(set(r['dataset'] for r in entries)),518)
        self.assertEqual(len(cadence),513)
        self.assertEqual(len(orbit),374)
        self.assertTrue(all(r['visit']!='04' for r in orbit))
        use={r['dataset']:r for r in cadence if r['use']=='1'}
        self.assertEqual(set(r['dataset'] for r in orbit),set(use))
        for r in orbit:
            a=use[r['dataset']]
            dt=(float(r['bjd_tdb_minus_2451545'])-float(a['approx_bjd_minus_2451545']))*DAY
            self.assertAlmostEqual(dt,float(r['spacecraft_s']),places=5)
            self.assertLess(abs(dt),.024)
            self.assertLess(abs(float(a['stop_discrepancy_s'])),.03)

    def test_hst_reference(self):
        obs=read(OBS/'go17505_kepler.csv')
        self.assertEqual(len(obs),401)
        self.assertEqual(sum(x['kind']=='P' for x in obs),202)
        self.assertEqual(len(set((r['kic'],r['kind'],r['cycle']) for r in obs)),401)
        a=read(OUT/'go17505_design_response.csv')
        self.assertTrue(set(IDS).isdisjoint({x['kic'] for x in a}))
        tab=read(OUT/'go17505_contrasts.csv')
        self.assertEqual(tab[-1]['formal_se'],'alias')
        self.assertEqual(tab[-2]['rank'],'4')
        self.assertGreater(float(tab[0]['formal_se']),400.)
        self.assertGreater(float(tab[1]['formal_se']),float(tab[0]['formal_se']))

    def test_disk_integration(self):
        x=np.linspace(0,2,400)
        for k in (.05,.33,.7,1.):
            y=overlap(x,k)
            self.assertAlmostEqual(y[0],k*k)
            self.assertEqual(y[-1],0.)
            self.assertLessEqual(np.max(np.diff(y)),1.e-8)
        t=np.linspace(-.9,.9,125)
        g=t[:,None]+.005*NODES[None,:]
        loss=deficit(g,[0.,1.,.5,.4,.23])
        np.testing.assert_allclose(loss,loss[::-1],atol=1.e-11)
        self.assertAlmostEqual(max(loss),.23,delta=.001)
        self.assertLessEqual(abs(loss[0]),1.e-10)
