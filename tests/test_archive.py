"""Tests at the archive and real-data inference boundaries. No network calls."""
from collections import Counter
import json
import unittest
import numpy as np
from catalog import read
from field import OBS, DESIGN, OUT, SIM, Panel, IDS, shared_rows, vec
from extract import aggregate, metadata
from holdout import test_stat as conditional_score
from projection import residual
from schedule import evaluate
from precision import contact_sigma
from blind import mapping, PUBLIC
from timewarp import labels, DISCLOSED
from replay import verify_paths
from physical import Q0, DAY, contaminants
from timing import tents, estimate


class Archive(unittest.TestCase):
    def test_digests_and_commitments(self):
        verify_paths()
        for fn,seed in [(mapping,PUBLIC),(labels,DISCLOSED)]:
            fn(seed.read_bytes())
            with self.assertRaises(ValueError):
                fn(seed.read_bytes()+b'?')

    def test_catalog_accounting(self):
        rows=read(OBS/'times.csv')
        self.assertEqual(Counter((r['window'][0],r['kind']) for r in rows),
            {('K','P'):3614,('K','S'):3618,('T','P'):630,('T','S'):635})
        key=lambda r:(r['kic'],r['kind'],r['cycle'])
        self.assertEqual(len(set(map(key,rows))),len(rows))
        rejected=read(OBS/'rejects.csv')
        self.assertEqual(len(rejected),524)
        self.assertFalse(set(map(key,rows))&set(map(key,rejected)))
        for method in 'ab':
            bjd=vec(rows,'bjd_'+method)
            computed=2454833+vec(rows,'bkjd')+vec(rows,method+'_s')/DAY
            np.testing.assert_allclose(bjd,computed,atol=1.e-9,rtol=0)
        rebuilt=aggregate(rows)
        self.assertEqual(len(rebuilt),775)
        actual=shared_rows(rebuilt)
        saved=read(OBS/'matched.csv')
        self.assertEqual(sum(int(r['n']) for r in actual),8219)
        self.assertEqual(len(saved),728)
        for k in ['kic','kind','window','n','provider','split']:
            np.testing.assert_array_equal(vec(actual,k,str),vec(saved,k,str))
        for k in ['bkjd','second','a_s','b_s','sa_s','sb_s']:
            np.testing.assert_allclose(vec(actual,k),vec(saved,k),atol=3.e-10,rtol=1.e-12)

    def test_frozen_prediction_and_reveal(self):
        e=read(DESIGN/'early.csv')
        a=read(DESIGN/'late_design.csv')
        y=read(OBS/'matched.csv')
        self.assertEqual(e,[r for r in y if r['split']!='test'])
        l=[r for r in y if r['split']=='test']
        self.assertEqual([len(z) for z in (e,a,l)],[486,290,242])
        self.assertTrue(all(float(r['bkjd'])<4167 for r in e))
        self.assertTrue(all(float(r['bkjd'])>=4167 for r in l))
        key=lambda r:(r['kic'],r['window'],r['kind'])
        self.assertTrue(set(map(key,l))<set(map(key,a)))
        p=Panel(e+a+l)
        z=p.z()
        beta,root,null=[np.load(DESIGN/('early_'+k+'.npy'),allow_pickle=False)
                        for k in ('parameters','noise_root','nullspace')]
        r,mu,delta,v=conditional_score(p,z,beta,root,null,slice(len(e),len(e)+len(a)))
        forecast=read(DESIGN/'predictions.csv')
        self.assertEqual(list(map(key,a)),list(map(key,forecast)))
        for calc,column in [(mu,'predicted_null_corrected_s'),(delta,'change_at_unit_s'),
                            (np.sqrt(np.diag(v)),'conditional_noise_s')]:
            np.testing.assert_allclose(calc,vec(forecast,column),atol=2.e-5,rtol=1.e-7)
        late=conditional_score(p,z,beta,root,null,slice(len(e)+len(a),None))[0]
        joint=Panel(y).solve()
        early=Panel(e).solve()
        self.assertEqual(late['rank'],54)
        self.assertEqual(late['dof']+1,188)
        self.assertAlmostEqual((early['se']**-2+late['se']**-2)*joint['se']**2,1.,places=5)
        held=json.loads((OUT/'holdout.json').read_text())
        self.assertTrue(held['model_misfit'])
        self.assertGreater(late['chi2'],6000)
        np.testing.assert_allclose(held['whitened_null_chi2'],
                late['chi2']+(late['theta']/late['se'])**2,rtol=1.e-5)

    def test_actual_modes(self):
        p=Panel(read(OBS/'matched.csv'))
        z=p.z()
        r=p.solve()
        self.assertEqual(r['rank'],183)
        self.assertEqual(r['dof'],544)
        self.assertAlmostEqual(r['h']@p.x,1.,places=7)
        self.assertLess(np.max(abs(r['h']@z)),1.e-5)
        self.assertLess(r['retained'],.02)
        np.testing.assert_allclose([r['theta'],r['se']],[39040.80527,1062.33908],rtol=1.e-5)
        self.assertLess(p.difference('sky')['theta'],0)
        np.testing.assert_allclose(p.extra@np.array([p.stars[i]['gal'] for i in sorted(IDS)]),p.x,
                                   rtol=1.e-12,atol=1.e-15)
        with self.assertRaisesRegex(ValueError,'no identifiable component'):
            p.solve('free')
        # A synchronized dipole delay falls in the clock and direction columns.
        for q in (np.ones(len(p.t)),p.dir[:,0]):
            response=np.array([np.mean(p.t[p.window==w])**2 for w in p.window])*q
            self.assertLess(np.linalg.norm(residual(z,response)),1.e-9)
        self.assertAlmostEqual(p.solve(override=p.tau*p.star('d50'))['theta'],-10917.9716,places=2)

    def test_schedule(self):
        s,trials=evaluate(read(OBS/'matched.csv'))
        self.assertEqual(len([r for r in trials if r['count']==4]),210)
        self.assertEqual(s['best_extra'],'2036')
        self.assertEqual(s['best_4'],'2027 2028 2035 2036')
        self.assertLess(s['best_sigma'],.9*s['uniform_sigma'])
        self.assertAlmostEqual(s['hours'],1643.009777,places=4)

    def test_forecast_counts(self):
        rows=read(SIM/'windemuth.csv')
        self.assertEqual(len(rows),726)
        self.assertEqual(set(str(r['kic']) for r in rows if r['in_field']=='1'),set(IDS))
        self.assertEqual(sum(abs(vec(rows,'quad_tide_s'))<.1),372)
        self.assertEqual(sum(vec(rows,'worst_quad_abs_s')<.1),298)
        self.assertTrue(np.all(vec(rows,'worst_quad_abs_s')+1.e-12>=abs(vec(rows,'quad_tide_s'))))
        self.assertAlmostEqual(contact_sigma(600.,120.,120.,.25,.000104),.0817,places=3)

    def test_translation_sign(self):
        # Independent analytic triangle, exposure averaged by dense quadrature.
        w=.3
        x=np.linspace(-1.29,1.29,100)
        dt=15./DAY/w
        sigma=np.ones_like(x)*.0001
        def triangle(t):
            v=t[:,None]+np.linspace(-.009,.009,251)
            return np.maximum(0.,1.-abs(v)/.37).mean(axis=1)
        y=1.-.4*triangle(x-dt)
        response=estimate((x,y,sigma),triangle,w)
        self.assertAlmostEqual(response['a_s'],15.,places=2)
        self.assertLess(abs(response['b_s']-15.),2.)
