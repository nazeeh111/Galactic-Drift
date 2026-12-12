import unittest
import numpy as np
from scipy.integrate import quad
from catalog import read
from field import Panel, OBS, vec
from shape_test import model,anchor,latent,support,windows,primitive
from moment import value, OBSERVED, FAIL, SCORES, FITS


class AlternativeTiming(unittest.TestCase):
    def test_integrated_shape(self):
        r,b=.402,.24
        def f(u):
            if abs(u)<r*b:return 1.
            if abs(u)>r:return 0.
            return .5+.5*np.cos(np.pi*(abs(u)-r*b)/(r*(1.-b)))
        x=np.array([-.51,-.40,-.19,-.08,0.,.3,.33,.401])
        for step in (.02,.127):
            exact=np.array([quad(f,a-step/2,a+step/2,points=[-r,-r*b,0.,r*b,r],epsabs=1.e-12)[0]/step
                            for a in x])
            np.testing.assert_allclose(model(x,step,r,b),exact,atol=1.e-12,rtol=1.e-12)
        self.assertAlmostEqual(primitive(2.,r,b)-primitive(-2.,r,b),r*(1.+b))

    def test_shift_and_continuum(self):
        x=np.arange(-130,131)*.01
        z=1.-.14*model(x,.01,.40,.2,.03)
        e=np.full(len(x),.0002)
        a=np.array(value(x*12000,z,e,12000,120))
        b=np.array(value(x*12000+3.8,z+.003+.001*x,e,12000,120))
        np.testing.assert_allclose(a,[360.,a[1],.14*12000*.4*1.2],atol=1.e-7)
        np.testing.assert_allclose(b-a,[3.8,0.,0.],atol=1.e-7)
        np.testing.assert_allclose(anchor(x,z+.01*x,.01,dict(radius=.40,plateau=.2)),[.03,.14],atol=1.e-7)
        self.assertGreater(a[1],0.)

    def test_projected_truth(self):
        p=Panel(read(OBS/'matched.csv'))
        h=p.solve()['h']
        for sign in (-1,1):
            cases=latent(p,np.random.default_rng(162),sign)
            for name,(clock,delay,color) in cases.items():
                self.assertAlmostEqual(h@(clock+delay),sign if name in ('field','residual','color') else 0.,
                                      places=6)
                self.assertTrue(np.all(color[p.mission=='K']==1.))
            np.testing.assert_allclose(cases['field'][1],cases['residual'][1]+cases['affine'][1],atol=1.e-15)

    def test_actual_overlap(self):
        table=support()
        self.assertEqual(len(table),8392)
        self.assertEqual(len(read(FAIL)),88)
        means=windows(table)
        self.assertEqual((len(means),int(sum(vec(means,'n')))),(722,8111))
        fit=Panel(means,method='c').solve()
        published={q['model']:q for q in read(FITS)}
        self.assertAlmostEqual(fit['theta'],float(published['joint']['scale']),places=3)
        self.assertLess(float(published['matched']['scale']),0.)
        self.assertGreater(fit['theta'],0.)
        rows={q['case']:q for q in read(SCORES)}
        self.assertLess(abs(float(rows['clock']['refit_change'])),1.e-6)
        self.assertLess(abs(float(rows['physical']['refit_change'])-1.),.01)
        self.assertEqual(int(rows['orbit_spots']['loss']),1)
