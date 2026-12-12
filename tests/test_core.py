import unittest
import numpy as np
from catalog import ROOT,CAT,read
from design import match,selection,distance
from physical import C,DECADE,Q0,A0,Galactic,contaminants,shk
from projection import nuisance,fit,onehot


class Physics(unittest.TestCase):
    def test_units(self):
        self.assertAlmostEqual(.10*DECADE/(2*C),.05263241145)
        self.assertAlmostEqual(1.e-10*DECADE**2/(2*C),Q0)
        self.assertAlmostEqual(shk(3.,4.,1.)*A0, (4.74047*5e3)**2/3.085677581491367e19,places=16)
        self.assertAlmostEqual(contaminants(10)['tide_s'],-.54150884294)
        self.assertAlmostEqual(contaminants(10,e=0.)['gr_s'],0.)
        self.assertAlmostEqual(sum(Galactic(61.,23.,0.)),0.)
        self.assertLess(sum(Galactic(90.,0.,1.)),0.)
        self.assertGreater(sum(Galactic(0.,0.,1.)),0.)

    def test_matching(self):
        stars=[selection(r)[0] for r in read(CAT)]
        pairs=match([s for s in stars if s is not None])
        self.assertEqual(len(stars),72)
        self.assertEqual(len(pairs),7)
        self.assertEqual(len({r[k] for r in pairs for k in ['far','near']}),14)
        self.assertTrue(all(p['near_kpc']<.75<p['far_kpc'] and p['angle_deg']<=3.5 for p in pairs))
        self.assertEqual([(x['near'],x['far']) for x in pairs],
                         [(x['near'],x['far']) for x in read(ROOT/'data/design/pairs.csv')])
        q,p=distance(1.5,.03)
        self.assertTrue(q[0]<1/1.5<q[-1] and p>.95)


class Identifiability(unittest.TestCase):
    def setUp(self):
        self.t=np.tile(np.linspace(-.3,1.2,9),8)
        self.s=np.repeat(np.arange(8),9)
        self.w=np.tile(np.arange(9),8)
        self.m=(self.t>.5).astype(int)
        self.x=self.t**2*(self.s-2.3)*Q0
        self.sig=.42+.05*self.s
        self.z=nuisance(self.t,self.s,self.w,self.m)
        self.noise=self.z@np.arange(self.z.shape[1])
    def test_control_and_signal(self):
        for theta in [0.,-3.,1.]:
            y=theta*self.x+self.noise
            r=fit(self.x,y,self.z,self.sig)
            self.assertAlmostEqual(theta,r['theta'])
            mat=np.column_stack([self.x,self.z])/self.sig[:,None]
            check=np.linalg.lstsq(mat,y/self.sig,rcond=None)[0][0]
            self.assertAlmostEqual(theta,check)
            self.assertAlmostEqual(r['h']@self.x,1.)
            self.assertLess(np.max(abs(r['h']@self.z)),1.e-9)
            self.assertAlmostEqual(fit(self.x,y,self.z,np.diag(self.sig**2))['se'],r['se'])
    def test_exact_aliases(self):
        for x,z in [(self.t**2,self.z),(self.x,nuisance(self.t,self.s,degree=2)),
                    (self.x,onehot(np.arange(len(self.x)))),(self.t,self.z)]:
            with self.assertRaisesRegex(ValueError,'identifiable'): fit(x,x,z,self.sig)
    def test_direction(self):
        n=np.random.default_rng(814).normal(size=(8,3))
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        z=nuisance(self.t,self.s,self.w,self.m,n[self.s])
        clock=(n[self.s,0]*self.t**2)
        with self.assertRaises(ValueError): fit(clock,clock,z,self.sig)
        self.assertAlmostEqual(fit(self.x,self.x+clock,z,self.sig)['theta'],1.)
