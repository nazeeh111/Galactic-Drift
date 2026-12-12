import unittest
import numpy as np
from field import IDS,BASE,Panel
from holdout import make_forecast
from inference import randomization
from stress import run
from schedule import evaluate
from confounding import columns
from projection import fit


def fixture():
    """Synthetic timing windows to exercise the likelihood, never stored with data."""
    rng=np.random.default_rng(187)
    e=[]; l=[]
    for i,k in enumerate(IDS):
        for q,t in enumerate(np.r_[np.linspace(-.13,.24,8),.88,.89,1.08,1.18,1.40,1.43]):
            for kind in 'PS':
                epoch=t+.001*np.sin(2*i+q)+.0007*(kind=='S')
                dst=l if q>=10 else e
                dst.append(dict(kic=k,kind=kind,bkjd=BASE+3652.5*epoch,window=('K' if q<8 else 'T')+str(q),
                    n=4+i,sa_s=5.+i/7.,sb_s=6.,a_s=rng.normal()*6,b_s=0.,provider='simulated',split='test' if q>=10 else 'train'))
    return e,l


class Checks(unittest.TestCase):
    def test_prediction_conditioning(self):
        e,l=fixture()
        p,z,beta,cov,n,r,mu,delta,v=make_forecast(e,l)
        first=Panel(e).solve()
        joint=p.solve()
        info=r['se']**-2+first['se']**-2
        self.assertAlmostEqual(info/joint['se']**-2,1.,places=6)
        self.assertAlmostEqual((r['theta']/r['se']**2+first['theta']/first['se']**2)/info,joint['theta'],places=4)
        # Predictions must not depend on the withheld y.
        for row in l: row['a_s']+=10.
        output=make_forecast(e,l)
        np.testing.assert_allclose(output[6],mu)
        np.testing.assert_allclose(output[-1],v)

    def test_signed_and_permutations(self):
        e,l=fixture()
        p=Panel(e+l)
        n=p.z()
        anti=columns(p)['antisymmetric']
        h=fit(anti,p.y,np.column_stack([n,p.x]),p.sigma)['h']
        self.assertLess(np.linalg.norm(h@n),1.e-5)
        self.assertAlmostEqual(h@p.x,0.)
        swaps=randomization(p)
        self.assertEqual(len(swaps),128)
        self.assertAlmostEqual(swaps[0]['scale'],p.solve()['theta'],places=5)
        self.assertAlmostEqual(p.difference('sky')['h']@p.x,1.)
        self.assertAlmostEqual(p.difference('sky')['h']@n[:,0],0.,places=5)
        with self.assertRaises(ValueError): p.solve('free')

    def test_injection_and_allocation(self):
        e,l=fixture()
        results=run(e+l,batches=3,draws=5)
        self.assertEqual(results[0]['n'],15)
        self.assertAlmostEqual(results[0]['rms'],results[1]['rms'],places=4)
        s,trials=evaluate(e+l)
        self.assertEqual(len(trials),221)
        self.assertLessEqual(s['best_sigma'],s['uniform_sigma'])
        self.assertAlmostEqual(s['current_sigma'],Panel(e+l).solve()['se'],places=4)
