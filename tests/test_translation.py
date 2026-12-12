"""A pure change of the time origin must not change the fitted profile."""
import unittest
import numpy as np
from local_clock import retime,aggregate
from physical import DAY
from timing import estimate
from field import PAIRS


class LocalTest(unittest.TestCase):
    def test_shift_across_mask_edges(self):
        width=.28
        def profile(u): return np.maximum(0.,1.-abs(u)/.45)
        # Samples beside each hard threshold, plus an asymmetric disturbance.
        x=np.sort(np.r_[np.linspace(-1.275,1.28,36),-.66002,.84996])
        y=1.-.26*profile(x)+.006*np.cos(13*x)
        err=np.ones_like(x)*.001
        v=x*width*DAY
        base=retime((v,y,err),profile,width)
        for delta in [-12.,-3.8,-.0013,0.,.0021,3.8,29.]:
            a=retime((v+delta,y,err),profile,width)
            for m in 'ab':
                self.assertAlmostEqual(a[m+'_s']-base[m+'_s'],delta,places=6)
                self.assertAlmostEqual(a['s'+m+'_s'],base['s'+m+'_s'],places=7)

    def test_weight_invariance(self):
        rows=[]
        for k in [PAIRS[0]['near'],PAIRS[0]['far']]:
            for j,t in enumerate([3750.,3751.,3754.,3758.,3763.]):
                rows.append(dict(kic=k,kind='P',window='T010',bkjd=t,
                     a_s=2.*j*j+5,b_s=-j*j-7,sa_s=1.,sb_s=1.2))
        base=aggregate(rows)
        def shift(r):
            d=3.8+.002*(r['bkjd']-3750.)
            return dict(r,a_s=r['a_s']+d,b_s=r['b_s']+d)
        new=aggregate(list(map(shift,rows)))
        self.assertEqual(len(base),2)
        for a,b in zip(base,new):
            for m in 'ab':
                self.assertAlmostEqual(a['s'+m+'_s'],b['s'+m+'_s'],places=10)
                self.assertAlmostEqual(b[m+'_s']-a[m+'_s'],3.8+.002*(a['bkjd']-3750.),places=10)
