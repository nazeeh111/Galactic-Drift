"""Pixel-footprint, epoch, common covariance and independent-clock diagnostics."""
from collections import Counter
import unittest
import numpy as np
from catalog import read
from field import OBS,OUT,vec,DAY
from ffi_cut import PRODUCTS,DATA,EVENTS,CHECK
from ffi_timing import RESULT,HISTORY,FORECAST,STARS,TIMES,key,cov
from ffi_interpret import CHECKS,CONTRASTS
from tess_reference import predict
from timing import coverage


class Images(unittest.TestCase):
    def test_footprint(self):
        products=read(PRODUCTS)
        self.assertEqual(len(products),38)
        excluded={(r['kic'],int(r['sector'])) for r in products if r['status']!='usable'}
        self.assertEqual(excluded,{('4847832',15),('4847832',74),('4847832',75),('9284741',54)})
        for r in products:
            k=r['kic']
            x,y=[int(r[v]) for v in ('column','row')]
            ok=45<=x+3 and x+7<=2092 and 1<=y+3 and y+7<=2048
            self.assertEqual(ok,r['status']=='usable')
            self.assertEqual(ok,int(r['n_zero_and_finite'])>0)
        sample=read(DATA)
        self.assertEqual(len(sample),13683)
        self.assertTrue(all((r['kic'],int(r['sector'])) not in excluded for r in sample))
        self.assertEqual(len(set((r['kic'],r['ffi']) for r in sample)),len(sample))
        counts=Counter((key(r),r['sector']) for r in sample)
        for r in read(EVENTS):
            self.assertEqual(int(r['n']),counts[key(r),r['sector']])

    def test_corrected_time(self):
        data=read(DATA)
        dates={key(r):float(r['bjd_tdb'])-2457000. for r in read(FORECAST)}
        np.testing.assert_allclose((vec(data,'btjd')-vec(data,'delivered_btjd'))*DAY,
                                   vec(data,'change_s'),atol=2.e-7,rtol=0.)
        np.testing.assert_allclose(vec(data,'dt_s'),
                       (vec(data,'btjd')-np.array([dates[key(r)] for r in data]))*DAY,atol=2.e-7,rtol=0.)
        self.assertGreater(max(abs(vec(data,'change_s'))),50.)
        self.assertLess(max(abs(vec(data,'satellite_s'))),1.5)
        self.assertEqual(len(read(CHECK)),5)
        self.assertLess(max(vec(read(CHECK),'coarse_satellite_err_s')),5.e-5)

    def test_ephemeris_and_errors(self):
        old=read(TIMES)
        obs=read(RESULT)
        ephem=read(FORECAST)
        self.assertEqual(len(ephem),1115)
        self.assertEqual(len(obs),94)
        self.assertEqual(sum(r['a_flag']=='ok' for r in obs),67)
        self.assertEqual(sum(r['b_flag']=='ok' for r in obs),69)
        self.assertEqual(sum(r['a_flag']==r['b_flag']=='ok' for r in obs),67)
        for k in STARS:
            part=[z for z in obs if z['kic']==k and z['a_flag']=='ok']
            base=[z for z in old if z['kic']==k]
            c=cov(part,base,'a')
            self.assertGreater(min(np.linalg.eigvalsh(c)),0.)
            np.testing.assert_allclose(np.diag(c),vec(part,'sa_s')**2+vec(part,'kepler_se_s')**2)
            for kind in 'PS':
                new=list(predict(k,kind))
                expected=[r for r in ephem if r['kic']==k and r['kind']==kind]
                for name in ('bjd_tdb','kepler_se_s','response_s_per_A0','model_s'):
                    np.testing.assert_allclose(vec(new,name),vec(expected,name),atol=1.e-9,rtol=0.)

    def test_angular_alias(self):
        for r in read(CONTRASTS):
            if r['model']=='intrinsic' or (r['model']=='sector_sky' and int(r['synchronous'])):
                self.assertEqual(r['scale'],'alias')
                self.assertEqual(float(r['remaining_fraction']),0.)
        results=[r for r in read(HISTORY) if r['kic']=='9284741' and r['stream']=='PS']
        a={r['clock']:r for r in results if r['method']=='a'}
        self.assertLess(float(a['absolute']['estimate_s']),-120.)
        self.assertGreater(float(a['offset_rate']['formal_s']),1000.)
        self.assertGreater(float(a['offset']['formal_s']),3*float(a['absolute']['formal_s']))
        self.assertEqual(int(sum(vec(read(CHECKS),'science_sectors'))),34)
