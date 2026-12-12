import unittest
import numpy as np
from catalog import read
from field import vec
from clock_comparison import DATA, SUMMARY, INFLUENCE, RATE
from shape_test import PRED,SCORE,LOCK,PUBLIC,labels
from blind import digest


class ClockReference(unittest.TestCase):
    def test_offset(self):
        data=read(DATA)
        self.assertEqual(len(data),12)
        self.assertEqual(len(set(r['tic'] for r in data)),8)
        y,s=vec(data,'offset_s'),vec(data,'sigma_s')
        w=1./s**2
        m=w@y/w.sum()
        self.assertAlmostEqual(m,5.86573681,places=7)
        self.assertAlmostEqual(w.sum()**-.5,2.52865039,places=7)
        self.assertAlmostEqual(((y-m)**2*w).sum(),85.998348,places=5)
        q=read(SUMMARY)[0]
        self.assertAlmostEqual(m,float(q['shift_s']))
        self.assertAlmostEqual(m-2.,float(q['subtract_two_s']))
        infl=read(INFLUENCE)
        self.assertAlmostEqual(sum(vec(infl,'weight')),1.)
        self.assertAlmostEqual(sum(vec(infl,'chi2_contribution')),float(q['chi2']))
        self.assertLess(min(vec(infl,'without_tic_s')),-12.)
        self.assertGreater(max(vec(infl,'without_tic_s')),11.)

    def test_rate(self):
        cases=read(RATE)
        self.assertEqual(len(cases),20)
        for q in cases:
            self.assertEqual((int(q['n']),int(q['binaries']),int(q['rank'])),(630,13,26))
            self.assertEqual(q['rank'],q['rank_with_rate'])
            self.assertLess(float(q['calculated_residual_change_s']),1.e-7)
            self.assertAlmostEqual(float(q['relative_scatter_change']),float(q['rate_s_per_day'])/86400,places=12)


class ShapeChallenge(unittest.TestCase):
    def test_signed_failures(self):
        key=PUBLIC.read_bytes()
        self.assertEqual(digest(key),LOCK.read_text().strip())
        mapping,sign=labels(key)
        self.assertEqual(sign,-1)
        self.assertEqual(len(read(PRED)),21)
        for q,r in zip(read(PRED),read(SCORE),strict=True):
            self.assertTrue(all(q[c]==r[c] for c in q))
            name=mapping[r['tag']]
            self.assertEqual(name,r['case'])
            truth=sign if name in ('field','color','residual') else 0
            self.assertEqual(int(r['truth']),truth)
            for key in ('fixed','refit'):
                passed=abs(float(r[key])-truth)<(.10 if truth else .02)
                self.assertEqual(r[key+'_check'],'pass' if passed else 'fail')
                if name in ('clock','blank'):
                    self.assertLess(abs(float(r[key])),1.e-6)
                if name=='offsets':self.assertFalse(passed)
                if name in ('field','color','residual'):
                    self.assertEqual(passed,r['method']!='b')
        rows={(q['case'],q['method']):q for q in read(SCORE)}
        for k in ('fixed','refit'):
            self.assertTrue(float(rows['field','b'][k])>0)
            self.assertTrue(float(rows['residual','b'][k])<0)
        self.assertEqual(rows['affine','a']['refit_check'],'fail')
        self.assertEqual(rows['affine','c']['refit_check'],'pass')
