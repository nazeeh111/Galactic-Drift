"""Checks for the separately locked DR3 sample. Do not relock the observations."""
import unittest
import json
import numpy as np
import gaia_full as gaia
import dr3_validation as trial
import pair_diagnostics as checks
import rematch_blind as blind
import rematch_audit as transfer
from catalog import read
from field import OUT,vec,DAY
from pair_follow import GAP,RECOVERED,NEAR,FAR,GAP_PLAN,PRED


class Astrometry(unittest.TestCase):
    def test_ids_and_covariance(self):
        tab=gaia.verify(read(gaia.AST),read(gaia.ORB))
        self.assertEqual(len(tab),20)
        self.assertEqual(tab[FAR]['source_id'],'2085724084173717888')
        for r in tab.values():
            np.linalg.cholesky(gaia.matrix(r))
        for q in read(gaia.DIFF):
            self.assertAlmostEqual(float(q['gal_sd_ms'])**2+float(q['shk_sd_ms'])**2+
                2*float(q['cov_ms2']),float(q['sum_sd_ms'])**2,places=11)
        r=read(gaia.DIFF)[-1]
        self.assertEqual((r['near'],r['far']),(NEAR,FAR))
        self.assertLess(float(r['gal_ms']),0.)
        self.assertGreater(float(r['shk_ms']),0.)
        self.assertAlmostEqual(float(r['sum_sd_ms']),.15433,places=5)

    def test_correlation_and_key_guard(self):
        table=read(gaia.AST)
        with self.assertRaises(ValueError):
            gaia.matrix(dict(table[0],ra_dec_corr='1.2'))
        with self.assertRaises(ValueError):
            gaia.verify(table[:-1]+table[:1],read(gaia.ORB))
        a,b=read(OUT/'astrometry_covariance.csv')
        self.assertEqual(b['correlation'],'gaia')
        self.assertTrue(float(a['within_star_min'])<float(b['linear'])<float(a['within_star_max']))
        self.assertAlmostEqual(float(b['total_sd']),.023226,places=6)


class NewPair(unittest.TestCase):
    def test_forecast_no_target_leakage(self):
        for q in json.loads(trial.FREEZE.read_text()):
            m=q['method']
            early=read(trial.HERE/f'conditioning_{m}.csv')
            target=[r for r in early if r['kic'] in trial.TARGETS]
            self.assertEqual(len(target),56)
            self.assertTrue(all(r['window'].startswith('K') for r in target))
            self.assertEqual(len(early),664)
            P=np.load(trial.HERE/f'projection_{m}.npy',allow_pickle=False)
            C=np.load(trial.HERE/f'covariance_{m}.npy',allow_pickle=False)
            np.testing.assert_allclose(P@P,P,atol=1.e-9)
            self.assertEqual(round(np.trace(P)),50)
            self.assertEqual(q['contrast_rank'],50)
            v=vec(read(trial.HERE/f'predictions_{m}.csv'),'field_change_s')
            self.assertAlmostEqual(1./np.sqrt(v@np.linalg.pinv(P@C@P)@v),q['extra_se'],places=4)
            self.assertAlmostEqual(np.hypot(1./q['extra_se'],1./q['old_se']),1./q['joint_se'],places=8)

    def test_support(self):
        q=checks.support()
        self.assertEqual(sum(x['planned'] for x in q),248)
        self.assertEqual(sum(x['accepted'] for x in q),109)
        self.assertEqual(sum(x['shape_or_depth'] for x in q),139)
        self.assertEqual(sum(x['coverage_off_plan'] for x in q),30)
        self.assertEqual(sum(x['recentered_shared'] for x in q),137)
        self.assertEqual(sum(x['recentered_added'] for x in q),6)
        self.assertTrue(all(x['min_displacement_widths']>.2 for x in q if x['kic']==FAR))
        self.assertEqual(read(OUT/'pair_noise.csv'),[])
        for row in read(trial.SCORE):
            self.assertEqual((row['decision'],row['rank'],row['scale']),('inconclusive','0',''))
            self.assertFalse(trial.new_rows(read(trial.TESS),row['method']))

    def test_epoch_conversion_and_labels(self):
        self.assertEqual(checks.BRIDGE,2167.)
        for path,n in [(trial.KEPLER,1305),(trial.TESS,109),(RECOVERED,143),(GAP,46)]:
            table=read(path)
            self.assertEqual(len(checks.index(table)),n)
            for m in 'abg':
                r=[q for q in table if q['bjd_'+m]]
                seconds=(vec(r,'bjd_'+m)-2454833.-vec(r,'bkjd'))*DAY
                np.testing.assert_allclose(seconds,vec(r,m+'_s'),rtol=0.,atol=5.e-5)
            self.assertEqual(set(vec(table,'kind',str)),{'P','S'})

    def test_chronology(self):
        rows=checks.chronology()
        self.assertEqual((len(read(GAP_PLAN)),len(read(PRED)),len(rows)),(3,48,12))
        self.assertEqual({r['window'] for r in rows if r['later']==0},{'U3'})
        self.assertTrue(all(r['gap_d']>1. for r in rows))
        u2,u3=[r for r in rows if r['kic']==FAR and r['kind']=='P' and r['method']=='a']
        self.assertEqual((u2['prior'],u2['later']),(54,19))
        self.assertAlmostEqual(u2['frozen_1_mae_s'],14.91,places=2)
        self.assertAlmostEqual(u2['earlier_1_mae_s'],61.70,places=2)
        self.assertAlmostEqual(u3['earlier_1_mae_s'],47.43,places=2)
        self.assertEqual(u3['frozen_1_mae_s'],u3['earlier_1_mae_s'])

    def test_overlapping_orbit(self):
        t=np.arange(0.,5700.,120.)
        np.testing.assert_allclose(checks.light_time(t),checks.light_time(t+9600.),atol=1.e-8)
        data=checks.orbit()
        a={r['model']:r for r in data if (r['sample'],r['kind'],r['method'])==('shared','P','a')}
        self.assertAlmostEqual(a['orbit']['tess_mae_s'],6.594,places=3)
        self.assertGreater(a['opposite']['tess_mae_s'],1600.)
        for r in read(OUT/'orbit_sensitivity.csv'):
            self.assertGreater(float(r['chi2'])/int(r['dof']),5.)


class Transfer(unittest.TestCase):
    def test_post_disclosure(self):
        rows=read(blind.SCORE)
        self.assertEqual(len(rows),20)
        self.assertFalse(read(blind.LOST))
        for q in rows:
            if q['case'] in ('blank','clock'):
                self.assertLess(abs(float(q['refit'])),.00001)
            if q['case']=='offsets':
                self.assertEqual((q['fixed_check'],q['refit_check']),('fail','fail'))
            if q['case']=='field':
                self.assertEqual(q['truth'],'-1')
                self.assertEqual(q['fixed_check']=='pass',q['method']=='a')
                self.assertEqual(q['refit_check']=='pass',(q['method'],q['support'])==('a','prescribed'))
        self.assertEqual(len(blind.records()),7773)
        with self.assertRaises(ValueError):
            blind.assignment(b'wrong assignment')

    def test_decomposition(self):
        detail=read(transfer.DETAIL)
        for q in read(transfer.SUMMARY):
            part=[r for r in detail if all(q[k]==r[k] for k in ('support','case','method'))]
            self.assertEqual(len(part),14)
            for col in ('ideal','timing_error','weight_change'):
                self.assertAlmostEqual(float(q[col]),sum(vec(part,col)),places=6)
            self.assertAlmostEqual(float(q['ideal']),-1. if q['case']=='field' else 0.,places=6)
            self.assertAlmostEqual(float(q['refit']),float(q['fixed'])+float(q['weight_change']),places=6)
