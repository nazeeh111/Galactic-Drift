"""Confirm plotted scales, additional schedule constraints and flux-shift polarity."""
import unittest
import numpy as np

from catalog import read
from field import vec,OUT,OBS,SIM,Panel,IDS
from forecast_figures import HIST,BINS,STARS,SOLAR
from coobserve import parallel,groups
from extract import metadata
from forward import flux_delta
from scan_disk import NODES
from calibration_span import INPUT,CAL


class MeasuredForecast(unittest.TestCase):
    def test_histogram_resolution(self):
        bins=read(BINS)
        for h in read(HIST):
            values=[q for q in bins if q['threshold']==h['threshold']]
            self.assertEqual(len(values),20)
            # Independent interval-moment calculation, ignoring the outline
            # and the two dashed lines, which have their own statistic.
            x,y,p=[vec(values,k) for k in ('lo_s','hi_s','height_px')]
            p=p/p.sum()
            mu=p@((x+y)/2)
            spread=np.sqrt(p@((x**2+x*y+y**2)/3)-mu**2)
            self.assertAlmostEqual(spread,float(h['histogram_sd_s']),places=11)
            self.assertTrue(.34<spread<.36)
            self.assertTrue(.34<float(h['dash_half_spacing_s'])<.36)

    def test_source_markers(self):
        q=next(a for a in read(STARS) if a['term']=='quad_tide_s')
        self.assertEqual((int(q['encoded']),int(q['below_100ms'])),(705,215))
        self.assertEqual(int(q['upper_count']),215+(728-705))
        self.assertLess(float(q['worst_period_fractional_error']),2.e-11)
        r=next(a for a in read(SOLAR) if a['term']=='tide_s')
        self.assertAlmostEqual(float(r['green_s']),float(q['green_s']),places=7)
        self.assertAlmostEqual(float(r['plot_cross_100ms_days']),26.578,places=3)
        self.assertGreater(float(r['plot_over_model']),12.)

    def test_physical_shift(self):
        # Increasing mid-eclipse time raises the sampled ingress flux and
        # lowers egress flux while the clock error leaves the flux untouched.
        u=np.linspace(-1.,1.,81)[:,None]+.03*NODES[None,:]
        q=dict(width=1.,radius_ratio=.65,impact_fraction=.25,normalization=1.)
        d=flux_delta(u,q,.000001,.20)
        np.testing.assert_equal(flux_delta(u,q,0.,.20),np.zeros(len(u)))
        self.assertGreater(d[:40].sum(),0.)
        self.assertLess(d[41:].sum(),0.)
        np.testing.assert_allclose(d,flux_delta(u,q,-.000001,.20)[::-1],atol=1.e-13)


class Calibration(unittest.TestCase):
    def test_daily_saturation(self):
        slots=read(INPUT)
        for row in read(CAL):
            if row['span_days']!='1.0':continue
            self.assertEqual(int(row['ties_within_1e_6']),210)
            self.assertAlmostEqual(float(row['optimal_se']),float(row['history_se']),places=5)
            stars=Panel(read(OBS/'matched.csv')).stars
            for group in groups(slots,1.,float(row['boundary_fraction'])):
                self.assertEqual(len(group),len({r['kic'] for r in group}))
                self.assertLessEqual(len(group),4)
                from field import xyz
                a=[stars[r['kic']] for r in group]
                n=xyz(vec(a,'ra'),vec(a,'dec'))
                self.assertEqual(np.linalg.matrix_rank(np.column_stack((np.ones(len(n)),n))),len(n))

    def test_network_budget(self):
        catalogs=read(OUT/'network_comparison.csv')
        self.assertLess(np.ptp(vec(catalogs,'target_hours')),1.e-8)
        best=next(r for r in catalogs if r['span']=='day' and r['arrangement']=='packed')
        times=read(OUT/'network_times.csv')
        self.assertEqual(len(times),280)
        used=[r for r in times if int(r['chosen'])]
        self.assertEqual(len(used),112)
        self.assertAlmostEqual(sum(vec(used,'hours')),float(best['target_hours']),places=7)
        self.assertEqual(parallel(used),int(best['maximum_parallel']))
        for y in range(2027,2037):
            one=[r for r in times if int(r['year'])==y]
            self.assertEqual({(r['kic'],r['kind']) for r in one},{(k,m) for k in IDS for m in 'PS'})
            for r in one:
                ep,period,w,*_=metadata(r['kic'],r['kind'])
                self.assertAlmostEqual(float(r['bkjd']),ep+int(r['cycle'])*period,places=8)
                self.assertEqual(int(float(r['bkjd'])),int(r['day']))
                self.assertAlmostEqual(float(r['hours']),w*24*2.7,places=9)
        self.assertLess(float(best['best_sigma']),float(best['uniform_sigma']))
        self.assertEqual(int(best['surviving_rows']),46)
        summary=read(OUT/'calibration_robust.csv')
        test=[q for q in summary if float(q['minimum_span'])==7.]
        for c in ('original','uniform'):
            optimum=max(float(q['regret']) for q in test if q['choice']=='minimum_worst_regret')
            other=max(float(q['regret']) for q in test if q['choice']==c)
            self.assertLess(optimum,other)
