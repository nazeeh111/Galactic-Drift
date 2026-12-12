import unittest
from field import OUT,read,IDS,PAIRS


class VisitChecks(unittest.TestCase):
    def test_slot_margins(self):
        rows=read(OUT/'visit_risk.csv')
        self.assertEqual(len(rows),280)
        self.assertEqual(sum(r['selected']=='1' for r in rows),112)
        self.assertEqual(sum(r['uniform']=='1' for r in rows),112)
        for q in rows:
            worst=max(abs(float(q[k])) for k in ('a_line_s','b_line_s','a_quadratic_s','b_quadratic_s'))
            self.assertAlmostEqual(float(q['worst_polynomial_s']),worst)
            w=float(q['width_s'])
            self.assertAlmostEqual(float(q['exposure_block_h'])*3600.,2.7*w)
            self.assertEqual(int(q['complete_all_polynomials']),int(worst<=.85*w))
            self.assertEqual(int(q['baseline_all_polynomials']),int(worst<=.50*w))
            self.assertEqual(bool(q['orbit_s']),q['kic']=='3335816')
        self.assertEqual({r['kic'] for r in rows if r['complete_all_polynomials']=='0'},{'3335816'})
        target=next(q for q in rows if (q['kic'],q['kind'],q['year'])==('3335816','P','2036'))
        for col,hours in [('a_line_s',.58),('a_quadratic_s',9.78),('orbit_s',2.72)]:
            self.assertAlmostEqual(float(target[col])/3600.,hours,places=2)

    def test_lost_coverage(self):
        rows=read(OUT/'visit_losses.csv')
        self.assertEqual(len(rows),1+len(IDS)+len(PAIRS))
        reference=read(OUT/'nonoverlap_comparison.csv')[0]
        self.assertAlmostEqual(float(rows[0]['sigma_best']),float(reference['best_sigma']),places=6)
        for row in rows:
            self.assertEqual(row['best_years'],reference['best_years'])
            self.assertEqual(row['best_single'],reference['single_year'])
            self.assertEqual(int(row['surviving']),112-8*len(row['missing'].split()))
            self.assertGreaterEqual(float(row['sigma_best']),float(rows[0]['sigma_best']))
            self.assertLess(float(row['sigma_planned']),float(row['sigma_uniform']))
        poorest=max(rows,key=lambda r:float(r['sigma_planned']))
        self.assertEqual(poorest['missing'],'10480952 9837578')
