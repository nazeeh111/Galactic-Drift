import unittest
import numpy as np
from scipy.stats import chi2
from catalog import read
from field import Panel,OBS,OUT,IDS,vec
from correlated import PATH,project,covariances,conditional,likelihood
from dr3_validation import controls,TARGETS,STARS,new_rows,ValidationPanel
from past_pairs import CHECKS
from temporal_calendar import REPORT,SEARCH,future_information
from projection import fit


class Predictions(unittest.TestCase):
    def test_conditioning_excludes_reserved(self):
        self.assertFalse(set(TARGETS)&set(IDS))
        self.assertEqual({r['kic'] for r in read(STARS)},set(TARGETS))
        early=controls()
        self.assertEqual(len(early),608)
        self.assertFalse(set(TARGETS)&{q['kic'] for q in early})
        self.assertEqual(len(set(r['kic'] for r in early)),12)
        first=[dict(kic=k,kind='P',window='K02',bkjd=111.,a_s=1.,sa_s=1.,global_flag='missing')
               for k in TARGETS]
        kept=new_rows(first,'a')
        self.assertEqual(len(kept),2)
        self.assertEqual(new_rows(first,'g'),[])
        for q in kept:self.assertFalse('g_s' in q)

    def test_derivative(self):
        rng=np.random.default_rng(172203)
        m=rng.normal(size=(17,5))
        matrices=[np.eye(len(m)),m@m.T]
        y=rng.normal(size=17)
        a=np.array([.12,.29])
        val,g=likelihood(a,matrices,y)
        for i in (0,1):
            e=1.e-5*np.eye(2)[i]
            der=(likelihood(a+e,matrices,y)[0]-likelihood(a-e,matrices,y)[0])/(2.e-5)
            self.assertAlmostEqual(g[i],der,places=6)

    def test_schur(self):
        # Cross-period noise and previously unconstrained calibration columns.
        rng=np.random.default_rng(170922)
        rows=40;k=17
        v=rng.normal(size=(rows,9))
        C=v@v.T+np.eye(rows)
        z=np.column_stack((np.ones(rows),np.arange(rows),np.arange(rows)>=k))
        x=rng.normal(size=rows)
        info,m,null,delta,S=future_information(z,x,C,k)
        from dr3_validation import contrasts
        R=contrasts(m,null)
        self.assertEqual(R.shape,(rows-k-1,rows-k))
        y=R@delta
        s=(info+y@np.linalg.solve(R@S@R.T,y))**-.5
        gold=fit(x,np.zeros(rows),z,C)
        self.assertAlmostEqual(s,gold['se'],places=9)
        keep=np.arange(rows-k)%2==0
        R=contrasts(m[keep],null)
        y=R@delta[keep]
        s=(info+y@np.linalg.solve(R@S[np.ix_(keep,keep)]@R.T,y))**-.5
        j=np.r_[np.ones(k,bool),keep]
        gold=fit(x[j],np.zeros(sum(j)),z[j],C[np.ix_(j,j)])
        self.assertAlmostEqual(s,gold['se'],places=9)

    def test_conditional_replay(self):
        data=read(OBS/'matched.csv')
        early=[q for q in data if q['split']!='test']
        late=[q for q in data if q['split']=='test']
        p=Panel(early+late)
        H,c=project(p,len(early))
        self.assertEqual((c,len(H)),(357,545))
        self.assertEqual(np.max(abs(H[:c,len(early):])),0.)
        R=[H@k@H.T for k in covariances(p)]
        Y=H@np.column_stack((p.y,p.x))
        for q in read(PATH):
            if q['method']!='a':continue
            s=[float(q[name]) for name in ('white_factor','curvature_s','common_s','opposite_s')]
            a,b=conditional(sum(v**2*r for v,r in zip(s,R)),c,Y)
            np.testing.assert_allclose([a['chi'],b['chi'],(a['info']+b['info'])**-.5],
                [float(q['early_chi2']),float(q['late_chi2']),float(q['se'])],rtol=5.e-6)
            if q['model']=='quoted':self.assertAlmostEqual(b['chi'],7742.51269,places=3)

    def test_all_pairs(self):
        base=read(CHECKS)
        self.assertEqual(len(base),84)
        self.assertEqual(sum(q['verdict']=='no_contrast' for q in base),12)
        for q in base:
            if int(q['dof'])>0:
                self.assertEqual(q['verdict'],'misfit')
                self.assertLess(chi2.sf(float(q['chi2']),int(q['dof'])),.01)
        models=read(OUT/'temporal_pairs.csv')
        self.assertEqual(len(models),54)
        for q in models:
            if q['model']!='quoted':continue
            ref=next(u for u in base if u['pair']==q['pair'] and u['reduction']==q['method'] and u['model']=='sky')
            self.assertEqual(q['late_rank'],ref['dof'])
            np.testing.assert_allclose(float(q['late_chi2']),float(ref['chi2']),rtol=2.e-6)

    def test_temporal_calendar(self):
        grid=read(SEARCH)
        self.assertEqual(len(grid),880)
        for line in read(REPORT):
            sel=[q for q in grid if q['model']==line['model']]
            for k,name in [('1','one'),('4','four')]:
                sub=[q for q in sel if q['count']==k]
                self.assertEqual(len(sub),10 if k=='1' else 210)
                self.assertLess(np.ptp(vec(sub,'hours')),1.e-6)
                best=min(sub,key=lambda q:float(q['se']))
                self.assertEqual(line[name],best['years'])
                self.assertEqual(line[name+'_se'],best['se'])
            self.assertLessEqual(float(line['four_se']),float(line['uniform_se']))
            if line['model']=='activity':
                self.assertGreater(float(line['four_se']),4500.)
                self.assertLess(float(line['gain']),.02)
