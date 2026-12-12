"""Retrospective held-pair diagnostics for the revised timing reductions.

This is NOT an untouched test. All these data were accessible for estimator
development. Test the prediction algorithm and check whether fitting extra
source curvature would rescue a diagonal noise model across missions.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.stats import chi2
from catalog import read,write
from field import Panel,PAIRS,OUT,OBS
from local_clock import REFERENCE,aggregate
from global_reflection import TIMES
from moment import OBSERVED,block
from forward import identity
from projection import basis
from holdout import factor
from dr3_validation import conditional

CHECKS=OUT/'pair_predictions.csv'


def panels():
    old=read(OBS/'matched.csv')
    local=read(REFERENCE)
    new=aggregate(local)
    third=block(read(OBSERVED))
    lookup={identity(r):r for r in read(TIMES) if r['flag']=='ok'}
    global_b=aggregate([dict(q,b_s=lookup[identity(q)]['b_s'],sb_s=lookup[identity(q)]['sb_s'])
                        for q in local if identity(q) in lookup])
    return [('original_A',old,'a'),('original_B',old,'b'),('local_A',new,'a'),
            ('local_B',new,'b'),('global_B',global_b,'b'),('moment_C',third,'a')]


def null_residual(z,y,s):
    u=basis(z/s[:,None])
    a=y/s
    e=a-u@(u.T@a)
    return e@e,len(y)-u.shape[1]


def compare(p,s,mode):
    # Preserve the design for all clocks, even those observed only in held data.
    z=p.z(mode)
    b,root,null=factor(z[:s],p.sigma[:s])
    beta=b@np.column_stack((p.y[:s],p.x[:s]))
    R,pred,delta,cov,q=conditional(p,z,beta,root,null,s)
    if q is None:return None
    # Check the sequential score by an independent full-minus-restricted
    # likelihood calculation, including the lost dimensions.
    c0,d0=null_residual(z[:s],p.y[:s],p.sigma[:s])
    c1,d1=null_residual(z,p.y,p.sigma)
    np.testing.assert_allclose(c1-c0,q['chi'],atol=2.e-4,rtol=3.e-6)
    if d1-d0!=len(R):raise ValueError('conditional rank')
    if mode=='free':
        if np.linalg.norm(R@delta)>1.e-8:raise ValueError('intrinsic alias')
        q.update(scale=None,se=None)
    return q


def run():
    rows=[]
    for label,table,method in panels():
        for pair in PAIRS:
            def test(r):
                return r['kic'] in (pair['near'],pair['far']) and r['window'][0]=='T'
            early=[q for q in table if not test(q)]
            late=[q for q in table if test(q)]
            p=Panel(early+late,method=method)
            for mode in ('sky','free'):
                rec=dict(reduction=label,pair=pair['pair'],near=pair['near'],far=pair['far'],
                         model=mode,train=len(early),late=len(late))
                q=compare(p,len(early),mode) if late else None
                if q is None:
                    rows.append(dict(rec,dof=0,chi2='',nominal_p='',verdict='no_contrast',scale='',se=''))
                    continue
                prob=chi2.sf(q['chi'],q['dof'])
                rows.append(dict(rec,dof=q['dof'],chi2=q['chi'],nominal_p=prob,
                    verdict='misfit' if prob<.01 else 'no_rejection',
                    scale='' if q['scale'] is None else q['scale'],
                    se='' if q['se'] is None else q['se']))
        for mode in ('sky','free'):
            sel=[q for q in rows if q['reduction']==label and q['model']==mode and q['dof']]
            print(label,mode,'testable',len(sel),'misfit',sum(r['verdict']=='misfit' for r in sel),
                  'chi2/dof',[round(q['chi2']/q['dof'],2) for q in sel],flush=True)
    write(CHECKS,rows)


if __name__=='__main__':run()
