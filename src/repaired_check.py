"""Post-disclosure versions of the survey estimates, from observed timings only."""
import os
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from collections import Counter
import numpy as np
from catalog import read,write
from field import OBS,OUT,Panel,vec
from inference import randomization
from local_clock import REFERENCE,aggregate
from global_reflection import TIMES as GLOBAL
from projection import onehot,fit,nuisance

KEYS=('kic','kind','cycle','window')


def reductions():
    # Explicit intersection. Equal row counts do not establish equal support.
    key=lambda r:tuple(r[k] for k in KEYS)
    local={key(r):r for r in read(REFERENCE)}
    best={key(r):r for r in read(GLOBAL) if r['flag']=='ok'}
    common=sorted(local.keys()&best.keys())
    rows=[]
    for l in common:
        r=local[l]
        rows.append(dict(r,b_s=best[l]['b_s'],sb_s=best[l]['sb_s']))
    print('local/global overlap',len(common),'of',len(local),len(best),flush=True)
    clean=aggregate([local[k] for k in common])
    return (('local_A',clean,'a'),('local_B',clean,'b'),('exhaustive_B',aggregate(rows),'b'))


def within_cell(p):
    # Add a per-window clock rate, including the corresponding direction
    # dependence. Center times inside each cell to reduce ill-conditioning.
    w=onehot(p.window)
    t=p.t-w@((w.T@p.t)/w.sum(axis=0))
    d=p.dir-np.mean(p.dir,axis=0)
    a=w*t[:,None]
    return fit(p.x,p.y,np.column_stack([p.z(),a]+[a*v[:,None] for v in d.T]),p.sigma)


def run():
    results=[];swaps=[]
    for label,rows,method in reductions():
        p=Panel(rows,method=method)
        perm=randomization(p)
        orig=abs(perm[0]['signed_score'])
        swaps.append(dict(estimator=label,n=len(perm),ge=sum(abs(q['signed_score'])>=orig for q in perm),
                          score=perm[0]['signed_score']))
        fits={'ephemeris':p.solve('ephemeris'),'joint':p.solve(),'far_minus_near':p.difference('sky'),
              'extra_rates':within_cell(p),'distance_slope':p.solve(override=p.tau*p.star('d50'))}
        for name,which in [('primary',p.kind=='P'),('secondary',p.kind=='S'),
                 ('kepler',p.mission=='K'),('tess',p.mission=='T'),('strict_DR3_bins',p.pair!=1)]:
            alt=Panel([r for r,keep in zip(rows,which,strict=True) if keep],stars=p.stars,method=method)
            fits[name]=alt.solve()
        for name,r in fits.items():
            results.append(dict(estimator=label,fit=name,n=r.get('n_diff',r['dof']+r['rank']+1),
               theta=r['theta'],units='A0/kpc' if name=='distance_slope' else 'model',
               formal_se=r['se'],chi2=r['chi2'],dof=r['dof'],retained=r['retained']))
            if name in ('joint','far_minus_near','extra_rates','strict_DR3_bins'):
                print(label,name,np.round([r['theta'],r['se'],r['chi2'],r['dof']],2),flush=True)
    write(OUT/'alternative_estimators.csv',results)
    write(OUT/'alternative_shuffles.csv',swaps)


if __name__=='__main__':run()
