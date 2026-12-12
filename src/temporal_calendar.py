"""Uniform and optimal visits assuming the fitted covariance persists.

This is a sensitivity calculation with fixed hyperparameters. It does not
propose that an empirically fitted process is known to persist for a decade.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from itertools import combinations
import numpy as np
from field import Panel,OBS,OUT,BASE,DAY,DECADE,vec
from scipy.linalg import qr
from holdout import factor
from dr3_validation import contrasts
from correlated import PATH,covariances
from catalog import read,write
from schedule import YEARS,UNIFORM

SEARCH=OUT/'temporal_schedule_search.csv'
REPORT=OUT/'temporal_schedule.csv'


def design():
    old=read(OBS/'matched.csv')
    future=[]
    for q in read(OUT/'nonoverlap.csv'):
        t=(float(q['bkjd'])-BASE)*DAY/DECADE
        future.append(dict(q,second=t**2,a_s=0.,sa_s=1.))
    if len(future)!=280:raise ValueError('lost visit')
    panel=Panel(old+future)
    return panel,len(old),vec(future,'year',int),vec(future,'hours')


def future_information(z,x,cov,n):
    # Schur complement for correlated future and historical delays, followed
    # by integrating uncertainty in the identifiable historical ephemerides.
    L=np.linalg.cholesky(cov[:n,:n])
    wh=np.linalg.solve(L,np.column_stack((z[:n],x[:n],cov[:n,n:])))
    zw=wh[:,:z.shape[1]]
    xw=wh[:,z.shape[1]]
    t=wh[:,z.shape[1]+1:].T
    zz=z[n:]-t@zw
    xx=x[n:]-t@xw
    b,root,null=factor(zw,np.ones(n))
    r=xw-zw@(b@xw)
    u=zz@root
    C=cov[n:,n:]-t@t.T+u@u.T
    return r@r,zz,null,xx-zz@(b@xw),C


def forecast(p,n,years,hours,config):
    C=np.diag(p.sigma**2)
    C[:n,:n]*=float(config['white_factor'])**2
    for name,m in zip(('curvature_s','common_s','opposite_s'),covariances(p)[1:]):
        C+=float(config[name])**2*m
    z=p.z()
    prior,Z,null,y,S=future_information(z,p.x,C,n)
    np.testing.assert_allclose(prior**-.5,float(config['se']),rtol=2.e-5)
    def sigma(use):
        keep=np.isin(years,use)
        R=contrasts(Z[keep],null)
        v=R@y[keep]
        inc=v@np.linalg.solve(R@S[np.ix_(keep,keep)]@R.T,v)
        return (prior+inc)**-.5
    def direct(use):
        idx=np.r_[np.ones(n,bool),np.isin(years,use)]
        # A direct full whitening and pivoted QR check avoids depending on the
        # SVD used by the conditional calculation. Remove empty year columns.
        L=np.linalg.cholesky(C[np.ix_(idx,idx)])
        u=np.linalg.solve(L,np.column_stack((z[idx],p.x[idx])))
        mat,target=u[:,:-1],u[:,-1]
        d=np.linalg.norm(mat,axis=0)
        q,r,perm=qr(mat[:,d>0]/d[d>0],mode='economic',pivoting=True)
        rank=int(np.sum(np.abs(r.diagonal())>1.e-11))
        h=q[:,:rank]
        return 1./np.linalg.norm(target-h@(h.T@target))
    grid=[]
    for k in (1,4):
        for use in combinations(YEARS,k):
            grid.append(dict(model=config['model'],count=k,years=' '.join(map(str,use)),
                         hours=sum(hours[np.isin(years,use)]),se=sigma(use)))
    single=min((r for r in grid if r['count']==1),key=lambda q:q['se'])
    best=min((r for r in grid if r['count']==4),key=lambda q:q['se'])
    comp=sigma(UNIFORM)
    original=sigma([2027,2028,2035,2036])
    for r in (single,best):
        np.testing.assert_allclose(r['se'],direct([int(a) for a in r['years'].split()]),rtol=2.e-5)
    np.testing.assert_allclose(comp,direct(UNIFORM),rtol=2.e-5)
    np.testing.assert_allclose([q['hours'] for q in grid if q['count']==4],best['hours'])
    result=dict(model=config['model'],old_se=prior**-.5,one=single['years'],one_se=single['se'],
       four=best['years'],four_se=best['se'],hours=best['hours'],uniform_se=comp,
       gain=1.-best['se']/comp,original_se=original)
    return result,grid


def run():
    design_args=design()
    estimates=[];cases=[]
    for q in read(PATH):
        if q['method']!='a' or q['model']=='combined':continue
        summary,items=forecast(*design_args,q)
        estimates.append(summary)
        cases+=items
        print(summary,flush=True)
    ref=read(OUT/'nonoverlap_comparison.csv')[0]
    np.testing.assert_allclose([estimates[0][k] for k in ['one_se','four_se','uniform_se']],
                               [float(ref[k]) for k in ['single_sigma','best_sigma','uniform_sigma']],rtol=2.e-5)
    write(SEARCH,cases)
    write(REPORT,estimates)


if __name__=='__main__':run()
