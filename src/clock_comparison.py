"""Offset check on rounded data and separate single-clock rate demonstration.

The input is the C subset of von Essen et al. (2020) Table 1. This does
not use their individual 405 times. Use our sample to check the rank of
an affine clock-rate column in a joint fit with free stellar ephemerides.
"""
import numpy as np
from scipy.stats import chi2
from scipy.optimize import minimize_scalar
from catalog import ROOT,read,write
from field import OBS,OUT,DAY,SIM,vec
from projection import basis,onehot

DATA=ROOT/'data/verification/von_essen.csv'
SUMMARY=OUT/'tess_clock_comparison.csv'
INFLUENCE=OUT/'tess_clock_influence.csv'
RATE=SIM/'tess_rate_alias.csv'


def pooled(y,V):
    x=np.ones_like(y)
    w=np.linalg.solve(V,x)
    s=w.sum()**-.5
    m=w@y/w.sum()
    Q=(y-m)@np.linalg.solve(V,y-m)
    # Restricted log likelihood of all independent contrasts.
    val=.5*(np.linalg.slogdet(V)[1]+np.log(w.sum())+Q)
    return m,s,Q,w/w.sum(),val


def check():
    t=read(DATA)
    key=vec(t,'tic',str)
    y=vec(t,'offset_s')
    s=vec(t,'sigma_s')
    n=len(t)
    if n!=12 or len(set(key))!=8:raise ValueError('expected C observations only')
    V=np.diag(s*s)
    m,a,q,w,_=pooled(y,V)
    summary=[]
    def add(name,C,param):
        mu,sd,chi,wt,_=pooled(y,C)
        summary.append(dict(model=name,events=n,binaries=len(set(key)),shift_s=mu,formal_s=sd,
            subtract_two_s=mu-2.,chi2=chi,dof=n-1,nominal_upper=chi2.sf(chi,n-1),
            noise_scale_or_added_s=param,max_weight=max(wt)))
    add('quoted',V,1.)
    add('rescale',V*q/(n-1),np.sqrt(q/(n-1)))
    ids=onehot(key)
    for name,Z in [('extra_per_comparison',np.eye(len(y))),('extra_per_source',ids)]:
        def cov(tau):return V+tau*tau*(Z@Z.T)
        sol=minimize_scalar(lambda x:pooled(y,cov(x))[-1],bounds=(0.,250.),method='bounded')
        if not sol.success:raise ValueError('random effects')
        add(name,cov(sol.x),sol.x)
    def without(mask):
        return pooled(y[~mask],V[np.ix_(~mask,~mask)])[0]
    influence=[dict(tic=k,night=d['night'],weight=w[i],chi2_contribution=((y[i]-m)/s[i])**2,
                    without_event_s=without(np.arange(n)==i),without_tic_s=without(key==k))
               for i,(k,d) in enumerate(zip(key,t,strict=True))]
    np.testing.assert_allclose([m,a],[w@y,np.linalg.norm(w*s)],rtol=2.e-11)
    write(SUMMARY,summary)
    write(INFLUENCE,influence)
    print('Two largest contributions',sorted(vec(influence,'chi2_contribution'))[-2:])
    print('Leave one measurement',min(vec(influence,'without_event_s')),max(vec(influence,'without_event_s')))
    print('Leave one source',min(vec(influence,'without_tic_s')),max(vec(influence,'without_tic_s')))
    for r in summary:print(r['model'],r['shift_s'],r['formal_s'],r['chi2'],r['nominal_upper'])


def alias():
    # All source epochs and periods are free in a single-instrument sample.
    tab=[q for q in read(OBS/'times.csv') if q['kind']=='P' and q['window'][0]=='T']
    k=vec(tab,'kic',str)
    t=vec(tab,'bkjd')
    ns=vec(tab,'cycle')
    mat=onehot(k)
    epoch=ns-mat@((mat.T@ns)/mat.sum(0))
    z=np.column_stack((mat,mat*epoch[:,None]))
    x=t-t.mean()
    rows=[]
    for method in 'ab':
        sigma=vec(tab,'s'+method+'_s')
        y=vec(tab,method+'_s')
        U=basis(z/sigma[:,None])
        def res(u):
            w=u/sigma
            return w-U@(U.T@w)
        r=res(y)
        rank=basis(np.column_stack((z,x))/sigma[:,None]).shape[1]
        if rank!=U.shape[1]:
            raise ValueError('clock differentiated against free periods')
        for rate in (.009,.2,.4,.6,.8,1.,2.,3.,4.,5.):
            effect=res(y+rate*x)-r
            # If measured dates including their noise are the regressors, the
            # remaining signal merely rescales their own residuals.
            raw=res(y+rate*(x+y/DAY))
            err=raw-(1+rate/DAY)*r
            if max(abs(effect*sigma))>1.e-7 or max(abs(err*sigma))>1.e-7:
                raise ValueError('rate is not absorbed')
            rows.append(dict(method=method,n=len(t),binaries=len(set(k)),rate_s_per_day=rate,
                 rank=U.shape[1],rank_with_rate=rank,unprojected_range_s=rate*np.ptp(t),
                 calculated_residual_change_s=max(abs(effect*sigma)),
                 relative_scatter_change=np.linalg.norm(raw)/np.linalg.norm(r)-1.,
                 rate_over_seconds_per_day=rate/DAY,identity_residual_s=max(abs(err*sigma))))
    write(RATE,rows)
    print('Single-clock data',len(tab),len(set(k)),max(vec(rows,'calculated_residual_change_s')))


if __name__=='__main__':check();alias()
