"""Contaminant stress tests on the actual accepted calendar.

The white-noise arm is a check on the estimator. The other arms are
hypothetical distributions, not calibrated occurrence rates for binaries.
"""
import numpy as np
from physical import Q0
from field import CATALOG,Panel,IDS,PAIRS,MEMBER,OBS,SIM,vec,fit,onehot
from confounding import columns
from blind import clock_vector
from catalog import read,write
from projection import basis

def fit_weights(x,z,sd):
    """One contrast per simulated weight realization, with z compressed once."""
    a=z/sd[:,None]; v=x/sd
    b=np.linalg.lstsq(a,v,rcond=1.e-11)[0]
    r=v-a@b
    if np.linalg.norm(r)<1.e-10*np.linalg.norm(v): raise ValueError('alias')
    return r/sd/(r@r),1./np.linalg.norm(r)


def run(rows,batches=64,draws=32):
    p=Panel(rows)
    n=len(rows); N=draws
    t=p.t[:,None]
    rng=np.random.default_rng(898221)
    fields=columns(p)
    clock,sky=clock_vector(p)
    nuisance=p.z()
    z=basis(nuisance)
    zp=basis(np.column_stack([nuisance,fields['logP'],fields['tidal']]))
    idx=np.array([IDS.index(i) for i in p.id])
    signs=np.where(p.kind[:,None]=='P',1.,-1.)
    widx=np.unique(p.window,return_inverse=True)[1]
    count=vec(rows,'n')
    df=np.maximum(count-1,1.)
    magnitude=np.sqrt(np.maximum(p.sigma**2-1,0))
    num=len(IDS)
    periods=np.log(np.array([float(CATALOG[k]['period']) for k in IDS]))
    # A 10-second RMS change at ten years across stars, zero for the sample mean.
    per=periods-periods.mean()
    per=per/np.std(per)*10.
    nominal=p.solve()['se']
    named={}
    def record(name,est,truth,se):
        named.setdefault(name,[]).append(np.column_stack((est,np.broadcast_to(truth,len(est)),np.full(len(est),se))))
    for _ in range(batches):
        # Sample means and sample variances of independent Gaussians are independent.
        # A batch reuses a draw of the heteroscedastic weights across its replications.
        s=np.sqrt(1.+magnitude**2*np.where(count>1,rng.chisquare(df)/df,1.))
        h,se=fit_weights(p.x,z,s)
        hp,sp=fit_weights(p.x,zp,s)
        if max(abs(h@p.x-1),abs(h@clock),abs(h@sky))>1.e-5: raise ValueError('clock leakage')
        noise=p.sigma[:,None]*rng.normal(size=(n,N))
        common=clock[:,None]+sky[:,None]+rng.normal(0,4,size=(max(widx)+1,N))[widx]
        # Source effects share phase between primary and secondary. The spot arm
        # reverses sign. Companion curvature arises naturally from incomplete orbits.
        phase=rng.uniform(0,2*np.pi,(num,N))[idx]
        period=np.exp(rng.uniform(np.log(.5),np.log(12.),(num,N)))[idx]
        lighttime=rng.uniform(0,40,(num,N))[idx]*np.sin(2*np.pi*t/period+phase)
        spots=signs*7*np.cos(2*np.pi*t/.058+phase)
        # Fourth angular mode outside the fitted common + dipole model.
        l=p.dir[:,2]
        sky_curvature=2*((l-l.mean())/l.std())[:,None]**2*rng.normal(size=(max(widx)+1,N))[widx]
        source=p.tau[:,None]*rng.normal(0,1000.,(num,N))[idx]
        # Near and far stars may have different typical period derivatives.
        confounded=per[idx,None]*p.tau[:,None]/Q0
        combo=noise+common+lighttime+spots+sky_curvature+source+confounded
        # Empirical event-window scale defines these stress tests, not the pass criteria.
        for label,v in [('white',noise),('clock_and_dipole',noise+common),
                ('source_quadratics',noise+source),('period_mean',noise+confounded),
                ('light_time_and_spots',noise+lighttime+spots),('sky_curvature',noise+sky_curvature),
                ('all',combo)]:
            record(label,h@v,0.,se)
        record('period_mean_adjusted',hp@(noise+confounded),0.,sp)
        for truth in (1.,5.*nominal):
            for name,draw in [('white',noise),('all',combo)]:
                scale='unit' if truth==1 else 'five_white_sigma'
                record(name+'_'+scale,h@(draw+p.x[:,None]*truth),truth,se)
    results=[]
    for name,batch in named.items():
        v=np.vstack(batch); point,truth,err=v.T
        standardized=(point-truth)/err
        cover=abs(standardized)<=1.959963984540054
        reject5=abs(point/err)>=5.
        rate=lambda x:float(np.mean(x))
        mcse=lambda x:float(np.std(x.reshape(batches,N).mean(axis=1),ddof=1)/np.sqrt(batches))
        results.append(dict(case=name,n=len(point),truth=truth[0],bias=rate(point-truth),
             rms=float(np.sqrt(np.mean((point-truth)**2))),abs95=np.quantile(abs(point-truth),.95),
             median_white_se=np.median(err),cover95=rate(cover),cover_mcse=mcse(cover),
             flag3=rate(abs(point/err)>=3),flag5=rate(reject5),flag5_mcse=mcse(reject5)))
    return results


def main():
    results=run(read(OBS/'matched.csv'))
    write(SIM/'stress.csv',results)
    for r in results: print(r['case'],np.round([r['cover95'],r['flag5'],r['abs95']],4))


if __name__=='__main__': main()
