"""Post-lock calibration check: distinguish known, refitted and floored variances."""
from collections import defaultdict
import numpy as np
from scipy.special import ndtr
from field import Panel, read, OBS, SIM, OUT, IDS, vec, Q0, fit
from catalog import write
from projection import basis
from stress import fit_weights
from blind import clock_vector


def run(groups=96,m=64):
    p=Panel(read(OBS/'matched.csv'))
    data=read(OBS/'times.csv')
    by=defaultdict(list)
    key=lambda r:(r['kic'],r['kind'],r['window'])
    for r in data: by[key(r)].append(float(r['sa_s']))
    n=vec(p.rows,'n')
    floor=np.array([np.linalg.norm(by[key(r)])/len(by[key(r)]) for r in p.rows])
    assert max(floor**2+1-p.sigma**2)<1.e-7
    rng=np.random.default_rng(1405231)
    z=basis(p.z())
    ref=p.solve()
    h0,se0=ref['h'],ref['se']
    df=np.maximum(1,n-1)
    sig=np.maximum(0,p.sigma**2-1.)
    results=defaultdict(list)
    idx=np.array([IDS.index(i) for i in p.id])
    ts=p.t[:,None]
    clock,sky=clock_vector(p)
    for b in range(groups):
        # The mean and sample variance are independent in the conditional
        # Gaussian model. Include the formal event floor used in aggregate().
        sample=sig*np.where(n>1,rng.chisquare(df)/df,1.)
        raw=np.sqrt(1.+sample)
        actual=np.sqrt(1.+np.maximum(floor**2,sample))
        ha,sa=fit_weights(p.x,z,actual)
        hu,su=fit_weights(p.x,z,raw)
        assert max(abs(ha@p.x-1),abs(ha@clock),abs(ha@sky))<1.e-5
        draws=rng.standard_normal((len(n),m))*p.sigma[:,None]
        systematic=p.tau[:,None]*rng.normal(0,1000.,(len(IDS),m))[idx]
        phase=rng.uniform(0,2*np.pi,(len(IDS),m))[idx]
        tr=np.exp(rng.uniform(np.log(.5),np.log(12.),(len(IDS),m)))[idx]
        light=rng.uniform(0,40.,(len(IDS),m))[idx]*np.sin(2*np.pi*ts/tr+phase)
        spots=7*np.cos(2*np.pi*ts/.058+phase)*np.where(p.kind[:,None]=='P',1.,-1.)
        for label,h,se,y in [('known',h0,se0,draws),('resampled',hu,su,draws),
                   ('floor',ha,sa,draws),('floor_shared',ha,sa,draws+(clock+sky)[:,None]),
                   ('floor_orbits',ha,sa,draws+systematic+light+spots)]:
            est=h@y
            results[label].append(np.column_stack((est,np.full(m,se))))
    out=[]
    for label,b in results.items():
        val,err=np.vstack(b).T
        zscore=val/err
        bounds=np.quantile(abs(val),.95)
        cover=abs(zscore)<=1.95996398454
        flag=abs(zscore)>=5
        def se_cluster(q): return np.std(q.reshape(groups,m).mean(axis=1),ddof=1)/np.sqrt(groups)
        out.append(dict(model=label,n=len(val),rms=np.sqrt(np.mean(val**2)),absolute_q95=bounds,
            median_sigma=np.median(err),coverage=np.mean(cover),coverage_mcse=se_cluster(cover),
            false5=np.mean(flag),false5_mcse=se_cluster(flag),unit_power5=np.mean(abs((val+1)/err)>=5),
            five_sigma_power5=np.mean(abs((val+5*se0)/err)>=5)))
    write(SIM/'variance_audit.csv',out)
    print('formal floor equals current variance in',int(np.sum(np.isclose(p.sigma**2,1.+floor**2))),'windows')
    for row in out: print(row['model'],row['coverage'],row['false5'],row['absolute_q95'])
    assert abs(out[0]['coverage']-.95)<.02
    np.testing.assert_allclose(out[2]['coverage'],out[3]['coverage'])
    np.testing.assert_allclose(out[2]['false5'],out[3]['false5'])


if __name__=='__main__': run()
