"""Information ceilings and follow-up design for explicit source populations.

Exact Gaussian marginalization, assuming independent, time-constant apparent
accelerations drawn once per binary. A prior on the shape of the population
is a substantive restriction. None is derived from these data.
"""
from itertools import combinations
import numpy as np
from field import OBS,OUT,IDS,CATALOG,Panel,BASE,DAY,DECADE,Q0,astrometry,read,vec,xyz
from catalog import write
from schedule import REFERENCE,YEARS,UNIFORM
from projection import residual

WIDTHS=(0.,.01,.1,1.,10.,100.,1000.,10000.,100000.)


def factors(rows,tab):
    """Eliminate calibration locally. Save designs for 14 independent curvatures."""
    blocks=[]
    for w in sorted(set(r['window'] for r in rows)):
        sub=[r for r in rows if r['window']==w]
        n=len(sub)
        t=(vec(sub,'bkjd')-BASE)*DAY/DECADE
        q=Q0*np.array([float(r.get('second',u*u)) for r,u in zip(sub,t)])
        se=vec(sub,'sa_s')[:,None]
        streams=np.zeros((n,len(REFERENCE)))
        streams[np.arange(n),[REFERENCE.index((r['kic'],r['kind'])) for r in sub]]=1.
        mission=np.zeros((n,3))
        mission[:,'KTF'.index(w[0])]=t
        stars=np.zeros((n,len(IDS)))
        stars[np.arange(n),[IDS.index(r['kic']) for r in sub]]=q
        sky=[tab[r['kic']] for r in sub]
        dirs=xyz(vec(sky,'ra'),vec(sky,'dec'))
        Z=np.column_stack((np.ones(n),dirs))/se
        model=np.column_stack((streams,streams*t[:,None],mission,stars))
        blocks.append(residual(Z,model/se))
    return np.linalg.qr(np.vstack(blocks),mode='r')


def decompose(des):
    p=len(IDS)
    z,q=des[:,:-p],des[:,-p:]
    # The historical design has an identically empty future slope column.
    norm=np.linalg.norm(z,axis=0)
    z=z[:,norm>1.e-12]/norm[norm>1.e-12]
    r=q-z@np.linalg.lstsq(z,q,rcond=1.e-11)[0]
    _,s,v=np.linalg.svd(r,full_matrices=False)
    return s,v


def weights(s,v,width):
    return (s/np.hypot(1.,s*width))[:,None]*v


def information(w,g,means=None):
    response=w@g
    if means is not None: response=residual(w@means,response)
    return float(response@response)


def check():
    history=read(OBS/'matched.csv')
    p=Panel(history)
    g=np.array([p.stars[k]['gal'] for k in IDS])
    logp=np.log([float(CATALOG[k]['period']) for k in IDS])
    dirs=xyz([p.stars[k]['ra'] for k in IDS],[p.stars[k]['dec'] for k in IDS])
    family={'zero':None,'constant':np.ones((len(IDS),1)),
            'constant_logP':np.column_stack((np.ones(len(g)),logp)),
            'constant_logP_sky':np.column_stack((np.ones(len(g)),logp,dirs))}
    hist=factors(history,p.stars)
    future=read(OUT/'nonoverlap.csv')
    epoch={i:factors([dict(r,sa_s=1.) for r in future if int(r['year'])==i],p.stars) for i in YEARS}
    shapes={():decompose(hist)}
    for ys in combinations(YEARS,4):
        shapes[ys]=decompose(np.vstack([hist]+[epoch[i] for i in ys]))
    def info(ys,width,means=None):
        return information(weights(*shapes[ys],width),g,means)
    np.testing.assert_allclose(info((),0.)**-.5,p.solve()['se'],rtol=2.e-6)
    np.testing.assert_allclose(info(UNIFORM,0.)**-.5,
              float(read(OUT/'nonoverlap_comparison.csv')[0]['uniform_sigma']),rtol=2.e-6)
    # Independent cross-check against the full covariance rather than SVD factors.
    for sd in (10.,1000.):
        cov=np.diag(p.sigma**2)+sd**2*(p.extra@p.extra.T)
        np.testing.assert_allclose(info((),sd)**-.5,p.solve(sig=cov)['se'],rtol=2.e-6)
    ceiling=[]
    output=[]
    for label,means in family.items():
        a=information(np.eye(len(g)),g,means)**.5
        ceiling.append(dict(population_mean=label,ceiling_snr_at_one_A0=a,
                    max_sd_A0_for_five_sigma=a/5,max_delay_sd_s_at_decade=Q0*a/5))
        for sd in WIDTHS:
            best=max((info(k,sd,means),k) for k in shapes if k)
            current=info((),sd,means)**-.5
            uniform=info(UNIFORM,sd,means)**-.5
            optimal=best[0]**-.5
            if min(optimal,current,uniform)<sd/a*(1.-1.e-7):
                raise ValueError('source-noise lower bound violated')
            output.append(dict(population_mean=label,intrinsic_sd_A0=sd,ideal_sigma=sd/a,
                  current_sigma=current,best_sigma=optimal,uniform_sigma=uniform,
                  gain_fraction=1.-optimal/uniform,best_years=' '.join(map(str,best[1]))))
    write(OUT/'population_ceiling.csv',ceiling)
    write(OUT/'population_schedules.csv',output)
    print('Necessary intrinsic SD for 5 sigma, perfect source acceleration data')
    for r in ceiling: print(r['population_mean'],float(r['max_sd_A0_for_five_sigma']))
    for r in output:
        if r['population_mean']=='zero' and r['intrinsic_sd_A0'] in (0,100,1000):
            print(r['intrinsic_sd_A0'],r['best_years'],float(r['current_sigma']),float(r['best_sigma']))

if __name__=='__main__': check()
