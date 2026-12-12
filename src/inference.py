"""Projection, contrasts and leave-one-pair-out sensitivity for the locked cohort."""
from itertools import product
import json
import numpy as np
from catalog import read,write
from field import (Panel,PAIRS,IDS,MEMBER,OBS,OUT,SIM,DESIGN,diagnostic,vec,
                   astrometry,BASE,Q0,onehot,fit,nuisance,shared_rows,DECADE)
from physical import Galactic,shk,A0

def independent(p):
    out=[]
    for key in IDS:
        m=p.id==key
        if m.sum()<6: continue
        z=nuisance(p.t[m],p.id[m],kind=p.kind[m])
        r=fit(p.tau[m],p.y[m],z,p.sigma[m])
        out.append(dict(kic=key,pair=MEMBER[key][0],n=int(m.sum()),expected_A0=p.stars[key]['gal'],
            measured_A0=r['theta'],sigma_A0=r['se'],chi2=r['chi2'],dof=r['dof']))
    return out


def summarize(label,r):
    dof=r['dof']
    return dict(model=label,n=r['rank']+dof+1,rank=r['rank'],dof=dof,scale=r['theta'],
                sigma=r['se'],chi2=r['chi2'],fraction=r['retained'])


def randomization(p):
    """Within-pair distance reassignment. Hold measured proper motion subtraction fixed.

    Reproject sky, treating cross-pair directions exactly. This tests label
    association only and is not a Galactic significance calibration.
    """
    tab=p.stars
    ids=[(a['near'],a['far']) for a in PAIRS]
    n=len(ids)
    swaps=np.array(list(product([0,1],repeat=n)))
    d=np.array([tab[k]['d50'] for k in p.id])
    other=np.array([tab[ids[MEMBER[k][0]-1][int(MEMBER[k][1]<0)]]['d50'] for k in p.id])
    ds=np.where(swaps[:,p.pair-1].T>0,other[:,None],d[:,None])
    x=p.tau[:,None]*sum(Galactic(p.star('l')[:,None],p.star('b')[:,None],ds))
    from projection import residual
    z=p.z()/p.sigma[:,None]
    xx=residual(z,x/p.sigma[:,None])
    yy=residual(z,p.y/p.sigma)
    a=(yy@xx)/np.sum(xx**2,axis=0)
    score=(yy@xx)/np.linalg.norm(xx,axis=0)
    return [dict(swaps=''.join(map(str,s)),scale=m,signed_score=t) for s,m,t in zip(swaps,a,score)]


def astrometry_budget(p,h,n=4096):
    """Propagate astrometry to the nominal linear statistic with fixed estimator weights."""
    rng=np.random.default_rng(8701)
    common=rng.normal(0,.020,n)
    response=np.zeros(n); effect=np.zeros(n); signal=np.zeros(n)
    weights=[]
    for key in IDS:
        s=p.stars[key]
        mask=p.id==key
        w=h[mask]@p.tau[mask]
        weights.append(dict(kic=key,pair=s['pair'],per_A0=w,contribution=w*s['gal']))
        # Normal approximation to the high-S/N distance posterior, separate common
        # zero-point fluctuation. No unreported Gaia covariances assumed.
        dm=s['d50']
        d=np.maximum(.01,dm+rng.normal(size=n)*(s['d84']-s['d16'])/2+dm**2*common)
        u=s['mu_ra']+rng.normal(size=n)*s['sig_ra']
        v=s['mu_dec']+rng.normal(size=n)*s['sig_dec']
        response+=w*sum(Galactic(s['l'],s['b'],d))
        effect+=w*(shk(u,v,d)-s['shk'])
        signal+=w*(shk(s['mu_ra'],s['mu_dec'],d)-s['shk'])
    write(OUT/'leverage.csv',weights)
    return dict(response_sd=np.std(response),shk_scale_sd=np.std(effect),
                shk_distance_only_scale_sd=np.std(signal),joint_scale_at_unit_sd=np.std(response+effect))


def apply(rows):
    if not rows: raise ValueError('empty matched data')
    p=Panel(rows)
    modes=diagnostic(p)
    write(OUT/'projection.csv',modes)
    r=p.solve()
    h=r['h']
    assert abs(h@p.x-1)<1e-7
    assert np.linalg.norm(h@p.z())<1.e-5
    results=[]
    per=independent(p)
    write(OUT/'single.csv',per)
    a=vec(per,'expected_A0')
    y=vec(per,'measured_A0')
    se=vec(per,'sigma_A0')
    z=np.zeros((len(per),0))
    ind=fit(a,y,z,se)
    results.append(summarize('independent_combined',ind))
    if abs(ind['theta']-p.solve('ephemeris')['theta'])>1.e-4:
        raise ValueError('independent/joint ephemeris discrepancy')
    results.append(summarize('joint_sky',r))
    for label,model in [('matched_trend','trend'),('matched_sky','sky')]:
        results.append(summarize(label,p.difference(model)))
    for label,which,method in [('B',None,'b'),('primary','P','a'),('secondary','S','a'),
                               ('Kepler','K','a'),('TESS','T','a'),('pre_holdout','early','a')]:
        subset=[a for a in rows if which is None or a['kind']==which or a['window'][0]==which or
                (which=='early' and a['split']!='test')]
        if not subset: continue
        try: run=Panel(subset,method=method).solve()
        except ValueError as e:
            if 'identifiable' in str(e): continue
            raise
        results.append(summarize(label,run))
    for key,variant in [('DR2',astrometry('dr2')),('prior_short',astrometry(scale=.5)),
                        ('prior_long',astrometry(scale=3.)),('offset_plus',astrometry(offset=.03)),
                        ('offset_minus',astrometry(offset=-.03))]:
        results.append(summarize(key,Panel(rows,variant).solve()))
    for key,x in [('no_shk',p.raw),('method_difference',p.raw-vec(rows,'b_s'))]:
        results.append(summarize(key,p.solve(response=x)))
    # A joint constant distance slope (per kpc), in A0/kpc and conditional on
    # treating sightline variation as negligible within this limited field.
    slope=p.solve(override=p.tau*p.star('d50'))
    jack=[];slope_jack=[]
    for pair in PAIRS:
        q=Panel([a for a in rows if a['kic'] not in (pair['near'],pair['far'])],p.stars)
        run=q.solve()
        results.append(summarize('omit_pair_'+pair['pair'],run))
        jack.append(run['theta'])
        slope_jack.append(q.solve(override=q.tau*q.star('d50'))['theta'])
    # Shape and variability diagnostics multiply event-level physical proxies,
    # rather than removing unrelated fixed fractions of the estimated effect.
    depth=vec(rows,'depth')
    gradient=vec(rows,'slope')/np.maximum(depth,.001)
    ids=onehot(np.char.add(p.id,p.kind))
    z=np.column_stack((p.z(),gradient[:,None]*ids,depth[:,None]*ids))
    results.append(summarize('variable_shape',fit(p.x,p.y,z,p.sigma)))
    write(OUT/'fits.csv',results)
    shuffles=randomization(p)
    write(SIM/'shuffles.csv',shuffles)
    scores=vec(shuffles,'signed_score')
    n=len(jack)
    jack_sd=float(np.sqrt(n-1)*np.std(jack))
    scaled=r['se']*np.sqrt(max(1.,r['chi2']/r['dof']))
    # White Fisher and two empirical diagnostics, not a frequentist upper bound.
    diagnostics=dict(
        scale=r['theta'],white_se=r['se'],residual_scaled_se=scaled,jackknife_sd=jack_sd,
        empirical_scale=max(r['se'],jack_sd,scaled),
        implied_A0_per_kpc=slope['theta'],white_A0_per_kpc=slope['se'],
        unit_response=h@p.x,max_abs_nuisance_weight=np.max(abs(h@p.z())),
        distance_shuffle_ge=int(np.sum(abs(scores)>=abs(scores[0])-1.e-9)),
        permutations=len(shuffles),**astrometry_budget(p,h))
    # Do not call a residual-only rescaling an empirical constraint. It
    # omits the strong dependence on pair membership and confounded periods.
    slope_scaled=float(slope['se']*np.sqrt(max(1.,slope['chi2']/slope['dof'])))
    slope_jack_sd=float(np.sqrt(n-1)*np.std(slope_jack))
    diagnostics.update(residual_scaled_A0_per_kpc=slope_scaled,
         pair_jackknife_A0_per_kpc=slope_jack_sd,
         sensitivity_scale_A0_per_kpc=max(slope_scaled,slope_jack_sd,float(slope['se'])),
         raw_reference_bkjd=BASE,
         joint_information_over_raw=float(r['retained']),
         joint_information_over_ephemerides=float((p.solve('ephemeris')['se']/r['se'])**2),
         interpretation='conditional sensitivities only, no calibrated Galactic constraint')
    # Conditional intrinsics with zero population mean and exchangeability.
    random_floor=[]
    for sd in (0,1,10,100,1000,10000,100000):
        new_sigma=np.hypot(r['se'],sd*np.linalg.norm(h@p.extra))
        random_floor.append(dict(independent_intrinsic_sd_A0=sd,fixed_estimator_sigma=new_sigma))
    write(OUT/'intrinsic_prior.csv',random_floor)
    (OUT/'summary.json').write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+'\n')
    print(json.dumps(diagnostics,indent=2))
    return diagnostics


if __name__=='__main__': apply(read(OBS/'matched.csv'))
