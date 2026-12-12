"""Astrometry sensitivity at a unit field, kept separate from the frozen fit.

We distinguish a fixed-weight posterior calculation, local covariance bounds
and the selection that would have arisen had DR3 been used at the outset.
None is a new independent sample.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from urllib.request import urlopen
from urllib.parse import urlencode
from collections import Counter
import numpy as np
from catalog import WORK,ROOT,read,write
from field import Panel,OBS,OUT,IDS,GAIA,CATALOG,PAIRS
from design import selection,match
from physical import Galactic,shk

COLUMNS=('parallax_pmra_corr','parallax_pmdec_corr','pmra_pmdec_corr')
REFERENCE=ROOT/'data/verification/gaia_correlations.csv'
INPUT=WORK/'gaia-astrometry.csv'
FLOOR=.020


def tap():
    names=('source_id','parallax','pmra','pmdec','parallax_error','pmra_error','pmdec_error')+COLUMNS
    ids=','.join(sorted(GAIA[k]['source_id'] for k in IDS))
    query='SELECT '+','.join(names)+' FROM gaiadr3.gaia_source WHERE source_id IN ('+ids+') ORDER BY source_id'
    return 'https://gea.esac.esa.int/tap-server/tap/sync?'+urlencode(dict(
            REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query))


def validate():
    raw=[{k.lower():v for k,v in q.items()} for q in read(INPUT)]
    known={GAIA[k]['source_id']:k for k in IDS}
    if len(raw)!=len(IDS) or set(r['source_id'] for r in raw)!=set(known):
        raise ValueError('not the same DR3 sample')
    out=[]
    for row in sorted(raw,key=lambda q:q['source_id']):
        k=known[row['source_id']]
        q=GAIA[k]
        for name in ('parallax','pmra','pmdec','parallax_error','pmra_error','pmdec_error'):
            np.testing.assert_allclose(float(q[name]),float(row[name]),rtol=2.e-6,atol=1.e-7)
        out.append(dict(kic=k,source_id=row['source_id'],**{x:row[x] for x in COLUMNS}))
    if REFERENCE.exists() and read(REFERENCE)!=out:raise ValueError('changed correlations')
    if not REFERENCE.exists():write(REFERENCE,out)


def rematch():
    status=Counter()
    good=[]
    for k,r in CATALOG.items():
        q=GAIA[k]
        if not all(q[f] for f in ('parallax','parallax_error','pmra','pmdec','ruwe')):
            status['missing']+=1
            continue
        # The old join has blank DR2-neighbour counts for previously
        # unmatched DR2 sources. This descriptive field is unused by either
        # the cuts or matching cost. Do not impute a measured count.
        if not all(r[c] for c in ('kp','l','b','ra','dec','period')):
            status['missing_design_metadata']+=1
            continue
        rec=dict(r,neighbors=r['neighbors'] or 'nan',plx=q['parallax'],eplx=q['parallax_error'],pmra=q['pmra'],
                 pmdec=q['pmdec'],ruwe=q['ruwe'])
        data,reason=selection(rec)
        status[reason]+=1
        if data:good.append(data)
    joined=match(good)
    for q in joined:
        q['same_pair']=int(any(p['near']==q['near'] and p['far']==q['far'] for p in PAIRS))
        q['far_longer']=int(float(CATALOG[q['far']]['period'])>float(CATALOG[q['near']]['period']))
    write(OUT/'dr3_rematch.csv',joined)
    write(OUT/'dr3_selection.csv',[{'status':k,'count':v} for k,v in sorted(status.items())])
    print('DR3 status',dict(status),'pairs',len(joined),'identical',sum(q['same_pair'] for q in joined),
          'far longer',sum(q['far_longer'] for q in joined))


def distance_draws(px,sigma,rng,n):
    d=np.geomspace(.02,15.,32768)
    l=3*np.log(d)-d/1.35-.5*((px-1/d)/sigma)**2
    mass=np.exp(l-max(l))
    c=(mass.cumsum()-.5*mass)/mass.sum()
    return np.interp(rng.random(n),c,d)


def extrema(delta):
    v=np.abs(delta)
    return max(0.,2.*max(v)-sum(v)),sum(v)


def run(draws=32768):
    rematch()
    p=Panel(read(OBS/'matched.csv'))
    result=p.solve()
    H=result['h']@p.extra
    w={k:H[j] for j,k in enumerate(np.unique(p.id))}
    if abs(sum(w[k]*p.stars[k]['gal'] for k in IDS)-1.)>1.e-8:raise ValueError('weight indexing')
    corr={r['kic']:r for r in read(REFERENCE)} if REFERENCE.exists() else {}
    out=[]
    derivatives=[]
    for i,mode in enumerate(['diagonal']+(['gaia'] if corr else [])):
        rng=np.random.default_rng(3381122)
        field=np.zeros(draws);motion=np.zeros(draws)
        formal=lower=upper=arbitrary=floor_var=floor_common=0.
        for k in IDS:
            r=GAIA[k];s=p.stars[k]
            px,u,v,a,b,c=[float(r[f]) for f in ('parallax','pmra','pmdec','parallax_error',
                                                'pmra_error','pmdec_error')]
            R=np.eye(3)
            if mode=='gaia':
                if corr[k]['source_id']!=r['source_id']:raise ValueError('source drift')
                x,y,z=[float(corr[k][f]) for f in COLUMNS]
                R=np.array([[1.,x,y],[x,1.,z],[y,z,1.]])
            if np.linalg.eigvalsh(R).min()<=0:raise ValueError('bad correlation matrix')
            sig=np.array([a,b,c])
            covariance=R*np.outer(sig,sig)
            covariance[0,0]+=FLOOR**2
            cond=covariance[1:,0]/covariance[0,0]
            post=covariance[1:,1:]-np.outer(cond,covariance[0,1:])
            d=distance_draws(px,np.sqrt(covariance[0,0]),rng,draws)
            mu=np.array([u,v])[:,None]+cond[:,None]*(1./d-px)+np.linalg.cholesky(post)@rng.standard_normal((2,draws))
            g=lambda dist:sum(Galactic(s['l'],s['b'],dist))
            motion+=w[k]*(shk(mu[0],mu[1],d)-s['shk'])
            field+=w[k]*(g(d)-s['gal'])
            # Linearize at the posterior median. The parallax derivative
            # uses the high-S/N inverse-distance relation for the bounds only.
            dm=s['d50'];eps=1.e-5
            dg=(g(dm+eps)-g(dm-eps))/(2.*eps)
            jac=w[k]*np.array([-(dg+s['shk']/dm)*dm**2,2.*u*shk(1.,0.,dm),2.*v*shk(0.,1.,dm)])
            delta=jac*sig
            lo,hi=extrema(delta)
            formal+=delta@R@delta
            lower+=lo**2;upper+=hi**2;arbitrary+=hi+abs(jac[0])*FLOOR
            floor_var+=(jac[0]*FLOOR)**2
            floor_common+=jac[0]*FLOOR
            if i==0:
                derivatives.append(dict(kic=k,weight=w[k],pi_coeff=delta[0],
                     pmra_coeff=delta[1],pmdec_coeff=delta[2],floor_coeff=jac[0]*FLOOR,
                     local_minimum=lo,local_maximum=hi))
        # Extremes assume independent stars and independent extra parallax
        # scatter unless labeled 'all'. They are local, at the physical field.
        combined=field+motion
        out.append(dict(correlation=mode,n=draws,field_sd=field.std(),shk_sd=motion.std(),
            total_mean=combined.mean(),total_sd=combined.std(),linear=np.sqrt(formal+floor_var),
            within_star_min=np.sqrt(lower+floor_var),within_star_max=np.sqrt(upper+floor_var),
            common_floor_sd=np.sqrt(formal+floor_common**2),all_correlations_upper=arbitrary))
        print(mode,{k:round(v,6) for k,v in out[-1].items() if k not in ('n','correlation')})
    write(OUT/'astrometry_derivatives.csv',derivatives)
    write(OUT/'astrometry_covariance.csv',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    if args.fetch and not INPUT.exists():
        WORK.mkdir(exist_ok=True)
        with urlopen(tap(),timeout=120) as f:INPUT.write_bytes(f.read())
    if args.fetch or args.validate:validate()
    run()
