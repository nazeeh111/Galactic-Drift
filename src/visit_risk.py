"""Planning supplement. Conditional visits and source losses, not measured dates."""
import os
for x in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[x]='1'
from itertools import combinations
import numpy as np
from field import Panel,IDS,PAIRS,OBS,OUT,CATALOG,DAY,vec,astrometry
from catalog import read,write
from companion import light_time,STAR
from extract import metadata
from schedule import block,YEARS,UNIFORM

REPORT=OUT


def timing(visits):
    data=read(OBS/'windows.csv')
    observed=read(OBS/'times.csv')
    shifts={}
    for k in IDS:
        for kind in 'PS':
            group=[r for r in data if r['kic']==k and r['kind']==kind]
            tc=vec(group,'bkjd')
            z=np.column_stack((np.ones(len(group)),(tc-700.)/3652.5,vec(group,'second')))
            for m in 'ab':
                s=vec(group,'s'+m+'_s')
                for degree in (1,2):
                    shifts[k,kind,m,degree]=np.linalg.lstsq(z[:,:degree+1]/s[:,None],
                                                   vec(group,m+'_s')/s,rcond=None)[0]
    out=[]
    for v in visits:
        k=v['kic'];kind=v['kind'];p=CATALOG[k]
        t=float(v['bkjd'])
        ep,period,w,*_=metadata(k,kind)
        n=int(v['cycle'])
        if abs(t-ep-period*n)>1.e-7:raise ValueError('nominal ephemeris changed')
        q=w*DAY
        if abs(q*2.7-3600.*float(v['hours']))>.01:raise ValueError('duration')
        idx=n+(ep-(float(p['bjd0'])-54833.))/period
        sd=(float(p['bjd0_err'])+abs(idx)*float(p['period_err']))*DAY
        d=(t-700.)/3652.5
        fits={}
        for m in 'ab':
            for degree,label in ((1,'line'),(2,'quadratic')):
                fits[f'{m}_{label}_s']=np.polyval(shifts[k,kind,m,degree][::-1],d)
        override=''
        if k==STAR:
            base=[a for a in observed if a['kic']==k and a['window'].startswith('K') and a['kind']==kind]
            slope=(7.422096-period)*DAY
            offset=np.median(vec(base,'a_s')-slope*vec(base,'cycle')-light_time(vec(base,'bkjd')))
            override=offset+slope*n+light_time(t)
        worst=max(abs(x) for x in fits.values())
        # w/2 either side for the eclipse. The 2.7w slot leaves 0.85w each
        # side for possible displacement. Preserve 0.35w of baseline each
        # side in the stricter test. These margins are stated conventions.
        out.append(dict(year=v['year'],kic=k,kind=kind,cycle=n,bjd_tdb_nominal=v['bjd_tdb_nominal'],
                  exposure_block_h=v['hours'],selected=v['selected'],uniform=v['uniform'],
                  width_s=q,sigma_catalog_bound_s=sd,**fits,orbit_s=override,
                  worst_polynomial_s=worst,margin_s=.85*q,baseline_margin_s=.50*q,
                  complete_all_polynomials=int(worst<=.85*q),
                  baseline_all_polynomials=int(worst<=.50*q),old_tess_windows=sum(
                      r['kic']==k and r['kind']==kind and r['window'][0]=='T' for r in data)))
    write(REPORT/'visit_risk.csv',out)
    for key in ('complete_all_polynomials','baseline_all_polynomials'):
        missing=[r for r in out if not r[key]]
        print(key,len(missing),sorted(set(r['kic'] for r in missing)))
    for r in out:
        if r['kic']==STAR and r['kind']=='P':
            print(r['year'],*[round(r[k]) for k in ('a_line_s','a_quadratic_s','orbit_s','margin_s','baseline_margin_s')])


def losses(visits):
    tab=astrometry()
    hist=read(OBS/'matched.csv')
    blocks=[block([r for r in hist if r['window']==w],tab) for w in sorted(set(q['window'] for q in hist))]
    old=np.linalg.qr(np.vstack(blocks),mode='r')
    optimal=tuple(y for y in YEARS if any(v['selected']=='1' and int(v['year'])==y for v in visits))
    def error(data):
        z=data[:,:-1];v=data[:,-1]
        d=v-z@np.linalg.lstsq(z,v,rcond=1.e-11)[0]
        return 1./np.linalg.norm(d)
    np.testing.assert_allclose(error(old),Panel(hist).solve()['se'],rtol=1.e-5)
    years=list(combinations(YEARS,4))
    scenarios=[('none',())]+[('star',(k,)) for k in IDS]+[('pair',(p['near'],p['far'])) for p in PAIRS]
    summaries=[];costs=[]
    for label,missing in scenarios:
        new={y:block([dict(v,sa_s=1.) for v in visits if int(v['year'])==y and v['kic'] not in missing],tab)
             for y in YEARS}
        def sigma(ys):return error(np.vstack([old]+[new[y] for y in ys]))
        trials=np.array([sigma(ys) for ys in years])
        sol=years[np.argmin(trials)]
        single=min((sigma((y,)),y) for y in YEARS)
        costs.append(trials)
        summaries.append(dict(loss=label,missing=' '.join(missing),surviving=4*len(new[YEARS[0]]),
               best_years=' '.join(map(str,sol)),sigma_best=min(trials),sigma_uniform=sigma(UNIFORM),
               sigma_planned=sigma(optimal),regret_planned=sigma(optimal)/min(trials)-1,
               best_single=single[1],sigma_single=single[0]))
        if STAR in missing:print('risk',summaries[-1])
    cost=np.array(costs)
    regret=cost/cost.min(axis=1)[:,None]-1.
    worst=regret.max(axis=0)
    robust=years[np.argmin(worst)]
    print('Worst-case regret minimizer',robust,min(worst),'nominal',worst[years.index(optimal)])
    for q,c in zip(summaries,cost):
        q['robust_years']=' '.join(map(str,robust));q['sigma_robust']=c[years.index(robust)]
    # Direct calculation without annual compression at the chosen solution.
    for record in summaries:
        extra=[dict(v,sa_s=1.,second=((float(v['bkjd'])-700.)/3652.5)**2,a_s=0.)
               for v in visits if int(v['year']) in optimal and v['kic'] not in record['missing'].split()]
        if len(extra)!=record['surviving']:raise ValueError('mismatched visits')
        # Compare a direct stacked fit on the uncompressed per-window design.
        fresh=[block([w for w in extra if w['year']==str(year)],tab) for year in optimal]
        direct=error(np.vstack(blocks+fresh))
        np.testing.assert_allclose(direct,record['sigma_planned'],rtol=1.e-5)
    write(REPORT/'visit_losses.csv',summaries)
    print('Largest single loss',max([r for r in summaries if r['loss']=='star'],key=lambda q:q['sigma_planned']))
    print('Largest pair loss',max([r for r in summaries if r['loss']=='pair'],key=lambda q:q['sigma_planned']))


if __name__=='__main__':
    visits=read(OUT/'nonoverlap.csv')
    timing(visits)
    losses(visits)
