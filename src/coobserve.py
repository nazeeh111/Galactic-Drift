"""Nominal network design for calibration shared over one TDB day.

Parallel lines of sight cost the sum of their detector-hours. We do not
assume that a single instrument can cover simultaneous targets. All clocks
in the network must be linked, and all phases need to be refreshed.
"""
from datetime import datetime,timedelta
from itertools import combinations
from collections import defaultdict
import numpy as np
from field import OBS, OUT, PAIRS, astrometry, vec
from catalog import read,write
from schedule import opportunities, YEARS, UNIFORM, ORIGIN
from calibration_span import compress, sigma, groups, direct
from extract import metadata


def linked_count(labels):
    return sum((q['near'],kind) in labels and (q['far'],kind) in labels
               for q in PAIRS for kind in 'PS')


def arrange(trial,year):
    anchor=(datetime(year,7,15,12)-ORIGIN).total_seconds()/86400.
    remaining={(r['kic'],r['kind']):r for r in trial if int(r['year'])==year}
    options=defaultdict(dict)
    for label in remaining:
        ep,p,*_=metadata(*label)
        # The allowed cycle for each stream and integer day is unique here.
        for n in range(int(np.ceil((anchor-75.-ep)/p)),int(np.floor((anchor+75.-ep)/p))+1):
            t=ep+n*p
            day=int(t)
            if label in options[day]:raise ValueError('multiple cycles in day')
            options[day][label]=(n,t)
    planned=[]
    while remaining:
        best=None
        for day,possibilities in options.items():
            # At most one stream of any one binary per group. Prefer a
            # same-kind pair when both labels of a fast star are available.
            eligible=sorted(remaining.keys()&possibilities.keys())
            if not eligible:continue
            bystar=defaultdict(list)
            for label in eligible:bystar[label[0]].append(label)
            use={items[0] for items in bystar.values()}
            for choices in bystar.values():
                if len(choices)==2:
                    alt=(use-{choices[0]})|{choices[1]}
                    if linked_count(alt)>linked_count(use):use=alt
            # Greedy pack. Prefer dense days first, then complete pairs,
            # a short span on that day and proximity to the seasonal anchor.
            dates=[possibilities[q][1] for q in use]
            score=(-len(use),-linked_count(use),max(dates)-min(dates),abs(day+.5-anchor),day)
            if best is None or score<best[0]:best=(score,day,sorted(use))
        if best is None:raise ValueError('no available epoch')
        _,day,use=best
        for label in use:
            q=remaining.pop(label)
            n,t=options[day][label]
            hours=float(q['hours'])
            date=ORIGIN+timedelta(days=t)
            half=timedelta(hours=hours/2)
            planned.append(dict(q,cycle=n,bkjd=t,bjd_tdb_nominal=f'{2454833+t:.7f}',
                  tdb_calendar=date.isoformat(timespec='minutes'),day=day,sightlines=len(use),
                  matched_pairs=linked_count(use),start_tdb=(date-half).isoformat(timespec='seconds'),
                  end_tdb=(date+half).isoformat(timespec='seconds')))
        del options[day]
    return sorted(planned,key=lambda q:q['bkjd'])


def parallel(rows):
    # Account for the same one-hour turnaround between target allocations
    # used by the serial plan, including overlapping day boundaries.
    endpoints=[]
    for q in rows:
        t=float(q['bkjd'])
        h=float(q['hours'])/48.
        endpoints.extend([(t-h,1),(t+h+1./24,-1)])
    return int(max(np.cumsum([n for _,n in sorted(endpoints)])))


def grid(plan,history,stars,base,span):
    future={}
    dims={}
    for y in YEARS:
        a=[dict(r,sa_s=1.) for r in plan if int(r['year'])==y]
        f,k=compress(groups(a,span,0.),stars)
        future[y]=f
        dims[y]=k
    def val(ys):
        return sigma(np.vstack([base]+[future[y] for y in ys if future[y] is not None]))
    options=[(val(ys),ys) for ys in combinations(YEARS,4)]
    opt,years=min(options)
    single,year=min((val([y]),y) for y in YEARS)
    u=val(UNIFORM)
    # Direct projection with a new clock and dipole per occupied day.
    test=direct(history,plan,span,0.,years)
    np.testing.assert_allclose(test,opt,rtol=2.e-7)
    chosen=[r for r in plan if r['year'] in years]
    return dict(span='day' if span else 'campaign',best_single=year,single_sigma=single,
                best_years=' '.join(map(str,years)),best_sigma=opt,uniform_sigma=u,
                gain_fraction=1.-opt/u,target_hours=sum(vec(chosen,'hours')),
                maximum_parallel=parallel(chosen),campaigns=len(years),visits=len(chosen),
                surviving_rows=sum(dims[y] for y in years),clock_cells=len(groups(chosen,span,0.)))


def run():
    base=opportunities()
    history=read(OBS/'matched.csv')
    stars=astrometry()
    compressed,_=compress(groups(history,0.,0.),stars)
    packed=[r for y in YEARS for r in arrange(base,y)]
    positions=[]
    comparison=[]
    for method,series in [('nearest',base),('packed',packed)]:
        for span in [0.,1.]:
            result=grid(series,history,stars,compressed,span)
            comparison.append(dict(arrangement=method,**result))
            print(method,result,flush=True)
            if method=='packed' and span==1.:
                years=set(map(int,result['best_years'].split()))
                positions=[dict(q,chosen=int(q['year'] in years),uniform=int(q['year'] in UNIFORM))
                           for q in series]
    if np.ptp(vec(comparison,'target_hours'))>1.e-7: raise ValueError('unequal budgets')
    write(OUT/'network_comparison.csv',comparison)
    write(OUT/'network_times.csv',positions)


if __name__=='__main__':run()
