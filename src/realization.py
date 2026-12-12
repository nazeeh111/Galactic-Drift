"""Feasibility sensitivity: non-overlapping on-source slots with one hour for repointing.

This is a nominal phase calendar. No telescope allocation or visibility implied.
"""
from itertools import combinations
from datetime import timedelta,datetime
import numpy as np
from catalog import read,write
from field import OBS,OUT,DESIGN,BASE,DAY,DECADE,astrometry,Panel
from schedule import opportunities,YEARS,UNIFORM,block,ORIGIN
from extract import metadata


def allocate(year,proposed):
    anchor=(datetime(year,7,15,12)-ORIGIN).total_seconds()/DAY
    chosen=[];guard=1/24
    # Longest periods have the fewest feasible times.
    for item in sorted(proposed,key=lambda r:-metadata(r['kic'],r['kind'])[1]):
        epoch,period,*_=metadata(item['kic'],item['kind'])
        h=item['hours']/48
        k0=round((anchor-epoch)/period)
        span=int(75/period)+2
        candidates=[]
        for k in range(k0-span,k0+span+1):
            t=epoch+period*k
            if abs(t-anchor)>75: continue
            if any(abs(t-r['bkjd'])<h+r['hours']/48+guard for r in chosen): continue
            candidates.append((abs(t-anchor),t,k))
        if not candidates: raise ValueError('no conflict-free slot')
        _,tc,k=min(candidates)
        r=dict(item)
        r.update(cycle=k,bkjd=tc,bjd_tdb_nominal=f'{2454833+tc:.7f}',
                 tdb_calendar=(ORIGIN+timedelta(days=tc)).isoformat(timespec='minutes'),
                 start_tdb=(ORIGIN+timedelta(days=tc-h)).isoformat(timespec='seconds'),
                 end_tdb=(ORIGIN+timedelta(days=tc+h)).isoformat(timespec='seconds'))
        chosen.append(r)
    chosen.sort(key=lambda r:r['bkjd'])
    for a,b in zip(chosen,chosen[1:]):
        if (b['bkjd']-a['bkjd'])*24 < (a['hours']+b['hours'])/2+1-1e-7:
            raise ValueError("overlap")
    return chosen


def audit():
    base=opportunities()
    scheduled=[]
    for year in YEARS:
        scheduled.extend(allocate(year,[a for a in base if a['year']==year]))
    tab=astrometry()
    rows=read(OBS/'matched.csv')
    def compress(data):
        part=[]
        for w in sorted(set(r['window'] for r in data)):
            part.append(block([r for r in data if r['window']==w],tab))
        return np.linalg.qr(np.vstack(part),mode='r')
    hist=compress(rows)
    extra={y:compress([dict(r,sa_s=1.) for r in scheduled if r['year']==y]) for y in YEARS}
    def err(schedule):
        m=np.vstack([hist]+[extra[y] for y in schedule])
        z,v=m[:,:-1],m[:,-1]
        return 1/np.linalg.norm(v-z@np.linalg.lstsq(z,v,rcond=1.e-11)[0])
    np.testing.assert_allclose(err(()),Panel(rows).solve()['se'],rtol=2.e-6)
    best,min_yr=min((err(ys),ys) for ys in combinations(YEARS,4))
    solo,year=min((err((y,)),y) for y in YEARS)
    uniform=err(UNIFORM)
    for r in scheduled:
        r.update(selected=int(r['year'] in min_yr),uniform=int(r['year'] in UNIFORM))
    hours=sum(r['hours'] for r in scheduled if r['selected'])
    np.testing.assert_allclose(hours,sum(r['hours'] for r in scheduled if r['uniform']))
    info=dict(single_year=year,single_sigma=solo,best_years=' '.join(map(str,min_yr)),
              best_sigma=best,uniform_sigma=uniform,gain_fraction=1-best/uniform,on_target_h=hours,
              nominal_turnaround_h=4*27,max_season_days=max(np.ptp([r['bkjd'] for r in scheduled if r['year']==y]) for y in YEARS))
    print(info)
    write(OUT/'nonoverlap.csv',scheduled)
    write(OUT/'nonoverlap_comparison.csv',[info])


if __name__=='__main__': audit()
