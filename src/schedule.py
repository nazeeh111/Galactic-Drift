"""Compare all common 4-season subsets with an equal-hours calendar."""
from datetime import datetime, timedelta
from itertools import combinations
import numpy as np
from catalog import read,write
from field import (DESIGN,OBS,OUT,IDS,BASE,Panel,astrometry,onehot,vec,DAY,DECADE,Q0,
                   PAIRS,MEMBER,xyz)
from extract import metadata
from projection import residual

ORIGIN=datetime(2009,1,1,12)  # JD 2454833.0, TDB calendar labels
YEARS=tuple(range(2027,2037))
UNIFORM=(2027,2030,2033,2036)
REFERENCE=tuple((key,kind) for key in IDS for kind in 'PS')


def opportunities():
    rows=[]
    for year in YEARS:
        central=(datetime(year,7,15,12)-ORIGIN).total_seconds()/DAY
        for k,kind in REFERENCE:
            ep,p,width,depth,_=metadata(k,kind)
            n=int(np.rint((central-ep)/p))
            tc=ep+n*p
            rows.append(dict(kic=k,kind=kind,year=year,cycle=n,
                bjd_tdb_nominal=f'{tc+2454833:.7f}',tdb_calendar=(ORIGIN+timedelta(days=tc)).isoformat(timespec='minutes'),
                hours=2.7*width*24,window='F'+str(year),bkjd=tc))
    return rows


def block(rows,tab,mode='sky'):
    """Remove arbitrary contemporaneous clock and dipole locally then pool.

    Fitting a full common offset per window makes instrument offsets redundant.
    Columns correspond to 28 independent eclipse streams, their separate
    periods and three instrument slopes. Compress the unit field with them.
    """
    u=(vec(rows,'bkjd')-BASE)*DAY/DECADE
    u2=np.array([float(r.get('second',t*t)) for r,t in zip(rows,u)])
    stream=np.zeros((len(rows),len(REFERENCE)))
    stream[np.arange(len(rows)),[REFERENCE.index((r['kic'],r['kind'])) for r in rows]]=1.
    m=np.zeros((len(rows),3))
    m[np.arange(len(rows)),['KTF'.index(r['window'][0]) for r in rows]]=u
    stars=[tab[r['kic']] for r in rows]
    s=vec(rows,'sa_s')
    sky=xyz(vec(stars,'ra'),vec(stars,'dec'))
    z=np.column_stack((np.ones(len(s)),sky)) if mode=='sky' else np.ones((len(s),1))
    x=Q0*u2*vec(stars,'gal')
    big=np.column_stack((stream,stream*u[:,None],m,x))/s[:,None]
    return residual(z/s[:,None],big)


def evaluate(history,precision=1.,mode='sky',count=4):
    tab=astrometry()
    def compress(rows):
        terms=[]
        for w in sorted(set(r['window'] for r in rows)):
            subset=[r for r in rows if r['window']==w]
            terms.append(block(subset,tab,mode))
        return np.linalg.qr(np.vstack(terms),mode='r')
    base=compress(history)
    visits=opportunities()
    future={y:compress([dict(r,sa_s=precision) for r in visits if r['year']==y]) for y in YEARS}
    def sigma(ys):
        mat=np.vstack([base]+[future[y] for y in ys])
        target=mat[:,-1]
        z=mat[:,:-1]
        # Fixed scale on the physical columns is important for the SVD tolerance.
        return 1./np.linalg.norm(target-z@np.linalg.lstsq(z,target,rcond=1.e-11)[0])
    trial=[]
    for n in (0,1,count):
        for ys in combinations(YEARS,n):
            trial.append(dict(provider_error_s=precision,mode=mode,count=n,
                  years=' '.join(map(str,ys)),sigma=sigma(ys)))
    chosen=min([r for r in trial if r['count']==count],key=lambda r:r['sigma'])
    single=min([r for r in trial if r['count']==1],key=lambda r:r['sigma'])
    uniform=sigma(UNIFORM)
    return dict(error_s=precision,mode=mode,current_sigma=trial[0]['sigma'],
               best_extra=single['years'],extra_sigma=single['sigma'],
               best_4=chosen['years'],best_sigma=chosen['sigma'],uniform_sigma=uniform,
               gain_fraction=1.-chosen['sigma']/uniform,
               hours=4*sum(v['hours'] for v in visits if v['year']==YEARS[0])),trial


def main():
    rows=read(OBS/'matched.csv')
    summaries=[]; choices=[]
    for sd in (.1,1.,10.,60.):
        for mode in ('sky','clock'):
            summary,trial=evaluate(rows,sd,mode)
            summaries.append(summary)
            choices.extend(trial)
    write(OUT/'schedules.csv',summaries)
    write(OUT/'schedule_search.csv',choices)
    central=next(a for a in summaries if a['error_s']==1. and a['mode']=='sky')
    print(central)
    current=Panel(rows).solve()['se']
    np.testing.assert_allclose(central['current_sigma'],current,rtol=2.e-6)
    visits=opportunities()
    for row in visits:
        row['best']=int(str(row['year']) in central['best_4'].split())
        row['uniform']=int(row['year'] in UNIFORM)
    write(OUT/'visits.csv',visits)


if __name__=='__main__': main()
