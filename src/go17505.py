"""Kepler-only reference predictions for the four HST GO-17505 targets.

No HST flux or measured HST midpoints are used. UTC visit dates identify
the nearest integer cycle only. Every reported timing uses the Kepler
archive's corrected barycentric time coordinate.
"""
import argparse
from collections import Counter
from datetime import datetime
import urllib.request
import numpy as np
from catalog import read,write,ROOT
from field import DESIGN,OUT,DAY,OBS,vec
from schedule import ORIGIN
from photometry import names,kepler
from tables import sha
from timing import coverage,template,estimate,segments,KEP_LC,mad
from kepler_screen import timing_error

FOLLOW=ROOT/'data/followup'
SAMPLE=FOLLOW/'go17505_metadata.csv'
PLAN=FOLLOW/'go17505_design.csv'
TIMES=OBS/'go17505_kepler.csv'


def starfile(k):
    filename=f'{int(k):08d}.00.lc.data'
    return ROOT/'work/photometry'/filename,'https://keplerebs.villanova.edu/data/?k='+k+'.00&cadence=lc&data=data'


def visit_dates():
    targets={'KOI-'+r['koi']:r['kic'] for r in read(DESIGN/'hst_targets.csv')}
    visits={}
    for r in read(DESIGN/'hst_visits.csv'):
        if r['archive_state']!='archived': continue
        start,end=[datetime.fromisoformat(r[k]) for k in ('start_ut','end_ut')]
        visits[targets[r['target']]]=(r['visit'],(start+(end-start)/2-ORIGIN).total_seconds()/DAY)
    if len(visits)!=4: raise ValueError('GO-17505 visit count')
    return visits


def elements(r,kind):
    p=float(r['period'])
    ep=float(r['bjd0'])-54833. + (kind=='S')*p*float(r['sep'])
    width=max(7.4*KEP_LC,1.15*p*float(r[kind.lower()+'width']))
    depth=float(r[kind.lower()+'depth'])
    return ep,p,width,depth


def design():
    visits=visit_dates()
    rows=[]
    for r in read(SAMPLE):
        k=r['kic']
        path,url=starfile(k)
        ta=np.loadtxt(path,usecols=[0])
        t=np.unique(ta[np.isfinite(ta)])-54833.
        if not 100<t[0]<700 or t[-1]>1700: raise ValueError('Kepler time origin')
        visit,date=visits[k]
        for kind in 'PS':
            ep,p,w,depth=elements(r,kind)
            n=int(round((date-ep)/p))
            available=[cycle for cycle,tc,d in segments(t,t,t,ep,p,w,KEP_LC) if coverage(d,KEP_LC/w)]
            z=np.column_stack((np.ones(len(available)),np.array(available)-n))
            # Illustrative noise and edge length, before examining new eclipse fluxes.
            single=timing_error(w*DAY,w*DAY*.25,depth,.0004)
            pred=single*np.sqrt(np.linalg.inv(z.T@z)[0,0])
            rows.append(dict(kic=k,kind=kind,visit=visit,filename=path.name,url=url,
                sha256=sha(path),expected=len(available),visit_cycle=n,
                bjd_calc=2454833+ep+n*p,adopted_width_d=w,
                forecast_event_s=single,forecast_ephemeris_s=pred))
    if PLAN.exists() and [(r['kic'],r['sha256']) for r in read(PLAN)]!=[(r['kic'],r['sha256']) for r in rows]:
        raise ValueError('input product drift')
    write(PLAN,rows)
    for r in rows:
        print(r['kic'],r['kind'],r['expected'],r['visit_cycle'],round(r['forecast_ephemeris_s'],3))


def fetch():
    for r in read(PLAN):
        file,url=starfile(r['kic'])
        if not file.exists():
            file.parent.mkdir(exist_ok=True,parents=True)
            with urllib.request.urlopen(url,timeout=180) as s: file.write_bytes(s.read())
        if sha(file)!=r['sha256']: raise ValueError('changed data for '+r['kic'])


def measure():
    fetch()
    plan={(r['kic'],r['kind']):r for r in read(PLAN)}
    rows=[]; rejects=[]
    for r in read(SAMPLE):
        k=r['kic']
        # The main archive reader uses a TIC map only to construct its two names.
        # These additional targets have only Kepler entries, so read the same columns.
        from photometry import clean,normalize
        t,y,e=np.loadtxt(starfile(k)[0],usecols=(0,6,7)).T
        t,y,e=normalize(*clean(t-54833.,y,e))
        for kind in 'PS':
            ep,p,w,depth=elements(r,kind)
            blocks=list(segments(t,y,e,ep,p,w,KEP_LC))
            tr=[d for n,tc,d in blocks if tc<700 and coverage(d,KEP_LC/w)]
            if len(tr)<3: raise ValueError('no early template '+k+kind)
            shape=template(tr,KEP_LC/w)
            for n,tc,d in blocks:
                key=dict(kic=k,kind=kind,cycle=n,bkjd=tc)
                try:
                    if not coverage(d,KEP_LC/w): raise ValueError('coverage')
                    result=estimate(d,shape,w)
                except ValueError as exc:
                    rejects.append(dict(**key,reason=str(exc)))
                    continue
                rows.append(dict(**key,bjd_a=2454833+tc+result['a_s']/DAY,
                                bjd_b=2454833+tc+result['b_s']/DAY,**result))
    print('kept',Counter((r['kic'],r['kind']) for r in rows))
    write(TIMES,rows)
    if rejects: write(OBS/'go17505_exclusions.csv',rejects)


def summarize():
    rows=read(TIMES)
    res=[]
    for r in read(PLAN):
        k=r['kic']
        part=[a for a in rows if a['kind']==r['kind'] and a['kic']==k]
        cycle=vec(part,'cycle')-int(r['visit_cycle'])
        z=np.column_stack((np.ones(len(cycle)),cycle))
        t=vec(part,'bkjd')
        # Fixed calendar blocks are a stability diagnostic, not independent trials.
        groups=((t-120)//180).astype(int)
        for m in 'ab':
            y=vec(part,m+'_s')
            sig=vec(part,'s'+m+'_s')
            def linear(mask):
                x=z[mask]/sig[mask,None]
                c=np.linalg.inv(x.T@x)
                b=c@x.T@(y[mask]/sig[mask])
                return b,np.sqrt(c[0,0])
            b,err=linear(t>0)
            delta=y-z@b
            chi=float(np.sum((delta/sig)**2))
            jack=np.array([linear(groups!=g)[0][0] for g in np.unique(groups)])
            early=t<1100.
            d=y[~early]-z[~early]@linear(early)[0]
            res.append(dict(kic=k,kind=r['kind'],method=m,visit=r['visit'],
                 visit_cycle=r['visit_cycle'],n=len(t),median_event_s=np.median(sig),
                 residual_mad_s=mad(delta),prediction_bjd=float(r['bjd_calc'])+b[0]/DAY,
                 forecast_s=r['forecast_ephemeris_s'],formal_s=err,chi2=chi,dof=len(t)-2,
                 scaled_s=err*np.sqrt(max(1.,chi/(len(t)-2))),
                 block_jackknife_s=np.std(jack)*np.sqrt(len(jack)-1),
                 n_late=len(d),early_to_late_median_s=np.median(d)))
    write(OUT/'go17505_ephemerides.csv',res)
    for r in res:
        if r['kind']=='P':
            print(r['kic'],r['method'],r['n'],[round(r[c],3) for c in
                ['formal_s','scaled_s','block_jackknife_s','early_to_late_median_s']])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('design','fetch','measure','summarize'))
    actions={'design':design,'fetch':fetch,'measure':measure,'summarize':summarize}
    actions[parser.parse_args().step]()
