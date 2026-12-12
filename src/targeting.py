"""Exploratory recruitment audit for new observations, outside the locked cohort.

Assumes one could construct common future campaigns. No assumption of archival
TESS coverage or validated astrophysical stability for these candidates.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from field import IDS,Q0,DESIGN,OUT,ROOT,vec,read,xyz
from catalog import write,WORK
from tables import extensions
from design import distance
from physical import Galactic
from kepler_screen import SLICE


def candidates():
    path=WORK/'kepler_dr3_good.fits'
    f=next(extensions(path))[-1]
    index={int(k):j for j,k in enumerate(f['kepid'])}
    if len(index)!=len(f): raise ValueError('ambiguous Gaia cross-match')
    records=[]
    for src in read(SLICE):
        k=int(src['kic'])
        if k not in index or float(src['kmag'])<=0: continue
        row=f[index[k]]
        px,s,e,u,v=map(float,[row['parallax'],row['parallax_error'],row['ruwe'],row['pmra'],row['pmdec']])
        if not (np.isfinite(px+s+e+u+v) and px>=10*s>0 and 0<e<1.4): continue
        ra,dec=float(row['ra']),float(row['dec'])
        ref=xyz(float(row['ra_kic']),float(row['dec_kic']))
        now=xyz(ra-16*u/3600000/np.cos(np.deg2rad(dec)),dec-16*v/3600000)
        ang=float(np.linalg.norm(ref-now)*206264.806)
        if not np.isfinite(ang) or ang>2: continue
        d,near=distance(px,s)
        if .05<near<.95: continue
        g=sum(Galactic(float(row['l']),float(row['b']),d[2]))
        records.append(dict(kic=k,source_id=int(row['source_id']),period=float(src['period']),
                kp=float(src['kmag']),near=near>=.95,dlo=d[0],d=d[2],dhi=d[4],
                gal=g,ra=ra,dec=dec,astrometric_sep=ang))
    return records


def match(records,period,ratio,mag,cone):
    near=[r for r in records if r['near'] and r['period']>=period]
    far=[r for r in records if not r['near'] and r['period']>=period]
    summary=dict(min_period=period,max_period_ratio=ratio,max_dmag=mag,max_angle=cone,
                 n_near=len(near),n_far=len(far),edges=0,pairs=0,far_longer=0)
    if not near or not far: return summary,[]
    a=xyz(vec(near,'ra'),vec(near,'dec'))
    b=xyz(vec(far,'ra'),vec(far,'dec'))
    t=np.rad2deg(np.arccos(np.clip(a@b.T,-1,1)))
    diff=np.abs(vec(near,'kp')[:,None]-vec(far,'kp'))
    period_ratio=vec(far,'period')/vec(near,'period')[:,None]
    good=((t<=cone)&(diff<=mag)&(abs(np.log(period_ratio))<=np.log(ratio))&
          (vec(near,'dhi')[:,None]<vec(far,'dlo')))
    cost=t+.5*abs(np.log(period_ratio))+.25*diff
    i,j=linear_sum_assignment(np.where(good,cost,1.e6))
    pairs=[]
    for l,r in zip(i,j):
        if not good[l,r]: continue
        p,q=near[l],far[r]
        pairs.append(dict(min_period=period,max_period_ratio=ratio,max_dmag=mag,max_angle=cone,
          near_kic=p['kic'],far_kic=q['kic'],near_dr3=p['source_id'],far_dr3=q['source_id'],
          angle=t[l,r],delta_near_to_far_kpc=q['d']-p['d'],far_over_near_period=period_ratio[l,r],
          delta_kp=q['kp']-p['kp'],predicted_ms=(q['gal']-p['gal'])*Q0*1000,
          in_original=int(str(p['kic']) in IDS)+int(str(q['kic']) in IDS)))
    summary.update(edges=int(good.sum()),pairs=len(pairs),far_longer=sum(r['far_over_near_period']>1 for r in pairs))
    return summary,pairs


# KOI-12b is a known transiting planet. The KEBC period is twice the
# planet period (Bourrier et al., arXiv:1504.04130). Report both screens.
PLANET_ALIAS={5812701}


def audit():
    stars=candidates()
    counts=[]
    pairs=[]
    for period in (0,10,15,25):
        for ratio,mag,angle in [(1.25,1.,3.5),(1.5,2.,3.5),(1.5,2.,7.)]:
            s,d=match(stars,period,ratio,mag,angle)
            checked=[r for r in stars if r['kic'] not in PLANET_ALIAS]
            revised,after=match(checked,period,ratio,mag,angle)
            s.update(pairs_without_KOI12=revised['pairs'],edges_without_KOI12=revised['edges'])
            counts.append(s)
            for row in d:
                row['veto_KOI12']=int(row['near_kic'] in PLANET_ALIAS or row['far_kic'] in PLANET_ALIAS)
            pairs.extend(d)
    write(OUT/'recruitment.csv',counts)
    if pairs: write(OUT/'prospective_pairs.csv',pairs)
    print('Eligible before period cuts',len(stars))
    for c in counts: print(c['min_period'],c['max_period_ratio'],c['max_angle'],
        c['n_near'],c['n_far'],c['edges'],c['pairs'],c['far_longer'])


if __name__=='__main__': audit()
