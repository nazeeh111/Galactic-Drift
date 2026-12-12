"""What could four perfect new primary timings actually add?

Form the new-minus-old linear timing contrast, applying the same prediction
operator to the field and to the propagated errors. No measured HST times
or calibrated Hubble fluxes enter this calculation.
"""
import argparse
import numpy as np
from field import ROOT,DESIGN,OBS,OUT,BASE,DAY,DECADE,read,vec,xyz
from catalog import WORK,write
from go17505 import SAMPLE,PLAN,TIMES,FOLLOW
from tables import extensions
from physical import Q0,Galactic,shk
from design import distance
from projection import residual,basis

ASTROMETRY=FOLLOW/'go17505_gaia.csv'


def identify():
    data=next(extensions(WORK/'kepler_dr3_good.fits'))[-1]
    rows=[]
    for r in read(DESIGN/'hst_targets.csv'):
        where=np.flatnonzero(data['kepid']==int(r['kic']))
        if len(where)!=1: raise ValueError('inspect Gaia match '+r['kic'])
        u=data[where[0]]
        pos=xyz([r['ra'],u['ra']],[r['dec'],u['dec']])
        sep=np.linalg.norm(pos[0]-pos[1])*206264.806
        if sep>2: raise ValueError('unexpected coordinate residual')
        cols=['source_id','ra','dec','parallax','parallax_error','ruwe','pmra','pmdec','l','b']
        rows.append(dict(kic=r['kic'],program_to_dr3_arcsec=sep,**{z:u[z].item() for z in cols}))
    write(ASTROMETRY,rows)


def evaluate():
    stars={s['kic']:s for s in read(ASTROMETRY)}
    history=read(TIMES)
    plan=read(PLAN)
    estimates=read(OUT/'go17505_ephemerides.csv')
    records=[]
    for k in stars:
        g=stars[k]
        source=[r for r in history if r['kic']==k and r['kind']=='P']
        date=next(r for r in plan if r['kic']==k and r['kind']=='P')
        pub=next(r for r in estimates if r['kic']==k and r['kind']=='P' and r['method']=='a')
        d,prob=distance(float(g['parallax']),float(g['parallax_error']))
        dist=d[2]
        t=(vec(source,'bkjd')-BASE)*DAY/DECADE
        q=Q0*t*t
        future=(float(date['bjd_calc'])-2454833-BASE)*DAY/DECADE
        z=np.column_stack((np.ones(len(t)),t))
        w=1./vec(source,'sa_s')**2
        beta=np.linalg.solve(z.T@(w[:,None]*z),z.T*w)
        h=np.array([1.,future])@beta
        answer=Q0*future**2-h@q
        old=np.sqrt(np.sum(h**2/w))
        np.testing.assert_allclose(old,float(pub['formal_s']),rtol=1.e-7)
        np.testing.assert_allclose(h@z,[1.,future],rtol=1.e-8)
        acc=sum(Galactic(float(g['l']),float(g['b']),dist))
        sh=shk(float(g['pmra']),float(g['pmdec']),dist)
        records.append(dict(kic=k,visit=date['visit'],ra=g['ra'],dec=g['dec'],ruwe=g['ruwe'],
            d50_scenario_kpc=dist,delta_gal_ms=acc*answer*1.e3,delta_shk_ms=sh*answer*1.e3,
            response_s_per_A0=answer,old_sigma_s=old,
            instrument_hypothesis_s=.1,combined_sigma_s=np.hypot(.1,old)))
    write(OUT/'go17505_design_response.csv',records)
    s=vec(records,'combined_sigma_s')
    x=vec(records,'delta_gal_ms')*.001
    sky=xyz(vec(records,'ra'),vec(records,'dec'))
    one=np.ones((len(x),1))
    models={'absolute':one[:,:0],'single_offset':one,
            'offset_and_dipole':np.column_stack((one,sky)),'visit_offsets':np.eye(len(x))}
    output=[]
    for mode,z in models.items():
        fit=z/s[:,None]
        v=x/s
        res=residual(fit,v)
        rank=basis(fit).shape[1]
        snr=np.linalg.norm(res)
        alias=snr<=1.e-10*np.linalg.norm(v)
        output.append(dict(model=mode,contrasts=len(x),rank=rank,
                    unit_snr=0. if alias else snr,formal_se='alias' if alias else 1/snr))
    if output[2]['rank']!=4: raise ValueError('recheck dipole rank')
    write(OUT/'go17505_contrasts.csv',output)
    for row in output: print(row['model'],row['rank'],row['formal_se'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identify',action='store_true')
    if parser.parse_args().identify: identify()
    evaluate()
