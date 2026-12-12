"""One new pair from the same catalog cuts with DR3. No new flux is accessed."""
from pathlib import Path
import numpy as np
from catalog import ROOT,read,write
from field import PAIRS,CATALOG,GAIA,BASE,Q0,DAY,OUT
from physical import Galactic,shk
from design import selection
from extract import metadata
from kepler_screen import timing_error
from photometry import names,BRIDGE

TARGETS=('10091257','10686876')
HERE=ROOT/'data/validation'
MATCH=OUT/'dr3_rematch.csv'
INTENT=HERE/'pair_nominal.csv'
STARS=HERE/'pair_geometry.csv'


def core(k):
    r=CATALOG[k];a=GAIA[k]
    q,status=selection(dict(r,plx=a['parallax'],eplx=a['parallax_error'],ruwe=a['ruwe'],
                        pmra=a['pmra'],pmdec=a['pmdec'],neighbors=r['neighbors'] or 'nan'))
    if status!='eligible':raise ValueError('failed DR3 eligibility')
    return dict(kic=k,tic=r['tic'],source_id=a['source_id'],ra=a['ra'],dec=a['dec'],period=r['period'],
           angular_offset_arcsec=a['tic_sep_arcsec'],group=q['group'],near_probability=q['prob_near'],
           d02=q['d02'],d50=q['d50'],d97=q['d97'],gal=q['gal'],shk=q['shk'],
           kepler_url=names(k)[0][1],tess_url=names(k)[1][1])


def predicted_error(k,kind,exp,mission):
    _,_,w,depth,_=metadata(k,kind)
    scatter=.0004 if mission=='K' else .0018*np.sqrt(120./exp)
    return timing_error(w*DAY,.25*w*DAY,depth,scatter,float(exp))


def series(k,kind,lo,hi):
    ep,p,*_=metadata(k,kind)
    n=np.arange(int(np.ceil((lo-ep)/p)),int(np.floor((hi-ep)/p))+1)
    return ep+n*p


def nominal():
    pairs=read(MATCH)
    old={(q['near'],q['far']) for q in PAIRS}
    new={(q['near'],q['far']) for q in pairs}-old
    if new!={TARGETS}:raise ValueError('not the unique new DR3 pair')
    stars=[core(k) for k in TARGETS]
    write(STARS,stars)
    out=[]
    for star in stars:
        k=star['kic']
        for kind in 'PS':
            past=series(k,kind,120.,1590.)
            later=series(k,kind,BRIDGE+1683.,BRIDGE+1683.+54.)
            u=lambda t:(t-BASE)/3652.5
            z=lambda t:np.column_stack((np.ones(len(t)),u(t)))
            h=z(later)@np.linalg.pinv(z(past))
            response=Q0*(u(later)**2-h@(u(past)**2))
            s=predicted_error(k,kind,1765.5,'K')
            for exp in [120.,600.,1800.]:
                err=predicted_error(k,kind,exp,'T')
                out.append(dict(kic=k,kind=kind,nK=len(past),nT=len(later),cadence_s=exp,
                    old_formal_event_s=s,new_formal_event_s=err,first_cycle_bkjd=later[0],
                    last_cycle_bkjd=later[-1],old_prediction_s=s*np.linalg.norm(h.mean(axis=0)),
                    mean_response_s_per_A0=response.mean(),expected_model_s=response.mean()*star['gal'],
                    expected_shk_s=response.mean()*star['shk'],
                    ideal_se_of_mean_s=np.hypot(err/np.sqrt(len(later)),s*np.linalg.norm(h.mean(axis=0)))))
    write(INTENT,out)
    print('New candidate pair',stars[0]['kic'],stars[1]['kic'])
    for r in out[::3]:print(r['kic'],r['kind'],r['nK'],r['nT'],round(r['expected_model_s'],6),round(r['ideal_se_of_mean_s'],2))


if __name__=='__main__':nominal()
