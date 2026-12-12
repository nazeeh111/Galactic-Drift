"""Freeze Kepler-only primary and secondary predictions for HST-target cutouts."""
import numpy as np
from field import OBS, OUT, DAY, vec
from catalog import read, write
from go17505 import elements, SAMPLE, FOLLOW, TIMES
from physical import Q0
from kepler_screen import timing_error

STARS={r['kic']:r for r in read(SAMPLE)}
FORECAST=FOLLOW/'ffi_forecast.csv'
# The CCD and sector selection depend on public geometry, not on any light curve.
# Include every cycle in a sufficiently broad window from the first TESS year.
LO,HI=2458300.,2461400.


def predict(k,kind):
    data=[r for r in read(TIMES) if r['kic']==k and r['kind']==kind]
    ep,p,width,depth=elements(STARS[k],kind)
    ep+=2454833.
    n=vec(data,'cycle')
    a=np.column_stack((np.ones(len(n)),n))
    s=vec(data,'sa_s')
    cov=np.linalg.inv((a.T/s**2)@a)
    h=cov@(a.T/s**2)
    coeff=h@vec(data,'a_s')
    row=next(x for x in read(OUT/'go17505_design_response.csv') if x['kic']==k)
    g=float(row['delta_gal_ms'])/1000./float(row['response_s_per_A0'])
    shk=float(row['delta_shk_ms'])/1000./float(row['response_s_per_A0'])
    def quad(cycles):
        return Q0*(p*(cycles-n.mean())/3652.5)**2
    old=h@quad(n)
    # Illustrative envelope only. Actual errors depend on aperture, contamination,
    # data gaps and target brightness, and will be derived from each event.
    errors={f'illustrative_{I}_s':timing_error(width*DAY,.25*width*DAY,depth,
            .003*np.sqrt(600./I),float(I)) for I in (1800,600,200)}
    for j in range(int(np.ceil((LO-ep)/p)),int(np.floor((HI-ep)/p))+1):
        design=np.array([1.,float(j)])
        corr=design@coeff
        response=quad(j)-design@old
        yield dict(kic=k,kind=kind,cycle=j,bjd_tdb=ep+p*j+corr/DAY,
                   kepler_se_s=np.sqrt(design@cov@design),nominal_width_days=width,
                   response_s_per_A0=response,model_s=g*response,shk_s=shk*response,
                   **errors)


def run():
    reference=read(OUT/'go17505_ephemerides.csv')
    tab=[]
    for k in STARS:
        for kind in 'PS':
            rows=list(predict(k,kind))
            old=next(r for r in reference if r['kic']==k and r['kind']==kind and r['method']=='a')
            check=next(r for r in rows if r['cycle']==int(old['visit_cycle']))
            np.testing.assert_allclose(check['bjd_tdb'],float(old['prediction_bjd']),atol=1.e-9,rtol=0)
            np.testing.assert_allclose(check['kepler_se_s'],float(old['formal_s']),rtol=1.e-7)
            print(k,kind,len(rows),round(check['model_s'],6),round(check['illustrative_600_s'],2))
            tab.extend(rows)
    write(FORECAST,tab)


if __name__=='__main__': run()
