"""Post-reveal support, chronological errors and an overlapping orbit comparison.

No refitting of the choice of aperture, held-out predictions or orbit.
All times are residuals in seconds relative to the Kepler catalog reference.
"""
import argparse
import tarfile
import numpy as np
from catalog import read,write
from field import DAY,OUT,vec,CATALOG
from photometry import BRIDGE
from physical import RSUN,C
from companion import SOURCE
from pair_follow import (HERE,NEAR,FAR,KEPLER,TESS,WINDOWS,RECOVERED,GAP_PLAN,
                         PRED,GAP,GAP_LOST,common)

def event(q):
    return tuple(q[k] for k in ('kic','kind','cycle','window'))


def index(rows):
    by_id={event(r):r for r in rows}
    if len(rows)!=len(by_id):raise ValueError('duplicate event')
    return by_id


def support():
    predicted=index(read(HERE/'forecast_events.csv'))
    measured=index(read(TESS))
    rejected=index(read(HERE/'tess_exclusions.csv'))
    extra=index(read(RECOVERED))
    if (measured.keys() & rejected.keys()) or predicted.keys()-(measured.keys()|rejected.keys()):
        raise ValueError('missing disposition')
    result=[]
    for k in (NEAR,FAR):
        for h in 'PS':
            subset=lambda records:{key for key in records if key[:2]==(k,h)}
            p,m,e,r=map(subset,[predicted,measured,rejected,extra])
            both=p&r
            delta=[abs(float(extra[key]['a_s']))/(DAY*float(extra[key]['width_d'])) for key in both]
            result.append(dict(kic=k,kind=h,planned=len(p),accepted=len(p&m),
                    shape_or_depth=sum(rejected[key]['reason']=='shape_or_depth' for key in p&e),
                    coverage_off_plan=sum(rejected[key]['reason']=='coverage' for key in e-p),
                    recentered_shared=len(both),recentered_added=len(r-p),
                    min_displacement_widths=min(delta,default='')))
    return result


def chronology():
    spans=read(WINDOWS)
    plan=read(PRED)
    observed=index(read(GAP))
    rejected=index(read(GAP_LOST))
    if observed.keys()-index(plan).keys() or observed.keys()&rejected.keys() or (
            index(plan).keys()-(observed.keys()|rejected.keys())):
        raise ValueError('additional membership')
    rows=[]
    for win in read(GAP_PLAN):
        w=win['window'];k=win['near']
        a,b=(float(win[key]) for key in ('btjd_start','btjd_end'))
        sep=min(max(float(q['btjd_start'])-b,a-float(q['btjd_end'])) for q in spans)
        if sep<=1.:raise ValueError('inadequate buffer')
        for h in 'PS':
            data=[q for q in common() if q['kic']==k and q['kind']==h]
            t=vec(data,'bkjd')-BRIDGE
            if np.any((t>=a)&(t<=b)):raise ValueError('overlapping training')
            before=t<a
            pred=[q for q in plan if q['window']==w and q['kind']==h]
            keep=np.array([event(q) in observed for q in pred])
            n=vec(pred,'cycle')
            j=vec(data,'cycle')
            for m in 'ab':
                y=vec(data,m+'_s')
                z=vec([observed[event(q)] for q in pred if event(q) in observed],m+'_s')
                rec=dict(window=w,kic=k,kind=h,method=m,planned=len(keep),used=len(z),
                         prior=int(before.sum()),later=int(sum(t>b)),gap_d=sep)
                for name in ('original','catalog'):
                    rec[name+'_mae_s']=np.median(abs(vec(pred,name+'_s')[keep]-z))
                for label,mask in [('frozen',np.ones(len(t),bool)),('earlier',before)]:
                    pivot=j[mask].mean()
                    for degree in (1,2):
                        fit=np.polyfit((j[mask]-pivot)/100.,y[mask],degree)
                        value=np.polyval(fit,(n-pivot)/100.)
                        if label=='frozen':
                            np.testing.assert_allclose(value,vec(pred,m+str(degree)+'_s'),atol=1.e-7,rtol=0.)
                        rec[f'{label}_{degree}_mae_s']=np.median(abs(value[keep]-z))
                rows.append(rec)
    return rows


def validate():
    with tarfile.open(SOURCE,'r:*') as package:
        info=package.getmember('aa53616-24-final.tex')
        if not info.isfile() or info.size>8_000_000:raise ValueError('unexpected source')
        tex=package.extractfile(info).read().decode('latin1')
    line,=[r for r in tex.splitlines() if r.startswith(FAR+'&')]
    for v in ('2.6183818(2)','9600(139)','757(9)','0.511(3)','178.8(6)','54971(22)'):
        if v not in line:raise ValueError('orbital elements')
    note=next(r for r in tex.splitlines() if r.startswith(r'\emph{'+FAR+'}'))
    if 'TESS' not in note:raise ValueError('check overlap')


def light_time(t):
    """Borkovits et al. v1. Argument of the outer body. Epochs in BKJD."""
    mean=(t+54833.-54971.)*2.*np.pi/9600.
    e=.511
    w=np.deg2rad(178.8)
    E=mean.copy()
    for _ in range(12):
        E-=(E-e*np.sin(E)-mean)/(1.-e*np.cos(E))
    np.testing.assert_allclose(E-e*np.sin(E),mean,atol=1.e-12,rtol=0.)
    return -757.*RSUN/C*((np.cos(E)-e)*np.sin(w)+np.sqrt(1.-e*e)*np.sin(E)*np.cos(w))


def orbit():
    rows=[]
    for h in 'PS':
        subset=lambda path:[q for q in read(path) if q['kic']==FAR and q['kind']==h]
        train=subset(KEPLER)
        n=len(train)
        for label,path in [('shared',RECOVERED),('additional',GAP)]:
            sample=train+subset(path)
            d=light_time(vec(sample,'bkjd'))
            shift=(2.6183818-float(CATALOG[FAR]['period']))*DAY*vec(sample,'cycle')
            for m in 'ab':
                y=vec(sample,m+'_s')
                for model,z in [('kepler',0.*d),('period',shift),('orbit',shift+d),
                         ('opposite',shift-d),('printed_v1',shift+d*(1.-.511)/(1.+.511))]:
                    off=np.median((y-z)[:n])
                    r=y-z-off
                    rows.append(dict(kic=FAR,kind=h,method=m,sample=label,model=model,
                                nK=n,nT=len(r)-n,intercept_s=off,kepler_mae_s=np.median(abs(r[:n])),
                                tess_median_s=np.median(r[n:]),tess_mae_s=np.median(abs(r[n:])),
                                tess_rms_s=np.sqrt(np.mean(r[n:]**2))))
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--validate',action='store_true',help='also verify elements against the v1 source in work/')
    if ap.parse_args().validate:validate()
    write(OUT/'pair_support.csv',support())
    write(OUT/'additional_by_window.csv',chronology())
    write(OUT/'pair_orbit.csv',orbit())
