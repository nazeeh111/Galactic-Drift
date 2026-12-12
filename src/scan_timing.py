"""Time a single HST visit against its Kepler prediction. All shifts in seconds.

Method A uses a frozen optical profile. Method B uses an independent,
even basis learned entirely within the HST visit. No Kepler depth is imposed.
"""
from functools import lru_cache
import argparse
import numpy as np
from scipy.optimize import minimize_scalar
from catalog import read,write
from field import OUT,SIM,vec,DAY
from go17505 import SAMPLE,starfile,elements,FOLLOW
from photometry import normalize,clean
from hst_ima import VALID,FOLDER
from scan_flux import EVENTS
from timing import coverage,segments,template,KEP_LC,tents
from projection import onehot,residual

LIB=FOLLOW/'hst_templates.csv'
ASSESS=OUT/'hst_timing_sensitivity.csv'
PRIMARY=OUT/'hst_midpoints.csv'
ROWS=OUT/'hst_model_curves.csv'
DATA={r['kic']:r for r in read(SAMPLE)}
REFERENCE={r['visit']:r for r in read(OUT/'go17505_ephemerides.csv')
        if r['kind']=='P' and r['method']=='a'}


def train():
    # Integrated shape includes the entire exposure apart from the short first interval.
    records={'phase':np.linspace(0.,1.,4001)}
    design=read(FOLLOW/'go17505_cadence.csv')
    for visit,ref in REFERENCE.items():
        k=ref['kic']
        t,y,e=np.loadtxt(starfile(k)[0],usecols=[0,6,7]).T
        t,y,e=normalize(*clean(t-54833.,y,e))
        ep,p,width,depth=elements(DATA[k],'P')
        early=[d for _,tc,d in segments(t,y,e,ep,p,width,KEP_LC)
            if tc<700 and coverage(d,KEP_LC/width)]
        exp=float(next(a for a in design if a['visit']==visit)['duration_s'])-.277815
        shape=template(early,KEP_LC/width,output_exposure=exp/(width*DAY))
        records['v'+visit]=shape(records['phase'])
    write(LIB,[dict(zip(records,row)) for row in zip(*records.values())])


@lru_cache()
def reference(visit):
    table=read(LIB)
    return vec(table,'phase'),vec(table,'v'+visit)


def estimate(table,method='A',baseline='orbit',rate='center',shift=None,weight_time=False,curves=False):
    visit=table[0]['visit']
    ref=REFERENCE[visit]
    assert all(r['visit']==visit and r['kic']==ref['kic'] for r in table)
    width=elements(DATA[ref['kic']],'P')[2]*DAY
    t0=float(ref['prediction_bjd'])
    seconds=(vec(table,'bjd_tdb_minus_2451545')-(t0-2451545.))*DAY
    if shift is not None: seconds=seconds+shift
    if weight_time: seconds=seconds+vec(table,'photon_minus_fullmid_s')-.277815/2
    intervals=vec(table,'usable_s')
    orbit=vec(table,'orbit')
    direction=vec(table,'direction')
    flux=vec(table,rate+'_rate')
    if not np.all(np.isfinite(flux)) or min(flux)<=0: raise ValueError('invalid photometry')
    scale=np.median(flux[abs(seconds)>.55*width]) if sum(abs(seconds)>.55*width)>=3 else np.max(flux)
    y=flux/scale
    photon=1./np.sqrt(np.median(flux*intervals))
    exp=np.median(intervals)
    if np.ptp(intervals)>.02: raise ValueError('nonuniform effective exposure')
    u=seconds/width
    windows=onehot(orbit)
    orbit_mean=windows@((windows.T@u)/windows.sum(axis=0))
    offset=windows@np.array([u[orbit==k].min() for k in np.unique(orbit)])
    decay=np.exp(-(u-offset)*width/600.)
    trend={
       'global':np.column_stack((np.ones(len(u)),u)),
       'direction':np.column_stack((np.ones(len(u)),u,direction)),
       'orbit':np.column_stack((windows,u,direction)),
       'ramp':np.column_stack((windows,u,direction,decay)),
       'slopes':np.column_stack((windows,windows*(u-orbit_mean)[:,None],direction))
    }[baseline]
    grid,profile=reference(visit)
    def matrix(at):
        phase=(seconds-at)/width
        if method=='A':
            return -np.interp(abs(phase),grid,profile,right=0.)[:,None]
        if method=='B':
            return -tents(phase,exp/width,np.linspace(0.,.62,8))[:,:-1]
        raise ValueError(method)
    def solve(at,detail=False):
        v=matrix(at)
        z=np.column_stack((trend,v))
        a,_,rank,_=np.linalg.lstsq(z,y,rcond=1.e-10)
        r=y-z@a
        if detail: return z,a,r,rank
        return r@r
    limit=.20*width
    offsets=np.linspace(-limit,limit,101)
    score=np.array([solve(k) for k in offsets])
    j=int(np.argmin(score))
    optimum=minimize_scalar(solve,method='bounded',bounds=(offsets[max(0,j-1)],offsets[min(len(offsets)-1,j+1)]),
                            options={'xatol':.0001})
    at=optimum.x
    z,a,r,rank=solve(at,True)
    dof=len(table)-rank-1
    if dof<2: raise ValueError('insufficient residual degrees of freedom')
    scatter=np.sqrt(r@r/dof)
    d=(matrix(at+.25)-matrix(at-.25))@a[trend.shape[1]:]/.5
    grad=residual(z,d)
    information=np.linalg.norm(grad)
    if information<1.e-12: raise ValueError('no identifiable eclipse')
    sigma=max(photon,scatter)/information
    contrast=a[trend.shape[1]]
    # A local sigma is not a confidence interval when distinct minima coexist.
    alt=[k for k in range(1,len(score)-1) if score[k]<=min(score[k-1],score[k+1])
         and abs(offsets[k]-at)>max(3*sigma,.04*width)]
    alt_delta=min([(score[k]-optimum.fun)/max(photon,scatter)**2 for k in alt],default=None)
    flags=[]
    if abs(at)>.19*width: flags.append('edge')
    if rank!=z.shape[1]: flags.append('rank')
    if not 0<contrast<=1: flags.append('depth')
    if alt_delta is not None and alt_delta<9: flags.append('multiple')
    details=dict(visit=visit,kic=ref['kic'],method=method,baseline=baseline,rate=rate,
          n=len(table),delta_s=at,bjd_tdb=t0+at/DAY,formal_s=sigma,
          depth=contrast,white_rms_ppm=scatter*1.e6,photon_ppm=photon*1.e6,
          rank=rank,dof=dof,flag='+'.join(flags) or 'ok',other_minimum_delta=alt_delta)
    if not curves: return details
    result=y-r
    normalized=y-trend@a[:trend.shape[1]]+1.
    return details,[dict(kic=ref['kic'],visit=visit,dataset=row['dataset'],orbit=row['orbit'],
                method=method,direction=row['direction'],from_prediction_s=dt,rate_relative=fl,
                fit=pred,detrended=yy,model=yy-rr,residual_ppm=rr*1.e6)
                for row,dt,fl,yy,pred,rr in zip(table,seconds,y,normalized,result,r)]


def reduce_visit(tab):
    visits=[];checks=[];curves=[]
    for method in 'AB':
        result,model=estimate(tab,method,curves=True)
        curves.extend(model)
        for baseline in ('global','direction','orbit','ramp','slopes'):
            checks.append(dict(test='baseline',**estimate(tab,method,baseline)))
        for label in ('cumulative','wide','blue','red'):
            checks.append(dict(test='aperture',**estimate(tab,method,rate=label)))
        checks.append(dict(test='photon_time',**estimate(tab,method,weight_time=True)))
        # First exposure of each orbit follows reacquisition. Never remove
        # it in the primary fit, but check how much each removal matters.
        first={q:next(r['dataset'] for r in tab if r['orbit']==q) for q in set(r['orbit'] for r in tab)}
        sub=[r for r in tab if r['dataset']!=first[r['orbit']]]
        checks.append(dict(test='skip_first_each',**estimate(sub,method)))
        deleted=[]
        for j in sorted(set(r['orbit'] for r in tab)):
            a=estimate([r for r in tab if r['orbit']!=j],method)
            deleted.append(a['delta_s'])
            checks.append(dict(test='drop_orbit_'+str(j),**a))
        result['delete_orbit_s']=np.std(deleted)*np.sqrt(len(deleted)-1)
        result['drop_first_delta_s']=deleted[0]
        result['kepler_forecast_s']=REFERENCE[tab[0]['visit']]['formal_s']
        result['conditional_combined_s']=np.hypot(float(result['kepler_forecast_s']),result['formal_s'])
        visits.append(result)
    return visits,checks,curves


def run(visit=None):
    raw=read(FOLDER/('flux'+visit+'.csv') if visit else EVENTS)
    summary=[];report=[];curves=[]
    for v in ([visit] if visit else VALID):
        base=[r for r in raw if r['visit']==v]
        a,b,c=reduce_visit(base)
        summary.extend(a);report.extend(b);curves.extend(c)
        print('Visit',v)
        for r in a: print(r['method'],np.round([r[k] for k in ['delta_s','formal_s','delete_orbit_s','white_rms_ppm','depth']],4),r['flag'])
    for target,rows in [(PRIMARY,summary),(ASSESS,report),(ROWS,curves)]:
        write(FOLDER/(visit+target.name) if visit else target,rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--visit',choices=VALID)
    args=ap.parse_args()
    if args.train: train()
    run(args.visit)
