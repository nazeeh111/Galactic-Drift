"""Supplemental HST fits with an integrated overlap of two uniform disks.

Fit an empirical depth with no surface-brightness or flux-ratio interpretation.
Impact parameter, radius ratio and total width are shape parameters only.
Profile multiplicative linear background coefficients at every objective call.
"""
import argparse
import numpy as np
from scipy.optimize import least_squares
from catalog import write,read
from field import OUT,SIM,DAY,vec
from projection import onehot
from scan_timing import VALID,EVENTS,FOLDER,REFERENCE,DATA,elements

NODES,WEIGHTS=np.polynomial.legendre.leggauss(13)
RESULT=OUT/'hst_disks.csv'


def overlap(d,k):
    """Uniform occultor, primary radius 1. Area in primary-disk units."""
    s=np.clip(d,abs(1-k)+1.e-12,1+k-1.e-12)
    a=np.arccos(np.clip((s*s+1-k*k)/(2*s),-1.,1.))
    b=np.arccos(np.clip((s*s+k*k-1)/(2*s*k),-1.,1.))
    triangle=.5*np.sqrt(np.maximum(0.,4*s*s-(s*s+1-k*k)**2))
    core=(a+k*k*b-triangle)/np.pi
    return np.where(d>=1.+k,0.,np.where(d<=abs(1.-k),min(1.,k)**2,core))


def deficit(grid,params):
    center,width,k,grazing,depth=params
    # Relative speed held fixed over one nominal eclipse.
    r=1.+k
    b=grazing*r
    z=np.sqrt(b*b+(r*r-b*b)*(2.*(grid-center)/width)**2)
    shape=overlap(z,k)/overlap(b,k)
    return depth*(shape@WEIGHTS)/2.


def geometry(tab):
    visit=tab[0]['visit']
    t0=float(REFERENCE[visit]['prediction_bjd'])
    w=elements(DATA[tab[0]['kic']],'P')[2]*DAY
    s=(vec(tab,'bjd_tdb_minus_2451545')-(t0-2451545))*DAY
    grid=(s[:,None]+vec(tab,'usable_s')[:,None]*NODES[None,:]/2.)/w
    return s,w,grid


def fit(tab,model='ramp',rate='center',extra_time=None):
    t,w,grid=geometry(tab)
    grid=grid if extra_time is None else grid+extra_time/w
    index=vec(tab,'orbit')
    sign=vec(tab,'direction')
    blocks=onehot(index)
    phase=blocks@np.array([min(t[index==j]) for j in np.unique(index)])
    visit=t-min(t)
    trend=t/w
    if model=='ramp':
        z=np.column_stack([np.ones(len(t)),trend,sign,np.exp(-visit/7200.),np.exp(-(t-phase)/600.)])
    elif model=='orbit':
        z=np.column_stack([blocks,trend,sign])
    elif model=='global':
        z=np.column_stack([np.ones(len(t)),trend,sign])
    else: raise ValueError(model)
    flux=vec(tab,rate+'_rate')
    y=flux/np.median(flux[abs(trend)>.55]) if sum(abs(trend)>.55)>2 else flux/max(flux)
    def objective(params,all_info=False):
        x=z*(1.-deficit(grid,params)[:,None])
        b=np.linalg.lstsq(x,y,rcond=1.e-11)[0]
        if all_info: return b,x@b
        return y-x@b
    trials=[]
    for ratio,grazing,offset in [(.5,.15,0.),(.9,.45,-.055),(.8,.65,.055)]:
        start=np.array([offset,1.,ratio,grazing,np.clip(1.-np.min(y),.02,.95)])
        opt=least_squares(objective,start,bounds=([-.20,.55,.05,0.,.005],[.20,1.50,1.,.985,.99]),
                          max_nfev=200,xtol=1.e-9,ftol=1.e-11,gtol=1.e-11)
        trials.append(opt)
    best=min(trials,key=lambda r:r.cost)
    b,pred=objective(best.x,True)
    x=best.x
    dof=len(t)-len(b)-len(x)
    noise=np.sqrt(np.sum(best.fun**2)/dof)
    photon=1./np.sqrt(np.median(flux*vec(tab,'usable_s')))
    # With profiled linear coefficients the least-squares Jacobian includes
    # refitting of the linear trend and depths. Use the residual time column.
    j=best.jac
    v=j[:,0]-j[:,1:]@np.linalg.lstsq(j[:,1:],j[:,0],rcond=1.e-8)[0]
    se=max(noise,photon)*w/np.linalg.norm(v) if np.linalg.norm(v)>1.e-10 else np.inf
    ranges=[other.x[0]*w for other in trials if 2.*(other.cost-best.cost)<=9.*max(noise,photon)**2]
    flags=[]
    if not best.success: flags.append('convergence')
    if abs(x[0])>.19: flags.append('edge')
    if np.any(best.active_mask[1:]!=0): flags.append('shape_bound')
    if np.ptp(ranges)>max(3*se,5.): flags.append('multiple')
    result=dict(kic=tab[0]['kic'],visit=tab[0]['visit'],model=model,rate=rate,
             n=len(tab),delta_s=w*x[0],local_s=se,width_s=w*x[1],radius_ratio=x[2],
             normalized_impact=x[3],depth=x[4],rms_ppm=noise*1.e6,
             alt_span_s=np.ptp(ranges),flag='+'.join(flags) or 'ok')
    return result,pred,y


def run(development=False):
    obs=read(FOLDER/'flux02.csv' if development else EVENTS)
    output=[]
    curve=[]
    for visit in (('02',) if development else VALID):
        data=[r for r in obs if r['visit']==visit]
        for mode,rate in [('global','center'),('ramp','center'),('orbit','center'),
                          ('ramp','cumulative'),('ramp','wide')]:
            rec,pred,y=fit(data,mode,rate)
            output.append(rec)
            if rate=='center' and mode=='ramp':
                for r,m,c in zip(data,pred,y):
                    curve.append(dict(dataset=r['dataset'],visit=visit,kic=r['kic'],
                         flux=c,model=m,residual_ppm=(c-m)*1.e6))
            print(visit,mode,rate,np.round([rec['delta_s'],rec['local_s'],rec['rms_ppm'],rec['depth']],4),
                  rec['flag'],flush=True)
    write(FOLDER/'disks02.csv' if development else RESULT,output)
    write(FOLDER/'diskcurve02.csv' if development else OUT/'hst_disk_curves.csv',curve)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development',action='store_true')
    run(parser.parse_args().development)
