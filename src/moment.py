"""Post-disclosure first moment of the missing light in individual real events.

C uses neither of the timing templates. It is a diagnostic proposed after the
reflection failure. Apply the already disclosed physical and clock challenges
to its real event windows. Do not modify the discovery sample or significance.
"""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from scipy.optimize import brentq
from catalog import read,write,ROOT,WORK
from field import OUT,OBS,IDS,DAY,Panel,SIM,DESIGN,vec
from timing import mad
from local_clock import local_coordinate,aggregate,REFERENCE
from forward import inputs,identity,MODELS,flux_delta,NODES,labels,PUBLIC,prepare,RAW,sha
from field_challenge import pulse

OBSERVED=ROOT/'data/exploratory/moment_dates.csv'
FAIL=ROOT/'data/exploratory/moment_losses.csv'
CASES=SIM/'moment_dates.csv'
FITS=OUT/'moment_observed.csv'
SCORES=SIM/'moment_response.csv'
DIR=WORK/'centroid'
TYPES=('clock','physical','strong','period','orbit_spots')


def value(t,y,e,w,exp):
    """Return the moment root, formal flux error and effective equivalent width.

    Time, duration and exposure are in seconds. The zero point is observed,
    and is independent of both injections and historical shape parameters.
    The outer linear baseline uses unweighted least squares. Retain its full
    derivative in the flux covariance, assuming independent sample errors.
    """
    if not len(t) or min(w,exp)<=0.:raise ValueError('input')
    u,mid=local_coordinate(t)
    x=u/w
    out=abs(x)>.85
    inside=abs(x)<.72
    if min(sum(x<-.85),sum(x>.85))<2 or sum(inside)<7:
        raise ValueError('edge_coverage')
    if max(np.diff(x[inside]))>max(.18,2.3*exp/w):raise ValueError('gap')
    z=np.column_stack((np.ones(len(x)),x))
    h=np.linalg.pinv(z[out])
    depth=z@(h@y[out])-y
    noise=max(mad(depth[out]),np.median(e),1.e-7)
    if sum(abs(x)<.18)<2 or np.median(depth[abs(x)<.18])<5*noise:raise ValueError('depth')
    a=np.minimum(np.gradient(x),1.5*exp/w)
    def terms(c):
        s=x-c
        phase=(abs(s)-.48)/.24
        win=.5*(1.+np.cos(np.pi*np.clip(phase,0.,1.)))
        dw=np.where((phase>0.)&(phase<1.),-np.pi/.48*np.sin(np.pi*phase)*np.sign(s),0.)
        return a*win*s,a*(win+s*dw),a*win
    def moment(c):return terms(c)[0]@depth
    if moment(-.12)<=0 or moment(.12)>=0:raise ValueError('bracket')
    center=brentq(moment,-.12,.12,xtol=2.e-14)
    f,df,area=terms(center)
    denom=df@depth
    if denom<=0 or area@depth<=0:raise ValueError('slope')
    # D = Z H y_out - y. A constant or linear baseline perturbation has
    # exactly zero influence. The implicit derivative is taken at the root.
    grad=-f.copy()
    grad[out]+=(f@z)@h
    if np.linalg.norm(grad@z)>1.e-10:raise ValueError('baseline_projection')
    sig=w*np.linalg.norm(grad*np.maximum(e,noise))/denom
    if not np.isfinite(sig) or sig<=0:raise ValueError('uncertainty')
    return mid+center*w,sig,w*(area@depth)


def source(k):
    seq=[r for r in read(REFERENCE) if r['kic']==k]
    ix={(r['kind'],int(r['cycle'])):j for j,r in enumerate(seq)}
    original={identity(r):r for r in read(OBS/'times.csv') if r['kic']==k}
    shape={r['kind']:{f:float(r[f]) for f in ('width','radius_ratio','impact_fraction','normalization')}
           for r in read(MODELS) if r['kic']==k}
    assignment,_=labels(PUBLIC.read_bytes())
    with np.load(DIR/(k+'-mask.npz'),allow_pickle=False) as z:
        mask={name:z[tag] for tag,name in assignment.items()}
    keep=[];rejected=[];perturbed=[];seen=set()
    for lab,(x,y,e),width,exp,model in inputs(k):
        if lab not in ix:continue
        if lab in seen:raise ValueError('duplicate label')
        seen.add(lab);j=ix[lab];r=seq[j]
        info={n:r[n] for n in ('kic','kind','cycle','window','bkjd')}
        w=width*DAY; step=exp*DAY;t=x*w
        try:base,se,area=value(t,y,e,w,step)
        except ValueError as exc:
            rejected.append(dict(**info,reason=str(exc)))
            continue
        keep.append(dict(**info,c_s=base,sc_s=se,bjd_c=2454833.+float(r['bkjd'])+base/DAY,
                        area_s=area,exposure_s=step))
        u=x-float(r['a_s'])/w
        grid=u[:,None]+exp*NODES[None,:]/(2.*width)
        dep=float(original[identity(r)]['depth'])
        for name in TYPES:
            clock,delay,spot=mask[name][j]
            f=y if delay==0. else y+flux_delta(grid,shape[lab[0]],delay/w,dep)
            if spot!=0.:f=f+spot*dep*pulse(u-delay/w,exp/width)
            try:
                ans,sig,_=value(t+clock,f,e,w,step)
                flag='ok'
            except ValueError as exc:
                ans=sig='';flag=str(exc)
            perturbed.append(dict(**info,case=name,delta_s=ans-base if flag=='ok' else '',
                                sc_s=sig,clock_s=clock,physical_s=delay,flag=flag))
    if len(seen)!=len(seq):raise ValueError('event count')
    print(k,len(keep),len(rejected),flush=True)
    return keep,rejected,perturbed


def raw(jobs):
    for r in read(DESIGN/'products.csv'):
        if r['kic'] in IDS and sha(RAW/r['filename'])!=r['sha256']:raise ValueError('archive hash')
    prepare(PUBLIC.read_bytes(),DIR)
    with ProcessPoolExecutor(max_workers=jobs) as pool:tables=list(pool.map(source,IDS))
    for i,path in enumerate([OBSERVED,FAIL,CASES]):
        rows=[item for star in tables for item in star[i]]
        if rows:write(path,rows)
        elif i==1:path.write_text('kic,kind,cycle,window,bkjd,reason\n')
        else:raise ValueError('empty results')


def block(rows):
    # Publish only C measurements. Reuse the validated two-column aggregation
    # on duplicate C columns, then take a single column for inference.
    return aggregate([dict(r,a_s=r['c_s'],sa_s=r['sc_s'],b_s=r['c_s'],sb_s=r['sc_s']) for r in rows])


def summarize():
    events=read(OBSERVED)
    if len(events)+len(read(FAIL))!=len(read(REFERENCE)):raise ValueError('loss count')
    means=block(events)
    output=[]
    p=Panel(means)
    for name,r in [('ephemeris',p.solve('ephemeris')),('joint',p.solve()),('matched',p.difference('sky')),
                   ('primary',Panel([r for r in means if r['kind']=='P']).solve()),
                   ('secondary',Panel([r for r in means if r['kind']=='S']).solve())]:
        output.append(dict(model=name,n=r.get('n_diff',r['rank']+r['dof']+1),scale=r['theta'],
                           formal_se=r['se'],chi2=r['chi2'],dof=r['dof']))
        print(name,round(r['theta'],1),round(r['se'],1),round(r['chi2'],1),r['dof'])
    write(FITS,output)
    cases=read(CASES)
    out=[]
    for name in TYPES:
        sub=[r for r in cases if r['case']==name]
        tab={identity(r):r for r in sub if r['flag']=='ok'}
        if len(sub)!=len(events):raise ValueError('case count')
        a=[r for r in events if identity(r) in tab]
        b=[dict(r,c_s=float(r['c_s'])+float(tab[identity(r)]['delta_s']),
                sc_s=tab[identity(r)]['sc_s']) for r in a]
        z=block(a);p=Panel(z);q=Panel(block(b),stars=p.stars)
        fit=p.solve()
        err=vec(list(tab.values()),'delta_s')-vec(list(tab.values()),'clock_s')-vec(list(tab.values()),'physical_s')
        rec=dict(case=name,common=len(a),loss=len(events)-len(a),n=int(sum(vec(z,'n'))),windows=len(z),
                 fixed_change=fit['h']@(q.y-p.y),refit_change=q.solve()['theta']-fit['theta'],
                 median_abs_transfer_s=np.median(abs(err)),absolute_max_s=max(abs(err)))
        out.append(rec)
        print(name,len(a),rec['fixed_change'],rec['refit_change'])
    write(SCORES,out)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--extract',action='store_true')
    ap.add_argument('--jobs',type=int,default=1)
    args=ap.parse_args()
    if args.extract:raw(args.jobs)
    summarize()
