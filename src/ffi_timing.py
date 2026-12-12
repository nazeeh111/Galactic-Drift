"""TESS FFI photometry timed against the independently frozen Kepler forecasts.

These targets are controls outside the seven-pair field. The timestamp column
in the archive is a CCD reference and needs a target-dependent adjustment.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from collections import defaultdict
from functools import lru_cache
import numpy as np
from field import DAY,vec,OBS,OUT,onehot
from catalog import read,write
from go17505 import elements,starfile,TIMES,PLAN
from photometry import clean, normalize
from timing import KEP_LC,coverage,segments,template,mad,shift,background
from local_clock import local_coordinate
from global_reflection import solve
from tess_reference import FOLLOW,STARS,FORECAST
from ffi_cut import DATA,EVENTS
from tables import sha
from projection import fit

LIB=FOLLOW/'ffi_profiles.csv'
RESULT=OBS/'ffi_times.csv'
AUX=OUT/'ffi_alternatives.csv'
SUMMARY=OUT/'ffi_summary.csv'
HISTORY=OUT/'ffi_comparison.csv'
COLUMN=OUT/'ffi_epoch_offsets.csv'
key=lambda r:(r['kic'],r['kind'],r['cycle'])


def train():
    curves={'width':np.linspace(0.,1.,4001)}
    hashes={q['kic']:q['sha256'] for q in read(PLAN)}
    for k in sorted(STARS):
        path=starfile(k)[0]
        if sha(path)!=hashes[k]: raise ValueError('changed KEB data')
        t,y,e=np.loadtxt(path,usecols=[0,6,7]).T
        t,y,e=normalize(*clean(t-54833.,y,e))
        for kind in 'PS':
            ep,p,w,_=elements(STARS[k],kind)
            early=[d for n,tc,d in segments(t,y,e,ep,p,w,KEP_LC)
                   if tc<700 and coverage(d,KEP_LC/w)]
            for cadence in (1800,600,200):
                fn=template(early,KEP_LC/w,output_exposure=cadence/(DAY*w))
                curves[f'k{k}_{kind}_{cadence}']=fn(curves['width'])
    write(LIB,[dict(zip(curves,r)) for r in zip(*curves.values())])


@lru_cache()
def model(k,kind,cadence):
    cols=read(LIB)
    x=vec(cols,'width')
    y=vec(cols,f'k{k}_{kind}_{cadence}')
    return lambda u:np.interp(abs(u),x,y,right=0.)


def event(index,pred,samples,rate='aperture',delivered=False):
    k,kind,n=key(pred)
    w=float(pred['nominal_width_days'])
    width=w*DAY
    exp=int(index['cadence_s'])
    t=vec(samples,'dt_s')
    change=vec(samples,'change_s')
    reference=float(pred['bjd_tdb'])
    rec=dict(kic=k,kind=kind,cycle=n,sector=index['sector'],n=len(t),cadence_s=exp,
             kepler_bjd_tdb=reference,kepler_se_s=pred['kepler_se_s'],
             centroid_pixels=index['centroid_pixels'],peak_pixels=index['peak_pixels'],
             correction_s=np.median(change) if len(t) else '',model_s=pred['model_s'],
             shk_s=pred['shk_s'],a_s='',sa_s='',b_s='',sb_s='',bjd_a='',bjd_b='',
             depth='',sigma_flux='',wing_depth='',b_local_minus_global_s='',
             a_flag='',b_flag='')
    if delivered:t=t-change
    if index['status']!='usable':return dict(rec,a_flag=index['status'],b_flag=index['status'])
    if len(t)<13 or not coverage((t/width,t,t),exp/width):
        return dict(rec,a_flag='coverage',b_flag='coverage')
    u,c=local_coordinate(t)
    x=u/width
    v=vec(samples,rate)
    z=abs(x)>.85
    if sum(z)<4 or np.median(v[z])<=0.:return dict(rec,a_flag='background',b_flag='background')
    flux=v/np.median(v[z])
    bg=background(x,flux)
    if bg is None:return dict(rec,a_flag='baseline',b_flag='baseline')
    e=vec(samples,'err')/np.median(v[z])
    if rate!='aperture':e*=np.sqrt({'wide':25/9,'center':1/9}[rate])
    e=np.where(np.isfinite(e)&(e>bg[1]/50)&(e<bg[1]*20),e,max(bg[1],1.e-6))
    center=abs(x)<.18
    depth=-np.median(bg[0][center]) if sum(center)>=2 else 0.
    rec.update(wing_depth=depth)
    try:
        a,s,d,sig,slope=shift(x,flux,e,model(k,kind,exp))
        seconds=a*width+c
        rec.update(a_s=seconds,sa_s=s*width,depth=d,sigma_flux=sig,
                   bjd_a=reference+seconds/DAY,a_flag='ok')
    except ValueError as err:
        if str(err) not in ('baseline','shape_or_depth'):raise
        rec['a_flag']=str(err)
    try:
        if depth<5*max(bg[1],np.median(e)):raise ValueError('depth')
        b,se,delta,gap=solve(t,flux,e,width)
        rec.update(b_s=b,sb_s=se,bjd_b=reference+b/DAY,
                   b_local_minus_global_s=delta,b_flag='ok')
    except ValueError as err:
        if str(err) not in ('wing','gap','edge','baseline','depth','flat'):raise
        rec['b_flag']=str(err)
    return rec


def measure():
    pred={key(r):r for r in read(FORECAST)}
    index=read(EVENTS)
    lookup=defaultdict(list)
    for r in read(DATA):lookup[key(r)+(r['sector'],)].append(r)
    primary=[];extra=[]
    for q in index:
        group=lookup[key(q)+(q['sector'],)]
        if len(group)!=int(q['n']):raise ValueError('index mismatch')
        primary.append(event(q,pred[key(q)],group))
        for rate,old in [('wide',False),('center',False),('aperture',True)]:
            r=event(q,pred[key(q)],group,rate,old)
            extra.append(dict(aperture=rate,ccd_time=int(old),**r))
    write(RESULT,primary)
    write(AUX,extra)


def summarize():
    table=read(RESULT)
    sensitivity=read(AUX)
    out=[]
    for k in STARS:
        for kind in 'PS':
            q=[r for r in table if r['kic']==k and r['kind']==kind]
            for m in 'ab':
                rows=[r for r in q if r[m+'_flag']=='ok']
                ratios={}
                for name,old in [('wide',0),('center',0),('aperture',1)]:
                    comp={key(r):r for r in sensitivity if r['aperture']==name and
                          int(r['ccd_time'])==old and r[m+'_flag']=='ok'}
                    delta=[float(comp[key(r)][m+'_s'])-float(r[m+'_s']) for r in rows if key(r) in comp]
                    lab='ccd' if old else name
                    ratios[lab+'_common']=len(delta)
                    ratios[lab+'_med_abs_s']=np.median(abs(np.array(delta))) if delta else ''
                vals=vec(rows,m+'_s')
                out.append(dict(kic=k,kind=kind,method=m,opportunities=len(q),kept=len(rows),
                   median_s=np.median(vals) if len(rows) else '',
                   mad_s=mad(vals) if len(rows)>1 else '',
                   median_formal_s=np.median(vec(rows,'s'+m+'_s')) if rows else '',
                   far_centers=sum(float(r['centroid_pixels'] or 99)>1.5 for r in rows),**ratios))
                print(k,kind,m,len(q),len(rows),
                       np.round([np.median(vals),mad(vals)],2) if len(rows) else '-',flush=True)
    write(SUMMARY,out)


def cov(rows,old,method):
    # All contrasts use method A in the historical reference, even if the
    # independent *new* midpoint is measured using B. Retain shared old errors.
    out=np.diag(vec(rows,'s'+method+'_s')**2)
    for kind in 'PS':
        j=np.where(vec(rows,'kind',str)==kind)[0]
        if not len(j):continue
        former=[r for r in old if r['kind']==kind]
        h=np.column_stack((np.ones(len(former)),vec(former,'cycle')))
        v=np.linalg.inv((h.T/vec(former,'sa_s')**2)@h)
        n=np.column_stack((np.ones(len(j)),vec(rows,'cycle')[j]))
        part=n@v@n.T
        np.testing.assert_allclose(np.sqrt(np.diag(part)),vec(rows,'kepler_se_s')[j],rtol=1.e-6)
        out[np.ix_(j,j)]+=part
    return out


def compare():
    # The fixed-ramp delta chi-square is only a point hypothesis. A comparison
    # with an uncertain HST time needs ffi_consistency.py and its shared
    # ephemeris covariance.
    # Normalize curvature to the HST primary epoch for each source. Fits
    # here use TESS and its Kepler reference only. No HST flux is in them.
    times=read(RESULT)
    ref={key(q):q for q in read(FORECAST)}
    r0={r['kic']:float(r['response_s_per_A0']) for r in read(OUT/'go17505_design_response.csv')}
    disk={r['kic']:float(r['delta_s']) for r in read(OUT/'hst_disks.csv')
          if r['rate']=='center' and r['model']=='ramp'}
    rows=[]
    for k in sorted(STARS):
        old=[q for q in read(TIMES) if q['kic']==k]
        for method in 'ab':
            for label in ['P','S','PS']:
                data=[r for r in times if r['kic']==k and r['kind'] in label and r[method+'_flag']=='ok']
                if len(data)<3: continue
                date=vec(data,'kepler_bjd_tdb')
                x=np.array([float(ref[key(r)]['response_s_per_A0'])/r0[k] for r in data])
                y=vec(data,method+'_s')
                s=cov(data,old,method)
                sectors=onehot(vec(data,'sector',str))
                u=np.ones(len(x))
                for name,z in [('absolute',u[:,None]*0.),('offset',u[:,None]),
                               ('offset_rate',np.column_stack((u,(date-np.mean(date))/365.25))),
                               ('sector',sectors)]:
                    q=dict(kic=k,stream=label,method=method,clock=name,n=len(x),estimate_s='alias',
                        formal_s='inf',scaled_s='inf',chi2='',dof='',predicted_hst_ramp_s=disk[k],
                        delta_chi2_zero='',delta_chi2_fixed_ramp='')
                    try: result=fit(x,y,z,s)
                    except ValueError as err:
                        if 'identifiable' not in str(err): raise
                    else:
                        a=result['theta'];sig=result['se'];dof=result['dof'];chi=result['chi2']
                        q.update(estimate_s=a,formal_s=sig,
                              scaled_s=sig*np.sqrt(max(1.,chi/dof)) if dof>0 else 'inf',
                              chi2=chi,dof=dof,delta_chi2_zero=(a/sig)**2,
                              delta_chi2_fixed_ramp=((a-disk[k])/sig)**2)
                    rows.append(q)
    write(HISTORY,rows)
    for r in rows:
        if r['stream']=='PS' and r['method']=='a' and r['clock'] in ('absolute','offset','offset_rate'):
            print(r['kic'],r['clock'],*[round(float(r[k]),2) if r[k]!='alias' else 'alias'
                for k in ('estimate_s','formal_s','scaled_s')])


def run():
    measure()
    summarize()
    compare()


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--train',action='store_true')
    args.add_argument('--profiles-only',action='store_true')
    choice=args.parse_args()
    if choice.train or choice.profiles_only:train()
    if not choice.profiles_only:run()
