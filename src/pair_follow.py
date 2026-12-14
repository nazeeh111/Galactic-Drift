"""Additional timing tests after the prescribed far-star extraction failed.

Only the measurement aperture in time changes. Retain cycle, eclipse kind
and reference ephemeris. Do not use the gap flux while making predictions.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from collections import Counter
import numpy as np
from scipy.stats import chi2
from catalog import read,write,ROOT
from field import DAY,BASE,DECADE,CATALOG,OUT,vec,OBS
from dr3_validation import (TARGETS,HERE,KEPLER,TESS,WINDOWS,EXPECTED,ValidationPanel,
    ensure_inputs,metadata,profile_data,stars,means,retime,solve,new_rows,conditional)
from photometry import tess,tess_tables,BRIDGE
from timing import KEP_LC,coverage,template,segments

EX=ROOT/'data/exploratory'
NEAR,FAR=TARGETS
RECOVERED=EX/'pair_recentered.csv'
MISSED=EX/'pair_rejections.csv'
GAP_PLAN=HERE/'additional_windows.csv'
PRED=HERE/'additional_predictions.csv'
GAP=EX/'additional_times.csv'
GAP_LOST=EX/'additional_losses.csv'
KINDS=('P','S')
METHODS=('a','b','g')


def offset(k):
    if k==NEAR:return 0.,0.
    t=CATALOG[k]
    ep,p,w,depth,swap=metadata(k,'P')
    if swap:raise ValueError('phase label')
    t0=float(t['t0_tess'])+BRIDGE
    pivot=round((t0-ep)/p)
    drift=float(t['tess_period'])-p
    return t0-ep-p*pivot-pivot*drift,drift


def late_windows(k,plan):
    a,b=offset(k)
    for win,(t,y,e,exp,provider) in tess(k,plan,True).items():
        for h in KINDS:
            ep,p,w,*_=metadata(k,h)
            for n,tc,d in segments(t,y,e,ep+a,p+b,w,exp):
                q=dict(kic=k,kind=h,cycle=n,window=win,bkjd=ep+p*n,n=len(d[0]),
                       provider=provider,width_d=w,exposure_s=exp*DAY,recenter_s=(tc-(ep+p*n))*DAY)
                if abs(q['recenter_s'])>p*DAY/4:raise ValueError('ambiguous cycle')
                yield q,d,w,exp


def extract(plan,targets,path,lost):
    ensure_inputs()
    rows=[];bad=[]
    for k in targets:
        tr={h:profile_data(k,h)[1] for h in KINDS}
        shapes={}
        for q,d,w,exp in late_windows(k,plan):
            h=q['kind'];s=q['recenter_s']
            if (h,exp) not in shapes:shapes[h,exp]=template(tr[h],KEP_LC/w,output_exposure=exp/w)
            try:
                if not coverage(d,exp/w):raise ValueError('coverage')
                x,f,e=d;t=x*w*DAY
                y=retime((t,f,e),shapes[h,exp],w)
            except ValueError as err:
                bad.append(dict(q,reason=str(err)))
                continue
            try:
                g,sg,_,_=solve(t,f,e,w*DAY)
                flag='ok'
            except ValueError as err:
                g=sg='';flag=str(err)
            r=dict(q,**{k:v for k,v in y.items() if k!='n'},g_s=g,sg_s=sg,global_flag=flag)
            for m in METHODS:
                col=m+'_s'
                if r[col]!='':r[col]+=s
                r['bjd_'+m]=2454833+q['bkjd']+r[col]/DAY if r[col]!='' else ''
            rows.append(r)
    print(path.name,Counter((q['kic'],q['kind']) for q in rows),Counter(q['reason'] for q in bad))
    write(path,rows)
    if bad:write(lost,bad)
    else:lost.write_text('kic,kind,cycle,window,reason\n')


def common():
    return read(TESS)+read(RECOVERED)


def posthoc():
    out=[]
    for m in METHODS:
        early=read(HERE/f'conditioning_{m}.csv')
        new=new_rows(common(),m)
        expected=read(EXPECTED)
        p=ValidationPanel(early+expected+new,stars(),m)
        beta,root,null=[np.load(HERE/(lbl+'_'+m+'.npy'),allow_pickle=False) for lbl in ('beta','root','null')]
        count=len(early)+len(expected)
        R,mu,field,C,q=conditional(p,p.z(),beta,root,null,count)
        joint=ValidationPanel(early+new,stars(),m)
        old=ValidationPanel(early,stars(),m).solve()
        full=joint.solve()
        np.testing.assert_allclose(q['se']**-2+old['se']**-2,full['se']**-2,rtol=2.e-5)
        np.testing.assert_allclose(q['chi']+old['chi2']+(old['theta']/old['se'])**2,
             full['chi2']+(full['theta']/full['se'])**2,rtol=2.e-5)
        for label,f in [('ephemeris',joint.solve('ephemeris')),('joint',full),
                ('matched',joint.difference('sky')),('distance',joint.solve(override=joint.tau*joint.star('d50')))]:
            out.append(dict(method=m,model=label,n=len(new),rank=len(R),null_chi2=q['chi'],
                  scale=f['theta'],se=f['se'],chi2=f['chi2'],dof=f['dof'],
                  units='A0/kpc' if label=='distance' else 'field'))
    write(OUT/'pair_recentered.csv',out)
    print(out[1])


def gap_plan():
    """Only dates outside the union of all original common spans plus a one-day buffer."""
    spans=[(float(q['btjd_start']),float(q['btjd_end'])) for q in read(WINDOWS)]
    rows=[]
    for k in TARGETS:
        t=tess_tables(k)['QLP']['times']
        t=np.unique(t[np.isfinite(t)])
        for lo,hi in ((3339.52,3506.60),(3559.19,3600.)):
            ok=(t>lo)&(t<hi)
            for a,b in spans:ok&=(t<a-1.)|(t>b+1.)
            part=t[ok]
            if len(part)<100:continue
            for segment in np.split(part,np.flatnonzero(np.diff(part)>3.)+1):
                if len(segment)<100 or np.ptp(segment)<2.:continue
                if abs(np.median(np.diff(segment))*DAY-200.)>2.:raise ValueError('cadence')
                rows.append(dict(near=k,far=k,window='U'+str(len(rows)+1),provider='QLP',
                           exposure_s=200,btjd_start=segment[0],btjd_end=segment[-1],n=len(segment),split='reserved'))
    write(GAP_PLAN,rows)
    return rows


def predict():
    if GAP.exists() or PRED.exists():raise ValueError('already frozen')
    plan=gap_plan()
    out=[]
    for r in plan:
        k=r['near']
        cat0,cat1=offset(k)
        t=tess_tables(k)['QLP']['times']
        t=np.unique(t[(t>=r['btjd_start'])&(t<=r['btjd_end'])])+BRIDGE
        for h in KINDS:
            ep,p,w,*_=metadata(k,h)
            train=[q for q in common() if q['kic']==k and q['kind']==h]
            assert len(train)>10
            j=vec(train,'cycle')
            if not np.all(np.isfinite(j)):raise ValueError('cycle')
            a=vec(train,'a_s');b=vec(train,'b_s')
            for n,tc,d in segments(t,t,t,ep+cat0,p+cat1,w,200./DAY):
                if not coverage(d,200./(w*DAY)):continue
                rec=dict(kic=k,kind=h,window=r['window'],cycle=n,bkjd=ep+p*n,
                         original_s=0.,catalog_s=(cat0+cat1*n)*DAY)
                for m,y in [('a',a),('b',b)]:
                    for deg in (1,2):
                        cf=np.polyfit((j-j.mean())/100.,y,deg)
                        rec[f'{m}{deg}_s']=np.polyval(cf,(n-j.mean())/100.)
                out.append(rec)
    write(PRED,out)
    print('Additional QLP timestamp forecast',len(plan),len(out))


def score():
    index=lambda r:tuple(r[k] for k in ('kic','kind','window','cycle'))
    dates={index(q):q for q in read(GAP)}
    rows=[]
    for k in TARGETS:
        for h in KINDS:
            pred=[q for q in read(PRED) if q['kic']==k and q['kind']==h]
            ok=[q for q in pred if index(q) in dates]
            if not ok:continue
            for m in 'ab':
                y=np.array([float(dates[index(q)][m+'_s']) for q in ok])
                for model in ('original','catalog',m+'1',m+'2'):
                    err=y-vec(ok,model+'_s')
                    rows.append(dict(kic=k,kind=h,method=m,model=model,planned=len(pred),used=len(ok),
                         median_s=np.median(err),median_abs_s=np.median(abs(err)),rms_s=np.sqrt(np.mean(err**2))))
    write(OUT/'additional_prediction.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['recover','prepare','reveal','score'])
    a=p.parse_args()
    if a.step=='recover':extract(read(WINDOWS),[FAR],RECOVERED,MISSED)
    if a.step=='prepare':posthoc();predict()
    if a.step=='reveal':
        if not PRED.exists():raise ValueError('publish forecast first')
        extract(read(GAP_PLAN),TARGETS,GAP,GAP_LOST)
        score()
    if a.step=='score':posthoc();score()
