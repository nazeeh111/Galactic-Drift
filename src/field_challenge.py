"""Supplemental, end-to-end masked transfer test on the matched survey.

Use replay for a full reconstruction from archive files. Use verify for an
offline re-fit from the archived masked window summaries. No assignments
are passed to the event timing or regression stages.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import secrets
from pathlib import Path
import numpy as np
from scipy.special import erf
from catalog import WORK,ROOT,read,write
from field import BASE,IDS,DESIGN,OBS,SIM,CATALOG,Panel,vec,DAY,Q0,DECADE,shared_rows
from extract import metadata,aggregate
from photometry import kepler,tess,RAW
from timing import segments,coverage,template,estimate,KEP_LC
from tables import sha
from blind import clock_vector,digest

KEY=WORK/'field_injection.seed'
PUBLIC=SIM/'survey-seed.txt'
LOCK=SIM/'survey.sha256'
ARCHIVED=SIM/'survey_masked_windows.csv'
PRED=SIM/'survey_masked_estimates.csv'
SCORED=SIM/'survey_recovery.csv'
TAGS=['u'+str(i) for i in range(1,7)]
CASES=['blank','clock','signal','strong','period','companion_spot']


def commitment():
    WORK.mkdir(exist_ok=True)
    if LOCK.exists() or KEY.exists(): raise ValueError('a commitment already exists')
    seed=secrets.token_hex(32).encode('ascii')+b'\n'
    KEY.write_bytes(seed)
    LOCK.write_text(digest(seed)+'\n')


def assignments(seed):
    if digest(seed)!=LOCK.read_text().strip(): raise ValueError('invalid commitment')
    def order(q): return hashlib.sha256(b'survey_'+seed+q.encode()).digest()
    return dict(zip(TAGS,sorted(CASES,key=order))),(-1 if order('sign')[0]<128 else 1)


def mask(seed,folder):
    """Translate assigned event timestamps, holding sampling and flux fixed.

    An extra shape perturbation in one contamination arm is integrated over
    each individual exposure in the event-fitting stage.
    """
    labels,sign=assignments(seed)
    rows=read(OBS/'times.csv')
    p=Panel(rows)
    # The panel window index is computed once across the union of all stars.
    clock,sky=clock_vector(p)
    common=clock+sky
    logp=np.log([float(CATALOG[k]['period']) for k in IDS])
    coef=10.*(logp-logp.mean())/logp.std()
    source=np.array([coef[IDS.index(k)] for k in p.id])*p.tau/Q0
    phase=np.array([int(hashlib.sha256(seed+k.encode()).hexdigest()[:8],16)/2**32 for k in p.id])
    delay=25.*np.sin(2*np.pi*(p.t/4.+phase))
    depth=vec(rows,'depth')
    anomaly=.003*depth*np.where(p.kind=='P',1.,-1.)*np.sin(2*np.pi*(p.t/.058+phase))
    zero=np.zeros(len(p.id))
    model={'blank':(zero,zero),'clock':(common,zero),
           'signal':(common+sign*p.x,zero),'strong':(common+sign*1000.*p.x,zero),
           'period':(common+source,zero),'companion_spot':(common+delay,anomaly)}
    folder.mkdir(parents=True,exist_ok=True)
    for k in IDS:
        keep=p.id==k
        np.savez(folder/(k+'.npz'),**{tag:np.column_stack(model[labels[tag]])[keep] for tag in TAGS})


def pulse(x,exp):
    """Boxcar-averaged Gaussian feature of width 0.08 durations, centered on egress."""
    u=x-.21
    return np.sqrt(np.pi)*.08/(2*exp)*(erf((u+exp/2)/.08)-erf((u-exp/2)/.08))


def inputs(k):
    plan=read(DESIGN/'tess_windows.csv')
    tk,yk,ek=kepler(k)
    tt=tess(k,plan,reveal=True)
    for kind in 'PS':
        ep,p,width,*_=metadata(k,kind)
        kk=list(segments(tk,yk,ek,ep,p,width,KEP_LC))
        tr=[d for _,tc,d in kk if tc<700 and coverage(d,KEP_LC/width)]
        cache={}
        for window,samples,exp in [('K',kk,KEP_LC)]+[(w,segments(t,y,s,ep,p,width,e),e)
                for w,(t,y,s,e,_) in tt.items()]:
            if exp not in cache: cache[exp]=template(tr,KEP_LC/width,output_exposure=exp/width)
            for cyc,tc,d in samples:
                yield (kind,cyc),d,width,exp,cache[exp]


def refit_star(arg):
    k,folder=arg
    input_file=folder/(k+'.npz')
    rows=[r for r in read(OBS/'times.csv') if r['kic']==k]
    index={(r['kind'],int(r['cycle'])):j for j,r in enumerate(rows)}
    if len(rows)!=len(index): raise ValueError('duplicate event')
    with np.load(input_file,allow_pickle=False) as archive:
        variants={tag:archive[tag] for tag in TAGS}
    if any(a.shape!=(len(rows),2) for a in variants.values()): raise ValueError('mask dimensions')
    collected=[]
    done=set()
    for key,(x,y,s),width,exp,model in inputs(k):
        if key not in index: continue
        if key in done: raise ValueError('duplicate event window')
        done.add(key)
        j=index[key]
        rec=rows[j]
        try:
            vals={}
            for tag,coeffs in variants.items():
                shift,feature=coeffs[j]
                changed=y if feature==0. else y+feature*pulse(x,exp/width)
                result=estimate((x+shift/(width*DAY),changed,s),model,width)
                vals.update({tag+'_'+c:result[c] for c in ('a_s','b_s','sa_s','sb_s')})
        except ValueError:
            # Common support across all variants. Never replace an ineligible event.
            continue
        collected.append(dict(index=j,**vals))
    if done!=set(index): raise ValueError('missing base events for '+k)
    write(folder/(k+'.csv'),collected)
    print('Completed',k,'base',len(index),'retained',len(collected),flush=True)


def refit(folder,jobs):
    # Use precisely the release files recorded before the original unblinding.
    for r in read(DESIGN/'products.csv'):
        if r['kic'] in IDS and sha(RAW/r['filename'])!=r['sha256']:
            raise ValueError('changed input '+r['filename'])
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        list(workers.map(refit_star,[(k,folder) for k in IDS]))


def reduce(folder,output):
    rows=read(OBS/'times.csv')
    aligned=[]
    for k in IDS:
        data=[r for r in rows if r['kic']==k]
        for r in read(folder/(k+'.csv')): aligned.append((data[int(r['index'])],r))
    baseline=shared_rows(aggregate([r for r,_ in aligned]))
    kept=[]
    key=lambda r:(r['kic'],r['kind'],r['window'])
    for tag in ['base']+TAGS:
        data=[{**r,**{c:w[tag+'_'+c] for c in ('a_s','b_s','sa_s','sb_s')}} for r,w in aligned] if tag!='base' else []
        bins=shared_rows(aggregate(data)) if data else baseline
        if list(map(key,bins))!=list(map(key,baseline)): raise ValueError('common support changed')
        for r in bins:
            # A timing and error summary only. No raw photometric samples are released.
            kept.append(dict(tag=tag,**{c:r[c] for c in ('kic','kind','window','bkjd','second','n',
                                                       'a_s','b_s','sa_s','sb_s')}))
    write(output,kept)


def fit_masks(source,path):
    table=read(source)
    base=[r for r in table if r['tag']=='base']
    results=[]
    for method in 'ab':
        p=Panel(base,method=method)
        frozen=p.solve()
        key=lambda r:(r['kic'],r['kind'],r['window'],r['n'])
        for tag in TAGS:
            new=[r for r in table if r['tag']==tag]
            if list(map(key,new))!=list(map(key,base)): raise ValueError('alignment failed')
            q=Panel(new,stars=p.stars,method=method)
            adaptive=q.solve()
            results.append(dict(tag=tag,method=method,bins=len(base),events=int(sum(vec(base,'n'))),
                baseline=frozen['theta'],frozen_se=frozen['se'],fixed_change=frozen['h']@(q.y-p.y),
                adaptive_se=adaptive['se'],adaptive_change=adaptive['theta']-frozen['theta']))
    write(path,results)


def reveal(seed,path,output):
    labels,sign=assignments(seed)
    rows=read(path)
    for row in rows:
        which=labels[row['tag']]
        control=next(r for r in rows if labels[r['tag']]=='clock' and r['method']==row['method'])
        row.update(case=which,galactic_truth=sign*{'signal':1,'strong':1000}.get(which,0),
            fixed_vs_clock=float(row['fixed_change'])-float(control['fixed_change']),
            adaptive_vs_clock=float(row['adaptive_change'])-float(control['adaptive_change']))
    write(output,rows)
    for r in rows:
        print(r['method'],r['case'],r['galactic_truth'],
            *[round(float(r[c]),6) for c in ('fixed_change','adaptive_change','fixed_vs_clock','adaptive_vs_clock')])


def run(mode,jobs):
    folder=WORK/('survey_replay' if mode in ('replay','verify') else 'survey_blind')
    if mode=='seal': return commitment()
    if mode=='prepare': return mask(KEY.read_bytes(),folder)
    if mode=='predict':
        refit(folder,jobs)
        reduce(folder,ARCHIVED)
        return fit_masks(ARCHIVED,PRED)
    if mode=='open':
        reveal(KEY.read_bytes(),PRED,SCORED)
        PUBLIC.write_bytes(KEY.read_bytes())
        return
    seed=PUBLIC.read_bytes()
    folder.mkdir(parents=True,exist_ok=True)
    source=ARCHIVED
    if mode=='replay':
        mask(seed,folder)
        refit(folder,jobs)
        source=folder/'windows.csv'
        reduce(folder,source)
    fit_masks(source,folder/'estimates.csv')
    reveal(seed,folder/'estimates.csv',folder/'recovery.csv')
    for a,b,c in zip(read(folder/'recovery.csv'),read(SCORED),read(PRED),strict=True):
        if any(b[name]!=val for name,val in c.items()): raise ValueError('estimates changed on reveal')
        if any(a[key]!=b[key] for key in ('tag','method','case','events','bins','galactic_truth')):
            raise ValueError('mapping mismatch')
        for key in ('fixed_change','adaptive_change','baseline','adaptive_se','frozen_se'):
            np.testing.assert_allclose(float(a[key]),float(b[key]),rtol=1.e-5,atol=.02)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=['seal','prepare','predict','open','verify','replay'])
    ap.add_argument('--jobs',type=int,default=2)
    args=ap.parse_args()
    run(args.step,args.jobs)
