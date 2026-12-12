"""Post-discovery repair of the time-translation control on fixed sample windows.

A new assignment tests both absolute changes and differences. Existing case
files are immutable. Simulations are never included in the measurement catalog.
"""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
from collections import defaultdict
import hashlib
import secrets
import numpy as np
from field import OBS,SIM,DESIGN,Panel,IDS,DAY,DECADE,BASE,vec,shared_rows
from catalog import WORK,ROOT,read,write
from tables import sha
from photometry import RAW
from field_challenge import inputs
from timing import estimate
from blind import digest

KEY=WORK/'local_clock.seed'
LOCK=SIM/'local_clock.sha256'
PUBLIC=SIM/'local-clock-seed.txt'
REDUCED=SIM/'local_clock_masked.csv'
PRED=SIM/'local_clock_estimates.csv'
SCORED=SIM/'local_clock_recovery.csv'
REFERENCE=ROOT/'data/exploratory/local_times.csv'
TAGS=['m1','m2','m3','m4','m5']
NAMES=['blank','clock','drift_clock','antisymmetric','outer_orbit']


def mapping(seed):
    if digest(seed)!=LOCK.read_text().strip(): raise ValueError('commitment mismatch')
    def tag(s):return hashlib.sha256(seed+s.encode()).digest()
    return dict(zip(TAGS,sorted(NAMES,key=tag))),(-1 if tag('sign')[0]<128 else 1)


def additions(rows,seed):
    """Unknown to the timing function. All six time coordinates share flux samples."""
    assignment,sign=mapping(seed)
    p=Panel(rows)
    rng=np.random.default_rng(int(digest(seed)[:16],16))
    block,index=np.unique(p.window,return_inverse=True)
    alpha=rng.uniform(-1.,1.,len(block))
    b=rng.uniform(-1.,1.,(len(block),3))
    test=(p.mission=='T')
    clock=test*(rng.uniform(2.,5.)+rng.uniform(-.002,.002)*3652.5*(p.t-1.))
    clock+=alpha[index]+np.sum(p.dir*b[index],axis=1)
    phase={k:rng.uniform(0.,2.*np.pi) for k in IDS}
    source=15.*np.sin(2.*np.pi*p.t/2.5+np.array([phase[k] for k in p.id]))
    known={'blank':np.zeros(len(p.id)),'clock':clock,'drift_clock':clock+sign*p.x,
           'antisymmetric':clock+1000*sign*p.x*np.where(p.kind=='P',1.,-1.),
           'outer_orbit':clock+source}
    return np.column_stack([known[assignment[tag]] for tag in TAGS])


def prepare(seed,path):
    path.mkdir(parents=True,exist_ok=True)
    rows=read(OBS/'times.csv')
    shift=additions(rows,seed)
    for k in IDS: np.save(path/(k+'.npy'),shift[vec(rows,'kic',str)==k],allow_pickle=False)


def local_coordinate(t):
    """Center at the midpoint of the recorded sample support in seconds.

    Keep sub-cadence precision. A 10 microsecond grid bounds changes due to
    roundoff in subtracting the local origin. No injected quantity is an input.
    """
    c=(t[0]+t[-1])/2.
    return np.round(t-c,5),c


def retime(event,model,width,cache=None):
    t,f,s=event
    u,c=local_coordinate(t)
    # Equal local coordinates within one event imply identical fit inputs.
    # Cache by exact byte identity only. Each event has a separate cache
    # and fixed, unchanged flux/error arrays. No sharing between events.
    if cache is None: cache={}
    key=u.tobytes()
    if key not in cache: cache[key]=estimate((u/(width*DAY),f,s),model,width)
    answer=dict(cache[key])
    for m in 'ab': answer[m+'_s']+=c
    return answer


def refit(arg):
    k,path,no_cache=arg
    shift=np.load(path/(k+'.npy'),allow_pickle=False)
    original=[r for r in read(OBS/'times.csv') if r['kic']==k]
    lookup={(r['kind'],int(r['cycle'])):j for j,r in enumerate(original)}
    if shift.shape!=(len(lookup),len(TAGS)): raise ValueError('mask dimensions')
    output=[];lost=[];seen=set()
    for lab,(x,y,s),width,exp,model in inputs(k):
        if lab not in lookup:continue
        j=lookup[lab]
        if j in seen: raise ValueError('duplicate event')
        seen.add(j)
        original_t=x*width*DAY
        cache={}
        try:
            values={}
            for tag,delta in zip(['base']+TAGS,np.r_[0.,shift[j]],strict=True):
                answer=retime((original_t+delta,y,s),model,width,None if no_cache else cache)
                for q in ('a_s','b_s','sa_s','sb_s'): values[tag+'_'+q]=answer[q]
        except ValueError as error:
            lost.append(dict(kic=k,index=j,reason=str(error)))
            continue
        output.append(dict(index=j,**values))
    if len(seen)!=len(lookup): raise ValueError('missing original event')
    write(path/(k+'.csv'),output)
    if lost: write(path/(k+'-lost.csv'),lost)
    print(k,len(original),len(output),len(lost),flush=True)


def aggregate(rows):
    """Use an affine-invariant variance estimator within each fixed window.

    Project the event series off constant and time before evaluating scatter.
    For one or two dates use only the formal measurement floor plus 1 s.
    """
    by=defaultdict(list)
    for r in rows: by[(r['kic'],r['kind'],r['window'])].append(r)
    out=[]
    for (k,kind,label),part in sorted(by.items()):
        t=vec(part,'bkjd')
        x=t-t.mean()
        m=len(t)
        d=dict(kic=k,kind=kind,window=label,bkjd=t.mean(),
               second=np.mean(((t-BASE)*DAY/DECADE)**2),n=m)
        for method in 'ab':
            y=vec(part,method+'_s')
            s=vec(part,'s'+method+'_s')
            v=np.mean(s**2)
            if m>2:
                a=y-y.mean()
                e=a-x*((x@a)/(x@x))
                v=max(v,(e@e)/(m-2))
            d[method+'_s']=y.mean()
            d['s'+method+'_s']=np.sqrt(1.+v/m)
        out.append(d)
    return shared_rows(out)


def reduce(path,raw,reduced):
    original=read(OBS/'times.csv')
    rows=[]
    for k in IDS:
        base=[r for r in original if r['kic']==k]
        for a in read(path/(k+'.csv')):rows.append((base[int(a['index'])],a))
    merged=[]
    for tag in ['base']+TAGS:
        items=[{**{c:r[c] for c in ('kic','kind','cycle','window','bkjd')},
                **{c:w[tag+'_'+c] for c in ('a_s','b_s','sa_s','sb_s')}} for r,w in rows]
        if tag=='base': write(raw,items)
        merged.extend(dict(tag=tag,**q) for q in aggregate(items))
    write(reduced,merged)


def predict(source,dest):
    table=read(source)
    ref=[r for r in table if r['tag']=='base']
    key=lambda r:(r['kic'],r['kind'],r['window'],r['n'])
    estimates=[]
    for method in 'ab':
        p=Panel(ref,method=method)
        fit=p.solve()
        for tag in TAGS:
            z=[r for r in table if r['tag']==tag]
            if list(map(key,z))!=list(map(key,ref)): raise ValueError('misaligned masks')
            q=Panel(z,stars=p.stars,method=method)
            r=q.solve()
            estimates.append(dict(method=method,tag=tag,bins=len(z),events=int(sum(vec(z,'n'))),
                baseline=fit['theta'],baseline_se=fit['se'],fixed_change=fit['h']@(q.y-p.y),
                refit_change=r['theta']-fit['theta'],refit_se=r['se']))
    write(dest,estimates)


def score(seed,pred,dest):
    labels,sign=mapping(seed)
    out=[]
    for r in read(pred):
        name=labels[r['tag']]
        truth=sign if name=='drift_clock' else 0
        keep=name in ('blank','clock','drift_clock')
        err=max(abs(float(r[k])-truth) for k in ('refit_change','fixed_change'))
        verdict=('pass' if err<.02 else 'fail') if keep else 'stress'
        row=dict(**r,case=name,truth=truth,criterion=verdict)
        out.append(row)
        print(r['method'],name,truth,round(float(r['fixed_change']),6),
              round(float(r['refit_change']),6),verdict)
    write(dest,out)


def check(actual):
    for a,b,p in zip(read(actual),read(SCORED),read(PRED),strict=True):
        if any(b[k]!=v for k,v in p.items()): raise ValueError('predictions changed')
        for k in ('method','tag','bins','events','case','truth','criterion'):
            if a[k]!=b[k]: raise ValueError('mismatch '+k)
        for k in ('fixed_change','refit_change','baseline','baseline_se'):
            np.testing.assert_allclose(float(a[k]),float(b[k]),atol=.011,rtol=1.e-5)
        if a['criterion']=='fail': raise AssertionError('translation control failed')


def main(args):
    action=args.step
    path=WORK/('local_clock_replay' if action in ('replay','verify') else 'local_clock')
    path.mkdir(parents=True,exist_ok=True)
    if action=='seal':
        if KEY.exists() or LOCK.exists():raise ValueError('already committed')
        seed=secrets.token_hex(32).encode()+b'\n'
        KEY.write_bytes(seed)
        LOCK.write_text(digest(seed)+'\n')
        return
    if action=='open':
        score(KEY.read_bytes(),PRED,SCORED)
        PUBLIC.write_bytes(KEY.read_bytes())
        return
    if action=='prepare': return prepare(KEY.read_bytes(),path)
    if action=='verify':
        predict(REDUCED,path/'pred.csv')
    if action in ('predict','replay'):
        if action=='replay': prepare(PUBLIC.read_bytes(),path)
        for r in read(DESIGN/'products.csv'):
            if r['kic'] in IDS and sha(RAW/r['filename'])!=r['sha256']:
                raise ValueError('archive hash failed')
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(refit,[(k,path,args.no_cache) for k in IDS]))
        source=REDUCED if action=='predict' else path/'windows.csv'
        reduce(path,REFERENCE if action=='predict' else path/'ref.csv',source)
        predict(source,PRED if action=='predict' else path/'pred.csv')
    if action in ('replay','verify'):
        score(PUBLIC.read_bytes(),path/'pred.csv',path/'scores.csv')
        check(path/'scores.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['seal','prepare','predict','open','replay','verify'])
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--no-cache',action='store_true')
    main(parser.parse_args())
