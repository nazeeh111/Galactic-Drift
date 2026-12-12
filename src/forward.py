"""Physically distinct profile and clock additions on real survey exposures."""
import os
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import secrets,hashlib
import numpy as np
from scipy.optimize import least_squares

from catalog import read,write,WORK
from field import IDS,DAY,SIM,OBS,DESIGN,CATALOG,Q0,Panel,vec
from tables import sha
from scan_disk import deficit,NODES
from field_challenge import inputs,pulse,RAW,KEP_LC
from blind import digest
from local_clock import REFERENCE,retime,aggregate

KEY=WORK/'forward.seed'
LOCK=SIM/'forward.sha256'
PUBLIC=SIM/'forward-seed.txt'
MASK=SIM/'forward_masked.csv'
PRED=SIM/'forward_estimates.csv'
SCORED=SIM/'forward_recovery.csv'
MODELS=SIM/'forward_profiles.csv'
LOST=SIM/'forward_exclusions.csv'
TAGS=['v'+str(i) for i in range(1,7)]
NAMES=['blank','clock','physical','strong','period','orbit_spots']
IDENTITY=('kic','kind','cycle','window')


def labels(seed):
    if digest(seed)!=LOCK.read_text().strip():raise ValueError('invalid commitment')
    def sort_key(label):return hashlib.sha256(b'profile'+seed+label.encode()).digest()
    return dict(zip(TAGS,sorted(NAMES,key=sort_key),strict=True)),(-1 if sort_key('sign')[0]<128 else 1)


def prepare(seed,path):
    # Separate the data generator from the blind analysis. The predictor only
    # needs the event arrays prepared here, with anonymous case identifiers.
    which,sign=labels(seed)
    path.mkdir(parents=True,exist_ok=True)
    rows=read(REFERENCE)
    p=Panel(rows)
    rng=np.random.default_rng(int(digest(seed)[:16],16))
    uniq,ix=np.unique(p.window,return_inverse=True)
    a=rng.uniform(-1.,1.,(len(uniq),4))
    clock=a[ix,0]+np.sum(p.dir*a[ix,1:],axis=1)
    clock+=(p.mission=='T')*(rng.uniform(2.,5.)+rng.uniform(-.002,.002)*3652.5*(p.t-1.))
    period=np.log([float(CATALOG[k]['period']) for k in IDS])
    b=(period-period.mean())/period.std()
    spur=np.array([b[IDS.index(k)] for k in p.id])*p.tau/Q0
    phases={k:rng.random() for k in IDS}
    psi=np.array([phases[k] for k in p.id])
    orbit=25.*np.sin(2*np.pi*(p.t/4.+psi))
    spot=.003*np.where(p.kind=='P',1.,-1.)*np.sin(2*np.pi*(p.t/.058+psi))
    null=np.zeros(len(rows))
    data={'blank':(null,null,null),'clock':(clock,null,null),
          'physical':(clock,sign*p.x,null),'strong':(clock,1000.*sign*p.x,null),
          'period':(clock,spur,null),'orbit_spots':(clock,orbit,spot)}
    for k in IDS:
        np.savez(path/(k+'-mask.npz'),**{tag:np.column_stack(data[which[tag]])[p.id==k]
                                      for tag in TAGS})


def profile(early,exposure):
    # Match a free uniform-disk profile to the exposure-integrated training
    # curve. Do not pass the instantaneous disk to the timing algorithms.
    x=np.linspace(-.8,.8,161)
    grid=x[:,None]+.5*exposure*NODES[None,:]
    target=early(x)
    def residual(q):
        return deficit(grid,(0.,*q))-target
    fits=[]
    for k,b in [(.5,.2),(.9,.6),(.25,.8)]:
        fits.append(least_squares(residual,[1.,k,b,1.],
                    bounds=([.35,.04,0.,.1],[1.6,1.,.975,2.]),max_nfev=240,
                    ftol=1.e-10,xtol=1.e-10))
    best=min(fits,key=lambda x:x.cost)
    w,k,b,amp=best.x
    return dict(width=w,radius_ratio=k,impact_fraction=b,normalization=amp,
                shape_rms=float(np.sqrt(np.mean(best.fun**2))),at_bound=int(any(best.active_mask)),
                converged=int(best.success))


def flux_delta(grid,shape,shift,depth):
    """Increase the relative flux when a positive delay moves ingress later."""
    params=tuple(shape[k] for k in ('width','radius_ratio','impact_fraction','normalization'))
    return depth*(deficit(grid,(0.,*params))-deficit(grid,(shift,*params)))


def identity(q):
    return tuple(q[c] for c in IDENTITY)


def remeasure(args):
    k,path=args
    rows=[r for r in read(REFERENCE) if r['kic']==k]
    bykey={(r['kind'],int(r['cycle'])):j for j,r in enumerate(rows)}
    obs={identity(r):r for r in read(OBS/'times.csv') if r['kic']==k}
    with np.load(path/(k+'-mask.npz'),allow_pickle=False) as z:
        masked={t:z[t] for t in TAGS}
    if any(m.shape!=(len(rows),3) for m in masked.values()):raise ValueError('incomplete mask')
    out=[];reject=[];seen=set();models={}
    for label,(x,y,s),w,exp,template in inputs(k):
        if label not in bykey: continue
        if label in seen:raise ValueError('duplicate event')
        seen.add(label)
        j=bykey[label];q=rows[j]
        kind=q['kind']
        if kind not in models:
            if exp!=KEP_LC:raise ValueError('need a Kepler profile')
            models[kind]=dict(kic=k,kind=kind,**profile(template,exp/w))
        shape=models[kind]
        t=x*w*DAY
        u=x-float(q['a_s'])/(w*DAY)
        depth=float(obs[identity(q)]['depth'])
        grid=u[:,None]+exp*NODES[None,:]/(2.*w)
        record=dict(index=j)
        # Only identical (rounded time, flux) pairs at this event share a fit.
        # A cache based on time coordinates alone would erase the signal.
        cache={}
        try:
            for tag,d in masked.items():
                clock,delay,spot=d[j]
                f=y if delay==0. else y+flux_delta(grid,shape,delay/(w*DAY),depth)
                if spot!=0.:f=f+spot*depth*pulse(u-delay/(w*DAY),exp/w)
                ans=retime((t+clock,f,s),template,w,cache.setdefault(f.tobytes(),{}))
                for c in ('a_s','sa_s','b_s','sb_s'):record[tag+'_'+c]=ans[c]
        except ValueError as error:
            reject.append({**{c:q[c] for c in IDENTITY},'reason':str(error)})
            continue
        out.append(record)
    if len(seen)!=len(rows):raise ValueError('unvisited event')
    write(path/(k+'.csv'),out)
    print(k,len(out),len(reject),flush=True)
    return list(models.values()),reject


def reduce(path,jobs,result,models,losses):
    for f in read(DESIGN/'products.csv'):
        if f['kic'] in IDS and sha(RAW/f['filename'])!=f['sha256']:
            raise ValueError('changed archive input')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        groups=list(pool.map(remeasure,[(k,path) for k in IDS]))
    write(models,[r for tab,fail in groups for r in tab])
    rejected=[r for tab,fail in groups for r in fail]
    if rejected:write(losses,rejected)
    else:losses.write_text(','.join((*IDENTITY,'reason'))+'\n')
    records=[]
    for k in IDS:
        seq=[q for q in read(REFERENCE) if q['kic']==k]
        for r in read(path/(k+'.csv')):records.append((seq[int(r['index'])],r))
    if len(records)+len(rejected)!=len(read(REFERENCE)):raise ValueError('event count')
    out=[]
    for t in ['base']+TAGS:
        events=[q if t=='base' else {**q,**{c:r[t+'_'+c] for c in ('a_s','sa_s','b_s','sb_s')}}
                for q,r in records]
        out.extend(dict(tag=t,**a) for a in aggregate(events))
    write(result,out)


def fit(table,output):
    r=read(table)
    z=[q for q in r if q['tag']=='base']
    key=lambda q:(q['kic'],q['kind'],q['window'],q['n'])
    records=[]
    for m in 'ab':
        p=Panel(z,method=m)
        base=p.solve()
        for tag in TAGS:
            rows=[q for q in r if q['tag']==tag]
            if list(map(key,z))!=list(map(key,rows)):raise ValueError('inconsistent coverage')
            new=Panel(rows,method=m,stars=p.stars)
            alt=new.solve()
            records.append(dict(tag=tag,method=m,bins=len(rows),events=int(vec(rows,'n').sum()),
                       baseline=base['theta'],se=base['se'],fixed=base['h']@(new.y-p.y),
                       refit=alt['theta']-base['theta'],refit_se=alt['se']))
    write(output,records)


def score(seed,estimates,path):
    names,sign=labels(seed)
    output=[]
    for r in read(estimates):
        name=names[r['tag']]
        truth=sign*{'physical':1,'strong':1000}.get(name,0)
        tol=.1*abs(truth) if truth else .02
        record=dict(**r,case=name,galactic_truth=truth)
        for key in ('fixed','refit'):
            verdict='pass' if abs(float(r[key])-truth)<tol else 'fail'
            record[key+'_criterion']='stress' if name in ('period','orbit_spots') else verdict
        output.append(record)
        print(name,r['method'],truth,round(float(r['fixed']),6),round(float(r['refit']),6),
              record['fixed_criterion'],record['refit_criterion'])
    write(path,output)


def main(step,jobs):
    folder=WORK/('forward_replay' if step in ('replay','verify') else 'forward')
    folder.mkdir(parents=True,exist_ok=True)
    if step=='seal':
        if KEY.exists() or LOCK.exists():raise ValueError('mask already committed')
        seed=secrets.token_hex(32).encode()+b'\n'
        KEY.write_bytes(seed)
        LOCK.write_text(digest(seed)+'\n')
    if step=='prepare':prepare(KEY.read_bytes(),folder)
    if step=='predict':
        reduce(folder,jobs,MASK,MODELS,LOST)
        fit(MASK,PRED)
    if step=='open':
        seed=KEY.read_bytes()
        score(seed,PRED,SCORED)
        PUBLIC.write_bytes(seed)
    if step in ('verify','replay'):
        seed=PUBLIC.read_bytes()
        table=MASK
        if step=='replay':
            prepare(seed,folder)
            table=folder/'windows.csv'
            reduce(folder,jobs,table,folder/'profiles.csv',folder/'losses.csv')
            if read(LOST)!=read(folder/'losses.csv'):raise ValueError('common support changed')
        fit(table,folder/'pred.csv')
        score(seed,folder/'pred.csv',folder/'score.csv')
        for a,b,c in zip(read(folder/'score.csv'),read(SCORED),read(PRED),strict=True):
            if any(b[k]!=v for k,v in c.items()): raise ValueError('original estimates changed')
            for k in ('tag','method','bins','events','case','galactic_truth','fixed_criterion','refit_criterion'):
                if a[k]!=b[k]: raise ValueError('assignment or verdict mismatch')
            for k in ('fixed','refit','se','baseline','refit_se'):
                np.testing.assert_allclose(float(a[k]),float(b[k]),atol=.01,rtol=1.e-5)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=('seal','prepare','predict','open','verify','replay'))
    ap.add_argument('--jobs',type=int,default=2)
    a=ap.parse_args()
    main(a.step,a.jobs)
