"""Test physical transfer, arbitrary orbital origins and color response.

The generator is calibrated to a later Kepler interval from raw exposures.
The analyst sees anonymized predictions. Data membership is the intersection
of the three real timing reductions before a shared support check. For a new
archive use replay. Verify uses the released windows with no raw-data access.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import secrets
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from catalog import read,write,WORK
from field import Panel,SIM,IDS,DAY,DESIGN,vec,BASE
from field_challenge import inputs,RAW,KEP_LC
from tables import sha
from local_clock import REFERENCE,retime,aggregate
from moment import OBSERVED,value,block
from forward import identity
from blind import digest

KEY=WORK/'shape.seed'
LOCK=SIM/'shape.sha256'
PUBLIC=SIM/'shape-seed.txt'
PROFILE=SIM/'shape_profiles.csv'
MASK=SIM/'shape_masked.csv'
PRED=SIM/'shape_estimates.csv'
SCORE=SIM/'shape_recovery.csv'
LOSSES=SIM/'shape_losses.csv'
NAMES=('blank','clock','field','residual','affine','offsets','color')
TAGS=tuple(f'p{i+1}' for i in range(len(NAMES)))
COLUMNS=('a_s','sa_s','b_s','sb_s','c_s','sc_s')


def labels(seed):
    if digest(seed)!=LOCK.read_text().strip():raise ValueError('commitment')
    def index(name):return hashlib.sha256(seed+b'vanilla'+name.encode()).digest()
    return dict(zip(TAGS,sorted(NAMES,key=index),strict=True)),(-1 if index('orientation')[0]<128 else 1)


def support():
    c=read(OBSERVED)
    raw=read(REFERENCE)
    z={identity(q):q for q in raw}
    if len(z)!=len(raw) or len({identity(q) for q in c})!=len(c):raise ValueError('repeated events')
    table=[]
    for q in c:
        b=z[identity(q)]
        if b['bkjd']!=q['bkjd']:raise ValueError('time origin')
        table.append(dict(b,c_s=q['c_s'],sc_s=q['sc_s']))
    return table


def latent(p,rng,sign):
    """Return per-event (clock seconds, physical seconds, duration factor).

    Refit the affine part on every observed date in that stellar series.
    The field case is the sum of the affine and residual cases in true delays.
    Only the clock is a change to the reported sample times.
    """
    window,ix=np.unique(p.window,return_inverse=True)
    z=rng.uniform(-1.,1.,(len(window),4))
    clock=z[ix,0]+np.sum(z[ix,1:]*p.dir,axis=1)
    test=p.mission=='T'
    clock+=test*(rng.uniform(2.,5.)+rng.uniform(-.002,.002)*3652.5*(p.t-1.))
    x=sign*p.x
    affine=x.copy();offsets=x.copy()
    for k in np.unique(p.id):
        m=p.id==k
        a=np.column_stack((np.ones(m.sum()),p.t[m]))
        affine[m]=a@(np.linalg.pinv(a)@x[m])
        offsets[m]=a@rng.uniform(-2.,2.,2)
    ones=np.ones(len(x));zero=np.zeros(len(x))
    return dict(blank=(zero,zero,ones),clock=(clock,zero,ones),
          field=(clock,x,ones),residual=(clock,x-affine,ones),
          affine=(clock,affine,ones),offsets=(clock,offsets,ones),
          color=(clock,x,ones+.05*test))


def prepare(seed,folder):
    assignment,sign=labels(seed)
    folder.mkdir(exist_ok=True,parents=True)
    p=Panel(support())
    cases=latent(p,np.random.default_rng(int(digest(seed)[:16],16)),sign)
    for k in IDS:
        np.savez(folder/(k+'.npz'),**{tag:np.column_stack(cases[name])[p.id==k]
                                  for tag,name in assignment.items()})


def primitive(t,r,b):
    """Odd integral of a unit symmetric flat core with cosine shoulders."""
    x=np.abs(t)
    phase=np.clip((x-b*r)/(r*(1.-b)),0.,1.)
    return np.sign(t)*(np.minimum(x,b*r)+.5*(1.-b)*r*(phase+np.sin(np.pi*phase)/np.pi))


def model(x,step,r,b,mid=0.):
    if not (step>0 and 0.<=b<1. and r>0):raise ValueError('profile dimensions')
    u=x-mid
    return (primitive(u+.5*step,r,b)-primitive(u-.5*step,r,b))/step


def derive(k,kind,events):
    """No output of an eclipse timing method enters the shape or center fit."""
    t=[];f=[]
    for (x,y,e),w,exp in events:
        outside=abs(x)>.85
        a=np.column_stack((np.ones(len(x)),x))
        if sum(outside)<4:continue
        v=a@(np.linalg.pinv(a[outside])@y[outside])-y
        t.extend(x);f.extend(v)
    if len(t)<120:raise ValueError('late fold')
    t=np.array(t);f=np.array(f)
    step=exp/w
    groups=np.floor(t/.01).astype(int)
    pts=np.array([(np.median(t[groups==j]),np.median(f[groups==j])) for j in range(-70,70)
                 if sum(groups==j)>=2])
    if len(pts)<30:raise ValueError('insufficient phase bins')
    h=np.percentile(pts[:,1],96.)
    if h<=0:raise ValueError('weak profile')
    def diff(q):
        r,b,mid,d=q
        return d*model(pts[:,0],step,r,b,mid)-pts[:,1]/h
    fit=least_squares(diff,[.4,.12,0.,1.],bounds=([.10,0.,-.12,.05],[.68,.85,.12,2.5]),
        loss='soft_l1',f_scale=.04,ftol=1.e-11,xtol=1.e-11,gtol=1.e-11)
    if not fit.success:raise ValueError('failed shape calibration')
    r,b,mid,d=fit.x
    return dict(kic=k,kind=kind,n=len(events),bins=len(pts),radius=r,plateau=b,center=mid,
           depth=d*h,rms_fraction=np.sqrt(np.mean(diff(fit.x)**2))/d,bound=int(any(fit.active_mask)))


def anchor(x,f,step,shape):
    """Fit each observed center and depth with separate linear baselines."""
    a=np.column_stack((np.ones(len(x)),x))
    h=np.linalg.pinv(a)
    v=a@(h@f)-f
    def evaluate(t):
        m=model(x,step,shape['radius'],shape['plateau'],t)
        s=m-a@(h@m)
        depth=max(0.,(s@v)/(s@s))
        d=v-depth*s
        return d@d,depth
    probe=np.linspace(-.12,.12,13)
    center=probe[np.argmin([evaluate(t)[0] for t in probe])]
    fit=minimize_scalar(lambda t:evaluate(t)[0],bounds=(max(-.12,center-.02),min(.12,center+.02)),
                        method='bounded',options={'xatol':1.e-9})
    d=evaluate(fit.x)[1]
    if not fit.success or not np.isfinite(d) or d<=0.:raise ValueError('event anchor')
    return fit.x,d


def measure(args):
    k,folder=args
    table=[r for r in support() if r['kic']==k]
    ix={(r['kind'],int(r['cycle'])):j for j,r in enumerate(table)}
    if len(ix)!=len(table):raise ValueError('repeated cycle')
    with np.load(folder/(k+'.npz'),allow_pickle=False) as data:
        mask={tag:data[tag] for tag in TAGS}
    if any(a.shape!=(len(table),3) for a in mask.values()):raise ValueError('mask size')
    dat={};train={h:[] for h in 'PS'}
    for lab,d,width,ex,template in inputs(k):
        if lab not in ix:continue
        if lab in dat:raise ValueError('duplicate samples')
        q=table[ix[lab]]
        if q['window'][0]=='K' and float(q['bkjd'])>=BASE:
            if ex!=KEP_LC:raise ValueError('expected Kepler long cadence')
            train[lab[0]].append((d,width,ex))
        dat[lab]=(d,width,ex,template)
    if set(dat)!=set(ix):raise ValueError('missing event data')
    shapes={h:derive(k,h,e) for h,e in train.items()}
    raw=[];failed=[]
    for lab,j in ix.items():
        (x,f,e),width,exp,template=dat[lab]
        q=table[j]
        shape=shapes[lab[0]]
        w=width*DAY;step=exp/width
        t=x*w
        rec=dict(index=j)
        tag='anchor'
        try:
            mid,depth=anchor(x,f,step,shape)
            cache={}
            for tag,arr in mask.items():
                clock,delay,color=arr[j]
                y=f
                if delay:
                    r=shape['radius']*color;b=shape['plateau']
                    y=f+depth*(model(x,step,r,b,mid)-model(x,step,r,b,mid+delay/w))
                # Re-use results only for byte-identical flux and centered times.
                m=retime((t+clock,y,e),template,width,cache.setdefault(y.tobytes(),{}))
                m['c_s'],m['sc_s'],_=value(t+clock,y,e,w,exp*DAY)
                for col in COLUMNS:rec[tag+'_'+col]=m[col]
        except ValueError as err:
            failed.append(dict(kic=k,kind=q['kind'],cycle=q['cycle'],window=q['window'],
                               first_tag=tag,reason=str(err)))
            continue
        raw.append(rec)
    write(folder/(k+'.csv'),raw)
    print(k,len(raw),len(failed),flush=True)
    return list(shapes.values()),failed


def windows(events):
    ab=aggregate(events)
    c=block(events)
    out=[]
    for l,r in zip(ab,c,strict=True):
        if any(l[q]!=r[q] for q in ('kic','kind','window','n','bkjd','second')):
            raise ValueError('windows differ')
        out.append(dict(l,c_s=r['a_s'],sc_s=r['sa_s']))
    return out


def reduce(folder,jobs,mask,profiles,loss):
    for f in read(DESIGN/'products.csv'):
        if f['kic'] in IDS and sha(RAW/f['filename'])!=f['sha256']:raise ValueError('input hash')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        table=list(pool.map(measure,[(k,folder) for k in IDS]))
    write(profiles,[r for a,b in table for r in a])
    bad=[r for a,b in table for r in b]
    if bad:write(loss,bad)
    else:loss.write_text('kic,kind,cycle,window,first_tag,reason\n')
    pairs=[]
    sup=support()
    for k in IDS:
        src=[r for r in sup if r['kic']==k]
        pairs.extend((src[int(q['index'])],q) for q in read(folder/(k+'.csv')))
    if len(pairs)+len(bad)!=len(sup):raise ValueError('missing events')
    out=[]
    for tag in ('base',)+TAGS:
        records=[q if tag=='base' else dict(q,**{c:d[tag+'_'+c] for c in COLUMNS}) for q,d in pairs]
        out.extend(dict(tag=tag,**r) for r in windows(records))
    write(mask,out)


def predict(mask,dest):
    data=read(mask)
    ref=[q for q in data if q['tag']=='base']
    out=[]
    for m in 'abc':
        p=Panel(ref,method=m)
        base=p.solve()
        for tag in TAGS:
            rows=[q for q in data if q['tag']==tag]
            if len(ref)!=len(rows):raise ValueError('window count')
            if any(r[c]!=u[c] for r,u in zip(ref,rows) for c in ('kic','kind','window','n','bkjd','second')):
                raise ValueError('support changes')
            q=Panel(rows,stars=p.stars,method=m)
            s=q.solve()
            out.append(dict(tag=tag,method=m,windows=len(ref),events=int(vec(ref,'n').sum()),
              base=base['theta'],formal=base['se'],fixed=base['h']@(q.y-p.y),
              refit=s['theta']-base['theta'],refit_se=s['se']))
    write(dest,out)


def score(seed,pred,dest):
    which,sign=labels(seed)
    out=[]
    for q in read(pred):
        key=which[q['tag']]
        truth=sign if key in ('field','residual','color') else 0
        tol=.1 if truth else .02
        row=dict(q,case=key,truth=truth)
        for col in ('fixed','refit'):
            row[col+'_check']='pass' if abs(float(q[col])-truth)<tol else 'fail'
        out.append(row)
        print(q['method'],key,truth,round(float(q['fixed']),5),round(float(q['refit']),5))
    write(dest,out)


def run(step,jobs):
    folder=WORK/('shape_replay' if step in ('replay','verify') else 'shape_blind')
    folder.mkdir(exist_ok=True,parents=True)
    if step=='seal':
        if LOCK.exists() or KEY.exists():raise ValueError('commitment exists')
        seed=secrets.token_hex(32).encode()+b'\n'
        KEY.write_bytes(seed)
        LOCK.write_text(digest(seed)+'\n')
    if step=='prepare':prepare(KEY.read_bytes(),folder)
    if step=='predict':
        reduce(folder,jobs,MASK,PROFILE,LOSSES)
        predict(MASK,PRED)
    if step=='open':
        if not PRED.exists():raise ValueError('predict first')
        seed=KEY.read_bytes()
        score(seed,PRED,SCORE)
        PUBLIC.write_bytes(seed)
    if step in ('replay','verify'):
        seed=PUBLIC.read_bytes()
        mask=MASK
        if step=='replay':
            prepare(seed,folder)
            mask=folder/'windows.csv'
            reduce(folder,jobs,mask,folder/'profiles.csv',folder/'losses.csv')
            if read(folder/'losses.csv')!=read(LOSSES):raise ValueError('losses differ')
        predict(mask,folder/'predictions.csv')
        score(seed,folder/'predictions.csv',folder/'scores.csv')
        for a,b,p in zip(read(folder/'scores.csv'),read(SCORE),read(PRED),strict=True):
            if any(b[k]!=v for k,v in p.items()):raise ValueError('published prediction changed')
            for c in ('tag','method','windows','events','case','truth','fixed_check','refit_check'):
                if a[c]!=b[c]:raise ValueError('changed case or outcome')
            for c in ('formal','refit_se','fixed','refit','base'):
                np.testing.assert_allclose(float(a[c]),float(b[c]),rtol=2.e-5,atol=.01)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=('seal','prepare','predict','open','verify','replay'))
    ap.add_argument('--jobs',type=int,default=2)
    args=ap.parse_args()
    run(args.step,args.jobs)
