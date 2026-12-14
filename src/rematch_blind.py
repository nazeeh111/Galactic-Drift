"""New assignment on the DR3 sample. Matched and widened supports are separate."""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,hashlib,secrets
import numpy as np
from catalog import read,write,WORK
from field import SIM,DESIGN,vec,BASE,DAY
from dr3_validation import (IDS,ValidationPanel,means,stars,REFERENCE,KEPLER,TESS,
                           TARGETS,WINDOWS,ensure_inputs,profile_data)
from pair_follow import late_windows,RECOVERED
from field_challenge import inputs,RAW,pulse
from timing import template,KEP_LC
from shape_test import anchor,derive,model,latent
from forward import identity
from local_clock import retime
from tables import sha
from blind import digest

KEY=WORK/'dec14/rematch.seed'
LOCK=SIM/'rematch.sha256'
PUBLIC=SIM/'rematch-seed.txt'
MASK=SIM/'rematch_masked.csv'
EST=SIM/'rematch_estimates.csv'
SCORE=SIM/'rematch_scores.csv'
LOST=SIM/'rematch_losses.csv'
MODELS=SIM/'rematch_profiles.csv'
NAMES=('blank','clock','field','offsets','companion')
TAGS=tuple(f'd{j}' for j in range(1,6))
COLS=('a_s','sa_s','b_s','sb_s')


def assignment(seed):
    if digest(seed)!=LOCK.read_text().strip():raise ValueError('assignment commitment')
    def key(s):return hashlib.sha256(seed+s.encode()).digest()
    return dict(zip(TAGS,sorted(NAMES,key=key),strict=True)),1 if key('sign')[0]<128 else -1


def records():
    control=[r for r in read(REFERENCE) if r['kic'] in IDS and r['kic'] not in TARGETS]
    rows=control+read(KEPLER)+read(TESS)+read(RECOVERED)
    if len(rows)!=len(set(map(identity,rows))):raise ValueError('overlap')
    return rows


def prepare(seed,folder):
    which,sign=assignment(seed)
    rows=records()
    p=ValidationPanel([dict(q,second=((float(q['bkjd'])-BASE)/3652.5)**2) for q in rows],stars(),'a')
    rng=np.random.default_rng(int(digest(seed)[:16],16))
    cases=latent(p,rng,sign)
    phase={k:rng.random() for k in IDS}
    theta=np.array([phase[k] for k in p.id])
    shifts={name:(clock,delay,np.zeros_like(clock)) for name,(clock,delay,_) in cases.items()}
    shifts['companion']=(cases['clock'][0],25.*np.sin(2*np.pi*(p.t/4.+theta)),
              .003*np.where(p.kind=='P',1.,-1.)*np.sin(2*np.pi*(p.t/.058+theta)))
    for k in IDS:
        np.savez(folder/(k+'.npz'),**{tag:np.column_stack(shifts[name])[p.id==k]
                 for tag,name in which.items()})


def samples(k):
    if k not in TARGETS:
        yield from inputs(k)
        return
    tr={};profiles={}
    for h in 'PS':
        windows,tr[h],ep,p,w=profile_data(k,h)
        profiles[h,KEP_LC]=template(tr[h],KEP_LC/w)
        for n,tc,d in windows:yield (h,n),d,w,KEP_LC,profiles[h,KEP_LC]
    for q,d,w,ex in late_windows(k,read(WINDOWS)):
        h=q['kind']
        if (h,ex) not in profiles:profiles[h,ex]=template(tr[h],KEP_LC/w,output_exposure=ex/w)
        yield (h,q['cycle']),d,w,ex,profiles[h,ex]


def measure(args):
    k,folder=args
    seq=[q for q in records() if q['kic']==k]
    ix={(q['kind'],int(q['cycle'])):i for i,q in enumerate(seq)}
    if len(ix)!=len(seq):raise ValueError('ambiguous cycle')
    with np.load(folder/(k+'.npz'),allow_pickle=False) as z:
        masks={tag:z[tag] for tag in TAGS}
    data={};train={h:[] for h in 'PS'}
    for lab,d,w,e,template_fn in samples(k):
        if lab not in ix:continue
        if lab in data:raise ValueError('duplicate')
        q=seq[ix[lab]]
        if q['window'].startswith('K') and float(q['bkjd'])>=BASE:train[lab[0]].append((d,w,e))
        data[lab]=(d,w,e,template_fn)
    if data.keys()!=ix.keys():raise ValueError('membership mismatch')
    profiles={h:derive(k,h,x) for h,x in train.items()}
    table=[];lost=[]
    for lab,i in ix.items():
        q=seq[i]
        (x,f,s),w,e,shape=data[lab];dur=w*DAY;step=e/w
        r=profiles[lab[0]]
        tag='anchor';ans=dict(index=i)
        try:
            center,depth=anchor(x,f,step,r)
            profile=lambda dt:model(x,step,r['radius'],r['plateau'],center+dt/dur)
            cache={}
            for tag in ('base',)+TAGS:
                clock,delay,spot=masks[tag][i] if tag!='base' else (0.,0.,0.)
                y=f if delay==0. else f+depth*(profile(0.)-profile(delay))
                if spot:y+=spot*depth*pulse(x-center-delay/dur,step)
                timing=retime((x*w*DAY+clock,y,s),shape,w,cache.setdefault(y.tobytes(),{}))
                for m in 'ab':timing[m+'_s']+=float(q.get('recenter_s',0.))
                for col in COLS:
                    ans[tag+'_'+col]=timing[col]
                    if tag=='base':np.testing.assert_allclose(timing[col],float(q[col]),atol=1.e-5,rtol=1.e-7)
        except ValueError as err:
            lost.append(dict(kic=k,kind=q['kind'],cycle=q['cycle'],window=q['window'],tag=tag,reason=str(err)))
            continue
        table.append(ans)
    write(folder/(k+'.csv'),table)
    print(k,len(table),len(lost),flush=True)
    return list(profiles.values()),lost


def reduce(folder,jobs,mask,models,loss):
    ensure_inputs()
    for r in read(DESIGN/'products.csv'):
        if r['kic'] in IDS and sha(RAW/r['filename'])!=r['sha256']:raise ValueError('raw hash')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        data=list(pool.map(measure,[(k,folder) for k in IDS]))
    write(models,[r for a,b in data for r in a])
    rejected=[r for a,b in data for r in b]
    if rejected:write(loss,rejected)
    else:loss.write_text('kic,kind,cycle,window,tag,reason\n')
    pairs=[];events=records()
    for k in IDS:
        q=[r for r in events if r['kic']==k]
        pairs.extend((q[int(item['index'])],item) for item in read(folder/(k+'.csv')))
    if len(pairs)+len(rejected)!=len(events):raise ValueError('losses')
    table=[]
    for tag in ('base',)+TAGS:
        recs=[dict(q,**{c:d[tag+'_'+c] for c in COLS}) for q,d in pairs]
        for support in ('prescribed','recentered'):
            rows=[r for r in recs if support=='recentered' or 'recenter_s' not in r]
            table.extend(dict(support=support,tag=tag,**r) for r in means(rows,('a','b')))
    write(mask,table)


def predict(mask,dest):
    tab=read(mask);out=[]
    for support in ('prescribed','recentered'):
        part=[r for r in tab if r['support']==support]
        for method in 'ab':
            ref=[r for r in part if r['tag']=='base']
            p=ValidationPanel(ref,stars(),method)
            f=p.solve()
            for tag in TAGS:
                test=[r for r in part if r['tag']==tag]
                for a,b in zip(ref,test,strict=True):
                    if any(a[c]!=b[c] for c in ('kic','kind','window','n','second','bkjd')):raise ValueError('coverage')
                q=ValidationPanel(test,p.stars,method)
                out.append(dict(support=support,method=method,tag=tag,n=len(ref),events=int(sum(vec(ref,'n'))),
                   fixed=f['h']@(q.y-p.y),refit=q.solve()['theta']-f['theta'],base=f['theta'],se=f['se']))
    write(dest,out)


def score(seed,pred,dest):
    labels,sign=assignment(seed)
    out=[]
    for r in read(pred):
        name=labels[r['tag']]
        truth=sign if name=='field' else 0
        q=dict(r,case=name,truth=truth)
        for col in ('fixed','refit'):
            ok=abs(float(r[col])-truth)<(.1 if truth else .02)
            q[col+'_check']='stress' if name=='companion' else 'pass' if ok else 'fail'
        out.append(q)
        print(q['support'],q['method'],name,truth,round(float(r['fixed']),5),round(float(r['refit']),5))
    write(dest,out)


def main(mode,jobs=2):
    folder=WORK/('rematch_replay' if mode in ('verify','replay') else 'dec14/rematch')
    folder.mkdir(exist_ok=True,parents=True)
    if mode=='seal':
        if LOCK.exists() or KEY.exists():raise ValueError('existing assignment')
        seed=secrets.token_hex(32).encode()+b'\n'
        KEY.write_bytes(seed)
        LOCK.write_text(digest(seed)+'\n')
    if mode=='predict':
        prepare(KEY.read_bytes(),folder)
        reduce(folder,jobs,MASK,MODELS,LOST)
        predict(MASK,EST)
    if mode=='open':
        score(KEY.read_bytes(),EST,SCORE)
        PUBLIC.write_bytes(KEY.read_bytes())
    if mode in ('verify','replay'):
        seed=PUBLIC.read_bytes()
        table=MASK
        if mode=='replay':
            prepare(seed,folder)
            table=folder/'masked.csv'
            reduce(folder,jobs,table,folder/'models.csv',folder/'lost.csv')
            if read(folder/'lost.csv')!=read(LOST):raise ValueError('lost events differ')
        predict(table,folder/'est.csv')
        score(seed,folder/'est.csv',folder/'score.csv')
        for a,b,p in zip(read(folder/'score.csv'),read(SCORE),read(EST),strict=True):
            if any(b[k]!=v for k,v in p.items()):raise ValueError('published predictions changed')
            for k in ('case','truth','fixed_check','refit_check','method','tag','support','events','n'):
                if a[k]!=b[k]:raise ValueError(k)
            for k in ('base','se','refit','fixed'):
                np.testing.assert_allclose(float(a[k]),float(b[k]),atol=.01,rtol=2.e-5)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=['seal','predict','open','verify','replay'])
    ap.add_argument('--jobs',type=int,default=2)
    args=ap.parse_args()
    main(args.step,args.jobs)
