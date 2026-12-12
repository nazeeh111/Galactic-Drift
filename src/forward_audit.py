"""After disclosure, diagnose the fixed-cadence transfer failure.

Expand the field estimator to the original individual dates. Re-evaluate
the reflection objective over every interpolation interval for the physical
arm. Never substitute these measurements for the masked answers.
"""
import os
for k in ('VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import numpy as np
from catalog import ROOT,WORK,read,write
from field import SIM,OUT,OBS,IDS,Panel,DAY,vec
from forward import labels,PUBLIC,MASK,SCORED,MODELS,REFERENCE,identity,inputs,prepare,flux_delta,NODES,DESIGN,RAW,sha
from local_clock import aggregate
from global_reflection import solve,TIMES as GLOBAL

DETAIL=SIM/'physical_event_response.csv'
TABLE=SIM/'physical_leakage.csv'
EXACT=SIM/'physical_global.csv'
PRED=SIM/'physical_global_response.csv'
FOLDER=WORK/'post_forward'


def physical():
    a,sign=labels(PUBLIC.read_bytes())
    return next(t for t,name in a.items() if name=='physical'),sign


def influence(bins,method):
    p=Panel(bins,method=method)
    f=p.solve()
    return {(r['kic'],r['kind'],r['window']):h/int(r['n']) for r,h in zip(bins,f['h'],strict=True)}


def event_weight(q,weights):
    return weights.get((q['kic'],q['kind'],q['window']),0.)


def elemental(path):
    base=read(REFERENCE)
    tag,sign=physical()
    bins=[r for r in read(MASK) if r['tag']=='base']
    weights={m:influence(bins,m) for m in 'ab'}
    rows=[]
    for k in IDS:
        part=[q for q in base if q['kic']==k]
        panel=Panel(part)
        with np.load(path/(k+'-mask.npz'),allow_pickle=False) as z:sim=z[tag]
        for i,q in enumerate(part):
            np.testing.assert_allclose(sim[i,1],sign*panel.x[i],atol=1.e-10)
        values=read(path/(k+'.csv'))
        if len(values)!=len(part):raise ValueError('check common accepted set')
        for d in values:
            j=int(d['index'])
            q=part[j]
            result={c:q[c] for c in ('kic','kind','cycle','window','bkjd')}
            clock,amount,spot=sim[j]
            result.update(clock_s=clock,expected_s=amount)
            for m in 'ab':
                weight=event_weight(q,weights[m])
                recovered=float(d[tag+'_'+m+'_s'])-float(q[m+'_s'])-clock
                result.update({m+'_measured_s':recovered,m+'_error_s':recovered-amount,
                               m+'_weight':weight,m+'_leakage':(recovered-amount)*weight})
            rows.append(result)
    write(DETAIL,rows)


def audit_component(rows,method):
    live=vec(rows,method+'_weight')!=0.
    e=vec(rows,method+'_error_s')
    bias=vec(rows,method+'_leakage')
    w=vec(rows,method+'_weight')
    total=w@vec(rows,'expected_s')
    np.testing.assert_allclose(total,physical()[1],atol=1.e-7)
    influence=np.argsort(-abs(bias))
    if method in 'ab':
        row=next(v for v in read(SCORED) if v['case']=='physical' and v['method']==method)
        np.testing.assert_allclose(total+bias.sum(),float(row['fixed']),atol=1.e-6)
    out=[]
    for name,where in [('all',live),('Kepler',np.char.startswith(vec(rows,'window',str),'K')),
                        ('TESS',np.char.startswith(vec(rows,'window',str),'T')),
                        ('primary',vec(rows,'kind',str)=='P'),('secondary',vec(rows,'kind',str)=='S'),
                        ('large',abs(e)>.1),('above_1ms',abs(e)>.001),
                        ('top_ten',np.isin(np.arange(len(rows)),influence[:10]))]:
        use=where&live
        out.append(dict(method=method,subset=name,n=int(sum(use)),expected_contribution=w[use]@vec(rows,'expected_s')[use],
                 error_contribution=sum(bias[use]),abs_sum=sum(abs(bias[use])),
                 largest_s=np.max(abs(e[use]),initial=0.),median_abs_s=np.median(abs(e[use])) if sum(use) else 0.))
    print(method,'expected, change, largest event error and net bias of top 10',
          np.round([total,total+bias.sum(),max(abs(e[live])),sum(bias[influence[:10]])],8),flush=True)
    return out


def global_fit(k):
    real=read(OBS/'times.csv')
    anchors={identity(r):r for r in real if r['kic']==k}
    base=[r for r in read(REFERENCE) if r['kic']==k]
    models={q['kind']:{c:float(q[c]) for c in ('width','radius_ratio','impact_fraction','normalization')}
            for q in read(MODELS) if q['kic']==k}
    ix={(q['kind'],int(q['cycle'])):j for j,q in enumerate(base)}
    tag,sign=physical()
    with np.load(FOLDER/(k+'-mask.npz'),allow_pickle=False) as f:z=f[tag]
    results=[]
    for lab,(x,y,s),w,exp,model in inputs(k):
        if lab not in ix:continue
        j=ix[lab];q=base[j]
        clock,delay,feature=z[j]
        if feature!=0:raise ValueError('unexpected anomaly')
        t=x*w*DAY
        u=x-float(q['a_s'])/(w*DAY)
        grid=u[:,None]+exp*NODES[None,:]/(2.*w)
        depth=float(anchors[identity(q)]['depth'])
        f=y+flux_delta(grid,models[lab[0]],delay/(w*DAY),depth)
        try:
            b,se,delta,gap=solve(t+clock,f,s,w*DAY)
            flag='ok'
        except ValueError as e:
            flag=str(e);b=se=delta=gap=''
        results.append(dict(kic=k,kind=lab[0],cycle=lab[1],window=q['window'],
                            b_s=b,sb_s=se,flag=flag,local_minus_global_s=delta,loss_gap=gap))
    if len(results)!=len(base):raise ValueError('missing event')
    write(FOLDER/(k+'-global.csv'),results)
    print(k,len(results),sum(q['flag']!='ok' for q in results),flush=True)


def run_global(jobs):
    FOLDER.mkdir(parents=True,exist_ok=True)
    prepare(PUBLIC.read_bytes(),FOLDER)
    for f in read(DESIGN/'products.csv'):
        if f['kic'] in IDS and sha(RAW/f['filename'])!=f['sha256']:raise ValueError('changed product')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(global_fit,IDS))
    write(EXACT,[r for k in IDS for r in read(FOLDER/(k+'-global.csv'))])


def summarize():
    details=read(DETAIL)
    out=audit_component(details,'a')+audit_component(details,'b')
    if EXACT.exists():
        original={identity(r):r for r in read(GLOBAL) if r['flag']=='ok'}
        exact={identity(r):r for r in read(EXACT) if r['flag']=='ok'}
        part=[r for r in read(REFERENCE) if identity(r) in exact and identity(r) in original]
        base=[dict(r,**{c:original[identity(r)][c] for c in ('b_s','sb_s')}) for r in part]
        shift=[dict(r,**{c:exact[identity(r)][c] for c in ('b_s','sb_s')}) for r in part]
        a=aggregate(base)
        b=aggregate(shift)
        p=Panel(a,method='b');q=Panel(b,method='b')
        answer=p.solve()
        fixed=answer['h']@(q.y-p.y)
        updated=q.solve()['theta']-answer['theta']
        weights=influence(a,'b')
        rows=[]
        for r in details:
            k=identity(r)
            if k not in exact or k not in original:continue
            w=event_weight(r,weights)
            e=float(exact[k]['b_s'])-float(original[k]['b_s'])-float(r['clock_s'])-float(r['expected_s'])
            rows.append({**r,'global_error_s':e,'global_weight':w,'global_leakage':e*w})
        out+=audit_component(rows,'global')
        np.testing.assert_allclose(fixed,physical()[1]+sum(vec(rows,'global_leakage')),atol=1.e-6)
        print('Global physical transfer',len(rows),len(a),fixed,updated)
        write(PRED,[dict(events=len(part),matched_events=int(sum(vec(a,'n'))),bins=len(a),
                        fixed=fixed,refit=updated,truth=physical()[1])])
    write(TABLE,out)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--replay',action='store_true')
    ap.add_argument('--acquire',action='store_true')
    ap.add_argument('--exhaustive',action='store_true')
    ap.add_argument('--jobs',type=int,default=1)
    args=ap.parse_args()
    if args.acquire or args.replay:elemental(WORK/('forward_replay' if args.replay else 'forward'))
    if args.exhaustive:run_global(args.jobs)
    summarize()
