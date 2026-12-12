"""Validation on the sole new pair selected with Gaia DR3.

Before opening new TESS flux, use prepare (Kepler plus TESS timestamp coverage)
and publish the forecast. After that checkpoint, measure and score the observed
windows. Offline scoring never reads an archive file or changes a forecast.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import json
from collections import Counter,defaultdict
from urllib.request import urlopen
import numpy as np
from scipy.stats import chi2
from catalog import WORK,read,write,xyz
from field import BASE,DAY,DECADE,Q0,Panel,OUT,calendar,astrometry,vec
from photometry import plans,names,kepler,tess,tess_tables,BRIDGE
from timing import segments,coverage,template,KEP_LC
from local_clock import REFERENCE,retime,aggregate
from global_reflection import TIMES as GLOB,solve
from tables import sha
from projection import onehot
from holdout import factor
from dr3_design import TARGETS,HERE,MATCH,STARS,predicted_error
from extract import metadata

PAIRS=read(MATCH)
IDS=[r[f] for r in PAIRS for f in ('near','far')]
MEMBER={k:(i//2+1,2*(i%2)-1) for i,k in enumerate(IDS)}
INPUT=HERE/'products.csv'
WINDOWS=HERE/'tess_windows.csv'
KEPLER=HERE/'kepler_times.csv'
TESS=HERE/'tess_times.csv'
EXPECTED=HERE/'expected.csv'
FREEZE=HERE/'forecast.json'
LABELS=('a','b','g') # integrated spline, local reflection, exhaustive reflection
SCORE=OUT/'new_pair_holdout.csv'
SIZES=OUT/'dr3_estimates.csv'
DATA=OUT/'dr3_innovations.csv'


def ensure_inputs(fetch=False,record=False):
    outputs=[]
    for k in TARGETS:
        for path,url in names(k):
            if fetch and not path.exists():
                path.parent.mkdir(exist_ok=True,parents=True)
                with urlopen(url,timeout=180) as resp:raw=resp.read()
                if not (raw.startswith(b'SIMPLE') if path.suffix=='.fits' else b'bjd' in raw[:150].lower()):
                    raise ValueError('unexpected archive format')
                path.write_bytes(raw)
            outputs.append(dict(kic=k,filename=path.name,url=url,bytes=str(path.stat().st_size),sha256=sha(path)))
    if INPUT.exists() and read(INPUT)!=outputs:raise ValueError('archive hash changed')
    if record and not INPUT.exists():write(INPUT,outputs)
    if not INPUT.exists():raise ValueError('verify and store products before timing')


def metadata_only():
    """Parse only the time column. Hashing for provenance touches all file bytes."""
    tmp=WORK/'validation_timestamp_plan.csv'
    tmp.parent.mkdir(exist_ok=True)
    rows=plans([p for p in PAIRS if p['near'] in TARGETS],output=tmp)
    for q in rows:q['split']='reserved'
    write(WINDOWS,rows)
    future=[]
    for k in TARGETS:
        data=tess_tables(k)
        for r in rows:
            times=data[r['provider']]['times']
            t=np.unique(times[(times>=r['btjd_start'])&(times<=r['btjd_end'])])+BRIDGE
            ex=r['exposure_s']
            for h in 'PS':
                ep,p,width,*_=metadata(k,h)
                se=predicted_error(k,h,ex,'T')
                for n,tc,d in segments(t,t,t,ep,p,width,ex/DAY):
                    if not coverage(d,ex/(DAY*width)):continue
                    future.append(dict(kic=k,kind=h,window=r['window'],cycle=n,bkjd=tc,
                         exposure_s=ex,forecast_error_s=se))
    write(HERE/'forecast_events.csv',future)
    print('reserved',len(rows),'windows,',len(future),'potential times')


def profile_data(k,kind):
    t,y,e=kepler(k)
    ep,p,width,*_=metadata(k,kind)
    windows=list(segments(t,y,e,ep,p,width,KEP_LC))
    train=[d for n,tc,d in windows if tc<700 and coverage(d,KEP_LC/width)]
    return windows,train,ep,p,width


def run_measurements(late):
    if late and not FREEZE.exists():raise ValueError('forecast required before opening TESS series')
    rows=[];losses=[]
    for k in TARGETS:
        survey=tess(k,read(WINDOWS),True) if late else {}
        for kind in 'PS':
            old,train,ep,p,width=profile_data(k,kind)
            profiles={}
            windows=[('K',old,KEP_LC,'KEB-dtr')] if not late else [
                (win,segments(t,y,e,ep,p,width,ex),ex,name) for win,(t,y,e,ex,name) in survey.items()]
            for win,seq,ex,name in windows:
                if ex not in profiles:profiles[ex]=template(train,KEP_LC/width,output_exposure=ex/width)
                for cycle,tc,d in seq:
                    q=dict(kic=k,kind=kind,cycle=cycle,bkjd=tc,
                         window=calendar(tc) if win=='K' else win,provider=name,
                         n=len(d[0]),width_d=width,exposure_s=ex*DAY)
                    try:
                        if not coverage(d,ex/width):raise ValueError('coverage')
                        x,f,s=d
                        t=x*width*DAY
                        signal=retime((t,f,s),profiles[ex],width)
                    except ValueError as err:
                        losses.append(dict(**q,reason=str(err)))
                        continue
                    try:
                        g,sg,delta,gap=solve(t,f,s,width*DAY)
                        flag='ok'
                    except ValueError as err:
                        g=sg='';flag=str(err)
                    event={**q,**signal,'g_s':g,'sg_s':sg,'global_flag':flag}
                    for m in LABELS:
                        event['bjd_'+m]=2454833+tc+event[m+'_s']/DAY if event[m+'_s']!='' else ''
                    rows.append(event)
            print(k,kind,'TESS' if late else 'Kepler',sum(r['kic']==k and r['kind']==kind for r in rows),
                  'accepted',len(losses),'cumulative losses',flush=True)
    def ledger(path,table,fields):
        if table:write(path,table)
        else:path.write_text(','.join(fields)+'\n')
    ledger(TESS if late else KEPLER,rows,('kic','kind','cycle','bkjd','window','provider','n','width_d',
        'exposure_s','a_s','sa_s','b_s','sb_s','depth','noise','baseline_slope','g_s','sg_s',
        'global_flag','bjd_a','bjd_b','bjd_g'))
    ledger(HERE/('tess_exclusions.csv' if late else 'kepler_exclusions.csv'),losses,
          ('kic','kind','cycle','bkjd','window','provider','n','width_d','exposure_s','reason'))


def means(events,labels=LABELS):
    """Same local-line scatter and one second allowance as the repaired test."""
    groups=defaultdict(list)
    for r in events:groups[r['kic'],r['kind'],r['window']].append(r)
    result=[]
    for (k,h,w),q in sorted(groups.items()):
        t=vec(q,'bkjd')
        n=len(t)
        d=dict(kic=k,kind=h,window=w,bkjd=t.mean(),second=np.mean(((t-BASE)*DAY/DECADE)**2),n=n)
        for m in labels:
            if 'forecast_error_s' in q[0]:
                v=vec(q,'forecast_error_s')**2
                time=np.zeros(n)
            else:
                v=vec(q,'s'+m+'_s')**2
                time=vec(q,m+'_s')
            var=v.mean()
            if n>2:
                u=t-t.mean()
                e=time-time.mean()
                e=e-u*(u@e)/(u@u)
                var=max(var,e@e/(n-2))
            d[m+'_s']=time.mean()
            d['s'+m+'_s']=np.sqrt(1.+var/n)
        result.append(d)
    labels=[(MEMBER[q['kic']][0],q['kind'],q['window']) for q in result]
    count=Counter(labels)
    if max(count.values(),default=0)>2:raise ValueError('duplicate group')
    return [q for q,l in zip(result,labels) if count[l]==2]


def controls():
    tab={(r['kic'],r['kind'],r['cycle'],r['window']):r for r in read(GLOB) if r['flag']=='ok'}
    rows=[]
    for q in read(REFERENCE):
        if q['kic'] not in IDS or q['kic'] in TARGETS:continue
        g=tab[q['kic'],q['kind'],q['cycle'],q['window']]
        rows.append(dict(q,g_s=g['b_s'],sg_s=g['sb_s']))
    check=means(rows)
    prev=aggregate(rows)
    for name in ('a_s','b_s','sa_s','sb_s','second'):
        np.testing.assert_allclose(vec(check,name),vec(prev,name),rtol=1.e-10,atol=1.e-10)
    return check


class ValidationPanel(Panel):
    def __init__(self,rows,stars,method):
        self.rows=rows
        self.stars=stars
        self.id=vec(rows,'kic',str)
        self.window=vec(rows,'window',str)
        self.kind=vec(rows,'kind',str)
        self.mission=np.array([w[0] for w in self.window])
        self.t=(vec(rows,'bkjd')-BASE)*DAY/DECADE
        self.pair=np.array([MEMBER[k][0] for k in self.id])
        self.sign=np.array([MEMBER[k][1] for k in self.id])
        self.tau=Q0*vec(rows,'second')
        self.sigma=vec(rows,'s'+method+'_s')
        self.raw=vec(rows,method+'_s')
        self.y=self.raw-self.tau*self.star('shk')
        self.x=self.tau*self.star('gal')
        self.dir=xyz(self.star('ra'),self.star('dec'))
        self.extra=onehot(self.id)*self.tau[:,None]


def stars():
    tab=astrometry()
    for q in read(STARS):
        tab[q['kic']]={f:float(q[f]) for f in ('ra','dec','d50','gal','shk')}
    return tab


def reference_set(label):
    keys=('kic','kind','window','bkjd','second','n',label+'_s','s'+label+'_s')
    early=[{k:r[k] for k in keys} for r in controls()]
    return early+new_rows(read(KEPLER),label)


def new_rows(events,label):
    if label=='g':events=[r for r in events if r['global_flag']=='ok']
    return means(events,(label,))


def contrasts(zl,null):
    u,d,v=np.linalg.svd(zl@null,full_matrices=True)
    r=sum(d>1.e-10*max(1.,d.max(initial=0.)))
    return u[:,r:].T


def conditional(p,z,beta,root,null,start):
    zl=z[start:]
    pred=zl@beta[:,0]
    x=p.x[start:]-zl@beta[:,1]
    transfer=zl@root
    cov=transfer@transfer.T+np.diag(p.sigma[start:]**2)
    R=contrasts(zl,null)
    if not len(R):return R,pred,x,cov,None
    L=np.linalg.cholesky(R@cov@R.T)
    a=np.linalg.solve(L,R@x)
    y=np.linalg.solve(L,R@(p.y[start:]-pred))
    return R,pred,x,cov,dict(scale=(a@y)/(a@a) if a@a>1.e-24 else None,
                se=1./np.linalg.norm(a) if a@a>1.e-24 else None,chi=float(y@y),dof=len(y))


def lock():
    if TESS.exists():raise ValueError('cannot relock after revealing TESS')
    expected=means(read(HERE/'forecast_events.csv'))
    if not expected:raise ValueError('no common forecast')
    write(EXPECTED,expected)
    tab=stars()
    record=[]
    for m in LABELS:
        early=reference_set(m)
        write(HERE/('conditioning_'+m+'.csv'),early)
        p=ValidationPanel(early+expected,tab,m)
        s=len(early)
        z=p.z()
        b,root,null=factor(z[:s],p.sigma[:s])
        beta=b@np.column_stack((p.y[:s],p.x[:s]))
        R,mu,delta,cov,q=conditional(p,z,beta,root,null,s)
        # Only the components invariant to an early nuisance convention
        # represent predictions. Save that projection and its covariance.
        P=R.T@R
        records=[dict(kic=r['kic'],kind=r['kind'],window=r['window'],
                     projected_mean_s=a,field_change_s=d,projected_prediction_error_s=sd)
                 for r,a,d,sd in zip(expected,P@mu,P@delta,np.sqrt(np.maximum(0.,np.diag(P@cov@P))))]
        write(HERE/('predictions_'+m+'.csv'),records)
        for name,val in [('beta',beta),('root',root),('null',null),('projection',P),('covariance',cov)]:
            np.save(HERE/(name+'_'+m+'.npy'),val,allow_pickle=False)
        full=p.solve()
        old=ValidationPanel(early,tab,m).solve()
        inc=0. if q is None or q['se'] is None else q['se']**-2
        np.testing.assert_allclose(inc+old['se']**-2,full['se']**-2,rtol=2.e-5)
        record.append(dict(method=m,known_means=len(early),expected=len(expected),contrast_rank=len(R),
                  extra_se=None if q is None else q['se'],old_se=old['se'],joint_se=full['se']))
    FREEZE.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(FREEZE.read_text())


def score():
    if not FREEZE.exists():raise ValueError('prediction missing')
    tab=stars();expected=read(EXPECTED)
    events=read(TESS)
    results=[];measurements=[];fits=[]
    for method in LABELS:
        early=read(HERE/('conditioning_'+method+'.csv'))
        data=new_rows(events,method)
        p=ValidationPanel(early+expected+data,tab,method)
        s=len(early)+len(expected)
        z=p.z()
        beta,root,null=[np.load(HERE/(name+'_'+method+'.npy'),allow_pickle=False) for name in ('beta','root','null')]
        R,mu,delta,cov,q=conditional(p,z,beta,root,null,s)
        count=len(R)
        if q is None or set(d['kic'] for d in data)!=set(TARGETS):
            results.append(dict(method=method,expected=len(expected),used=len(data),rank=count,
               chi2='',nominal_p='',scale='',formal_se='',decision='inconclusive'))
            continue
        prob=float(chi2.sf(q['chi'],count))
        results.append(dict(method=method,expected=len(expected),used=len(data),rank=count,
           chi2=q['chi'],nominal_p=prob,scale=q['scale'] if q['scale'] is not None else 'alias',
           formal_se=q['se'] if q['se'] is not None else 'inf',
           decision='reject' if prob<.01 else 'no_rejection'))
        P=R.T@R
        for r,a,b,d,sd in zip(data,P@p.y[s:],P@mu,P@delta,np.sqrt(np.maximum(0.,np.diag(P@cov@P)))):
            measurements.append(dict(method=method,kic=r['kic'],kind=r['kind'],window=r['window'],n=r['n'],
                                 projected_observed_s=a,projected_prediction_s=b,field_s=d,formal_s=sd))
        joint=ValidationPanel(early+data,tab,method)
        old=ValidationPanel(early,tab,method).solve()
        observed=joint.solve()
        # A direct simultaneous regression and a sequential calculation must agree.
        if q['se'] is not None:
            precision=old['se']**-2+q['se']**-2
            np.testing.assert_allclose(precision,observed['se']**-2,rtol=2.e-5)
            np.testing.assert_allclose((old['theta']*old['se']**-2+q['scale']*q['se']**-2)/precision,
                                       observed['theta'],rtol=2.e-5,atol=.001)
        for name,f in [('uncalibrated',joint.solve('ephemeris')),('joint',observed),
                       ('matched',joint.difference('sky')),('distance_slope',joint.solve(override=joint.tau*joint.star('d50')))]:
            fits.append(dict(method=method,fit=name,estimate=f['theta'],formal_se=f['se'],chi2=f['chi2'],
                     dof=f['dof'],unit='A0/kpc' if name=='distance_slope' else 'field'))
    write(SCORE,results)
    if fits:write(SIZES,fits)
    if measurements:write(DATA,measurements)
    print(SCORE.read_text())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=['fetch','prepare','freeze','reveal','score'])
    mode=ap.parse_args().step
    if mode=='fetch':ensure_inputs(True,True)
    if mode=='prepare':
        ensure_inputs(record=True)
        metadata_only()
        run_measurements(False)
        lock()
    if mode=='freeze':lock()
    if mode=='reveal':
        ensure_inputs()
        run_measurements(True)
        score()
    if mode=='score':score()
