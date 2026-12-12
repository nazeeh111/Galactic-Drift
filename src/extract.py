"""Time both eclipses with event-level cuts and retain a rejection ledger."""
from collections import Counter, defaultdict
import argparse
import time
import numpy as np
from catalog import WORK,read,write
from timing import template,segments,coverage,estimate,KEP_LC,DAY
from photometry import kepler,tess,DESIGN,BRIDGE,RAW
from field import BASE,OBS,IDS,CATALOG,calendar,DECADE,shared_rows

# The P/S labels follow the Kepler epoch, not which eclipse is deeper in TESS.
EXAMPLE=dict(kic='6131659',tic='138639253',bjd0='54960.041397',period='17.5278303',
  period_err='.0000650',bjd0_err='.034049',pw='.01129746',sw='.01105651',
  pd='.3454',sd='.14653',pp='0.',sp='.50014312',t0_tess='1693.4686462')


def metadata(k,kind):
    r=EXAMPLE if k=='6131659' else CATALOG[k]
    p=float(r['period'])
    epoch=float(r['bjd0'])-54833.
    u=(float(r['t0_tess'])+BRIDGE-epoch)/p
    swap=abs(u-round(u))>.25
    phase=(float(r['sp'])-float(r['pp']))%1.
    if swap: phase=1.-phase
    is_s=kind=='S'
    t0=epoch+is_s*p*phase
    which='s' if is_s!=swap else 'p'
    # Polyfit contact widths vary with bandpass. Allow extended wings and
    # ensure at least 7.4 Kepler exposures over the nominal duration.
    width=max(7.4*KEP_LC,1.15*p*float(r[which+'w']))
    depth=float(r[which+'d'])
    return t0,p,width,depth,swap


def ephemerides():
    cycles=[]
    for key in IDS:
        row=CATALOG[key]
        e,p,w,dep,swap=metadata(key,'P')
        final=6000.
        n=(final-e)/p
        error=np.hypot(float(row['bjd0_err']),n*float(row['period_err']))/p
        k=(float(row['t0_tess'])+BRIDGE-e)/p
        cycles.append(dict(kic=key,tess_label_swap=int(swap),tess_phase=k-round(k),
          sigma_cycle_at_6000=error,alias_chi2_linear=(1/error)**2,
          equivalent_fractional_period_slip=1/n,kepler_epoch_bkjd=e,period_d=p))
    return cycles


def events(k,plan,reveal=False,flux='dtr'):
    tk,yk,ek=kepler(k,flux)
    tt=tess(k,plan,reveal)
    status=Counter()
    accepted=[]
    rejected=[]
    for kind in 'PS':
        ep,p,width,depth,swap=metadata(k,kind)
        ex=KEP_LC/width
        all_k=list(segments(tk,yk,ek,ep,p,width,KEP_LC))
        training=[d for _,tc,d in all_k if tc<700 and coverage(d,ex)]
        if len(training)<3: raise ValueError('too few training events for '+k+kind)
        cache={}
        def fit_event(n,tc,d,exp,window,provider,split):
            if not coverage(d,exp/width): raise ValueError('coverage')
            if exp not in cache:
                cache[exp]=template(training,ex,output_exposure=exp/width)
            res=estimate(d,cache[exp],width)
            return dict(kic=k,kind=kind,cycle=n,bkjd=tc,window=window,provider=provider,
                split=split,exposure_s=round(exp*DAY,4),width_d=width,
                bjd_a=round(2454833+tc+res['a_s']/DAY,9),
                bjd_b=round(2454833+tc+res['b_s']/DAY,9),**res)
        def process(n,tc,d,exp,window,provider,split):
            try:
                accepted.append(fit_event(n,tc,d,exp,window,provider,split))
            except ValueError as exc:
                reason=str(exc)
                if reason not in ('coverage','wing_coverage','shape_or_depth','reflection_edge','baseline','gap'):
                    raise
                status[reason]+=1
                rejected.append(dict(kic=k,kind=kind,cycle=n,window=window,reason=reason))
        for n,tc,d in all_k:
            process(n,tc,d,KEP_LC,calendar(tc),'KEB-'+flux,'template' if tc<700 else 'train')
        for w,(t,y,s,exp,provider) in tt.items():
            for n,tc,d in segments(t,y,s,ep,p,width,exp):
                process(n,tc,d,exp,w,provider,'test' if tc>=BRIDGE+2000 else 'train')
    print(k,'accepted',len(accepted),Counter((r['kind'],r['split']) for r in accepted),
          'dropped',status,flush=True)
    return accepted,rejected


def aggregate(rows):
    """Equal weights for events within window, propagating empirical excess scatter.

    Use the same linear operator for both methods and the quadratic signal.
    """
    groups=defaultdict(list)
    for r in rows: groups[(r['kic'],r['kind'],r['window'])].append(r)
    panel=[]
    for key,g in sorted(groups.items()):
        times=np.array([float(r['bkjd']) for r in g])
        u=(times-BASE)*DAY/DECADE
        n=len(g)
        r=dict(kic=key[0],kind=key[1],window=key[2],bkjd=times.mean(),
               second=np.mean(u**2),n=n,provider=g[0]['provider'],split=g[0]['split'])
        for m in 'ab':
            y=np.array([float(i[m+'_s']) for i in g])
            s=np.array([float(i['s'+m+'_s']) for i in g])
            # At least 1 s per window systematic in model, plus internally
            # estimated event scatter. Small-n tails are examined separately.
            var=max(np.mean(s**2),np.var(y,ddof=1) if n>1 else 0)
            r[m+'_s']=float(np.mean(y))
            r['s'+m+'_s']=float(np.sqrt(1.+var/n))
        r['depth']=np.mean([float(i['depth']) for i in g])
        r['slope']=np.mean([float(i['baseline_slope']) for i in g])
        panel.append(r)
    return panel


def process_all(reveal=False,flux='dtr'):
    plan=read(DESIGN/'tess_windows.csv')
    out=OBS if reveal and flux=='dtr' else WORK/('train' if not reveal else flux)
    data=[]; reject=[]
    for k in IDS:
        start=time.monotonic()
        a,b=events(k,plan,reveal,flux)
        data.extend(a); reject.extend(b)
        print(f'{time.monotonic()-start:.2f}s',flush=True)
    if len({(r['kic'],r['kind'],r['cycle']) for r in data})!=len(data):
        raise ValueError('repeated physical event')
    write(out/'times.csv',data)
    write(out/'rejects.csv',reject)
    bins=aggregate(data)
    write(out/'windows.csv',bins)
    common=shared_rows(bins)
    print('events',len(data),'windows',len(bins),'matched',len(common))
    write(out/'matched.csv',common)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reveal',action='store_true')
    parser.add_argument('--flux',choices=['dtr','corr'],default='dtr')
    args=parser.parse_args()
    process_all(args.reveal,args.flux)
