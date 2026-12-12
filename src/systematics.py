"""Checks that consume the catalog and accepted data. No tuning or reselection."""
import numpy as np
from field import (Panel, IDS, CATALOG, OBS, OUT, SIM, DESIGN, Q0, BASE, DAY, DECADE, vec,
                   onehot, fit, astrometry)
from photometry import RAW, names
from catalog import read,write,WORK
from physical import MAS_RAD
from extract import metadata


def archive_audit():
    tab=[]
    for k in IDS+['6131659','8572936','4144236']:
        path=RAW/(k.zfill(8)+'.00.lc.data')
        t,ph=np.loadtxt(path,usecols=[0,1]).T
        if k=='4144236': ep,p=140.645777,22.9134572
        elif k=='8572936': ep,p=146.723069,27.7958079
        else: ep,p,*_=metadata(k,'P')
        off=((t-54833.-ep)/p-ph+.5)%1-.5
        pre=t<56109.
        tab.append(dict(kic=k,samples=len(t),phase_diff_pre_s=np.nanmedian(off[pre])*p*DAY,
             phase_diff_post_s=np.nanmedian(off[~pre])*p*DAY,
             start_rjd=np.nanmin(t),end_rjd=np.nanmax(t)))
    write(DESIGN/'clock_inputs.csv',tab)
    ta=np.loadtxt(RAW/'08572936.00.lc.data',usecols=[0])-54833.
    tb=np.loadtxt(WORK/'kepler34.csv',delimiter=',',usecols=[0])
    i=np.searchsorted(ta,tb).clip(1,len(ta)-1)
    dt=np.minimum(abs(ta[i-1]-tb),abs(ta[i]-tb))*DAY
    write(DESIGN/'pilot_match.csv',[dict(rows=len(tb),within_ms=int(np.sum(dt<.001)),
                    median_s=np.median(dt),max_s=np.max(dt))])
    if np.max(dt)>.001: raise ValueError('pilot cadence mismatch')


def diagnostics():
    rows=read(OBS/'matched.csv')
    events=read(OBS/'times.csv')
    p=Panel(rows)
    r=p.solve()
    h=r['h']
    provider=onehot(vec(rows,'provider',str))
    provider_window=onehot(np.char.add(vec(rows,'provider',str),p.window))
    ch=[]
    for label,columns in [('provider_trend',np.column_stack((provider,provider*p.t[:,None]))),
                          ('provider_block',provider_window),
                          ('linear_in_block',onehot(p.window)*p.t[:,None]),
                          ('directional_drift',p.dir*p.t[:,None]),
                          ('annual',np.column_stack([p.dir*u[:,None] for u in
                            [np.cos(20*np.pi*p.t),np.sin(20*np.pi*p.t)]]))]:
        q=fit(p.x,p.y,np.column_stack([p.z(),columns]),p.sigma)
        ch.append(dict(model=label,scale=q['theta'],sigma=q['se'],retained=q['retained'],rank=q['rank']))
    write(OUT/'instruments.csv',ch)
    # 1 AU/c times the accumulated angular displacement; a bound, not a
    # reconstructed spacecraft barycentric correction. Include a separate
    # spatially correlated, time-dependent clock stress test.
    pm=np.hypot(p.star('mu_ra'),p.star('mu_dec'))
    dates=2009.+vec(rows,'bkjd')/365.25
    limit=499.005*MAS_RAD*pm*abs(dates-2000.)
    c={'constant':np.ones(len(rows)),'mission_step':3.8*(p.mission=='T'),
       'mission_ramp':.015*3652.5*p.t*(p.mission=='T'),
       'sky_block':np.sin(np.unique(p.window,return_inverse=True)[1])*p.dir[:,0],
       'TESS_minus_2':-2.*(p.mission=='T'),
       'one_second_2012':np.array([np.mean([float(e['bkjd'])>1276 for e in events if
                     e['kic']==a['kic'] and e['kind']==a['kind'] and e['window']==a['window']])
                      for a in rows],float),
       'annual_unpropagated':limit*np.cos(20*np.pi*p.t),
       'provider_offset':(vec(rows,'provider',str)=='QLP')*1.,
       'unmodelled_bend':1.*(p.mission=='T')*(p.t-1.)**2}
    d=[]
    for name,test in c.items():
        d.append(dict(injection=name,max_abs_s=max(abs(test)),delta_scale=h@test))
    write(SIM/'clock_cases.csv',d)
    assert max(abs(r['delta_scale']) for r in d[:5])<1.e-5
    write(OUT/'angular_bound.csv',[dict(max_barycentric_s=np.max(limit),
                          adversarial_scale_bound=np.sum(abs(h)*limit))])
    steps=[]
    for k in IDS:
        for kind in 'PS':
            rr=[a for a in events if a['kic']==k and a['kind']==kind and a['window'].startswith('K')]
            t=vec(rr,'bkjd')
            y=vec(rr,'a_s')
            z=np.column_stack((np.ones_like(t),t/1400))
            step=(t>1276.).astype(float)
            if min(step.sum(),(1-step).sum())<2: continue
            q=fit(step,y,z,np.ones_like(y))
            steps.append(dict(kic=k,kind=kind,n=len(t),median_s=np.median(y),step_s=q['theta'],
                 white_scaled_s=q['se']*np.sqrt(q['chi2']/q['dof']),
                 method_abs_median_s=np.median(abs(y-vec(rr,'b_s')))))
    write(OUT/'leap_steps.csv',steps)
    out=[]
    for k in IDS:
        for side in ('P','S'):
            for mission in ('K','T'):
                g=[r for r in events if r['kic']==k and r['kind']==side and r['window'][0]==mission]
                if not g: continue
                a,b=vec(g,'a_s'),vec(g,'b_s')
                out.append(dict(kic=k,kind=side,mission=mission,n=len(g),med_A=np.median(a),
                  mad_A=1.4826*np.median(abs(a-np.median(a))),formal_A=np.median(vec(g,'sa_s')),
                  med_B=np.median(b),formal_B=np.median(vec(g,'sb_s')),
                  abs_diff_median_s=np.median(abs(a-b)),abs_diff_p95_s=np.quantile(abs(a-b),.95)))
    write(OUT/'precision.csv',out)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--metadata']: archive_audit()
    else: diagnostics()
