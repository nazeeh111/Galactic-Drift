"""KIC 4144236 timing sensitivity. Real KEB profile, hypothetical HST for every row."""
import numpy as np
from catalog import ROOT, read, write
from field import OBS,SIM,OUT
from photometry import RAW
from timing import coverage,segments,template,estimate,KEP_LC,mad
from physical import DAY
from projection import onehot,residual


def audit():
    t,y,e=np.loadtxt(RAW/'04144236.00.lc.data',usecols=[0,6,7]).T
    m=np.isfinite(t+y+e)&(y>0)&(e>0)
    p=22.9134572
    dur=.21
    events=list(segments(t[m]-54833.,y[m],e[m],140.645777,p,dur,KEP_LC))
    clean=[(k,tc,d) for k,tc,d in events if coverage(d,KEP_LC/dur)]
    training=[d for k,tc,d in clean if tc<700]
    model=template(training,KEP_LC/dur)
    timings=[]
    for k,tc,d in clean:
        try: r=estimate(d,model,dur)
        except ValueError: continue
        timings.append(dict(kic='4144236',kind='P',cycle=k,bkjd_calc=tc,**r))
    write(OBS/'proposal_target.csv',timings)
    tc=np.array([r['bkjd_calc'] for r in timings])
    yy=np.array([r['a_s'] for r in timings])
    se=np.array([r['sa_s'] for r in timings])
    z=np.column_stack((np.ones_like(tc),(tc-tc.mean())/365.25))
    c=np.linalg.inv((z/se[:,None]).T@(z/se[:,None]))
    res=yy-z@c@(z.T@(yy/se**2))
    v=np.array([1.,10.])
    projected=np.sqrt(v@c@v)
    summary=dict(n=len(timings),median_formal=np.median(se),residual_rms=np.sqrt(np.mean(res**2)),
                 residual_mad=mad(res),projected_10yr_s=projected,
                 projected_scaled_10yr_s=projected*max(1,np.sqrt(np.sum((res/se)**2)/(len(tc)-2))))
    write(OUT/'proposal_precision.csv',[summary])
    print(summary)
    # Vary profile resolution and HST orbital phase. Reintegrate the fitted
    # latent profile at 120 s. Hold central depth at 0.25 as specified.
    forecasts=[]
    for n in (12,20,28):
        shape=template(training,KEP_LC/dur,knots=n,output_exposure=120./DAY/dur)
        scale=.25/shape(np.array([0.]))[0]
        visits=np.repeat(np.arange(6),28)
        for phase in range(-2880,2880,60):
            delta=((visits-2.5)*5760+(np.tile(np.arange(28),6)-13.5)*120)-phase
            f=lambda dt:shape(dt/(DAY*dur))*scale
            slope=(f(delta+1)-f(delta-1))/2.
            base=np.column_stack((np.ones(len(visits)),delta/1.e4,f(delta)))
            group=np.column_stack((onehot(visits),delta/1.e4,f(delta)))
            def sigma(v):
                return .000104/np.linalg.norm(v) if np.linalg.norm(v)>1.e-10 else np.inf
            forecasts.append(dict(knots=n,phase_s=phase,known_shape_s=sigma(slope),
                  baseline_s=sigma(residual(base,slope)),orbit_s=sigma(residual(group,slope))))
    write(SIM/'hst_profile.csv',forecasts)
    for k in (12,20,28):
        a=np.array([r['baseline_s'] for r in forecasts if r['knots']==k])
        print(k,np.round(np.quantile(a,[0,.5,1]),5))


if __name__=='__main__': audit()
