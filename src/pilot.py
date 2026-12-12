"""Forecast and deterministic truth checks. Only cadence coverage enters from flux files."""
import argparse
import json
import numpy as np
from catalog import ROOT, CAT, WORK, read, write
from physical import A0, C, Q0, DAY, DECADE, Galactic, contaminants, hst
from projection import fit, nuisance, residual

TIMES=ROOT/'data/design/kepler34_windows.csv'
SIM=ROOT/'simulations'
EP=146.723069
P=27.7958079


def cadence():
    # Retain the actual timestamps and gaps for the design, never inspect flux.
    t=np.loadtxt(WORK/'kepler34.csv',delimiter=',',usecols=[0])
    rows=[]
    for k in range(53):
        for kind,phase,dur in [('P',0,.24),('S',.6207,.72)]:
            tc=EP+P*(k+phase)
            dx=t-tc
            m=np.abs(dx)<.6*dur
            if min(np.sum(m&(dx<0)),np.sum(m&(dx>0)))<4: continue
            # Unit-depth triangle with analytic rectangular exposure smearing.
            u=dx[m]
            z=.0204336
            model=lambda q:np.maximum(0,1-2*abs(q)/dur)
            slope=(model(u+z/2)-model(u-z/2))/z/DAY
            # Fixed 1 mmag-scale scatter, depth 0.45. No claim of achieved precision.
            err=.001/(.45*np.linalg.norm(slope))
            rows.append(dict(cycle=k,kind=kind,bkjd_calc=f'{tc:.9f}',n=int(sum(m)),
                     first_bkjd=f'{min(t[m]):.9f}',last_bkjd=f'{max(t[m]):.9f}',
                     model_sigma_s=f'{err:.6f}'))
    write(TIMES,rows)


def benchmark():
    a=.10/DECADE
    out=dict(ten_cm_s_per_decade_m_s2=a,sec_from_eq10=a*DECADE**2/(2*C),
             equivalent_m_s2_for_point_one_s=.2*C/DECADE**2,
             Q0_s=Q0,hst_centered_s=hst())
    angles=np.arange(0,5760,60)
    for tau in (600.,1200.,3600.,7200.):
        s=np.array([hst(tau,ph=p) for p in angles])
        out[f'hst_{int(tau)}s_min_med_max_s']=[float(np.min(s)), float(np.median(s)),
                     float(np.max(s)) if np.isfinite(s).all() else 'unbounded']
    grid=[]
    for period in [1,3,5,7,10,15,20,22.9134572,25,30,50,100]:
        grid.append(dict(period_d=period,**contaminants(period)))
    write(SIM/'forecast.csv',grid)
    for q in [1.e4,1.e6,1.e7]:
        out['cross_0.1s_Q'+str(int(q))+'_days']=10*(abs(contaminants(10,quality=q)['tide_s'])/.1)**(3/13)
    return out


def experiment():
    k=next(r for r in read(CAT) if r['kic']=='8572936')
    a=sum(Galactic(float(k['l']),float(k['b']),1/float(k['plx'])))
    tab=read(TIMES)
    tt=np.array([float(r['bkjd_calc']) for r in tab])
    s=np.array([float(r['model_sigma_s']) for r in tab])
    t=(tt-EP)*DAY/DECADE
    # One science binary plus a synthetic simultaneous reference using the
    # same coverage. The reference is an assumption, not another observation.
    q=Q0*t**2
    clock=3.8*(tt>=900)
    e=np.array([r['kind'] for r in tab])
    z=nuisance(t,np.zeros(len(t)),kind=e)
    shift=100.+35*t+7*(e=='S')+a*q+clock
    naive=fit(q,shift,z,s)
    adjusted=fit(q,shift,np.column_stack((z,clock)),s)
    assert abs(adjusted['theta']-a)<1.e-7
    assert np.linalg.norm(residual(np.column_stack((z,np.eye(len(t)))),q))<1.e-10
    # Remove a free common offset at each event by exact paired differencing.
    ref=6.-49*t+clock
    differential=fit(q,shift-ref,z,s*np.sqrt(2))
    null=fit(q,shift-ref-a*q,z,s*np.sqrt(2))
    assert abs(differential['theta']-a)<1.e-7 and abs(null['theta'])<1.e-7
    r=shift-z@np.linalg.lstsq(z/s[:,None],shift/s,rcond=None)[0]
    pure=a*q-z@np.linalg.lstsq(z/s[:,None],a*q/s,rcond=None)[0]
    write(SIM/'cadence_injection.csv',[dict(cycle=row['cycle'],kind=row['kind'],
          bkjd=row['bkjd_calc'],injected_s=a*q[i],clock_s=clock[i],
          after_ephemeris_s=r[i],pure_after_ephemeris_s=pure[i]) for i,row in enumerate(tab)])
    return dict(kic='8572936',windows=len(t),input_a_A0=a,naive_A0=naive['theta'],
                recovered_A0=adjusted['theta'],paired_A0=differential['theta'],
                control_A0=null['theta'],step_model_sigma_A0=adjusted['se'],
                paired_sigma_A0=differential['se'],max_raw_s=float(max(abs(a*q))),
                max_after_ephemeris_s=float(max(abs(pure))))


def run():
    SIM.mkdir(exist_ok=True)
    result=dict(forecast=benchmark(),pilot=experiment())
    s=json.dumps(result,indent=2,allow_nan=False)+'\n'
    (SIM/'pilot.json').write_text(s)
    print(s)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extract',action='store_true')
    if parser.parse_args().extract: cadence()
    run()
