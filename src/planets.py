"""Conditional response to illustrative circumbinary planet populations.

This is a forward projection of geometric light travel only. The masses,
period distributions and edge-on geometry are assumptions. Do not infer
a planet occurrence rate or a stability distribution from these draws.
"""
import numpy as np
from scipy.special import ndtr
from field import Panel,IDS,OBS,CATALOG,SIM,vec,read,BASE
from catalog import write
from physical import GM,C,DAY

MASS_RATIO=9.546e-4  # adopted Jupiter to Sun mass ratio
BINARY=2.          # total binary mass in solar units


def amplitude(m_jup,period_days):
    """Reflex light-time semiamplitude, circular edge-on orbit in seconds."""
    planet=m_jup*MASS_RATIO
    total=BINARY+planet
    semimajor=(GM*total*(period_days*DAY/(2.*np.pi))**2)**(1./3.)
    return semimajor*planet/(total*C)


def run(draws=4096):
    rng=np.random.default_rng(172308231)
    p=Panel(read(OBS/'matched.csv'))
    r=p.solve()
    # Exactly undo the averaging operator on the estimator, not on the flux.
    # Use individual event frequencies, including the phase within each window.
    key=lambda r:(r['kic'],r['kind'],r['window'])
    lookup={key(z):i for i,z in enumerate(p.rows)}
    data=[z for z in read(OBS/'times.csv') if key(z) in lookup]
    labels=np.array([lookup[key(z)] for z in data])
    counts=np.bincount(labels)
    np.testing.assert_array_equal(counts,vec(p.rows,'n'))
    weight=r['h'][labels]/counts[labels]
    times=vec(data,'bkjd')-BASE
    one=np.zeros(draws)
    three=np.zeros(draws)
    always=np.zeros(draws)
    values=[]
    for k in IDS:
        sel=p.id[labels]==k
        t=times[sel]
        h=weight[sel]
        # Sum the response of three possible reflex orbits. No mutual interactions.
        low=max(120.,6.*float(CATALOG[k]['period']))
        masks=rng.random(draws)<.5
        y=np.zeros((3,draws))
        for i in range(3):
            periods=np.exp(rng.uniform(np.log(low),np.log(3.*365.25),draws))
            masses=np.exp(rng.uniform(np.log(.05),np.log(1.),draws))
            amp=amplitude(masses,periods)
            phi=rng.random(draws)*2.*np.pi
            for start in range(0,draws,256):
                idx=slice(start,start+256)
                response=h@np.sin(2.*np.pi*t[:,None]/periods[idx]+phi[idx])
                y[i,idx]=amp[idx]*response
            values.append(amp)
        one+=masks*y[0]
        three+=masks*y.sum(axis=0)
        always+=np.where(masks,y.sum(axis=0),y[0])
    out=[]
    for label,n,z in [('half_one',.5,one),('half_three',1.5,three),('one_or_three',2.,always)]:
        # Additive probability at fixed measured weights, integrating an independent
        # Gaussian noise analytically. This is not the measured rate in the archive.
        pfalse=ndtr(-5.-z/r['se'])+ndtr(-5.+z/r['se'])
        out.append(dict(population=label,n=draws,mean_planets=n,
             median_individual_amplitude_s=np.median(values),mean_change=z.mean(),
             rms_change=np.sqrt(np.mean(z**2)),median_abs=np.median(abs(z)),
             abs95=np.quantile(abs(z),.95),above_one=np.mean(abs(z)>1.),
             above_formal=np.mean(abs(z)>r['se']),conditional_white_false5=np.mean(pfalse)))
    write(SIM/'planet_response.csv',out)
    for row in out: print(row['population'],np.round([row[k] for k in ('rms_change','abs95','above_one')],4))


if __name__=='__main__': run()
