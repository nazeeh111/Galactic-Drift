"""Timing forecasts, finite integrations and one extra eclipse after the cadence pilot."""
import numpy as np
from datetime import datetime
from catalog import read,write
from physical import Q0,DAY,DECADE,contaminants,hst
from projection import fit,nuisance
from pilot import SIM,TIMES,EP,P
from schedule import ORIGIN


def contact_sigma(tau,exposure,cadence,depth,noise):
    """Continuously sampled isolated trapezoid edges, all durations in seconds.

    Box averaging the derivative gives two ramps and one plateau at each edge.
    Requires an out-of-eclipse baseline and non-overlap of the two smeared edges.
    """
    a,b=sorted([tau,exposure])
    return noise/depth*np.sqrt(cadence*b/(2*(1.-a/(3*b))))


def trial():
    grid=[]
    for tau in [300.,600.,1200.,1800.,3600.,7200.]:
        for exp,ppm in [(120.,104.),(1765.5,400.)]:
            s=contact_sigma(tau,exp,exp,.25,ppm*1.e-6)
            grid.append(dict(ingress_s=tau,exposure_s=exp,point_ppm=ppm,depth=.25,
                   sigma_complete_s=s,sigma_50_identical_s=s/np.sqrt(50)))
    write(SIM/'integrated_precision.csv',grid)
    # A paired simultaneous reference with identical timing noise cancels
    # arbitrary common timing errors. This is prospective and hypothetical.
    data=read(TIMES)
    t=np.array([float(r['bkjd_calc']) for r in data])
    sig=np.array([float(r['model_sigma_s']) for r in data])
    typ=np.array([r['kind'] for r in data])
    def assess(days,types,error):
        td=(days-EP)*DAY/DECADE
        x=Q0*td**2
        z=nuisance(td,np.zeros(len(td)),kind=types)
        return fit(x,np.zeros_like(x),z,np.sqrt(2.)*error)['se']
    base=assess(t,typ,sig)
    samples=[]
    for year in range(2027,2037):
        center=(datetime(year,7,15,12)-ORIGIN).total_seconds()/DAY
        n=round((center-EP)/P)
        future=EP+n*P
        paired=assess(np.append(t,future),np.append(typ,'P'),np.append(sig,1.))
        samples.append(dict(year=year,cycle=n,nominal_bjd=2454833.+future,
                         reference_sigma_A0=paired,current_sigma_A0=base,
                         private_clock_sigma_A0=base))
    write(SIM/'pilot_epoch.csv',samples)
    print('pilot timing only',min(samples,key=lambda r:r['reference_sigma_A0']))


if __name__=='__main__': trial()
