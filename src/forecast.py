"""Freeze a cadence-only forecast before later TESS fluxes are used."""
import json
from collections import defaultdict
import numpy as np
from catalog import read, write
from field import (DESIGN, IDS, PAIRS, SIM, astrometry, Panel, diagnostic, shared_rows,
                   BASE, calendar, DAY, DECADE, Q0)
from photometry import names, tess_tables, plans, BRIDGE, KEP_LC
from timing import segments, coverage
from extract import metadata, ephemerides


def expected():
    plan=plans()
    windows=defaultdict(list)
    for k in IDS:
        t=np.loadtxt(names(k)[0][0],usecols=[0])
        t=np.unique(t[np.isfinite(t)]-54833.)
        streams=[('',t,KEP_LC,'KEB')]
        tables=tess_tables(k)
        for r in plan:
            if k not in (r['near'],r['far']): continue
            t=tables[r['provider']]['times']
            mask=(t>=r['btjd_start'])&(t<=r['btjd_end'])
            streams.append((r['window'],np.unique(t[mask])+BRIDGE,r['exposure_s']/DAY,r['provider']))
        for kind in 'PS':
            epoch,p,width,depth,_=metadata(k,kind)
            for win,t,exp,provider in streams:
                # Example transit V profile and a flat per-point relative noise,
                # allowing 1 s of correlated timing noise per 90/27 day window.
                ppm=400 if not win else 1800*np.sqrt(120/(exp*DAY))
                for n,tc,d in segments(t,t,t,epoch,p,width,exp):
                    if not coverage(d,exp/width): continue
                    x=d[0]; e=exp/width
                    f=lambda z:np.maximum(1-2*abs(z),0)
                    slope=depth*(f(x+e/2)-f(x-e/2))/(exp*DAY)
                    z=np.column_stack((np.ones(len(x)),x,f(x)))
                    slope=slope-z@np.linalg.lstsq(z,slope,rcond=None)[0]
                    sd=ppm*1.e-6/np.linalg.norm(slope)
                    windows[(k,kind,win or calendar(tc),provider)].append((tc,sd))
    raw=[]
    for (k,kind,w,provider),samples in sorted(windows.items()):
        tc,sd=np.asarray(samples).T
        raw.append(dict(kic=k,kind=kind,window=w,bkjd=tc.mean(),
             second=np.mean(((tc-BASE)*DAY/DECADE)**2),n=len(tc),
             provider=provider,a_s=0.,sa_s=np.sqrt(1+np.mean(sd**2)/len(sd))))
    rows=shared_rows(raw)
    return rows


def forecast():
    rows=expected()
    stars=astrometry()
    write(DESIGN/'geometry.csv',stars.values())
    write(DESIGN/'cycles.csv',ephemerides())
    write(DESIGN/'forecast_windows.csv',rows)
    # Forecast response contains proper motion only. No measured residuals.
    panel=Panel(rows,stars)
    panel.y=np.zeros(len(rows))
    tests=diagnostic(panel)
    write(DESIGN/'forecast_modes.csv',tests)
    r=panel.solve('sky')
    raw=np.array([Q0*(stars[p['far']]['gal']-stars[p['near']]['gal']) for p in PAIRS])
    result=dict(expected_windows=len(rows),expected_events=sum(r['n'] for r in rows),
                years=float(np.ptp(panel.t)*10),projected_sigma_scale=r['se'],
                raw_differential_min_ms=float(np.min(abs(raw))*1000),
                raw_differential_max_ms=float(np.max(abs(raw))*1000),
                projected_expected_snr=1/r['se'],kept_ids=sorted(set(panel.id)))
    (DESIGN/'forecast.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)


if __name__=='__main__': forecast()
