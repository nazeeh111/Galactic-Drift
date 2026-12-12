"""Population-model challenges and template retention."""
import numpy as np
from field import IDS, PAIRS, Panel, CATALOG, DESIGN, OBS, OUT, SIM, fit, vec, Q0, onehot
from projection import residual
from catalog import read,write
from physical import contaminants


def columns(p):
    period=np.array([float(CATALOG[i]['period']) for i in p.id])
    tide=contaminants(period)['tide_s']
    return {'intercept':p.tau,'logP':p.tau*np.log(period/5.),
            'tidal':p.tau*tide/Q0,'distance':p.tau*p.star('d50'),
            'antisymmetric':p.x*np.where(p.kind=='P',1.,-1.)}


def audit(panel,forecast=False):
    p=panel
    z=p.z()
    g=columns(p)
    y=np.zeros_like(p.y) if forecast else p.y
    info=p.solve(response=y)['se']**-2
    rows=[]
    for case in [(),('logP',),('tidal',),('intercept',),('intercept','logP'),
                 ('intercept','tidal'),('logP','tidal'),('intercept','logP','tidal'),
                 ('distance',),('antisymmetric',)]:
        v=np.column_stack([z]+[g[k] for k in case])
        r=fit(p.x,y,v,p.sigma)
        # Raw and projected pair cosines are computed separately. Global overlap is
        # defined relative to the stated baseline nuisance space.
        rows.append(dict(model='+'.join(case) or 'baseline',scale=r['theta'],
                    sigma=r['se'],fraction_vs_sky=1/(info*r['se']**2),
                    overlap_abs=np.sqrt(max(0,1-1/(info*r['se']**2)))))
    path=DESIGN if forecast else OUT
    write(path/('forecast_confounding.csv' if forecast else 'confounding.csv'),rows)
    a=fit(g['antisymmetric'],y,np.column_stack((z,p.x)),p.sigma)
    from blind import clock_vector
    u,v=clock_vector(p)
    leakage=max(abs(a['h']@u),abs(a['h']@v))
    assert leakage<1.e-5
    if not forecast:
        write(OUT/'signed.csv',[dict(signed_scale=a['theta'],sigma=a['se'],
                clock_or_sky_leakage=leakage,common_scale=rows[-1]['scale'])])
    print('confounding',[(r['model'],round(r['fraction_vs_sky'],4)) for r in rows])


if __name__=='__main__':
    import sys
    design='--forecast' in sys.argv
    audit(Panel(read(DESIGN/'forecast_windows.csv' if design else OBS/'matched.csv')),design)
