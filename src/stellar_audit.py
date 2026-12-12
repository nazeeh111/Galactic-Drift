"""External flags for selection diagnostics. Never reselect the locked cohort."""
import numpy as np
from field import IDS,PAIRS,OUT,SIM,CATALOG,DESIGN,ROOT,read,vec,Panel,OBS
from catalog import WORK,write
from tables import extensions
from windemuth import parse,DATA
from kepler_screen import SLICE
from targeting import candidates,match
from go17505 import FOLLOW


def audit():
    kpl=next(extensions(WORK/'kepler_dr3_good.fits'))[-1]
    by={int(k):j for j,k in enumerate(kpl['kepid'])}
    wind=parse(DATA)
    scenario={int(r['kic']):r for r in read(SIM/'windemuth.csv')}
    allk=[int(r['kic']) for r in read(SLICE)]
    confirmed={k for k in allk if k in by and kpl[by[k]]['nconfp']>0}
    out=[]
    for k in sorted(set(map(int,IDS))|confirmed|{6307537}):
        i=by[k]
        public=wind[2].get(k)
        star=kpl[i]
        e=float(np.hypot(float(public['esinw']),float(public['ecosw']))) if public else None
        out.append(dict(kic=k,locked=int(str(k) in IDS),source_id=int(star['source_id']),
                nconfp=int(star['nconfp']),gaia_non_single_star=int(star['non_single_star']),
                wind_e=e,wind_etv=int(k in wind[5]),quad_tidal_s=scenario.get(k,{}).get('quad_tide_s','')))
    write(FOLLOW/'stellar_flags.csv',out)
    s=[x for x in out if x['locked']]
    print('matched with e > 0.01',sum(r['wind_e']>.01 for r in s),
          'absolute quadrupole >= .1s',sum(abs(float(r['quad_tidal_s']))>=.1 for r in s))
    print('nominal screen',len(allk),sum(k in by for k in allk),len(confirmed))
    stars=candidates()
    clean=[r for r in stars if r['kic'] not in confirmed]
    counts=[]
    for p in (0,10,15,25):
        for per,mag,angle in [(1.25,1.,3.5),(1.5,2.,3.5),(1.5,2.,7.)]:
            c,_=match(clean,p,per,mag,angle)
            counts.append(c)
    write(OUT/'recruitment_no_planet_hosts.csv',counts)


def diagnostic():
    flags=[r for r in read(FOLLOW/'stellar_flags.csv') if r['locked']=='1']
    data=read(OBS/'matched.csv')
    # These are decline-in-leverage checks. They cannot validate the rest as clean.
    records=[]
    for name,key in [('planet_host',lambda r:int(r['nconfp'])>0),
                     ('eccentric',lambda r:float(r['wind_e'])>.01),
                     ('tidal',lambda r:abs(float(r['quad_tidal_s']))>=.1),
                     ('known_flags',lambda r:int(r['wind_etv'])+int(r['nconfp'])+int(r['gaia_non_single_star'])>0)]:
        remove={r['kic'] for r in flags if key(r)}
        pairs=[p for p in PAIRS if p['near'] not in remove and p['far'] not in remove]
        keep={p[m] for p in pairs for m in ('near','far')}
        retained=[r for r in data if r['kic'] in keep]
        try:
            if not retained: raise ValueError('no identifiable component')
            f=Panel(retained).solve()
            estimate=f['theta']; error=f['se']
            if f['dof']<=0: raise ValueError('no identifiable component')
        except ValueError as exc:
            if 'identifiable' not in str(exc): raise
            estimate='alias'; error='inf'
        records.append(dict(veto=name,flagged=len(remove),pairs_left=len(pairs),windows=len(retained),
                            scale=estimate,formal_se=error))
    write(OUT/'posthoc_veto.csv',records)
    for r in records: print(r['veto'],r['flagged'],r['pairs_left'],r['scale'])


if __name__=='__main__':
    import sys
    if '--offline' not in sys.argv: audit()
    diagnostic()
