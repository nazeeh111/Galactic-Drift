"""Independent audit of the 0.1 s cut in Fig. 1 of arXiv:2112.08231.

Read the public VizieR all-columns TSV for J/MNRAS/489/1644. Only
predicted secular terms, flags and counts are exported. The catalog
parameter values themselves are not republished here.
"""
import argparse
import hashlib
import urllib.request
import numpy as np
from catalog import ROOT, WORK, read, write
from physical import contaminants

QUERY = ('https://vizier.idia.ac.za/viz-bin/asu-tsv?'
         '-oc.form=dec&-out.max=9999&-out.all=2&-order=I&' +
         '&'.join('-source=J/MNRAS/489/1644/table'+str(i) for i in range(2,6)) + '&')
DATA = WORK/'wind.tsv'
DIGEST = ROOT/'results/windemuth.sha256'


def parse(path):
    """Ignore VizieR metadata and column units, require unique KICs."""
    tables = {}
    for block in path.read_text(encoding='utf-8').split('#Table')[1:]:
        lines = block.splitlines()
        number = int(lines[0].strip().rstrip(':').split('table')[-1])
        raw = [r.split('\t') for r in lines[1:] if r.strip() and not r.startswith('#')]
        if not raw or not raw[2][1].startswith('-'):
            raise ValueError('unexpected VizieR headers')
        rows = [dict(zip(raw[0], r, strict=True)) for r in raw[3:]]
        tables[number] = {int(r['ID']): r for r in rows}
        if len(tables[number]) != len(rows):
            raise ValueError('duplicate KIC in table '+str(number))
    if [len(tables[i]) for i in range(2,6)] != [728,728,728,84]:
        raise ValueError('incomplete catalog')
    if not (tables[2].keys() == tables[3].keys() == tables[4].keys() >= tables[5].keys()):
        raise ValueError('inconsistent table membership')
    return tables


def audit(t, record=False):
    ids = sorted(t[2])
    def get(i, field):
        return np.array([float(t[i][k][field]) for k in ids])
    # Validate a canonical hash of only the used, sorted input data.
    raw = []
    for i, names in [(2,('P','esinw','ecosw')), (3,('M1','M2','R1','R2')),
                     (4,('P','esinw','ecosw')), (5,())]:
        for k,r in sorted(t[i].items()):
            raw.append(','.join([str(i),str(k)]+[float(r[name]).hex() for name in names]))
    digest = hashlib.sha256(('\n'.join(raw)+'\n').encode('ascii')).hexdigest()
    if record and not DIGEST.exists():
        DIGEST.write_text(digest+'\n')
    if digest != DIGEST.read_text().strip():
        raise ValueError('unexpected input data digest')
    # Two tabulated primary radii are negative in solar units.
    invalid = [k for k in ids if min(float(t[3][k][f]) for f in ('M1','M2','R1','R2'))<=0]
    if invalid != [10287248,11455484]:
        raise ValueError('invalid radius set changed')
    write(ROOT/'results/windemuth_excluded.csv',
          [dict(kic=k,reason='nonpositive R1') for k in invalid])
    ids = [k for k in ids if k not in invalid]
    mass, radius = [[get(3,letter+str(i)) for i in (1,2)] for letter in 'MR']
    if np.min([*mass,*radius])<=0:
        raise ValueError('unphysical mass or radius')
    def alternative(i, angle='measured'):
        p,s,c = [get(i,k) for k in ('P','esinw','ecosw')]
        e = np.hypot(s,c)
        if np.max(e)>=1 or np.min(p)<=0:
            raise ValueError('unphysical e or P')
        w = np.arctan2(s,c)
        if angle=='zero':
            w = np.zeros_like(w)
        elif angle=='worst':
            # Maximize |cos(w)|/(1+e sin(w))^3 over w, holding e fixed.
            w = np.arcsin(-6*e/(1+np.sqrt(1+24*e**2)))
        elif angle=='secondary':
            w = w + np.pi
        return contaminants(p,e=e,omega=w,mass=mass,radius=radius)
    c = alternative(2)
    q = c['quad_tide_s']
    # If all apsidal rates are aligned and prograde, square their sum.
    combined = sum(np.sqrt(abs(c[k])) for k in ('quad_tide_s','quad_spin_s','gr_s'))**2
    scenarios = dict(tab2_measured=abs(q),
                     tab4_ML_orbit=abs(alternative(4)['quad_tide_s']),
                     both_conjunctions=np.maximum(abs(q),abs(alternative(2,'secondary')['quad_tide_s'])),
                     omega_zero=abs(alternative(2,'zero')['quad_tide_s']),
                     worst_omega=abs(alternative(2,'worst')['quad_tide_s']),
                     coherent_prograde=combined, unsynchronized_decay=abs(c['tide_s']))
    etv = np.isin(ids,list(t[5]))
    short = abs(get(2,'P'))<15
    summary = []
    for name,a in scenarios.items():
        if not np.all(np.isfinite(a)):
            raise ValueError('nonfinite forecast')
        ok = a<.1
        summary.append(dict(scenario=name,n=len(ids),below_100ms=int(ok.sum()),
            below_100ms_no_flag=int(sum(ok&~etv)),below_100ms_p_ge15d=int(sum(ok&~short)),
            below_52_63ms=int(sum(a<.05263241145)),below_5ms=int(sum(a<.005)),
            mean_m1=mass[0][ok].mean(),sd_m1=mass[0][ok].std(),
            mean_m2=mass[1][ok].mean(),sd_m2=mass[1][ok].std()))
    write(ROOT/'results/windemuth_counts.csv',summary)
    sample = {int(r[k]) for r in read(ROOT/'data/design/pairs.csv') for k in ('near','far')}
    program = {int(r['kic']) for r in read(ROOT/'data/design/hst_targets.csv')}
    rows = [dict(kic=k,in_field=int(k in sample),in_GO17505=int(k in program),
                 etv_candidate=int(etv[i]),**{key:v[i] for key,v in c.items()},
                 coherent_abs_s=combined[i],worst_quad_abs_s=scenarios['worst_omega'][i])
            for i,k in enumerate(ids)]
    write(ROOT/'simulations/windemuth.csv',rows)
    print('Counts below 100 ms',[(r['scenario'],r['below_100ms']) for r in summary])
    print('Flagged in matched cohort',[r['kic'] for r in rows if r['in_field'] and r['etv_candidate']])
    print('KIC 4144236 present',4144236 in t[2])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--record',action='store_true',help='record digest on first use only')
    args = p.parse_args()
    if args.fetch and not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(QUERY,timeout=180) as f:
            DATA.write_bytes(f.read())
    audit(parse(DATA),args.record)
