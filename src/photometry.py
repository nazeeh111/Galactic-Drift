"""Archive adapter and window selection. No signal injection here."""
from collections import Counter
from pathlib import Path
import argparse
import urllib.request
import numpy as np
from catalog import WORK, ROOT, read, write
from field import IDS,PAIRS,CATALOG,DESIGN
from tables import extensions,sha
from timing import KEP_LC,DAY,BKJD_ZERO,BTJD_ZERO

RAW=WORK/'photometry'
# Exclude TASOC globally. The validation file showed signed flux and negative ferrs.
PROVIDERS=['SPOC','TESS-SPOC','QLP']
EXPOSURES=np.array([20.,120.,200.,600.,1800.])
HOLDOUT=2000. # BTJD, after the first 14/15 campaign
BRIDGE=BTJD_ZERO-BKJD_ZERO
EXTRAS={'6131659':'138639253','8572936':'272369124'}


def names(kic):
    tic=EXTRAS[kic] if kic in EXTRAS else CATALOG[kic]['tic']
    kn=f'{int(kic):08d}.00.lc.data'
    tn=f'tic{int(tic):010d}.fits'
    return [(RAW/kn, f'https://keplerebs.villanova.edu/data/?k={kic}.00&cadence=lc&data=data'),
            (RAW/tn, 'https://tessebs.villanova.edu/static/catalog/lc_data/'+tn)]


def acquire():
    RAW.mkdir(parents=True,exist_ok=True)
    manifest=DESIGN/'products.csv'
    expected={r['filename']:r for r in read(manifest)} if manifest.exists() else {}
    info=[]
    for k in IDS+list(EXTRAS):
        for p,url in names(k):
            if expected and p.name not in expected: continue
            if not p.exists():
                with urllib.request.urlopen(url,timeout=120) as response:
                    content=response.read()
                if p.suffix=='.fits' and not content.startswith(b'SIMPLE'):
                    raise ValueError('not FITS '+p.name)
                if p.suffix=='.data' and b'bjd' not in content[:150].lower():
                    raise ValueError('unexpected data header '+p.name)
                p.write_bytes(content)
            r=dict(kic=k,filename=p.name,url=url,bytes=p.stat().st_size,sha256=sha(p))
            if expected and expected[p.name]['sha256']!=r['sha256']:
                raise ValueError('changed upstream data: '+p.name)
            info.append(r)
    if not expected: write(manifest,info)


def clean(t,f,s):
    use=np.isfinite(t)&np.isfinite(f)&(f>0)
    t,f,s=t[use],f[use],s[use]
    order=np.argsort(t,kind='stable')
    t,f,s=t[order],f[order],s[order]
    keep=np.r_[True,np.diff(t)>1.e-7]
    if not len(t): raise ValueError('empty photometry')
    return t[keep],f[keep],s[keep]


def normalize(t,f,s):
    baseline=np.median(f)
    f=f/baseline
    s=s/baseline
    scatter=1.4826*np.median(abs(np.diff(f)))/np.sqrt(2.)
    fallback=max(1e-6,scatter)
    use=np.isfinite(s)&(s>fallback/50)&(s<fallback*20)
    return t,f,np.where(use,s,fallback)


def kepler(k,flux='dtr'):
    p=names(k)[0][0]
    t,f,e=np.loadtxt(p,usecols=(0,6,7) if flux=='dtr' else (0,4,5)).T
    if not 54833<np.nanmedian(t)<56500: raise ValueError('unexpected KEB time origin')
    t,f,e=clean(t-54833,f,e)
    if abs(np.median(np.diff(t))-KEP_LC)>1e-4: raise ValueError('Kepler cadence')
    return normalize(t,f,e)


def tess_tables(k):
    p=names(k)[1][0]
    tables={}
    for primary,h,data in extensions(p):
        name=h['EXTNAME'].strip().upper()
        if name not in PROVIDERS or len(data)<50: continue
        if name in tables: raise ValueError('duplicate provider')
        t=data['times']
        if not 1000<np.nanmedian(t)<5000: raise ValueError('expected BTJD '+k)
        tables[name]=data
    return tables


def coverage_index(tables):
    """Survey availability using only timestamps. Each 27-d block has one cadence."""
    choices={}
    for name,data in tables.items():
        t=data['times']
        t=np.unique(t[np.isfinite(t)])
        if len(t)<50: continue
        # Fixed common calendar cuts. Do not infer official sector labels from time.
        w=np.floor((t-1683)/27).astype(int)
        for i in np.unique(w):
            vals=t[w==i]
            if len(vals)<100: continue
            med=np.median(np.diff(vals))*DAY
            ex=float(EXPOSURES[np.argmin(abs(EXPOSURES-med))])
            if abs(med-ex)>ex*.03: continue
            if len(vals)*ex/DAY<2.: continue
            choices[(int(i),name,ex)]=[len(vals),float(vals[0]),float(vals[-1])]
    return choices


def plans(pairs=PAIRS, output=DESIGN/'tess_windows.csv'):
    rows=[]
    for p in pairs:
        ids=[p['near'],p['far']]
        a,b=[coverage_index(tess_tables(k)) for k in ids]
        common={}
        for i,name,ex in sorted(set(a)&set(b)):
            key=(i,name,ex)
            start=max(a[key][1],b[key][1])
            end=min(a[key][2],b[key][2])
            if end-start<3: continue
            score=(ex,PROVIDERS.index(name),-min(a[key][0],b[key][0]))
            if i not in common or common[i][0]>score:
                common[i]=(score,dict(pair=p['pair'],near=ids[0],far=ids[1],window=f'T{i:03d}',
                            provider=name,exposure_s=ex,btjd_start=start,btjd_end=end,
                            n_near=a[key][0],n_far=b[key][0],split='test' if start>=HOLDOUT else 'train'))
        rows.extend(record for _,record in common.values())
    if not rows: raise ValueError('no common TESS photometry')
    write(output,rows)
    return rows


def tess(k,plan,reveal=False):
    if not plan: return {}
    data=tess_tables(k)
    chosen={}
    for r in plan:
        if k not in (r['near'],r['far']) or (r['split']=='test' and not reveal): continue
        x=data[r['provider']]
        start,end=float(r['btjd_start']),float(r['btjd_end'])
        if not reveal and end>=HOLDOUT: raise ValueError('test window requested in training')
        t=x['times']
        keep=(t>=start)&(t<=end)
        u,f,s=normalize(*clean(t[keep]+BRIDGE,x['fluxes'][keep],x['ferrs'][keep]))
        chosen[r['window']]=(u,f,s,float(r['exposure_s'])/DAY,r['provider'])
    return chosen


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    if args.fetch: acquire()
    plan=plans()
    print(len(plan),'common TESS windows',Counter(r['provider'] for r in plan))
