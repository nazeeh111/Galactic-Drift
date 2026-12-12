"""Post-selection audit against Borkovits et al., arXiv:2502.09480v1.

Use only the uncertain KIC 3335816 table row. The published model overlaps
these data and cannot serve as an independent prediction of a companion.
"""
import argparse
import re
import tarfile
import urllib.request
import numpy as np
from field import CATALOG,IDS,ROOT,OBS,OUT,DAY,read,vec
from catalog import WORK,write
from physical import C,RSUN

STAR='3335816'
SOURCE=WORK/'triples.tar.gz'
URL='https://arxiv.org/src/2502.09480v1'


def validate(fetch=False):
    if fetch and not SOURCE.exists():
        WORK.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL,timeout=180) as src: SOURCE.write_bytes(src.read())
    with tarfile.open(SOURCE,'r:*') as archive:
        entry=archive.getmember('aa53616-24-final.tex')
        if not entry.isfile() or entry.size>8_000_000: raise ValueError('unexpected source')
        tex=archive.extractfile(entry).read().decode('latin1')
    matched=[k for k in IDS if re.search(r'(?<!\d)'+k+r'(?!\d)',tex)]
    if matched!=[STAR]: raise ValueError('check published KIC list')
    line=next(r for r in tex.splitlines() if r.startswith(STAR+' &'))
    for value in ('7.422096(1)','6088(189)','325(13)','0.47(3)','317(5)','54950(106)'):
        if value not in line: raise ValueError('table row changed')
    if 'Very uncertain LTTE solutions' not in tex: raise ValueError('inspect orbit quality')
    print('Exact KIC mentions in v1 source only',matched)


def light_time(t):
    """Projected Keplerian delay. Minus sign for the argument of the outer body.

    t is BKJD, and periastron passage is BJD minus 2400000. An additive
    constant is absorbed by a separate intercept per eclipse kind.
    """
    e=.47
    w=np.deg2rad(317.)
    mean=(np.asarray(t)+54833.-54950.)*(2.*np.pi/6088.)
    ecc=mean
    for _ in range(12):
        ecc=ecc-(ecc-e*np.sin(ecc)-mean)/(1.-e*np.cos(ecc))
    a=325.*RSUN/C
    return -a*((np.cos(ecc)-e)*np.sin(w)+np.sqrt(1-e**2)*np.sin(ecc)*np.cos(w))


def audit():
    period=float(CATALOG[STAR]['period'])
    base=[r for r in read(OBS/'times.csv') if r['kic']==STAR and r['window'].startswith('K')]
    late=read(ROOT/'data/exploratory/wide.csv')
    if any(r['kic']!=STAR for r in late): raise ValueError('target changed')
    out=[]
    for kind in 'PS':
        a=[r for r in base if r['kind']==kind]
        b=[r for r in late if r['kind']==kind]
        allrows=a+b
        k=vec(allrows,'cycle')
        t=vec(allrows,'bkjd')
        shift=(7.422096-period)*DAY*k
        d=light_time(t)
        for m in 'ab':
            y=vec(allrows,m+'_s')
            for label,v in [('catalog',np.zeros_like(d)),('published_period',shift),
                            ('orbital_projection',shift+d),('reverse_sign',shift-d),
                            ('printed_factor_v1',shift+d*(1.-.47)/(1.+.47))]:
                diff=y-v
                off=np.median(diff[:len(a)])
                resid=diff-off
                out.append(dict(kic=STAR,kind=kind,method=m,model=label,nK=len(a),nT=len(b),
                    k_median_abs_s=np.median(abs(resid[:len(a)])),
                    t_median_s=np.median(resid[len(a):]),t_median_abs_s=np.median(abs(resid[len(a):])),
                    t_rms_s=np.sqrt(np.mean(resid[len(a):]**2))))
    write(OUT/'companion_check.csv',out)
    for row in out:
        if row['method']=='a': print(row['kind'],row['model'],round(row['t_median_abs_s'],2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--validate',action='store_true')
    args=ap.parse_args()
    if args.fetch or args.validate: validate(args.fetch)
    audit()
