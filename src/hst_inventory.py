"""Match the STScI Hubble exposure catalog to the five executed visits.

Recreate the 2026-08-03 PAEC slice, not a list of measured eclipse times.
Release dates are converted from DDMonYY without depending on locale.
"""
import argparse
from collections import Counter
from datetime import date
from pathlib import Path
import gzip
import hashlib
import urllib.request
from catalog import WORK,ROOT,read,write
from field import DESIGN,OUT
from go17505 import FOLLOW

URL='https://archive.stsci.edu/hst/catalogs/paec_7-present.cat.gz'
PAEC=WORK/'paec.cat.gz'
LIST=FOLLOW/'hst_ids.csv'
MONTHS='Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()


def inventory(fetch=False):
    if fetch and not PAEC.exists():
        WORK.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL,timeout=240) as r: PAEC.write_bytes(r.read())
    visits={a['visit']:a for a in read(DESIGN/'hst_visits.csv')}
    targets={'KOI-'+a['koi']:a['kic'] for a in read(DESIGN/'hst_targets.csv')}
    entries=[]
    with gzip.open(PAEC,'rt',encoding='latin1') as stream:
        for text in stream:
            if ' 17505 ' not in text: continue
            fields=text.split()
            if len(fields)!=17 or fields[-4]!='17505': continue
            name=fields[-2]
            if len(name)!=9 or not name.startswith('IF8L') or fields[7]!='WFC3/IR':
                raise ValueError('unexpected program configuration')
            visit=name[4:6]
            target=fields[0]
            entry=visits[visit]
            if target!=entry['target']: raise ValueError('KIC correspondence changed')
            d=fields[-1]
            released=date(2000+int(d[5:]),1+MONTHS.index(d[2:5]),int(d[:2]))
            entries.append(dict(dataset=name,kic=targets[target],target=target,visit=visit,
                       grism_or_filter=fields[10],catalog_exposure_s=fields[-5],
                       release_date=released.isoformat(),visit_status=entry['archive_state']))
    entries.sort(key=lambda a:a['dataset'])
    if len(set(a['dataset'] for a in entries))!=518 or len(entries)!=518: raise ValueError('PAEC set changed')
    if LIST.exists() and read(LIST)!=entries: raise ValueError('PAEC content drift')
    write(LIST,entries)
    totals=[]
    for v in sorted(visits):
        subset=[x for x in entries if x['visit']==v]
        grism=[x for x in subset if x['grism_or_filter']=='G141']
        first=grism[0]
        totals.append(dict(visit=v,kic=first['kic'],state=first['visit_status'],n_entries=len(subset),
                      n_G141=len(grism),nominal_G141_s=first['catalog_exposure_s'],
                      G141_total_s=sum(int(x['catalog_exposure_s']) for x in grism),
                      released_by=max(x['release_date'] for x in subset)))
    write(OUT/'hst_inventory.csv',totals)
    print('Catalog entries, G141, G141 excluding failed visit',len(entries),
          sum(r['n_G141'] for r in totals),sum(r['n_G141'] for r in totals if r['state']=='archived'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch',action='store_true')
    inventory(p.parse_args().fetch)
