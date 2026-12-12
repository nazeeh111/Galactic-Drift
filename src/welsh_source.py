"""Validate the comparison to Welsh et al. directly against arXiv:1204.3955v1.

Read one text file as data. Do not unpack the archive or execute external TeX.
"""
import argparse
import hashlib
import tarfile
import urllib.request
from decimal import Decimal
from catalog import WORK,write,read
from field import OBS
from published import compare

URL='https://arxiv.org/src/1204.3955v1'
ARCHIVE=WORK/'welsh.tar.gz'
DIGEST='f302ec342c10c4fbadaba05ca6444f468fabc28da3d44d97bd76cc7ddbe720e7'


def parse(path):
    with tarfile.open(path,'r:*') as bundle:
        info=bundle.getmember('Kepler34-35.tex')
        if not info.isfile() or info.size>3_000_000: raise ValueError('unexpected source file')
        data=bundle.extractfile(info).read().decode('latin1')
    out=[]
    for kic,phase,n in [('8572936','.6206712',24),('9837578','.5055686',33)]:
        lines=[r for r in data.splitlines() if phase in r and r.count('&')==5]
        if len(lines)!=n: raise ValueError('different source table')
        for i,line in enumerate(lines):
            values=[a.strip() for a in line.partition(r'\\')[0].split('&')]
            if float(values[0])!=i: raise ValueError('cycle mismatch')
            for j,kind in [(0,'P'),(3,'S')]:
                cycle,t,s=values[j:j+3]
                if t=='...' and s=='...': continue
                out.append(dict(kic=kic,kind=kind,cycle=cycle,
                    bkjd_pub=f'{Decimal(t)+167:.6f}',sigma_s=f'{Decimal(s)*60:.3f}'))
    if len(out)!=102: raise ValueError('source count')
    return out


def audit(fetch=False):
    WORK.mkdir(exist_ok=True)
    if fetch and not ARCHIVE.exists():
        with urllib.request.urlopen(URL,timeout=180) as response: ARCHIVE.write_bytes(response.read())
    table=parse(ARCHIVE)
    temp=WORK/'welsh_from_source.csv'
    write(temp,table)
    if hashlib.sha256(temp.read_bytes()).hexdigest()!=DIGEST: raise ValueError('published values changed')
    (WORK/'welsh.csv').write_bytes(temp.read_bytes())
    before=read(OBS/'welsh_comparison.csv')
    compare(OBS/'times.csv')
    if read(OBS/'welsh_comparison.csv')!=before: raise ValueError('comparison changed')
    print('Verified',len(table),'published values and',len(before),'event comparisons')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    audit(parser.parse_args().fetch)
