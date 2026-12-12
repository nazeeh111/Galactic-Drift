"""Optional online reconstruction of small ancillary inputs from the public catalogs."""
import urllib.request
from pathlib import Path
import numpy as np
from catalog import ROOT,WORK,read,write,xyz,ICRS_TO_GAL,download
from tables import sha,dr3
from photometry import RAW

SOURCES=[
 ('kepler_dr3_good.fits','https://users.flatironinstitute.org/~mbedell/gaia-kepler/kepler_dr3_good.fits',
  'ce5837a112f3b973e3f67e4b8ca6140a9dabdf92c5c4274d2bac23f927a5a3b0'),
 ('photometry/04144236.00.lc.data','https://keplerebs.villanova.edu/data/?k=4144236.00&cadence=lc&data=data',
  '83171e046d1fedc1d015b8d24432bb7fcb6bc107643116eb23604170b0557b7f')]


def fetch():
    for name,url,checksum in SOURCES:
        p=WORK/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with urllib.request.urlopen(url,timeout=150) as r: content=r.read()
            p.write_bytes(content)
        if sha(p)!=checksum: raise ValueError("unexpected version: "+name)


def verify_hst():
    # Coordinates and scheduling periods in the GO-17505 phase-II listing are
    # metadata, not measurements of a mid-eclipse time.
    catalog=[r.split(',') for r in download('k')[8:] if r.strip()]
    v=xyz(*zip(*[x[6:8] for x in catalog]))
    for r in read(ROOT/'data/design/hst_targets.csv'):
        los=xyz([r['ra']],[r['dec']])@ICRS_TO_GAL.T
        d=np.linalg.norm(v-los,axis=1)*206264.806
        i=int(np.argmin(d))
        if catalog[i][0]!=r['kic'] or d[i]>2 or abs(float(catalog[i][1])-float(r['program_period_d']))>.001:
            raise ValueError('HST target cross-identification failed: KOI '+r['koi'])
        print(r['koi'],catalog[i][0],d[i])


if __name__=='__main__':
    fetch()
    dr3()
    verify_hst()
