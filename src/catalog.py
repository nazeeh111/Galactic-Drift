"""Reconstruct the public input slice. Re-download only under the explicit fetch command."""
from pathlib import Path
import csv
import hashlib
import io
import sys
import subprocess
import urllib.request
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work'
CAT=ROOT/'data/design/catalog.csv'
K='ronastro02/TESS-Kepler-EB-Cross-Match/344e599c217430ef7d4502efd972df5b91a16523/'
INPUTS={
 'k':(K+'KIC_EBS.txt','89204c21ccf7632d925e4a63d96333bf4e96663e'),
 't':(K+'TESS_EB_catalog.csv','78ad9750854804dce1a7ba6247389bbea786991b'),
 'g':('ExoJulia/SysSimData/7df20e730dafa3e24ff5ae82a1fd5482c71cc2a1/GKSPCPapTable1_2020-04-16.txt',
      '6a70883f59d1ba4f08039cbf5f4bfea24c90f6ef'),
 'lc':('digdugh/alles/015507cf8785b90201a74d25971701a1b2b547e2/KEPLER.csv',
       '9e130c4a4c03ebd2cd23cf1e1cfc6c716098a752')}
HEADER='kic,period,period_err,bjd0,bjd0_err,morph,l,b,kp,tic,ra,dec,pmra,pmdec,tmag,tess_period,sep_arcsec,sectors,t0_tess,st0_tess,speriod_tess,pw,pd,pp,sw,sd,sp,plx,eplx,ruwe,neighbors'
ICRS_TO_GAL=np.array([[-.0548755604,-.8734370902,-.4838350155],
 [.4941094279,-.44482963,.7469822445],[-.867666149,-.1980763734,.4559837762]])


def download(label,via_gh=False):
    path,digest=INPUTS[label]
    cache=WORK/digest
    if cache.exists():
        data=cache.read_bytes()
    elif via_gh:
        # File bodies only. Match the pinned Git blob before using the bytes.
        owner,repo=path.split('/')[:2]
        api=f'repos/{owner}/{repo}/git/blobs/{digest}'
        data=subprocess.check_output(['gh','api','-H','Accept: application/vnd.github.raw+json',api],timeout=300)
    else:
        with urllib.request.urlopen('https://raw.githubusercontent.com/'+path,timeout=150) as r:
            data=r.read()
    if hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=digest:
        raise ValueError('unexpected Git blob for '+label)
    if not cache.exists(): cache.write_bytes(data)
    return data.decode('utf8').splitlines()


def xyz(ra,dec):
    a,b=np.deg2rad(np.array([ra,dec],float))
    return np.column_stack((np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)))


def crossmatch(k,t,g):
    """Apply same-period and angular gates, retaining the catalog's raw coordinates."""
    gl={x.split('&')[0]:x.split('&') for x in g[1:]}
    tr=list(csv.reader(t[1:]))
    y=xyz(*zip(*[r[5:7] for r in tr]))@ICRS_TO_GAL.T
    out=io.StringIO()
    w=csv.writer(out,lineterminator='\n')
    w.writerow(HEADER.split(','))
    before=0
    for x in csv.reader(k[8:]):
        if not x: continue
        p=xyz(x[6],x[7])
        sep=np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm(y-p,axis=1)/2,0,1)))*3600
        before+=np.sum(sep<8)
        for j in np.flatnonzero(sep<2):
            z=tr[j]
            if not 0<=float(x[5])<.5 or abs(float(x[1])/float(z[13])-1)>=.002: continue
            a=gl.get(x[0],['']*13)
            w.writerow(x[:9]+[z[0]]+z[5:10]+[z[13],f'{sep[j]:.4f}',z[28].replace(',',' ')]+
                       z[11:13]+[z[14]]+z[16:22]+a[5:7]+a[9:11])
    print('Raw rows within 8 arcsec',before)
    return out.getvalue()


def pilot_window(lines):
    keep=[]
    for line in lines[1:]:
        if not line: continue
        u=(float(line.split(',')[0])-146.723069)/27.7958079
        if abs(u-round(u))*27.7958079<=.38 or abs(u-.6207-round(u-.6207))*27.7958079<=.78:
            keep.append(line)
    if len(keep)!=5075: raise ValueError("changed Kepler-34 window")
    return '\n'.join(keep)+'\n'


def read(path):
    with Path(path).open() as f: return list(csv.DictReader(f))


def write(path,rows):
    rows=list(rows)
    if not rows: raise ValueError('empty table '+str(path))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def fetch(via_gh=False):
    WORK.mkdir(exist_ok=True)
    data=crossmatch(*(download(label,via_gh) for label in 'ktg'))
    if data!=CAT.read_text():
        (WORK/'rebuilt.csv').write_text(data)
        raise ValueError("catalog mismatch, see work/rebuilt.csv")
    (WORK/'kepler34.csv').write_text(pilot_window(download("lc",via_gh)))


if __name__=='__main__':
    if sys.argv[1:]==['fetch']: fetch()
    elif sys.argv[1:]==['fetch','--github']: fetch(via_gh=True)
    else: sys.exit('usage: python src/catalog.py fetch [--github]')
