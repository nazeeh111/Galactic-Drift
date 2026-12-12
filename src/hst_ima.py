"""Read-only adapter for WFC3/IR calibrated spatial scans in public MAST ZIP files.

Restrict the archive to individual G141 IMA member names from the inventory.
FITS files are interpreted in memory. Nothing in an archive is executed,
extracted to arbitrary paths or copied into the public repository.
"""
from pathlib import Path
import hashlib
import io
import math
import zipfile
import numpy as np
from tables import _header
from catalog import WORK,read,write
from go17505 import FOLLOW
from hst_sampling import CADENCE

FOLDER=WORK/'hst'
VALID=('01','02','03','05')


def filenames(z):
    paths={}
    for info in z.infolist():
        name=Path(info.filename).name.lower()
        if not name.endswith('_ima.fits'): continue
        root=name[:-9].upper()
        if info.file_size>50_000_000 or root in paths: raise ValueError('unexpected or repeated IMA entry')
        paths[root]=info.filename
    return paths


def parse(data,root):
    f=io.BytesIO(data)
    header=_header(f)
    if header['NAXIS']!=0 or header['SIMPLE']!='T' or header['ROOTNAME'].upper()!=root:
        raise ValueError('unexpected primary header')
    if int(header['PROPOSID'])!=17505 or header['FILTER']!='G141' or header['OBSMODE']!='MULTIACCUM':
        raise ValueError('expected program 17505 G141 MULTIACCUM')
    if header.get('SCAN_TYP')!='C': raise ValueError('not a continuous scan')
    items={}
    while f.tell()<len(data):
        a=_header(f)
        if a['XTENSION']!='IMAGE' or a.get('PCOUNT',0) or a.get('GCOUNT',1)!=1:
            raise ValueError('non-image extension')
        dim=a['NAXIS']
        shape=tuple(a['NAXIS'+str(i+1)] for i in range(dim))[::-1]
        n=math.prod(shape) if dim else 0
        dt=np.dtype({-32:'>f4',16:'>i2',32:'>i4',-64:'>f8',8:'u1'}[a['BITPIX']])
        length=n*dt.itemsize
        if f.tell()+length>len(data): raise ValueError('truncated FITS image')
        key=(a['EXTNAME'],a['EXTVER'])
        if key in items: raise ValueError('duplicate image extension')
        if dim and key[0] in ('SCI','ERR','DQ'):
            u=np.frombuffer(data,dtype=dt,count=n,offset=f.tell()).reshape(shape)
            u=u.astype(np.int32 if key[0]=='DQ' else np.float64)
            u=u*a.get('BSCALE',1)+a.get('BZERO',0)
            if key[0]=='DQ': u=u.astype(np.int32)&65535
            items[key]=a,u
        f.seek(length+(-length)%2880,1)
    if f.tell()!=len(data): raise ValueError('bad FITS padding')
    ext=list(range(header['NSAMP'],0,-1))
    if any(items['SCI',i][0].get('BUNIT')!='ELECTRONS' for i in ext):
        raise ValueError('expected cumulative electrons, inspect units')
    t=np.array([items['SCI',i][0]['SAMPTIME'] for i in ext])
    if np.any(np.diff(t)<=0) or abs(t[0])>.01 or abs(t[-1]-header['EXPTIME'])>.002:
        raise ValueError('inconsistent read times')
    science,error,dq=[np.array([items[name,i][1] for i in ext]) for name in ('SCI','ERR','DQ')]
    if science.shape[1:]!=(266,266) or not science.shape==error.shape==dq.shape:
        raise ValueError('unexpected GRISM256 dimensions')
    return header,t,science,error,dq


def scans(visit,path=None,probe=False):
    if visit not in VALID: raise ValueError('unplanned visit')
    rows=[r for r in read(CADENCE) if r['visit']==visit and r['use']=='1']
    if probe: rows=rows[:1]
    path=FOLDER/('v'+visit+'.zip') if path is None else path
    with zipfile.ZipFile(path) as archive:
        files=filenames(archive)
        missing=set(r['dataset'] for r in rows)-set(files)
        if missing: raise ValueError('Missing datasets '+str(sorted(missing)[:6]))
        for r in rows:
            name=r['dataset']
            data=archive.read(files[name])
            h,t,y,e,q=parse(data,name)
            if abs(t[-1]-float(r['duration_s']))>.002: raise ValueError('MAST integration length')
            yield r,hashlib.sha256(data).hexdigest(),h,t,y,e,q


if __name__=='__main__':
    # Visit 02 is the development visit in the separate detector protocol.
    for r,d,h,t,y,e,q in scans('02',FOLDER/'probe.zip',probe=True):
        print(r['dataset'],t,np.round(h['SCAN_ANG'],4),h.get('SCAN_RAT'),h.get('BUNIT'))
        print('flags',np.unique(q[-1],return_counts=True))
        for a,b in [(0,1),(1,2),(3,4),(6,7),(10,11),(1,11)]:
            diff=y[b]-y[a]
            yy,xx=np.where(diff>np.nanpercentile(diff,99.7))
            print(a,b,np.round(np.nanpercentile(diff,[.2,25,50,98,99.5,99.95,100]),1),
                  'brightest y, x',np.round(np.quantile(yy,[.04,.5,.96])),np.round(np.quantile(xx,[.04,.5,.96])))
        np.savez(WORK/'hst/view_probe.npz',total=y[-1]-y[1],early=y[2]-y[1],late=y[-1]-y[-2])
