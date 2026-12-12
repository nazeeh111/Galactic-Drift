"""Small read-only FITS adapter for fixed-length, unscaled public BINTABLEs.

Avoid an installation dependency for the offline replay. Fail closed for
variable-length arrays, numeric scaling, missing bytes and unsupported HDUs.
"""
from pathlib import Path
import hashlib
import re
import numpy as np
from catalog import CAT, WORK, ROOT, read, write, xyz


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def _header(f):
    head={}
    for _ in range(512):
        block=f.read(2880)
        if len(block)!=2880: raise ValueError('incomplete FITS header')
        for p in range(0,2880,80):
            line=block[p:p+80].decode('ascii')
            key=line[:8].strip()
            if key=='END': return head
            if line[8:10]!='= ': continue
            val=line[10:].strip()
            if val.startswith("'"): val=val[1:].split("'")[0].strip()
            else:
                val=val.partition('/')[0].strip()
                try: val=int(val)
                except ValueError:
                    try: val=float(val.replace('D','E'))
                    except ValueError: pass
            head[key]=val
    raise ValueError('excessive header length')


def extensions(path):
    size=Path(path).stat().st_size
    if size%2880: raise ValueError('invalid FITS size')
    with open(path,'rb') as f:
        primary=_header(f)
        if primary.get('SIMPLE')!='T' or primary['NAXIS']!=0:
            raise ValueError('expected empty primary HDU')
        while f.tell()<size:
            h=_header(f)
            if h.get('XTENSION')!='BINTABLE' or h.get('PCOUNT',0) or h['NAXIS']!=2:
                raise ValueError('only simple binary tables are supported')
            code={'B':'u1','I':'>i2','J':'>i4','K':'>i8','E':'>f4','D':'>f8','L':'S1','C':'>c8','M':'>c16'}
            fields=[]
            for j in range(1,h['TFIELDS']+1):
                name=h['TTYPE'+str(j)].lower()
                form=h['TFORM'+str(j)]
                m=re.fullmatch(r'(\d*)([A-Z])',form)
                if not m: raise ValueError((name,form))
                n=int(m[1] or 1)
                fmt=m[2]
                if h.get(f'TZERO{j}',0)!=0 or h.get(f'TSCAL{j}',1)!=1:
                    raise ValueError('scaled column: '+name)
                if fmt in ['A','X']:
                    fields.append((name,'S'+str(n if fmt=='A' else (n+7)//8)))
                elif fmt in code:
                    fields.append((name,code[fmt]) if n==1 else (name,code[fmt],(n,)))
                else: raise ValueError('unsupported format: '+form)
            dt=np.dtype(fields)
            if dt.itemsize!=h['NAXIS1']: raise ValueError('row size mismatch')
            count=h['NAXIS2']
            start=f.tell()
            end=start+count*dt.itemsize
            if end>size: raise ValueError('truncated BINTABLE')
            tab=np.memmap(path,dtype=dt,mode='r',offset=start,shape=(count,))
            yield primary,h,tab
            f.seek(end+(-end)%2880)


def dr3():
    path=WORK/'kepler_dr3_good.fits'
    _,head,data=next(extensions(path))
    print('DR3 cross-match',len(data),sha(path),data.dtype.names[:34])
    columns=['source_id','ra','dec','parallax','parallax_error','pmra','pmra_error','pmdec','pmdec_error','ruwe']
    rows=[]
    for star in read(CAT)+[dict(kic='4144236',ra='',dec='')]:
        idx=np.flatnonzero(data['kepid']==int(star['kic']))
        if len(idx)>1: raise ValueError('ambiguous KIC in one-to-one table')
        if not len(idx): continue
        record=data[idx[0]]
        r={'kic':star['kic'],**{c:record[c].item() for c in columns}}
        if not isinstance(r['source_id'],int) or r['source_id']<=0:
            raise ValueError('Gaia identifier lost integer precision')
        if star['ra']:
            uv=xyz([star['ra'],r['ra']],[star['dec'],r['dec']])
            r['tic_sep_arcsec']=np.linalg.norm(uv[0]-uv[1])*206264.806
        else: r['tic_sep_arcsec']=''
        rows.append(r)
    print('matched',len(rows),'out of',len(read(CAT))+1)
    print('largest TIC offset',max(r['tic_sep_arcsec'] or 0 for r in rows))
    write(ROOT/'data/design/dr3.csv',rows)


if __name__=='__main__': dr3()
