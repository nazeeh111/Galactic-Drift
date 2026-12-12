"""Archive-sampled HST forecast. Inputs are MAST metadata and Kepler profiles.

The geocenter approximation is sufficient only for placing a simulated
light curve. The missing spacecraft motion precludes precision timing.
"""
import argparse
import ctypes as ct
from datetime import datetime
from pathlib import Path
import numpy as np
from catalog import WORK,ROOT,read,write,xyz
from physical import DAY,C
from field import OUT,SIM,vec
from go17505 import FOLLOW,SAMPLE,starfile,elements
from hst_inventory import LIST
from photometry import normalize,clean
from timing import KEP_LC,segments,coverage,template
from projection import residual,onehot

ORIGIN=datetime(2000,1,1,12)
CADENCE=FOLLOW/'go17505_cadence.csv'
PROFILE=SIM/'go17505_shape.csv'
AU=149597870700.


class Time:
    """Use two ERFA v2.0.1 functions, with upstream regression vectors."""
    def __init__(self,path):
        lib=ct.CDLL(str(Path(path).resolve()))
        self.pos=lib.eraEpv00
        self.pos.restype=ct.c_int
        self.pos.argtypes=[ct.c_double]*2+[ct.POINTER(ct.c_double)]*2
        self.dt=lib.eraDtdb
        self.dt.restype=ct.c_double
        self.dt.argtypes=[ct.c_double]*6
        p=self.position(2400000.5,53411.52501161)
        np.testing.assert_allclose(p,[-.7714104440491112,.5598412061824171,.24259962777224524],
                                   atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(self.dt(2448939.5,.123,.76543,5.0123,5525.242,3190.),
                                   -.001280368005936999,atol=1.e-15,rtol=0.)

    def position(self,a,b):
        h=(ct.c_double*6)()
        p=(ct.c_double*6)()
        if self.pos(a,b,h,p): raise ValueError('date beyond calibrated ephemeris')
        return np.array(p[:3])

    def correction(self,stamp,exp,g):
        if not datetime(2024,1,1)<=stamp<datetime(2027,1,1): raise ValueError('recheck leap seconds')
        sec=(stamp-ORIGIN).total_seconds()+exp/2.
        tt=(sec+69.184)/DAY
        tdb_minus_tt=self.dt(2451545.,tt,(.5+sec/DAY)%1.,0.,0.,0.)
        pos=self.position(2451545.,tt+tdb_minus_tt/DAY)
        years=tt/365.25-16.
        dec=float(g['dec'])
        coord=xyz(float(g['ra'])+years*float(g['pmra'])/3600000/np.cos(np.deg2rad(dec)),
                  dec+years*float(g['pmdec'])/3600000)[0]
        geometric=pos@coord*AU/C
        return sec/DAY+(69.184+tdb_minus_tt+geometric)/DAY,tdb_minus_tt,geometric


def cadence(lib):
    erfa=Time(lib)
    rows=read(WORK/'mast17505.csv')
    names={r['dataset']:r for r in read(LIST)}
    stars={r['kic']:r for r in read(FOLLOW/'go17505_gaia.csv')}
    if len(rows)!=518 or set(names)!=set(r['sci_data_set_name'] for r in rows):
        raise ValueError('MAST and PAEC identifiers differ')
    data=[]
    for visit in ('01','02','03','04','05'):
        block=sorted([r for r in rows if r['sci_data_set_name'][4:6]==visit and
                      r['sci_spec_1234']=='G141'],key=lambda r:r['sci_start_time'])
        old=None
        number=0
        # Two scan pointings. This is not an independent measurement of scan direction.
        xy=np.column_stack((vec(block,'sci_ra')*np.cos(np.deg2rad(float(block[0]['sci_dec']))),
                            vec(block,'sci_dec')))
        xy-=xy.mean(axis=0)
        _,_,vh=np.linalg.svd(xy,full_matrices=False)
        side=xy@vh[0]*np.sign(vh[0,np.argmax(abs(vh[0]))])
        for r,z in zip(block,side):
            a=names[r['sci_data_set_name']]
            if r['sci_pep_id']!='17505' or a['target']!=r['sci_targname'] or a['grism_or_filter']!='G141':
                raise ValueError('program mismatch')
            t0=datetime.fromisoformat(r['sci_start_time'])
            t1=datetime.fromisoformat(r['sci_stop_time'])
            if old is None or (t0-old).total_seconds()>1200: number+=1
            old=t0
            exp=float(r['sci_actual_duration'])
            discrepancy=(t1-t0).total_seconds()-exp
            t,d,g=erfa.correction(t0,exp,stars[a['kic']])
            data.append(dict(kic=a['kic'],visit=visit,dataset=a['dataset'],orbit_group=number,
                    pointing_group=int(z>=0),utc_start=r['sci_start_time'],utc_stop=r['sci_stop_time'],
                    duration_s=exp,stop_discrepancy_s=discrepancy,tdb_minus_tt_s=d,
                    geocentric_light_s=g,approx_bjd_minus_2451545=t,use=int(visit!='04')))
    if len(data)!=513 or sum(r['use'] for r in data)!=374: raise ValueError('G141 count')
    write(CADENCE,data)


def train():
    out=[]
    data=read(CADENCE)
    solved=read(OUT/'go17505_ephemerides.csv')
    for g in read(SAMPLE):
        k=g['kic']
        rows=[r for r in data if r['kic']==k and r['use']=='1']
        eph=next(r for r in solved if r['kic']==k and r['kind']=='P' and r['method']=='a')
        dt=(vec(rows,'approx_bjd_minus_2451545')-(float(eph['prediction_bjd'])-2451545))*DAY
        exp=vec(rows,'duration_s')
        if np.ptp(exp)>.001: raise ValueError('nonuniform exposures')
        t,y,e=np.loadtxt(starfile(k)[0],usecols=[0,6,7]).T
        t,y,e=normalize(*clean(t-54833.,y,e))
        ep,p,width,depth=elements(g,'P')
        training=[d for _,tc,d in segments(t,y,e,ep,p,width,KEP_LC) if tc<700 and coverage(d,KEP_LC/width)]
        profile=template(training,KEP_LC/width,output_exposure=exp[0]/(width*DAY))
        scale=depth/profile(np.array([0.]))[0]
        def f(s): return profile(s/(width*DAY))*scale
        # Unit derivative with respect to the time displacement, expressed per second.
        gradient=(f(dt+1.)-f(dt-1.))/2
        for a,b,shape,v in zip(rows,dt,f(dt),gradient):
            out.append(dict(kic=k,visit=a['visit'],dataset=a['dataset'],orbit=a['orbit_group'],
                    group=a['pointing_group'],duration_s=a['duration_s'],from_prediction_s=b,
                    assumed_deficit=shape,derivative_per_s=v))
    write(PROFILE,out)


def summarize():
    rows=read(PROFILE)
    out=[]
    for visit in ('01','02','03','05'):
        t=[r for r in rows if r['visit']==visit]
        dt=vec(t,'from_prediction_s')
        exposure=vec(t,'duration_s')
        ppm=104.*np.sqrt(120./exposure)
        g=vec(t,'derivative_per_s')
        shape=vec(t,'assumed_deficit')
        blocks=onehot(vec(t,'orbit'))
        group=vec(t,'group')
        basic=np.column_stack((np.ones(len(t)),dt/1.e4,shape))
        models={'global':basic,'pointings':np.column_stack((basic,group)),
           'orbits_pointings':np.column_stack((basic,group,blocks)),
           'orbit_slopes':np.column_stack((basic,group,blocks,blocks*dt[:,None]))}
        entry=dict(kic=t[0]['kic'],visit=visit,n=len(t),exposure_s=exposure[0],orbits=blocks.shape[1],
                   ppm=ppm[0],closest_s=float(np.min(abs(dt))),left=sum((g>1.e-7)),right=sum((g< -1.e-7)))
        for label,z in models.items():
            dg=residual(z,g)
            entry[label+'_s']=ppm[0]*1.e-6/np.linalg.norm(dg)
        out.append(entry)
    write(SIM/'go17505_sampling.csv',out)
    for r in out: print(r['kic'],r['n'],r['orbits'],float(r['global_s']),float(r['orbits_pointings_s']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--erfa',type=Path,help='rebuild sampling using an ERFA shared library')
    p.add_argument('--train',action='store_true',help='rebuild the profile at archive times from KEBC data')
    args=p.parse_args()
    if args.erfa: cadence(args.erfa)
    if args.train: train()
    summarize()
