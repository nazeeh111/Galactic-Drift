"""Compare TESS-only timing history with Hubble, sharing Kepler prediction errors."""
import numpy as np
from scipy.linalg import block_diag
from field import OUT,OBS,vec,xyz,onehot,fit
from catalog import read,write
from ffi_cut import PRODUCTS,DATA,GEOM
from ffi_timing import RESULT,AUX,cov,key,STARS,TIMES,FORECAST
from projection import residual,basis

VARIANTS=OUT/'ffi_stability.csv'
CONTRASTS=OUT/'ffi_field.csv'
CHECKS=OUT/'ffi_quality.csv'


def spatial(staridx,groups,sky=True):
    v=onehot(groups)
    if not sky:return v
    n=xyz([float(GEOM[k]['ra']) for k in staridx],[float(GEOM[k]['dec']) for k in staridx])
    return np.column_stack([v]+[v*col[:,None] for col in (n-n.mean(axis=0)).T])


def variation():
    original=read(RESULT)
    old=read(TIMES)
    extra=read(AUX)
    forecast={key(q):q for q in read(FORECAST)}
    r0={r['kic']:float(r['response_s_per_A0']) for r in read(OUT/'go17505_design_response.csv')}
    variants={'central3':original,
              'central1':[r for r in extra if r['aperture']=='center'],
              'central5':[r for r in extra if r['aperture']=='wide'],
              'ccd_clock':[r for r in extra if r['ccd_time']=='1'],
              'no_1800':[r for r in original if r['cadence_s']!='1800'],
              'central_location':[r for r in original if float(r['centroid_pixels'] or 99)<1.],
              'omit_2019_2021':[r for r in original if int(r['sector'])>=54]}
    output=[]
    for k in sorted(STARS):
        anchor=[r for r in old if r['kic']==k]
        for m in 'ab':
            for name,b in variants.items():
                t=[r for r in b if r['kic']==k and r[m+'_flag']=='ok']
                if len(t)<2:continue
                sig=cov(t,anchor,m)
                x=np.array([float(forecast[key(q)]['response_s_per_A0'])/r0[k] for q in t])
                y=vec(t,m+'_s')
                one=np.ones((len(y),1))
                for clock,z in [('absolute',0*one),('offset',one)]:
                    q=fit(x,y,z,sig)
                    output.append(dict(kic=k,method=m,clock=clock,sample=name,n=len(t),estimate_s=q['theta'],
                                formal_s=q['se'],chi2=q['chi2'],dof=q['dof']))
    write(VARIANTS,output)


def field():
    original=read(RESULT)
    old=read(TIMES)
    out=[]
    for m in 'ab':
        systems=sorted(STARS)
        use=[];blocks=[]
        for k in systems:
            t=[r for r in original if r['kic']==k and r[m+'_flag']=='ok']
            if not t:continue
            use.extend(t)
            blocks.append(cov(t,[q for q in old if q['kic']==k],m))
        c=block_diag(*blocks)
        y=vec(use,m+'_s')-vec(use,'shk_s')
        g=vec(use,'model_s')
        k=vec(use,'kic',str)
        sectors=vec(use,'sector',str)
        dates=vec(use,'kepler_bjd_tdb')
        a=np.ones_like(y)
        for sync in [0,1]:
            # In the synchronous thought experiment each source has one
            # curvature response per sector. Four directions at most then
            # allow an unconstrained offset and dipole to span every signal.
            x=g.copy()
            if sync:
                for star,sec in set(zip(k,sectors)):
                    j=(k==star)&(sectors==sec)
                    x[j]=np.mean(g[j])
            for model,z in [('absolute',a[:,None]*0),
                        ('offset_rate',np.column_stack((a,(dates-dates.mean())/365.25))),
                        ('sectors',spatial(k,sectors,False)),('sector_sky',spatial(k,sectors)),
                        ('intrinsic',onehot(k)*x[:,None])]:
                # One source-amplitude column per binary is exactly equivalent
                # to a free intrinsic quadratic because no model coefficient is zero.
                L=np.linalg.cholesky(c)
                wz=np.linalg.solve(L,z)
                wx=np.linalg.solve(L,x)
                r=residual(wz,wx)
                info=r@r
                alias=info<=1.e-20*(wx@wx)
                if (model=='intrinsic' or (sync and model=='sector_sky')) and not alias:
                    raise ValueError('unexpected fitted direction')
                sig='inf' if alias else 1./np.sqrt(info)
                row=dict(method=m,synchronous=sync,n=len(use),model=model,rank=basis(wz).shape[1],
                         scale='alias' if alias else '',formal_se=sig,chi2='',dof='',
                         remaining_fraction=0. if alias else info/(wx@wx))
                if not alias and not sync:
                    f=fit(x,y,z,c)
                    row.update(scale=f['theta'],chi2=f['chi2'],dof=f['dof'])
                out.append(row)
    write(CONTRASTS,out)


def quality():
    scans=read(PRODUCTS)
    samples=read(DATA)
    times=read(RESULT)
    summary=[]
    for k in sorted(STARS):
        r=[q for q in scans if q['kic']==k]
        rows=[q for q in times if q['kic']==k]
        cells=[q for q in samples if q['kic']==k]
        both=[q for q in rows if q['a_flag']==q['b_flag']=='ok']
        summary.append(dict(kic=k,returned_sectors=len(r),science_sectors=sum(q['status']=='usable' for q in r),
                cadence_count=int(sum(vec(r,'n_zero_and_finite'))),candidate_events=len(rows),
                accepted_A=sum(q['a_flag']=='ok' for q in rows),accepted_B=sum(q['b_flag']=='ok' for q in rows),
                accepted_both=len(both),max_earth_and_space_change_s=max(abs(vec(cells,'change_s'))),
                max_sat_s=max(abs(vec(cells,'satellite_s'))),median_center_pix=np.median(vec(both,'centroid_pixels')),
                max_center_pix=max(vec(both,'centroid_pixels')),
                median_pairwise_s=np.median(abs(vec(both,'a_s')-vec(both,'b_s')))))
    write(CHECKS,summary)


if __name__=='__main__':
    variation()
    field()
    quality()
    for x in read(CHECKS):print(x)
    for x in read(CONTRASTS):
        if x['method']=='a':print(x['synchronous'],x['model'],x['scale'],x['formal_se'])
