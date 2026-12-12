"""Test a common curvature across TESS and HST with a shared old ephemeris.

A difference of two noisy estimates is correlated through the Kepler-only
line used to predict both dates. Compare a direct stacked GLS likelihood with
the propagated variance of a held-out HST innovation. Use the individual
visit covariance approximation and keep instrumental variants separate.
"""
import numpy as np
from catalog import read,write
from field import OUT,vec,fit
from ffi_timing import RESULT,TIMES,FORECAST,STARS,cov,key

OUTPUT=OUT/'intermission.csv'


def cross_cov(old,rows,visit_cycle):
    # All TESS measurements, including method B, refer to Kepler method A.
    # The Hubble contrast is primary. Only primary dates share this line.
    part=[r for r in old if r['kind']=='P']
    n=vec(part,'cycle')
    z=np.column_stack((np.ones(len(part)),n-visit_cycle))
    cov0=np.linalg.inv((z.T/vec(part,'sa_s')**2)@z)
    pred=np.array([[1.,int(r['cycle'])-visit_cycle] if r['kind']=='P' else [0.,0.] for r in rows])
    return pred@cov0[:,0],float(cov0[0,0])


def innovation(x,y,c,z,cth,chh,measured):
    r=fit(x,y,z,c)
    v0=r['se']**2
    ht=r['h']
    shared=float(ht@cth)
    naive=chh+v0-2.*shared
    # The difference of the published point estimates is a valid contrast,
    # but the optimal prediction also conditions on old errors inferred
    # through the TESS residuals. Compute the universal kriging weights.
    L=np.linalg.cholesky(c)
    A=np.column_stack((x,z))
    W=np.linalg.solve(L,A)
    u=np.linalg.solve(L,cth)
    orth=u-W@np.linalg.lstsq(W,u,rcond=1.e-11)[0]
    weights=ht+np.linalg.solve(L.T,orth)
    predicted=weights@y
    variance=chh+weights@c@weights-2.*weights@cth
    np.testing.assert_allclose(weights@A,np.r_[1.,np.zeros(z.shape[1])],atol=1.e-7,rtol=0.)
    if not 0.<variance<=naive*(1.+1.e-8):raise ValueError('inconsistent variance')
    miss=measured-predicted
    # Check with a wholly different calculation of the change in chi-square.
    joint=np.block([[c,cth[:,None]],[cth[None,:],np.array([[chh]])]])
    design=np.vstack((z,np.zeros((1,z.shape[1]))))
    f=fit(np.r_[x,1.],np.r_[y,measured],design,joint)
    chi_increment=f['chi2']-r['chi2']
    np.testing.assert_allclose(chi_increment,miss**2/variance,rtol=1.e-6,atol=1.e-6)
    return dict(tess_s=r['theta'],tess_formal_s=r['se'],tess_chi2=r['chi2'],tess_dof=r['dof'],
             hst_s=measured,hst_total_s=np.sqrt(chh),shared_covariance_s2=shared,
             hst_minus_tess_s=measured-r['theta'],formal_difference_s=np.sqrt(naive),
             predicted_s=predicted,innovation_s=miss,innovation_formal_s=np.sqrt(variance),
             conditional_score=miss/np.sqrt(variance),stacked_s=f['theta'],
             stacked_formal_s=f['se'],chi2_increment=chi_increment)


def run():
    events=read(RESULT)
    pred={key(r):r for r in read(FORECAST)}
    old=read(TIMES)
    output=[]
    hst=read(OUT/'hst_midpoints.csv')
    apertures=read(OUT/'hst_aperture_checks.csv')
    anchors=read(OUT/'go17505_ephemerides.csv')
    scale=read(OUT/'go17505_design_response.csv')
    for k in sorted(STARS):
        r0=float(next(q['response_s_per_A0'] for q in scale if q['kic']==k))
        original=[r for r in old if r['kic']==k]
        a=next(r for r in anchors if r['kic']==k and r['kind']=='P' and r['method']=='a')
        optical=next(r for r in hst if r['kic']==k and r['method']=='A' and r['baseline']=='orbit')
        models=[('optical',float(optical['delta_s']),float(optical['formal_s'])),
                ('orbit_deletion',float(optical['delta_s']),float(optical['delete_orbit_s']))]
        for u in apertures:
            if u['kic']==k and u['rate'] in ('center','new'):
                models.append(('disk_'+u['rate'],float(u['disk_ramp_s']),float(u['disk_local_s'])))
        for stream in ('PS','P'):
            for method in 'ab':
                unit=[r for r in events if r['kic']==k and r[method+'_flag']=='ok'
                      and r['kind'] in stream]
                if len(unit)<3:continue
                x=np.array([float(pred[key(q)]['response_s_per_A0'])/r0 for q in unit])
                y=vec(unit,method+'_s')
                c=cov(unit,original,method)
                ch,q=cross_cov(original,unit,int(a['visit_cycle']))
                np.testing.assert_allclose(np.sqrt(q),float(a['formal_s']),rtol=1.e-7)
                d=vec(unit,'kepler_bjd_tdb')
                u=np.ones(len(x))
                for mode,z in [('absolute',np.zeros((len(x),0))),('offset',u[:,None]),
                               ('offset_rate',np.column_stack((u,(d-d.mean())/365.25)))]:
                    if len(x)<=z.shape[1]+1:continue
                    for model,obs,noise in models:
                        stats=innovation(x,y,c,z,ch,q+noise**2,obs)
                        output.append(dict(kic=k,stream=stream,method=method,tess_clock=mode,
                                      hst_model=model,n=len(unit),**stats))
                        if method=='a' and mode=='absolute' and stream=='PS':
                            print(k,model,round(stats['hst_minus_tess_s'],2),
                                  round(stats['formal_difference_s'],2),round(stats['conditional_score'],3))
    write(OUTPUT,output)


if __name__=='__main__':run()
