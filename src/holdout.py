"""Condition the later TESS test on the frozen early fit without seeing late flux.

B maps early observations into nuisance coefficients. Null columns of the
early design represent unrestricted late calibration. We retain this null
space explicitly. The observed mask may lose rows from the forecast.
"""
import json
import argparse
import numpy as np
from scipy.stats import chi2
from catalog import WORK,write,read
from field import Panel, DESIGN, OBS, OUT, fit


def factor(z,s):
    """Map early y to coefficients, their noise root and unrestricted directions."""
    w=z/s[:,None]
    scales=np.linalg.norm(w,axis=0)
    scales[scales==0]=1.
    u,d,vh=np.linalg.svd(w/scales,full_matrices=True)
    r=int(np.sum(d>d[0]*1.e-11))
    root=(vh[:r].T/d[:r]) / scales[:,None]
    b=(root@u[:,:r].T)/s
    null=vh[r:].T/scales[:,None]
    return b,root,null


def test_stat(p,z,beta,root,null,slice_late):
    # At fixed scale, late forecast from early data has mean mu0 + scale*delta.
    zl=z[slice_late]
    mu0=zl@beta[:,0]
    delta=p.x[slice_late]-zl@beta[:,1]
    # Use the root, not Z cov Z^T. Tiny angular fields make the latter
    # susceptible to cancellation between nearly collinear dipole modes.
    transfer=zl@root
    v=np.diag(p.sigma[slice_late]**2)+transfer@transfer.T
    # Remove global gauges with zero action even in the late data before
    # normalizing nuisance columns. Only the image of this map matters.
    u,d,_=np.linalg.svd(zl@null,full_matrices=False)
    zn=u[:,d>max(1.,d.max(initial=0.))*1.e-10]
    e=p.y[slice_late]-mu0
    r=fit(delta,e,zn,v)
    return r,mu0,delta,v


def make_forecast(early,late):
    panel=Panel(early+late)
    z=panel.z()
    split=len(early)
    b,root,n=factor(z[:split],panel.sigma[:split])
    beta=b@np.column_stack([panel.y[:split],panel.x[:split]])
    result,mu0,delta,v=test_stat(panel,z,beta,root,n,slice(split,None))
    return panel,z,beta,root,n,result,mu0,delta,v


def training():
    early=read(WORK/'train/matched.csv')
    out=[]
    for row in read(DESIGN/'forecast_windows.csv'):
        if row['window'][0]=='T' and float(row['bkjd'])>=4167.: out.append(row)
    if len(out)<10: raise ValueError('no later baseline')
    write(DESIGN/'early.csv',early)
    write(DESIGN/'late_design.csv',out)
    p,z,beta,root,n,r,mu,delta,v=make_forecast(early,out)
    # Save the sufficient fit and its full covariance. No y_late in this step.
    for label,val in [('parameters',beta),('noise_root',root),('nullspace',n)]:
        np.save(DESIGN/('early_'+label+'.npy'),val,allow_pickle=False)
    # Coefficients in an arbitrary early gauge can grow very large on extrapolation.
    # Supply a second, interpretable set in the Euclidean contrast space. It is
    # invariant to the choice of early gauge and annihilates late clock errors.
    U,S,_=np.linalg.svd(z[len(early):]@n,full_matrices=False)
    u=U[:,S>max(1.,S.max(initial=0.))*1.e-10]
    projector=np.eye(len(out))-u@u.T
    m0=projector@mu
    d0=projector@delta
    err=np.sqrt(np.maximum(0,np.diag(projector@v@projector.T)))
    write(DESIGN/'projected_predictions.csv',[dict(kic=a['kic'],kind=a['kind'],window=a['window'],
         bkjd=a['bkjd'],null_contrast_s=b,change_at_unit_s=c,
         forecast_noise_s=d) for a,b,c,d in zip(out,m0,d0,err)])
    info_early=Panel(early).solve()['se']**-2
    info_full=p.solve()['se']**-2
    np.testing.assert_allclose(info_early+r['se']**-2,info_full,rtol=2.e-5)
    write(DESIGN/'predictions.csv',[dict(kic=a['kic'],kind=a['kind'],window=a['window'],
         bkjd=a['bkjd'],predicted_null_corrected_s=b,change_at_unit_s=c,
         conditional_noise_s=d) for a,b,c,d in zip(out,mu,delta,np.sqrt(v.diagonal()))])
    print('Expected incremental conditional sigma, dof',r['se'],r['dof'])


def check():
    early=read(DESIGN/'early.csv')
    expected=read(DESIGN/'late_design.csv')
    observed=read(OBS/'matched.csv')
    late=[r for r in observed if r['split']=='test']
    def label(r): return (r['kic'],r['window'],r['kind'])
    assert not set(map(label,late))-set(map(label,expected))
    # Retain the forecast's column order even if some blocks are lost.
    master=Panel(early+expected+late)
    z=master.z()
    sl=slice(len(early)+len(expected),None)
    beta,root,n=[np.load(DESIGN/('early_'+v+'.npy'),allow_pickle=False) for v in
                ('parameters','noise_root','nullspace')]
    r,mu,delta,v=test_stat(master,z,beta,root,n,sl)
    r0=Panel(early).solve()
    joint=Panel(early+late).solve()
    info=r['se']**-2+r0['se']**-2
    np.testing.assert_allclose(info,joint['se']**-2,rtol=2.e-5)
    np.testing.assert_allclose((r['theta']*r['se']**-2+r0['theta']*r0['se']**-2)/info,
                               joint['theta'],rtol=1.e-5,atol=2.e-4)
    null_chi=r['chi2']+(r['theta']/r['se'])**2
    pval=float(chi2.sf(null_chi,r['dof']+1))
    result=dict(expected=len(expected),used=len(late),profiled_nuisance_rank=r['rank'],
        tested_rank=r['dof']+1,delta_info=r['se']**-2,scale=r['theta'],white_se=r['se'],
        whitened_null_chi2=null_chi,nominal_p=pval,model_misfit=bool(pval<.01),
        early_scale=r0['theta'],early_white_se=r0['se'])
    write(OUT/'innovation.csv',[dict(kic=a['kic'],kind=a['kind'],window=a['window'],
        bkjd=a['bkjd'],predicted_null_corrected_s=b,change_at_unit_s=c,
        observed_corrected_s=y,uncalibrated_residual_s=y-b) for a,b,c,y in zip(late,mu,delta,master.y[sl])])
    (OUT/'holdout.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=['freeze','score'])
    if ap.parse_args().step=='freeze': training()
    else: check()
