"""Retrospective tests of early-trained temporal covariance models.

The data split is the original one. These models were chosen after its
disclosure. Early Gaussian restricted likelihood is evaluated at zero field.
The mean of the intrinsic acceleration population is set to zero. No tail
probability here calibrates the population or hyperparameter uncertainty.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.stats import chi2
from field import Panel,OBS,OUT,Q0,PAIRS
from catalog import read,write
from projection import basis,fit
from holdout import factor
from dr3_validation import contrasts

PATH=OUT/'temporal_covariance.csv'
OPTIONS={'quoted':(), 'rescaled':(0,), 'curvature':(0,1),
         'activity':(0,2,3),'combined':(0,1,2,3)}


def project(p,n):
    z=p.z()
    # Independent coordinates on early contrasts E and a complement D.
    # The same transformations are used for every covariance in the family.
    b,root,null=factor(z[:n],p.sigma[:n])
    h=basis(z[:n]/p.sigma[:n,None])
    v=np.linalg.qr(h,mode='complete')[0][:,h.shape[1]:].T/p.sigma[None,:n]
    early=np.pad(v,((0,0),(0,len(z)-n)))
    r=contrasts(z[n:],null)
    late=np.column_stack((-r@z[n:]@b,r))
    H=np.vstack((early,late))
    if len(H)+basis(z/p.sigma[:,None]).shape[1]!=len(z):raise ValueError('missing contrasts')
    np.testing.assert_allclose(H@z,0.,atol=3.e-7)
    return H,len(early)


def covariances(p):
    # Curvature amplitude in seconds of delay per decade squared. The two
    # stationary terms are evaluated at mean window dates, not individual fits.
    common=p.id[:,None]==p.id[None,:]
    sign=np.where(p.kind=='P',1.,-1.)
    yr=10.*np.abs(p.t[:,None]-p.t[None,:])
    q=p.extra/Q0
    scale=yr*np.sqrt(3.)/4.
    return [np.diag(p.sigma**2),q@q.T,common*(1.+scale)*np.exp(-scale),
            np.outer(sign,sign)*common*np.exp(-yr/.5)]


def likelihood(t,mat,y):
    # t are log standard deviations. d(log det C)/dt = tr(C^-1 dC/dt).
    v=np.exp(2.*t)
    cov=sum(a*b for a,b in zip(v,mat,strict=True))
    ch=cho_factor(cov,lower=True,check_finite=False)
    w=cho_solve(ch,y,check_finite=False)
    val=.5*(y@w)+np.log(np.diag(ch[0])).sum()
    trace=cho_solve(ch,np.eye(len(y)),check_finite=False)-np.outer(w,w)
    grad=v*np.array([np.sum(trace*m) for m in mat])
    return val,grad


def train(projected,y,model):
    # This function has access only to the early block of the projected data.
    s=np.zeros(4);s[0]=1.
    if model=='quoted':return s,likelihood(np.zeros(1),projected[:1],y)[0],0.
    idx=list(OPTIONS[model]);mat=[projected[i] for i in idx]
    if model=='rescaled':
        s[0]=max(1.,np.sqrt(y@y/len(y)))
        return s,likelihood(np.log(s[:1]),mat,y)[0],0.
    bounds=[(0.,np.log(100.))]+[(np.log(1.e-4),np.log(1.e4))]*(len(idx)-1)
    fits=[]
    for start in ([3.,50.,8.,5.],[1.1,1.,30.,15.],[6.,300.,1.,1.]):
        res=minimize(likelihood,np.log(np.array(start)[idx]),args=(mat,y),jac=True,
              bounds=bounds,method='L-BFGS-B',options={'ftol':1.e-12,'gtol':2.e-6,'maxiter':130})
        if res.success:fits.append(res)
    if not fits:raise ValueError('covariance optimization')
    best=min(fits,key=lambda q:q.fun)
    s[idx]=np.exp(best.x)
    return s,best.fun,max(q.fun-best.fun for q in fits)


def conditional(matrix,n,Y):
    """Whiten early and conditional late contrasts in one block factorization."""
    L=np.linalg.cholesky(matrix)
    w=np.linalg.solve(L,Y)
    def stats(sl):
        y,x=w[sl].T
        return dict(count=len(y),chi=y@y,info=x@x,numerator=x@y,
                    nll=.5*y@y+np.log(L.diagonal()[sl]).sum())
    return stats(slice(n)),stats(slice(n,None))


def assess(p,n,label,options=OPTIONS):
    H,c=project(p,n)
    K=covariances(p)
    R=[H@k@H.T for k in K]
    np.testing.assert_allclose(R[0][:c,:c],np.eye(c),atol=1.e-9)
    early=H[:c,:n]@p.y[:n]
    models={m:train([r[:c,:c] for r in R],early,m) for m in options}
    Y=H@np.column_stack((p.y,p.x))
    out=[]
    for m,(values,objective,gap) in models.items():
        a,b=conditional(sum(r*v**2 for r,v in zip(R,values)),c,Y)
        np.testing.assert_allclose(a['nll'],objective,rtol=2.e-6)
        if m=='quoted':baseline=b['nll']
        C=sum(k*v**2 for k,v in zip(K,values))
        # Independent GLS must agree with the Schur complement calculation.
        g=fit(p.x,p.y,p.z(),C)
        np.testing.assert_allclose(g['se']**-2,a['info']+b['info'],rtol=5.e-6)
        np.testing.assert_allclose(g['theta'],(a['numerator']+b['numerator'])/(a['info']+b['info']),
                                   atol=.01,rtol=5.e-6)
        np.testing.assert_allclose(a['chi']+b['chi'],g['chi2']+(g['theta']/g['se'])**2,
                                   atol=.002,rtol=5.e-6)
        out.append(dict(method=label,model=m,white_factor=values[0],curvature_s=values[1],
            common_s=values[2],opposite_s=values[3],early_nll=objective,early_start_gap=gap,
            early_rank=a['count'],early_chi2=a['chi'],late_rank=b['count'],late_chi2=b['chi'],
            nominal_late_p=chi2.sf(b['chi'],b['count']),log_gain_nats=baseline-b['nll'],
            late_estimate=b['numerator']/b['info'],late_se=b['info']**-.5,
            scale=g['theta'],se=g['se'],chi2=g['chi2'],dof=g['dof']))
        print(label,m,values,'late',b['chi'],b['count'],'fit',g['theta'],g['se'],flush=True)
    return out


def pair_checks():
    # Each time fit the variance amplitudes using the other pairs plus the
    # target pair's Kepler history. The TESS data for the pair are omitted
    # from the fit of the noise parameters as well as the mean parameters.
    from past_pairs import panels
    path=OUT/'temporal_pairs.csv'
    out=[]
    for label,table,method in panels():
        if label not in ('original_A','original_B','moment_C'):continue
        for pair in PAIRS:
            def test(r):
                return r['kic'] in (pair['near'],pair['far']) and r['window'][0]=='T'
            early=[q for q in table if not test(q)]
            late=[q for q in table if test(q)]
            if not late:continue
            p=Panel(early+late,method=method)
            for q in assess(p,len(early),label,('quoted','rescaled','activity')):
                out.append(dict(pair=pair['pair'],near=pair['near'],far=pair['far'],**q))
        print(label,len(out),flush=True)
    write(path,out)


def run():
    rows=read(OBS/'matched.csv')
    early=[q for q in rows if q['split']!='test']
    late=[q for q in rows if q['split']=='test']
    if len(early)!=486 or len(late)!=242:raise ValueError('data split')
    write(PATH,[r for m in 'ab' for r in assess(Panel(early+late,method=m),len(early),m)])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',action='store_true',help='repeat with a whole pair omitted at a time')
    if parser.parse_args().pairs:pair_checks()
    else:run()
