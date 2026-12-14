"""Secondary forecasts for the reserved TESS pair, independent of the nominal test.

Use only conditioning contrasts to fit variance components. A held-out
measurement can change the supported rows, never the training parameters.
"""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import numpy as np
from scipy.stats import chi2
from catalog import read,write
from correlated import train,covariances,project,conditional
from dr3_validation import HERE,EXPECTED,TESS,TARGETS,ValidationPanel,new_rows,stars,OUT
from field import vec
from projection import basis

MODELS=('quoted','rescaled','curvature','activity','combined')
CONFIG=HERE/'noise_forecast.csv'
SCORES=OUT/'pair_noise.csv'
KEY=('kic','kind','window')
PARAMS=('alpha','curvature_s','common_s','opposite_s')


def design(method,late):
    early=read(HERE/('conditioning_'+method+'.csv'))
    if any(q['kic'] in TARGETS and q['window'][0]!='K' for q in early):
        raise ValueError('test leakage')
    return ValidationPanel(early+late,stars(),method),len(early)


def fit_early(p,n):
    H,c=project(p,n)
    early=H[:c,:n]
    V=[early@K[:n,:n]@early.T for K in covariances(p)]
    y=early@p.y[:n]
    for model in MODELS:
        params,loss,gap=train(V,y,model)
        yield dict(model=model,**dict(zip(PARAMS,params)),train_rank=c,nll=loss,start_gap=gap)


def assess(p,n,method,settings,freeze=False):
    H,c=project(p,n)
    Y=H@np.column_stack([p.y,p.x])
    K=covariances(p)
    M=[H@a@H.T for a in K]
    rows=[];forecast=[]
    for rec in settings:
        model=rec['model']
        params=np.array([float(rec[a]) for a in PARAMS])
        V=sum(s*s*a for s,a in zip(params,M))
        a,b=conditional(V,c,Y)
        np.testing.assert_allclose(a['nll'],float(rec['nll']),rtol=5.e-6)
        val=dict(rank=b['count'],se_increment=b['info']**-.5,se_joint=(a['info']+b['info'])**-.5)
        if freeze:
            # E and L are early residuals and late prediction errors. Condition
            # L on E before lifting the predicted contrasts to the late rows.
            R=H[c:,n:]
            np.testing.assert_allclose(R@R.T,np.eye(len(R)),atol=1.e-8)
            B=H[c:]-np.linalg.solve(V[:c,:c],V[:c,c:]).T@H[:c]
            mean=-R.T@B[:,:n]@p.y[:n]
            change=R.T@B@p.x
            cond=V[c:,c:]-V[c:,:c]@np.linalg.solve(V[:c,:c],V[:c,c:])
            err=np.sqrt(np.maximum(0.,np.diag(R.T@cond@R)))
            if model=='quoted':
                ref=read(HERE/('predictions_'+method+'.csv'))
                for x,k in [(mean,'projected_mean_s'),(change,'field_change_s'),(err,'projected_prediction_error_s')]:
                    np.testing.assert_allclose(x,vec(ref,k),rtol=1.e-6,atol=1.e-7)
            for q,m,d,s in zip(p.rows[n:],mean,change,err,strict=True):
                forecast.append(dict(method=method,model=model,**{k:q[k] for k in KEY},
                                     mean_s=m,field_s=d,error_s=s))
            rows.append(dict(method=method,**rec,**val))
        else:
            # Independent check using the difference of two GLS minima.
            C=sum(s*s*k for s,k in zip(params,K))
            def residual_ss(j):
                w=np.linalg.solve(np.linalg.cholesky(C[:j,:j]),np.column_stack([p.z()[:j],p.y[:j]]))
                h=basis(w[:,:-1])
                return np.linalg.norm(w[:,-1]-h@(h.T@w[:,-1]))**2
            np.testing.assert_allclose(residual_ss(len(p.y))-residual_ss(n),b['chi'],rtol=1.e-5,atol=1.e-4)
            if model=='quoted':baseline=b['nll']
            test_p=chi2.sf(b['chi'],b['count'])
            rows.append(dict(method=method,model=model,**val,stat=b['chi'],upper_tail=test_p,
                lower_tail=chi2.cdf(b['chi'],b['count']),log_gain=baseline-b['nll'],
                scale=b['numerator']/b['info'],best_chi2=b['chi']-b['numerator']**2/b['info']))
    return rows,forecast


def run(freeze=False):
    if freeze and (TESS.exists() or CONFIG.exists()):raise ValueError('already fixed')
    expected=read(EXPECTED)
    rows=[];predictions=[]
    for method in 'ab':
        if freeze:
            p,n=design(method,expected)
            r,f=assess(p,n,method,list(fit_early(p,n)),True)
            predictions+=f
            rows+=r
        else:
            data=new_rows(read(TESS),method)
            if not data:
                print(method,'inconclusive: no matched rows; no covariance model can be scored')
                continue
            settings=[r for r in read(CONFIG) if r['method']==method]
            if [q['model'] for q in settings]!=list(MODELS):raise ValueError('missing forecast')
            for mode in ('observed','planned'):
                late=data
                if mode=='planned':
                    # Use the preassigned per-window uncertainties for the
                    # available rows, retaining actual times and membership.
                    col='s'+method+'_s'
                    key=lambda q:tuple(q[k] for k in KEY)
                    s={key(q):q[col] for q in expected}
                    late=[dict(q,**{col:s[key(q)]}) for q in data]
                p,n=design(method,late)
                r,f=assess(p,n,method,settings)
                rows.extend(dict(errors=mode,**q) for q in r)
    if freeze:
        write(HERE/'noise_predictions.csv',predictions)
        write(CONFIG,rows)
    elif rows:write(SCORES,rows)
    else:SCORES.write_text('errors,method,model,rank,se_increment,se_joint,stat,upper_tail,lower_tail,log_gain,scale,best_chi2\n')
    for row in rows:print(row)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','score'])
    run(parser.parse_args().mode=='freeze')
