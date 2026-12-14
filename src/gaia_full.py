"""ESA DR3 covariance verification on both matched samples and HST targets."""
import argparse
from urllib.parse import urlencode
from itertools import combinations
import numpy as np
from catalog import ROOT,WORK,read,write
from field import OUT,OBS,IDS,GAIA,CATALOG,Q0,Panel,PAIRS
from physical import MAS_RAD,Galactic,shk
from design import distance
from dr3_design import TARGETS
from astrometric_check import COLUMNS,FLOOR,REFERENCE

FOLDER=ROOT/'data/verification'
AST=FOLDER/'gaia_five.csv'
ORB=FOLDER/'gaia_sb1.csv'
AUDIT=OUT/'gaia_quality.csv'
DIFF=OUT/'pair_astrometry.csv'
PARS=('ra','dec','parallax','pmra','pmdec')
CORR=tuple(a+'_'+b+'_corr' for a,b in combinations(PARS,2))
FIELDS=('source_id','ref_epoch')+PARS+tuple(k+'_error' for k in PARS)+CORR+('ruwe','astrometric_params_solved','non_single_star')
SB=('source_id','nss_solution_type','period','period_error','eccentricity','eccentricity_error')
FOLLOW={q['kic']:q for q in read(ROOT/'data/followup/go17505_gaia.csv')}
KNOWN={k:GAIA[k] for k in [*IDS,*TARGETS]}|FOLLOW


def urls():
    ids=','.join(sorted(r['source_id'] for r in KNOWN.values()))
    for fields,clause in ((FIELDS,'gaia_source WHERE source_id IN ('+ids+') ORDER BY source_id'),
                       (SB,'nss_two_body_orbit WHERE source_id='+KNOWN['4737302']['source_id'])):
        q='SELECT '+','.join(fields)+' FROM gaiadr3.'+clause
        yield 'https://gea.esac.esa.int/tap-server/tap/sync?'+urlencode(dict(
                   REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q))


def matrix(q):
    R=np.eye(5)
    for i,j in combinations(range(5),2):
        R[i,j]=R[j,i]=float(q[PARS[i]+'_'+PARS[j]+'_corr'])
    sd=np.array([float(q[x+'_error']) for x in PARS])
    if min(sd)<=0 or min(np.linalg.eigvalsh(R))<=0:raise ValueError('invalid correlation matrix')
    return R*np.outer(sd,sd)


def verify(qs,orbits):
    index={q['source_id']:k for k,q in KNOWN.items()}
    if len(qs)!=len(index) or {q['source_id'] for q in qs}!=set(index):
        raise ValueError('missing, extra or repeated source')
    previous={q['kic']:q for q in read(REFERENCE)}
    for q in qs:
        if tuple(q)!=FIELDS or float(q['ref_epoch'])!=2016.:raise ValueError('Gaia schema')
        k=index[q['source_id']]
        known=KNOWN[k]
        for name in PARS+('parallax_error','pmra_error','pmdec_error','ruwe'):
            if name in known:
                np.testing.assert_allclose(float(q[name]),float(known[name]),rtol=2.e-7,atol=1.e-9)
        if k in previous:
            for c in COLUMNS:np.testing.assert_allclose(float(previous[k][c]),float(q[c]),atol=1.e-8)
        matrix(q)
    if len(orbits)!=1 or tuple(orbits[0])!=SB or orbits[0]['source_id']!=KNOWN['4737302']['source_id']:
        raise ValueError('SB1 ID or schema')
    if orbits[0]['nss_solution_type']!='SB1':raise ValueError('unexpected solution')
    return {index[q['source_id']]:q for q in qs}


def ingest(first,second):
    data=read(first);orb=read(second)
    verify(data,orb)
    for path,rows in ((AST,data),(ORB,orb)):
        if path.exists() and read(path)!=rows:raise ValueError('new archive result differs')
        if not path.exists():write(path,rows)


def run():
    orb=read(ORB);rows=verify(read(AST),orb)
    p=Panel(read(OBS/'matched.csv'))
    h=p.solve()['h']
    report=[];store={};total=0.
    for k,r in rows.items():
        v=matrix(r)
        v[2,2]+=FLOOR**2
        # Propagate the tangent-plane coordinates from the Gaia reference
        # epoch to J2000 and 2036.0, omitting perspective acceleration.
        def halfaxis(dt):
            A=np.array([[1.,0.,0.,dt,0.],[0.,1.,0.,0.,dt]])
            return np.sqrt(np.linalg.eigvalsh(A@v@A.T).max())
        l,b=[float((FOLLOW if k in FOLLOW else CATALOG)[k][c]) for c in ('l','b')]
        px,e,u,w=[float(r[key]) for key in ('parallax','parallax_error','pmra','pmdec')]
        d=distance(px,e)[0][2]
        force=lambda d:sum(Galactic(l,b,d))
        eps=1.e-5;dg=(force(d+eps)-force(d-eps))/(2.*eps)
        motion=shk(u,w,d)
        # Coefficients in A0 per native Gaia parameter. Sky direction
        # remains fixed in the field, consistent with the locked projection.
        J=np.array([[0.,0.,-d*d*dg,0.,0.],
                    [0.,0.,-d*motion,2.*u*shk(1.,0.,d),2.*w*shk(0.,1.,d)]])
        cov=J@v@J.T
        store[k]=(np.array([force(d),motion]),cov)
        if k in IDS:
            W=h[p.id==k]@p.tau[p.id==k]
            total+=W**2*cov.sum()
        residual=''
        if k=='4737302':
            op,os=[float(orb[0][z]) for z in ('period','period_error')]
            residual=(op-float(CATALOG[k]['period']))/np.hypot(os,float(CATALOG[k]['period_err']))
        report.append(dict(kic=k,source_id=r['source_id'],astrometric_params_solved=r['astrometric_params_solved'],
                 nss=r['non_single_star'],ruwe=r['ruwe'],position_j2000_mas=halfaxis(-16.),
                 position_2036_mas=halfaxis(20.),one_au_2036_us=499.005*MAS_RAD*halfaxis(20.)*1.e6,
                 field_sd_A0=np.sqrt(cov[0,0]),motion_sd_A0=np.sqrt(cov[1,1]),cross_A0sq=cov[0,1],
                 sum_sd_A0=np.sqrt(cov.sum()),sb1_period_pull=residual))
    out=[]
    for near,far in [(r['near'],r['far']) for r in PAIRS]+[TARGETS]:
        a,v=store[near];b,w=store[far];x,y=(b-a)*Q0*1000.
        V=(v+w)*(Q0*1000.)**2
        out.append(dict(near=near,far=far,gal_ms=x,shk_ms=y,gal_sd_ms=np.sqrt(V[0,0]),
                        shk_sd_ms=np.sqrt(V[1,1]),cov_ms2=V[0,1],sum_sd_ms=np.sqrt(V.sum())))
    linear=next(r for r in read(OUT/'astrometry_covariance.csv') if r['correlation']=='gaia')
    np.testing.assert_allclose(np.sqrt(total),float(linear['linear']),rtol=2.e-6)
    write(AUDIT,report);write(DIFF,out)
    print('Astrometric response sigma',np.sqrt(total),'SB1 period pull',
          next(r['sb1_period_pull'] for r in report if r['sb1_period_pull']!=''))
    print('Maximum 1 au timing sigma for original 14 in 2036, microseconds',
         max(r['one_au_2036_us'] for r in report if r['kic'] in IDS))
    print('Additional pair',out[-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urls',action='store_true')
    parser.add_argument('--ingest',nargs=2)
    args=parser.parse_args()
    if args.urls:print(*urls(),sep='\n')
    else:
        if args.ingest:ingest(*args.ingest)
        run()
