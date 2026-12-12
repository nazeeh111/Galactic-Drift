"""Describe the old-to-new primary contrasts. Do not infer a detection.

These comparisons use a deliberately optimistic diagonal error model.
Unrestricted visit offsets and one free clock plus a dipole are exact
aliases. Poor astrometry and template dependence are not calibrated here.
"""
import numpy as np
from field import OUT,OBS,SIM,vec,Panel,xyz
from catalog import read,write
from projection import fit,basis
from scan_timing import ASSESS,PRIMARY,VALID,EVENTS,estimate
from scan_disk import RESULT

def audit():
    ref=read(OUT/'go17505_design_response.csv')
    obs=read(PRIMARY)
    tests=read(ASSESS)
    disks=read(RESULT)
    rows=[]
    for method in ('A','B'):
        for condition in ('global','direction','orbit','ramp','slopes'):
            tab=[r for r in tests if r['test']=='baseline' and r['method']==method and r['baseline']==condition]
            rows.append((method,condition,tab,'formal_s'))
    for mode in ('global','ramp','orbit'):
        rows.append(('uniform_disks',mode,[r for r in disks if r['model']==mode and r['rate']=='center'],'local_s'))
    x=vec(ref,'delta_gal_ms')/1000.
    correction=vec(ref,'delta_shk_ms')/1000.
    directions=xyz(vec(ref,'ra'),vec(ref,'dec'))
    ones=np.ones_like(x)
    output=[]
    for name,mode,times,err in rows:
        by={r['kic']:r for r in times}
        data=[by[r['kic']] for r in ref]
        sig=np.hypot(vec(data,err),vec(ref,'old_sigma_s'))
        y=vec(data,'delta_s')-correction
        for model,z in [('absolute',np.zeros((4,0))),('offset',ones[:,None]),
                        ('offset_dipole',np.column_stack((ones,directions))),('visits',np.eye(4))]:
            if basis(z).shape[1]==4: # expected unidentifiable case
                try: fit(x,y,z,sig)
                except ValueError as exc:
                    if 'identifiable' not in str(exc): raise
                else: raise AssertionError('failed HST alias check')
                theta,se,chi2,dof='alias','inf','',0
            else:
                m=fit(x,y,z,sig)
                theta,se,chi2,dof=[m[k] for k in ('theta','se','chi2','dof')]
            output.append(dict(method=name,baseline=mode,assumption=model,
                 bad_profile_fits=sum(g['flag']!='ok' for g in data),scale=theta,formal_se=se,
                 chi2=chi2,dof=dof))
    write(OUT/'hst_contrasts.csv',output)
    for row in output:
        if row['baseline']=='orbit' and row['assumption']=='offset':
            print(row['method'],row['scale'],row['formal_se'],row['bad_profile_fits'])
    # An implementation check of translation on the observed visit shape.
    # It shares the data. It is separate from the masked survey challenge.
    controls=[]
    raw=read(EVENTS)
    for v in VALID:
        part=[r for r in raw if r['visit']==v]
        step=3.8
        expected=next(float(r['delta_gal_ms'])/1000. for r in ref if r['visit']==v)
        for m in 'AB':
            base=estimate(part,m)
            for case,amount in [('step',step),('unit',expected)]:
                val=estimate(part,m,shift=amount)
                diff=val['delta_s']-base['delta_s']
                controls.append(dict(visit=v,method=m,case=case,added_s=amount,recovered_s=diff,
                                   error_s=diff-amount,original_flag=base['flag'],new_flag=val['flag']))
    write(SIM/'hst_translation.csv',controls)

if __name__=='__main__': audit()
