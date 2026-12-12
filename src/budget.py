"""Uncertainty ledger in field-amplitude units. Only white components add."""
import json
from collections import defaultdict
import numpy as np
from catalog import read,write
from field import OBS,DESIGN,SIM,OUT,Panel,vec

def budget():
    p=Panel(read(OBS/'matched.csv'))
    f=p.solve()
    h=f['h']
    diag=json.loads((OUT/'summary.json').read_text())
    fits={r['model']:float(r['scale']) for r in read(OUT/'fits.csv')}
    clock={r['injection']:float(r['delta_scale']) for r in read(SIM/'clock_cases.csv')}
    checks={r['scenario']:float(r['scale']) for r in read(OUT/'robustness.csv')}
    forecast=json.loads((DESIGN/'forecast.json').read_text())
    by=defaultdict(list)
    key=lambda r:(r['kic'],r['kind'],r['window'])
    for row in read(OBS/'times.csv'):
        by[key(row)].append(float(row['sa_s']))
    v_event=np.array([np.sum(np.square(by[key(r)]))/len(by[key(r)])**2 for r in p.rows])
    excess=np.maximum(0,p.sigma**2-1-v_event)
    v={'propagated_event':v_event,'within_window_excess':excess,'one_second_floor':np.ones_like(excess)}
    components={k:np.sqrt(h**2@x) for k,x in v.items()}
    np.testing.assert_allclose(sum(a*a for a in components.values()),f['se']**2)
    rows=[]
    def add(group,source,value,definition):
        rows.append(dict(group=group,source=source,model_units=value,meaning=definition))
    for name,val in components.items():
        add('conditional_independent',name,val,'standard deviation through the fixed weights')
    add('formal','combined',f['se'],'quadrature sum of conditional_independent only')
    add('forecast','pre_reveal',forecast['projected_sigma_scale'],'different calendar and noise assumptions')
    add('diagnostic','scaled',diag['residual_scaled_se'],'formal times sqrt(reduced chi square)')
    add('diagnostic','pair_jackknife',diag['jackknife_sd'],'seven deletions rescaled by sqrt(6)')
    for name in ('response_sd','shk_scale_sd','joint_scale_at_unit_sd'):
        add('astrometry',name,diag[name],'conditional Monte Carlo standard deviation')
    for name in ('B','no_shk','DR2','offset_plus','offset_minus','primary','secondary','matched_sky','omit_pair_2'):
        add('shift_from_baseline',name,fits[name]-f['theta'],'signed change of fitted scale')
    for name in ('wider_3335816','exclude_pairs_1_2_5','all_accepted_bins'):
        add('shift_from_baseline',name,checks[name]-f['theta'],'exploratory change of accepted sample')
    for name,d in clock.items():
        add('clock_test',name,d,'response to specified synthetic timing error')
    for row in read(SIM/'variance_audit.csv'):
        add('stress_q95',row['model'],float(row['absolute_q95']),'95th percentile absolute error under assumed null')
    add('unbounded','intrinsic','inf','unrestricted source quadratics give zero information')
    add('unbounded','individual_sightline_clock','inf','one free correction per source and time gives zero information')
    write(OUT/'uncertainty_budget.csv',rows)
    print('Formal contributions',components, 'total',f['se'])
    return rows

if __name__=='__main__': budget()
