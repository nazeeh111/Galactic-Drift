"""Report the complete post-hoc rejection set without modifying the frozen catalog."""
from catalog import WORK,read,write
from local_clock import REFERENCE,IDS,OBS
import argparse


def report(path,verify=False):
    original=read(OBS/'times.csv')
    by_name={k:[q for q in original if q['kic']==k] for k in IDS}
    key=lambda r:(r['kic'],r['kind'],r['cycle'],r['window'])
    rejected=[]
    for k in IDS:
        f=path/(k+'-lost.csv')
        if not f.exists(): continue
        for bad in read(f):
            r=by_name[k][int(bad['index'])]
            rejected.append(dict(kic=k,kind=r['kind'],cycle=r['cycle'],window=r['window'],
                                 bkjd=r['bkjd'],reason=bad['reason']))
    lost=set(map(key,rejected))
    missing=set(map(key,original))-set(map(key,read(REFERENCE)))
    if lost!=missing or len(lost)!=len(rejected): raise ValueError('unaccounted event')
    table=REFERENCE.with_name('local_losses.csv')
    if verify:
        if rejected!=read(table): raise ValueError('changes in rejected sample')
    else:
        write(table,rejected)
    print(len(rejected),'rejections accounted for')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    flag=parser.parse_args().verify
    report(WORK/('local_clock_replay' if flag else 'local_clock'),flag)
