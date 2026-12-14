"""Audit the publication sequence from commit trees in a complete Git clone.

This checks ancestry, file changes and public seed commitments. A Git tree
cannot prove when an analyst accessed an archive or learned an assignment.
"""
from collections import defaultdict
import csv
from pathlib import Path
from hashlib import sha256
from subprocess import CalledProcessError, check_output
from disclosures import BLINDS, check_disclosures
import argparse

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/nazeeh111/Galactic-Drift/commit/'
INDEX=ROOT/'HISTORY.md'
OBS=[
    ('Survey and seasons','PROTOCOL.md','data/observations/times.csv'),
    ('Matched sample','data/design/pairs.csv','data/observations/matched.csv'),
    ('Conditional prediction','data/design/projected_predictions.csv','results/holdout.json'),
    ('Published timing comparison','data/design/forecast.json','data/observations/welsh_comparison.csv'),
    ('Four HST visit forecasts','data/followup/SCAN_PLAN.md','data/observations/hst_photometry.csv'),
    ('HST reduction after visit 02 development','data/followup/REDUCTION.md','data/observations/hst_differences.csv'),
    ('TESS images of HST targets','data/followup/ffi_forecast.csv','data/observations/ffi_times.csv'),
    ('DR3 pair selection','data/validation/DR3_TEST.md','data/validation/kepler_times.csv'),
    ('DR3 TESS prediction','data/validation/forecast.json','data/validation/tess_times.csv'),
    ('DR3 noise models','data/validation/noise_forecast.csv','data/validation/tess_times.csv'),
    ('Additional windows','data/validation/additional_predictions.csv','data/exploratory/additional_times.csv')]


def git(*args):
    return check_output(['git',*args],cwd=ROOT).decode()


def check_tree(commit, names):
    """Match the files being read to one recorded tree, without Git filters."""
    paths = sorted(names)
    entries = git('ls-tree', '-r', commit, '--', *paths)
    blobs = {}
    for line in entries.splitlines():
        kind, name = line.split('\t', 1)
        mode, obj, oid = kind.split()
        if obj != 'blob' or mode != '100644':
            raise ValueError('expected an ordinary file: '+name)
        blobs[name] = oid
    for name in paths:
        path = ROOT/name
        if name not in blobs or not path.is_file() or path.resolve() != path:
            raise ValueError('missing or redirected publication: '+name)
    hashes = git('hash-object', '--no-filters', '--', *paths).splitlines()
    for name, actual in zip(paths, hashes, strict=True):
        if actual != blobs[name]:
            raise ValueError('working file differs from the published bytes: '+name)


def audit():
    if git('rev-parse','--is-shallow-repository').strip()!='false':
        raise ValueError('use a full clone for the history audit')
    head = git('rev-parse', 'HEAD').strip()
    files = {path for _, p, q in OBS for path in (p, q)}
    files.update(path for challenge in BLINDS for path in challenge.paths())
    check_tree(head, files)
    check_disclosures(ROOT)
    changes=defaultdict(list)
    commits=[]
    for line in git('log','--reverse','--first-parent','--name-only','--format=@@%H',head).splitlines():
        if line.startswith('@@'):
            commits.append(line[2:])
        elif line:changes[line].append(len(commits)-1)
    def fixed(name):
        if len(changes[name])!=1:raise ValueError((name,'expected one immutable publication',changes[name]))
        return changes[name][0]
    def link(j):
        s=commits[j]
        return '[`'+s[:8]+'`]('+URL+s+')'
    def item(path):
        return '[`'+path.split('/')[-1]+'`]('+path+')'
    lines=['# Forecasts, estimates and disclosures','',
       'A full clone can check this table with `python src/history.py`. Links follow first-parent ancestry. The check matches every listed file to the Git tree, checks one publication per file and verifies the random commitments from the released bytes. Each scored table must appear with the release and preserve every masked row and value. Git records the order of the saved artifacts. It cannot certify private access times or provide independent custody of a key.','',
       '## Observations','',
       '| Test | Before the comparison | First result |','| --- | --- | --- |']
    lock=fixed('PROTOCOL.md')
    if not commits[lock].startswith('aedc9aff684d03c13299483390783175f28e011f'):raise ValueError('protocol')
    for name in list(changes):
        if name.startswith('data/design/') and max(changes[name])>lock:
            raise ValueError(('changed design',name))
    for label,p,q in OBS:
        i,j=fixed(p),fixed(q)
        if i>=j:raise ValueError((p,q))
        lines.append(f'| {label} | {link(i)} {item(p)} | {link(j)} {item(q)} |')
    lines+=['','## Masked additions','',
       '| Test | Commitment | Estimates | Key release | Scored rows |','| --- | --- | --- | --- | --- |']
    keys=set()
    for challenge in BLINDS:
        p,q,r,s=challenge.paths()
        i,j,k,score=map(fixed,(p,q,r,s))
        if not i<j<k==score:raise ValueError((p,q,r,s))
        actual=sha256((ROOT/r).read_bytes()).hexdigest()
        if actual!=(ROOT/p).read_text().strip():raise ValueError(('hash mismatch',p))
        keys.add(actual)
        lines.append(f'| {challenge.label} | {link(i)} {item(p)} | {link(j)} {item(q)} | '
                     f'{link(k)} {item(r)} | {len(challenge.identities())} · {item(s)} |')
    if len(keys)!=len(BLINDS)-1:raise ValueError('unexpected key reuse')
    lines+=['','The first two rows use one commitment. The moment diagnostic on the first physical cases was developed after their assignment was known. Only the alternate shape experiment had a new mask for that estimator. All original seasons used in the analysis remain spent. These are paired transfer tests on shared observations.','',
       'The [DR3 pair](data/validation/DR3_TEST.md) supplied no matched TESS contrast under the prescribed cuts. Recentring followed that result. The [additional blocks](data/validation/ADDITIONAL.md) are unpaired and now spent. U1 and U2 interpolate between measured intervals. Only U3 is chronologically later than the training dates.','']
    return '\n'.join(lines)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    try:
        text=audit()
        if args.write:INDEX.write_text(text)
        if INDEX.read_text()!=text:raise ValueError('history index differs from Git ancestry')
    except (ValueError, OSError, CalledProcessError, csv.Error) as exc:
        ap.error(f'{exc}. Retry in a clean, full clone before regenerating any files.')
    rows = sum(len(challenge.identities()) for challenge in BLINDS)
    print('Verified',len(OBS),'observation sequences and',len(BLINDS),
          'masked estimate sequences covering', rows, 'scored rows')
