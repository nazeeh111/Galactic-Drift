"""Rebuild the revised pair from four verified products in an isolated directory.

The full training fit also uses previously released measurements on twelve
controls. No raw files are downloaded or edited. Compare every regenerated
file with the committed one and never rewrite a lock in the source tree.
"""
from pathlib import Path
from tempfile import mkdtemp
import hashlib
import shutil
import subprocess
import sys
from catalog import ROOT,WORK
from dr3_validation import ensure_inputs


def run():
    ensure_inputs()
    d=Path(mkdtemp(dir=WORK,prefix='pair-check-'))
    print('Retaining rebuild in work/'+d.name,flush=True)
    rebuild(d)


def rebuild(d):
    (d/'work').mkdir()
    (d/'work/photometry').symlink_to(WORK/'photometry',target_is_directory=True)
    shutil.copytree(ROOT/'src',d/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # Copy controls, catalogs and earlier design. Exclude all files that
    # must be regenerated so that missing output cannot silently pass.
    for stem in ('data/design','data/observations','data/exploratory'):
        shutil.copytree(ROOT/stem,d/stem,ignore=shutil.ignore_patterns('pair_re*.csv','additional_*.csv'))
    for name in ('results/dr3_rematch.csv','data/validation/products.csv','data/validation/pair_geometry.csv'):
        (d/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(ROOT/name,d/name)
    for task in ('dr3_validation prepare','pair_noise freeze','dr3_validation reveal',
                 'pair_noise score','pair_follow recover','pair_follow prepare','pair_follow reveal',
                 'pair_diagnostics','pair_orbit_fit'):
        program,*args=task.split()
        subprocess.run([sys.executable,str(d/'src'/(program+'.py')),*args],check=True,cwd=d)
    files=[f for f in (ROOT/'data/validation').iterdir() if f.suffix in ('.csv','.npy','.json')
           and f.name not in ('products.csv','pair_geometry.csv','pair_nominal.csv')]
    files+=[ROOT/'data/exploratory'/f for f in (
        'pair_recentered.csv','pair_rejections.csv','additional_times.csv','additional_losses.csv')]
    files+=[ROOT/'results'/f for f in (
        'new_pair_holdout.csv','pair_noise.csv','pair_recentered.csv','additional_prediction.csv',
        'pair_orbit.csv','pair_support.csv','additional_by_window.csv','orbit_sensitivity.csv')]
    def digest(f):return hashlib.sha256(f.read_bytes()).digest()
    diff=[str(f.relative_to(ROOT)) for f in files if digest(f)!=digest(d/f.relative_to(ROOT))]
    if diff:raise ValueError(('reduction differs from archived bytes',diff))
    print('Verified',len(files),'regenerated files from the four DR3 pair products')


if __name__=='__main__':run()
