"""Package only manuscript sources, then typeset the exact archived bytes.

Uses pdflatex by default when present, with Tectonic as an alternative.
The build runs in a fresh project-local directory. No shell escape or
external generators are needed by the manuscript.
"""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'output'
NAME='galactic-drift'
TEX=('main.tex','clock.tex','outcomes.tex','astrometry.tex','validation.tex','covariance.tex','pairtests.tex','conclusion.tex','survey.tex','forward.tex','moment.tex','shape_results.tex','consistency.tex','forecast_audit.tex','plots.tex','sampling.tex','physical_limits.tex','calendar.tex','ffi.tex','scan_analysis.tex','scan_results.tex','references.tex')
ART=('geometry.pdf','hst_sensitivity.pdf','timing_checks.pdf','schedule.pdf','scans.pdf','ffi.pdf','pair.pdf')
ARCHIVE=DEST/(NAME+'-source.tar.gz')
PAPER=DEST/'pdf'/(NAME+'.pdf')


def package():
    DEST.mkdir(exist_ok=True)
    with ARCHIVE.open('wb') as f:
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w',format=tarfile.USTAR_FORMAT) as pack:
                for name in TEX+ART:
                    original=ROOT/'paper'/name
                    entry=tarfile.TarInfo(name)
                    entry.size=original.stat().st_size
                    entry.mode=0o644
                    with original.open('rb') as stream: pack.addfile(entry,stream)
    return ARCHIVE


def commands(engine='auto',offline=False,resources=None):
    """An explicit local resource bundle also disables automatic relay discovery."""
    if resources is not None:
        if engine=='pdflatex':raise ValueError('the optional resource bundle is for Tectonic')
        engine='tectonic'
        resources=Path(resources).resolve(strict=True)
        offline=True
    if engine=='auto':
        engine='pdflatex' if shutil.which('pdflatex') else 'tectonic'
    if engine=='pdflatex':
        return [['pdflatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape','main.tex']]*3
    args=['tectonic','-X','compile','--keep-logs']
    if resources is not None:args+=['--bundle',str(resources)]
    if offline:args+=['--only-cached']
    return [args+['main.tex']]


def build(engine='auto',offline=False,resources=None):
    # Make the source archive first. Do not rely on previously generated .aux files.
    package()
    (ROOT/'work').mkdir(exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix='paper-build-',dir=ROOT/'work'))
    with tarfile.open(ARCHIVE,'r:gz') as t:
        if t.getnames()!=list(TEX+ART): raise ValueError('source manifest')
        for record in t:
            if not record.isfile(): raise ValueError('unexpected member')
            data=t.extractfile(record).read()
            if data!=(ROOT/'paper'/record.name).read_bytes(): raise ValueError('source mismatch')
            (directory/record.name).write_bytes(data)
    calls=commands(engine,offline,resources)
    print('Building from',ARCHIVE.name,'in',directory.name,flush=True)
    # Use the first public manuscript revision's timestamp by default.
    # PDF object identifiers and creation times otherwise depend on wall time.
    env=dict(os.environ,TZ='UTC',FORCE_SOURCE_DATE='1')
    env.setdefault('SOURCE_DATE_EPOCH','1797107096')
    for cmd in calls:
        subprocess.run(cmd,cwd=directory,check=True,env=env)
    log=(directory/'main.log').read_text(errors='replace')
    trouble=[line for line in log.splitlines() if any(phrase in line for phrase in
        ['Overfull','undefined','Missing character','multiply defined','LaTeX Error','Rerun to get'])]
    if trouble: raise ValueError('\n'.join(trouble))
    PAPER.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(directory/'main.pdf',PAPER)
    print('SHA-256')
    for f in (ARCHIVE,PAPER): print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(ROOT))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',choices=('pdflatex','tectonic','auto'),default='auto')
    parser.add_argument('--offline',action='store_true',help='use only the local Tectonic cache')
    parser.add_argument('--resource-bundle',type=Path,
                        help='local Tectonic resource directory or bundle, implies --only-cached')
    parser.add_argument('--pack-only',action='store_true')
    args=parser.parse_args()
    if args.pack_only: print(package())
    else: build(args.engine,args.offline,args.resource_bundle)
