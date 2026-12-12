"""Optional PDF preflight for a local build or the archived delivery.

Run with pypdf installed. Visual page inspection remains a separate step.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import logging
from pypdf import PdfReader
from bundle import PAPER

def verify(path):
    pdf=PdfReader(path)
    fonts={}
    seen=set()
    urls=set()
    def resources(r):
        for item in r['/Font'].get_object().values() if r.get('/Font') else []:
            f=item.get_object()
            for v in ([i.get_object() for i in f.get('/DescendantFonts',[])] or [f]):
                name=str(v.get('/BaseFont','')).split('+')[-1]
                desc=v['/FontDescriptor'].get_object() if v.get('/FontDescriptor') else {}
                embedded=any(k in desc for k in ('/FontFile','/FontFile2','/FontFile3'))
                if not embedded:raise ValueError(('unembedded font',name))
                fonts[name]=str(v.get('/Subtype',''))
        for a in r['/XObject'].get_object().values() if r.get('/XObject') else []:
            if a.idnum in seen:continue
            seen.add(a.idnum)
            x=a.get_object()
            if x.get('/Resources'):resources(x['/Resources'].get_object())
    if pdf.is_encrypted:raise ValueError('encrypted')
    for i,page in enumerate(pdf.pages):
        resources(page['/Resources'].get_object())
        txt=page.extract_text().strip()
        if '??' in txt or len(txt)<250:raise ValueError(('inspect page',i+1))
        for ref in page.get('/Annots',[]):
            a=ref.get_object()
            action=a.get('/A',{})
            url=action.get('/URI')
            if url:
                if not url.startswith('https://'):raise ValueError('non-HTTPS link')
                urls.add(url)
    print(path.name,len(pdf.pages),'pages,',len(fonts),'embedded faces,',len(urls),'external links')
    print(sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('path',type=Path,nargs='?',default=PAPER)
    verify(a.parse_args().path)
