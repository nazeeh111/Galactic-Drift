"""Science delivery tests that need no TeX installation or plotting stack."""
import re
import tarfile
import unittest
from bundle import ROOT,TEX,ART,ARCHIVE,PAPER,commands


class Release(unittest.TestCase):
    def test_standalone(self):
        with tarfile.open(ARCHIVE,'r:gz') as ar:
            self.assertEqual(ar.getnames(),list(TEX+ART))
            for member in ar:
                self.assertTrue(member.isfile())
                b=ar.extractfile(member).read()
                self.assertEqual(b,(ROOT/'paper'/member.name).read_bytes())
                self.assertNotIn(b'file:///',b)
                if member.name.endswith('.pdf'):self.assertTrue(b.startswith(b'%PDF-'))
        self.assertTrue(PAPER.read_bytes().startswith(b'%PDF-'))
        self.assertIn(b'%%EOF',PAPER.read_bytes()[-100:])

    def test_local_resource_selection(self):
        # Test argument construction only. Real compilation uses the local TeX distribution.
        cmd,=commands(resources=ROOT)
        self.assertEqual(cmd[0],'tectonic')
        self.assertIn('--only-cached',cmd)
        self.assertEqual(cmd[cmd.index('--bundle')+1],str(ROOT))
        self.assertEqual(cmd[-1],'main.tex')
        self.assertNotIn('--bundle',commands('tectonic',True)[0])
        self.assertEqual(len(commands('pdflatex')),3)
        with self.assertRaises(ValueError):commands('pdflatex',resources=ROOT)
        with self.assertRaises(FileNotFoundError):commands(resources=ROOT/'nonexistent-test-bundle.ttb')

    def test_reference_closure(self):
        body='\n'.join((ROOT/'paper'/file).read_text() for file in TEX)
        commands=lambda name:re.findall(r'\\'+name+r'\{([^}]+)\}',body)
        self.assertEqual(set(commands('input')),{f[:-4] for f in TEX if f!='main.tex'})
        self.assertEqual(set(commands('fig')),{f[:-4] for f in ART})
        cited={a for group in commands('cite') for a in group.split(',')}
        self.assertEqual(set(commands('bibitem')),cited)
        self.assertEqual(len(cited),len(commands('bibitem')))
        self.assertTrue(set(commands('ref')+commands('eqref'))<=set(commands('label')))
        self.assertEqual(len(set(commands('label'))),len(commands('label')))
        self.assertIn(r'\begin{abstract}',body)
        self.assertNotIn(r'\write18',body)
        self.assertNotIn(r'\bibliography{',body)
