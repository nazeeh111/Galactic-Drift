"""Read-only publication checks. These tests need no fits or Git history."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from disclosures import BLINDS, check_disclosure, check_disclosures


ROOT = Path(__file__).resolve().parents[1]


class Disclosures(unittest.TestCase):
    def test_actual_publications(self):
        self.assertEqual([len(item.identities()) for item in BLINDS], [32, 10, 16, 12, 10, 12, 21, 20])
        self.assertEqual(check_disclosures(ROOT), 133)

    def probe(self, mutate, pattern):
        challenge = BLINDS[-1]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = [challenge.estimates, challenge.scores]
            rows = [(ROOT/'simulations'/name).read_text().splitlines() for name in files]
            mutate(*rows)
            for name, lines in zip(files, rows, strict=True):
                (folder/name).write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(ValueError, pattern):
                check_disclosure(folder, challenge)

    def test_partial_pairs_cannot_pass_together(self):
        self.probe(lambda a, b: (a.pop(), b.pop()), 'expected 20')
        self.probe(lambda a, b: b.pop(), 'expected 20')

    def test_duplicate_pair_with_unchanged_count(self):
        def duplicate(a, b):
            a[-1], b[-1] = a[1], b[1]
        self.probe(duplicate, 'repeated or unexpected row')

    def test_changed_estimate_and_conflicting_disclosure(self):
        def change(old, new):
            def apply(a, b):
                b[1] = b[1].replace(old, new, 1)
            return apply
        self.probe(change(',7229,', ',7228,'), 'changed prediction column events')
        self.probe(change(',clock,', ',field,'), 'conflicting disclosure')
        self.probe(change(',clock,0,', ',clock,1,'), 'conflicting disclosure')

    def test_bad_header_and_missing_field(self):
        self.probe(lambda a, b: b.__setitem__(0, b[0]+',tag'), 'repeated column')
        self.probe(lambda a, b: a.__setitem__(1, a[1].rsplit(',', 1)[0]), 'missing or extra cells')
