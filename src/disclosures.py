"""Check continuity of the eight released masked and scored tables. No Git or fits."""
import csv
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Challenge:
    label: str
    commitment: str
    estimates: str
    release: str
    scores: str
    tags: tuple
    methods: tuple = ('a', 'b')
    modes: tuple = (None,)
    supports: tuple = (None,)

    def paths(self):
        names = self.commitment, self.estimates, self.release, self.scores
        return tuple(name if '/' in name else 'simulations/'+name for name in names)

    def identities(self):
        return set(product(self.tags, self.methods, self.modes, self.supports))


def tags(prefix, count):
    return tuple(prefix+str(j) for j in range(1, count+1))


BLINDS = (
    Challenge('Projected timing', 'data/design/blind.sha256', 'masked_estimates.csv',
              'disclosed-seed.txt', 'recovery.csv', tags('case0', 8), methods=(None,),
              modes=('ephemeris', 'paired', 'sky', 'trend')),
    Challenge('Interpolated flux', 'data/design/blind.sha256', 'flux_masked.csv',
              'disclosed-seed.txt', 'flux_recovery.csv', tags('f', 5)),
    Challenge('Two-star timestamp shift', 'timewarp.sha256', 'timewarp_masked.csv',
              'timewarp-seed.txt', 'timewarp.csv', tags('w', 4), modes=('fixed', 'local')),
    Challenge('Survey clock', 'survey.sha256', 'survey_masked_estimates.csv',
              'survey-seed.txt', 'survey_recovery.csv', tags('u', 6)),
    Challenge('Recentered clock', 'local_clock.sha256', 'local_clock_estimates.csv',
              'local-clock-seed.txt', 'local_clock_recovery.csv', tags('m', 5)),
    Challenge('Physical profile', 'forward.sha256', 'forward_estimates.csv',
              'forward-seed.txt', 'forward_recovery.csv', tags('v', 6)),
    Challenge('Alternate shape and affine shifts', 'shape.sha256', 'shape_estimates.csv',
              'shape-seed.txt', 'shape_recovery.csv', tags('p', 7), methods=('a', 'b', 'c')),
    Challenge('Revised DR3 sample', 'rematch.sha256', 'rematch_estimates.csv',
              'rematch-seed.txt', 'rematch_scores.csv', tags('d', 5),
              supports=('prescribed', 'recentered')),
)


def table(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames
        if not fields or not all(fields) or len(set(fields)) != len(fields):
            raise ValueError(f'{path.name}: missing or repeated column')
        rows = list(reader)
    if any(None in row or not all(row.values()) for row in rows):
        raise ValueError(f'{path.name}: missing or extra cells')
    return fields, rows


def check_disclosure(folder, experiment):
    fields, before = table(folder/experiment.estimates)
    scored, after = table(folder/experiment.scores)
    expected = experiment.identities()
    if len(before) != len(expected) or len(after) != len(expected):
        raise ValueError(f'{experiment.label}: expected {len(expected)} estimates and scores, '
                         f'found {len(before)} and {len(after)}')
    truth = {'truth', 'galactic_truth', 'galactic_scale_injected'} & set(scored)
    if (scored[:len(fields)] != fields or 'case' not in scored[len(fields):]
            or len(truth) != 1 or truth.intersection(fields)):
        raise ValueError(f'{experiment.scores}: expected the original columns, case and truth')
    truth_column = truth.pop()
    assignments = {}
    for line, (masked, revealed) in enumerate(zip(before, after, strict=True), 2):
        location = f'{experiment.scores} line {line}'
        for name in fields:
            if masked[name] != revealed[name]:
                raise ValueError(f'{location}: changed prediction column {name}')
        key = tuple(masked.get(k) for k in ('tag', 'method', 'mode', 'support'))
        if key not in expected:
            raise ValueError(f'{location}: repeated or unexpected row {key}')
        expected.remove(key)
        assignment = revealed['case'], revealed[truth_column]
        if assignments.setdefault(masked['tag'], assignment) != assignment:
            raise ValueError(f'{location}: conflicting disclosure for {masked["tag"]}')
    if len({case for case, _ in assignments.values()}) != len(experiment.tags):
        raise ValueError(f'{experiment.scores}: multiple tags for one disclosed case')
    return len(before)


def check_disclosures(root):
    return sum(check_disclosure(root/'simulations', experiment) for experiment in BLINDS)
