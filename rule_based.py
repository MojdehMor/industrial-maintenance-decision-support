"""Public, generalized implementation of intervention extraction and evaluation.

Implements the architecture and evaluation protocol described in Sections 3.2
and 4.3 and Appendix A. The 17 primary and 15 secondary rule groups below
contain representative, non-proprietary patterns, NOT the confidential study
lexicon. Exact study results require the original private rules, label mapping
and reference data. No industrial data or case-level results are bundled.

Python 3.10+, standard library only. See README_rule_based.md for the input
schema. This module is independent of the predictive ML classifiers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PRIMARY = (
    'robot replacement', 'component replacement', 'calibration/adjustment',
    'software/configuration', 'mechanical check', 'repair/maintenance service',
)
SECONDARY = (
    'component replacement support', 'calibration/measurement',
    'PLC communication setup', 'safety setup', 'software configuration',
    'reprogramming', 'functional testing', 'validation',
)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    pattern: str


# Representative generic expressions corresponding to the groups in Appendix A.
# These are not a disclosure of the exact industrial matching vocabulary.
PRIMARY_RULES = (
    Rule('P01', PRIMARY[0], r'\b(?:replace|replaced|exchange)\s+(?:the\s+)?(?:entire|complete|whole)\s+robot\b'),
    Rule('P02', PRIMARY[0], r'\b(?:complete\s+)?robot\s+(?:replacement|exchange)\b'),
    Rule('P03', PRIMARY[1], r'\b(?:replace|replaced|exchange)\s+(?:the\s+)?(?:a\s+)?(?:component|part|subsystem)\b'),
    Rule('P04', PRIMARY[1], r'\b(?:component|part|subsystem)\s+(?:replacement|exchange|substitution)\b'),
    Rule('P05', PRIMARY[1], r'\b(?:replacement|exchange)\s+of\s+(?:the\s+)?(?:component|part|subsystem)\b'),
    Rule('P06', PRIMARY[2], r'\b(?:calibrat(?:e|ed|ion|ing)|recalibrat(?:e|ed|ion|ing)|align(?:ment|ed|ing)?|adjust(?:ment|ed|ing)?|mastering)\b'),
    Rule('P07', PRIMARY[3], r'\b(?:software|firmware|controller)\s+(?:update|configuration|reset|restoration)\b|\bparameter\s+(?:update|configuration)\b'),
    Rule('P08', PRIMARY[4], r'\b(?:mechanical|visual)\s+(?:check|inspection|assessment)\b'),
    Rule('P09', PRIMARY[4], r'\b(?:inspect|inspected|check|checked|assess)\s+(?:the\s+)?(?:mechanical\s+)?(?:component|assembly|mechanism)\b'),
    Rule('P10', PRIMARY[5], r'\b(?:repair|repaired|restore|restored|refurbish)\s+(?:the\s+)?(?:existing\s+)?(?:component|equipment|assembly)\b'),
    Rule('P11', PRIMARY[5], r'\b(?:repair(?:s|ed|ing)?|maintenance\s+service|mechanical\s+maintenance|refurbish(?:ment|ed|ing)?|servicing)\b'),
    Rule('P12', PRIMARY[5], r'\b(?:lubricat(?:e|ed|ing|ion)|clean(?:ed|ing)?|greasing)\b'),
    Rule('P13', PRIMARY[1], r'\b(?:replace|replaced|replacement\s+of)\s+(?:the\s+)?spare\s+parts?\b'),
    Rule('P14', PRIMARY[1], r'\bsubstitution\s+of\s+(?:the\s+)?(?:component|part|subsystem)\b'),
    Rule('P15', PRIMARY[1], r'\b(?:component|part|subsystem)\s+(?:was\s+)?replaced\s+(?:by|with)\b'),
    Rule('P16', PRIMARY[4], r'\b(?:mechanism|mechanical\s+assembly)\s+(?:review|inspection|assessment|check)\b'),
    Rule('P17', PRIMARY[5], r'\b(?:component|equipment|assembly)\s+(?:cleaning|lubrication|servicing|refurbishment)\b'),
)
SECONDARY_RULES = (
    Rule('S01', SECONDARY[0], r'\b(?:install(?:ation|ed|ing)?|fit(?:ting|ted)?)\s+(?:of\s+)?(?:the\s+)?(?:replacement\s+)?(?:component|part)\b'),
    Rule('S02', SECONDARY[1], r'\b(?:calibrat(?:e|ed|ion|ing)|recalibration|measurement|mastering|align(?:ment|ed|ing)?|adjust(?:ment|ed|ing)?)\b'),
    Rule('S03', SECONDARY[2], r'\b(?:PLC\s+communication|fieldbus)\s+(?:setup|configuration|restoration)\b'),
    Rule('S04', SECONDARY[3], r'\b(?:safety\s+(?:setup|configuration)|interlock\s+configuration|protective\s+function\s+setup)\b'),
    Rule('S05', SECONDARY[4], r'\b(?:software|controller|parameter)\s+(?:configuration|settings\s+update)\b'),
    Rule('S06', SECONDARY[5], r'\b(?:reprogram(?:ming|med)?|program\s+(?:modification|update|restoration))\b'),
    Rule('S07', SECONDARY[6], r'\b(?:functional\s+test(?:ing)?|operational\s+test|test\s+run|trial\s+run)\b'),
    Rule('S08', SECONDARY[7], r'\b(?:final\s+validation|acceptance\s+verification|validation\s+of\s+the\s+intervention)\b'),
    Rule('S09', SECONDARY[0], r'\b(?:removal|fitting)\s+of\s+(?:the\s+)?(?:existing\s+|replacement\s+)?(?:component|part)\b'),
    Rule('S10', SECONDARY[2], r'\b(?:establishment|restoration)\s+of\s+(?:PLC\s+)?communication\b'),
    Rule('S11', SECONDARY[4], r'\b(?:restore|restoration\s+of)\s+(?:the\s+)?(?:software|controller)\s+settings\b'),
    Rule('S12', SECONDARY[5], r'\b(?:modify|rewrite|modification\s+of)\s+(?:the\s+)?(?:robot\s+)?(?:program|motion\s+sequence)\b'),
    Rule('S13', SECONDARY[6], r'\b(?:functional\s+check|operational\s+trial|test\s+cycle)\b'),
    Rule('S14', SECONDARY[7], r'\b(?:verification\s+of\s+(?:safety|acceptance|system)\s+requirements|system\s+acceptance|compliance\s+verification)\b'),
    Rule('S15', SECONDARY[3], r'\b(?:activation|configuration)\s+of\s+(?:the\s+)?safety\s+(?:mode|function)\b'),
)


def normalize(value):
    if value is None:
        return ''
    text = unicodedata.normalize('NFKC', str(value)).casefold().strip()
    return re.sub(r'\s+', ' ', text).replace('–', '-').replace('—', '-')


CONTEXT = re.compile(r'\b(?:if|depending on|may|might|could|consider|proposed|alternative|option|should|would|not|without|avoid|instead of|unless)\b', re.I)
NEGATED_ACTION = re.compile(r"\b(?:do\s+not|don.t|avoid|not\s+to|without)\s+(?:\w+\s+){0,3}(?:replace|exchange|swap|calibrat\w*|adjust\w*|repair\w*|inspect\w*|check|configure|restore|service)\b", re.I)


class RuleEngine:
    """Frozen extraction procedure; optional rule configuration is external."""

    def __init__(self, primary=PRIMARY_RULES, secondary=SECONDARY_RULES):
        self.primary = tuple(primary)
        self.secondary = tuple(secondary)
        for rules, categories, prefix, count in (
            (self.primary, PRIMARY, 'P', 17),
            (self.secondary, SECONDARY, 'S', 15),
        ):
            if len(rules) != count or {r.rule_id for r in rules} != {f'{prefix}{i:02d}' for i in range(1, count + 1)}:
                raise ValueError('Unexpected rule IDs or count')
            if any(r.category not in categories or not r.pattern for r in rules):
                raise ValueError('Invalid rule category or empty pattern')
        self._primary = [(r, re.compile(r.pattern, re.I)) for r in self.primary]
        self._secondary = [(r, re.compile(r.pattern, re.I)) for r in self.secondary]

    @staticmethod
    def _matches(text, compiled):
        text = normalize(text)
        matches = [(r.category, r.rule_id) for r, p in compiled if p.search(text)]
        return {c for c, _ in matches}, sorted({i for _, i in matches})

    def predict(self, action, details):
        """Only Action and Details enter the extractor; no reference labels."""
        a, a_ids = self._matches(action, self._primary)
        b, b_ids = self._matches(details, self._primary)
        flags = []
        if len(a) == 1:
            label, status = next(iter(a)), 'single_action_match'
        elif len(a) > 1:
            label, status = None, 'ambiguous_action'
        elif len(b) == 1:
            label, status = next(iter(b)), 'single_details_fallback'
        elif len(b) > 1:
            label, status = None, 'ambiguous_details_fallback'
        else:
            label, status = None, 'no_primary_match'
        if a and b and not b.issubset(a):
            flags.append('ACTION_DETAILS_DIVERGE')
        if NEGATED_ACTION.search(normalize(action)):
            label, status = None, 'negated_action_review'
            flags.append('NEGATED_ACTION_NOT_POSITIVE_INTERVENTION')
        elif CONTEXT.search(normalize(action)):
            flags.append('ACTION_MODAL_REVIEW')
        # Multiple distinct supporting categories are retained.
        secondary, s_ids = self._matches(details, self._secondary)
        # As in the study implementation, these are review flags, not filters.
        if secondary and CONTEXT.search(normalize(details)):
            flags.append('SECONDARY_CONDITIONAL_OR_NEGATED_REVIEW')
        if label == 'calibration/adjustment' and 'calibration/measurement' in secondary:
            flags.append('POSSIBLE_DUPLICATED_PRIMARY_AS_SECONDARY')
        if '?' in str(action) or re.search(r'\b(?:or|whether)\b', normalize(action)):
            flags.append('QUESTION_OR_ALTERNATIVES_REVIEW')
        return {'primary': label, 'secondary': secondary, 'status': status,
                'primary_rule_ids': sorted(set(a_ids + b_ids)),
                'secondary_rule_ids': s_ids, 'flags': flags}

    def digest(self):
        data = [(r.rule_id, r.category, r.pattern) for r in self.primary + self.secondary]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def _reference(raw, categories, multi=False):
    """Canonical labels only. Blanks are missing; NONE is explicit absence."""
    text = normalize(raw)
    if not text:
        return None, 'missing'
    if text in {'unresolved', 'unclear', 'unknown'}:
        return None, 'unresolved'
    if multi and text == 'none':
        return set(), 'none_explicit'
    lookup = {normalize(c): c for c in categories}
    values = [normalize(x) for x in str(raw).split('|')] if multi else [text]
    if any(x not in lookup for x in values):
        return None, 'unmapped'
    labels = {lookup[x] for x in values}
    return (labels if multi else next(iter(labels))), 'mapped'


def _ratio(a, b):
    return a / b if b else None


def _metrics(items, categories, multi=False):
    """Primary abstentions are false negatives; no invented abstention class."""
    pairs = [(r, p) if multi else ({r}, {p} if p is not None else set()) for r, p in items]
    rows = []
    for c in categories:
        tp = sum(c in r and c in p for r, p in pairs)
        fp = sum(c not in r and c in p for r, p in pairs)
        fn = sum(c in r and c not in p for r, p in pairs)
        rows.append(dict(category=c, support=tp+fn, tp=tp, fp=fp, fn=fn,
                         precision=_ratio(tp, tp+fp), recall=_ratio(tp, tp+fn),
                         f1=_ratio(2*tp, 2*tp+fp+fn)))
    active = [r['f1'] for r in rows if r['f1'] is not None]
    tp, fp, fn = (sum(r[key] for r in rows) for key in ('tp', 'fp', 'fn'))
    n = len(items)
    correct = sum(r == p for r, p in items)
    result = dict(reference_n=n, correct_n=correct,
                  macro_f1=_ratio(sum(active), len(active)),
                  micro_f1=_ratio(2*tp, 2*tp+fp+fn),
                  macro_included_categories_n=len(active), per_intervention=rows)
    if multi:
        result.update(exact_set_accuracy=_ratio(correct, n),
                      positive_reference_n=sum(bool(r) for r, _ in items),
                      empty_reference_n=sum(not r for r, _ in items))
    else:
        covered = sum(p is not None for _, p in items)
        result.update(accuracy=_ratio(correct, n), coverage=_ratio(covered, n),
                      abstention_n=n-covered, incorrect_covered_n=covered-correct)
    return result


def inter_annotator_agreement(pairs):
    """Observed agreement and Cohen's kappa on paired, pre-adjudication labels.

    Intended for categorical single labels, including original secondary tags.
    This is not a multilabel set agreement measure.
    """
    pairs = [(normalize(a), normalize(b)) for a, b in pairs if normalize(a) and normalize(b)]
    n = len(pairs)
    if not n:
        return dict(paired_n=0, observed_agreement=None, cohens_kappa=None)
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    agreed = sum(x == y for x, y in pairs)
    po = agreed / n
    pe = sum(a[c]*b[c] for c in a.keys() | b.keys()) / (n*n)
    return dict(paired_n=n, agreement_n=agreed, observed_agreement=po,
                cohens_kappa=_ratio(po-pe, 1-pe))


def evaluate(records, engine=None):
    """Evaluate a fixed reference cohort, retaining all rows and duplicates.

    Required mapping keys: action, details, gold_primary, gold_secondary.
    Optional keys: ann1_primary, ann2_primary, ann1_secondary, ann2_secondary.
    Return aggregate results only; reference labels do not enter predict().
    """
    default = engine is None
    engine = engine or RuleEngine()
    primary, secondary, pp, sp = [], [], [], []
    ps, ss = Counter(), Counter()
    n = 0
    for row in records:
        required = {'action', 'details', 'gold_primary', 'gold_secondary'}
        if not required.issubset(row):
            raise ValueError(f'Missing required columns: {sorted(required - row.keys())}')
        n += 1
        pred = engine.predict(row['action'], row['details'])
        p, state_p = _reference(row['gold_primary'], PRIMARY)
        s, state_s = _reference(row['gold_secondary'], SECONDARY, multi=True)
        ps[state_p] += 1
        ss[state_s] += 1
        if p is not None:
            primary.append((p, pred['primary']))
        if s is not None:
            secondary.append((s, pred['secondary']))
        pp.append((row.get('ann1_primary'), row.get('ann2_primary')))
        sp.append((row.get('ann1_secondary'), row.get('ann2_secondary')))
    pm, sm = _metrics(primary, PRIMARY), _metrics(secondary, SECONDARY, multi=True)
    return dict(cohort_n=n, duplicate_rows_removed=0,
                rule_configuration='public_generalized' if default else 'caller_supplied_unverified',
                rules_sha256=engine.digest(),
                rule_counts={'primary': len(engine.primary), 'secondary': len(engine.secondary)},
                reference_status_counts={'primary': dict(ps), 'secondary': dict(ss)},
                primary=pm, secondary=sm,
                annotation_agreement={'primary': inter_annotator_agreement(pp),
                                      'secondary': inter_annotator_agreement(sp)},
                notes=['Macro-F1 averages categories with reference support or a predicted positive; categories absent from both are excluded.',
                       'Unresolved, missing and unmapped references are excluded from the corresponding evaluation and counted separately.',
                       'NONE is an explicit empty secondary reference set, not a missing value.',
                       'The evaluation does not establish held-out independence or expert confirmation.',
                       'Exact manuscript reproduction requires the confidential original configuration and reference dataset.'])


def load_rules(path):
    """Optional local-only JSON configuration with primary/secondary rule lists."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return RuleEngine([Rule(**r) for r in data['primary']], [Rule(**r) for r in data['secondary']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_csv', type=Path)
    parser.add_argument('--rules', type=Path, help='Optional external rule configuration (not included)')
    parser.add_argument('--out', type=Path, default=Path('evaluation_summary.json'))
    args = parser.parse_args()
    with args.reference_csv.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'action', 'details', 'gold_primary', 'gold_secondary'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Required CSV columns: ' + ', '.join(sorted(required)))
        result = evaluate(reader, load_rules(args.rules) if args.rules else None)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Aggregate evaluation written to {args.out}')


if __name__ == '__main__':
    main()
