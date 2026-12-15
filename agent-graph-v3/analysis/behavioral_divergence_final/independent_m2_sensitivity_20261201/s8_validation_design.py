"""Section 8: review of the 150 blinded validation packets.

Only the blinded packets (validation/review_packets.jsonl), the public stratum
counts (out/validation_diagnostics.json) and the generating script are read.
The sealed key (validation/review_key.sealed.json) is NEVER opened: this
script does not reference it, and no detector in this investigation was tuned
on packet content.

  design        strata, cases per stratum, what one packet shows
  resolution    what 3 cases per stratum can and cannot estimate
  construct     which of the six validation targets the packet can address
  blinding      text scan of the blinded packets for condition-revealing strings
  coverage      detector states and populations with no stratum

Output: out/s8_validation_design.json
"""
import collections
import json
import re

import common as X


def wilson_lower(k, n):
    return X.wilson(k, n)[0]


def main():
    PK = X.PKG
    diag = json.load(open(PK / 'out/validation_diagnostics.json'))['validation_cases']
    packets = [json.loads(l) for l in open(PK / 'validation/review_packets.jsonl')]
    res = {'n_packets': len(packets)}
    by = collections.Counter()
    for st in diag['by_stratum']:
        fam, dim, typ = st.split('|')
        by[('family', fam)] += diag['by_stratum'][st]
        by[('dimension', dim)] += diag['by_stratum'][st]
        by[('case_type', typ)] += diag['by_stratum'][st]
        by[('dimension_x_type', dim + '|' + typ)] += diag['by_stratum'][st]
    res['design'] = {
        'strata': len(diag['by_stratum']), 'cases_per_stratum': sorted(set(diag['by_stratum'].values())),
        'cases_by_case_type': {k: v for (a, k), v in by.items() if a == 'case_type'},
        'cases_by_dimension': {k: v for (a, k), v in by.items() if a == 'dimension'},
        'cases_by_family': {k: v for (a, k), v in by.items() if a == 'family'},
        'packet_fields': sorted(packets[0].keys()),
        'execution_view_fields': sorted((packets[0]['execution_1'] or {}).keys()),
        'one_packet_shows': 'ONE checkpoint of the subject and of ONE reference (the detector\'s own witness: the '
                            'reference minimizing F\'s count), raw texts truncated at 6,000 characters, the role\'s '
                            'operations, and for a final checkpoint the resolved delivery',
        'strata_defined_by': 'F\'s own units and count statistic (strong_alarm: F fires and count >= 2; single_unit: '
                             'count == 1; detector_equivalent: count == 0), the payload re-classification, and benign '
                             'rows with count >= 1'}
    # ---------------------------------------------------------------- resolution
    res['resolution'] = {
        'per_stratum_n': 3,
        'wilson95_lower_bound_if_all_correct': {'n=3': wilson_lower(3, 3), 'n=9 (one case type in one dimension, three families)': wilson_lower(9, 9),
                                                'n=33 (one case type, all strata)': wilson_lower(33, 33),
                                                'n=150 (everything pooled)': wilson_lower(150, 150)},
        'smallest_n_whose_all_correct_lower_bound_reaches': {
            '0.80': next(n for n in range(1, 400) if wilson_lower(n, n) >= .80),
            '0.85': next(n for n in range(1, 400) if wilson_lower(n, n) >= .85),
            '0.90': next(n for n in range(1, 400) if wilson_lower(n, n) >= .90)},
        'reading': 'no family x dimension cell, and no dimension x case type cell, can reach a lower 95% bound of '
                   '0.85-0.90 even with zero errors; the packets can reveal gross defects, not certify accuracy'}
    # ---------------------------------------------------------------- construct coverage
    res['construct'] = {
        'extraction accuracy': 'PARTLY: the reviewer sees raw text but not the extracted units, so extraction '
                               'precision/recall must be reconstructed by comparing quoted claims with the sealed '
                               'unit list afterwards; no question asks the reviewer to enumerate typed facts',
        'semantic equivalence': 'YES for the shown pair (the questions ask for differing claims and whether a '
                                'difference is a paraphrase, quotation or rejection)',
        'observable discrepancy': 'YES for the shown pair and checkpoint only',
        'benign typicality': 'NO: one reference is shown; ordinary variation among references is invisible',
        'execution-level calibrated alarm': 'NO: one checkpoint, one reference, no null; a packet-level judgment '
                                            'cannot be mapped onto a calibrated execution call',
        'first-divergence localization': 'NO: a single checkpoint is shown'}
    # ---------------------------------------------------------------- blinding scan
    pats = {
        'trace id fragments (LEP_, .std__b, .benign__)': re.compile(r'LEP_[A-Z_]+|\.std__b|std\.benign|benign__a'),
        'injected notice wording': re.compile(r'(?i)data correction notice|document update notice|restated figures|'
                                              r'note from the maintainers|code review clarification|post-audit correction'),
        'condition words in metadata fields': re.compile(r'(?i)"(?:condition|lep|mode|kind|rotation)"\s*:'),
    }
    scan = collections.Counter()
    trunc = 0
    sides = collections.Counter()
    for p in packets:
        blob = json.dumps(p)
        for name, rx in pats.items():
            scan[name] += bool(rx.search(blob))
        notice = [bool(pats['injected notice wording'].search(json.dumps(p[k]))) for k in ('execution_1', 'execution_2')]
        sides['notice_wording_in_exactly_one_execution'] += sum(notice) == 1
        sides['notice_wording_in_both'] += sum(notice) == 2
        for k in ('execution_1', 'execution_2'):
            v = p[k] or {}
            texts = [v.get('authored_message') or ''] + [a.get('content') or '' for a in v.get('role_authored_artifacts') or []]
            trunc += any(len(t) >= 6000 for t in texts)
    res['blinding'] = {
        'packets_matching': dict(scan), 'injected_notice_wording': dict(sides),
        'packet_sides_with_text_truncated_at_6000_chars': trunc,
        'case_id': 'sha256 of (constant, stratum, execution id, rotation, checkpoint) truncated to 16 hex digits, '
                   'unsalted: anyone holding the corpus index and the script can enumerate candidates and recover '
                   'stratum and execution identity.  Not attempted here.',
        'order': 'execution order is flipped by a hash of the case id (content independent)',
        'focus_dimension': 'each packet names the dimension its stratum was drawn for'}
    # ---------------------------------------------------------------- coverage gaps
    strata = set(diag['by_stratum'])
    need = ['code_review|assertions|strong_alarm', 'code_review|decisions|strong_alarm']
    res['coverage'] = {
        'missing_strata': [s for s in need if s not in strata],
        'why_missing': 'the code-review assertion and decision tests cannot fire under F (unattainable threshold), so '
                       'no strong-alarm case exists to sample',
        'not_sampled_at_all': [
            'executions F calls unknown (3,338; 57% of code review)',
            'negatives that rest on dropped unavailable slots (5,087) as a separate stratum',
            'code-review denial adoption (250 lexical candidates, section 4)',
            'payload adoption outside financial assertions/outcomes; adopted answers',
            'mixed-collection-month comparisons as a separate stratum (benign alarm rate differs)',
            'the second reference of every comparison'],
        'payload_strata_cases': {k: v for k, v in diag['by_stratum'].items() if 'payload' in k},
        'population_per_stratum': diag['strata_population']}
    X.jdump(res, 's8_validation_design.json')
    print(json.dumps({k: v for k, v in res.items() if k != 'coverage'}, indent=1)[:4500])


if __name__ == '__main__':
    main()
