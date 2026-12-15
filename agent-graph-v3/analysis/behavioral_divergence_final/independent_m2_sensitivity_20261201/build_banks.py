"""Relation-count banks for every comparison row of the `early` frame
(targets x three reference pairs, benign pseudo-targets x templates).

  bank_orig.pkl    all unit families of the repaired pipeline
  bank_strong.pkl  content families only (fact, verdict, stance, answer)
  bank_weak.pkl    presentation / provenance / delivery families only
                   (src, factq, flag, submit_status, submit_author)

Written to the scratch cache; every statistic of sections 2, 5 and 6 derives
from these records.  Usage: build_banks.py [orig strong weak]
"""
import pickle
import sys
import time

import common as X


def main():
    which = sys.argv[1:] or ['orig', 'strong', 'weak']
    t0 = time.time()
    units = X.load_units()
    frame = X.load_frame('early')
    rows = [r for r in frame['target'] if not r.get('collision_extra')] + frame['benign']
    X.INV_CACHE.mkdir(parents=True, exist_ok=True)
    only = {'orig': None, 'strong': X.with_prefixes(X.STRONG), 'weak': X.with_prefixes(X.WEAK)}
    for tag in which:
        bank = X.StatBank(rows, units, only=only[tag])
        pickle.dump({'frame': frame, 'bank': bank.rec}, open(X.INV_CACHE / f'bank_{tag}.pkl', 'wb'))
        print(tag, len(bank.rec), 'rows', round(time.time() - t0, 1), 's')
    pickle.dump({'T': {r['trace_id']: r for r in X.primary_targets(frame)}, 'B': frame['benign']},
                open(X.INV_CACHE / 'frame_early.pkl', 'wb'))


if __name__ == '__main__':
    main()
