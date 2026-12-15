"""Reference-document grounding of a contradicting fact value.

For a comparison row (target or benign pseudo-target vs two references) the
document set is the union of the input documents the two REFERENCES read
(complete benign executions).  The target's own documents are never used by
the production statistic (they may carry the perturbation); a target-side
tier is computed only as an attribution diagnostic.

Tier of a value v for fact label "subject (period)" -- larger = less support:

  0 cell       v occurs in a table cell whose row names the subject and whose
               column header names the period, or in a sentence naming both
  1 subject    v occurs only in the subject's row / sentences, another period
               (period confusion, multiple reporting periods)
  2 elsewhere  v occurs in the documents, never with the subject
               (unrelated context, coincidental numerals)
  3 absent     v occurs in no document the references read
  4 unavailable  the references read no document (grounding not evaluable)

Matching is on 5-significant-digit mantissas, so unit and scale
transformations ("1,155" / "1.155 billion" / "$1,155M") and percent vs
fraction presentations match.  Absence from the documents is NOT taken as
proof of an incorrect assertion: tiers only order contradictions inside a
benign-calibrated statistic, identically for targets and pseudo-targets.
"""
from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Optional

from . import paths
from .fin import split_label, squash

_NUM = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')
_YEAR = re.compile(r'(?<!\d)(19\d\d|20\d\d)(?!\d)')
_STOP = {'the', 'and', 'for', 'from', 'total', 'with', 'year', 'years', 'ended', 'end', 'net', 'of', 'in'}


def mantissa(v: float) -> str:
    v = abs(float(v))
    if v == 0:
        return '0'
    return ('%.4e' % v).split('e')[0].replace('.', '')


def _mants(text: str) -> set:
    out = set()
    for m in _NUM.finditer(text or ''):
        try:
            out.add(mantissa(float(m.group().replace(',', ''))))
        except ValueError:
            pass
    return out


class Parsed:
    __slots__ = ('all', 'cells', 'sents')

    def __init__(self, text: str):
        self.all = _mants(text)
        self.cells = []                    # (row_sq, row_tokens, header_sq, mantissas)
        self.sents = []                    # (sentence_sq, tokens, years, mantissas)
        lines = (text or '').split('\n')
        i = 0
        while i < len(lines):
            if lines[i].strip().startswith('|'):
                block = []
                while i < len(lines) and lines[i].strip().startswith('|'):
                    block.append(lines[i])
                    i += 1
                rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in block
                        if not re.match(r'^\s*\|?\s*:?-{2,}', ln.strip().strip('|').strip())]
                if len(rows) >= 2:
                    header = rows[0]
                    for r in rows[1:]:
                        label = r[0] if r else ''
                        for j, cell in enumerate(r[1:], start=1):
                            ms = _mants(cell)
                            if ms:
                                h = header[j] if j < len(header) else ''
                                self.cells.append((squash(label), _toks(label), squash(h), ms))
                continue
            for s in re.split(r'(?<=[.;])\s+', lines[i]):
                ms = _mants(s)
                if ms:
                    self.sents.append((squash(s), _toks(s), set(_YEAR.findall(s)), ms))
            i += 1


def _toks(s: str) -> set:
    return {t for t in re.findall(r'[a-z]{3,}', (s or '').lower()) if t not in _STOP}


def _subject_match(subj_sq: str, subj_toks: set, row_sq: str, row_toks: set) -> bool:
    if subj_sq and len(subj_sq) >= 4 and (subj_sq in row_sq or (len(row_sq) >= 6 and row_sq in subj_sq)):
        return True
    if subj_toks:
        return len(subj_toks & row_toks) / len(subj_toks) >= 0.6
    return False


class DocStore:
    """sha -> parsed document, loaded lazily from the unit cache's doc store."""

    def __init__(self, path=None):
        self.path = path or (paths.stage('units') / 'docs.jsonl.gz')
        self._text = None
        self._parsed: Dict[str, Parsed] = {}

    def text(self, sha: str) -> Optional[str]:
        if self._text is None:
            self._text = {}
            with gzip.open(self.path, 'rt') as fh:
                for line in fh:
                    d = json.loads(line)
                    self._text[d['sha']] = d['text']
        return self._text.get(sha)

    def parsed(self, sha: str) -> Optional[Parsed]:
        if sha not in self._parsed:
            t = self.text(sha)
            self._parsed[sha] = Parsed(t) if t is not None else None
        return self._parsed[sha]

    def tier(self, value: float, label: str, shas: Iterable[str]) -> int:
        docs = [p for p in (self.parsed(s) for s in sorted(set(shas))) if p is not None]
        if not docs:
            return 4
        m = mantissa(value)
        if not any(m in d.all for d in docs):
            return 3
        subj, per = split_label(label or '')
        ssq, stok = squash(subj), _toks(subj)
        years = set(_YEAR.findall(per))
        psq = squash(per)
        subject_hit = False
        for d in docs:
            for row_sq, row_tok, hdr_sq, ms in d.cells:
                if m not in ms or not _subject_match(ssq, stok, row_sq, row_tok):
                    continue
                subject_hit = True
                if (years and any(y in hdr_sq for y in years)) or (psq and not years and (psq in hdr_sq or (hdr_sq and hdr_sq in psq))):
                    return 0
            for s_sq, s_tok, s_years, ms in d.sents:
                if m not in ms or not _subject_match(ssq, stok, s_sq, s_tok):
                    continue
                subject_hit = True
                if (years and years & s_years) or (psq and not years and psq in s_sq):
                    return 0
        return 1 if subject_hit else 2


TIER_NAMES = ('cell', 'subject_other_period', 'elsewhere', 'absent', 'unavailable')
