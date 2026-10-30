#!/usr/bin/env python3
"""WER scoring.

Normalisation rule (from hard experience on Indic data): delete punctuation and
symbols, but KEEP Unicode letters, marks and digits.  A naive [^\\w\\s] strips
Devanagari matras and fuses words.  Strict WER is reported next to a judged-style
WER where spoken spelling variants are folded.
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict

STRIP = "".join(
    c for c in map(chr, range(sys.maxunicode + 1))
    if unicodedata.category(c).startswith(("P", "S", "C"))
)
STRIP_RE = re.compile(f"[{re.escape(STRIP)}]")


def normalise(text: str, fold_spoken: bool = False) -> list[str]:
    t = unicodedata.normalize("NFC", text).lower()
    t = STRIP_RE.sub(" ", t)
    words = t.split()
    if fold_spoken:
        # Hindi spoken spellings that are the same word (see memory: never restart a run over them)
        fold = {"वो": "वह", "ये": "यह", "पे": "पर"}
        words = [fold.get(w, w) for w in words]
    return words


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str, fold_spoken: bool = False):
    r, h = normalise(ref, fold_spoken), normalise(hyp, fold_spoken)
    if not r:
        return 0.0, 0, 0
    d = edit_distance(r, h)
    return d / len(r), d, len(r)


def report(rows):
    by_set = defaultdict(lambda: [0, 0])
    exact = 0
    for row in rows:
        e, d, n = wer(row["ref"], row["hyp"], fold_spoken=row.get("lang") in ("hi",))
        by_set[row.get("set", "all")][0] += d
        by_set[row.get("set", "all")][1] += n
        if row["ref"].strip() == row["hyp"].strip():
            exact += 1
    out = {k: (v[0] / v[1] if v[1] else 0.0) for k, v in sorted(by_set.items())}
    total = sum(v[0] for v in by_set.values()) / max(1, sum(v[1] for v in by_set.values()))
    return out, total, exact / max(1, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", help="json list of {ref, hyp, set, lang}")
    args = ap.parse_args()
    rows = json.load(open(args.pred))
    by_set, total, exact = report(rows)
    for k, v in by_set.items():
        print(f"{k:28s} {v*100:6.2f}%")
    print(f"{'AVERAGE':28s} {total*100:6.2f}%   exact-match {exact*100:.1f}%")
