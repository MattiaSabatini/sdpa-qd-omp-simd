#!/usr/bin/env python3
# NEW FILE (GPLv2 or later), 2026-12-02, sdpa-qd-omp-simd. Distributed under the GNU General
# Public License, version 2 or (at your option) any later version, like the SDPA sources; see COPYING.
"""Compare reproducibility batteries.

  compare_digests.py ref.tsv [cand.tsv ...]

Checks, per problem:
  1. inside every file, all thread counts and repeats give ONE digest
     (thread-count invariance + run-to-run determinism);
  2. every candidate's digest equals the reference's (identical to the baseline).
Exit status 0 only if every check passes.
"""
import csv, sys
from collections import defaultdict

def load(path):
    d = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            d[r["problem"]].append(r)
    return d

ok = True
files = sys.argv[1:]
data = [load(f) for f in files]
ref = data[0]
for f, d in zip(files, data):
    for prob, rows in d.items():
        digs = {r["digest"] for r in rows}
        its = {r["iterations"] for r in rows}
        if len(digs) != 1 or "NONE" in digs:
            ok = False
            print(f"FAIL  {f}: {prob}: {len(digs)} distinct digests across "
                  + ", ".join(f"t{r['threads']}#{r['rep']}={r['digest'][:8]}" for r in rows))
    print(f"ok    {f}: internal determinism checked on {len(d)} problems")
for f, d in zip(files[1:], data[1:]):
    same = diff = 0
    for prob, rows in d.items():
        if prob not in ref:
            continue
        a, b = ref[prob][0], rows[0]
        if a["digest"] == b["digest"]:
            same += 1
        else:
            diff += 1; ok = False
            print(f"DIFF  {prob}: ref {a['digest']} ({a['iterations']} it, {a['phase']})"
                  f"  vs  {b['digest']} ({b['iterations']} it, {b['phase']})  [{f}]")
    print(f"{'ok  ' if diff == 0 else 'FAIL'}  {f}: {same} identical to reference, {diff} different")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
