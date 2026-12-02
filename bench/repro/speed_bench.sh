#!/usr/bin/env bash
# NEW FILE (GPLv2 or later), 2026-12-02, sdpa-qd-omp-simd. Distributed under the GNU General
# Public License, version 2 or (at your option) any later version, like the SDPA sources; see COPYING.
# Interleaved speed comparison robust to laptop throttling: every round runs every
# binary on every problem once, in rotating order; the summary reports the MINIMUM and
# the median wall time per (binary, problem).  Short iteration caps keep rounds short.
#   usage: bench/repro/speed_bench.sh <rounds> <threads> <out.tsv> label=exe [label=exe ...]
#   PROBLEMS="name:file.dat-s:param:maxIter ..." overrides the default problem set.
set -uo pipefail
rounds="$1"; threads="$2"; out="$3"; shift 3
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
bins=("$@")

# Entries are split on whitespace, so paths must not contain spaces: the default set
# copies its inputs into the temporary work directory first.
cp "$repo/param.sdpa" "$work/param.sdpa"
if [[ -z "${PROBLEMS:-}" ]]; then
    PROBLEMS=""
    for p in truss5:10 gpp100:10 arch0:10; do
        n=${p%%:*}; it=${p##*:}
        xz -dc "$repo/SDPLIB/data/$n.dat-s.xz" > "$work/$n.dat-s"
        PROBLEMS+=" $n:$work/$n.dat-s:$work/param.sdpa:$it"
    done
fi

printf "round\tlabel\tproblem\tthreads\tseconds\n" > "$out"
for r in $(seq 1 "$rounds"); do
    n=${#bins[@]}
    for ((b = 0; b < n; b++)); do
        entry="${bins[$(( (b + r) % n ))]}"
        label="${entry%%=*}"; exe="${entry#*=}"
        for pr in $PROBLEMS; do
            IFS=: read -r name data param it <<< "$pr"
            if [[ ! -f "$data" || ! -f "$param" ]]; then
                echo "speed_bench: missing input for $name ($data / $param)" >&2; exit 2
            fi
            sed "1s/^[0-9]*/$it/" "$param" > "$work/p.sdpa"
            t0=$(date +%s.%N)
            OMP_NUM_THREADS=$threads "$exe" -ds "$data" -o "$work/o.out" -p "$work/p.sdpa" > /dev/null 2>&1
            t1=$(date +%s.%N)
            printf "%s\t%s\t%s\t%s\t%.3f\n" "$r" "$label" "$name" "$threads" "$(echo "$t1 - $t0" | bc)" >> "$out"
        done
    done
done

python3 - "$out" "${bins[@]%%=*}" <<'PY'
import csv, sys, statistics as st
from collections import defaultdict
d = defaultdict(list); probs = []
labels = sys.argv[2:]          # command-line order; the FIRST label is the reference
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    d[(r["label"], r["problem"])].append(float(r["seconds"]))
    probs.append(r["problem"]) if r["problem"] not in probs else None
ref = labels[0]
print(f"{'':12s}" + "".join(f"{p:>22s}" for p in probs))
for l in labels:
    row = f"{l:12s}"
    for p in probs:
        v = d[(l, p)]; m = min(v); rm = min(d[(ref, p)])
        row += f"{m:8.2f}s ({rm / m:4.2f}x) med{st.median(v):5.1f}"
    print(row)
print(f"(min wall time per cell; speedup vs '{ref}' on minima; med = median)")
PY
