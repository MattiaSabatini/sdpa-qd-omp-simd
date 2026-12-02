#!/usr/bin/env bash
# NEW FILE (GPLv2 or later), 2026-12-02, sdpa-qd-omp-simd. Distributed under the GNU General
# Public License, version 2 or (at your option) any later version, like the SDPA sources; see COPYING.
# Reproducibility battery: run a set of problems at several thread counts (and
# repeated at the same count) and record the bit-level final-state digest
# printed by SDPA_STATE_DIGEST=1.
#   usage: bench/repro/repro_check.sh <sdpa_qd> <out.tsv>
#   EXTRA="file.dat-s:param.sdpa[:threads,...] ..."  adds problems (e.g. your own inputs)
#   QUICK=1  runs only the fast SDPLIB subset
# Output columns: problem threads rep iterations phase seconds digest
set -uo pipefail
exe="$(readlink -f "$1")"; out="$2"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT

problems=()   # entries: name|datafile|param|threads(space separated)
for p in control1 theta1 hinf1 qap5 control2 truss5 gpp100 mcp124-1 arch0; do
    xz -dc "$repo/SDPLIB/data/$p.dat-s.xz" > "$work/$p.dat-s"
    thr="1 2 4 4"
    [[ $p == arch0 ]] && thr="2 4"     # several minutes per run in quad-double
    problems+=("$p|$work/$p.dat-s|$repo/param.sdpa|$thr")
done
problems+=("example1|$repo/example1.dat-s|$repo/param.sdpa|1 4")
if [[ "${QUICK:-0}" == 1 ]]; then problems=("${problems[@]:0:5}"); fi
for e in ${EXTRA:-}; do
    IFS=: read -r f prm thr <<< "$e"
    problems+=("$(basename "$f" .dat-s)|$f|$prm|${thr:-4 4}")
done

printf "problem\tthreads\trep\titerations\tphase\tseconds\tdigest\n" > "$out"
for entry in "${problems[@]}"; do
    IFS='|' read -r name data param threads <<< "$entry"
    threads="${threads//,/ }"
    declare -A seen=()
    for t in $threads; do
        seen[$t]=$(( ${seen[$t]:-0} + 1 ))
        t0=$(date +%s.%N)
        SDPA_STATE_DIGEST=1 OMP_NUM_THREADS=$t "$exe" -ds "$data" -o "$work/r.out" -p "$param" > "$work/c.log" 2>&1
        rc=$?
        t1=$(date +%s.%N)
        dig=$(sed -n 's/^stateDigest  = \([0-9a-f]*\).*/\1/p' "$work/r.out" | head -1)
        it=$(sed -n 's/^ *Iteration *= *\([0-9]*\).*/\1/p' "$work/r.out" | head -1)
        ph=$(sed -n 's/^phase.value *= *\([A-Za-z_]*\).*/\1/p' "$work/r.out" | head -1)
        printf "%s\t%s\t%s\t%s\t%s\t%.2f\t%s\n" "$name" "$t" "${seen[$t]}" "${it:-NA}" "${ph:-rc$rc}" \
            "$(echo "$t1 - $t0" | bc)" "${dig:-NONE}" | tee -a "$out"
    done
    unset seen
done
