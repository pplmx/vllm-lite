#!/usr/bin/env bash
# scripts/check_mutation_score.sh — fail if mutation score regresses vs baseline.
#
# Usage: scripts/check_mutation_score.sh <scan-dir> <baseline-pct>
#
# scan-dir: directory produced by `cargo mutants --output` (contains
#           caught.txt / missed.txt / timeout.txt / unviable.txt).
# baseline-pct: minimum acceptable mutation score as integer or float
#               (e.g. 70 or 99.5).
#
# Mutation score = caught / (caught + missed + timeout) * 100.
#
# `timeout` sits in the DENOMINATOR, not on the bench: a mutant that hangs
# the suite was not detected either, so counting it as neutral would reward
# a change that turns a clean failure into a hang. (This line used to read
# `caught / (caught + missed)`, contradicting both the code below and the
# per-file notes immediately after it — a reader computing the ratio by hand
# from real artifacts would get a different number than the gate did.)
#
# What counts as what (cargo-mutants' own outcome files):
#   caught.txt   — a test failed on the mutant. Counts toward the score.
#   missed.txt   — the suite still passed. Counts against it.
#   timeout.txt  — the mutant hung the suite. Counts against it, same as a
#                  miss: nothing detected the change, the test just never
#                  returned. (These used to be silently excluded.)
#   unviable.txt — the mutant did not compile. NOT counted: it says nothing
#                  about test coverage.
#
# NOTE on the artifact formats (cargo-mutants 27.x). It writes:
#   caught.txt / missed.txt / timeout.txt / unviable.txt  — one line per
#       mutant, which is what this script counts;
#   mutants.json  — each mutant's diff/span/replacement, and NO outcome
#       field, so `select(.status == "SURVIVED")` on it matches nothing;
#   outcomes.json — a real file whose entries carry `scenario` (e.g.
#       "Baseline" / {"Mutant": {...}}) and `summary` ("Success",
#       "MissedMutant", ...). An earlier revision of this comment claimed
#       cargo-mutants does not produce it at all; it does, and
#       `jq '.outcomes[0].scenario'` is how you check the baseline passed.
#
# The .txt files remain the right input for the SCORE (one grep-able line per
# mutant); `outcomes.json` is the right input for questions about a *single*
# run, such as "did the unmutated baseline pass?".

set -euo pipefail

SCAN_DIR="${1:-.mutants-out/mutants.out}"
BASELINE="${2:?usage: $0 <scan-dir> <baseline-pct>}"

for outcome in caught missed timeout; do
    if [ ! -f "$SCAN_DIR/$outcome.txt" ]; then
        echo "no $outcome.txt in $SCAN_DIR — run a mutation scan first" >&2
        exit 2
    fi
done

count_lines() {
    # cargo-mutants writes one mutant per line; an empty file means zero.
    local file="$1"
    if [ ! -s "$file" ]; then
        echo 0
    else
        grep -cve '^[[:space:]]*$' "$file"
    fi
}

CAUGHT=$(count_lines "$SCAN_DIR/caught.txt")
MISSED=$(count_lines "$SCAN_DIR/missed.txt")
TIMEOUT=$(count_lines "$SCAN_DIR/timeout.txt")
NOT_DETECTED=$((MISSED + TIMEOUT))

TOTAL=$((CAUGHT + NOT_DETECTED))
if [ "$TOTAL" -eq 0 ]; then
    echo "no caught/missed/timeout mutations in scan — check scope" >&2
    exit 2
fi

SCORE=$(awk "BEGIN { printf \"%.2f\", $CAUGHT * 100 / $TOTAL }")

echo "mutation score: ${SCORE}% (caught=$CAUGHT, missed=$MISSED, timeout=$TIMEOUT)"
echo "minimum required: ${BASELINE}%"

if awk "BEGIN { exit !($SCORE + 0 < $BASELINE + 0) }"; then
    echo "FAIL: mutation score ${SCORE}% below baseline ${BASELINE}%"
    echo "undetected mutants:"
    cat "$SCAN_DIR/missed.txt" "$SCAN_DIR/timeout.txt"
    exit 1
fi

echo "PASS"
