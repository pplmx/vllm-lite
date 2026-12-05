#!/usr/bin/env bash
# scripts/test_check_mutation_score.sh — tests for check_mutation_score.sh.
#
# The script is a GATE: the nightly mutation job's verdict is whatever it
# exits with. It had no tests, and its header advertised
# `caught / (caught + missed)` while the code divided by
# `caught + missed + timeout` — so anyone checking the gate's arithmetic by
# hand got a different number than the gate did.
#
# These cases pin the arithmetic, the exit codes, and the counting rules
# against synthetic artifact directories (cargo-mutants' own output shape:
# one mutant per line in caught/missed/timeout/unviable .txt).
#
# Run: bash scripts/test_check_mutation_score.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE="$SCRIPT_DIR/check_mutation_score.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

PASS=0
FAIL=0

fail() {
    echo "FAIL: $*" >&2
    FAIL=$((FAIL + 1))
}

ok() {
    PASS=$((PASS + 1))
}

# make_scan DIR CAUGHT MISSED TIMEOUT UNVIABLE
make_scan() {
    local dir="$1" n_caught="$2" n_missed="$3" n_timeout="$4" n_unviable="$5"
    mkdir -p "$dir"
    : >"$dir/caught.txt"
    : >"$dir/missed.txt"
    : >"$dir/timeout.txt"
    : >"$dir/unviable.txt"
    local i
    for ((i = 1; i <= n_caught; i++)); do echo "caught-$i" >>"$dir/caught.txt"; done
    for ((i = 1; i <= n_missed; i++)); do echo "missed-$i" >>"$dir/missed.txt"; done
    for ((i = 1; i <= n_timeout; i++)); do echo "timeout-$i" >>"$dir/timeout.txt"; done
    for ((i = 1; i <= n_unviable; i++)); do echo "unviable-$i" >>"$dir/unviable.txt"; done
}

# expect_score DIR EXPECTED_PCT SCENARIO
expect_score() {
    local dir="$1" want="$2" what="$3"
    local got
    got="$(bash "$GATE" "$dir" 0 2>&1 | head -1)"
    case "$got" in
        "mutation score: ${want}%"*) ok ;;
        *) fail "$what: expected score ${want}%, got: $got" ;;
    esac
}

# ── 1. Arithmetic ────────────────────────────────────────────────────
make_scan "$WORK/a" 8 2 0 0
expect_score "$WORK/a" "80.00" "8 caught / 2 missed"

# The header used to claim this case was 80.00%. Timeouts are UNDETECTED, so
# they belong in the denominator: 8 / (8 + 2 + 1) = 72.73.
make_scan "$WORK/b" 8 2 1 0
expect_score "$WORK/b" "72.73" "timeout counts as undetected"

# All-timeout must be a hard 0, not a division by zero or a missing entry.
make_scan "$WORK/c" 0 0 3 0
expect_score "$WORK/c" "0.00" "all timeout"

# ── 2. unviable is NOT counted ───────────────────────────────────────
make_scan "$WORK/d" 1 1 0 3
expect_score "$WORK/d" "50.00" "unviable excluded from both sides"

# A directory containing ONLY unviable mutants has no scoreable mutants;
# it must exit 2 (miscible scope), not silently report 100% or 0%.
make_scan "$WORK/e" 0 0 0 5
bash "$GATE" "$WORK/e" 0 >/dev/null 2>&1
rc=$?
if [ "$rc" -eq 2 ]; then ok; else fail "unviable-only scan: expected exit 2, got $rc"; fi

# ── 3. Threshold verdicts ────────────────────────────────────────────
make_scan "$WORK/f" 80 20 0 0 # exactly 80.00%
bash "$GATE" "$WORK/f" 80 >/dev/null 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then ok; else fail "score == baseline should PASS, exit $rc"; fi

bash "$GATE" "$WORK/f" 90 >/dev/null 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then ok; else fail "score < baseline should FAIL, exit $rc"; fi

# Fractional baselines must compare numerically, not as strings.
bash "$GATE" "$WORK/f" 79.9 >/dev/null 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then ok; else fail "79.9 baseline vs 80.00 score should PASS"; fi

bash "$GATE" "$WORK/f" 80.1 >/dev/null 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then ok; else fail "80.1 baseline vs 80.00 score should FAIL"; fi

# ── 4. Missing inputs ────────────────────────────────────────────────
bash "$GATE" "$WORK/does-not-exist" 50 >/dev/null 2>&1
rc=$?
if [ "$rc" -eq 2 ]; then ok; else fail "missing scan dir: expected exit 2, got $rc"; fi

mkdir -p "$WORK/g"
: >"$WORK/g/caught.txt"
: >"$WORK/g/missed.txt"
# timeout.txt deliberately absent
bash "$GATE" "$WORK/g" 50 >/dev/null 2>&1
rc=$?
if [ "$rc" -eq 2 ]; then ok; else fail "missing timeout.txt: expected exit 2, got $rc"; fi

# ── 5. Failure output must name what survived ────────────────────────
make_scan "$WORK/h" 1 2 0 0
out="$(bash "$GATE" "$WORK/h" 90 2>&1)"
case "$out" in
    *"missed-1"*) ok ;;
    *) fail "failure output should list the undetected mutant names; got: $out" ;;
esac
case "$out" in
    *"undetected mutants:"*) ok ;;
    *) fail "failure output should carry the 'undetected mutants:' heading" ;;
esac

# ── Summary ──────────────────────────────────────────────────────────
echo
echo "passed: $PASS, failed: $FAIL"
if [ "$FAIL" -ne 0 ]; then
    exit 1
fi
