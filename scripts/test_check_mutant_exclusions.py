#!/usr/bin/env python3
"""Regression tests for `scripts/check_mutant_exclusions.py`.

The script is a CI gate: it decides whether `.cargo/mutants.toml`'s
line-anchored exclusions still match the code they were written for. Its
failure modes matter more than its happy path, and it had none tested.

Run:
    python3 scripts/test_check_mutant_exclusions.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("check_mutant_exclusions.py")
REPO_ROOT = Path(__file__).resolve().parent.parent

PASS = 0
FAIL = 0


def ok() -> None:
    global PASS
    PASS += 1


def bad(msg: str) -> None:
    global FAIL
    FAIL += 1
    print(f"FAIL: {msg}", file=sys.stderr)


def run(env_path: str | None) -> subprocess.CompletedProcess[str]:
    """Run the checker, optionally with a restricted PATH."""
    import os

    env = dict(os.environ)
    if env_path is not None:
        env["PATH"] = env_path
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=env,
        check=False,
    )


def main() -> int:
    # ── 1. Happy path on the real tree ───────────────────────────────
    r = run(None)
    if r.returncode == 0:
        ok()
    else:
        bad(f"current tree should pass, got exit {r.returncode}: {r.stderr[:300]}")
    if "exclusions checked, 0 problem(s)" in r.stdout:
        ok()
    else:
        bad(f"expected a clean summary; got: {r.stdout[-300:]}")

    # ── 2. Missing cargo-mutants must be diagnosed, not misreported ──
    # The script shells out to `cargo mutants --list`. When that command
    # does not exist the subprocess exits 101 and prints NOTHING to stdout,
    # which the script used to read as "this file contains no mutants" —
    # reporting every exclusion as STALE (measured: 52 of 52) with the real
    # cause absent from the output. It must instead exit 2 and say why.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        fake_cargo = Path(tmp) / "cargo"
        fake_cargo.write_text(
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "mutants" ]; then\n'
            '  echo "error: no such command: `mutants`" >&2\n'
            "  exit 101\n"
            "fi\n"
            'exec "$(command -v real-cargo-not-here || echo /bin/false)" "$@"\n'
        )
        fake_cargo.chmod(0o755)
        r = run(f"{tmp}:/usr/bin:/bin")

        if r.returncode == 2:
            ok()
        else:
            bad(f"missing cargo-mutants should exit 2, got {r.returncode}")

        if "cargo mutants --list` failed" in r.stderr:
            ok()
        else:
            bad(f"stderr should name the failed command; got: {r.stderr[:300]}")

        if "no such command" in r.stderr:
            ok()
        else:
            bad(f"stderr should carry the underlying error; got: {r.stderr[:300]}")

        # The regression itself: 52 bogus STALE lines in stdout.
        stale = r.stdout.count("STALE")
        if stale == 0:
            ok()
        else:
            bad(f"a failed listing must not produce STALE verdicts; got {stale}")

    # ── 3. The real cause must come before any STALE noise ───────────
    with tempfile.TemporaryDirectory() as tmp:
        fake_cargo = Path(tmp) / "cargo"
        fake_cargo.write_text(
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "mutants" ]; then echo "boom" >&2; exit 3; fi\n'
            "exit 1\n"
        )
        fake_cargo.chmod(0o755)
        r = run(f"{tmp}:/usr/bin:/bin")
        combined = r.stdout + r.stderr
        if "ERROR" in combined and r.returncode == 2:
            ok()
        else:
            bad(f"a non-101 failure should also exit 2 with ERROR; got {r.returncode}")

    print(f"\npassed: {PASS}, failed: {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
