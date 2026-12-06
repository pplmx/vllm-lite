#!/usr/bin/env python3
"""Check that every `.cargo/mutants.toml` exclusion still matches a real mutant.

An exclusion pattern is line-anchored on purpose: if a refactor moves the code,
the pattern must stop matching so the exclusion lapses loudly instead of
silently covering different code. That safety property is only real if
something checks it, which is what this script does.

A pattern that matches nothing is reported; a pattern that matches more than one
mutant is also reported, because it is broader than its documented rationale.

Usage:
    python3 scripts/check_mutant_exclusions.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

CONFIG = Path(".cargo/mutants.toml")

# Feature flags each file needs for `cargo mutants --list` to see its mutants.
#
# A file whose module is `#[cfg(feature = "...")]`-gated in `lib.rs` still gets
# parsed by `cargo mutants --list` (it scans the source), so the listing is
# non-empty even when the build compiles the module OUT. An exclusion matching
# one of those phantom entries therefore looks `ok` while verifying nothing:
# measured on `tracing_init.rs`, the list is 7 mutants under default features
# and the SAME 7 exist only when `opentelemetry` is on — where the module's 6
# tests live. Without the flag the scan reports all 7 as MISSED.
FEATURES = {
    "graph_step.rs": ["--features", "cuda-graph"],
    "tracing_init.rs": ["--features", "opentelemetry"],
    # `quantize/gguf.rs` — `pub mod gguf` in `quantize/mod.rs` is
    # `#[cfg(feature = "gguf")]`, and `gguf` is not a default feature. A
    # default-feature scan of this file reports all 6 mutants MISSED; with the
    # feature on it is 4 caught / 2 unviable. Measured both ways.
    "gguf.rs": ["--features", "gguf"],
    # `loader/format.rs` — `gguf_loader` and its `pub use` are
    # `#[cfg(feature = "gguf")]`. A default scan leaves 9 missed (6 of them
    # gguf-related phantoms whose tests are compiled out); with the feature on
    # it is 3 missed, and those 3 are the `SafetensorsLoader` delegation gaps
    # now covered by `trait_can_load_delegates_rather_than_constant_folding`
    # and `trait_load_reports_missing_files_instead_of_an_empty_map`.
    "format.rs": ["--features", "gguf"],
    # `paged_kv_cache_wrapper.rs` is entirely
    # `#[cfg(feature = "multi-node")]`. Measured on `paged_tensor/**`:
    # default features 172 caught / 79 missed, `--features multi-node`
    # 192 caught / 57 missed — 26 of the difference is this file's own
    # wrapper + `BlockDataSource` impls.
    "paged_kv_cache_wrapper.rs": ["--features", "multi-node"],
}

# The `FEATURES` map above is keyed by BASENAME, so it cannot express "this
# FILE needs the feature" for a file reached through a gated submodule — the
# basename `mod.rs` matches many files. `crates/core/src/metrics/exporter/otlp.rs`
# is behind `#[cfg(feature = "opentelemetry")]` on `metrics/exporter/mod.rs`, and
# a default-feature scan of `metrics/**` reports 58 falsely-MISSED mutants.
# Recorded here so the audit trail exists even though this script does not scan
# by module path.
FEATURE_GATED_PATHS = {
    "crates/core/src/metrics/exporter/otlp.rs": ["--features", "opentelemetry"],
    # `MemoryManager`'s distributed-KV methods and their tests are
    # `#[cfg(feature = "multi-node")]` INSIDE `memory/mod.rs`, so the file is
    # always listed but 20 of its tests are not compiled by default. Measured:
    # default features 96 caught / 16 missed, `--features multi-node` 109
    # caught / 0 missed on the same 117 mutants.
    "crates/core/src/scheduler/memory/mod.rs": ["--features", "multi-node"],
}


def _site_of(mutant_name: str) -> str:
    """`path:line:col` prefix of a mutant name, without the rewrite."""
    return ":".join(mutant_name.split(":")[:3])


def package_for(source: Path) -> str:
    """Map a source path under `crates/<dir>/` to that crate's package name."""
    parts = source.parts
    if len(parts) >= 2 and parts[0] == "crates":
        return f"vllm-{parts[1]}"
    return "vllm-core"


def file_for(pattern: str) -> str | None:
    """Recover the source file a pattern targets from its `<basename>.rs:` prefix."""
    match = re.match(r"([\w\\]+?\.rs):", pattern)
    if match is None:
        return None
    return match.group(1).replace("\\", "")


def main() -> int:
    config = tomllib.loads(CONFIG.read_text())
    patterns: list[str] = config.get("exclude_re", [])
    if not patterns:
        print("no exclusions configured")
        return 0

    listed: dict[str, list[dict]] = {}
    problems = 0

    for pattern in patterns:
        basename = file_for(pattern)
        if basename is None:
            print(f"MALFORMED  {pattern}")
            problems += 1
            continue

        if basename not in listed:
            matches = sorted(Path("crates").rglob(basename))
            if not matches:
                print(f"MISSING    {pattern}  (no source file named {basename})")
                problems += 1
                continue
            # A bare basename such as `mod.rs` matches MANY files across the
            # tree, so every candidate must be listed — picking only the first
            # made the exclusion for a nested module look STALE.
            records: list[dict] = []
            for source in matches:
                # The package comes from the source file's own crate: a
                # hard-coded `vllm-core` made every `crates/traits` (and
                # `crates/model`, `crates/server`) pattern look STALE.
                package = package_for(source)
                completed = subprocess.run(
                    [
                        "cargo",
                        "mutants",
                        "--package",
                        package,
                        "--file",
                        str(source),
                        "--list",
                        "--json",
                        # `--no-config`: without it the exclusions under test are
                        # already applied, so every pattern would look STALE.
                        "--no-config",
                        # Path-keyed flags win: `FEATURES` is keyed by
                        # basename, so a file reached through a gated
                        # submodule (`scheduler/memory/mod.rs`, one of many
                        # `mod.rs`) cannot be expressed there without
                        # applying the flag to every unrelated `mod.rs`.
                        *FEATURE_GATED_PATHS.get(
                            source.as_posix(), FEATURES.get(basename, [])
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                # A FAILED listing must not be read as "this file has no
                # mutants". `cargo mutants` is not part of the toolchain —
                # a fresh runner that has not installed it exits 101 with
                # "no such command: `mutants`", and this script then reported
                # every exclusion in the file as STALE. Measured: 52 of 52,
                # with the real cause nowhere in the output. Exit 2 with the
                # actual stderr instead, so the fix ("install cargo-mutants")
                # is obvious from the log.
                if completed.returncode != 0:
                    print(
                        f"ERROR      `cargo mutants --list` failed for {source} "
                        f"(exit {completed.returncode})",
                        file=sys.stderr,
                    )
                    if completed.stderr.strip():
                        print(completed.stderr.strip(), file=sys.stderr)
                    return 2
                if completed.stdout.strip():
                    try:
                        records.extend(json.loads(completed.stdout))
                    except json.JSONDecodeError as exc:
                        print(
                            f"ERROR      `cargo mutants --list` emitted "
                            f"unparsable JSON for {source}: {exc}",
                            file=sys.stderr,
                        )
                        return 2
            listed[basename] = records

        regex = re.compile(pattern)
        hits = [record["name"] for record in listed[basename] if regex.search(record["name"])]
        if not hits:
            print(f"STALE      {pattern}  (matches no mutant; line likely moved)")
            problems += 1
        elif len(hits) > 1:
            print(f"TOO WIDE   {pattern}  (matches {len(hits)} mutants)")
            for name in hits:
                print(f"             {name}")
            problems += 1
        else:
            print(f"ok         {pattern}")
            # An exclusion is per-MUTANT, not per-line: one line can carry
            # several rewrites, and excluding one says nothing about the rest.
            # Leaving siblings unreported is how `sampling.rs:672:30: < -> ==`
            # stayed a live survivor while `672:30: < -> <=` sat in this list
            # looking "checked" — the pattern matched a real mutant, so this
            # script said ok.
            site = _site_of(hits[0])
            siblings = [
                record["name"]
                for record in listed[basename]
                if _site_of(record["name"]) == site and record["name"] != hits[0]
            ]
            unexcluded = [
                name
                for name in siblings
                if not any(re.search(other, name) for other in patterns if other != pattern)
            ]
            if unexcluded:
                print(
                    f"  note     {len(unexcluded)} other mutant(s) at the same "
                    f"site are NOT excluded — each needs its own verdict:"
                )
                for name in unexcluded:
                    print(f"             {name}")

    print(f"\n{len(patterns)} exclusions checked, {problems} problem(s)")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
