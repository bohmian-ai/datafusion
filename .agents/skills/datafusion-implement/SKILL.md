---
name: datafusion-implement
description: Implement and verify a bounded change in the Wyrd-maintained datafusion fork to Wyrd engineering, SQL-semantics, and verification standards.
---

# DataFusion Fork Implement

Implement one bounded change in the `datafusion` fork, prove it locally with
real falsifying tests, and hand off clean code for independent Codex review. Do
not self-review or commit unless explicitly instructed by the orchestrator.

## Governing Standards

1. **General-purpose, modular architecture.**
   - No monoliths; place new capabilities in the narrowest owning crate/module.
   - Zero-cost abstractions (monomorphized generics, inlined closures,
     caller-owned scratch buffers); no added per-row heap allocations or virtual
     dispatch on hot paths.
   - No runtime guards to paper over broken invariants — fix the invariant at
     the owner.
   - No benchmark names (`ClickBench`, `Q28`), wave labels, or Wyrd-internal
     leakage in code, comments, or tests.
   - Zero `cfg(target_os)` gating (must behave identically on macOS arm64, Linux
     x86_64, Linux arm64).
   - Zero new `#[allow(...)]` or `#[expect(...)]` suppressions.
   - Complete rustdoc on every new or changed public item (intent, invariants,
     `# Errors`, `# Panics`).
2. **DataFusion SQL & correctness invariants:**
   - Preserve exact SQL semantics across `NULL`, `NaN`, `±Inf`, `-0.0`, integer
     overflow, empty strings, multi-byte UTF-8 boundaries, dictionary/view
     arrays, non-zero slice offsets, and both `Partial` and `Final` execution
     modes.
   - Prefer safe Rust; where an upstream crate uses `unsafe` (e.g., AES-NI /
     SIMD hashing), document the exact alignment, bounds, and memory-safety
     invariants and verify with boundary tests (lengths `0..=64`, unaligned
     slices, page boundaries).

## Execution Procedure

1. Inspect the owning crate and (read-only) downstream `wyrd-vortex` call sites
   so the API plugs in cleanly with zero wrapper glue.
2. Implement the smallest sufficient, well-structured change.
3. Add falsifying unit tests covering all SQL/boundary edge cases against
   ground-truth reference behavior.
4. Verify locally:
   - `cargo test -p <crate>`
   - `cargo clippy -p <crate> --all-targets -- -D warnings`
   - Check `git status` and `git diff --stat`.

## Handoff

Return exact files modified, public API signatures added/changed, edge cases
tested, and exact test/clippy outputs. (Downstream `wyrd-vortex` pinning also
updates `Cargo.toml`, `ORACLE_DATAFUSION_REVISION` in `oracle/codec.rs`, and
runs `mise exec -- cargo hakari generate`.)
