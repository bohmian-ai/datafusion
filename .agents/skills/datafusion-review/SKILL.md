---
name: datafusion-review
description: Independently audit an immutable diff in the Wyrd-maintained datafusion fork using wyrd-task-review rigor via a Codex reviewer.
---

# DataFusion Fork Review

Independently audit an immutable diff in the `datafusion` fork against its
assigned requirements, SQL invariants, and Wyrd engineering standards. Return a
structured verdict (`PASS` / `FAIL` / `BLOCKED`) and concrete, validated
findings. Do not modify source files.

## Establish the Subject

Verify before auditing:
- Repository root (`/home/thorrester/Documents/GitHub/wyrd-vortex-ws/datafusion`),
  base commit, and candidate commit or immutable working-tree diff. If source
  changes mid-review, return `BLOCKED`.
- Assigned requirements, public API contract, and downstream `wyrd-vortex`
  caller expectations.
- Exact test and clippy evidence produced by the implementer.

## Audit Procedure

1. **Requirements & API contract.** Confirm every assigned requirement is met
   with clean, general-purpose APIs and no runtime guards or benchmark/wave
   leakage.
2. **Caller-to-consumer trace & falsification.** Trace every changed path end to
   end and try to break it on:
   - `NULL`, `NaN`, `±Inf`, `-0.0`, integer overflow, empty strings, multi-byte
     UTF-8, dictionary/view arrays, non-zero slice offsets, and `Partial`/`Final`
     execution parity.
   - Any `unsafe` SIMD/pointer bounds, alignment, and short-input lengths
     (`0..=64`).
3. **Hot-path scrutiny.** Check for accidental per-row heap allocations,
   redundant copies, missed inlining/monomorphization, or dynamic dispatch.
4. **Evidence verification.** Inspect actual test assertions in the diff — not
   just test names or summaries. Confirm every boundary condition has executable
   proof.
5. **Standards compliance.** Confirm modular structure, zero `cfg(target_os)`,
   zero new `#[allow]`/`#[expect]`, and complete rustdoc on public items.

## Verdict & Findings

Classify findings as:
- **BLOCKER:** Correctness bug, UB/soundness hole, silent wrong SQL result,
  missing required behavior, or unproven critical invariant.
- **MAJOR:** Significant hot-path bottleneck, structural/ownership defect,
  forbidden suppression/`cfg(target_os)`/guard, or missing edge-case test proof.
- **MINOR:** Non-blocking polish (naming, doc wording).

Cite exact `file:line` locations and concrete failure scenarios. Return `PASS`
only with zero BLOCKER and zero MAJOR findings. Validate non-trivial findings
independently before remediation and re-review `git diff <prior> <candidate>`.
