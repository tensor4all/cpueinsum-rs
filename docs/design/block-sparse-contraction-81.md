# Scoped plan for block-sparse binary contraction (#81)

Status: planning audit at cpueinsum `12154778f41d`. No implementation yet. This
plan follows the maintainer decision of 2026-12-17 on
tensor4all/cpueinsum-rs#81 (option (a) of the proposed surface): the caller
supplies D to `prepare`, the plan never infers or enlarges D, and a separate
`contracted_pattern` helper returns the deduplicated union of matched output
coordinates in lexicographic order. The checked `BlockSparseDesc` lands in
`t4a-desc` first; cpueinsum then consumes it. Release/dependency sequencing
follows tensor4all/tensor4all-meta#124; no publication is authorized here.

## 1. What exists today

All cpueinsum references are to `crates/cpueinsum/src/` unless stated.

- **Grouped-GEMM routes and `GroupedPlan` (#80).** `GroupedGemmJob`
  (`grouped.rs:47`) is a compact column-major job (three offsets, `rows`,
  `contracted`, `cols`). `GroupedPlan` (`grouped.rs:860`) is structure-only:
  it holds no buffers or executors, takes the shared operand slices at execute
  time (`execute_into` `:1427`, `execute_into_accum` `:1463`,
  `execute_uninit` `:1537`), and keeps one immutable tcontract child per
  distinct geometry via `Arc` (`from_prepared_with` `:1265`, `ChildKey`
  `:581`). `prepare_jobs_with` (`:1004`) derives compact spans, sorts outputs
  to prove disjointness, groups equal geometries and optionally builds strided
  runs across *different* outputs (#78). Under `Auto` the per-job route places
  jobs on work-weighted lanes (`grouped.rs:181-206`,
  `grouped/placement.rs:161`); forced `Fused` is a restricted compact-batch
  route (`grouped.rs:299-330`). Each job writes its own output slice; a warm
  plan does not depend on thread count for a fixed route (`grouped.rs:195-199`,
  tested by `tests/grouped_placement.rs`). There is no test/benchmark for a
  sparse join, staging, K merging, repeated-destination waves or end-to-end
  sparse contraction.
- **Job descriptor (#209) and `t4a-desc`.** `t4a-desc` is the dependency-free
  device-neutral crate (`tcontract-rs/crates/t4a-desc/src/lib.rs:1-19`, pinned
  as `t4a-desc = "0.1.0"` in `Cargo.toml:34`). Its `gemm` module
  (`src/gemm.rs:15-20`) defines `GemmJob` (`gemm/job.rs:82-101`: offsets,
  `m,n,k`, `lda/ldb/ldc`), `GemmOps`/`Trans`, and the validated `GemmBatch`
  (`gemm/batch.rs:183`, with `required_len` `:315`, `check_fresh_cover`
  `:397`, `groups` `:462`, `runs` `:484`). The raw descriptor is plain data;
  validation happens once before any write, and ops plus `ScalarKind` are
  prepare-time while `alpha`/`beta` are execute-time.
- **Where the block-sparse descriptor lives.** `t4a-desc` already reserves it
  as a sibling module of `gemm` (`t4a-desc/src/lib.rs:14-16`,
  `README.md:22-23`): a new `src/block_sparse` (or `block_sparse.rs`) module
  exposing checked `BlockSparseDesc` and `BlockSparseError`, reusing
  `ScalarKind`. It belongs there, not in cpueinsum, so a future GPU backend
  shares the same descriptor.
- **cpueinsum seam for consuming it.** `lib.rs:64-96` lists the private
  modules and public re-exports (`t4a_desc` re-exported at `:96`); `error.rs`
  has `Error`/`Grouped` but no block-sparse error. `binary::contract_into`
  (`binary.rs:41-61`) is the available densified reference for acceptance
  tests.

## 2. Gap table (issue #81)

| Issue section | Today | Missing |
| --- | --- | --- |
| §1 Descriptor + validation (in `t4a-desc`) | Only `ScalarKind` and `gemm::{GemmJob,GemmBatch}`; `BlockSparseDesc` is explicitly not there yet (`t4a-desc/src/lib.rs:14-16`). | `BlockSparseDesc` fields: `num_modes`, `sections_per_mode`, flattened section extents, `non_zero_coordinates` (`num_modes × num_blocks`, caller order is block order), per-block element offset into one base buffer, optional per-block strides, scalar type. Checked validation: coordinate range, duplicate blocks, checked offset/stride arithmetic, footprints in buffer, pairwise disjoint **touched-element** sets (accept interleaved sector windows), every error naming the lowest offending block index. |
| §2 Plan/execute, in-place C/D | `GroupedPlan` validates compact jobs and takes one `alpha`/`beta` for listed outputs only; `execute_uninit` requires exact fresh coverage (`grouped.rs:1501-1545`), not sparse gaps. No tensor descriptors, mode labels or segmentation checks. | `BlockSparsePlan::prepare(descA, modesA, descB, modesB, descD, modesD)` (structure only) and `execute(alpha, A, B, beta, C/D, exec)` with one descriptor/buffer for C and D. Typed errors for segmentation mismatch and bad descriptor/plan use; `BlockSparseError` re-export or wrapping. Semantics over D's pattern only: dropped out-of-pattern pairs; unreachable D blocks get `beta·C`; beta applied once per destination (first contribution), `beta=0` strong zero without reading old C; padding/outside elements untouched. `contracted_pattern` helper (option (a)). |
| §3 Pair enumeration as hash join | `prepare_jobs_with` (`grouped.rs:1004`) consumes a caller-enumerated job list; no block coordinates. | Hash join on contracted-mode coordinates between A and B, projected through D's free coordinates with lookup in D's map; canonical per-D order (ascending A then B); visited-candidate accounting. |
| §3 Matricization / packing | Jobs are compact only; `ChildKey` carries `lda/ldb/ldc` in anticipation (`grouped.rs:546-550`) but `GroupedGemmJob` has no strides/ops per job. | Detect matrix view (offset, leading dimension, N/T) where possible; pack each referenced input block once per plan; safe staging/scatter for non-addressable or interleaved-element-disjoint D blocks without overlapping mutable slices; include layout in child keys. |
| §3 GEMM waves, fixed order | Strided runs batch different outputs; no repeated-destination waves or K merging. | Order-contribution waves (wave *w* = *w*-th pair per D; wave 0 applies `beta`, later `beta=1`) reusing prepared `GroupedPlan` children, no second GEMM engine. Default: merge a D block's tiles into one larger GEMM when both operands admit a common-stride larger K view in the same tile order (maintainer acceptance condition); waves remain the ragged fallback. Lowering choice independent of thread width. |
| §3 Structure report | `GroupedSummary` (`grouped.rs:338`) reports job work, not pairs/waves/packing. | `structure()`: pair count, wave count, packed bytes, jobs and estimated M×K×N work per wave (plus per-wave work to expose skewed later waves). |

## 3. Ordered implementation slices

Each slice is sized for one PR; tests listed are the issue #81 acceptance tests
each slice can actually run.

1. **S0 — `t4a-desc` descriptor (upstream tcontract-rs PR).** Add checked
   `BlockSparseDesc`/`BlockSparseError` as a `gemm` sibling with rustdoc,
   runnable example, and the cuTENSOR field-mapping table. Tests: duplicate
   block, out-of-range coordinate, out-of-range/overflowing offset or stride,
   footprint outside buffer, overlapping footprints, lowest offending index,
   and acceptance of interleaved windows of one sector. No cpueinsum change.
2. **S1 — cpueinsum descriptor consumption, segmentation and join.**
   Dependency bump (per meta#124 rules); `block_sparse/{mod,join}.rs`, root
   exports and error wiring. Validate mode-label/segmentation compatibility
   (identical section extents for shared modes) with a typed mismatch error;
   implement the contracted-coordinate hash join, D lookup, canonical order
   and `contracted_pattern`. Tests: segmentation mismatch; duplicate/range/
   overlap errors surfaced through cpueinsum; join-not-scan visit bound
   `O(n_A + n_B + matches)` including no-match and D-filtered candidates
   counted before filtration; explicit pruning and helper-derived patterns
   (enumeration-level checks against hand lists). `prepare` never grows D.
3. **S2 — lowering, waves and in-place execution.**
   `block_sparse/{matricize,lower}.rs`, grouped admission/child-key
   extensions, `BlockSparsePlan::{prepare,execute,structure}`. Pack each
   reused input block once; direct views in place; stage/scatter unsafe-to-
   borrow D; merge K by default for common-stride tiles and emit ordered waves
   for ragged cases; reuse prepared `GroupedPlan` children; fixed accumulation
   order. Tests: one merged job for mergeable D and multiple ordered waves for
   ragged D; in-place `D=C` with nontrivial `beta`; unreachable D gets
   `beta·C`; `beta=0` with NaN sentinel in C neither reads C nor propagates;
   out-of-pattern/padding untouched; `alpha=0`/zero-extent section; mode
   permutations that need packing and those that do not; missing input blocks;
   structure report counts/work.
4. **S3 — replay, dense reference and bitwise reproducibility.**
   `block_sparse/mod.rs` buffer/scratch validation and reusable plan state,
   `tests/block_sparse.rs`. Reuse a plan on new buffers and scalars; validate
   lengths/scratch before writes; check warm replay allocation (including
   alternating child plans/staging). Reference tests against densified
   `binary::contract_into` for fixed-seed integer-valued abelian-like and
   random patterns, all four dtypes (f32/f64/c32/c64), pruning and inferred D,
   empty D, zero extent, layouts above, and nontrivial beta. Assert exact bit
   patterns across widths 1 and >1 with non-integer data for the **same
   lowering**; this is the slice that produces the width-independent bitwise
   guarantee.
5. **S4 — diagnostic benchmark and documentation.** Add
   `benches/issue81_block_sparse.rs` and its crate `Cargo.toml` target, plan
   rustdoc/runnable examples, cuTENSOR mapping verification against
   `cutensor.h`, and a `docs/worklogs/` entry. Report cold prepare separately
   from warm replay (pack/unpack, beta-only work, dispatch, allocations,
   structure counters, explicit 1T baseline); several U(1)-like sizes with
   mergeable and ragged cases; compare dense contraction and
   permute-then-one-GEMM-per-coupled-block baselines with equivalent output
   semantics.

## 4. Risks and open questions

- **Bitwise reproducibility vs wave splitting / K merging.** Fixed per-D
  accumulation order and width-independent child execution give bitwise-equal
  results across thread counts for one lowering. Changing the lowering itself
  (merged K GEMM vs several wave GEMMs, or forced `Fused` vs per-job) changes
  rounding. The promise must be scoped per lowering; the plan's merge decision
  must not depend on thread count, and the structure report should record it
  so tests and callers know which arithmetic order they got. Existing
  `GroupedPlan` docs already distinguish exact integer agreement from rounding
  between routes (`grouped.rs:268-275`).
- **Join-not-scan evidence.** Counting candidate visits must count bucket
  probes/hash lookups and rejected join candidates *before* D filtering; else
  a test can pass while scanning all pairs for a tiny D. The counter belongs
  behind a test-only or internal diagnostic path, with a sparse planted-match
  case and a no-match case.
- **cuTENSOR naming/parity.** #81 says follow the data model, not exact symbol
  names; the issue itself flags that signatures/alignment were partly read
  from summaries. Verify against `cutensor.h` before documenting field/call
  mappings; do not mirror a name or alignment parameter that is unverified.
- **Tensions with maintainer decision and downstream requests.** Maintainer
  approved option (a): D is supplied and `prepare` never infers or enlarges it.
  Ryo-wtnb11's notes and tcontract-rs#211 ask for per-pair scalar coefficients
  (`alpha_index`), uninitialized-output-with-gaps APIs, and conjugation;
  these are outside the approved initialized in-place surface and must not be
  slipped into `BlockSparsePlan` without a new decision. The maintainer did
  adopt touched-element footprint disjointness, strong-zero `beta`, and
  default K merging when a D block's contracted sections share stride/tile
  order (stricter than #81's "optional optimization"); the plan follows those
  decisions and keeps ragged waves as fallback. Sharing a plan across threads
  requires confirming `BlockSparsePlan` (wrapping `GroupedPlan`, which has a
  `Mutex<LaneCache>`) is `Send + Sync` and that caller-supplied scratch keeps
  warm replay allocation-free without adding a second data store.
