# Scoped plan for block-sparse binary contraction (#81)

Status: planning audit at cpueinsum `12154778f41d`. No implementation yet. This
plan follows the maintainer decision of 2026-12-17 on
tensor4all/cpueinsum-rs#81 (option (a) of the proposed surface): the caller
supplies D to `prepare`, the plan never infers or enlarges D, and a separate
`contracted_pattern` helper returns the deduplicated union of matched output
coordinates in lexicographic order. The checked `BlockSparseDesc` lands in
`t4a-desc` first; cpueinsum then consumes it. Release/dependency sequencing
follows tensor4all/tensor4all-meta#124; no publication is authorized here. Design
context is tensor4all/tensor4all-meta `docs/design/symmetric-tensors-and-symtn.md`
§3.1 (and its open question 5, which #81 settles): this is the abelian path,
where sections are only extents and no sector type is needed.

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
  jobs on work-weighted lanes (`grouped.rs:180-206`,
  `grouped/placement.rs:161`); forced `Fused` is the `compact_batch`
  (`grouped.rs:2685`) path into `tcontract::FusedGemmPlan`
  (`grouped.rs:1275-1290`). Each job writes its own output slice; a warm plan
  does not depend on thread count for a fixed route (`grouped.rs:195-199`,
  tested by `tests/grouped_placement.rs`). There is no test/benchmark for a
  sparse join, staging, K merging, repeated-destination waves or end-to-end
  sparse contraction.
- **Job descriptor (#209) and `t4a-desc` (checked against 0.1.0).** `t4a-desc`
  is the dependency-free device-neutral crate
  (`tcontract-rs/crates/t4a-desc/src/lib.rs:1-19`, pinned as
  `t4a-desc = "0.1.0"` in `Cargo.toml:34`). Its `gemm` module
  (`src/gemm.rs:15-20`) defines:
  - `GemmJob` (`gemm/job.rs:82-101`) with `a_offset`, `b_offset`, `c_offset`,
    `m`, `n`, `k`, `lda`, `ldb`, `ldc` — the full field set the issue asks
    about, with no per-job ops, scalar or `alpha`/`beta`;
  - `Trans` (`N`/`T`/`C`, `gemm/job.rs:21`) and `GemmOps { a, b }`
    (`gemm/job.rs:46`), the batch's `op(A)`/`op(B)` pair (cuBLAS's
    `transa_array`/`transb_array` collapsed to one value), held once per
    `GemmBatch`, not per job — there are no per-job `op_a`/`op_b` fields;
  - `GemmBatch` (`gemm/batch.rs:40`, constructed by `GemmBatch::new` `:183`):
    `new(ScalarKind, GemmOps, Vec<GemmJob>)` validates once before any write,
    with `required_len` `:315`, `check_lens` `:345`, `check_fresh_cover`
    `:397`, `output_order` `:442`, `groups` `:462` and `runs` `:484`.
    `ScalarKind` and `GemmOps` are prepare-time; `alpha`/`beta` are execute
    arguments of the consuming plan, absent from the descriptor. Its overlap
    test rejects interleaved C intervals with `ldc > m` even when no element is
    shared (`gemm/batch.rs:183-270`).
  In cpueinsum, `GroupedGemmJob` has `lhs_offset`, `rhs_offset`, `out_offset`,
  `rows`, `contracted`, `cols` and none of `lda/ldb/ldc`, ops or scalars;
  `compact_batch` maps it to `GemmJob::compact` with `m = rows`, `n = cols`,
  `k = contracted` and identity N/N ops, and `ChildKey` currently sets compact
  `lda = max(rows,1)`, `ldb = max(contracted,1)`, `ldc = max(rows,1)` with one
  ops triple per plan (`grouped.rs:627-635`). Supporting read-in-place block
  views therefore needs the S2 grouped-admission seam below, or packing.
- **Where the block-sparse descriptor lives, and no sector type crosses it.**
  `t4a-desc` already reserves it as a sibling module of `gemm`
  (`t4a-desc/src/lib.rs:14-16`, `README.md:22-23`): a new
  `src/block_sparse.rs` (or `src/block_sparse/`) module exposing checked
  `BlockSparseDesc` and `BlockSparseError`, reusing `ScalarKind`. Its fields are
  only counts, section extents, block coordinates, element offsets and optional
  strides — no sector, charge or fusion-rule type is needed, and touched-element
  disjointness is computable from extents and strides alone. It belongs in
  `t4a-desc`, not cpueinsum, so a future GPU backend shares the same descriptor.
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
| §3 Matricization / packing | Jobs are compact only; `ChildKey` carries `lda/ldb/ldc` in anticipation (`grouped.rs:581-615`) but `GroupedGemmJob` has no strides/ops per job, `GroupedPlan` carries one ops triple for the whole plan, and `GemmBatch` rejects overlapping C intervals conservatively (`gemm/batch.rs:183-270`). | Detect matrix view (offset, leading dimension, N/T) where possible; pack each referenced input block once per execute call; stage/scatter non-addressable or interleaved-element-disjoint D blocks through disjoint scratch without unsafe, so `GemmBatch` sees disjoint C intervals; include layout and ops in child keys. Because N/T can differ per pair in one wave while `GemmBatch`/`GroupedPlan` hold one ops pair per batch, either extend grouped admission to per-job ops or split a wave by distinct `(N/T, N/T)` pairs (or pack transposed views to compact N); ops stay out of `t4a-desc`'s per-job fields. |
| §3 GEMM waves, fixed order | Strided runs batch different outputs; no repeated-destination waves or K merging. | Order-contribution waves (wave *w* = *w*-th pair per D; wave 0 applies `beta`, later `beta=1`) reusing prepared `GroupedPlan` children, no second GEMM engine. Default: merge a D block's tiles into one larger GEMM when both operands admit a common-stride larger K view in the same tile order (maintainer acceptance condition); waves remain the ragged fallback. Lowering choice independent of thread width. |
| §3 Structure report | `GroupedSummary` (`grouped.rs:338`) reports job work, not pairs/waves/packing. | `structure()`: pair count, wave count, packed bytes, jobs and estimated M×K×N work per wave (plus per-wave work to expose skewed later waves). |

### Chosen CPU lowering route

The CPU lowering reuses the existing `GroupedPlan` execution path and adds no
second GEMM engine: each wave (wave *w* holds the *w*-th contribution of every D
block) is admitted to the grouped path, as one `GroupedPlan` call if all its
jobs share ops or, because `GemmOps` is per batch in `t4a-desc` and per plan in
`GroupedPlan`, one call per distinct `(op_a, op_b)` pair in the wave (or one
call after packing transposed views to compact N). `BlockSparsePlan` owns only
structure; each wave is admitted to the existing grouped path. Today
`GroupedGemmJob`/`ChildKey` are compact and `GroupedPlan` carries one ops triple
per plan, so S2 adds the internal grouped-admission seam for per-job
`lda/ldb/ldc` and per-job `GemmOps` (or partitions by ops, or packs), and packs
a pair into compact scratch when a block is not a matrix view. Blocks that
cannot be read in place through `lda/ldb/ldc` are packed once per execute call;
D blocks whose physical C intervals overlap despite touched-element disjointness
are staged through disjoint scratch and scattered back, leaving padding/outside
elements untouched, and no `unsafe` is used. Typed scratch is caller-owned:
`Exec::workspace()` returns `Option<&dyn WorkspaceProvider>` (none on a serial
context) and the provider is sealed; its only methods lend tcontract's
internal byte workspaces (`with_worker`, `take_team`, `trim`), not typed `[T]`
packing/staging slices, while cpueinsum's existing typed scratch is the
caller's `Scratch<T>` (`EinsumPlan::execute_into`). S2 therefore takes a
caller-supplied `&mut Scratch<T>` (preferred in the maintainer note on PR #120;
the exact surface, `execute_with_scratch` or a scratch argument on `execute`,
is settled before S2 implementation) so the plan stores no buffers or
executors and warm replay allocates nothing; if the approved `execute`
signature is kept unchanged, packing/staging allocates per call as a fallback.
Default K merging coalesces a D block's contracted tiles into one larger GEMM
only when both operands admit the common-stride larger K view; otherwise the
ordered waves remain. The merge-vs-wave lowering is fixed at prepare time and
independent of thread count.

## 3. Ordered implementation slices

Each slice is sized for one PR; tests listed are the issue #81 acceptance tests
each slice can actually run.

1. **S0 — `t4a-desc` descriptor (upstream tcontract-rs PR).** Add checked
   `BlockSparseDesc`/`BlockSparseError` as a `gemm` sibling in
   `tcontract-rs/crates/t4a-desc/src/block_sparse.rs` (plus `lib.rs` module
   export) with rustdoc, runnable example, and the cuTENSOR field-mapping
   table. Tests: duplicate block, out-of-range coordinate, out-of-range/
   overflowing offset or stride, footprint outside buffer, overlapping
   footprints, lowest offending index, and acceptance of interleaved windows
   of one sector. No cpueinsum change.
2. **S1 — cpueinsum descriptor consumption, segmentation and join.**
   Dependency bump (per meta#124 rules) in `Cargo.toml`/`Cargo.lock`; new
   `crates/cpueinsum/src/block_sparse/mod.rs` and
   `crates/cpueinsum/src/block_sparse/join.rs`, module/export wiring in
   `crates/cpueinsum/src/lib.rs` and error variant in
   `crates/cpueinsum/src/error.rs`. Validate mode-label/segmentation
   compatibility (identical section extents for shared modes) with a typed
   mismatch error; implement the contracted-coordinate hash join, D lookup,
   canonical order and `contracted_pattern`. Tests: segmentation mismatch;
   duplicate/range/overlap errors surfaced through cpueinsum; join-not-scan
   visit bound `O(n_A + n_B + matches)` including no-match and D-filtered
   candidates counted before filtration; explicit pruning and helper-derived
   patterns (enumeration-level checks against hand lists). `prepare` never
   grows D.
3. **S2 — lowering, waves and in-place execution.** New
   `crates/cpueinsum/src/block_sparse/matricize.rs` and
   `crates/cpueinsum/src/block_sparse/lower.rs`; grouped admission/child-key
   extensions in `crates/cpueinsum/src/grouped.rs`; public
   `BlockSparsePlan::{prepare,execute,structure}` in `block_sparse/mod.rs`.
   Pack each reused input block once per execute call; direct views in place;
   stage/scatter D blocks whose physical C intervals overlap (GemmBatch
   rejects them conservatively) through disjoint scratch rather than unsafe;
   handle mixed N/T jobs in a wave by per-job ops admission, splitting the wave
   by ops pair, or packing transposed views to compact N; merge K by default for
   common-stride tiles and emit ordered waves for ragged cases; reuse prepared
   `GroupedPlan` children; fixed accumulation order; take packing/staging
   scratch from a caller-supplied `Scratch<T>` (no typed scratch lease exists on
   `Exec`'s sealed workspace provider). Tests: one merged
   job for mergeable D and multiple ordered waves for ragged D; in-place `D=C`
   with nontrivial `beta`; unreachable D gets `beta·C`; `beta=0` with NaN
   sentinel in C neither reads C nor propagates; out-of-pattern/padding
   untouched; `alpha=0`/zero-extent section; mode permutations that need
   packing and those that do not; missing input blocks; structure report
   counts/work.
4. **S3 — replay, dense reference and bitwise reproducibility.**
   `crates/cpueinsum/src/block_sparse/mod.rs` buffer/scratch validation and
   reusable plan state, plus `crates/cpueinsum/tests/block_sparse.rs`. Reuse a
   plan on new buffers and scalars; validate lengths/scratch before writes;
   check warm replay allocation (including alternating child plans/staging).
   Reference tests against densified `binary::contract_into` for fixed-seed
   integer-valued abelian-like and random patterns, all four dtypes
   (f32/f64/c32/c64), pruning and inferred D, empty D, zero extent, layouts
   above, and nontrivial beta. Assert exact bit
   patterns across widths 1 and >1 with non-integer data for the **same
   lowering**; this is the slice that produces the width-independent bitwise
   guarantee.
5. **S4 — diagnostic benchmark and documentation.** Add
   `crates/cpueinsum/benches/issue81_block_sparse.rs` and its target in
   `crates/cpueinsum/Cargo.toml`, plan rustdoc/runnable examples, cuTENSOR
   mapping verification against `cutensor.h`, and a `docs/worklogs/` entry.
   Report cold prepare separately from warm replay (pack/unpack, beta-only
   work, dispatch, allocations, structure counters, explicit 1T baseline);
   several U(1)-like sizes with mergeable and ragged cases; compare dense
   contraction and permute-then-one-GEMM-per-coupled-block baselines with
   equivalent output semantics.

## 4. Explicitly out of scope

- The GPU backend that calls cuTENSOR; keep `BlockSparseDesc` convertible 1:1
  for it.
- Non-abelian contractions and recoupling; they need recoupling first and stay
  at the grouped-GEMM level.
- Sector, charge or fusion-rule types in the API (a section is only an
  extent), and fusion-rule/strided symmetry machinery.
- Conjugation, contractions over more than two operands, block-pattern
  inference inside `BlockSparsePlan` (the caller supplies D; the separate
  `contracted_pattern` helper stays pure), and AD rules.
- Per-pair scalar coefficients (`alpha_index`), uninitialized-output-with-gaps
  APIs, alignment-requirement parameters, and publication/release work.

## 5. Risks and open questions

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
  decisions and keeps ragged waves as fallback. **Scratch API decision.**
  `Exec`'s `WorkspaceProvider` is sealed and lends only tcontract's internal
  byte buffers, not typed packing/staging slices, so the approved
  `execute(..., exec)` signature cannot get allocation-free staging from it.
  The maintainer note on PR #120 prefers the caller-owned `Scratch<T>` route
  (an `execute_with_scratch` method or a scratch parameter on `execute`), with
  per-call staging allocations as the fallback if the original `execute`
  signature is kept; the exact surface is settled before S2 implementation and
  no implementation starts before that decision. Sharing a plan across threads
  requires confirming `BlockSparsePlan` (wrapping `GroupedPlan`, which has a
  `Mutex<LaneCache>`) is `Send + Sync` and that caller-supplied scratch keeps
  warm replay allocation-free without adding a second data store.
