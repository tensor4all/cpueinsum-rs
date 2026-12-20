# 2026-12-20: block-sparse binary contraction diagnostic (#81, S4)

## Change

Issue #81's CPU block-sparse lowering, `BlockSparsePlan::prepare` / `bind` /
`execute`, lowered to the existing `GroupedPlan` grouped-GEMM route. The
descriptor types live in `t4a-desc` 0.1.1 (`BlockSparseDesc`, cuTENSOR's
block-sparse data model); cpueinsum validates mode labels and shared section
extents, enumerates pairs with a hash join on contracted coordinates, and picks
per destination block either one merged-K GEMM or ordered accumulation waves.
The public surface and cuTENSOR call mapping are documented in
`crates/cpueinsum/src/block_sparse.rs`; the workspace design is
`docs/design/block-sparse-workspace-81.md`.

## Diagnostic benchmark

`crates/cpueinsum/benches/issue81_block_sparse.rs` constructs U(1)-like
patterns with `q = 4` charges and `m = 2` sections per charge, so each D block
matches `m = 2` A/B pairs. Equal positive K tiles merge into one GEMM
(`merged-*`); alternating K extents (`block` and `block / 2`) take two ordered
waves (`ragged-*`). It verifies the sparse result against the dense `BinaryPlan`
contraction on the same problem before timing, and reports cold prepare
separately from warm replay.

Host: Apple M5 Max (18 cores), macOS arm64 (Darwin 25.6.0), release profile,
single benchmark process at a time, unpinned, explicit serial `Exec` for the
1-thread baseline. Times below are median ns per call over 7 reps; the dense
column is a prepared `BinaryPlan` executing the densified problem.

| case | blocks A/B/D | pairs | waves | scratch bytes | sparse prepare ns | dense prepare ns | sparse ns (1T) | dense ns (1T) | dense/sparse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| merged-8 | 8/8/4 | 8 | 1 | 8192 | 19750 | 667 | 1741 | 5338 | 3.07 |
| merged-16 | 8/8/4 | 8 | 1 | 32768 | 14958 | 583 | 3244 | 15123 | 4.66 |
| merged-24 | 8/8/4 | 8 | 1 | 73728 | 6458 | 375 | 6792 | 27433 | 4.04 |
| ragged-16 | 8/8/4 | 8 | 2 | 0 | 5792 | 333 | 2166 | 8816 | 4.07 |
| ragged-24 | 8/8/4 | 8 | 2 | 0 | 5750 | 333 | 4099 | 20352 | 4.96 |

A 2-thread pool run (`-- 2 5`) gave the same numbers within noise (the small
merged tiles stay on the serial child under `Auto`), so the 1-thread column is
the recorded baseline. The ragged cases need no scratch because their blocks
are already packed in the required axis order and waves write directly; the
merged cases allocate scratch for the concatenated merged operands.

Reproduce with:

```bash
cargo bench --offline -p cpueinsum --bench issue81_block_sparse -- 1 7
```

## Deferred

Per-job `lda/ldb/ldc` and per-job N/T admission into `GroupedPlan`
(tensor4all/tcontract-rs#239) would let direct strided views avoid packing;
this PR packs any non-canonical operand. Per-owner NUMA wave partitioning and
stationary-owner scheduling on `TeamLocal`, the GPU/cuTENSOR backend, and
conjugation remain out of scope of this PR.
