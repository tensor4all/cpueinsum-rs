# Block-sparse workspace design (#81, S2)

This records the workspace and placement design for block-sparse binary
contraction, following the maintainer decision on tensor4all/cpueinsum-rs#81
(2026-12-17 and the later revisit of the scratch API). It supersedes the
caller-owned `Scratch<T>` sketch in `block-sparse-contraction-81.md` §2.

## 1. Structure and per-run state

`BlockSparsePlan<T>` stays shareable, immutable and structure-only: the sparse
join, canonical per-D pair order, K-merge vs. ragged-wave lowering, packed
layouts, scratch layout, and the reusable `GroupedPlan` children. It stores no
buffers and no execution token, and its structure report is independent of the
thread count.

Per-run state lives in `BlockSparseRun`, minted by

```rust
let mut run = plan.bind(exec, BlockSparseStorage::Caller(&mut scratch))?;
run.execute(alpha, a, b, beta, cd)?;
```

`bind` consumes an `Exec` bundle (a reborrow works for a shorter session) and
stores its token, policy, workspace provider and scratch. `execute` borrows the
three operand buffers only for the call. Rebinding is required after a change
of Team, width, policy, placement or plan.

## 2. Storage for each lifetime

| Lifetime | Storage |
| --- | --- |
| Serial or plain Pool | `BlockSparseStorage::Caller(&mut [T])`: the caller's initialized slice, no locality guarantee. |
| Packed sparse A/B, staged D, merged-K operands | On a persistent Team, `BlockSparseStorage::TeamLocal { max_mapped_bytes }`: the run owns `threadteam::PlacedBytes` allocated by `TeamExec::allocate_placed` (threadteam-rs#135, shipped in threadteam 0.7.4), whose pages are first-written by the placed members. |
| GEMM-private scratch and shared kernel panels | Still owned by the existing `Exec` workspace provider and tcontract (tensor4all/tcontract-rs#239 and threadteam-rs#103); this design does not add a second workspace. |

On the Team path `bind` opens a single team scope, checks `has_workspace()`,
derives the actual places from `t.places()`, splits them into maximal contiguous
runs of one node, requests the exact byte size on the first run and `0`-byte
idle shares on any remaining runs (so an interleaved placement such as
`[A, B, A, B]` is split into four single-node shares and accepted with scratch
allocated on the first run only, rather than letting a share cross nodes), calls
`allocate_placed`, and rebuilds the `Exec` bundle with `Exec::from_token`.
Missing Team/workspace, unknown node, unsupported platform, cap overflow and
mapping failures are typed errors; there is no silent fallback to another route.

## 3. Layout and ownership

The canonical operands of one contraction are packed as column-major matrices
in this axis order, with batch (shared free) labels outermost:

- A: `[M axes, K axes, batch axes]`, each batch slice an `M x K` matrix;
- B: `[K axes, N axes, batch axes]`, each batch slice a `K x N` matrix;
- D: `[M axes, N axes, batch axes]`, each batch slice an `M x N` matrix.

A block whose physical strides already equal this packed layout is read or
written in place at its descriptor offset. Every other referenced input block
is packed once per `execute` into the run scratch. A destination block that is
not addressable this way is staged in disjoint scratch, gathered from unscaled
C only when `beta != 0`, and scattered back after all waves, leaving padding and
out-of-pattern elements untouched. `beta = 0` never reads C, including during
staging; unreachable D blocks receive `beta * C` (explicit zero for
`beta = 0`) directly on their touched elements.

A destination block whose pairs have equal positive contracted extent and no
batch mode is merged along K into one GEMM by packing its canonical merged
operands in the run scratch; other destinations use ordered wave traversal,
wave 0 applying `beta` and later waves `1`. Both keep the fixed per-D
accumulation order and use the existing `GroupedPlan` / grouped-GEMM route.

## 4. Scope of the first implementation (caller-only milestone)

The first PR implements this API and the `Caller` route end to end, and the
`TeamLocal` allocation path through `threadteam 0.7.4` on Linux. Per-owner
partitioning of waves across NUMA node groups (design §3 items 2–5 of the
maintainer comment), direct general strided views (`lda/ldb/ldc` and per-job
N/T admission in `GroupedPlan`), and NUMA residency measurement wait for the
tcontract-rs#239 integration and S3. Until then `TeamLocal` allocates one
placed buffer on one contiguous node run and executes all groups on the bound
Exec; placement is not pinned per owner. The structure report names the
lowering, pair count, wave count, packed bytes, jobs and estimated work per
wave so the deferred placement work can build on the same plan.
