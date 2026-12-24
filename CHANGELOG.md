# Changelog

All notable changes to the cpueinsum crates are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
`cpueinsum` and `cpueinsum-blas` are released together on one version line; the
other members (`cpueinsum-bench`, `cpueinsum-capi`, `cpueinsum-replay`) are
private and keep their own versions. Releases before 0.19.0 are recorded in the
release commits and their tags (`git tag -l 'cpueinsum-v*'`).

## [Unreleased]

### Changed

- `GroupedExecution::Auto`: the fitted `gain_margin`s of the shipped i9-13900HX
  rows now minimise measured routing regret instead of equalling the median
  timing error, so `Auto` leaves the per-job route for `Fused` less often
  (never for `f64`) and takes strided runs more readily
  (tensor4all/cpueinsum-rs#80).

### Fixed

- Eliminate per-call block-traversal allocations in `BlockSparseRun::execute`
  and per-call parallel lane bookkeeping allocations in
  `GroupedPlan::execute_into` / `execute_into_accum`: block traversals are
  prepared once and walked iteratively with constant stack space, and
  uncontended warm parallel lane dispatch reuses cached lane-slot tables via
  `fork_sized_slots` instead of allocating fresh `Vec`/`Mutex` state on each
  call (tensor4all/cpueinsum-rs#81).

## [0.21.0] - 2026-12-20

Released together: `cpueinsum` 0.21.0 and `cpueinsum-blas` 0.21.0, on the
tcontract 0.23.0 / tcontract-exec 0.18.0 train (`threadteam` 0.7.4, `colmat`
0.37.0, `strided` 0.19.0).

### Added

- Grouped GEMM execution controls and prepare-time summary (`GroupedExecution`,
  `GroupedSummary`): force `Fused` or `PerJob` placement while `Auto` stays on
  the legacy route, with forced-route documentation, refusal tests, and bitwise
  route agreement tests (#118, #119).
- Structural block-sparse binary contraction preparation in
  `cpueinsum::block_sparse` (`BlockSparsePlan`, `contracted_pattern`,
  `BlockSparseContractError`, and `Error::BlockSparseDesc` /
  `Error::BlockSparseContract`) backed by `t4a-desc` 0.1.1 (#122).

### Changed — dependencies: the threadteam 0.7 / colmat 0.37 / strided 0.19 train

- `cpueinsum` and `cpueinsum-blas` bump `0.20.0` -> `0.21.0`, and the
  `[workspace.dependencies]` `cpueinsum` entry updates to `0.21.0`.
- `tcontract` moves `0.22.0` -> `0.23.0`, `tcontract-exec` moves `0.17.0` ->
  `0.18.0`, and `tcontract-kernel` moves `0.18.0` -> `0.18.1`; `t4a-desc` moves
  `0.1.0` -> `0.1.1`. That train requires `threadteam` `^0.7`, `colmat` `^0.37.0`
  and `strided-*` `^0.19.0` (tensor4all/tcontract-rs#271), so the workspace moves
  `threadteam` `0.6.0` -> `0.7.4` and `strided-basic` / `strided-view` `0.18.0` ->
  `0.19.0`, and the lock resolves one `threadteam` 0.7.4, one `colmat` 0.37.0 and
  one strided 0.19 train (#123).
- The private `tcontract-capi` git dependency moves to the `v0.23.0` tag (rev
  `c773b3c0640d`), and the `[patch."https://github.com/tensor4all/tcontract-rs.git"]`
  block follows to `tcontract` 0.23.0 / `tcontract-exec` 0.18.0 /
  `tcontract-kernel` 0.18.1.
- The two grouped-GEMM benches swap the removed `PoolBuilder::pin_participants(false)`
  for threadteam 0.7's equivalent `PoolBuilder::proc_bind(&[ProcBind::Unpinned])`.

### Fixed

- Set a 10s `acquire_timeout` on the `cpueinsum-replay` test `threadteam` pool
  (#117).

## [0.20.0] - 2026-12-12

Released together: `cpueinsum` 0.20.0 and `cpueinsum-blas` 0.20.0, on the
tcontract 0.22.0 / tcontract-exec 0.17.0 train (`colmat` 0.36.0).

### Changed — dependencies: the colmat 0.36 train

- `tcontract` moves `0.21.0` -> `0.22.0` and `tcontract-exec` moves
  `0.16.0` -> `0.17.0`; `tcontract-kernel` stays `0.18.0` (it does not depend on
  `colmat`). Both moved releases require `colmat` `^0.36.0`, so `colmat` moves
  `0.35.0` -> `0.36.0` (tensor4all/tcontract-rs#259). The point of the move is
  one `colmat` and one `tcontract-exec` identity in a consumer's graph:
  `cargo tree --workspace -i colmat`, `cargo tree --workspace -i tcontract`, and
  `cargo tree --workspace -i tcontract-exec` each show one version here, so
  downstream `tenferro-rs` can adopt `tlinalg` 0.16.0 (`colmat` `^0.36.0`,
  `tcontract-exec` `^0.17.0`) alongside `cpueinsum` 0.20.0.
- The private `tcontract-capi` git dependency moves to the `v0.22.0` tag
  (rev `22d802d3f6eb`, commit `22d802d3f6ebc779b0a158e6fde965efa866ba49`), and
  the `[patch."https://github.com/tensor4all/tcontract-rs.git"]` block follows
  to `tcontract` 0.22.0 / `tcontract-exec` 0.17.0 / `tcontract-kernel` 0.18.0,
  so the registry releases stay the only copies of those crates in the graph and
  `Exec` stays one type at the C API boundary.
- No source change: `tcontract` 0.22.0 / `tcontract-exec` 0.17.0 carry no `src/`
  change over 0.21.0 / 0.16.0. The versions here are a minor bump (`0.19.0` ->
  `0.20.0`) regardless, because `cpueinsum` re-exports `tcontract-exec`'s types
  (`Exec`, `Workspace`, `WorkspaceReq`, `BatchStrategy`, `BatchQuery`,
  `BatchPolicy`, `BatchDecision`, `WorkModel`, `Pool`, `ArenaProvider`,
  `WorkspaceProvider`) and takes them in its public API, so a caller that names
  `tcontract-exec` itself must resolve the same release: the moved `Exec` type
  identity is a breaking change for that caller.

## [0.19.0] - 2026-12-11

Released together: `cpueinsum` 0.19.0 and `cpueinsum-blas` 0.19.0, on the
tcontract 0.21.0 / tcontract-exec 0.16.0 train (`colmat` 0.35.0).

### Changed — dependencies: the colmat 0.35 train

- `tcontract` moves `0.20.0` -> `0.21.0` and `tcontract-exec` moves
  `0.15.0` -> `0.16.0`; `tcontract-kernel` stays `0.18.0` (it does not depend on
  `colmat`). Both moved releases require `colmat` `^0.35.0`, so `colmat` moves
  `0.34.0` -> `0.35.0` (with `colmat-traits` `0.25.0` -> `0.26.0`) and
  `threadteam` resolves `0.6.0` -> `0.6.1` (tensor4all/tcontract-rs#251). The
  point of the move is one `colmat` identity in a consumer's graph:
  `cargo tree -i colmat` and `cargo tree -i tcontract-exec` each show exactly
  one version here, so tenferro-rs can repin to `colmat` 0.35.0 while still
  depending on this crate.
- The private `tcontract-capi` git dependency moves to the `v0.21.0` tag
  (rev `d756a213d475`), and the `[patch."https://github.com/tensor4all/tcontract-rs.git"]`
  block follows to `tcontract` 0.21.0 / `tcontract-exec` 0.16.0, so the registry
  releases stay the only copies of those crates in the graph and `Exec` is one
  type at the C API boundary.
- No source change: 0.21.0 / 0.16.0 are version bumps over 0.20.0 / 0.15.0 with
  no `src/` change. The versions here are a minor bump regardless, because
  `cpueinsum` re-exports tcontract-exec's types (`Exec`, `Workspace`,
  `WorkspaceReq`, `BatchStrategy`, `BatchQuery`, `BatchPolicy`,
  `BatchDecision`, `WorkModel`, `Pool`, `ArenaProvider`, `WorkspaceProvider`)
  and takes them in its public API, so a caller that names `tcontract-exec`
  itself must resolve the same release: the moved type is a breaking change for
  that caller.
