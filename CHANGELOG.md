# Changelog

All notable changes to the cpueinsum crates are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
`cpueinsum` and `cpueinsum-blas` are released together on one version line; the
other members (`cpueinsum-bench`, `cpueinsum-capi`, `cpueinsum-replay`) are
private and keep their own versions. Releases before 0.19.0 are recorded in the
release commits and their tags (`git tag -l 'cpueinsum-v*'`).

## [Unreleased]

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
