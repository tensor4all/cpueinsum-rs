<!-- unified contribution policy: ../../docs/contributing/rust-repositories.md in tensor4all/tensor4all-meta -->
# Contributing to cpueinsum-rs

The rules that apply to every Rust repository in `tensor4all` are in one place:
**[tensor4all-meta · docs/contributing/rust-repositories.md](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/contributing/rust-repositories.md)**.
Read that first — it covers the issue-first workflow, what a pull request body has to contain, red-first tests, the
gates every repository runs, the review requirement, and the version policy.

This file only records what is specific to `cpueinsum-rs`:

## Local facts

- **MSRV**: `rust-version = "1.89"` in the workspace `Cargo.toml`, inherited by every crate
  (`rust-version.workspace = true`). The `msrv` job builds `cargo build --profile ci --workspace --all-targets` on `1.89.0`; every
  other Rust job uses `stable`.
- **Feature combinations CI builds**: the `dtype-*` family. Every workspace-wide lane builds the default set (all
  four), and a `trim` job (`.github/scripts/check-dtype-trim.sh`) builds scratch consumers outside the workspace
  that depend on `cpueinsum` or `cpueinsum-blas` only with `default-features = false` and `dtype-f64`, and with
  `dtype-c64`, then asserts from `cargo tree` that `cpueinsum`, `tcontract` and `tcontract-kernel` select only the
  requested family (plus `dtype-f64` under `dtype-c64` in the two tcontract crates, which imply it), that no
  package enables an f32/c32 feature, and that no `*-f32`/`*-c32` package is in the graph outside `colmat`
  (whose `t4a-gemm`/`nano-gemm` dependencies still pull all four GEMM families: a warning until colmat gates them);
  the lanes otherwise differ by profile and operating system: `cargo test --profile ci --workspace`
  (`[profile.ci]`, which inherits `test`, so `debug-assertions` stay on) and `cargo test --release --workspace` on
  Linux. `cpueinsum-blas`'s tests link a provider: the system OpenBLAS on Linux
  (installed by the workflow, because `openblas-src`'s `system` feature needs `libopenblas-dev`) and Accelerate on
  macOS. `cpueinsum` itself needs no C toolchain.
- **Platforms claimed**: `ubuntu-latest` and `macos-latest` for `clippy` and `test`. `ubuntu-latest` runs them on every
  PR; macOS is validated nightly, and on demand via `workflow_dispatch`, not per PR: The `schedule` trigger of `ci.yml` (and `workflow_dispatch`) adds the macOS rows; they are not run per PR, because macOS runners are costly and limited to five concurrent jobs across the organization. A failing scheduled run files an issue. `fmt`, `deny`,
  `test-release`, `overhead` and `msrv` run on `ubuntu-latest` only.
- **Local gate**:

  ```sh
  sudo apt-get update && sudo apt-get install -y libopenblas-dev   # Linux only; macOS links Accelerate
  cargo test --profile ci --workspace
  ```

  The trimmed graph is cheap to check locally (the build and tree need no provider; the test
  uses the OpenBLAS installed above). A scratch consumer outside this workspace is what CI uses, because the
  other members request `dtype-all` and would otherwise mask the trim:

  ```sh
  cargo build -p cpueinsum --no-default-features --features dtype-f64
  cargo build -p cpueinsum-blas --no-default-features --features dtype-f64
  cargo tree -e features -i cpueinsum -p cpueinsum-blas --no-default-features --features dtype-f64
  cargo test --profile ci -p cpueinsum --no-default-features --features dtype-f64 --lib --tests
  cargo test --profile ci -p cpueinsum-blas --no-default-features --features dtype-f64
  cargo clippy -p cpueinsum -p cpueinsum-blas --no-default-features --features dtype-f64 --all-targets
  ```

  The tree command must name `cpueinsum feature "dtype-f64"` and no other `dtype-*`. The full check CI runs
  (scratch consumers, `tcontract`/`tcontract-kernel` and the f32/c32 package scan) is one script:

  ```sh
  .github/scripts/check-dtype-trim.sh                # dtype-f64 and dtype-c64; add --build to build them too
  .github/scripts/check-dtype-trim.sh dtype-f32 dtype-c32
  ```

  The install is the step people forget: `cpueinsum-blas`'s dev-dependencies link the system OpenBLAS through
  `openblas-src`'s `system` feature, and without it the workspace test fails with
  `unable to find library -lopenblas`. `cargo test -p cpueinsum` alone needs no C toolchain.

## Anything here that departs from the shared rules

Nothing departs from the rules in the shared page. This repository adds a `deny` lane (only `threadteam`, and the
vendor wrappers listed in `deny.toml`, may depend on `rayon`), a release-profile test lane, and the ratio-gated
`overhead_smoke` benchmarks.
