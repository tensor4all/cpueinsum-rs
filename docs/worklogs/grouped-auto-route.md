# Grouped Auto: lane placement vs. kernel selection

`BatchStrategy::Auto` selects work-weighted lanes for per-job groups without
batched strided runs when the call pays for more than one thread
(`GroupedPlan::lane_decision`). The fixed-input test
`a_dominant_job_gets_a_wide_lane` assigns 15 slots to the dominant job and one
slot to the lane holding the other 15 jobs. The child backend can use fewer
threads than its lane grants. This is the lane-placement behaviour relevant to
[#46](https://github.com/tensor4all/cpueinsum-rs/issues/46), separate from
kernel-route selection.

## Kernel routes (#80)

`GroupedOptions::with_execution` exposes four kernel routes over the pinned
`tcontract` 0.23.0 and `t4a-desc` 0.1.1:

- `Auto` (default): decides the kernel route **once at prepare time** from
  `GroupedSummary` and the offline-fitted `t4a-cost` row (`RouteTableRow` in
  `crates/cpueinsum/src/grouped/route_select.rs`) for the host's
  `t4a_cost::CpuClass` and `DType`, evaluated at
  `GroupedOptions::expected_width` (or the row's `default_width`). A candidate
  route (`Fused` or `StridedRuns`) must be eligible for the plan and beat
  `PerJob` by more than its `ItemFit::gain_margin`. The decision is stored in
  `GroupedPlan::selected_execution()`; execution never re-decides. With no
  fitted row for the host class, `Auto` keeps the historical per-job fallback
  (or batched strided runs when `with_strided_runs(true)` is set).
- `PerJob`: forces the per-job route and plans no strided run.
- `StridedRuns`: forces the batched strided-run route (#78). Refused at
  preparation with `GroupedError::StridedRunsUnavailable` when the batch forms
  no batched strided run, before any output write.
- `Fused`: one `tcontract::FusedGemmPlan` for the whole batch. For
  `GroupedGemmJob` plans it requires identity ops (use
  `GroupedPlan::from_gemm_batch` for BLAS `N`/`T`/`C` ops and arbitrary
  `lda`/`ldb`/`ldc`), built-in children (not `from_prepared_with` or
  `from_gemm_batch_with`) and a `PlanConfig` without `partition`; anything else
  is refused at preparation with a typed error, before any output write.

## How to refit `FITTED_ROWS`

1. Run an A/A-gated corpus campaign (`tensor4all/cpueinsum-benchmark#18`) on an
   exclusive host with performance governor and boost off, using
   `cpueinsum-replay run` with `--rows per_job,strided_runs,fused,auto` across
   widths (e.g. 1, 4, 8, full host width) and `cpueinsum-replay verify` on the
   same grid.
2. Export the accepted timed CSVs to `cpueinsum-replay-export/1` JSON:
   ```sh
   cpueinsum-replay export \
       --corpus-dir <corpus-dir> \
       --host-class <host-label> \
       --campaign-commit <sha> \
       --out export-<host>.json \
       run-*.csv
   ```
3. Fit the `t4a-cost` rows, inspect the regret distribution and any call with
   >10% regret against the best fixed route, and emit the Rust `RouteTableRow`
   entries with provenance:
   ```sh
   python3 benchmarks/issue80/fit_routes.py \
       --vendor <vendor_id> --family <family> --model <model> --cpus <cpus> \
       --default-width <w> --emit-rust \
       export-<host>.json
   ```
4. Check the emitted rows (including `corpus_digest`, `campaign_commit`, and
   `host`) into `FITTED_ROWS` in
   `crates/cpueinsum/src/grouped/route_select.rs`, and record the regret table
   and >10% calls in the PR.

## Why `FITTED_ROWS` is currently empty

The route campaign (`tensor4all/cpueinsum-benchmark#18`) did not produce
accepted timings for fitting: the M4 Max leg was inconclusive and the
[Xeon 9242 outcome](https://github.com/tensor4all/cpueinsum-benchmark/pull/24)
records an A/A gate failure and leaves the run data uncommitted. Without
accepted timings from an exclusive, performance-governor, boost-off host, no
fitted row is checked in and no corpus regret claim is made. The selector logic,
width dependence, margin guard, eligibility rules, and fallback path are pinned
by deterministic unit tests in `crates/cpueinsum/src/grouped/tests.rs`.
