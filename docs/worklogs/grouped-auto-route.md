# Grouped Auto: lane placement vs. kernel selection

`BatchStrategy::Auto` already selects work-weighted lanes for per-job groups without batched strided runs when the call pays for more than one thread (`GroupedPlan::lane_decision`). The fixed-input test `a_dominant_job_gets_a_wide_lane` assigns 15 slots to the dominant job and one slot to the lane holding the other 15 jobs. The child backend can use fewer threads than its lane grants. This is the existing behavior relevant to [#46](https://github.com/tensor4all/cpueinsum-rs/issues/46), not a fused-route decision.

[#80](https://github.com/tensor4all/cpueinsum-rs/issues/80) tracks a separate prepare-time choice of kernel route. Since #118, `GroupedOptions::with_execution` exposes three routes over the pinned `tcontract` 0.22.0:

- `Auto` (default): the per-job route, or per strided run when enabled. This stays the behaviour on every host class until a fitted row exists for that class.
- `PerJob`: forces the per-job route and plans no strided run.
- `Fused`: one `tcontract::FusedGemmPlan` for the whole batch. It requires identity ops, built-in children and a config without `partition`; anything else is refused at plan construction with a typed error, so before any output write.

The forced routes are tested without fits: refusals are pinned to their typed errors, and on integer-valued fixtures all routes agree bit for bit with each other and equal the exact reference (`grouped::tests`). Without a corpus-backed fit, Auto must keep the per-job fallback instead of guessing from the lane-placement model. The `GroupedSummary` recorded at preparation is the input a fitted selection will read.

The route campaign did not produce accepted timings for fitting: the M4 Max leg was inconclusive and the [Xeon 9242 outcome](https://github.com/tensor4all/cpueinsum-benchmark/pull/24) records an A/A gate failure and leaves the run data uncommitted. Neither a fitted route choice nor a corpus regret claim is supported by those results.
