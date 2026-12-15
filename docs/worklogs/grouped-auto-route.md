# Grouped Auto: lane placement vs. kernel selection

`BatchStrategy::Auto` already selects work-weighted lanes for per-job groups without batched strided runs when the call pays for more than one thread (`GroupedPlan::lane_decision`). The fixed-input test `a_dominant_job_gets_a_wide_lane` assigns 15 slots to the dominant job and one slot to the lane holding the other 15 jobs. The child backend can use fewer threads than its lane grants. This is the existing behavior relevant to [#46](https://github.com/tensor4all/cpueinsum-rs/issues/46), not a fused-route decision.

[#80](https://github.com/tensor4all/cpueinsum-rs/issues/80) tracks a separate prepare-time choice of kernel route. The pinned `tcontract` 0.22.0 exposes `FusedGemmPlan`, but `GroupedPlan` does not yet expose it. A forced fused route can be developed and tested independently of fits; unsupported forcings must be refused before any output write. Without a corpus-backed fit, Auto must retain the per-job fallback, not guess from the lane-placement model.

The route campaign did not produce accepted timings for fitting: the M4 Max leg was inconclusive and the [Xeon 9242 outcome](https://github.com/tensor4all/cpueinsum-benchmark/pull/24) records an A/A gate failure and leaves the run data uncommitted. Neither a fitted route choice nor a corpus regret claim is supported by those results.
