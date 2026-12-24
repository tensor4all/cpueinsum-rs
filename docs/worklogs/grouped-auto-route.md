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
  `GroupedPlan::selected_execution()`; execution never re-decides. An explicit
  `with_strided_runs(true)` opt-in always selects batched strided runs when
  available; otherwise, with no fitted row for the host class and dtype — or
  when the effective width is not in `RouteTableRow::fitted_widths` — `Auto`
  keeps the historical per-job fallback.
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
   entries with provenance. The fitter first fits each route's timing parameters
   in log-error, then picks the `fused` / `strided_runs` `gain_margin` pair that
   minimises mean regret (ties keep the larger margin; `f64::INFINITY` means the
   route is never taken). It prints the in-sample regret, the 5-fold held-out
   regret (folds split by call id) and the regret of always using `per_job`:
   ```sh
   python3 benchmarks/issue80/fit_routes.py \
       --vendor <vendor_id> --family <family> --model <model> --cpus <cpus> \
       --host-mhz <MHz> --nproc <logical-cpus> --default-width <w> --emit-rust \
       export-<host>.json
   ```
   The fitter prints the provenance line it puts into each row
   (`host`, `cpu_mhz`, `nproc`, `corpus_digest`, `campaign_commit`) and, for
   every call with >10% regret, the forced routes that had an `ok` timed row at
   that call/width (`eligible=fused,strided_runs`; a route absent from that list
   means there is no `ok` timed row for that route at that call/width, whether
   refused, failed, or not replayed). `cpu_mhz` (nominal clock, boost off) and
   `nproc` (checked to equal `--cpus`) are supplied at fit time from the
   measurement host because `cpueinsum-replay export` does not record them.
4. Check the emitted rows (including `corpus_digest`, `campaign_commit`,
   `host`, `cpu_mhz`, and `nproc`) into `FITTED_ROWS` in
   `crates/cpueinsum/src/grouped/route_select.rs`, and record the regret table
   and >10% calls below.

## Status for #131: `minisforum` measured and fitted; `FITTED_ROWS` populated (widths 1/4/8/32)

`minisforum` (`GenuineIntel`, family 6, model 183, 24 logical CPUs) was
re-measured across widths `1, 4, 8, 32` for both `DType::F64` and `DType::C64`
using `cpueinsum-replay` and fitted with `benchmarks/issue80/fit_routes.py`.
The fitted rows are checked into `FITTED_ROWS` in
`crates/cpueinsum/src/grouped/route_select.rs`, with the export committed at
`benchmarks/issue80/exports/export-minisforum-w5.json`.

| host class | DType | nproc | measured widths | conditions | status |
|---|---|---:|---|---|---|
| `minisforum-i9-13900hx` (`GenuineIntel`, family 6, model 183, cpus 24, nominal 2200 MHz) | `DType::F64` | 24 | 1, 4, 8, 32 | **shared worker host**, `powersave` governor, `no_turbo=1`, no A/A gate | checked into `FITTED_ROWS`; export committed |
| `minisforum-i9-13900hx` (same `CpuClass`) | `DType::C64` | 24 | 1, 4, 8, 32 | **shared worker host**, `powersave` governor, `no_turbo=1`, no A/A gate | checked into `FITTED_ROWS`; export committed |
| `evo2` (EVO-X2, AMD Ryzen AI MAX+ 395, 16 cores / 32 logical CPUs) | `DType::F64` | 32 | — | exclusive (`sbatch --exclusive`), `performance` governor, boost off | missing — pending exclusive evo2 measurement |
| `evo2` (same `CpuClass`) | `DType::C64` | 32 | — | exclusive (`sbatch --exclusive`), `performance` governor, boost off | missing — pending exclusive evo2 measurement |

`F32`/`C32` are not in the replay corpus (`symtn-gemm-trace/1` records `F64`
and `C64`), so no row is expected for them until the corpus carries them; those
dtypes keep the fallback behaviour.

### Measurement provenance (`minisforum`)

- **Host & conditions:** `minisforum` (Ubuntu 24.04, Linux `7.0.0-44-generic`,
  x86_64), 13th Gen Intel(R) Core(TM) i9-13900HX, `GenuineIntel` family 6,
  model 183, `nproc=24`, nominal CPU max 2200 MHz, `scaling_cur_freq` observed
  between `800000` and `2200170` kHz during the verify/run windows, governor
  `powersave`, `intel_pstate/no_turbo=1`, shared worker host (1-minute load
  average `0.93–4.77` during the runs, `6.61` at the final check). Width 32
  oversubscribes the 24 logical CPUs with a 32-thread team.
- **Harness & revision:** `cpueinsum-replay` built in `--release` from
  `cpueinsum-rs` `98b470f28ef8fc064d6a00946a290c4111acb016` (rustc 1.100.0).
- **Corpus:** pinned `symtn-gemm-trace/1` (`Ryo-wtnb11/symtn-rs`
  `f8206b55018b74c9aaf52d7aa6cbec46db65920c`, `gemm-trace-corpus/`):
  - widths 1, 4, 8: `itebd-heff-c96fb0c9-t4-x86_64.jsonl.gz`
    (`sha256=56c8830be1b823a202c6d9a1e24583858963eac1a99e71e313739a47edea7d1e`)
  - width 32 (full-width capture for the pinned suite): `itebd-heff-c853d94f-t96-x86_64.jsonl.gz`
    (`sha256=57ef0a59821386ef74087a3aa65b6f977e5ae2aa7056484f6790b3644ccceceb`)
  - combined capture digest (`fit_routes.py`): `corpus_digest=7a791baf44a119d2`.
- **Verification & timing:** `cpueinsum-replay verify` passed with 0 failures
  (`max |value| = 919`, exact IEEE equality) at all four widths (591 ok at
  w=1/4/8, 714 ok at w=32). `cpueinsum-replay run` timed `--rows
  per_job,strided_runs,fused,auto --reps 5 --prime-ms 250` across both dtypes
  (2,487 ok call rows, 7,464 job rows exported).
- **Export:** `benchmarks/issue80/exports/export-minisforum-w5.json`
  (`campaign_commit=98b470f28ef8fc064d6a00946a290c4111acb016`,
  `host_class=minisforum-i9-13900hx (shared worker host, powersave,
  no_turbo=1, widths=1/4/8/32)`).
- **Host caveat:** `minisforum` is a shared worker host (`powersave` governor,
  `intel_pstate/no_turbo=1`, nominal 2200 MHz, `nproc=24`) without an A/A gate.
  Both fitted rows are explicitly marked as measured on a shared host in
  `FitProvenance::host` and do not yet meet step 1's A/A-gated, exclusive-host,
  `performance`-governor bar.

### Fitted `RouteTableRow` entries (`minisforum`, generated by `fit_routes.py`)

```rust
// Generated by benchmarks/issue80/fit_routes.py
pub(crate) const FITTED_ROWS: &[RouteTableRow] = &[
    RouteTableRow {
        class: HostClassKey {
            vendor: "GenuineIntel",
            family: 6,
            model: 183,
            cpus: 24,
        },
        dtype: DType::C64,
        provenance: FitProvenance {
            corpus_digest: "7a791baf44a119d2",
            campaign_commit: "98b470f28ef8fc064d6a00946a290c4111acb016",
            host:
                "minisforum-i9-13900hx (shared worker host, powersave, no_turbo=1, widths=1/4/8/32)",
            cpu_mhz: 2200,
            nproc: 24,
        },
        default_width: 1,
        fitted_widths: &[1, 4, 8, 32],
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 52.597,
                muladds_per_ns: 6.205176,
                parallel_ns: 7.864,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1700,
            },
            task_ns: 10.196,
            per_geometry_ns: 311.787,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 252.762,
                muladds_per_ns: 1.742736,
                parallel_ns: 24.380,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 1.0000,
            },
            task_ns: 36.060,
            per_geometry_ns: 385.656,
            tile_muladds: 17884.5,
        },
        strided_runs: Some(RouteFit {
            fit: ItemFit {
                fixed_ns: 565.600,
                muladds_per_ns: 5.688320,
                parallel_ns: 0.000,
                per_width_ns: 50.767,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.0200,
            },
            task_ns: 0.000,
            per_geometry_ns: 65.373,
            tile_muladds: 0.0,
        }),
    },
    RouteTableRow {
        class: HostClassKey {
            vendor: "GenuineIntel",
            family: 6,
            model: 183,
            cpus: 24,
        },
        dtype: DType::F64,
        provenance: FitProvenance {
            corpus_digest: "7a791baf44a119d2",
            campaign_commit: "98b470f28ef8fc064d6a00946a290c4111acb016",
            host:
                "minisforum-i9-13900hx (shared worker host, powersave, no_turbo=1, widths=1/4/8/32)",
            cpu_mhz: 2200,
            nproc: 24,
        },
        default_width: 1,
        fitted_widths: &[1, 4, 8, 32],
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 58.330,
                muladds_per_ns: 4.391675,
                parallel_ns: 14.852,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1791,
            },
            task_ns: 2.545,
            per_geometry_ns: 248.226,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 118.213,
                muladds_per_ns: 1.129412,
                parallel_ns: 13.433,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: f64::INFINITY,
            },
            task_ns: 46.195,
            per_geometry_ns: 437.474,
            tile_muladds: 28253.9,
        },
        strided_runs: Some(RouteFit {
            fit: ItemFit {
                fixed_ns: 344.896,
                muladds_per_ns: 3.839588,
                parallel_ns: 3175.803,
                per_width_ns: 272.292,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.0500,
            },
            task_ns: 1.098,
            per_geometry_ns: 100.000,
            tile_muladds: 0.0,
        }),
    },
];
```

### Fitted prediction accuracy note

Per-route fitted predictions are not off by an order of magnitude uniformly,
but the worst individual over-predictions exceed 10× for `per_job` at width 8:
`float64` `itebd-heff-c96fb0c9-t4-x86_64:r025` predicted 190,230,709 ns vs
7,823,460 ns measured (24.3×) and `complex128`
`itebd-heff-c96fb0c9-t4-x86_64:r029` predicted 538,536,405 ns vs 33,019,697 ns
measured (16.3×); `fused` reaches 13.2× on the same `float64` call at width 1,
and `strided_runs` 9.35× at width 32. These are model-shape outliers (unmodelled
`per_job` intra-job lane parallelism) rather than a route's fitted parameter
being wrong by an order of magnitude; per issue scope, no predictor code change
is mixed into this PR.

### Activation fixes and remaining follow-up

Populating `FITTED_ROWS` activated two blockers previously documented in PR
#132; both are resolved with minimal changes while keeping
`t4a_cost::CpuClass::detect()` (the earlier custom `HostCpu` replacement in
`4db97f9c` was reverted to stay within #131's scope), leaving only the
high-width regret follow-up open:

1. **Resolved — First-call host CPU detection allocations:**
   `t4a_cost::CpuClass::detect()` allocates on its first call while populating
   its process-wide `OnceLock`, which previously ran inside empty/non-Auto
   plans and inside the armed allocation gates
   (`crates/cpueinsum-blas/tests/alloc_free.rs` and
   `crates/cpueinsum/tests/grouped_prepare_alloc.rs`). `prepare_jobs_with` and
   `with_children` now skip `route_select::host_row` for empty or non-`Auto`
   plans, and both allocation-gate tests warm `CpuClass::detect()` before
   arming their counters. Making `CpuClass::detect()` itself allocation-free
   remains a separate follow-up in `t4a-cost` rather than a custom detector in
   this PR.
2. **Resolved — `GroupedOptions::with_strided_runs(true)` and
   unfitted-width routing:** `select_with_row` honours an explicit
   `with_strided_runs(true)` opt-in before consulting a fitted row, and
   `RouteTableRow::fitted_widths` restricts fitted-row routing to the widths
   the row was actually fitted at (`&[1, 4, 8, 32]` for `minisforum`),
   keeping legacy behaviour (and dropping `fused_batch` in
   `prepare_jobs_with`) at any other width.
3. **Open follow-up — model shape:** `RouteFit::predict_ns` models `per_job`
   with `tasks = job_count` (no intra-job parallelism), whereas
   `BatchStrategy::Auto` uses work-weighted lanes inside large jobs, and its
   fused model has no fitted width overhead (`per_width_ns = 0`). The margin fit
   below limits the damage but does not repair either; exclusive `evo2`
   measurements are also still open.

## Regret-fitted gain margins

Until 2026-12-24 each route's `gain_margin` was its median relative timing
error. On the same export that made `Auto` worse than never leaving `per_job`,
so the margins are now fitted on regret. Only the margins changed; the timing
parameters are identical.

Regret is `Auto measured / best measured fixed route - 1` per (call, width).

| dtype | selection | p90 | p95 | max | mean | >10% |
|---|---|---:|---:|---:|---:|---:|
| `float64` | previous margins (in-sample) | 0.1355 | 0.6655 | 2.6569 | 0.0902 | 53/442 |
| `float64` | previous method, 5-fold held-out | 0.1553 | 0.9085 | 2.6569 | 0.1202 | 60/442 |
| `float64` | regret-fitted (in-sample) | 0.0176 | 0.1073 | 0.7900 | 0.0138 | 23/442 |
| `float64` | regret-fitted, 5-fold held-out | 0.0176 | 0.1073 | 0.7900 | 0.0138 | 23/442 |
| `float64` | always `per_job` | 0.0236 | 0.1292 | 0.7900 | 0.0156 | 28/442 |
| `complex128` | previous margins (in-sample) | 0.0540 | 0.2816 | 3.9807 | 0.0837 | 18/311 |
| `complex128` | previous method, 5-fold held-out | 0.0628 | 0.3847 | 3.8966 | 0.0818 | 21/311 |
| `complex128` | regret-fitted (in-sample) | 0.0033 | 0.0193 | 1.7350 | 0.0278 | 8/311 |
| `complex128` | regret-fitted, 5-fold held-out | 0.0097 | 0.0886 | 2.3722 | 0.0457 | 12/311 |
| `complex128` | always `per_job` | 0.0515 | 0.1075 | 2.3722 | 0.0530 | 17/311 |

Limits of these numbers:

- They are computed offline from the recorded per-route timings; no new timing
  was taken, and the timings come from a shared host without an A/A gate.
- For `float64` the fused margin is infinite, so `Auto` never selects `Fused`
  there, including the calls where `Fused` is measured fastest (listed below).
  `Fused` can still be forced.
- Held-out calls come from the same captures as the training calls and can
  share shapes with them, so the held-out rows are not evidence about other
  workloads.
- One margin per dtype serves all widths. One row per width was tried offline
  and gave 25 (`float64`) and 10 (`complex128`) held-out calls over 10%, against
  23 and 12, and needs selector changes, so it was not adopted.

## >10% regret list (Auto vs. best fixed route)

Measured on `minisforum-i9-13900hx` (shared worker host, `powersave`,
`no_turbo=1`, `cpu_mhz=2200`, `nproc=24`, widths `1/4/8/32`,
`corpus_digest=7a791baf44a119d2`,
`campaign_commit=98b470f28ef8fc064d6a00946a290c4111acb016`, export
`benchmarks/issue80/exports/export-minisforum-w5.json`).

Eligibility records only the measurable fact that there is an `ok` timed row
for that forced route (`fused` / `strided_runs`) at that call/width; an absent
route means there is no `ok` timed row for this route at this call/width
(refused, failed, or not replayed), so Auto did not select it in this
evaluation.

### `float64` (`DType::F64`)

Evaluated across 442 `(call, width)` pairs: `p50=0.0000 p90=0.0176 p95=0.1073 max=0.7900 mean=0.0138 over_10pct=23/442`.

| width | call | Auto route | Auto ns | best fixed route | best ns | regret | eligible forced routes |
|---:|---|---|---:|---|---:|---:|---|
| 32 | `itebd-heff-c853d94f-t96-x86_64:r024` | `per_job` | 5330189.0ns | `strided_runs` | 4220485.0ns | 26.3% | `fused,strided_runs` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r026` | `per_job` | 1558238.0ns | `fused` | 1279901.0ns | 21.7% | `fused,strided_runs` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r027` | `per_job` | 1549520.0ns | `fused` | 1288472.0ns | 20.3% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r004` | `per_job` | 21240.9ns | `fused` | 17600.1ns | 20.7% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r005` | `per_job` | 20436.4ns | `fused` | 17419.2ns | 17.3% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r026` | `per_job` | 3626651.0ns | `fused` | 2026035.0ns | 79.0% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r027` | `per_job` | 2567004.0ns | `strided_runs` | 2318265.0ns | 10.7% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r027` | `per_job` | 3433978.0ns | `fused` | 2313650.0ns | 48.4% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 1101.2ns | `strided_runs` | 989.1ns | 11.3% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 1098.1ns | `strided_runs` | 978.6ns | 12.2% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 1107.3ns | `strided_runs` | 975.2ns | 13.5% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 1103.5ns | `strided_runs` | 976.5ns | 13.0% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r114` | `per_job` | 40309.2ns | `fused` | 28702.8ns | 40.4% | `fused` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 1099.0ns | `strided_runs` | 978.1ns | 12.4% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 1101.9ns | `strided_runs` | 975.8ns | 12.9% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r118` | `per_job` | 39715.5ns | `fused` | 28185.1ns | 40.9% | `fused` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 867.5ns | `strided_runs` | 751.1ns | 15.5% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 866.2ns | `strided_runs` | 751.0ns | 15.4% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 867.7ns | `strided_runs` | 754.3ns | 15.0% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 875.5ns | `strided_runs` | 749.5ns | 16.8% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 867.3ns | `strided_runs` | 750.3ns | 15.6% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 896.5ns | `strided_runs` | 751.1ns | 19.4% | `fused,strided_runs` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r158` | `per_job` | 2647764.0ns | `fused` | 2324573.0ns | 13.9% | `fused` |

### `complex128` (`DType::C64`)

Evaluated across 311 `(call, width)` pairs: `p50=0.0000 p90=0.0033 p95=0.0193 max=1.7350 mean=0.0278 over_10pct=8/311`.

| width | call | Auto route | Auto ns | best fixed route | best ns | regret | eligible forced routes |
|---:|---|---|---:|---|---:|---:|---|
| 32 | `itebd-heff-c853d94f-t96-x86_64:r018` | `fused` | 2193090.0ns | `per_job` | 962641.0ns | 127.8% | `fused,strided_runs` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r021` | `fused` | 1304739.0ns | `per_job` | 983314.0ns | 32.7% | `fused,strided_runs` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r176` | `fused` | 85434.9ns | `per_job` | 33232.4ns | 157.1% | `fused` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r189` | `fused` | 83777.6ns | `per_job` | 32968.5ns | 154.1% | `fused` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r217` | `fused` | 79445.7ns | `per_job` | 29047.4ns | 173.5% | `fused` |
| 32 | `itebd-heff-c853d94f-t96-x86_64:r224` | `fused` | 2127094.0ns | `per_job` | 1726412.0ns | 23.2% | `fused` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r169` | `per_job` | 1311628.0ns | `fused` | 787294.0ns | 66.6% | `fused` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r174` | `per_job` | 1308591.0ns | `fused` | 783777.0ns | 67.0% | `fused` |

## History of earlier campaigns

The earlier route campaign (`tensor4all/cpueinsum-benchmark#18`) did not produce
accepted timings for fitting: the M4 Max leg was inconclusive and the
[Xeon 9242 outcome](https://github.com/tensor4all/cpueinsum-benchmark/pull/24)
records an A/A gate failure and leaves the run data uncommitted. The earlier
minisforum measurement (`widths=1/4/8/24`, campaign commit
`903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60`) is superseded by the width
`1/4/8/32` measurement above.
