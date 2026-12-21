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

## Status for #131: `minisforum` measured and fitted; `FITTED_ROWS` activation blocked on code changes beyond the table

`minisforum` (`GenuineIntel`, family 6, model 183, 24 logical CPUs) has been
measured across widths `1, 4, 8, 24` for both `DType::F64` and `DType::C64`
using `cpueinsum-replay` and fitted with `benchmarks/issue80/fit_routes.py`.
The resulting rows are recorded in this worklog and are **not yet** checked into
`FITTED_ROWS` in `crates/cpueinsum/src/grouped/route_select.rs` (which remains
`&[]`) for two reasons:

- These `minisforum` runs were collected on a shared worker host under the
  `powersave` governor (`no_turbo=1`) without an A/A gate, so they do **not**
  yet meet the A/A-gated, exclusive-host, `performance`-governor bar required by
  step 1 of "How to refit `FITTED_ROWS`" above.
- Populating **any** non-empty row in `FITTED_ROWS` currently breaks existing
  tests and requires code changes beyond the table (detailed below).

| host class | DType | nproc | measured widths | conditions | status |
|---|---|---:|---|---|---|
| `minisforum-i9-13900hx` (`GenuineIntel`, family 6, model 183, cpus 24, nominal 2200 MHz) | `DType::F64` | 24 | 1, 4, 8, 24 | **shared worker host**, `powersave` governor, `no_turbo=1`, no A/A gate | recorded in this worklog; not yet checked into `FITTED_ROWS` (does not yet meet step 1 bar; blocked on code changes beyond table) |
| `minisforum-i9-13900hx` (same `CpuClass`) | `DType::C64` | 24 | 1, 4, 8, 24 | **shared worker host**, `powersave` governor, `no_turbo=1`, no A/A gate | recorded in this worklog; not yet checked into `FITTED_ROWS` (does not yet meet step 1 bar; blocked on code changes beyond table) |
| `evo2` (EVO-X2, AMD Ryzen AI MAX+ 395, 16 cores / 32 logical CPUs) | `DType::F64` | 32 | — | exclusive (`sbatch --exclusive`), `performance` governor, boost off | missing — pending exclusive evo2 measurement |
| `evo2` (same `CpuClass`) | `DType::C64` | 32 | — | exclusive (`sbatch --exclusive`), `performance` governor, boost off | missing — pending exclusive evo2 measurement |

`F32`/`C32` are not in the replay corpus (`symtn-gemm-trace/1` records `F64`
and `C64`), so no row is expected for them until the corpus carries them; those
dtypes keep the fallback behaviour.

### Measurement provenance (`minisforum`)

- **Harness & revision:** `cpueinsum-replay` built in `--release` from
  `cpueinsum-rs` `903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60`.
- **Corpus:** pinned `symtn-gemm-trace/1` (`Ryo-wtnb11/symtn-rs`
  `f8206b55018b74c9aaf52d7aa6cbec46db65920c`, `gemm-trace-corpus/`):
  - widths 1, 4, 8: `itebd-heff-c96fb0c9-t4-x86_64.jsonl.gz`
    (`sha256=56c8830be1b823a202c6d9a1e24583858963eac1a99e71e313739a47edea7d1e`)
  - width 24 (full host width): `itebd-heff-c853d94f-t96-x86_64.jsonl.gz`
    (`sha256=57ef0a59821386ef74087a3aa65b6f977e5ae2aa7056484f6790b3644ccceceb`)
  - combined capture digest (`fit_routes.py`): `corpus_digest=7a791baf44a119d2`.
- **Verification & timing:** `cpueinsum-replay verify` passed with 0 failures
  (`max |value| = 919`, exact IEEE equality) at all four widths (591 ok at
  w=1/4/8, 714 ok at w=24). `cpueinsum-replay run` timed `--rows
  per_job,strided_runs,fused,auto --reps 5 --prime-ms 250` across both dtypes
  (2,487 ok call rows, 7,464 job rows exported to `export-minisforum.json`).
- **Host caveat:** `minisforum` is a shared worker host (`powersave` governor,
  `intel_pstate/no_turbo=1`, nominal 2200 MHz, `nproc=24`, 1-minute load average
  0.88–3.28 across the four runs) without an A/A gate. Both fitted rows are
  explicitly marked as measured on a shared host in `FitProvenance::host` and do
  not yet meet step 1's A/A-gated, exclusive-host, `performance`-governor bar.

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
            campaign_commit: "903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60",
            host: "minisforum-i9-13900hx (shared worker host, powersave, no_turbo=1, widths=1/4/8/24)",
            cpu_mhz: 2200,
            nproc: 24,
        },
        default_width: 1,
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 74.640,
                muladds_per_ns: 6.595508,
                parallel_ns: 3.651,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1773,
            },
            task_ns: 4.937,
            per_geometry_ns: 312.087,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 234.623,
                muladds_per_ns: 1.658817,
                parallel_ns: 28.968,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.2968,
            },
            task_ns: 47.548,
            per_geometry_ns: 348.010,
            tile_muladds: 18244.0,
        },
        strided_runs: Some(RouteFit {
            fit: ItemFit {
                fixed_ns: 554.455,
                muladds_per_ns: 5.903266,
                parallel_ns: 28.051,
                per_width_ns: 113.861,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.4513,
            },
            task_ns: 27.252,
            per_geometry_ns: 73.522,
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
            campaign_commit: "903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60",
            host: "minisforum-i9-13900hx (shared worker host, powersave, no_turbo=1, widths=1/4/8/24)",
            cpu_mhz: 2200,
            nproc: 24,
        },
        default_width: 1,
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 68.098,
                muladds_per_ns: 4.474784,
                parallel_ns: 7.229,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1621,
            },
            task_ns: 8.589,
            per_geometry_ns: 238.770,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 155.824,
                muladds_per_ns: 0.996414,
                parallel_ns: 20.560,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.2243,
            },
            task_ns: 7.769,
            per_geometry_ns: 415.227,
            tile_muladds: 20556.3,
        },
        strided_runs: Some(RouteFit {
            fit: ItemFit {
                fixed_ns: 420.000,
                muladds_per_ns: 4.370863,
                parallel_ns: 3443.823,
                per_width_ns: 56.846,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.5538,
            },
            task_ns: 92.437,
            per_geometry_ns: 79.703,
            tile_muladds: 0.0,
        }),
    },
];
```

### Blockers requiring follow-up code changes before activating `FITTED_ROWS`

Testing `cargo test --profile ci --workspace` with the rows above populated in
`FITTED_ROWS` uncovered two code/test blockers plus one predictor-model issue
that require changes beyond the table:

1. **First-call `CpuClass::detect()` allocations break Linux allocation gates
   (all Linux hosts, including CI):** Whenever `FITTED_ROWS` is non-empty, the
   first `host_row(dtype)` call invokes `t4a_cost::CpuClass::detect()`, which
   calls `std::fs::read_to_string("/proc/cpuinfo")` (13 allocations, ~131 KiB)
   to populate its `OnceLock`. This fails:
   - `crates/cpueinsum-blas/tests/alloc_free.rs:155`
     (`blas_vendor_steady_state_allocates_no_rust_memory`: `jobs=0` allocates
     13 times instead of 0);
   - `crates/cpueinsum/tests/grouped_prepare_alloc.rs:112`
     (`one_child_per_distinct_geometry_keeps_allocation_requests_constant`:
     first `count=1` call allocates 26 times instead of 13);
   - `crates/cpueinsum/tests/grouped_prepare_alloc.rs:241`
     (`gemm_batch_auto_matches_selected_route_allocations_on_run_capable_batch`:
     first `Auto` call allocates 18 times vs 5 for forced `PerJob`).
   - *Follow-up fix:* skip `host_row` on empty batches (`summary.job_count == 0`),
     and warm up `CpuClass::detect()` (or an untimed preparation) before arming
     the global allocation counter in both allocation-gate tests.
2. **`GroupedOptions::with_strided_runs(true)` is ignored once a host row
   matches (any host present in `FITTED_ROWS`):** `select_with_row` only checks
   `legacy_strided_runs` when `row` is `None`. Once the host's `CpuClass` is in
   `FITTED_ROWS`, `Auto` runs the cost model on small fixtures (picking
   `PerJob`) and plans 0 strided runs, failing 13 existing tests/doctests:
   - doctest `crates/cpueinsum/src/grouped.rs:1033`
     (`GroupedPlan::new_with_options`);
   - 4 unit tests in `crates/cpueinsum/src/grouped/tests.rs`
     (`a_batched_run_is_one_item_with_one_batched_child`,
     `a_forced_run_grant_keeps_single_jobs_serial_in_both_loops`,
     `per_job_execution_ignores_the_strided_run_partition`,
     `every_route_gives_the_same_bits_on_integer_fixtures`);
   - 1 test in `crates/cpueinsum/tests/grouped_prepare_alloc.rs:165`
     (`the_run_partition_adds_a_constant_number_of_requests`);
   - 7 tests in `crates/cpueinsum/tests/grouped_strided_runs.rs`
     (`a_short_buffer_is_refused_before_any_write_with_the_lowest_id`,
     `single_jobs_next_to_batched_runs_are_bitwise_the_per_job_route`,
     `a_run_split_by_one_irregular_job_matches_the_per_job_route`,
     `a_constant_stride_run_with_one_geometry_off_by_one_matches`,
     `shared_descending_inputs_gapped_outputs_and_empty_reductions_match`,
     `one_long_run_matches_the_per_job_route`,
     `a_shuffled_job_list_matches_the_per_job_route`).
   - *Follow-up fix:* decide whether `with_strided_runs(true)` remains an
     explicit opt-in even with a fitted row (honoring `legacy_strided_runs` in
     `select_with_row`), or migrate those tests and doctest to
     `.with_execution(GroupedExecution::StridedRuns)`.
3. **Order-of-magnitude (>10x) regret outliers at high widths (`w=8`, `w=24`):**
   See the follow-up note below the regret tables.

## >10% regret list (Auto vs. best fixed route)

Measured on `minisforum-i9-13900hx` (shared worker host, `powersave`,
`no_turbo=1`, `cpu_mhz=2200`, `nproc=24`, widths `1/4/8/24`,
`corpus_digest=7a791baf44a119d2`,
`campaign_commit=903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60`, export
`export-minisforum.json`).

Eligibility records only the measurable fact that there is an `ok` timed row
for that forced route (`fused` / `strided_runs`) at that call/width; an absent
route means there is no `ok` timed row for this route at this call/width
(refused, failed, or not replayed), so Auto did not select it in this
evaluation.

### `float64` (`DType::F64`)

Evaluated across 442 `(call, width)` pairs: `p50=0.0000`, `p90=0.1214`,
`p95=0.3838`, `max=46.2076`, `over_10pct=49`.

| width | call | Auto route | Auto ns | best fixed route | best ns | regret | eligible forced routes |
|---:|---|---|---:|---|---:|---:|---|
| 24 | `itebd-heff-c853d94f-t96-x86_64:r003` | `fused` | 27419.0 | `per_job` | 12950.1 | 111.7% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r006` | `fused` | 27376.4 | `per_job` | 11785.1 | 132.3% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r012` | `fused` | 561206.3 | `per_job` | 79317.2 | 607.5% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r013` | `fused` | 589875.0 | `strided_runs` | 71546.6 | 724.5% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r014` | `fused` | 1018917.0 | `per_job` | 177060.7 | 475.5% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r015` | `fused` | 116762.4 | `strided_runs` | 97286.1 | 20.0% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r016` | `fused` | 121498.0 | `strided_runs` | 97778.9 | 24.3% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r017` | `fused` | 878612.0 | `per_job` | 201737.4 | 335.5% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r022` | `fused` | 307593.2 | `strided_runs` | 270484.8 | 13.7% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r023` | `fused` | 8980501.0 | `per_job` | 3827664.0 | 134.6% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r024` | `fused` | 8311559.0 | `strided_runs` | 3268538.0 | 154.3% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r025` | `fused` | 17879493.0 | `per_job` | 5289457.0 | 238.0% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r028` | `fused` | 21588981.0 | `per_job` | 6667867.0 | 223.8% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r107` | `fused` | 23941.9 | `per_job` | 14069.8 | 70.2% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r108` | `fused` | 23582.7 | `per_job` | 11723.9 | 101.2% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r112` | `fused` | 51330.5 | `per_job` | 24608.4 | 108.6% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r149` | `fused` | 48839.8 | `per_job` | 25467.2 | 91.8% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r201` | `fused` | 609463.5 | `per_job` | 153241.6 | 297.7% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r202` | `fused` | 948683.5 | `per_job` | 139310.7 | 581.0% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r207` | `fused` | 2092809.0 | `per_job` | 308856.0 | 577.6% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r210` | `fused` | 158317.0 | `per_job` | 121765.1 | 30.0% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r212` | `fused` | 5798660.0 | `per_job` | 122833.1 | 4620.8% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r025` | `fused` | 9186991.0 | `per_job` | 7733126.0 | 18.8% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r026` | `per_job` | 2544204.0 | `strided_runs` | 2311439.0 | 10.1% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r026` | `per_job` | 3079621.0 | `fused` | 1932764.0 | 59.3% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r027` | `per_job` | 2546956.0 | `strided_runs` | 2310868.0 | 10.2% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r027` | `per_job` | 3090866.0 | `fused` | 1925896.0 | 60.5% | `fused,strided_runs` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 1116.0 | `strided_runs` | 982.0 | 13.6% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 1112.4 | `strided_runs` | 987.1 | 12.7% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 1096.4 | `strided_runs` | 980.4 | 11.8% | `fused,strided_runs` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 1095.1 | `strided_runs` | 976.5 | 12.1% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 1105.6 | `strided_runs` | 978.4 | 13.0% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 1097.0 | `strided_runs` | 977.3 | 12.3% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r114` | `per_job` | 40183.4 | `fused` | 30519.5 | 31.7% | `fused` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 1094.5 | `strided_runs` | 973.2 | 12.5% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 1120.5 | `strided_runs` | 980.3 | 14.3% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 1099.5 | `strided_runs` | 980.5 | 12.1% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r118` | `per_job` | 40016.3 | `fused` | 28916.9 | 38.4% | `fused` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 867.9 | `strided_runs` | 750.6 | 15.6% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 868.9 | `strided_runs` | 750.6 | 15.8% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 867.9 | `strided_runs` | 757.2 | 14.6% | `fused,strided_runs` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 864.9 | `strided_runs` | 746.9 | 15.8% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 867.0 | `strided_runs` | 747.0 | 16.1% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 867.5 | `strided_runs` | 752.3 | 15.3% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r152` | `fused` | 201737.0 | `per_job` | 101939.8 | 97.9% | `fused` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 870.6 | `strided_runs` | 748.8 | 16.3% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 869.0 | `strided_runs` | 751.1 | 15.7% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 868.5 | `strided_runs` | 752.1 | 15.5% | `fused,strided_runs` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r157` | `fused` | 201685.6 | `per_job` | 101627.9 | 98.5% | `fused` |

### `complex128` (`DType::C64`)

Evaluated across 311 `(call, width)` pairs: `p50=0.0000`, `p90=0.0855`,
`p95=0.6480`, `max=3.5599`, `over_10pct=27`.

| width | call | Auto route | Auto ns | best fixed route | best ns | regret | eligible forced routes |
|---:|---|---|---:|---|---:|---:|---|
| 24 | `itebd-heff-c853d94f-t96-x86_64:r007` | `fused` | 74732.8 | `strided_runs` | 65253.5 | 14.5% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r008` | `fused` | 66730.5 | `per_job` | 14634.2 | 356.0% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r009` | `fused` | 59815.8 | `per_job` | 14692.5 | 307.1% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r010` | `fused` | 74986.2 | `strided_runs` | 64490.1 | 16.3% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r021` | `fused` | 2830163.0 | `per_job` | 748598.5 | 278.1% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r032` | `fused` | 42649998.0 | `per_job` | 36541554.0 | 16.7% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r153` | `fused` | 216470.2 | `per_job` | 123465.6 | 75.3% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r176` | `fused` | 70023.7 | `per_job` | 32695.5 | 114.2% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r189` | `fused` | 68863.0 | `per_job` | 32425.1 | 112.4% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r190` | `fused` | 196785.7 | `per_job` | 123027.0 | 60.0% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r217` | `fused` | 67624.6 | `per_job` | 29679.4 | 127.9% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r218` | `fused` | 3878588.0 | `per_job` | 1204125.0 | 222.1% | `fused` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r219` | `fused` | 170691.3 | `per_job` | 115965.6 | 47.2% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r220` | `fused` | 170441.3 | `per_job` | 115580.3 | 47.5% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r222` | `fused` | 178400.0 | `per_job` | 117953.7 | 51.2% | `fused,strided_runs` |
| 24 | `itebd-heff-c853d94f-t96-x86_64:r224` | `fused` | 5193576.0 | `per_job` | 1220986.0 | 325.4% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r123` | `fused` | 168096.3 | `per_job` | 65481.0 | 156.7% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r135` | `fused` | 196754.8 | `per_job` | 68279.9 | 188.2% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r160` | `fused` | 1557266.0 | `per_job` | 1216339.0 | 28.0% | `fused` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r161` | `per_job` | 1186.7 | `strided_runs` | 1029.7 | 15.3% | `fused,strided_runs` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r165` | `per_job` | 1150.7 | `strided_runs` | 1034.6 | 11.2% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r165` | `per_job` | 1135.5 | `strided_runs` | 1031.5 | 10.1% | `fused,strided_runs` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r169` | `per_job` | 1319434.0 | `fused` | 782704.0 | 68.6% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r169` | `fused` | 404550.7 | `per_job` | 218607.0 | 85.1% | `fused` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r174` | `per_job` | 1310534.0 | `fused` | 781075.0 | 67.8% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r174` | `fused` | 404226.0 | `per_job` | 218634.6 | 84.9% | `fused` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r175` | `fused` | 2121709.0 | `per_job` | 1287436.0 | 64.8% | `fused` |

### Follow-up note on high-regret calls at `w=8` and `w=24`

Two effects explain the large (>100%) regrets at widths 8 and 24 without
changing the predictor code in this PR:

1. **Unmodeled intra-job parallelism in `per_job`:** `RouteFit::predict_ns`
   models `per_job` (`tile_muladds == 0.0`) with `tasks = job_count` and
   `largest_share = largest_job_work_share`, predicting little or no parallel
   speedup when `job_count < width`. Under `BatchStrategy::Auto`, `per_job`
   actually uses work-weighted lanes (`Placed { lanes, widest }`) that
   parallelise inside large jobs, whereas `fused` has ~4× lower fitted
   `muladds_per_ns` (1.00 vs 4.47 for `f64`, 1.66 vs 6.60 for `c64`) and wins
   the prediction at `w=8`/`w=24` only because `tile_muladds` grants it
   multi-thread speedup that `per_job` is not credited for.
2. **Full-width fused barrier sensitivity on a shared host:** At `w=24` on
   `minisforum` (shared worker host), `Fused(FusedTiles { width: 24 })` shows
   large sample-to-sample variance on skinny shapes such as `r212`
   (`samples_ms = [25.04, 2.94, 0.20, 5.80, 20.66]`, median 5.80 ms vs
   `per_job` 0.123 ms, 4620.8% regret) and `r008` (`[0.067, 1.432, 0.058,
   0.061, 1.881]` ms vs `per_job` 0.015 ms). An exclusive host measurement
   (e.g., `evo2` with `sbatch --exclusive`, `performance` governor, boost off)
   and a follow-up PR modelling `per_job`'s intra-job lane parallelism in
   `RouteFit::predict_ns` are needed to address these outliers.

## History of earlier campaigns

The earlier route campaign (`tensor4all/cpueinsum-benchmark#18`) did not produce
accepted timings for fitting: the M4 Max leg was inconclusive and the
[Xeon 9242 outcome](https://github.com/tensor4all/cpueinsum-benchmark/pull/24)
records an A/A gate failure and leaves the run data uncommitted. The exclusive
`evo2` measurement remains pending; the `minisforum` rows above are recorded in
this worklog and are not yet checked into `FITTED_ROWS` (they do not yet meet
step 1's A/A-gated exclusive-host bar, and `FITTED_ROWS` activation is blocked
on the follow-up code changes listed above).
