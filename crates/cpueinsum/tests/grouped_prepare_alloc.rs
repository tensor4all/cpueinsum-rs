//! Preparation-cost gate for grouped plans (#51).
//!
//! `GroupedPlan::new` keeps one numerical child per distinct local geometry and
//! one compact descriptor per job, so its cost is one child plus small per-job
//! metadata rather than one child per job. The requests are constant in the job
//! count: the job vector and the distinct-geometry table that lets
//! `cpueinsum-blas` defer the children (#52), plus the child vector. Each child
//! also lives in its own `Arc` so a caller cache can share it across grouped
//! plans (#79): one request per distinct geometry, which at one geometry is one
//! request independent of the job count. The counter below is per thread, so
//! work another thread does inside the window is not charged to this call; the
//! measured calls are serial.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cpueinsum::t4a_desc::gemm::{GemmBatch, GemmJob, GemmOps, Trans};
use cpueinsum::t4a_desc::ScalarKind;
use cpueinsum::tcontract::Plan;
use cpueinsum::{GroupedExecution, GroupedGemmJob, GroupedOptions, GroupedPlan};

struct Counting;

thread_local! {
    // `const` init keeps the counter itself out of the allocator path that reads it.
    static ARMED: Cell<u32> = const { Cell::new(0) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn count(bytes: usize) {
    // `try_with`: a thread already past TLS teardown can still free memory.
    let _ = ARMED.try_with(|armed| {
        if armed.get() == 1 {
            let _ = CALLS.try_with(|calls| calls.set(calls.get() + 1));
            let _ = BYTES.try_with(|total| total.set(total.get() + bytes));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the pointer came from this allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Warm `t4a_cost::CpuClass::detect`'s process-wide `OnceLock` outside the
/// armed allocation window so steady-state preparation counts are measured.
fn warm_host_cpu() {
    let _ = GroupedPlan::<f64>::new(
        &[GroupedGemmJob::new(0, 0, 0, 1, 1, 1)],
        &Default::default(),
    );
}

/// Allocation requests and requested bytes of one preparation.
fn prepare(jobs: &[GroupedGemmJob]) -> (usize, usize) {
    warm_host_cpu();
    let calls = CALLS.with(Cell::get);
    let bytes = BYTES.with(Cell::get);
    ARMED.with(|armed| armed.set(1));
    let plan = GroupedPlan::<f64>::new(jobs, &Default::default()).unwrap();
    ARMED.with(|armed| armed.set(0));
    assert!(plan.required_out_len() >= jobs.iter().map(|j| j.rows * j.cols).max().unwrap_or(0));
    (CALLS.with(Cell::get) - calls, BYTES.with(Cell::get) - bytes)
}

#[test]
fn one_child_per_distinct_geometry_keeps_allocation_requests_constant() {
    let child = std::mem::size_of::<Plan<f64>>();
    // Per child since #79: the `Arc`'s two reference counts plus the pointer
    // the child vector now stores where the plan used to sit inline.
    let arc = 3 * std::mem::size_of::<usize>();
    // Compact GEMM descriptor, run table and summary work entry per extra job:
    // measured 210 bytes at 5 jobs and 202 at 17.
    let per_job = 210;
    let mut shared = Vec::new();
    let mut distinct = Vec::new();
    for count in [1usize, 5, 17] {
        // Same local geometry, distinct global offsets.
        let jobs: Vec<_> = (0..count)
            .map(|i| GroupedGemmJob::new(0, 0, 4 * i, 2, 2, 2))
            .collect();
        let measured = prepare(&jobs);
        shared.push((count, measured));

        // Every job a different local geometry.
        let mut out = 0;
        let jobs: Vec<_> = (0..count)
            .map(|i| {
                let job = GroupedGemmJob::new(0, 0, out, 2 + i, 2, 2 + i);
                out += (2 + i) * (2 + i);
                job
            })
            .collect();
        let measured = prepare(&jobs);
        distinct.push((count, measured));
    }
    println!("shared geometry: {shared:?}");
    println!("distinct geometry: {distinct:?}");

    let (_, (_, shared_one)) = shared[0];
    for (count, (calls, bytes)) in &shared {
        // One child plus a fixed set of descriptor and summary tables (summary
        // run coverage is streamed without allocating a run vector).
        assert_eq!(*calls, 13, "shared geometry, {count} jobs");
        assert!(
            *bytes <= shared_one + per_job * (count - 1),
            "one child plus compact metadata, {count} jobs: {bytes} bytes"
        );
        // The pre-#51 cost was one full child per job, so the saving grows with
        // J: at 17 shared jobs the request is an order of magnitude smaller.
        if *count >= 17 {
            assert!(
                bytes * 10 < 7_320 * count,
                "an order of magnitude below one child per job, {count} jobs: {bytes} bytes"
            );
        }
    }
    for (count, (calls, bytes)) in &distinct {
        // The pre-#79 bound `3 + count` (each distinct child may allocate its
        // own plan internals) plus one `Arc` per distinct child, plus the fixed
        // summary tables of 10 requests. The per-child internals come from
        // tcontract and depend on the geometry, so the totals are pinned for
        // these fixed inputs.
        let expected = match count {
            1 => 13,
            5 => 20,
            17 => 38,
            other => panic!("unmeasured job count {other}"),
        };
        assert_eq!(*calls, expected, "distinct geometry, {count} jobs");
        assert!(
            *bytes >= child * count,
            "a distinct geometry still owns its child, {count} jobs: {bytes} bytes"
        );
    }
    // J = 17 sharing one geometry stays within one extra child of J = 1.
    assert!(
        shared[2].1 .1 < shared[0].1 .1 + child + arc,
        "17 shared jobs: {:?}",
        shared[2].1
    );
}

/// Allocation requests of one preparation with batched strided runs (#78).
fn prepare_runs(jobs: &[GroupedGemmJob]) -> usize {
    warm_host_cpu();
    let options = cpueinsum::GroupedOptions::default().with_strided_runs(true);
    let calls = CALLS.with(Cell::get);
    ARMED.with(|armed| armed.set(1));
    let plan = GroupedPlan::<f64>::new_with_options(
        jobs,
        Default::default(),
        &Default::default(),
        options,
    )
    .unwrap();
    ARMED.with(|armed| armed.set(0));
    assert_eq!(plan.strided_runs().len(), 2);
    CALLS.with(Cell::get) - calls
}

#[test]
fn the_run_partition_adds_a_constant_number_of_requests() {
    // Two runs of one geometry separated by one job, at growing job counts: the
    // partition (the descriptor batch, its runs, the run children and the
    // items) and the one run child per distinct run add the same number of
    // requests at every count.
    let mut measured = Vec::new();
    for half in [4usize, 32, 128] {
        let mut jobs: Vec<_> = (0..half)
            .map(|i| GroupedGemmJob::new(4 * i, 4 * i, 4 * i, 2, 2, 2))
            .collect();
        jobs.push(GroupedGemmJob::new(0, 0, 4 * half, 1, 1, 1));
        let base = 4 * half + 4;
        jobs.extend((0..half).map(|i| GroupedGemmJob::new(4 * i, 4 * i, base + 4 * i, 2, 2, 2)));
        measured.push((jobs.len(), prepare_runs(&jobs)));
    }
    println!("strided runs: {measured:?}");
    let (_, first) = measured[0];
    for (count, calls) in &measured {
        assert_eq!(*calls, first, "{count} jobs");
    }
}

/// Allocation requests and requested bytes of one `GemmBatch` preparation.
fn prepare_gemm_batch(
    batch: GemmBatch,
    options: GroupedOptions,
) -> (usize, usize, GroupedPlan<f64>) {
    warm_host_cpu();
    let calls = CALLS.with(Cell::get);
    let bytes = BYTES.with(Cell::get);
    ARMED.with(|armed| armed.set(1));
    let plan = GroupedPlan::<f64>::from_gemm_batch(batch, &Default::default(), options).unwrap();
    ARMED.with(|armed| armed.set(0));
    (
        CALLS.with(Cell::get) - calls,
        BYTES.with(Cell::get) - bytes,
        plan,
    )
}

#[test]
fn gemm_batch_auto_matches_selected_route_allocations_on_run_capable_batch() {
    let ops = GemmOps {
        a: Trans::N,
        b: Trans::N,
    };
    let mut single_calls = None;
    for count in [1usize, 5, 17] {
        // Constant-stride same-geometry jobs: for count >= 2 this forms one
        // batched strided run covering 100% of the batch.
        let jobs: Vec<_> = (0..count)
            .map(|i| GemmJob::compact(ops, [4 * i, 4 * i, 4 * i], 2, 2, 2))
            .collect();
        let batch = GemmBatch::new(ScalarKind::F64, ops, jobs).unwrap();

        let (auto_calls, auto_bytes, auto_plan) =
            prepare_gemm_batch(batch.clone(), GroupedOptions::default());
        let selected = auto_plan.selected_execution();
        assert_ne!(selected, GroupedExecution::Auto);
        let (forced_calls, forced_bytes, forced_plan) =
            prepare_gemm_batch(batch, GroupedOptions::default().with_execution(selected));
        assert_eq!(forced_plan.selected_execution(), selected);
        if count >= 2 {
            assert_eq!(
                auto_plan.summary().run_coverage,
                1.0,
                "descriptor must be run-capable ({count} jobs)"
            );
        }
        // Auto must not allocate beyond the route it selected: with an empty
        // table that is PerJob (no run vector for eligibility); once a host row
        // selects StridedRuns or Fused, it matches that forced route instead.
        assert_eq!(
            auto_calls, forced_calls,
            "Auto must match {selected:?} allocation count ({count} jobs)"
        );
        assert_eq!(
            auto_bytes, forced_bytes,
            "Auto must match {selected:?} requested bytes ({count} jobs)"
        );
        if selected == GroupedExecution::PerJob {
            match single_calls {
                None => single_calls = Some(auto_calls),
                Some(base) => assert_eq!(
                    auto_calls, base,
                    "run-capable GemmBatch ({count} jobs) must not allocate extra run vectors vs 1 job"
                ),
            }
        }
    }
}
