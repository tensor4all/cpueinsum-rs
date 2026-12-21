use super::*;
use std::cell::Cell;

/// Thread-local allocation counter for the non-empty-table `Auto` batch-path
/// test. It counts only the armed window on the measuring thread, matching the
/// integration allocation gates, but lives in the unit-test binary so the test
/// can inject a synthetic fitted row without shipping one.
mod counting_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    pub(super) struct Counting;

    thread_local! {
        static ARMED: Cell<u32> = const { Cell::new(0) };
        static CALLS: Cell<usize> = const { Cell::new(0) };
        static BYTES: Cell<usize> = const { Cell::new(0) };
    }

    fn count(bytes: usize) {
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

    struct Armed;

    impl Drop for Armed {
        fn drop(&mut self) {
            ARMED.with(|armed| armed.set(0));
        }
    }

    pub(super) fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
        let calls = CALLS.with(Cell::get);
        let bytes = BYTES.with(Cell::get);
        ARMED.with(|armed| armed.set(1));
        let armed = Armed;
        let value = f();
        drop(armed);
        (
            value,
            CALLS.with(Cell::get) - calls,
            BYTES.with(Cell::get) - bytes,
        )
    }
}

thread_local! {
    pub(super) static PLAN_CONSTRUCTIONS: Cell<usize> = const { Cell::new(0) };
    pub(super) static BOUNDS_VISITS: Cell<usize> = const { Cell::new(0) };
    pub(super) static PLACEMENTS: Cell<usize> = const { Cell::new(0) };
}

fn bounds(job: usize) -> Error {
    Error::Grouped(GroupedError::Bounds {
        job,
        operand: GroupedOperand::Lhs,
        end: job + 1,
        available: job,
    })
}

#[test]
fn lowest_job_id_wins_in_any_arrival_order() {
    // Lane children fail in scheduling order, so the reduction must not
    // depend on it.
    for order in [[5usize, 2, 9], [2, 5, 9], [9, 5, 2], [9, 2, 5]] {
        let mut slot = None;
        for job in order {
            keep_lowest(&mut slot, job, bounds(job));
        }
        match slot {
            Some((job, error)) => {
                assert_eq!(job, 2, "arrival order {order:?}");
                assert!(
                    matches!(error, Error::Grouped(GroupedError::Bounds { job: 2, .. })),
                    "arrival order {order:?}"
                );
            }
            None => panic!("a failure was recorded for order {order:?}"),
        }
    }
}

#[test]
fn two_hundred_jobs_construct_exactly_three_children() {
    for (count, geometries) in [(0, 0), (1, 1), (17, 17), (200, 3)] {
        let jobs: Vec<_> = (0..count)
            .map(|id| GroupedGemmJob::new(0, 0, (count - 1 - id) * 64, id % geometries + 2, 2, 2))
            .collect();
        PLAN_CONSTRUCTIONS.with(|counter| counter.set(0));
        let plan = GroupedPlan::<f64>::new(&jobs, &PlanConfig::default()).unwrap();
        let constructed = PLAN_CONSTRUCTIONS.with(Cell::get);
        println!(
            "jobs={count}, geometries={geometries}, constructed={constructed}, child_capacity={}",
            plan.plans.capacity()
        );
        assert_eq!(constructed, geometries);
        assert_eq!(plan.plans.len(), geometries);
        assert_eq!(plan.plans.capacity(), geometries);
        assert_eq!(plan.meta.jobs.len(), count);
        for a in &plan.meta.jobs {
            for b in &plan.meta.jobs {
                assert_eq!(
                    a.plan == b.plan,
                    jobs[a.meta.id].rows == jobs[b.meta.id].rows
                );
            }
        }
    }
}

#[test]
fn empty_and_unit_reduction_have_distinct_children_in_both_orders() {
    for reverse in [false, true] {
        let mut jobs = [
            GroupedGemmJob::new(0, 0, 0, 2, 0, 2),
            GroupedGemmJob::new(0, 0, 4, 2, 1, 2),
        ];
        if reverse {
            jobs[0].out_offset = 4;
            jobs[1].out_offset = 0;
        }
        let plan = GroupedPlan::<f64>::new(&jobs, &PlanConfig::default()).unwrap();
        assert_eq!(plan.plans.len(), 2);
        assert_ne!(plan.meta.jobs[0].plan, plan.meta.jobs[1].plan);
        let mut out = [f64::NAN; 8];
        plan.execute_into(&mut Exec::serial(), 1.0, &[1.0, 2.0], &[3.0, 4.0], &mut out)
            .unwrap();
        assert_eq!(&out[jobs[0].out_offset..jobs[0].out_offset + 4], &[0.0; 4]);
        assert_eq!(
            &out[jobs[1].out_offset..jobs[1].out_offset + 4],
            &[3.0, 6.0, 4.0, 8.0]
        );
    }
}

#[test]
fn aggregate_bounds_skip_scan_but_short_buffers_keep_lowest_id() {
    let jobs = [
        GroupedGemmJob::new(2, 2, 2, 1, 1, 1),
        GroupedGemmJob::new(0, 0, 0, 1, 1, 1),
    ];
    let plan = GroupedPlan::<f64>::new(&jobs, &PlanConfig::default()).unwrap();
    let data = [2.0; 4];
    for len in [3, 4] {
        let mut out = [7.0; 4];
        BOUNDS_VISITS.with(|counter| counter.set(0));
        plan.execute_into(
            &mut Exec::serial(),
            1.0,
            &data[..len],
            &data[..len],
            &mut out[..len],
        )
        .unwrap();
        assert_eq!(BOUNDS_VISITS.with(Cell::get), 0);
        assert_eq!(out, [4.0, 7.0, 4.0, 7.0]);
    }
    for (lhs_len, rhs_len, out_len, operand) in [
        (2, 4, 4, GroupedOperand::Lhs),
        (4, 2, 4, GroupedOperand::Rhs),
        (4, 4, 2, GroupedOperand::Output),
        (0, 0, 0, GroupedOperand::Lhs),
    ] {
        let mut out = [7.0; 4];
        BOUNDS_VISITS.with(|counter| counter.set(0));
        let error = plan
            .execute_into(
                &mut Exec::serial(),
                1.0,
                &data[..lhs_len],
                &data[..rhs_len],
                &mut out[..out_len],
            )
            .unwrap_err();
        assert!(
            matches!(error, Error::Grouped(GroupedError::Bounds {job: 0, operand: got, ..}) if got == operand)
        );
        assert_eq!(BOUNDS_VISITS.with(Cell::get), jobs.len());
        assert_eq!(out, [7.0; 4]);
    }
}

#[test]
fn child_index_conversion_is_checked() {
    assert_eq!(child_index(7, 0).unwrap(), 0);
    assert_eq!(child_index(7, u32::MAX as usize).unwrap(), u32::MAX);
    #[cfg(target_pointer_width = "64")]
    assert!(matches!(
        child_index(7, u32::MAX as usize + 1),
        Err(Error::Grouped(GroupedError::Overflow {
            job: 7,
            what: "child index"
        }))
    ));
}

fn runs_on() -> GroupedOptions {
    GroupedOptions::default().with_strided_runs(true)
}

#[test]
fn a_batched_run_is_one_item_with_one_batched_child() {
    // 64 jobs of one geometry in one run: one geometry child, one run child,
    // and one execution item instead of 64.
    let jobs: Vec<_> = (0..64)
        .map(|i| GroupedGemmJob::new(4 * i, 4 * i, 4 * i, 2, 2, 2))
        .collect();
    PLAN_CONSTRUCTIONS.with(|counter| counter.set(0));
    let plan = GroupedPlan::<f64>::new_with_options(
        &jobs,
        [Op::Identity; 3],
        &PlanConfig::default(),
        runs_on(),
    )
    .unwrap();
    // The geometry child goes through `ChildKey::build`; the run child is
    // planned from its own problem.
    assert_eq!(PLAN_CONSTRUCTIONS.with(Cell::get), 1);
    assert_eq!(plan.plans.len(), 2);
    assert_eq!(plan.meta.item_count(), 1);
    let item = plan.meta.item(0);
    assert_eq!((item.id, item.plan), (0, 1));
    assert_eq!((item.out.start, item.out.len, item.out.origin), (0, 256, 0));
    let problem = plan.plans[1].problem();
    assert_eq!(problem.a().layout().dims(), &[2, 2, 64]);
    assert_eq!(problem.d().layout().strides(), &[1, 2, 4]);
    assert_eq!(plan.meta.max_item_work, 64 * 8);
}

#[test]
fn equal_runs_share_one_child() {
    // Two runs of three 2x2x2 jobs with the same strides, and a third of two:
    // two run children, ordered by key, each naming its lowest first id.
    let family = |base: usize, count: usize| {
        (0..count)
            .map(move |i| GroupedGemmJob::new(base + 4 * i, base + 4 * i, base + 4 * i, 2, 2, 2))
    };
    let separator = |out| GroupedGemmJob::new(0, 0, out, 1, 1, 1);
    let mut jobs: Vec<_> = family(0, 3).collect();
    jobs.push(separator(12));
    jobs.extend(family(16, 3));
    jobs.push(separator(28));
    jobs.extend(family(32, 2));
    let prepared = GroupedPlan::<f64>::prepare_jobs_with(&jobs, runs_on()).unwrap();
    assert_eq!(prepared.strided_runs().len(), 3);
    let children: Vec<_> = prepared
        .run_children
        .iter()
        .map(|c| (c.len, c.stride, c.id))
        .collect();
    assert_eq!(children, [(2, [4, 4, 4], 8), (3, [4, 4, 4], 0)]);
    // Items: run, separator, run, separator, run.
    assert_eq!(prepared.item_count(), 5);
    let plans: Vec<_> = (0..5).map(|i| prepared.item(i).plan).collect();
    let (run2, run3) = (
        prepared.children.len() as u32,
        prepared.children.len() as u32 + 1,
    );
    assert_eq!(plans[0], run3);
    assert_eq!(plans[2], run3);
    assert_eq!(plans[4], run2);
}

#[test]
fn run_windows_cover_descending_and_shared_inputs() {
    assert_eq!(
        {
            let w = Window::run(12, 4, -4, 4);
            (w.start, w.len, w.origin)
        },
        (0, 16, 12)
    );
    let w = Window::run(5, 4, 0, 3);
    assert_eq!((w.start, w.len, w.origin), (5, 4, 0));
    let w = Window::run(7, 0, 9, 3);
    assert_eq!((w.start, w.len, w.origin), (7, 0, 0));
}

#[test]
fn a_forced_run_grant_keeps_single_jobs_serial_in_both_loops() {
    // The width `Auto` grants batched runs depends on the host's cost model,
    // so force it here: two lanes or one, two threads per item, the run grant
    // policy. The single job between the runs must give the per-job route's
    // bits in the serial loop and in the lane loop; run jobs agree to rounding.
    let run = |base: usize| {
        (0..4).map(move |i| GroupedGemmJob::new(base + 4 * i, base + 4 * i, base + 4 * i, 2, 2, 2))
    };
    let mut jobs: Vec<_> = run(0).collect();
    jobs.push(GroupedGemmJob::new(0, 0, 16, 6, 5, 4));
    jobs.extend(run(40));
    let per_job = GroupedPlan::<f64>::new(&jobs, &PlanConfig::default()).unwrap();
    let routed = GroupedPlan::<f64>::new_with_options(
        &jobs,
        [Op::Identity; 3],
        &PlanConfig::default(),
        runs_on(),
    )
    .unwrap();
    assert_eq!(routed.strided_runs().len(), 2);
    let value = |i: usize| ((i * 37 % 101) as f64).sqrt() - 4.3;
    let lhs: Vec<f64> = (0..per_job.required_lhs_len()).map(value).collect();
    let rhs: Vec<f64> = (0..per_job.required_rhs_len())
        .map(|i| value(i + 7))
        .collect();
    let initial: Vec<f64> = (0..per_job.required_out_len())
        .map(|i| value(i + 3))
        .collect();
    let mut reference = initial.clone();
    per_job
        .execute_into_accum(&mut Exec::serial(), 0.7, &lhs, &rhs, 0.3, &mut reference)
        .unwrap();
    let single = 16..16 + 24;
    let thread_pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let pool = crate::Pool::borrow(&thread_pool);
    for lanes in [1, 2] {
        let widths = Widths {
            lanes,
            item_threads: 2,
            item_policy: Some(BatchPolicy::default()),
            placed: None,
        };
        assert!(widths.single_context(&Exec::serial()).is_some());
        let mut exec = Exec::new(&pool, 4).unwrap();
        let mut out = initial.clone();
        let (route, _) = routed
            .run_items(
                &mut exec,
                widths,
                (0.7, OutputContract::Initialized),
                &lhs,
                &rhs,
                &mut out,
                |item, exec| run_item(item, exec, 0.7, 0.3, SliceAccumulationSource::Output),
            )
            .unwrap();
        assert_eq!(route, grouped_route(lanes, 2));
        let bits = |v: &[f64]| {
            v[single.clone()]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&out), bits(&reference), "{lanes} lanes");
        for (a, b) in out.iter().zip(&reference) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{lanes} lanes");
        }
    }
}

#[test]
fn a_warm_call_reuses_its_placement_until_the_context_changes() {
    // One dominant job and three small ones: wide enough that `Auto` places.
    let jobs = [
        GroupedGemmJob::new(0, 0, 0, 192, 192, 192),
        GroupedGemmJob::new(0, 0, 192 * 192, 8, 8, 8),
        GroupedGemmJob::new(0, 0, 192 * 192 + 64, 8, 8, 8),
        GroupedGemmJob::new(0, 0, 192 * 192 + 128, 8, 8, 8),
    ];
    let plan = GroupedPlan::<f64>::new(&jobs, &PlanConfig::packed()).unwrap();
    let (lhs, rhs) = (vec![1.0; 192 * 192], vec![1.0; 192 * 192]);
    let mut out = vec![0.0; plan.required_out_len()];
    let thread_pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let pool = crate::Pool::borrow(&thread_pool);
    let placements = |exec: &mut Exec<'_>, out: &mut [f64], alpha: f64| {
        PLACEMENTS.with(|count| count.set(0));
        plan.execute_into(exec, alpha, &lhs, &rhs, out).unwrap();
        PLACEMENTS.with(Cell::get)
    };
    let mut exec = Exec::new(&pool, 4).unwrap();
    assert_eq!(placements(&mut exec, &mut out, 1.0), 1);
    assert_eq!(placements(&mut exec, &mut out, 1.0), 0);
    assert_eq!(placements(&mut exec, &mut out, 2.0), 0);
    // A zero alpha makes every child output-only: another placement input.
    assert_eq!(placements(&mut exec, &mut out, 0.0), 1);
    let mut narrower = Exec::new(&pool, 3).unwrap();
    assert_eq!(placements(&mut narrower, &mut out, 1.0), 1);
    assert_eq!(placements(&mut narrower, &mut out, 1.0), 0);
}

#[test]
fn grouped_summary_is_independent_of_route() {
    let jobs = [
        GroupedGemmJob::new(0, 0, 0, 2, 2, 2),
        GroupedGemmJob::new(4, 4, 4, 2, 2, 2),
        GroupedGemmJob::new(0, 0, 8, 1, 1, 1),
    ];
    let prepared = GroupedPlan::<f64>::prepare_jobs(&jobs).unwrap();
    for execution in [GroupedExecution::PerJob, GroupedExecution::Fused] {
        let forced = GroupedPlan::<f64>::prepare_jobs_with(
            &jobs,
            GroupedOptions::default().with_execution(execution),
        )
        .unwrap();
        assert_eq!(forced.summary(), prepared.summary());
    }
    assert_eq!(
        prepared.summary(),
        &GroupedSummary {
            job_count: 3,
            distinct_geometries: 2,
            job_work: vec![1, 8, 8],
            largest_job_work_share: 8.0 / 17.0,
            run_coverage: 2.0 / 3.0,
        }
    );
}

#[test]
fn fused_matches_auto_and_checks_before_writing() {
    let jobs = [
        GroupedGemmJob::new(0, 0, 0, 2, 2, 2),
        GroupedGemmJob::new(0, 0, 4, 1, 1, 1),
    ];
    let cfg = PlanConfig::default();
    let options = GroupedOptions::default().with_execution(GroupedExecution::Fused);
    let fused =
        GroupedPlan::<f64>::new_with_options(&jobs, Default::default(), &cfg, options).unwrap();
    let auto = GroupedPlan::<f64>::new(&jobs, &cfg).unwrap();
    let mut exec = Exec::serial();
    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [5.0, 6.0, 7.0, 8.0];
    let correct = [23.0, 34.0, 31.0, 46.0, 5.0];
    let mut out = [99.0; 5];
    assert!(matches!(
        fused.execute_into(&mut exec, 1.0, &a[..3], &b, &mut out),
        Err(Error::Grouped(GroupedError::Bounds { job: 0, .. }))
    ));
    assert_eq!(out, [99.0; 5]);
    assert!(matches!(
        fused
            .execute_into(&mut exec, 1.0, &a, &b, &mut out)
            .unwrap(),
        GroupedRoute::Fused(_)
    ));
    assert_eq!(out, correct);
    assert_eq!(
        auto.execute_into(&mut exec, 1.0, &a, &b, &mut out).unwrap(),
        GroupedRoute::Serial
    );
    assert_eq!(out, correct);
    fused
        .execute_into_accum(&mut exec, 1.0, &a, &b, 2.0, &mut out)
        .unwrap();
    assert_eq!(out, correct.map(|x| 3.0 * x));
    let mut storage = [MaybeUninit::uninit(); 5];
    let (fresh, route) = fused
        .execute_uninit(&mut exec, 1.0, &a, &b, 0.0, &mut storage)
        .unwrap();
    assert!(matches!(route, GroupedRoute::Fused(_)));
    assert_eq!(fresh, correct);
    assert!(matches!(
        GroupedPlan::<f64>::new_with_options(&jobs, [Op::Conjugate; 3], &cfg, options),
        Err(Error::Grouped(GroupedError::FusedUnavailable { .. }))
    ));
}

#[test]
fn per_job_execution_ignores_the_strided_run_partition() {
    // Eight jobs of one geometry form one strided run under `Auto`.
    let jobs: Vec<_> = (0..8)
        .map(|i| GroupedGemmJob::new(4 * i, 4 * i, 4 * i, 2, 2, 2))
        .collect();
    let cfg = PlanConfig::default();
    let batched =
        GroupedPlan::<f64>::new_with_options(&jobs, [Op::Identity; 3], &cfg, runs_on()).unwrap();
    assert_eq!(batched.strided_runs().len(), 1);
    let per_job = GroupedPlan::<f64>::new_with_options(
        &jobs,
        [Op::Identity; 3],
        &cfg,
        runs_on().with_execution(GroupedExecution::PerJob),
    )
    .unwrap();
    assert!(
        per_job.strided_runs().is_empty(),
        "a forced per-job route plans no run"
    );
    let value = |i: usize| ((i * 29 % 71) as f64) - 3.5;
    let lhs: Vec<f64> = (0..per_job.required_lhs_len()).map(value).collect();
    let rhs: Vec<f64> = (0..per_job.required_rhs_len())
        .map(|i| value(i + 5))
        .collect();
    let empty = vec![0.0; per_job.required_out_len()];
    // Bit-identical to the legacy per-job plan: the forced route is the same
    // per-job execution, not the batched one.
    let legacy = GroupedPlan::<f64>::new(&jobs, &cfg).unwrap();
    let mut expected = empty.clone();
    legacy
        .execute_into(&mut Exec::serial(), 1.0, &lhs, &rhs, &mut expected)
        .unwrap();
    let mut out = empty.clone();
    let route = per_job
        .execute_into(&mut Exec::serial(), 1.0, &lhs, &rhs, &mut out)
        .unwrap();
    assert_eq!(route, GroupedRoute::Serial);
    assert_eq!(
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let mut batched_out = empty;
    batched
        .execute_into(&mut Exec::serial(), 1.0, &lhs, &rhs, &mut batched_out)
        .unwrap();
    for (a, b) in batched_out.iter().zip(&out) {
        assert!(
            (a - b).abs() <= 1e-12 * a.abs().max(1.0),
            "batched vs per job"
        );
    }
}

/// Small integer-valued fixture shared by the route tests: a strided run of
/// three 2x3x2 jobs, one 3x4x5 job, one 1x1x1 job and one job with an empty
/// contraction, covering `out` exactly once from 0.
fn route_fixture_jobs() -> [GroupedGemmJob; 6] {
    [
        GroupedGemmJob::new(0, 0, 0, 2, 3, 2),
        GroupedGemmJob::new(6, 6, 4, 2, 3, 2),
        GroupedGemmJob::new(12, 12, 8, 2, 3, 2),
        GroupedGemmJob::new(18, 18, 12, 3, 4, 5),
        GroupedGemmJob::new(0, 1, 27, 1, 1, 1),
        GroupedGemmJob::new(0, 0, 28, 2, 0, 2),
    ]
}

/// A prepare-time width no shipped fitted row is routed at, so plain `Auto`
/// keeps the legacy per-job route on every host.
const UNROUTED_WIDTH: usize = 2;

/// Every route a caller can ask for, by name.
fn route_options() -> [(&'static str, GroupedOptions); 5] {
    assert!(route_select::FITTED_ROWS
        .iter()
        .all(|row| !row.fitted_widths.contains(&UNROUTED_WIDTH)));
    [
        (
            "auto",
            GroupedOptions::default().with_expected_width(UNROUTED_WIDTH),
        ),
        ("auto+runs", runs_on()),
        (
            "per-job",
            runs_on().with_execution(GroupedExecution::PerJob),
        ),
        (
            "strided-runs",
            GroupedOptions::default().with_execution(GroupedExecution::StridedRuns),
        ),
        ("fused", runs_on().with_execution(GroupedExecution::Fused)),
    ]
}

/// Exact column-major reference `alpha * A * B + beta * C0` in integer
/// complex arithmetic: `(re, im)` pairs, `im` zero for real fixtures.
fn integer_reference(
    jobs: &[GroupedGemmJob],
    alpha: (i64, i64),
    lhs: &[(i64, i64)],
    rhs: &[(i64, i64)],
    beta: (i64, i64),
    initial: &[(i64, i64)],
) -> Vec<(i64, i64)> {
    let mul = |a: (i64, i64), b: (i64, i64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let add = |a: (i64, i64), b: (i64, i64)| (a.0 + b.0, a.1 + b.1);
    let mut out = initial.to_vec();
    for job in jobs {
        let (m, k, n) = (job.rows, job.contracted, job.cols);
        for c in 0..n {
            for r in 0..m {
                let mut sum = (0, 0);
                for l in 0..k {
                    let a = lhs[job.lhs_offset + r + m * l];
                    let b = rhs[job.rhs_offset + l + k * c];
                    sum = add(sum, mul(a, b));
                }
                let o = job.out_offset + r + m * c;
                out[o] = add(mul(alpha, sum), mul(beta, initial[o]));
            }
        }
    }
    out
}

fn routes_agree_bit_for_bit<T>(complex: bool, make: fn((i64, i64)) -> T, bits: fn(&T) -> [u64; 2])
where
    T: Scalar + Copy + PartialEq + core::fmt::Debug,
{
    let jobs = route_fixture_jobs();
    let cfg = PlanConfig::default();
    let im = |v: i64| if complex { v } else { 0 };
    let lhs: Vec<(i64, i64)> = (0..30)
        .map(|i| ((i * 7 % 11) - 5, im((i * 3 % 5) - 2)))
        .collect();
    let rhs: Vec<(i64, i64)> = (0..38)
        .map(|i| ((i * 5 % 9) - 4, im((i * 2 % 7) - 3)))
        .collect();
    let initial: Vec<(i64, i64)> = (0..32)
        .map(|i| ((i * 3 % 7) - 3, im((i % 4) - 1)))
        .collect();
    let (alpha, beta) = ((2, im(-1)), (-3, im(1)));
    let accum = integer_reference(&jobs, alpha, &lhs, &rhs, beta, &initial);
    let into = integer_reference(&jobs, alpha, &lhs, &rhs, (0, 0), &initial);
    let to_t = |v: &[(i64, i64)]| v.iter().copied().map(make).collect::<Vec<T>>();
    let (lhs, rhs, initial) = (to_t(&lhs), to_t(&rhs), to_t(&initial));
    let (alpha, beta) = (make(alpha), make(beta));
    let to_bits = |v: &[T]| v.iter().map(bits).collect::<Vec<_>>();
    // Values are exact integers, so every route must equal the reference by
    // value; the signs of zeros (`beta * 0` with negative `beta`) are not
    // fixed by an integer reference, so bits are pinned route against route.
    let expected = [to_t(&into), to_t(&accum)];
    let mut baseline: Option<[Vec<[u64; 2]>; 3]> = None;

    let thread_pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let pool = crate::Pool::borrow(&thread_pool);
    for (name, options) in route_options() {
        let plan =
            GroupedPlan::<T>::new_with_options(&jobs, [Op::Identity; 3], &cfg, options).unwrap();
        assert_eq!(plan.required_lhs_len(), 30, "{name}");
        assert_eq!(plan.required_rhs_len(), 38, "{name}");
        assert_eq!(plan.required_out_len(), 32, "{name}");
        assert_eq!(
            plan.strided_runs().len(),
            usize::from(name == "auto+runs" || name == "strided-runs"),
            "{name}"
        );
        let expected_selected = match name {
            "auto" | "per-job" => GroupedExecution::PerJob,
            "auto+runs" | "strided-runs" => GroupedExecution::StridedRuns,
            "fused" => GroupedExecution::Fused,
            other => panic!("unexpected route {other}"),
        };
        assert_eq!(plan.selected_execution(), expected_selected, "{name}");
        for threads in [1, 4] {
            let mut exec = if threads == 1 {
                Exec::serial()
            } else {
                Exec::new(&pool, threads).unwrap()
            };
            let mut into = initial.clone();
            let route = plan
                .execute_into(&mut exec, alpha, &lhs, &rhs, &mut into)
                .unwrap();
            assert_eq!(
                matches!(route, GroupedRoute::Fused(_)),
                name == "fused",
                "{name}: {route:?}"
            );
            assert_eq!(into, expected[0], "{name} into, {threads} threads");
            let mut accum = initial.clone();
            plan.execute_into_accum(&mut exec, alpha, &lhs, &rhs, beta, &mut accum)
                .unwrap();
            assert_eq!(accum, expected[1], "{name} accum, {threads} threads");
            let mut storage = [MaybeUninit::<T>::uninit(); 32];
            let (fresh, _) = plan
                .execute_uninit(&mut exec, alpha, &lhs, &rhs, T::default(), &mut storage)
                .unwrap();
            assert_eq!(*fresh, *expected[0], "{name} uninit, {threads} threads");
            let got = [to_bits(&into), to_bits(&accum), to_bits(fresh)];
            match &baseline {
                None => baseline = Some(got),
                Some(first) => assert_eq!(&got, first, "{name} bits, {threads} threads"),
            }
        }
    }
}

#[test]
fn every_route_gives_the_same_bits_on_integer_fixtures() {
    #[cfg(any(feature = "dtype-c64", feature = "dtype-c32"))]
    use num_complex::Complex;
    #[cfg(feature = "dtype-f64")]
    routes_agree_bit_for_bit::<f64>(false, |v| v.0 as f64, |x| [x.to_bits(), 0]);
    #[cfg(feature = "dtype-f32")]
    routes_agree_bit_for_bit::<f32>(false, |v| v.0 as f32, |x| [x.to_bits().into(), 0]);
    #[cfg(feature = "dtype-c64")]
    routes_agree_bit_for_bit::<Complex<f64>>(
        true,
        |v| Complex::new(v.0 as f64, v.1 as f64),
        |x| [x.re.to_bits(), x.im.to_bits()],
    );
    #[cfg(feature = "dtype-c32")]
    routes_agree_bit_for_bit::<Complex<f32>>(
        true,
        |v| Complex::new(v.0 as f32, v.1 as f32),
        |x| [x.re.to_bits().into(), x.im.to_bits().into()],
    );
}

#[test]
fn a_forced_fused_route_the_plan_cannot_serve_is_refused_at_preparation() {
    let jobs = route_fixture_jobs();
    let cfg = PlanConfig::default();
    let fused = GroupedOptions::default().with_execution(GroupedExecution::Fused);
    let unavailable = |reason| Some(GroupedError::FusedUnavailable { reason });
    // Any conjugated operand: the fused descriptor carries identity ops only.
    for slot in 0..3 {
        let mut ops = [Op::Identity; 3];
        ops[slot] = Op::Conjugate;
        let plan =
            GroupedPlan::<num_complex::Complex<f64>>::new_with_options(&jobs, ops, &cfg, fused);
        assert_eq!(
            grouped_err(plan),
            unavailable("caller-supplied children or non-identity ops"),
            "op slot {slot}"
        );
        // The per-job route serves the same request.
        let per_job = GroupedOptions::default().with_execution(GroupedExecution::PerJob);
        GroupedPlan::<num_complex::Complex<f64>>::new_with_options(&jobs, ops, &cfg, per_job)
            .unwrap();
    }
    // Caller-supplied children: refused before the callback is ever asked.
    let prepared = GroupedPlan::<f64>::prepare_jobs_with(&jobs, fused).unwrap();
    let mut asked = 0;
    let plan = GroupedPlan::<f64>::from_prepared_with(prepared, [Op::Identity; 3], &cfg, |key| {
        asked += 1;
        key.build().map(Arc::new)
    });
    assert_eq!(
        grouped_err(plan),
        unavailable("caller-supplied children or non-identity ops")
    );
    assert_eq!(asked, 0);
    // A caller partition: tcontract's fused executor claims its own work.
    let partitioned = PlanConfig {
        partition: Some(tcontract::Partition::StaticGrid {
            pin: None,
            align_c_lines: false,
        }),
        ..PlanConfig::default()
    };
    assert!(matches!(
        GroupedPlan::<f64>::new_with_options(&jobs, [Op::Identity; 3], &partitioned, fused),
        Err(Error::Contract {
            step: 0,
            source: tcontract::Error::Config(_)
        })
    ));
}

#[test]
fn refused_calls_leave_the_output_untouched_on_every_route() {
    let jobs = route_fixture_jobs();
    let cfg = PlanConfig::default();
    let (lhs, rhs) = ([1.0; 30], [1.0; 38]);
    let sentinel = [7.0; 32];
    for (name, options) in route_options() {
        let plan =
            GroupedPlan::<f64>::new_with_options(&jobs, [Op::Identity; 3], &cfg, options).unwrap();
        let mut exec = Exec::serial();
        let mut out = sentinel;
        // Lowest original job id whose range leaves the short buffer.
        assert_eq!(
            grouped_err(plan.execute_into(&mut exec, 1.0, &lhs[..29], &rhs, &mut out)),
            Some(GroupedError::Bounds {
                job: 3,
                operand: GroupedOperand::Lhs,
                end: 30,
                available: 29,
            }),
            "{name}"
        );
        assert_eq!(
            grouped_err(plan.execute_into_accum(&mut exec, 1.0, &lhs, &rhs[..37], 2.0, &mut out)),
            Some(GroupedError::Bounds {
                job: 3,
                operand: GroupedOperand::Rhs,
                end: 38,
                available: 37,
            }),
            "{name}"
        );
        assert_eq!(
            grouped_err(plan.execute_into(&mut exec, 1.0, &lhs, &rhs, &mut out[..31])),
            Some(GroupedError::Bounds {
                job: 5,
                operand: GroupedOperand::Output,
                end: 32,
                available: 31,
            }),
            "{name}"
        );
        assert_eq!(out, sentinel, "{name}");
        // Fresh-output refusals: `MaybeUninit` storage cannot be read back
        // under `forbid(unsafe_code)`, so the typed error is what is pinned;
        // both rules are checked before the first write (see `execute_uninit`).
        let mut storage = [MaybeUninit::<f64>::uninit(); 32];
        assert_eq!(
            grouped_err(
                plan.execute_uninit(&mut exec, 1.0, &lhs, &rhs, 1.0, &mut storage)
                    .map(|_| ())
            ),
            Some(GroupedError::NonzeroBeta),
            "{name}"
        );
        let mut longer = [MaybeUninit::<f64>::uninit(); 33];
        assert_eq!(
            grouped_err(
                plan.execute_uninit(&mut exec, 1.0, &lhs, &rhs, 0.0, &mut longer)
                    .map(|_| ())
            ),
            Some(GroupedError::FreshCoverage),
            "{name}"
        );
    }
}

/// The grouped error of a refused call; panics on success or another error.
fn grouped_err<T>(result: Result<T>) -> Option<GroupedError> {
    match result {
        Ok(_) => None,
        Err(Error::Grouped(error)) => Some(error),
        Err(other) => panic!("expected a grouped error, got {other:?}"),
    }
}

#[test]
fn a_forced_strided_runs_route_without_runs_is_refused_at_preparation() {
    // Two distinct geometries: no batched strided run can be formed.
    let jobs = [
        GroupedGemmJob::new(0, 0, 0, 2, 2, 2),
        GroupedGemmJob::new(0, 0, 4, 1, 1, 1),
    ];
    let forced = GroupedOptions::default().with_execution(GroupedExecution::StridedRuns);
    let err =
        GroupedPlan::<f64>::new_with_options(&jobs, [Op::Identity; 3], &Default::default(), forced);
    assert_eq!(
        grouped_err(err),
        Some(GroupedError::StridedRunsUnavailable {
            reason: "batch forms no batched strided run",
        })
    );
    // An empty batch also has no strided run.
    let empty = GroupedPlan::<f64>::prepare_jobs_with(&[], forced);
    assert!(matches!(
        grouped_err(empty),
        Some(GroupedError::StridedRunsUnavailable { .. })
    ));
}

/// Exact integer reference for a `GemmBatch` with arbitrary `Trans` ops and
/// leading dimensions `(lda, ldb, ldc)`.
fn batch_integer_reference(
    batch: &GemmBatch,
    alpha: (i64, i64),
    lhs: &[(i64, i64)],
    rhs: &[(i64, i64)],
    beta: (i64, i64),
    initial: &[(i64, i64)],
    complex: bool,
) -> Vec<(i64, i64)> {
    let mul = |a: (i64, i64), b: (i64, i64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let add = |a: (i64, i64), b: (i64, i64)| (a.0 + b.0, a.1 + b.1);
    let read = |buf: &[(i64, i64)], off: usize, r: usize, c: usize, ld: usize, t: Trans| {
        let idx = match t {
            Trans::N => off + r + c * ld,
            Trans::T | Trans::C => off + c + r * ld,
        };
        let v = buf[idx];
        match t {
            Trans::C if complex => (v.0, -v.1),
            _ => v,
        }
    };
    let ops = batch.ops();
    let mut out = initial.to_vec();
    for job in batch.jobs() {
        for c in 0..job.n {
            for r in 0..job.m {
                let mut sum = (0, 0);
                for l in 0..job.k {
                    let a = read(lhs, job.a_offset, r, l, job.lda, ops.a);
                    let b = read(rhs, job.b_offset, l, c, job.ldb, ops.b);
                    sum = add(sum, mul(a, b));
                }
                let o = job.c_offset + r + c * job.ldc;
                out[o] = add(mul(alpha, sum), mul(beta, initial[o]));
            }
        }
    }
    out
}

fn check_gemm_batch_routes<T>(complex: bool, make: fn((i64, i64)) -> T, bits: fn(&T) -> [u64; 2])
where
    T: Scalar + Copy + PartialEq + core::fmt::Debug,
{
    let scalar = scalar_kind(T::STORAGE);
    let cfg = PlanConfig::default();
    let im = |v: i64| if complex { v } else { 0 };
    let thread_pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let pool = crate::Pool::borrow(&thread_pool);

    for ops in [
        GemmOps {
            a: Trans::N,
            b: Trans::N,
        },
        GemmOps {
            a: Trans::T,
            b: Trans::N,
        },
        GemmOps {
            a: Trans::N,
            b: Trans::C,
        },
        GemmOps {
            a: Trans::C,
            b: Trans::T,
        },
    ] {
        // Two strided padded 2x2x3 jobs + one distinct 2x2x3 job with larger ldc
        // (same m,k,n, different ldc -> must get distinct children!).
        let lda_base = if ops.a == Trans::N { 3 } else { 4 };
        let ldb_base = if ops.b == Trans::N { 4 } else { 3 };
        let jobs = vec![
            GemmJob {
                a_offset: 0,
                b_offset: 0,
                c_offset: 0,
                m: 2,
                n: 2,
                k: 3,
                lda: lda_base,
                ldb: ldb_base,
                ldc: 3,
            },
            GemmJob {
                a_offset: 12,
                b_offset: 12,
                c_offset: 6,
                m: 2,
                n: 2,
                k: 3,
                lda: lda_base,
                ldb: ldb_base,
                ldc: 3,
            },
            GemmJob {
                a_offset: 0,
                b_offset: 0,
                c_offset: 12,
                m: 2,
                n: 2,
                k: 3,
                lda: lda_base,
                ldb: ldb_base,
                ldc: 4,
            },
        ];
        let batch = GemmBatch::new(scalar, ops, jobs).unwrap();
        let lhs_len = batch.required_len(Operand::A);
        let rhs_len = batch.required_len(Operand::B);
        let out_len = batch.required_len(Operand::C);
        let lhs_i: Vec<(i64, i64)> = (0..lhs_len)
            .map(|i| ((i as i64 * 5 % 7) - 3, im((i as i64 * 3 % 5) - 2)))
            .collect();
        let rhs_i: Vec<(i64, i64)> = (0..rhs_len)
            .map(|i| ((i as i64 * 3 % 7) - 3, im((i as i64 * 2 % 5) - 2)))
            .collect();
        let init_i: Vec<(i64, i64)> = (0..out_len)
            .map(|i| ((i as i64 % 5) - 2, im((i as i64 % 3) - 1)))
            .collect();
        let (alpha_i, beta_i) = ((2, im(-1)), (-1, im(2)));
        let want_accum =
            batch_integer_reference(&batch, alpha_i, &lhs_i, &rhs_i, beta_i, &init_i, complex);
        let want_into =
            batch_integer_reference(&batch, alpha_i, &lhs_i, &rhs_i, (0, 0), &init_i, complex);
        let to_t = |v: &[(i64, i64)]| v.iter().copied().map(make).collect::<Vec<T>>();
        let (lhs, rhs, init) = (to_t(&lhs_i), to_t(&rhs_i), to_t(&init_i));
        let (alpha, beta) = (make(alpha_i), make(beta_i));
        let expected = [to_t(&want_into), to_t(&want_accum)];
        let to_bits = |v: &[T]| v.iter().map(bits).collect::<Vec<_>>();
        let mut baseline: Option<[Vec<[u64; 2]>; 2]> = None;

        for execution in [
            GroupedExecution::PerJob,
            GroupedExecution::StridedRuns,
            GroupedExecution::Fused,
        ] {
            let opts = GroupedOptions::default().with_execution(execution);
            let plan = GroupedPlan::<T>::from_gemm_batch(batch.clone(), &cfg, opts).unwrap();
            assert_eq!(plan.selected_execution(), execution, "{ops:?}");
            // Distinct ldc => 2 distinct geometries (not collapsed into 1).
            assert_eq!(plan.summary().distinct_geometries, 2, "{ops:?}");
            // Padded ldc > m must be refused for execute_uninit before writing.
            let mut uninit = vec![MaybeUninit::<T>::uninit(); out_len];
            assert_eq!(
                grouped_err(
                    plan.execute_uninit(
                        &mut Exec::serial(),
                        alpha,
                        &lhs,
                        &rhs,
                        T::default(),
                        &mut uninit
                    )
                    .map(|_| ())
                ),
                Some(GroupedError::FreshCoverage),
                "{ops:?} {execution:?}"
            );
            for threads in [1, 4] {
                let mut exec = if threads == 1 {
                    Exec::serial()
                } else {
                    Exec::new(&pool, threads).unwrap()
                };
                let mut into = init.clone();
                let route = plan
                    .execute_into(&mut exec, alpha, &lhs, &rhs, &mut into)
                    .unwrap();
                assert_eq!(
                    matches!(route, GroupedRoute::Fused(_)),
                    execution == GroupedExecution::Fused
                );
                assert_eq!(into, expected[0], "{ops:?} {execution:?} into t={threads}");
                let mut accum = init.clone();
                plan.execute_into_accum(&mut exec, alpha, &lhs, &rhs, beta, &mut accum)
                    .unwrap();
                assert_eq!(
                    accum, expected[1],
                    "{ops:?} {execution:?} accum t={threads}"
                );
                let got = [to_bits(&into), to_bits(&accum)];
                match &baseline {
                    None => baseline = Some(got),
                    Some(first) => {
                        assert_eq!(&got, first, "{ops:?} {execution:?} bits t={threads}")
                    }
                }
            }
        }
    }
}

#[test]
fn gemm_batch_supports_trans_ops_leading_dims_and_all_routes() {
    #[cfg(any(feature = "dtype-c64", feature = "dtype-c32"))]
    use num_complex::Complex;
    #[cfg(feature = "dtype-f64")]
    check_gemm_batch_routes::<f64>(false, |v| v.0 as f64, |x| [x.to_bits(), 0]);
    #[cfg(feature = "dtype-f32")]
    check_gemm_batch_routes::<f32>(false, |v| v.0 as f32, |x| [x.to_bits().into(), 0]);
    #[cfg(feature = "dtype-c64")]
    check_gemm_batch_routes::<Complex<f64>>(
        true,
        |v| Complex::new(v.0 as f64, v.1 as f64),
        |x| [x.re.to_bits(), x.im.to_bits()],
    );
    #[cfg(feature = "dtype-c32")]
    check_gemm_batch_routes::<Complex<f32>>(
        true,
        |v| Complex::new(v.0 as f32, v.1 as f32),
        |x| [x.re.to_bits().into(), x.im.to_bits().into()],
    );

    // Scalar mismatch is refused before planning.
    let ops = GemmOps {
        a: Trans::N,
        b: Trans::N,
    };
    let f32_batch = GemmBatch::new(
        ScalarKind::F32,
        ops,
        vec![GemmJob::compact(ops, [0, 0, 0], 1, 1, 1)],
    )
    .unwrap();
    assert_eq!(
        grouped_err(GroupedPlan::<f64>::from_gemm_batch(
            f32_batch,
            &PlanConfig::default(),
            GroupedOptions::default(),
        )),
        Some(GroupedError::ScalarMismatch {
            expected: ScalarKind::F64,
            actual: ScalarKind::F32,
        })
    );
}

#[cfg(all(feature = "dtype-f64", feature = "dtype-f32"))]
#[test]
fn two_stage_prepared_metadata_preserves_scalar_and_rejects_mismatch() {
    let ops = GemmOps {
        a: Trans::N,
        b: Trans::N,
    };
    let f32_batch = GemmBatch::new(
        ScalarKind::F32,
        ops,
        vec![GemmJob::compact(ops, [0, 0, 0], 2, 2, 2)],
    )
    .unwrap();
    let prepared_batch = GroupedPlan::<f32>::prepare_batch(f32_batch).unwrap();
    let cfg = PlanConfig::default();

    // `from_prepared` must refuse F32 metadata when constructing an f64 plan,
    // even on the default Auto/PerJob route.
    assert_eq!(
        grouped_err(GroupedPlan::<f64>::from_prepared(
            prepared_batch.clone(),
            [Op::Identity; 3],
            &cfg,
        )),
        Some(GroupedError::ScalarMismatch {
            expected: ScalarKind::F64,
            actual: ScalarKind::F32,
        })
    );

    // `from_prepared_with` must refuse before invoking the child closure.
    let mut called = 0usize;
    assert_eq!(
        grouped_err(GroupedPlan::<f64>::from_prepared_with(
            prepared_batch,
            [Op::Identity; 3],
            &cfg,
            |key| {
                called += 1;
                key.build::<f64>().map(Arc::new)
            },
        )),
        Some(GroupedError::ScalarMismatch {
            expected: ScalarKind::F64,
            actual: ScalarKind::F32,
        })
    );
    assert_eq!(
        called, 0,
        "scalar mismatch must fail before building children"
    );

    // `prepare_jobs` also retains its scalar tag for two-stage construction.
    let prepared_jobs =
        GroupedPlan::<f32>::prepare_jobs(&[GroupedGemmJob::new(0, 0, 0, 2, 2, 2)]).unwrap();
    assert_eq!(
        grouped_err(GroupedPlan::<f64>::from_prepared(
            prepared_jobs,
            [Op::Identity; 3],
            &cfg,
        )),
        Some(GroupedError::ScalarMismatch {
            expected: ScalarKind::F64,
            actual: ScalarKind::F32,
        })
    );
}

#[test]
fn gemm_batch_caller_cache_keys_on_trans_and_leading_dims() {
    let ops = GemmOps {
        a: Trans::T,
        b: Trans::N,
    };
    let jobs = vec![
        GemmJob {
            a_offset: 0,
            b_offset: 0,
            c_offset: 0,
            m: 2,
            n: 2,
            k: 2,
            lda: 2,
            ldb: 2,
            ldc: 2,
        },
        GemmJob {
            a_offset: 0,
            b_offset: 0,
            c_offset: 4,
            m: 2,
            n: 2,
            k: 2,
            lda: 2,
            ldb: 2,
            ldc: 3,
        },
    ];
    let batch = GemmBatch::new(ScalarKind::F64, ops, jobs).unwrap();
    let mut keys = Vec::new();
    let plan = GroupedPlan::<f64>::from_gemm_batch_with(
        batch,
        &PlanConfig::default(),
        GroupedOptions::default(),
        |key| {
            keys.push(key.clone());
            key.build::<f64>().map(Arc::new)
        },
    )
    .unwrap();
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].gemm_ops(), ops);
    assert_eq!(keys[0].leading_dims(), (2, 2, 2));
    assert_eq!(keys[1].leading_dims(), (2, 2, 3));
    assert_ne!(keys[0], keys[1]);
    assert_eq!(plan.selected_execution(), GroupedExecution::PerJob);
}

fn synthetic_route_row(
    per_job_rate: f64,
    fused_rate: f64,
    fused_parallel_ns: f64,
    fused_gain_margin: f64,
    strided_runs: Option<route_select::RouteFit>,
) -> route_select::RouteTableRow {
    use t4a_cost::ItemFit;
    route_select::RouteTableRow {
        class: route_select::HostClassKey {
            vendor: "TestVendor",
            family: 6,
            model: 99,
            cpus: 2,
        },
        dtype: DType::F64,
        provenance: route_select::FitProvenance {
            corpus_digest: "synthetic-test-only",
            campaign_commit: "test",
            host: "synthetic-16t",
            cpu_mhz: 3000,
            nproc: 16,
        },
        default_width: 1,
        fitted_widths: &[1, 16],
        per_job: route_select::RouteFit {
            fit: ItemFit {
                fixed_ns: 200.0,
                muladds_per_ns: per_job_rate,
                parallel_ns: 1_000.0,
                per_width_ns: 20.0,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.0,
            },
            task_ns: 50.0,
            per_geometry_ns: 100.0,
            tile_muladds: 0.0,
        },
        fused: route_select::RouteFit {
            fit: ItemFit {
                fixed_ns: 500.0,
                muladds_per_ns: fused_rate,
                parallel_ns: fused_parallel_ns,
                per_width_ns: 10.0,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: fused_gain_margin,
            },
            task_ns: 10.0,
            per_geometry_ns: 20.0,
            tile_muladds: 1024.0,
        },
        strided_runs,
    }
}

/// Two-CPU `/proc/cpuinfo` text matching the synthetic row's class.
const TEST_CPUINFO: &str = "processor\t: 0\nvendor_id\t: TestVendor\ncpu family\t: 6\n\
model\t\t: 99\nmodel name\t: Test CPU\nflags\t\t: fpu vme de pse tsc msr pae mce cx8\n\n\
processor\t: 1\nvendor_id\t: TestVendor\ncpu family\t: 6\nmodel\t\t: 99\n";

fn parse_cpuinfo(text: &str) -> Option<route_select::HostCpu> {
    route_select::parse_cpuinfo_stream::<_, 4096>(text.as_bytes())
}

#[test]
fn cpuinfo_stream_parses_vendor_family_model_and_cpu_count() {
    let class = parse_cpuinfo(TEST_CPUINFO).unwrap();
    assert_eq!(class.vendor(), b"TestVendor");
    assert_eq!((class.family, class.model, class.cpus), (6, 99, 2));
    // A 32-byte buffer forces carry-over between reads and skips the
    // overlong `flags` line; the result is identical.
    assert_eq!(
        route_select::parse_cpuinfo_stream::<_, 32>(TEST_CPUINFO.as_bytes()),
        Some(class)
    );
    // No trailing newline on the last line.
    assert_eq!(
        parse_cpuinfo(TEST_CPUINFO.trim_end()).map(|c| c.model),
        Some(99)
    );
    assert_eq!(parse_cpuinfo("processor : 0\n"), None);
    assert_eq!(
        parse_cpuinfo("vendor_id : V\ncpu family : x\nmodel : 1\n"),
        None
    );
}

#[test]
fn host_cpu_detection_does_not_allocate() {
    // `HostCpu::detect` caches in a `OnceLock`; measure the uncached reader.
    let ((), calls, bytes) = counting_alloc::measure(|| {
        let _ = route_select::read_host_cpu_for_test();
    });
    assert_eq!((calls, bytes), (0, 0));
}

#[test]
fn host_row_lookup_matches_cpu_class_and_dtype() {
    let row = synthetic_route_row(10.0, 10.0, 1_000.0, 0.05, None);
    let table = [row];
    let exact = parse_cpuinfo(TEST_CPUINFO).unwrap();
    let wrong_cpus =
        parse_cpuinfo(&TEST_CPUINFO.replace("processor\t: 1", "processor\t: 1\nprocessor\t: 2"))
            .unwrap();
    assert_eq!(wrong_cpus.cpus, 3);
    assert_eq!(route_select::row_in(&table, &exact, DType::F64), Some(&row));
    assert_eq!(route_select::row_in(&table, &exact, DType::C64), None);
    assert_eq!(route_select::row_in(&table, &wrong_cpus, DType::F64), None);
}

#[test]
fn select_with_row_honours_strided_opt_in_and_fitted_widths() {
    use route_select::{select_with_row, RouteEligibility};
    // Two 2x2x2 jobs (8 multiply-adds each), one geometry, one strided run.
    let summary = GroupedSummary {
        job_count: 2,
        distinct_geometries: 1,
        job_work: vec![8, 8],
        largest_job_work_share: 0.5,
        run_coverage: 1.0,
    };
    let sr_fit = route_select::RouteFit {
        fit: t4a_cost::ItemFit {
            fixed_ns: 10.0,
            muladds_per_ns: 100.0,
            parallel_ns: 10.0,
            per_width_ns: 1.0,
            slow: 0.0,
            slow_per_width_ns: 0.0,
            gain_margin: 0.05,
        },
        task_ns: 1.0,
        per_geometry_ns: 1.0,
        tile_muladds: 0.0,
    };
    let per_job_row = synthetic_route_row(10.0, 10.0, 5_000.0, 10.0, None);
    let sr_row = synthetic_route_row(10.0, 10.0, 5_000.0, 10.0, Some(sr_fit));
    let both = RouteEligibility {
        fused: true,
        strided_runs: true,
    };
    let no_runs = RouteEligibility {
        fused: true,
        strided_runs: false,
    };
    let select = |row, width, eligible, legacy| {
        select_with_row(row, &summary, 16, false, width, eligible, legacy)
    };
    use GroupedExecution::{PerJob, StridedRuns};
    // No row: legacy behaviour.
    assert_eq!(select(None, Some(1), both, false), PerJob);
    assert_eq!(select(None, Some(1), both, true), StridedRuns);
    assert_eq!(select(None, Some(1), no_runs, true), PerJob);
    // An explicit strided-runs opt-in wins over a row that predicts PerJob.
    assert_eq!(select(Some(&per_job_row), Some(1), both, false), PerJob);
    assert_eq!(select(Some(&per_job_row), Some(1), both, true), StridedRuns);
    assert_eq!(select(Some(&per_job_row), Some(1), no_runs, true), PerJob);
    // Fitted width (1, 16, or the default 1): the row routes.
    assert_eq!(select(Some(&sr_row), Some(1), both, false), StridedRuns);
    assert_eq!(select(Some(&sr_row), Some(16), both, false), StridedRuns);
    assert_eq!(select(Some(&sr_row), None, both, false), StridedRuns);
    // Width the row was not fitted at: legacy behaviour.
    assert_eq!(select(Some(&sr_row), Some(2), both, false), PerJob);
    assert_eq!(select(Some(&sr_row), Some(2), both, true), StridedRuns);
    assert!(sr_row.routes_width(None));
    assert!(sr_row.routes_width(Some(1)));
    assert!(sr_row.routes_width(Some(16)));
    assert!(!sr_row.routes_width(Some(2)));

    // `prepare_jobs_with` drops `fused_batch` when the effective width is not
    // in the host row's `fitted_widths` (matching `select_with_row`'s fallback).
    let jobs = route_fixture_jobs();
    let unfitted = GroupedPlan::<f64>::prepare_jobs_with(
        &jobs,
        GroupedOptions::default().with_expected_width(UNROUTED_WIDTH),
    )
    .unwrap();
    assert!(unfitted.fused_batch.is_none());
    if let Some(row) = route_select::host_row(DType::F64) {
        if let Some(&w) = row.fitted_widths.first() {
            let fitted = GroupedPlan::<f64>::prepare_jobs_with(
                &jobs,
                GroupedOptions::default().with_expected_width(w),
            )
            .unwrap();
            assert!(fitted.fused_batch.is_some());
        }
    }
}

#[test]
fn auto_selection_uses_fitted_row_width_margin_and_eligibility() {
    // Dominant job (32^3 = 32768) + 4 tiny jobs (2^3 = 8): largest_share ~ 0.999.
    // At width 1, per_job wins (lower fixed_ns and equal serial rate).
    // At width 16, fused splits the dominant job into 32 tiles and beats per_job.
    let mut jobs = vec![GemmJob::compact(
        GemmOps {
            a: Trans::N,
            b: Trans::N,
        },
        [0, 0, 0],
        32,
        32,
        32,
    )];
    for i in 0..4 {
        jobs.push(GemmJob::compact(
            GemmOps {
                a: Trans::N,
                b: Trans::N,
            },
            [0, 0, 32 * 32 + 4 * i],
            2,
            2,
            2,
        ));
    }
    let batch = GemmBatch::new(
        ScalarKind::F64,
        GemmOps {
            a: Trans::N,
            b: Trans::N,
        },
        jobs,
    )
    .unwrap();
    let row = synthetic_route_row(10.0, 10.0, 500.0, 0.05, None);
    let cfg = PlanConfig::default();

    // Width 1 -> PerJob.
    let p1 = GroupedPlan::<f64>::prepare_batch_with(
        batch.clone(),
        GroupedOptions::default().with_expected_width(1),
    )
    .unwrap();
    let plan_w1 = GroupedPlan::<f64>::with_children_and_row(
        p1,
        [Op::Identity; 3],
        &cfg,
        false,
        Some(&row),
        |k| k.build::<f64>().map(Arc::new),
    )
    .unwrap();
    assert_eq!(plan_w1.selected_execution(), GroupedExecution::PerJob);

    // Width 16 -> Fused, stored in the plan; execution runs Fused even on Exec::serial().
    let p16 = GroupedPlan::<f64>::prepare_batch_with(
        batch.clone(),
        GroupedOptions::default().with_expected_width(16),
    )
    .unwrap();
    let plan_w16 = GroupedPlan::<f64>::with_children_and_row(
        p16,
        [Op::Identity; 3],
        &cfg,
        false,
        Some(&row),
        |k| k.build::<f64>().map(Arc::new),
    )
    .unwrap();
    assert_eq!(plan_w16.selected_execution(), GroupedExecution::Fused);

    let a = vec![1.0; plan_w16.required_lhs_len()];
    let b = vec![2.0; plan_w16.required_rhs_len()];
    let mut out_w1 = vec![0.0; plan_w1.required_out_len()];
    let mut out_w16 = vec![0.0; plan_w16.required_out_len()];
    let r1 = plan_w1
        .execute_into(&mut Exec::serial(), 1.0, &a, &b, &mut out_w1)
        .unwrap();
    let r16 = plan_w16
        .execute_into(&mut Exec::serial(), 1.0, &a, &b, &mut out_w16)
        .unwrap();
    assert_eq!(r1, GroupedRoute::Serial);
    assert!(matches!(r16, GroupedRoute::Fused(_)));
    assert_eq!(out_w1, out_w16);

    // A high gain_margin prevents switching to Fused.
    let conservative = synthetic_route_row(10.0, 10.0, 500.0, 10.0, None);
    let p_cons = GroupedPlan::<f64>::prepare_batch_with(
        batch.clone(),
        GroupedOptions::default().with_expected_width(16),
    )
    .unwrap();
    let plan_cons = GroupedPlan::<f64>::with_children_and_row(
        p_cons,
        [Op::Identity; 3],
        &cfg,
        false,
        Some(&conservative),
        |k| k.build::<f64>().map(Arc::new),
    )
    .unwrap();
    assert_eq!(plan_cons.selected_execution(), GroupedExecution::PerJob);

    // Ineligible for Fused (caller-supplied children or partition) -> Auto falls
    // back to PerJob without failing.
    let p_supplied = GroupedPlan::<f64>::prepare_batch_with(
        batch.clone(),
        GroupedOptions::default().with_expected_width(16),
    )
    .unwrap();
    let plan_supplied = GroupedPlan::<f64>::with_children_and_row(
        p_supplied,
        [Op::Identity; 3],
        &cfg,
        true,
        Some(&row),
        |k| k.build::<f64>().map(Arc::new),
    )
    .unwrap();
    assert_eq!(plan_supplied.selected_execution(), GroupedExecution::PerJob);

    let partitioned = PlanConfig {
        partition: Some(tcontract::Partition::StaticGrid {
            pin: None,
            align_c_lines: false,
        }),
        ..PlanConfig::default()
    };
    let p_part = GroupedPlan::<f64>::prepare_batch_with(
        batch.clone(),
        GroupedOptions::default().with_expected_width(16),
    )
    .unwrap();
    let plan_part = GroupedPlan::<f64>::with_children_and_row(
        p_part,
        [Op::Identity; 3],
        &partitioned,
        false,
        Some(&row),
        |k| k.build::<f64>().map(Arc::new),
    )
    .unwrap();
    assert_eq!(plan_part.selected_execution(), GroupedExecution::PerJob);

    // StridedRuns wins when fitted faster and the batch has strided runs.
    let sr_fit = route_select::RouteFit {
        fit: t4a_cost::ItemFit {
            fixed_ns: 10.0,
            muladds_per_ns: 100.0,
            parallel_ns: 10.0,
            per_width_ns: 1.0,
            slow: 0.0,
            slow_per_width_ns: 0.0,
            gain_margin: 0.05,
        },
        task_ns: 1.0,
        per_geometry_ns: 1.0,
        tile_muladds: 0.0,
    };
    let sr_row = synthetic_route_row(10.0, 10.0, 5_000.0, 0.05, Some(sr_fit));
    let p_sr = GroupedPlan::<f64>::prepare_batch_with(
        batch,
        GroupedOptions::default().with_expected_width(1),
    )
    .unwrap();
    let plan_sr = GroupedPlan::<f64>::with_children_and_row(
        p_sr,
        [Op::Identity; 3],
        &cfg,
        false,
        Some(&sr_row),
        |k| k.build::<f64>().map(Arc::new),
    )
    .unwrap();
    assert_eq!(plan_sr.selected_execution(), GroupedExecution::StridedRuns);
    assert_eq!(plan_sr.strided_runs().len(), 1);
    let mut out_sr = vec![0.0; plan_sr.required_out_len()];
    plan_sr
        .execute_into(&mut Exec::serial(), 1.0, &a, &b, &mut out_sr)
        .unwrap();
    assert_eq!(out_sr, out_w1);
}

fn run_capable_batch(count: usize) -> GemmBatch {
    let ops = GemmOps {
        a: Trans::N,
        b: Trans::N,
    };
    let jobs: Vec<_> = (0..count)
        .map(|i| GemmJob::compact(ops, [4 * i, 4 * i, 4 * i], 2, 2, 2))
        .collect();
    GemmBatch::new(ScalarKind::F64, ops, jobs).unwrap()
}

fn prepare_batch_plan(
    batch: GemmBatch,
    options: GroupedOptions,
    row: Option<&route_select::RouteTableRow>,
) -> (GroupedPlan<f64>, usize, usize) {
    let cfg = PlanConfig::default();
    let (plan, calls, bytes) = counting_alloc::measure(|| {
        let prepared = GroupedPlan::<f64>::prepare_batch_with(batch, options).unwrap();
        GroupedPlan::<f64>::with_children_and_row(
            prepared,
            [Op::Identity; 3],
            &cfg,
            false,
            row,
            |key| key.build::<f64>().map(Arc::new),
        )
        .unwrap()
    });
    (plan, calls, bytes)
}

#[test]
fn gemm_batch_auto_non_empty_row_allocation_matches_the_selected_route() {
    // A row whose fitted predictions select PerJob at width 1 must not add
    // allocations to the batch path relative to the forced PerJob route, and
    // the empty-table Auto path must match it too.
    let per_job_row = synthetic_route_row(10.0, 10.0, 5_000.0, 0.05, None);
    // A high gain margin keeps the same row on PerJob.
    let conservative_row = synthetic_route_row(10.0, 100.0, 0.0, 10.0, None);
    for count in [1usize, 5, 17] {
        let (empty_plan, empty_calls, empty_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default().with_expected_width(1),
            None,
        );
        let (per_job_plan, per_job_calls, per_job_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default()
                .with_expected_width(1)
                .with_execution(GroupedExecution::PerJob),
            None,
        );
        let (auto_plan, auto_calls, auto_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default().with_expected_width(1),
            Some(&per_job_row),
        );
        let (margin_plan, margin_calls, margin_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default().with_expected_width(16),
            Some(&conservative_row),
        );
        for (label, plan) in [
            ("empty-table Auto", &empty_plan),
            ("forced PerJob", &per_job_plan),
            ("non-empty-table Auto", &auto_plan),
            ("margin-guarded Auto", &margin_plan),
        ] {
            assert_eq!(
                plan.selected_execution(),
                GroupedExecution::PerJob,
                "{label} ({count} jobs)"
            );
        }
        assert_eq!(empty_calls, per_job_calls, "empty Auto ({count} jobs)");
        assert_eq!(empty_bytes, per_job_bytes, "empty Auto ({count} jobs)");
        assert_eq!(auto_calls, per_job_calls, "non-empty Auto ({count} jobs)");
        assert_eq!(auto_bytes, per_job_bytes, "non-empty Auto ({count} jobs)");
        assert_eq!(
            margin_calls, per_job_calls,
            "margin-guarded Auto ({count} jobs)"
        );
        assert_eq!(
            margin_bytes, per_job_bytes,
            "margin-guarded Auto ({count} jobs)"
        );
    }

    // When a non-empty row selects StridedRuns, the batch path must allocate
    // exactly like the forced StridedRuns route (it builds the same run
    // children and items), and it must actually plan the run.
    let sr_fit = route_select::RouteFit {
        fit: t4a_cost::ItemFit {
            fixed_ns: 10.0,
            muladds_per_ns: 100.0,
            parallel_ns: 10.0,
            per_width_ns: 1.0,
            slow: 0.0,
            slow_per_width_ns: 0.0,
            gain_margin: 0.05,
        },
        task_ns: 1.0,
        per_geometry_ns: 1.0,
        tile_muladds: 0.0,
    };
    let sr_row = synthetic_route_row(10.0, 10.0, 5_000.0, 0.05, Some(sr_fit));
    for count in [2usize, 5, 17] {
        let (auto_plan, auto_calls, auto_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default().with_expected_width(1),
            Some(&sr_row),
        );
        let (forced_plan, forced_calls, forced_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default()
                .with_expected_width(1)
                .with_execution(GroupedExecution::StridedRuns),
            None,
        );
        assert_eq!(
            auto_plan.selected_execution(),
            GroupedExecution::StridedRuns,
            "non-empty Auto selects StridedRuns ({count} jobs)"
        );
        assert_eq!(
            forced_plan.selected_execution(),
            GroupedExecution::StridedRuns
        );
        assert_eq!(auto_plan.strided_runs().len(), 1, "{count} jobs");
        assert_eq!(forced_plan.strided_runs().len(), 1, "{count} jobs");
        assert_eq!(
            auto_calls, forced_calls,
            "non-empty Auto StridedRuns allocations ({count} jobs)"
        );
        assert_eq!(
            auto_bytes, forced_bytes,
            "non-empty Auto StridedRuns bytes ({count} jobs)"
        );
    }

    // When a non-empty row selects Fused, the batch path must allocate exactly
    // like the forced Fused route. Warm up tcontract's lazy fused state first so
    // neither measured arm pays its one-time initialization.
    let fused_row = synthetic_route_row(10.0, 100.0, 0.0, 0.05, None);
    let _ = prepare_batch_plan(
        run_capable_batch(1),
        GroupedOptions::default().with_execution(GroupedExecution::Fused),
        None,
    );
    for count in [1usize, 5, 17] {
        let (auto_plan, auto_calls, auto_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default().with_expected_width(16),
            Some(&fused_row),
        );
        let (forced_plan, forced_calls, forced_bytes) = prepare_batch_plan(
            run_capable_batch(count),
            GroupedOptions::default()
                .with_expected_width(16)
                .with_execution(GroupedExecution::Fused),
            None,
        );
        assert_eq!(
            auto_plan.selected_execution(),
            GroupedExecution::Fused,
            "non-empty Auto selects Fused ({count} jobs)"
        );
        assert_eq!(forced_plan.selected_execution(), GroupedExecution::Fused);
        assert_eq!(
            auto_calls, forced_calls,
            "non-empty Auto Fused allocations ({count} jobs)"
        );
        assert_eq!(
            auto_bytes, forced_bytes,
            "non-empty Auto Fused bytes ({count} jobs)"
        );
    }
}
