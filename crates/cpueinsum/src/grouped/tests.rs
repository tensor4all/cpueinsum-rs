use super::*;
use std::cell::Cell;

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

/// Every route a caller can ask for, by name.
fn route_options() -> [(&'static str, GroupedOptions); 4] {
    [
        ("auto", GroupedOptions::default()),
        ("auto+runs", runs_on()),
        (
            "per-job",
            runs_on().with_execution(GroupedExecution::PerJob),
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
            usize::from(name == "auto+runs"),
            "{name}"
        );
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
