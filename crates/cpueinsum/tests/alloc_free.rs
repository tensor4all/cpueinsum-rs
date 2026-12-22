//! Rust-owned allocation gates for the raw steady-state paths (#23, #81).
//!
//! The counter arms only around the measured calls and counts Rust's global
//! allocator. A linked C library's own allocations (a BLAS provider, faer's
//! thread pool) are outside it by construction, so every assertion here is
//! "no Rust-owned allocation", never "no allocation anywhere". The serial gates
//! run before any thread pool is constructed; the threaded block-sparse replay
//! gate runs last and takes the minimum over several consecutive warm calls so
//! a stray one-off from another thread does not flake while any per-call
//! allocation still fails.
//!
//! One test drives every gate: the counter is process-global, so a second
//! concurrent test would be counted too.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

use cpueinsum::block_sparse::{
    BlockSparseDesc, BlockSparseLowering, BlockSparsePlan, BlockSparseStorage,
};
use cpueinsum::strided_view::{StridedView, StridedViewMut};
use cpueinsum::tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
use cpueinsum::tcontract::{OutputContract, PlanConfig, SliceAccumulationSource};
use cpueinsum::{
    ArenaProvider, BatchPolicy, BatchStrategy, BinaryPlan, EinsumPlan, EinsumSpec, Exec,
    GroupedGemmJob, GroupedPlan, GroupedRoute, Layout, Pool, Scratch, Workspace,
};
use t4a_desc::ScalarKind;

struct Counting;

static ARMED: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) == 1 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: the pointer came from this allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) == 1 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn measure(body: impl FnOnce()) -> usize {
    ARMED.store(1, Ordering::Relaxed);
    let before = ALLOCS.load(Ordering::Relaxed);
    body();
    let after = ALLOCS.load(Ordering::Relaxed);
    ARMED.store(0, Ordering::Relaxed);
    after - before
}

fn operand(dims: &[usize], strides: &[isize]) -> OperandSpec {
    OperandSpec::new(LayoutSpec::new(dims, strides, 0).unwrap())
}

/// `count` disjoint 2x2x2 `f64` jobs: planning one of their child plans
/// allocates nothing, so the grouped container's own allocation shows through.
fn tiny_grouped_jobs(count: usize) -> Vec<GroupedGemmJob> {
    (0..count)
        .map(|i| GroupedGemmJob::new(i * 4, i * 4, i * 4, 2, 2, 2))
        .collect()
}

#[test]
fn raw_steady_state_paths_allocate_no_rust_memory() {
    // G1/G2: a native prepared binary plan through a caller workspace.
    let problem = Problem::from_labels(
        DType::F64,
        operand(&[8, 8], &[1, 8]),
        operand(&[8, 8], &[1, 8]),
        CSpec::Absent,
        operand(&[8, 8], &[1, 8]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap();
    let binary = BinaryPlan::<f64>::new(&problem, &PlanConfig::packed()).unwrap();
    assert_eq!(binary.workspace_len(), 0);
    let a: Vec<f64> = (0..64).map(|i| (i % 5) as f64).collect();
    let b: Vec<f64> = (0..64).map(|i| (i % 3) as f64).collect();
    let req = binary.native_workspace_req(&Exec::serial(), OutputContract::Fresh);
    let workspace = Workspace::with_req(&req);
    let mut exec = Exec::serial_with_workspace(workspace.as_provider());
    let mut d = [MaybeUninit::<f64>::uninit(); 64];
    let (_, _) = binary
        .execute_uninit_slices(
            &mut exec,
            1.0,
            (&a, 0),
            (&b, 0),
            0.0,
            SliceAccumulationSource::Absent,
            (&mut d, 0),
        )
        .unwrap();
    let mut d = [MaybeUninit::<f64>::uninit(); 64];
    let allocations = measure(|| {
        let (initialized, _) = binary
            .execute_uninit_slices(
                &mut exec,
                1.0,
                (&a, 0),
                (&b, 0),
                0.0,
                SliceAccumulationSource::Absent,
                (&mut d, 0),
            )
            .unwrap();
        std::hint::black_box(initialized);
    });
    assert_eq!(allocations, 0, "native execute_uninit_slices");

    // G5: an einsum plan from a warm intermediate arena and a prepared native
    // workspace.
    let spec = EinsumSpec::new(&[&[0, 1], &[1, 2]], &[0, 2], &[[0, 1]]).unwrap();
    let cm = Layout::new(&[8, 8], &[1, 8]).unwrap();
    let einsum = EinsumPlan::<f64>::new(&spec, &[cm, cm], cm).unwrap();
    assert_eq!(einsum.workspace_len(), einsum.scratch_len());
    let req = einsum.native_workspace_req(&Exec::serial(), OutputContract::Initialized);
    let workspace = Workspace::with_req(&req);
    let mut exec = Exec::serial_with_workspace(workspace.as_provider());
    let mut scratch = Scratch::with_len(einsum.workspace_len());
    let mut out = vec![0.0; 64];
    {
        let av = StridedView::new(&a, &[8, 8], &[1, 8], 0).unwrap();
        let bv = StridedView::new(&b, &[8, 8], &[1, 8], 0).unwrap();
        let mut dv = StridedViewMut::new(&mut out, &[8, 8], &[1, 8], 0).unwrap();
        einsum
            .execute_into(&mut exec, &[av, bv], &mut dv, &mut scratch)
            .unwrap();
    }
    let allocations = measure(|| {
        let av = StridedView::new(&a, &[8, 8], &[1, 8], 0).unwrap();
        let bv = StridedView::new(&b, &[8, 8], &[1, 8], 0).unwrap();
        let mut dv = StridedViewMut::new(&mut out, &[8, 8], &[1, 8], 0).unwrap();
        einsum
            .execute_into(&mut exec, &[av, bv], &mut dv, &mut scratch)
            .unwrap();
    });
    assert_eq!(allocations, 0, "einsum execute_into");

    // G7: the grouped serial route collects nothing per call.
    let jobs = [
        GroupedGemmJob::new(0, 0, 0, 8, 8, 8),
        GroupedGemmJob::new(0, 0, 64, 8, 8, 8),
    ];
    let grouped = GroupedPlan::<f64>::new(&jobs, &PlanConfig::packed()).unwrap();
    assert_eq!(grouped.workspace_len(), 0);
    let lhs = vec![1.0; 128];
    let rhs = vec![1.0; 128];
    let mut grouped_out = vec![0.0; 128];
    let arena = ArenaProvider::new();
    let mut exec = Exec::serial_with_workspace(&arena);
    grouped
        .execute_into(&mut exec, 1.0, &lhs, &rhs, &mut grouped_out)
        .unwrap();
    let allocations = measure(|| {
        grouped
            .execute_into(&mut exec, 1.0, &lhs, &rhs, &mut grouped_out)
            .unwrap();
    });
    assert_eq!(allocations, 0, "grouped execute_into serial");

    // G8: at fixed geometry count, preparation stays at O(1) allocations in J.
    // Tiny f64 children allocate nothing internally; exact job/child capacities
    // and the geometry map must not introduce per-job allocation or Vec growth.
    let mut plan_allocations = Vec::new();
    for job_count in [2usize, 8, 64] {
        let jobs = tiny_grouped_jobs(job_count);
        let allocations = measure(|| {
            let plan = GroupedPlan::<f64>::new(&jobs, &PlanConfig::default()).unwrap();
            std::hint::black_box(&plan);
        });
        eprintln!("grouped plan allocations at J={job_count}: {allocations}");
        plan_allocations.push(allocations);
    }
    assert_eq!(
        plan_allocations[1], plan_allocations[0],
        "grouped plan allocations: J=8 vs J=2"
    );
    assert_eq!(
        plan_allocations[2], plan_allocations[1],
        "grouped plan allocations: J=64 vs J=8"
    );

    block_sparse_warm_replay();
}

/// G9: warm block-sparse replay through every per-block CPU path — packed A,
/// direct B, reached direct D, reached staged D, an unreachable D block,
/// ordered ragged-K waves, `alpha = 0`, and multi-lane threaded replay.
fn block_sparse_warm_replay() {
    let desc = |sections: Vec<usize>,
                extents: Vec<usize>,
                coords: Vec<usize>,
                offsets: Vec<usize>,
                strides: Option<Vec<usize>>| {
        BlockSparseDesc::new(ScalarKind::F64, sections, extents, coords, offsets, strides).unwrap()
    };
    // A is stored (k, i) -> modes [1, 0], so all four blocks are packed.
    // K sections are [2, 3] (ragged -> 2 ordered waves), I sections are [2, 2].
    let a = desc(
        vec![2, 2],
        vec![2, 3, 2, 2],
        vec![0, 0, 1, 0, 0, 1, 1, 1],
        vec![0, 4, 10, 14],
        None,
    );
    // B is stored (k, j) -> modes [1, 2], direct; J sections are [2, 2, 1].
    // Only j = 0 and j = 1 exist, so D(_, 2) is unreachable.
    let b = desc(
        vec![2, 3],
        vec![2, 3, 2, 2, 1],
        vec![0, 0, 1, 0, 0, 1, 1, 1],
        vec![0, 4, 10, 14],
        None,
    );
    // D(0,0) and D(1,0) have row stride 2 and are staged (2 staged jobs/wave);
    // D(0,1) and D(1,1) have canonical strides [1, 2] and are reached direct D
    // (2 direct jobs/wave); D(0,2) is unreachable.
    let d = desc(
        vec![2, 3],
        vec![2, 2, 2, 2, 1],
        vec![0, 0, 1, 0, 0, 1, 1, 1, 0, 2],
        vec![0, 8, 16, 20, 24],
        Some(vec![2, 4, 2, 4, 1, 2, 1, 2, 1, 2]),
    );
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[1, 0], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let structure = plan.structure();
    assert_eq!(structure.waves, 2);
    assert_eq!(structure.jobs_per_wave, vec![4, 4]);
    assert_eq!(
        structure.lowerings,
        vec![
            BlockSparseLowering::Waves { pairs: 2 },
            BlockSparseLowering::Waves { pairs: 2 },
            BlockSparseLowering::Waves { pairs: 2 },
            BlockSparseLowering::Waves { pairs: 2 },
            BlockSparseLowering::Unreachable,
        ]
    );
    let lhs: Vec<f64> = (0..a.required_len())
        .map(|i| (i % 7) as f64 + 0.5)
        .collect();
    let rhs: Vec<f64> = (0..b.required_len())
        .map(|i| (i % 5) as f64 - 1.25)
        .collect();
    let cd_init: Vec<f64> = (0..d.required_len())
        .map(|i| (i % 3) as f64 + 1.0)
        .collect();
    let mut scratch = vec![0.0; plan.scratch_len()];

    // Serial warm replay (2 waves x {direct D, staged D} = 4 grouped wave plans).
    let arena = ArenaProvider::new();
    let mut serial_out = cd_init.clone();
    {
        let mut exec = Exec::serial_with_workspace(&arena);
        let mut run = plan
            .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
            .unwrap();
        run.execute(1.0, &lhs, &rhs, 0.5, &mut serial_out).unwrap();
        assert_eq!(run.last_routes(), &[GroupedRoute::Serial; 4]);
        for (alpha, beta) in [(1.0, 0.5), (1.0, 0.0), (0.0, 0.5)] {
            let mut cd = cd_init.clone();
            let allocations = measure(|| {
                run.execute(alpha, &lhs, &rhs, beta, &mut cd).unwrap();
            });
            assert_eq!(
                allocations, 0,
                "serial block-sparse warm replay at alpha={alpha}, beta={beta}"
            );
        }
    }

    // Threaded warm replay: 2-lane Outer dispatch exercises GroupedPlan::run_lanes
    // on both reached direct-D and reached staged-D wave plans.
    let thread_pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let pool = Pool::borrow(&thread_pool);
    let mut exec = Exec::new(&pool, 2)
        .unwrap()
        .with_batch_policy(BatchPolicy::new(BatchStrategy::Outer));
    let mut run = plan
        .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
        .unwrap();
    let mut parallel_out = cd_init.clone();
    for _ in 0..5 {
        parallel_out.copy_from_slice(&cd_init);
        run.execute(1.0, &lhs, &rhs, 0.5, &mut parallel_out)
            .unwrap();
    }
    assert_eq!(run.last_routes(), &[GroupedRoute::Outer { lanes: 2 }; 4]);
    assert_eq!(
        parallel_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        serial_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
    const MEASURED_CALLS: usize = 5;
    for (alpha, beta) in [(1.0, 0.5), (1.0, 0.0), (0.0, 0.5)] {
        let mut cd = cd_init.clone();
        let allocations = (0..MEASURED_CALLS)
            .map(|_| {
                cd.copy_from_slice(&cd_init);
                measure(|| {
                    run.execute(alpha, &lhs, &rhs, beta, &mut cd).unwrap();
                })
            })
            .min()
            .unwrap();
        assert_eq!(
            allocations, 0,
            "threaded block-sparse warm replay at alpha={alpha}, beta={beta}"
        );
    }
}
