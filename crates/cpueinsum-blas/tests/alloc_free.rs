//! Rust-owned allocation gates for the BLAS vendor steady state (#23, G3/G4/G8).
//!
//! The counter sees Rust's global allocator only; the linked CBLAS provider's
//! own allocations are outside it and are deliberately not promised here. The
//! measured calls are serial, and the window is counted per thread: work that
//! another thread happens to do inside the window is not charged to the
//! measured call.

extern crate blas_src as _;

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;

use cpueinsum::tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
use cpueinsum::tcontract::{PlanConfig, SliceAccumulationSource};
use cpueinsum::{Exec, GroupedGemmJob};
use cpueinsum_blas::{BinaryPlan, GroupedPlan, GroupedRoute};

struct Counting;

thread_local! {
    // `const` init keeps the counter itself out of the allocator path that reads it.
    static ARMED: Cell<u32> = const { Cell::new(0) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    // `try_with`: a thread already past TLS teardown can still free memory.
    let _ = ARMED.try_with(|armed| {
        if armed.get() == 1 {
            let _ = ALLOCS.try_with(|counted| counted.set(counted.get() + 1));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        count();
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: the pointer came from this allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn measure(body: impl FnOnce()) -> usize {
    let before = ALLOCS.with(Cell::get);
    ARMED.with(|armed| armed.set(1));
    body();
    ARMED.with(|armed| armed.set(0));
    ALLOCS.with(Cell::get) - before
}

fn operand(dims: &[usize], strides: &[isize]) -> OperandSpec {
    OperandSpec::new(LayoutSpec::new(dims, strides, 0).unwrap())
}

fn problem(b_strides: &[isize]) -> Problem {
    Problem::from_labels(
        DType::F64,
        operand(&[4, 4], &[1, 4]),
        operand(&[4, 4], b_strides),
        CSpec::Absent,
        operand(&[4, 4], &[1, 4]),
        &Labels::new(&[0, 2], &[2, 1], &[0, 1]),
    )
    .unwrap()
}

// Planning must not add per-job order allocations, and the vendor route must not
// prepare the native children it would only execute on a fallback (#52).
fn vendor_plan_construction_reuses_group_order_storage() {
    let config = PlanConfig::default();
    let p = problem(&[1, 4]);
    let native = measure(|| {
        std::hint::black_box(cpueinsum::BinaryPlan::<f64>::new(&p, &config).unwrap());
    });
    let vendor = measure(|| {
        std::hint::black_box(BinaryPlan::<f64>::new(&p, &config).unwrap());
    });
    println!("plan allocations: direct binary native={native}, vendor={vendor}");
    let direct = (native, vendor);

    let p = problem(&[2, 5]);
    let native = measure(|| {
        std::hint::black_box(cpueinsum::BinaryPlan::<f64>::new(&p, &config).unwrap());
    });
    let vendor = measure(|| {
        std::hint::black_box(BinaryPlan::<f64>::new(&p, &config).unwrap());
    });
    println!("plan allocations: packed binary native={native}, vendor={vendor}");
    let packed = (native, vendor);

    let p = Problem::from_labels(
        DType::F64,
        operand(&[2, 2, 4], &[1, 2, 4]),
        operand(&[4, 2, 2], &[1, 4, 8]),
        CSpec::Absent,
        operand(&[2, 2, 2, 2], &[1, 2, 4, 8]),
        &Labels::new(&[0, 1, 4], &[4, 2, 3], &[0, 1, 2, 3]),
    )
    .unwrap();
    let native = measure(|| {
        std::hint::black_box(cpueinsum::BinaryPlan::<f64>::new(&p, &config).unwrap());
    });
    let vendor = measure(|| {
        std::hint::black_box(BinaryPlan::<f64>::new(&p, &config).unwrap());
    });
    println!("plan allocations: multi-axis binary native={native}, vendor={vendor}");
    let multi_axis = (native, vendor);
    // Warm `t4a_cost::CpuClass::detect`'s process-wide `OnceLock` outside the
    // armed allocation window before measuring grouped plan construction.
    let _ = cpueinsum::GroupedPlan::<f64>::new(&[GroupedGemmJob::new(0, 0, 0, 1, 1, 1)], &config);
    let mut groups = Vec::new();
    for count in [0, 1, 5, 32] {
        let jobs: Vec<_> = (0..count)
            .map(|i| GroupedGemmJob::new(0, 0, i * 16, 4, 4, 4))
            .collect();
        let native = measure(|| {
            std::hint::black_box(cpueinsum::GroupedPlan::<f64>::new(&jobs, &config).unwrap());
        });
        let vendor = measure(|| {
            std::hint::black_box(GroupedPlan::<f64>::new(&jobs, &config).unwrap());
        });
        println!("plan allocations: grouped jobs={count}, native={native}, vendor={vendor}");
        groups.push((count, native, vendor));
    }
    assert_eq!(
        direct.1, direct.0,
        "direct binary layout must allocate nothing"
    );
    assert_eq!(
        packed.1,
        packed.0 + 5,
        "one boxed pack and its four metadata vectors per packed operand"
    );
    assert_eq!(
        multi_axis.1, multi_axis.0,
        "order storage is inline, so a multi-axis group adds nothing"
    );
    for (count, native, vendor) in groups {
        // One child plus a fixed set of descriptor and summary tables (summary
        // run coverage is streamed without allocating a run vector); an empty
        // group builds nothing.
        let expected = if count == 0 { 0 } else { 13 };
        assert_eq!(
            native, expected,
            "one geometry: bounded metadata, summary tables and one child"
        );
        // #52: the vendor route prepares its own jobs instead of the native
        // children. Since #79 each native child is its own `Arc`, so the vendor
        // route requests one allocation fewer per distinct geometry. Every job
        // in this loop is (4, 4, 4), so a nonempty group has exactly one.
        let children = usize::from(count > 0);
        assert_eq!(
            vendor + children,
            native,
            "the vendor route prepares no native child: {count} jobs"
        );
    }
}

#[test]
fn blas_vendor_steady_state_allocates_no_rust_memory() {
    vendor_plan_construction_reuses_group_order_storage();
    let a: Vec<f64> = (0..16).map(|i| (i % 7) as f64).collect();
    // B with strides [2, 5]: no unit stride on either axis, so BLAS can read it
    // neither in place nor transposed and the plan-time CopyPlan packing path
    // runs. Its span is 21, hence 22 elements.
    let packed_b: Vec<f64> = (0..22).map(|i| (i % 5) as f64).collect();

    // G3 contiguous, G4 a genuinely (non-BLAS-readable) packed B.
    for (name, b_strides, expect_packing) in [
        ("contiguous", &[1isize, 4][..], false),
        ("packed", &[2, 5][..], true),
    ] {
        let plan = BinaryPlan::<f64>::new(&problem(b_strides), &PlanConfig::default()).unwrap();
        assert_eq!(plan.work_len() > 0, expect_packing, "work_len for {name}");
        let mut d = vec![0.0; 16];
        let mut work = vec![0.0; plan.work_len()];
        let mut exec = Exec::serial();
        // Warm the plan's own (exec-independent) state.
        plan.execute_slices_accum(
            &mut exec,
            1.0,
            (&a, 0),
            (&packed_b, 0),
            0.0,
            SliceAccumulationSource::Absent,
            (&mut d, 0),
            &mut work,
        )
        .unwrap();
        let allocations = measure(|| {
            plan.execute_slices_accum(
                &mut exec,
                1.0,
                (&a, 0),
                (&packed_b, 0),
                0.0,
                SliceAccumulationSource::Absent,
                (&mut d, 0),
                &mut work,
            )
            .unwrap();
        });
        assert_eq!(allocations, 0, "binary vendor {name}");
    }

    // G8: the grouped vendor coordinator loop.
    let a16: Vec<f64> = (0..256).map(|i| (i % 7) as f64).collect();
    let b16: Vec<f64> = (0..256).map(|i| (i % 5) as f64).collect();
    let jobs = [
        GroupedGemmJob::new(0, 0, 0, 16, 16, 16),
        GroupedGemmJob::new(0, 0, 256, 16, 16, 16),
    ];
    let plan = GroupedPlan::<f64>::new(&jobs, &PlanConfig::default()).unwrap();
    let mut out = vec![0.0; 512];
    let mut work = vec![0.0; plan.work_len()];
    let mut exec = Exec::serial();
    assert_eq!(
        plan.execute_into(&mut exec, 1.0, &a16, &b16, &mut out, &mut work)
            .unwrap(),
        GroupedRoute::Vendor { jobs: 2 }
    );
    let allocations = measure(|| {
        plan.execute_into(&mut exec, 1.0, &a16, &b16, &mut out, &mut work)
            .unwrap();
    });
    assert_eq!(allocations, 0, "grouped vendor");
}
