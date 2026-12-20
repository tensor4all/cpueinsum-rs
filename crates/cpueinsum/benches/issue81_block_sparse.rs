//! Issue #81 diagnostic: block-sparse binary contraction against the dense
//! contraction on U(1)-like patterns, with mergeable and ragged contracted
//! sections. Protocol and results: the 2026-12-20 worklog entry.
//!
//! Usage: `issue81_block_sparse [threads] [reps]`. `threads = 1` runs an
//! explicit serial `Exec` baseline; larger widths use a threadteam pool.
//! Prints one CSV row per case with the measured structure counters, median
//! cold-plan-prepare time, and median warm execute time (ns per call) for the
//! sparse plan and the dense `BinaryPlan` on the same mathematical problem.

use std::time::{Duration, Instant};

use cpueinsum::block_sparse::{
    BlockSparseDesc, BlockSparseLowering, BlockSparsePlan, BlockSparseStorage,
};
use cpueinsum::strided_view::{StridedView, StridedViewMut};
use cpueinsum::tcontract::api::{CSpec, DType, Labels, LayoutSpec, OperandSpec, Problem};
use cpueinsum::tcontract::PlanConfig;
use cpueinsum::{BinaryPlan, Exec, Pool};
use t4a_desc::ScalarKind;

fn packed_desc(
    sections: Vec<usize>,
    extents: Vec<usize>,
    coords: &[Vec<usize>],
) -> BlockSparseDesc {
    let mut per_mode: Vec<Vec<usize>> = Vec::new();
    let mut cursor = 0;
    for &s in &sections {
        per_mode.push(extents[cursor..cursor + s].to_vec());
        cursor += s;
    }
    let mut offsets = Vec::new();
    let mut at = 0usize;
    for coord in coords {
        offsets.push(at);
        let mut len = 1usize;
        for (mode, &c) in coord.iter().enumerate() {
            len *= per_mode[mode][c];
        }
        at += len;
    }
    let flat: Vec<usize> = coords.iter().flatten().copied().collect();
    BlockSparseDesc::new(ScalarKind::F64, sections, extents, flat, offsets, None).unwrap()
}

/// A(q charges, m copies per charge, block extent). A and B carry the blocks
/// where `charge(i) + charge(k) = 0` and `charge(k) + charge(j) = 0`, so D has
/// `q` diagonal charge blocks, each matched by `m` A/B pairs.
fn build_case(
    q: usize,
    m: usize,
    block: usize,
    ragged: bool,
) -> (BlockSparseDesc, BlockSparseDesc, BlockSparseDesc) {
    let i_ext = vec![block; q];
    let k_count = q * m;
    let k_ext: Vec<usize> = (0..k_count)
        .map(|t| {
            if ragged && (t / q) % 2 == 1 {
                (block / 2).max(1)
            } else {
                block
            }
        })
        .collect();
    let j_ext = vec![block; q];

    let mut a_coords = Vec::new();
    for i in 0..q {
        for t in 0..k_count {
            if (i + t % q).is_multiple_of(q) {
                a_coords.push(vec![i, t]);
            }
        }
    }
    let mut b_coords = Vec::new();
    for t in 0..k_count {
        for j in 0..q {
            if (t % q + j).is_multiple_of(q) {
                b_coords.push(vec![t, j]);
            }
        }
    }
    let d_coords: Vec<Vec<usize>> = (0..q).map(|i| vec![i, i]).collect();

    let a = packed_desc(
        vec![q, k_count],
        [i_ext.clone(), k_ext.clone()].concat(),
        &a_coords,
    );
    let b = packed_desc(vec![k_count, q], [k_ext, j_ext.clone()].concat(), &b_coords);
    let d = packed_desc(vec![q, q], [i_ext, j_ext].concat(), &d_coords);
    (a, b, d)
}

fn strides_original(desc: &BlockSparseDesc, block: usize) -> Vec<usize> {
    if let Some(s) = desc.block_strides(block) {
        return s.to_vec();
    }
    let mut out = Vec::new();
    let mut stride = 1usize;
    for mode in 0..desc.num_modes() {
        out.push(stride);
        stride *= desc.block_extent(block, mode);
    }
    out
}

fn iter_block_indices(desc: &BlockSparseDesc, block: usize, mut f: impl FnMut(usize, Vec<usize>)) {
    let n = desc.num_modes();
    let extents: Vec<usize> = desc.block_extents(block).collect();
    if extents.contains(&0) {
        return;
    }
    let strides = strides_original(desc, block);
    let base = desc.block_offset(block);
    let mut coords = vec![0usize; n];
    loop {
        let mut idx = base;
        for mode in 0..n {
            idx += coords[mode] * strides[mode];
        }
        f(idx, coords.clone());
        let mut mode = 0;
        loop {
            if mode == n {
                return;
            }
            coords[mode] += 1;
            if coords[mode] < extents[mode] {
                break;
            }
            coords[mode] = 0;
            mode += 1;
        }
    }
}

fn mode_dims(desc: &BlockSparseDesc) -> Vec<usize> {
    (0..desc.num_modes())
        .map(|m| desc.mode_section_extents(m).iter().sum())
        .collect()
}

fn section_starts(desc: &BlockSparseDesc, mode: usize) -> Vec<usize> {
    let mut starts = vec![0usize];
    let mut at = 0;
    for &e in desc.mode_section_extents(mode) {
        at += e;
        starts.push(at);
    }
    starts
}

fn densify(desc: &BlockSparseDesc, data: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let dims = mode_dims(desc);
    let mut dst_strides = Vec::new();
    let mut total = 1usize;
    for &d in &dims {
        dst_strides.push(total);
        total *= d;
    }
    let starts: Vec<Vec<usize>> = (0..desc.num_modes())
        .map(|m| section_starts(desc, m))
        .collect();
    let mut out = vec![0.0; total];
    for block in 0..desc.num_blocks() {
        let c = desc.block_coords(block);
        iter_block_indices(desc, block, |idx, local| {
            let mut dst = 0usize;
            for mode in 0..desc.num_modes() {
                dst += (starts[mode][c[mode]] + local[mode]) * dst_strides[mode];
            }
            out[dst] = data[idx];
        });
    }
    (dims, out)
}

fn make_data(desc: &BlockSparseDesc, seed: i64) -> Vec<f64> {
    let mut touched = vec![false; desc.required_len()];
    for block in 0..desc.num_blocks() {
        iter_block_indices(desc, block, |idx, _| touched[idx] = true);
    }
    (0..desc.required_len())
        .map(|i| {
            if touched[i] {
                (((i as i64 * 7 + seed) % 11) - 5) as f64
            } else {
                0.0
            }
        })
        .collect()
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn lowerings(lowerings: &[BlockSparseLowering]) -> String {
    let mut merged = 0usize;
    let mut waves = 0usize;
    let mut unreachable = 0usize;
    for l in lowerings {
        match l {
            BlockSparseLowering::Merged { .. } => merged += 1,
            BlockSparseLowering::Waves { .. } => waves += 1,
            BlockSparseLowering::Unreachable => unreachable += 1,
        }
    }
    format!("merged:{merged};waves:{waves};unreachable:{unreachable}")
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    assert!(
        args.len() <= 2,
        "usage: issue81_block_sparse [threads] [reps]"
    );
    let threads: usize = args.first().map_or(1, |s| s.parse().unwrap());
    let reps: usize = args.get(1).map_or(7, |s| s.parse().unwrap());
    assert!(threads >= 1 && reps >= 1);

    let thread_pool = threadteam::Pool::builder()
        .threads(threads)
        .proc_bind(&[threadteam::ProcBind::Unpinned])
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let pool = Pool::borrow(&thread_pool);
    let mut exec = if threads == 1 {
        Exec::serial()
    } else {
        Exec::new(&pool, threads).unwrap()
    };

    let cases = [
        ("merged-8", 4, 2, 8, false),
        ("merged-16", 4, 2, 16, false),
        ("merged-24", 4, 2, 24, false),
        ("ragged-16", 4, 2, 16, true),
        ("ragged-24", 4, 2, 24, true),
    ];

    println!("case,q,m,block,threads,lowering,blocks_a,blocks_b,blocks_d,pairs,waves,scratch_bytes,prepare_ns,dense_prepare_ns,sparse_ns,dense_ns,speedup");
    for (name, q, m, block, ragged) in cases {
        let (a, b, d) = build_case(q, m, block, ragged);
        let adata = make_data(&a, 1);
        let bdata = make_data(&b, 2);
        let ddata = vec![0.0; d.required_len()];

        let mut prepare_samples = Vec::new();
        let mut plan = None;
        for _ in 0..5 {
            let start = Instant::now();
            let p = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
            prepare_samples.push(start.elapsed().as_nanos() as f64);
            plan = Some(p);
        }
        let plan = plan.unwrap();
        let structure = plan.structure();
        let mut scratch = vec![0.0; plan.scratch_len()];

        // Dense reference on the same mathematical problem.
        let (a_dims, a_dense) = densify(&a, &adata);
        let (b_dims, b_dense) = densify(&b, &bdata);
        let (d_dims, dense_c) = densify(&d, &ddata);
        let col_strides = |dims: &[usize]| {
            let mut strides = Vec::new();
            let mut at = 1isize;
            for &d in dims {
                strides.push(at);
                at *= d as isize;
            }
            strides
        };
        let a_strides = col_strides(&a_dims);
        let b_strides = col_strides(&b_dims);
        let d_strides = col_strides(&d_dims);
        let spec = |dims: &[usize], strides: &[isize]| {
            OperandSpec::new(LayoutSpec::new(dims, strides, 0).unwrap())
        };
        let problem = Problem::from_labels(
            DType::F64,
            spec(&a_dims, &a_strides),
            spec(&b_dims, &b_strides),
            CSpec::Absent,
            spec(&d_dims, &d_strides),
            &Labels::new(&[0, 1], &[1, 2], &[0, 2]),
        )
        .unwrap();
        let mut dense_prepare_samples = Vec::new();
        let mut dense_plan = None;
        for _ in 0..5 {
            let start = Instant::now();
            let p = BinaryPlan::<f64>::new(&problem, &PlanConfig::default()).unwrap();
            dense_prepare_samples.push(start.elapsed().as_nanos() as f64);
            dense_plan = Some(p);
        }
        let dense_plan = dense_plan.unwrap();

        let mut sparse_out = ddata.clone();
        {
            let mut run = plan
                .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
                .unwrap();
            run.execute(1.0, &adata, &bdata, 0.0, &mut sparse_out)
                .unwrap();
        }
        let mut dense_out = dense_c;
        {
            let av = StridedView::new(&a_dense, &a_dims, &a_strides, 0).unwrap();
            let bv = StridedView::new(&b_dense, &b_dims, &b_strides, 0).unwrap();
            let mut dv = StridedViewMut::new(&mut dense_out, &d_dims, &d_strides, 0).unwrap();
            dense_plan
                .execute_into(&mut exec, 1.0, &av, &bv, &mut dv)
                .unwrap();
        }
        let (_, sparse_dense) = densify(&d, &sparse_out);
        assert_eq!(
            sparse_dense, dense_out,
            "case {name}: dense reference mismatch"
        );

        let mut sparse_samples = Vec::new();
        let mut dense_samples = Vec::new();
        for _ in 0..10 {
            let mut out = vec![0.0; dense_out.len()];
            let mut run = plan
                .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
                .unwrap();
            run.execute(1.0, &adata, &bdata, 0.0, &mut out).unwrap();
            drop(run);
            let av = StridedView::new(&a_dense, &a_dims, &a_strides, 0).unwrap();
            let bv = StridedView::new(&b_dense, &b_dims, &b_strides, 0).unwrap();
            let mut dv = StridedViewMut::new(&mut out, &d_dims, &d_strides, 0).unwrap();
            dense_plan
                .execute_into(&mut exec, 1.0, &av, &bv, &mut dv)
                .unwrap();
        }

        // Size each timed batch to about 3 ms.
        let start = Instant::now();
        for _ in 0..10 {
            let mut run = plan
                .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
                .unwrap();
            run.execute(1.0, &adata, &bdata, 0.0, &mut sparse_out)
                .unwrap();
        }
        let sparse_iters =
            (30_000_000 / start.elapsed().as_nanos().max(1) as usize).clamp(1, 10_000);
        let start = Instant::now();
        for _ in 0..10 {
            let av = StridedView::new(&a_dense, &a_dims, &a_strides, 0).unwrap();
            let bv = StridedView::new(&b_dense, &b_dims, &b_strides, 0).unwrap();
            let mut dv = StridedViewMut::new(&mut dense_out, &d_dims, &d_strides, 0).unwrap();
            dense_plan
                .execute_into(&mut exec, 1.0, &av, &bv, &mut dv)
                .unwrap();
        }
        let dense_iters =
            (30_000_000 / start.elapsed().as_nanos().max(1) as usize).clamp(1, 10_000);

        for rep in 0..reps {
            if rep % 2 == 0 {
                let start = Instant::now();
                let mut run = plan
                    .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
                    .unwrap();
                for _ in 0..sparse_iters {
                    run.execute(1.0, &adata, &bdata, 0.0, &mut sparse_out)
                        .unwrap();
                }
                drop(run);
                sparse_samples.push(start.elapsed().as_nanos() as f64 / sparse_iters as f64);

                let av = StridedView::new(&a_dense, &a_dims, &a_strides, 0).unwrap();
                let bv = StridedView::new(&b_dense, &b_dims, &b_strides, 0).unwrap();
                let mut dv = StridedViewMut::new(&mut dense_out, &d_dims, &d_strides, 0).unwrap();
                let start = Instant::now();
                for _ in 0..dense_iters {
                    dense_plan
                        .execute_into(&mut exec, 1.0, &av, &bv, &mut dv)
                        .unwrap();
                }
                dense_samples.push(start.elapsed().as_nanos() as f64 / dense_iters as f64);
            } else {
                let av = StridedView::new(&a_dense, &a_dims, &a_strides, 0).unwrap();
                let bv = StridedView::new(&b_dense, &b_dims, &b_strides, 0).unwrap();
                let mut dv = StridedViewMut::new(&mut dense_out, &d_dims, &d_strides, 0).unwrap();
                let start = Instant::now();
                for _ in 0..dense_iters {
                    dense_plan
                        .execute_into(&mut exec, 1.0, &av, &bv, &mut dv)
                        .unwrap();
                }
                dense_samples.push(start.elapsed().as_nanos() as f64 / dense_iters as f64);

                let start = Instant::now();
                let mut run = plan
                    .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
                    .unwrap();
                for _ in 0..sparse_iters {
                    run.execute(1.0, &adata, &bdata, 0.0, &mut sparse_out)
                        .unwrap();
                }
                drop(run);
                sparse_samples.push(start.elapsed().as_nanos() as f64 / sparse_iters as f64);
            }
        }

        let prepare_ns = median(&mut prepare_samples);
        let dense_prepare_ns = median(&mut dense_prepare_samples);
        let sparse_ns = median(&mut sparse_samples);
        let dense_ns = median(&mut dense_samples);
        println!(
            "{name},{q},{m},{block},{threads},{},{},{},{},{},{},{},{prepare_ns:.0},{dense_prepare_ns:.0},{sparse_ns:.0},{dense_ns:.0},{:.2}",
            lowerings(&structure.lowerings),
            a.num_blocks(),
            b.num_blocks(),
            d.num_blocks(),
            structure.pairs,
            structure.waves,
            structure.packed_bytes,
            dense_ns / sparse_ns,
        );
    }
}
