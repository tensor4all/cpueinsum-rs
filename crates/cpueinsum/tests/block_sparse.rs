mod common;

use cpueinsum::block_sparse::{
    BlockSparseContractError, BlockSparseDesc, BlockSparseLowering, BlockSparsePlan,
    BlockSparseStorage,
};
use cpueinsum::strided_view::{StridedView, StridedViewMut};
use cpueinsum::{contract_into, BatchPolicy, BatchStrategy, Error, Exec, GroupedRoute, Scalar};
use num_complex::{Complex32, Complex64};
use t4a_desc::ScalarKind;

trait TestScalar:
    Scalar + core::ops::Mul<Output = Self> + core::ops::Add<Output = Self> + core::ops::AddAssign
{
    fn from_i64(n: i64) -> Self;
    fn make_parts(real: f64, imag: f64) -> Self;
    fn bit_words(self) -> Vec<u64>;
}

macro_rules! impl_real {
    ($($t:ty),*) => {$(
        impl TestScalar for $t {
            fn from_i64(n: i64) -> Self { n as $t }
            fn make_parts(real: f64, _imag: f64) -> Self { real as $t }
            fn bit_words(self) -> Vec<u64> { vec![self.to_bits() as u64] }
        }
    )*};
}
macro_rules! impl_complex {
    ($($t:ty),*) => {$(
        impl TestScalar for $t {
            fn from_i64(n: i64) -> Self { Self::new(n as _, 0.0) }
            fn make_parts(real: f64, imag: f64) -> Self { Self::new(real as _, imag as _) }
            fn bit_words(self) -> Vec<u64> {
                vec![self.re.to_bits() as u64, self.im.to_bits() as u64]
            }
        }
    )*};
}
impl_real!(f32, f64);
impl_complex!(Complex32, Complex64);

fn kind<T: Scalar>() -> ScalarKind {
    match T::STORAGE {
        cpueinsum::tcontract::api::DType::F32 => ScalarKind::F32,
        cpueinsum::tcontract::api::DType::F64 => ScalarKind::F64,
        cpueinsum::tcontract::api::DType::C32 => ScalarKind::C32,
        cpueinsum::tcontract::api::DType::C64 => ScalarKind::C64,
    }
}

fn packed_desc<T: Scalar>(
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
    BlockSparseDesc::new(kind::<T>(), sections, extents, flat, offsets, None).unwrap()
}

fn packed_desc_with_offsets<T: Scalar>(
    sections: Vec<usize>,
    extents: Vec<usize>,
    coords: &[Vec<usize>],
    offsets: Vec<usize>,
) -> BlockSparseDesc {
    let flat: Vec<usize> = coords.iter().flatten().copied().collect();
    BlockSparseDesc::new(kind::<T>(), sections, extents, flat, offsets, None).unwrap()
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

fn densify<T: Copy + Default>(desc: &BlockSparseDesc, data: &[T]) -> (Vec<usize>, Vec<T>) {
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
    let mut out = vec![T::default(); total];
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

fn make_data<T: TestScalar>(desc: &BlockSparseDesc, seed: i64, sentinel: i64) -> Vec<T> {
    let touched = {
        let mut v = vec![false; desc.required_len()];
        for block in 0..desc.num_blocks() {
            iter_block_indices(desc, block, |idx, _| v[idx] = true);
        }
        v
    };
    (0..desc.required_len())
        .map(|i| {
            if touched[i] {
                T::from_i64(((i as i64 * 7 + seed) % 11) - 5)
            } else {
                T::from_i64(sentinel)
            }
        })
        .collect()
}

fn check_case<T: TestScalar>(
    a: &BlockSparseDesc,
    modes_a: &[i32],
    b: &BlockSparseDesc,
    modes_b: &[i32],
    d: &BlockSparseDesc,
    modes_d: &[i32],
    alpha: i64,
    beta: i64,
    seed: i64,
) {
    let adata = make_data::<T>(a, seed, 99);
    let bdata = make_data::<T>(b, seed + 3, 99);
    let d_initial = make_data::<T>(d, seed + 5, 99);
    let mut dbuf = d_initial.clone();

    let plan = BlockSparsePlan::<T>::prepare(a, modes_a, b, modes_b, d, modes_d).unwrap();
    let mut scratch = vec![T::default(); plan.scratch_len()];
    let mut exec = Exec::serial();
    {
        let mut run = plan
            .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
            .unwrap();
        run.execute(
            T::from_i64(alpha),
            &adata,
            &bdata,
            T::from_i64(beta),
            &mut dbuf,
        )
        .unwrap();
    }

    let (a_dims, a_dense) = densify(a, &adata);
    let (b_dims, b_dense) = densify(b, &bdata);
    let (d_dims, c_dense) = densify(d, &d_initial);
    let a_strides: Vec<isize> = {
        let mut s = Vec::new();
        let mut at = 1isize;
        for &e in &a_dims {
            s.push(at);
            at *= e as isize;
        }
        s
    };
    let b_strides: Vec<isize> = {
        let mut s = Vec::new();
        let mut at = 1isize;
        for &e in &b_dims {
            s.push(at);
            at *= e as isize;
        }
        s
    };
    let d_strides: Vec<isize> = {
        let mut s = Vec::new();
        let mut at = 1isize;
        for &e in &d_dims {
            s.push(at);
            at *= e as isize;
        }
        s
    };
    let la: Vec<i64> = modes_a.iter().map(|&m| m as i64).collect();
    let lb: Vec<i64> = modes_b.iter().map(|&m| m as i64).collect();
    let ld: Vec<i64> = modes_d.iter().map(|&m| m as i64).collect();
    let mut product = vec![T::default(); c_dense.len()];
    let av = StridedView::new(&a_dense, &a_dims, &a_strides, 0).unwrap();
    let bv = StridedView::new(&b_dense, &b_dims, &b_strides, 0).unwrap();
    let mut pv = StridedViewMut::new(&mut product, &d_dims, &d_strides, 0).unwrap();
    contract_into(&mut Exec::serial(), &av, &la, &bv, &lb, &mut pv, &ld).unwrap();

    let (_, got) = densify(d, &dbuf);
    let mut pattern = vec![false; c_dense.len()];
    for block in 0..d.num_blocks() {
        let c = d.block_coords(block);
        let starts: Vec<Vec<usize>> = (0..d.num_modes()).map(|m| section_starts(d, m)).collect();
        let extents: Vec<usize> = d.block_extents(block).collect();
        if extents.contains(&0) {
            continue;
        }
        let nd = d.num_modes();
        let mut local = vec![0usize; nd];
        loop {
            let mut idx = 0usize;
            for mode in 0..nd {
                idx += (starts[mode][c[mode]] + local[mode]) * d_strides[mode] as usize;
            }
            pattern[idx] = true;
            let mut mode = 0;
            loop {
                if mode == nd {
                    break;
                }
                local[mode] += 1;
                if local[mode] < extents[mode] {
                    break;
                }
                local[mode] = 0;
                mode += 1;
            }
            if mode == nd {
                break;
            }
        }
    }
    for i in 0..got.len() {
        if !pattern[i] {
            continue;
        }
        let expected = T::from_i64(alpha) * product[i] + T::from_i64(beta) * c_dense[i];
        assert_eq!(got[i], expected, "element {i}");
    }

    // Storage outside D's block footprints must be untouched.
    let mut touched = vec![false; d.required_len()];
    for block in 0..d.num_blocks() {
        iter_block_indices(d, block, |idx, _| touched[idx] = true);
    }
    for i in 0..d.required_len() {
        if !touched[i] {
            assert_eq!(dbuf[i], d_initial[i], "untouched element {i}");
        }
    }
}

#[test]
fn abelian_like_pattern_matches_dense() {
    // Three sections per mode with extents [1, 2, 1]; blocks allowed where the
    // charge indices sum to 0 mod 3.
    let ext = vec![1, 2, 1];
    let mut a_coords = Vec::new();
    let mut b_coords = Vec::new();
    let mut d_coords = Vec::new();
    for x in 0..3 {
        for y in 0..3 {
            if (x + y) % 3 == 0 {
                a_coords.push(vec![x, y]);
                b_coords.push(vec![y, x]);
                d_coords.push(vec![x, x]);
            }
        }
    }
    // Ensure D has an unreachable block too.
    if !d_coords.contains(&vec![1, 1]) {
        d_coords.push(vec![1, 1]);
    }
    let a = packed_desc::<f64>(vec![3, 3], [ext.clone(), ext.clone()].concat(), &a_coords);
    let b = packed_desc::<f64>(vec![3, 3], [ext.clone(), ext.clone()].concat(), &b_coords);
    let d = packed_desc::<f64>(vec![3, 3], [ext.clone(), ext.clone()].concat(), &d_coords);
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 2, -1, 1);
}

#[test]
fn random_pattern_all_dtypes_and_beta_zero_nan() {
    // A fixed small random-like pattern over 2x2 sections with unit extents,
    // plus an explicit unreachable D block.
    let a_coords = vec![vec![0, 1], vec![0, 0], vec![1, 1], vec![1, 0]];
    let b_coords = vec![vec![1, 0], vec![0, 0], vec![0, 1], vec![1, 1]];
    let d_coords = vec![vec![0, 0], vec![1, 1], vec![0, 1]];
    let sections = vec![2, 2];
    let ext_a = vec![2, 1, 1, 3];
    let ext_b = vec![1, 3, 2, 1];
    let ext_d = vec![2, 1, 2, 1];
    let a = packed_desc::<f64>(sections.clone(), ext_a.clone(), &a_coords);
    let b = packed_desc::<f64>(sections.clone(), ext_b.clone(), &b_coords);
    let d = packed_desc::<f64>(sections.clone(), ext_d.clone(), &d_coords);
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 3, 2, 2);

    macro_rules! all {
        ($t:ty) => {{
            let a = packed_desc::<$t>(sections.clone(), ext_a.clone(), &a_coords);
            let b = packed_desc::<$t>(sections.clone(), ext_b.clone(), &b_coords);
            let d = packed_desc::<$t>(sections.clone(), ext_d.clone(), &d_coords);
            check_case::<$t>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 2, -3, 4);
        }};
    }
    #[cfg(feature = "dtype-f32")]
    all!(f32);
    #[cfg(feature = "dtype-f64")]
    all!(f64);
    #[cfg(feature = "dtype-c32")]
    all!(Complex32);
    #[cfg(feature = "dtype-c64")]
    all!(Complex64);

    // beta = 0 must not read old C (NaN sentinel).
    let a = packed_desc::<f64>(sections.clone(), ext_a.clone(), &a_coords);
    let b = packed_desc::<f64>(sections.clone(), ext_b.clone(), &b_coords);
    let d = packed_desc::<f64>(sections.clone(), ext_d.clone(), &d_coords);
    let adata = make_data::<f64>(&a, 1, 0);
    let bdata = make_data::<f64>(&b, 2, 0);
    let mut dbuf = vec![f64::NAN; d.required_len()];
    for block in 0..d.num_blocks() {
        iter_block_indices(&d, block, |idx, _| dbuf[idx] = f64::NAN);
    }
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let mut scratch = vec![0.0; plan.scratch_len()];
    let mut exec = Exec::serial();
    plan.bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
        .unwrap()
        .execute(1.0, &adata, &bdata, 0.0, &mut dbuf)
        .unwrap();
    for block in 0..d.num_blocks() {
        iter_block_indices(&d, block, |idx, _| assert!(!dbuf[idx].is_nan()));
    }
}

#[test]
fn direct_and_packed_mode_layouts() {
    let sections = vec![2, 2];
    let ext_a = vec![1, 2, 2, 1];
    let ext_b = vec![2, 1, 1, 2];
    let ext_d = vec![1, 2, 1, 2];
    let a_coords = vec![vec![0, 1], vec![1, 0]];
    let b_coords = vec![vec![1, 0], vec![0, 1]];
    let d_coords = vec![vec![0, 0], vec![1, 1]];

    // Direct: descriptor orders already match M/K and K/N matricization.
    let a = packed_desc::<f64>(sections.clone(), ext_a.clone(), &a_coords);
    let b = packed_desc::<f64>(sections.clone(), ext_b.clone(), &b_coords);
    let d = packed_desc::<f64>(sections.clone(), ext_d.clone(), &d_coords);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    assert_eq!(
        plan.scratch_len(),
        0,
        "direct layout should need no scratch"
    );
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 1, 0, 3);

    // Permuted A modes [1, 0]: A needs packing while B and D stay direct.
    let ext_perm = vec![2, 1, 1, 2];
    let a_perm = packed_desc::<f64>(sections.clone(), ext_perm, &a_coords);
    let plan = BlockSparsePlan::<f64>::prepare(&a_perm, &[1, 0], &b, &[1, 2], &d, &[0, 2]).unwrap();
    assert!(plan.structure().packed_bytes > 0);
    check_case::<f64>(&a_perm, &[1, 0], &b, &[1, 2], &d, &[0, 2], 1, 0, 3);
}

#[test]
fn merged_k_and_ragged_waves() {
    let a_coords = vec![vec![0, 0], vec![0, 1]];
    let b_coords = vec![vec![0, 0], vec![1, 0]];
    let d_coords = vec![vec![0, 0]];

    // Equal contracted sections [2, 2] merge into one GEMM.
    let sections_a = vec![1, 2];
    let sections_b = vec![2, 1];
    let sections_d = vec![1, 1];
    let ext_a = vec![2, 2, 2];
    let ext_b = vec![2, 2, 3];
    let ext_d = vec![2, 3];
    let a = packed_desc::<f64>(sections_a.clone(), ext_a.clone(), &a_coords);
    let b = packed_desc::<f64>(sections_b.clone(), ext_b.clone(), &b_coords);
    let d = packed_desc::<f64>(sections_d.clone(), ext_d.clone(), &d_coords);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let s = plan.structure();
    assert_eq!(s.waves, 1);
    assert_eq!(s.jobs_per_wave, vec![1]);
    assert!(matches!(
        s.lowerings[0],
        BlockSparseLowering::Merged {
            tiles: 2,
            contracted: 4
        }
    ));
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 2, 1, 5);

    // Ragged contracted sections [3, 2] keep ordered waves.
    let ext_a = vec![2, 3, 2];
    let ext_b = vec![3, 2, 3];
    let a = packed_desc::<f64>(sections_a.clone(), ext_a, &a_coords);
    let b = packed_desc::<f64>(sections_b.clone(), ext_b, &b_coords);
    let d = packed_desc::<f64>(sections_d.clone(), ext_d, &d_coords);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let s = plan.structure();
    assert_eq!(s.waves, 2);
    assert_eq!(s.jobs_per_wave, vec![1, 1]);
    assert_eq!(s.lowerings[0], BlockSparseLowering::Waves { pairs: 2 });
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 2, 1, 5);
}

#[test]
fn interleaved_staged_output_and_zero_extent_section() {
    // D blocks stored as interleaved row windows of a shared sector buffer.
    let d_sections = vec![2, 2];
    let d_extents = vec![2, 1, 2, 2];
    let d = BlockSparseDesc::new(
        ScalarKind::F64,
        d_sections,
        d_extents,
        vec![0, 0, 1, 1],
        vec![0, 2],
        Some(vec![1, 4, 1, 4]),
    )
    .unwrap();
    // A/B match D's free modes; B only has label2 coordinate 0, so D's (1, 1)
    // block is unreachable and gets beta * C.
    let a2 = packed_desc::<f64>(vec![2, 1], vec![2, 1, 1], &[vec![0, 0], vec![1, 0]]);
    let b2 = packed_desc::<f64>(vec![1, 2], vec![1, 2, 2], &[vec![0, 0]]);
    // D block 0 is reached; block 1 is unreachable and gets beta*C.
    let plan = BlockSparsePlan::<f64>::prepare(&a2, &[0, 1], &b2, &[1, 2], &d, &[0, 2]).unwrap();
    assert!(plan.scratch_len() > 0, "interleaved D must be staged");
    check_case::<f64>(&a2, &[0, 1], &b2, &[1, 2], &d, &[0, 2], 2, 3, 6);

    // Zero-extent section used by an empty block in A.
    let sections = vec![2, 2];
    let ext_a = vec![2, 0, 1, 2];
    let ext_b = vec![1, 2, 1, 2];
    let ext_d = vec![2, 0, 1, 2];
    let a = packed_desc::<f64>(sections.clone(), ext_a, &[vec![0, 0], vec![1, 1]]);
    let b = packed_desc::<f64>(sections.clone(), ext_b, &[vec![0, 0], vec![1, 1]]);
    let d = packed_desc::<f64>(sections.clone(), ext_d, &[vec![0, 0]]);
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 1, 2, 7);
}

#[test]
fn pruned_pattern_missing_block_and_alpha_zero() {
    let sections = vec![2, 2];
    let extents = vec![1, 1, 1, 1];
    let a_coords = vec![vec![0, 0], vec![1, 1]];
    let b_coords = vec![vec![0, 0], vec![1, 1]];
    // D contains only (0,0); the (1,1) contribution is dropped.
    let d_coords = vec![vec![0, 0]];
    let a = packed_desc::<f64>(sections.clone(), extents.clone(), &a_coords);
    let b = packed_desc::<f64>(sections.clone(), extents.clone(), &b_coords);
    let d = packed_desc::<f64>(sections.clone(), extents.clone(), &d_coords);
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 2, 1, 8);
    check_case::<f64>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2], 0, 2, 8);

    // Missing input block: drop A's (1,1) block entirely.
    let a_missing = packed_desc::<f64>(sections.clone(), extents.clone(), &[vec![0, 0]]);
    let d_both = packed_desc::<f64>(sections.clone(), extents.clone(), &[vec![0, 0], vec![1, 1]]);
    check_case::<f64>(&a_missing, &[0, 1], &b, &[1, 2], &d_both, &[0, 2], 1, 1, 9);
}

fn is_width_two_route(route: GroupedRoute) -> bool {
    matches!(
        route,
        GroupedRoute::Outer { lanes: 2 }
            | GroupedRoute::Inner { threads: 2 }
            | GroupedRoute::Placed { lanes: 2, .. }
            | GroupedRoute::Split { .. }
    )
}

#[test]
fn bitwise_equal_across_widths_and_plan_reuse() {
    // Non-integer data, reused plan on fresh buffers and scalars, width 1 vs 2.
    // Four 64x128x64 merged-K jobs (~4.2M flops) cross the Auto serial cutoff
    // on the reference-cost 2-thread pool, exercising the default Auto width-2
    // route as well as warm replay on the same scratch.
    let sections = vec![2, 2];
    let extents = vec![64, 64, 64, 64];
    let a_coords = vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]];
    let b_coords = vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]];
    let d_coords = vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]];
    let a = packed_desc::<f64>(sections.clone(), extents.clone(), &a_coords);
    let b = packed_desc::<f64>(sections.clone(), extents.clone(), &b_coords);
    let d = packed_desc::<f64>(sections.clone(), extents.clone(), &d_coords);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let waves = plan.structure().waves;
    assert_eq!(waves, 1);
    let make = |scale: f64, n: usize, seed: usize| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let x = ((i + seed) % 13) as f64 * 0.13 + 0.037;
                (x * scale).sin() / 3.0
            })
            .collect()
    };
    let adata = make(1.0, a.required_len(), 1);
    let bdata = make(1.3, b.required_len(), 2);
    let cdata = make(0.7, d.required_len(), 3);

    let mut serial_out = cdata.clone();
    let mut scratch = vec![0.0; plan.scratch_len()];
    {
        let mut exec = Exec::serial();
        let mut run = plan
            .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
            .unwrap();
        run.execute(1.25, &adata, &bdata, 0.5, &mut serial_out)
            .unwrap();
        assert_eq!(run.last_routes(), &[GroupedRoute::Serial]);
    }

    let thread_pool = common::pool_with_reference_costs(2);
    let pool = cpueinsum::Pool::borrow(&thread_pool);
    let mut parallel_exec = Exec::new(&pool, 2).unwrap();
    let root = parallel_exec
        .token()
        .ledger_root()
        .expect("a pooled token is a root");
    let mut parallel_out = cdata.clone();
    {
        let mut run = plan
            .bind(
                parallel_exec.reborrow(),
                BlockSparseStorage::Caller(&mut scratch),
            )
            .unwrap();
        // Warm replay with different scalars/buffers on the same scratch.
        run.execute(1.25, &adata, &bdata, 0.5, &mut parallel_out)
            .unwrap();
        assert_eq!(run.last_routes().len(), waves);
        assert!(
            run.last_routes().iter().copied().all(is_width_two_route),
            "expected width-2 Auto route, got {:?}",
            run.last_routes()
        );
        assert_eq!(threadteam::ledger::installs(root), waves);

        let mut again = cdata.clone();
        run.execute(2.0, &adata, &bdata, 1.0, &mut again).unwrap();
        assert_eq!(run.last_routes().len(), waves);
        assert!(
            run.last_routes().iter().copied().all(is_width_two_route),
            "expected width-2 Auto route on replay, got {:?}",
            run.last_routes()
        );
        assert_eq!(threadteam::ledger::installs(root), 2 * waves);

        let bits: Vec<u64> = again.iter().map(|x| x.to_bits()).collect();
        let mut serial_again = cdata.clone();
        let mut serial_exec = Exec::serial();
        let mut serial_run = plan
            .bind(
                serial_exec.reborrow(),
                BlockSparseStorage::Caller(&mut scratch),
            )
            .unwrap();
        serial_run
            .execute(2.0, &adata, &bdata, 1.0, &mut serial_again)
            .unwrap();
        assert_eq!(serial_run.last_routes(), &[GroupedRoute::Serial]);
        assert_eq!(
            bits,
            serial_again.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        serial_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        parallel_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

fn bitwise_case<T: TestScalar>(
    a: &BlockSparseDesc,
    modes_a: &[i32],
    b: &BlockSparseDesc,
    modes_b: &[i32],
    d: &BlockSparseDesc,
    modes_d: &[i32],
) {
    let make = |n: usize, seed: usize| -> Vec<T> {
        (0..n)
            .map(|i| {
                let x = ((i * 3 + seed) % 17) as f64 * 0.11 - 0.7;
                let y = ((i * 5 + seed) % 13) as f64 * 0.09 - 0.5;
                T::make_parts((x.sin() + x) / 3.0, (y.cos() + y) / 4.0)
            })
            .collect()
    };
    let adata = make(a.required_len(), 1);
    let bdata = make(b.required_len(), 2);
    let cdata = make(d.required_len(), 3);
    let plan = BlockSparsePlan::<T>::prepare(a, modes_a, b, modes_b, d, modes_d).unwrap();
    let waves = plan.structure().waves;
    assert!(waves >= 1);
    let mut scratch = vec![T::default(); plan.scratch_len()];

    let mut serial_out = cdata.clone();
    {
        let mut exec = Exec::serial();
        let mut run = plan
            .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
            .unwrap();
        run.execute(
            T::from_i64(1),
            &adata,
            &bdata,
            T::from_i64(2),
            &mut serial_out,
        )
        .unwrap();
        assert_eq!(run.last_routes(), vec![GroupedRoute::Serial; waves]);
    }

    let thread_pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let pool = cpueinsum::Pool::borrow(&thread_pool);
    // Force width-2 outer lanes so small cross-dtype/lowering test cases
    // genuinely exercise parallel dispatch instead of staying serial under Auto.
    let mut parallel_exec = Exec::new(&pool, 2)
        .unwrap()
        .with_batch_policy(BatchPolicy::new(BatchStrategy::Outer));
    let root = parallel_exec
        .token()
        .ledger_root()
        .expect("a pooled token is a root");
    let mut parallel_out = cdata.clone();
    let mut parallel_run = plan
        .bind(
            parallel_exec.reborrow(),
            BlockSparseStorage::Caller(&mut scratch),
        )
        .unwrap();
    parallel_run
        .execute(
            T::from_i64(1),
            &adata,
            &bdata,
            T::from_i64(2),
            &mut parallel_out,
        )
        .unwrap();
    assert_eq!(
        parallel_run.last_routes(),
        vec![GroupedRoute::Outer { lanes: 2 }; waves]
    );
    assert_eq!(threadteam::ledger::installs(root), waves);

    let serial_bits: Vec<u64> = serial_out.iter().flat_map(|x| x.bit_words()).collect();
    let parallel_bits: Vec<u64> = parallel_out.iter().flat_map(|x| x.bit_words()).collect();
    assert_eq!(serial_bits, parallel_bits);
}

#[test]
fn bitwise_equal_across_widths_all_dtypes_and_lowerings() {
    macro_rules! run {
        ($t:ty) => {{
            let sections = vec![2, 2];
            let coords = vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]];

            // Equal positive contracted extents: merged-K lowering.
            let a = packed_desc::<$t>(sections.clone(), vec![3, 4, 2, 2], &coords);
            let b = packed_desc::<$t>(sections.clone(), vec![2, 2, 5, 6], &coords);
            let d = packed_desc::<$t>(sections.clone(), vec![3, 4, 5, 6], &coords);
            assert_eq!(
                BlockSparsePlan::<$t>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2])
                    .unwrap()
                    .structure()
                    .waves,
                1
            );
            bitwise_case::<$t>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]);

            // Ragged contracted extents: ordered-wave lowering.
            let a = packed_desc::<$t>(sections.clone(), vec![3, 4, 2, 3], &coords);
            let b = packed_desc::<$t>(sections.clone(), vec![2, 3, 5, 6], &coords);
            let d = packed_desc::<$t>(sections.clone(), vec![3, 4, 5, 6], &coords);
            assert_eq!(
                BlockSparsePlan::<$t>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2])
                    .unwrap()
                    .structure()
                    .waves,
                2
            );
            bitwise_case::<$t>(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]);

            // Permuted A mode order [1, 0]: A is packed into scratch.
            let a_perm = packed_desc::<$t>(sections.clone(), vec![2, 3, 3, 4], &coords);
            let plan =
                BlockSparsePlan::<$t>::prepare(&a_perm, &[1, 0], &b, &[1, 2], &d, &[0, 2]).unwrap();
            assert!(plan.structure().packed_bytes > 0);
            bitwise_case::<$t>(&a_perm, &[1, 0], &b, &[1, 2], &d, &[0, 2]);
        }};
    }
    #[cfg(feature = "dtype-f32")]
    run!(f32);
    #[cfg(feature = "dtype-f64")]
    run!(f64);
    #[cfg(feature = "dtype-c32")]
    run!(Complex32);
    #[cfg(feature = "dtype-c64")]
    run!(Complex64);
}

#[test]
fn short_buffers_and_scratch_are_rejected_before_writes() {
    let sections = vec![1, 1];
    let extents = vec![2, 2];
    let a = packed_desc::<f64>(sections.clone(), extents.clone(), &[vec![0, 0]]);
    let b = packed_desc::<f64>(sections.clone(), extents.clone(), &[vec![0, 0]]);
    // Non-packed D strides make the destination staged, so scratch is nonempty.
    let d = BlockSparseDesc::new(
        ScalarKind::F64,
        sections,
        extents,
        vec![0, 0],
        vec![0],
        Some(vec![1, 4]),
    )
    .unwrap();
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    assert!(plan.scratch_len() > 0);
    let mut scratch = vec![0.0; plan.scratch_len()];
    let mut exec = Exec::serial();
    assert!(plan
        .bind(
            exec.reborrow(),
            BlockSparseStorage::Caller(&mut scratch[..0])
        )
        .is_err());
    let mut run = plan
        .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
        .unwrap();
    let mut out = [f64::NAN; 4];
    assert!(run
        .execute(1.0, &[1.0; 3], &[1.0; 4], 0.0, &mut out)
        .is_err());
    assert!(out.iter().all(|x| x.is_nan()));
    let mut d_short = [f64::NAN; 3];
    assert!(run
        .execute(1.0, &[1.0; 4], &[1.0; 4], 0.0, &mut d_short)
        .is_err());
}

#[test]
fn duplicate_offsets_with_gap_preserve_padding() {
    // Two D blocks with a gap between their packed spans; sentinel in the gap
    // must survive.
    let sections = vec![2, 1];
    let extents = vec![2, 2, 1];
    let a = packed_desc::<f64>(vec![2, 1], vec![2, 2, 1], &[vec![0, 0], vec![1, 0]]);
    let b = packed_desc::<f64>(vec![1, 1], vec![1, 1], &[vec![0, 0]]);
    let d =
        packed_desc_with_offsets::<f64>(sections, extents, &[vec![0, 0], vec![1, 0]], vec![0, 6]);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let mut scratch = vec![0.0; plan.scratch_len()];
    let mut exec = Exec::serial();
    let mut run = plan
        .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
        .unwrap();
    let adata: Vec<f64> = (0..a.required_len()).map(|i| i as f64).collect();
    let bdata: Vec<f64> = (0..b.required_len()).map(|i| i as f64 + 1.0).collect();
    let mut dbuf = vec![123.0; d.required_len()];
    run.execute(1.0, &adata, &bdata, 0.0, &mut dbuf).unwrap();
    assert_eq!(dbuf[4], 123.0);
    assert_eq!(dbuf[5], 123.0);
    assert_eq!(dbuf.len(), d.required_len());
}

#[test]
fn shared_free_batch_mode_matches_dense() {
    // A(x, k) B(k, x) -> D(x): x is shared by A, B and D (a batch label),
    // while k is contracted.
    let sections = vec![2, 2];
    let ext_a = vec![2, 2, 2, 2];
    let ext_b = vec![2, 2, 2, 2];
    let ext_d = vec![2, 2];
    let a_coords = vec![vec![0, 0], vec![1, 1]];
    let b_coords = vec![vec![0, 0], vec![1, 1]];
    let d_coords = vec![vec![0], vec![1]];
    let a = packed_desc::<f64>(sections.clone(), ext_a, &a_coords);
    let b = packed_desc::<f64>(sections.clone(), ext_b, &b_coords);
    let d = packed_desc::<f64>(vec![2], ext_d, &d_coords);
    check_case::<f64>(&a, &[0, 1], &b, &[1, 0], &d, &[0], 2, 1, 11);
}

#[test]
fn descriptor_error_tests_surface_through_prepare() {
    use cpueinsum::block_sparse::BlockSparseError;
    let ok = packed_desc::<f64>(vec![1, 1], vec![2, 2], &[vec![0, 0]]);
    // Duplicate block.
    let dup = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![1, 1],
        vec![2, 2],
        vec![0, 0, 0, 0],
        vec![0, 4],
        None,
    );
    assert!(matches!(dup, Err(BlockSparseError::DuplicateBlock { .. })));
    // Out-of-range coordinate.
    let range = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![1, 1],
        vec![2, 2],
        vec![1, 0],
        vec![0],
        None,
    );
    assert!(matches!(
        range,
        Err(BlockSparseError::CoordOutOfRange { .. })
    ));
    // Overlapping block footprints.
    let overlap = BlockSparseDesc::new(
        ScalarKind::F64,
        vec![2, 1],
        vec![2, 2, 2],
        vec![0, 0, 1, 0],
        vec![0, 1],
        None,
    );
    assert!(matches!(overlap, Err(BlockSparseError::Overlap { .. })));
    // Segmentation mismatch on a shared mode.
    let d = packed_desc::<f64>(vec![1, 1], vec![3, 2], &[vec![0, 0]]);
    let b = packed_desc::<f64>(vec![1, 1], vec![2, 2], &[vec![0, 0]]);
    let plan = BlockSparsePlan::<f64>::prepare(&ok, &[0, 1], &b, &[1, 2], &d, &[0, 2]);
    assert!(plan.is_err());
}

#[test]
fn team_local_storage_paths() {
    use std::time::Duration;
    use threadteam::{PlacementAllocError, ProcBind};

    // Equal contracted extents: merged-K lowering needs nonempty scratch.
    let sections = vec![2, 2];
    let coords = vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]];
    let a = packed_desc::<f64>(sections.clone(), vec![3, 4, 2, 2], &coords);
    let b = packed_desc::<f64>(sections.clone(), vec![2, 2, 5, 6], &coords);
    let d = packed_desc::<f64>(sections, vec![3, 4, 5, 6], &coords);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    assert!(plan.scratch_len() > 0);

    let adata = make_data::<f64>(&a, 1, 0);
    let bdata = make_data::<f64>(&b, 2, 0);
    let cdata = make_data::<f64>(&d, 3, 0);

    let mut caller_scratch = vec![0.0; plan.scratch_len()];
    let mut caller_out = cdata.clone();
    {
        let mut exec = Exec::serial();
        plan.bind(
            exec.reborrow(),
            BlockSparseStorage::Caller(&mut caller_scratch),
        )
        .unwrap()
        .execute(1.5, &adata, &bdata, -0.5, &mut caller_out)
        .unwrap();
    }

    // Serial and plain-pool Exec have no persistent Team/workspace.
    assert!(matches!(
        plan.bind(
            Exec::serial(),
            BlockSparseStorage::TeamLocal {
                max_mapped_bytes: 1 << 20,
            },
        ),
        Err(Error::BlockSparseContract(
            BlockSparseContractError::UnavailableTeam
        ))
    ));
    let plain_pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let pool = cpueinsum::Pool::borrow(&plain_pool);
    assert!(matches!(
        plan.bind(
            Exec::new(&pool, 2).unwrap(),
            BlockSparseStorage::TeamLocal {
                max_mapped_bytes: 1 << 20,
            },
        ),
        Err(Error::BlockSparseContract(
            BlockSparseContractError::UnavailableTeam
        ))
    ));

    // Persistent Team path.
    let team_pool = threadteam::Pool::builder()
        .threads(2)
        .proc_bind(&[ProcBind::Close])
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let team = team_pool.into_team(2).unwrap();
    let mut exec = Exec::from_token(team.exec(2), None, BatchPolicy::new(BatchStrategy::Outer));

    #[cfg(not(target_os = "linux"))]
    {
        assert!(matches!(
            plan.bind(
                exec.reborrow(),
                BlockSparseStorage::TeamLocal {
                    max_mapped_bytes: 1 << 20,
                },
            ),
            Err(Error::BlockSparseContract(
                BlockSparseContractError::Placement(PlacementAllocError::Unsupported)
            ))
        ));
    }

    #[cfg(target_os = "linux")]
    {
        let all_nodes_known = exec
            .token()
            .team(|t| t.places().iter().all(|p| !p.node.is_unknown()))
            .unwrap();
        if !all_nodes_known {
            assert!(matches!(
                plan.bind(
                    exec.reborrow(),
                    BlockSparseStorage::TeamLocal {
                        max_mapped_bytes: 1 << 20,
                    },
                ),
                Err(Error::BlockSparseContract(
                    BlockSparseContractError::Placement(PlacementAllocError::UnknownNode { .. })
                ))
            ));
            return;
        }

        // Zero cap must be rejected before any execution.
        assert!(matches!(
            plan.bind(
                exec.reborrow(),
                BlockSparseStorage::TeamLocal {
                    max_mapped_bytes: 0,
                },
            ),
            Err(Error::BlockSparseContract(
                BlockSparseContractError::Placement(PlacementAllocError::CapExceeded { .. })
            ))
        ));

        let mut run = plan
            .bind(
                exec.reborrow(),
                BlockSparseStorage::TeamLocal {
                    max_mapped_bytes: 1 << 20,
                },
            )
            .unwrap();
        let mut team_out = cdata.clone();
        run.execute(1.5, &adata, &bdata, -0.5, &mut team_out)
            .unwrap();
        assert_eq!(run.last_routes(), &[GroupedRoute::Outer { lanes: 2 }]);
        assert_eq!(
            team_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            caller_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        );
    }
}

#[test]
fn high_rank_all_extent_one_block_does_not_overflow_stack() {
    // Run on a 1 MiB stack: rank-deep recursion at rank 65_536 would overflow
    // the stack even on a beta-only replay, whereas iterative traversal uses
    // constant stack space.
    std::thread::Builder::new()
        .name("high-rank-block-sparse".into())
        .stack_size(1024 * 1024)
        .spawn(|| {
            const RANK: usize = 65_536;
            let unit_desc = || {
                BlockSparseDesc::new(
                    ScalarKind::F64,
                    vec![1; RANK],
                    vec![1; RANK],
                    vec![0; RANK],
                    vec![0],
                    None,
                )
                .unwrap()
            };
            let a = unit_desc();
            let b = unit_desc();
            let d = unit_desc();
            // Mode 0 is M, mode 1 is K, mode RANK is N, modes 2..RANK are batch.
            let modes_a: Vec<i32> = (0..RANK as i32).collect();
            let mut modes_b = Vec::with_capacity(RANK);
            modes_b.push(1);
            modes_b.push(RANK as i32);
            modes_b.extend(2..RANK as i32);
            let mut modes_d = Vec::with_capacity(RANK);
            modes_d.push(0);
            modes_d.push(RANK as i32);
            modes_d.extend(2..RANK as i32);

            let plan =
                BlockSparsePlan::<f64>::prepare(&a, &modes_a, &b, &modes_b, &d, &modes_d).unwrap();
            let mut scratch = vec![0.0; plan.scratch_len()];
            let mut exec = Exec::serial();
            let mut run = plan
                .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))
                .unwrap();

            // Beta-only replay (alpha = 0).
            let mut cd = [3.0];
            run.execute(0.0, &[2.0], &[5.0], 2.5, &mut cd).unwrap();
            assert_eq!(cd, [7.5]);

            // Strong zero (alpha = 0, beta = 0) must not read NaN.
            let mut cd_nan = [f64::NAN];
            run.execute(0.0, &[2.0], &[5.0], 0.0, &mut cd_nan).unwrap();
            assert_eq!(cd_nan, [0.0]);

            // Full contraction replay.
            let mut cd_full = [10.0];
            run.execute(2.0, &[3.0], &[4.0], 0.5, &mut cd_full).unwrap();
            assert_eq!(cd_full, [29.0]);
            drop(run);

            // High-rank block with two non-unit modes (extent 2) in non-canonical
            // order so pack_block and scatter_block also walk at high rank.
            let mut ext_a = vec![1; RANK];
            ext_a[0] = 2;
            ext_a[1] = 2;
            let mut ext_b = vec![1; RANK];
            ext_b[0] = 2;
            ext_b[1] = 2;
            let mut ext_d = vec![1; RANK];
            ext_d[0] = 2;
            ext_d[1] = 2;
            let a_packed = BlockSparseDesc::new(
                ScalarKind::F64,
                vec![1; RANK],
                ext_a,
                vec![0; RANK],
                vec![0],
                None,
            )
            .unwrap();
            let b_direct = BlockSparseDesc::new(
                ScalarKind::F64,
                vec![1; RANK],
                ext_b,
                vec![0; RANK],
                vec![0],
                None,
            )
            .unwrap();
            let mut d_strides = vec![4; RANK];
            d_strides[0] = 2;
            d_strides[1] = 4;
            let d_staged = BlockSparseDesc::new(
                ScalarKind::F64,
                vec![1; RANK],
                ext_d,
                vec![0; RANK],
                vec![0],
                Some(d_strides),
            )
            .unwrap();
            // Swap modes 0 and 1 on A so A must be packed; D has row stride 2 so D is staged.
            let mut modes_a_swapped = modes_a;
            modes_a_swapped.swap(0, 1);
            let plan2 = BlockSparsePlan::<f64>::prepare(
                &a_packed,
                &modes_a_swapped,
                &b_direct,
                &modes_b,
                &d_staged,
                &modes_d,
            )
            .unwrap();
            assert!(plan2.scratch_len() > 0);
            let mut scratch2 = vec![0.0; plan2.scratch_len()];
            let mut run2 = plan2
                .bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch2))
                .unwrap();
            // A stored (k, i) = [[1, 2], [3, 4]] -> A(i, k) = [[1, 3], [2, 4]]
            // B stored (k, j) = [[1, 0], [0, 1]] (identity)
            // D = A * B at strides [2, 4]: indices 0, 2, 4, 6 receive 1, 2, 3, 4.
            let mut cd2 = vec![99.0; d_staged.required_len()];
            run2.execute(
                1.0,
                &[1.0, 3.0, 2.0, 4.0],
                &[1.0, 0.0, 0.0, 1.0],
                0.0,
                &mut cd2,
            )
            .unwrap();
            assert_eq!(cd2[0], 1.0);
            assert_eq!(cd2[2], 2.0);
            assert_eq!(cd2[4], 3.0);
            assert_eq!(cd2[6], 4.0);
            // Untouched padding stays 99.0.
            assert_eq!(cd2[1], 99.0);
            assert_eq!(cd2[3], 99.0);
            assert_eq!(cd2[5], 99.0);
        })
        .unwrap()
        .join()
        .unwrap();
}
