use super::*;
use t4a_desc::ScalarKind::F64;

fn grid(n: usize, coords: &[[usize; 2]]) -> BlockSparseDesc {
    BlockSparseDesc::new(
        F64,
        vec![n, n],
        vec![1; 2 * n],
        coords.as_flattened().to_vec(),
        (0..coords.len()).collect(),
        None,
    )
    .unwrap()
}

#[test]
fn explicit_and_inferred_patterns() {
    let a = grid(3, &[[1, 2], [1, 0], [0, 1], [2, 2]]);
    let b = grid(3, &[[2, 0], [0, 0], [0, 2]]);
    let d = grid(3, &[[1, 0], [2, 1]]);
    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    assert_eq!(plan.pairs_by_output(), &[vec![(0, 0), (1, 1)], vec![]]);
    assert_eq!(
        contracted_pattern(&a, &[0, 1], &b, &[1, 2], &[2, 0]).unwrap(),
        [vec![0, 1], vec![0, 2], vec![2, 1]]
    );
    assert_eq!(
        BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &grid(2, &[]), &[0, 2])
            .unwrap_err(),
        Error::Segmentation(0)
    );
}

#[test]
fn probes_visit_only_matching_candidates() {
    let a = grid(64, &(0..32).map(|i| [i, i]).collect::<Vec<_>>());
    let b = grid(64, &(31..64).map(|i| [i, i]).collect::<Vec<_>>());
    let join = Join::new(&a, &[0, 1], &b, &[1, 2], &[0, 2]).unwrap();
    assert_eq!(join.visit_counted(&a, &b, |_, _, _| {}), [33, 32, 1]);
    let disjoint = grid(64, &[[32, 32]]);
    assert_eq!(
        join.visit_counted(&a, &disjoint, |_, _, _| unreachable!()),
        [1, 32, 0]
    );
    let d = grid(64, &[[0, 0]]);
    assert!(
        BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2])
            .unwrap()
            .pairs_by_output()[0]
            .is_empty()
    );
}

#[test]
fn checked_descriptor_errors() {
    let make =
        |coords, offsets| BlockSparseDesc::new(F64, vec![2], vec![1, 1], coords, offsets, None);
    assert!(matches!(
        make(vec![0, 0], vec![0, 1]),
        Err(BlockSparseError::DuplicateBlock { .. })
    ));
    let range_error = make(vec![2], vec![0]).unwrap_err();
    assert!(matches!(
        crate::Error::from(range_error),
        crate::Error::BlockSparseDesc(_)
    ));
    assert!(matches!(
        make(vec![0, 1], vec![0, 0]),
        Err(BlockSparseError::Overlap { .. })
    ));
}

#[test]
fn empty_output_with_large_shared_key_bucket() {
    const N: usize = 65_536;
    let a_coords: Vec<usize> = (0..N).flat_map(|i| [i, 0]).collect();
    let b_coords: Vec<usize> = (0..N).flat_map(|j| [0, j]).collect();
    let offsets: Vec<usize> = (0..N).collect();
    let a = BlockSparseDesc::new(
        F64,
        vec![N, 1],
        vec![1; N + 1],
        a_coords,
        offsets.clone(),
        None,
    )
    .unwrap();
    let b = BlockSparseDesc::new(F64, vec![1, N], vec![1; N + 1], b_coords, offsets, None).unwrap();
    let d = BlockSparseDesc::new(F64, vec![N, N], vec![1; 2 * N], vec![], vec![], None).unwrap();

    let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2]).unwrap();
    let expected: &[Vec<(usize, usize)>] = &[];
    assert_eq!(plan.pairs_by_output(), expected);

    let bad_d = BlockSparseDesc::new(
        F64,
        vec![N - 1, N],
        vec![1; 2 * N - 1],
        vec![],
        vec![],
        None,
    )
    .unwrap();
    assert_eq!(
        BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &bad_d, &[0, 2]).unwrap_err(),
        Error::Segmentation(0)
    );
}
