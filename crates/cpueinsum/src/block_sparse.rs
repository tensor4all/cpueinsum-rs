//! Structural preparation for binary block-sparse contractions.

use std::collections::{BTreeSet, HashMap};
use std::marker::PhantomData;

pub use t4a_desc::block_sparse::{BlockSparseDesc, BlockSparseError};

use crate::Scalar;

/// Incompatible descriptors or mode labels for a binary contraction.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum BlockSparseContractError {
    /// The label count must equal the descriptor rank.
    #[error("mode count does not match descriptor rank for {operand}")]
    Rank {
        /// Operand name.
        operand: &'static str,
    },
    /// Repeated labels within an operand are unsupported.
    #[error("repeated mode {mode} in {operand}")]
    Duplicate {
        /// Operand name.
        operand: &'static str,
        /// Repeated label.
        mode: i32,
    },
    /// An output label is absent from both inputs, or a reduced label occurs in only one input.
    #[error("unsupported mode {0}")]
    Mode(i32),
    /// Shared labels must have identical section extents in order.
    #[error("section extents differ for mode {0}")]
    Segmentation(i32),
    /// Every descriptor must use the plan's scalar kind (or the same input kind for pattern inference).
    #[error("scalar kind mismatch for {0}")]
    Scalar(&'static str),
}

use BlockSparseContractError as Error;

/// Structure-only preparation for an explicit output pattern. No buffers are retained.
#[derive(Debug)]
pub struct BlockSparsePlan<T: Scalar> {
    pairs: Vec<Vec<(usize, usize)>>,
    scalar: PhantomData<T>,
}

impl<T: Scalar> BlockSparsePlan<T> {
    /// Match input blocks onto the supplied output blocks without extending the pattern.
    ///
    /// # Errors
    /// Returns [`BlockSparseContractError`] if descriptor scalar kinds, mode labels,
    /// ranks or shared section extents are incompatible.
    pub fn prepare(
        a: &BlockSparseDesc,
        modes_a: &[i32],
        b: &BlockSparseDesc,
        modes_b: &[i32],
        d: &BlockSparseDesc,
        modes_d: &[i32],
    ) -> Result<Self, Error> {
        for (operand, desc) in [("A", a), ("B", b), ("D", d)] {
            if desc.scalar() != crate::grouped::scalar_kind(T::STORAGE) {
                return Err(Error::Scalar(operand));
            }
        }
        let join = Join::new(a, modes_a, b, modes_b, modes_d)?;
        check_rank(d, modes_d, "D")?;
        for (axis, &mode) in modes_d.iter().enumerate() {
            let (input, input_axis) = match join.output[axis] {
                Source::A(i) => (a, i),
                Source::B(i) => (b, i),
            };
            if d.mode_section_extents(axis) != input.mode_section_extents(input_axis) {
                return Err(Error::Segmentation(mode));
            }
        }
        if d.num_blocks() == 0 {
            return Ok(Self {
                pairs: Vec::new(),
                scalar: PhantomData,
            });
        }
        let destinations: HashMap<_, _> = (0..d.num_blocks())
            .map(|i| (d.block_coords(i), i))
            .collect();
        let mut pairs = vec![Vec::new(); d.num_blocks()];
        join.visit(a, b, |ai, bi, coords| {
            if let Some(&di) = destinations.get(coords) {
                pairs[di].push((ai, bi));
            }
        });
        Ok(Self {
            pairs,
            scalar: PhantomData,
        })
    }

    /// Input block index pairs in D descriptor order, each sorted by A index then B index.
    pub fn pairs_by_output(&self) -> &[Vec<(usize, usize)>] {
        &self.pairs
    }
}

/// Return the distinct matched output coordinates in lexicographic order, in `modes_d` order.
///
/// An absent input block has no partners. This helper does not build an output descriptor.
///
/// # Errors
/// Returns [`BlockSparseContractError`] for incompatible input descriptors or mode labels.
pub fn contracted_pattern(
    a: &BlockSparseDesc,
    modes_a: &[i32],
    b: &BlockSparseDesc,
    modes_b: &[i32],
    modes_d: &[i32],
) -> Result<Vec<Vec<usize>>, Error> {
    if a.scalar() != b.scalar() {
        return Err(Error::Scalar("B"));
    }
    let join = Join::new(a, modes_a, b, modes_b, modes_d)?;
    let mut pattern = BTreeSet::new();
    join.visit(a, b, |_, _, coords| {
        if !pattern.contains(coords) {
            pattern.insert(coords.to_vec());
        }
    });
    Ok(pattern.into_iter().collect())
}

fn check_rank(desc: &BlockSparseDesc, modes: &[i32], operand: &'static str) -> Result<(), Error> {
    if desc.num_modes() != modes.len() {
        return Err(Error::Rank { operand });
    }
    Ok(())
}

fn axes(modes: &[i32], operand: &'static str) -> Result<HashMap<i32, usize>, Error> {
    let mut axes = HashMap::new();
    for (i, &mode) in modes.iter().enumerate() {
        if axes.insert(mode, i).is_some() {
            return Err(Error::Duplicate { operand, mode });
        }
    }
    Ok(axes)
}

trait VisitObserver {
    fn on_insert(&mut self) {}
    fn on_probe(&mut self) {}
    fn on_candidate(&mut self) {}
}

struct NoObserver;

impl VisitObserver for NoObserver {}

#[cfg(test)]
struct VisitCounts([u128; 3]);

#[cfg(test)]
impl VisitObserver for VisitCounts {
    fn on_insert(&mut self) {
        self.0[0] += 1;
    }

    fn on_probe(&mut self) {
        self.0[1] += 1;
    }

    fn on_candidate(&mut self) {
        self.0[2] += 1;
    }
}

enum Source {
    A(usize),
    B(usize),
}

struct Join {
    shared: Vec<(usize, usize)>,
    output: Vec<Source>,
}

impl Join {
    fn new(
        a: &BlockSparseDesc,
        modes_a: &[i32],
        b: &BlockSparseDesc,
        modes_b: &[i32],
        modes_d: &[i32],
    ) -> Result<Self, Error> {
        check_rank(a, modes_a, "A")?;
        check_rank(b, modes_b, "B")?;
        let a_axes = axes(modes_a, "A")?;
        let b_axes = axes(modes_b, "B")?;
        let d_axes = axes(modes_d, "D")?;
        let mut shared = Vec::new();
        for (ai, &mode) in modes_a.iter().enumerate() {
            if let Some(&bi) = b_axes.get(&mode) {
                if a.mode_section_extents(ai) != b.mode_section_extents(bi) {
                    return Err(Error::Segmentation(mode));
                }
                // Shared free (batch) labels must agree as well as contracted labels.
                shared.push((ai, bi));
            } else if !d_axes.contains_key(&mode) {
                return Err(Error::Mode(mode));
            }
        }
        for &mode in modes_b {
            if !a_axes.contains_key(&mode) && !d_axes.contains_key(&mode) {
                return Err(Error::Mode(mode));
            }
        }
        let output = modes_d
            .iter()
            .map(|mode| {
                if let Some(&i) = a_axes.get(mode) {
                    Ok(Source::A(i))
                } else if let Some(&i) = b_axes.get(mode) {
                    Ok(Source::B(i))
                } else {
                    Err(Error::Mode(*mode))
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { shared, output })
    }

    fn visit(
        &self,
        a: &BlockSparseDesc,
        b: &BlockSparseDesc,
        pair: impl FnMut(usize, usize, &[usize]),
    ) {
        self.visit_with(a, b, &mut NoObserver, pair);
    }

    #[cfg(test)]
    fn visit_counted(
        &self,
        a: &BlockSparseDesc,
        b: &BlockSparseDesc,
        pair: impl FnMut(usize, usize, &[usize]),
    ) -> [u128; 3] {
        // Counts inserts, probes and candidate visits before D filtering.
        let mut counts = VisitCounts([0; 3]);
        self.visit_with(a, b, &mut counts, pair);
        counts.0
    }

    fn visit_with(
        &self,
        a: &BlockSparseDesc,
        b: &BlockSparseDesc,
        observer: &mut impl VisitObserver,
        mut pair: impl FnMut(usize, usize, &[usize]),
    ) {
        let mut buckets: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
        let mut key = Vec::with_capacity(self.shared.len());
        for bi in 0..b.num_blocks() {
            observer.on_insert();
            key.clear();
            key.extend(
                self.shared
                    .iter()
                    .map(|&(_, axis)| b.block_coords(bi)[axis]),
            );
            if let Some(bucket) = buckets.get_mut(key.as_slice()) {
                bucket.push(bi);
            } else {
                buckets.insert(key.clone(), vec![bi]);
            }
        }
        let mut coords = Vec::with_capacity(self.output.len());
        for ai in 0..a.num_blocks() {
            observer.on_probe();
            let ac = a.block_coords(ai);
            key.clear();
            key.extend(self.shared.iter().map(|&(axis, _)| ac[axis]));
            if let Some(bucket) = buckets.get(key.as_slice()) {
                for &bi in bucket {
                    observer.on_candidate();
                    let bc = b.block_coords(bi);
                    coords.clear();
                    coords.extend(self.output.iter().map(|axis| match *axis {
                        Source::A(i) => ac[i],
                        Source::B(i) => bc[i],
                    }));
                    pair(ai, bi, &coords);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
