//! Block-sparse binary contraction following NVIDIA cuTENSOR's block-sparse model.
//!
//! Each operand is a [`BlockSparseDesc`](t4a_desc::block_sparse::BlockSparseDesc):
//! a section table per mode, a caller-ordered list of nonzero block coordinates,
//! and per-block element offsets into one base buffer with optional strides.
//! Sections are plain extents; no sector or fusion-rule type crosses this API.
//!
//! [`BlockSparsePlan::prepare`] validates the mode labels and shared section
//! extents, enumerates matching `(A block, B block)` pairs with a hash join on
//! the contracted modes, and lowers each destination block either to one
//! merged-K GEMM or to ordered accumulation waves on the existing grouped-GEMM
//! route. The plan holds structure only. [`BlockSparsePlan::bind`] mints a
//! [`BlockSparseRun`] carrying the [`Exec`] and scratch storage, and
//! [`BlockSparseRun::execute`] evaluates the contraction
//!
//! ```text
//! D <- alpha * sum(A * B) + beta * C
//! ```
//!
//! in place over D's described block pattern (`C` and `D` are the same
//! descriptor and buffer, as in cuTENSOR). Contributions outside D's pattern
//! are dropped; a D block with no matched pair receives `beta * C` (a strong
//! zero when `beta = 0`, never reading old `C`). Each D block accumulates its
//! pairs in a fixed order (ascending A index, then B index), so a plan is
//! bitwise reproducible across thread counts. [`contracted_pattern`] separately
//! returns the deduplicated union of matched output coordinates in
//! lexicographic order.
//!
//! # Mapping to cuTENSOR
//!
//! The descriptor field table lives in `t4a_desc::block_sparse`. The call-level
//! mapping follows the cuTENSOR 2.7.0 block-sparse data model. As noted there,
//! the C header spellings are provisional (cuTENSOR's block-sparse API is beta
//! and `cutensor.h` was not available locally), and this module mirrors the
//! data model rather than the exact C symbols.
//!
//! | Here | cuTENSOR 2.7.0 data model (provisional C spellings) |
//! | --- | --- |
//! | [`BlockSparseDesc`](t4a_desc::block_sparse::BlockSparseDesc) | `cutensorCreateBlockSparseTensorDescriptor` |
//! | `modes_a`, `modes_b`, `modes_d` labels | `modeA[]`, `modeB[]`, `modeC[]`, `modeD[]` (`descC` and `descD` are identical) |
//! | [`BlockSparsePlan::prepare`] | `cutensorCreateBlockSparseContraction` plus its structure-only plan |
//! | [`BlockSparsePlan::bind`] + [`BlockSparseRun::execute`] | `cutensorBlockSparseContract(plan, alpha, beta, ...)`, per call scalars |
//! | `D` overwritten in place over `C` | single `C`/`D` descriptor and buffer |
//! | [`BlockSparseStorage`] | CPU lowering detail, no cuTENSOR counterpart |
//! | [`BlockSparseStructure`] | CPU diagnostic report, no cuTENSOR counterpart |
//! | [`contracted_pattern`] | convenience helper, no cuTENSOR counterpart |
//!
//! Only identity operand ops are implemented, matching cuTENSOR's block-sparse
//! contraction; conjugation is deferred.

use std::collections::{BTreeSet, HashMap};
use std::marker::PhantomData;

pub use t4a_desc::block_sparse::{BlockSparseDesc, BlockSparseError};

use crate::{Exec, GroupedRoute, Scalar};

mod lower;
use lower::LayoutPlan;
pub use lower::{BlockSparseLowering, BlockSparseStorage, BlockSparseStructure};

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
    /// Checked arithmetic overflowed while lowering the contraction.
    #[error("block-sparse contraction overflowed while computing {what}")]
    Overflow {
        /// The checked quantity.
        what: &'static str,
    },
    /// An operand buffer is shorter than its descriptor requires.
    #[error("block-sparse {operand} buffer has {have} elements, {needed} needed")]
    Length {
        /// Operand name.
        operand: &'static str,
        /// Elements required.
        needed: usize,
        /// Elements supplied.
        have: usize,
    },
    /// Caller-owned scratch is too short for the prepared plan.
    #[error("block-sparse scratch has {have} elements, {needed} needed")]
    ScratchLength {
        /// Elements required.
        needed: usize,
        /// Elements supplied.
        have: usize,
    },
    /// Team-local storage requires a persistent Team with a workspace.
    #[error("team-local block-sparse storage requires a persistent Team with a workspace")]
    UnavailableTeam,
    /// Team placed-buffer allocation failed.
    #[error("team-local block-sparse storage allocation failed: {0}")]
    Placement(#[from] threadteam::PlacementAllocError),
    /// A reusable grouped child could not be prepared.
    #[error("block-sparse grouped execution preparation failed: {message}")]
    Build {
        /// Underlying error text.
        message: String,
    },
}

use BlockSparseContractError as Error;

/// Structure-only preparation for an explicit output pattern. No buffers are retained.
#[derive(Debug)]
pub struct BlockSparsePlan<T: Scalar> {
    pairs: Vec<Vec<(usize, usize)>>,
    desc_a: BlockSparseDesc,
    desc_b: BlockSparseDesc,
    desc_d: BlockSparseDesc,
    layout: LayoutPlan<T>,
    structure: BlockSparseStructure,
    scalar: PhantomData<T>,
}

impl<T: Scalar> BlockSparsePlan<T> {
    /// Match input blocks onto the supplied output blocks without extending the pattern.
    ///
    /// # Examples
    ///
    /// ```
    /// use cpueinsum::block_sparse::{BlockSparseDesc, BlockSparsePlan, BlockSparseStorage};
    /// use cpueinsum::Exec;
    /// use t4a_desc::ScalarKind;
    /// // A(i, k) B(k, j) -> D(i, j), one 2x2 block per operand.
    /// let a = BlockSparseDesc::new(ScalarKind::F64, vec![1, 1], vec![2, 2],
    ///     vec![0, 0], vec![0], None)?;
    /// let b = BlockSparseDesc::new(ScalarKind::F64, vec![1, 1], vec![2, 2],
    ///     vec![0, 0], vec![0], None)?;
    /// let d = BlockSparseDesc::new(ScalarKind::F64, vec![1, 1], vec![2, 2],
    ///     vec![0, 0], vec![0], None)?;
    /// let plan = BlockSparsePlan::<f64>::prepare(&a, &[0, 1], &b, &[1, 2], &d, &[0, 2])?;
    /// let mut scratch = vec![0.0; plan.scratch_len()];
    /// let mut exec = Exec::serial();
    /// let mut run = plan.bind(exec.reborrow(), BlockSparseStorage::Caller(&mut scratch))?;
    /// let mut cd = vec![0.0; 4];
    /// run.execute(1.0, &[1., 2., 3., 4.], &[1., 0., 0., 1.], 0.0, &mut cd)?;
    /// assert_eq!(cd, [1.0, 2.0, 3.0, 4.0]);
    /// # Ok::<(), cpueinsum::Error>(())
    /// ```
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
        let destinations: HashMap<_, _> = (0..d.num_blocks())
            .map(|i| (d.block_coords(i), i))
            .collect();
        let mut pairs = vec![Vec::new(); d.num_blocks()];
        if d.num_blocks() != 0 {
            join.visit(a, b, |ai, bi, coords| {
                if let Some(&di) = destinations.get(coords) {
                    pairs[di].push((ai, bi));
                }
            });
        }
        let (layout, structure) = Self::build_layout(a, modes_a, b, modes_b, d, modes_d, &pairs)?;
        Ok(Self {
            pairs,
            desc_a: a.clone(),
            desc_b: b.clone(),
            desc_d: d.clone(),
            layout,
            structure,
            scalar: PhantomData,
        })
    }

    /// Input block index pairs in D descriptor order, each sorted by A index then B index.
    pub fn pairs_by_output(&self) -> &[Vec<(usize, usize)>] {
        &self.pairs
    }

    /// Structure report: pairs, waves, packed bytes, and jobs/work per wave.
    pub fn structure(&self) -> &BlockSparseStructure {
        &self.structure
    }

    /// Exact scratch element count needed by [`BlockSparseStorage::Caller`].
    pub fn scratch_len(&self) -> usize {
        self.structure.scratch_len
    }

    /// Bind per-run execution state to a storage choice and an [`Exec`] bundle.
    ///
    /// # Errors
    /// Returns an error for a missing Team/workspace, unsupported placement,
    /// failed placed allocation, or caller scratch shorter than [`Self::scratch_len`].
    pub fn bind<'a, 's>(
        &self,
        exec: Exec<'a>,
        storage: BlockSparseStorage<'s, T>,
    ) -> crate::Result<BlockSparseRun<'_, 'a, 's, T>> {
        match storage {
            BlockSparseStorage::Caller(slice) => {
                if slice.len() < self.scratch_len() {
                    return Err(crate::Error::BlockSparseContract(
                        BlockSparseContractError::ScratchLength {
                            needed: self.scratch_len(),
                            have: slice.len(),
                        },
                    ));
                }
                Ok(BlockSparseRun {
                    plan: self,
                    exec,
                    storage: RunStorage::Caller(slice),
                    last_routes: Vec::with_capacity(self.layout.wave_plan_count()),
                })
            }
            BlockSparseStorage::TeamLocal { max_mapped_bytes } => {
                let policy = *exec.batch_policy();
                let workspace = exec.workspace();
                let mut token = exec.into_token();
                let total_bytes = self
                    .scratch_len()
                    .checked_mul(core::mem::size_of::<T>())
                    .ok_or(crate::Error::BlockSparseContract(
                        BlockSparseContractError::Overflow {
                            what: "team-local scratch bytes",
                        },
                    ))?;
                let allocated = token
                    .team(|mut t| {
                        if !t.has_workspace() {
                            return Err(BlockSparseContractError::UnavailableTeam);
                        }
                        let places = t.places().to_vec();
                        let mut requests = Vec::new();
                        let mut first = true;
                        let mut i = 0usize;
                        while i < places.len() {
                            let node = places[i].node;
                            let start = i;
                            i += 1;
                            while i < places.len() && places[i].node == node {
                                i += 1;
                            }
                            let bytes = if first { total_bytes } else { 0 };
                            first = false;
                            requests.push(threadteam::PlacedRequest {
                                participants: i - start,
                                bytes,
                            });
                        }
                        if places.is_empty() && total_bytes > 0 {
                            return Err(BlockSparseContractError::UnavailableTeam);
                        }
                        t.allocate_placed(&requests, max_mapped_bytes)
                            .map_err(BlockSparseContractError::from)
                    })
                    .map_err(|_| {
                        crate::Error::BlockSparseContract(BlockSparseContractError::UnavailableTeam)
                    })??;
                let placed = if total_bytes == 0 {
                    None
                } else {
                    allocated.into_iter().find(|p| p.mapped_bytes() > 0)
                };
                if total_bytes > 0 && placed.is_none() {
                    return Err(crate::Error::BlockSparseContract(
                        BlockSparseContractError::ScratchLength {
                            needed: total_bytes,
                            have: 0,
                        },
                    ));
                }
                let exec = Exec::from_token(token, workspace, policy);
                Ok(BlockSparseRun {
                    plan: self,
                    exec,
                    storage: RunStorage::Team {
                        placed,
                        marker: PhantomData,
                    },
                    last_routes: Vec::with_capacity(self.layout.wave_plan_count()),
                })
            }
        }
    }
}

/// Per-run state of a prepared block-sparse plan: execution bundle plus scratch.
#[derive(Debug)]
pub struct BlockSparseRun<'p, 'a, 's, T: Scalar> {
    plan: &'p BlockSparsePlan<T>,
    exec: Exec<'a>,
    storage: RunStorage<'s, T>,
    last_routes: Vec<GroupedRoute>,
}

#[derive(Debug)]
enum RunStorage<'s, T> {
    Caller(&'s mut [T]),
    Team {
        placed: Option<threadteam::PlacedBytes>,
        marker: PhantomData<&'s mut [T]>,
    },
}

impl<T: Scalar> BlockSparseRun<'_, '_, '_, T> {
    /// Grouped scheduler routes taken by each wave group in the most recent
    /// [`execute`](Self::execute) call (empty before the first call or when
    /// `alpha == 0`).
    pub fn last_routes(&self) -> &[GroupedRoute] {
        &self.last_routes
    }

    /// Execute `D <- alpha * sum(A * B) + beta * C` in place on the supplied D pattern.
    ///
    /// # Errors
    /// Returns an error for short operand buffers, a failed local child, or
    /// storage that cannot be typed as the plan's scalar.
    pub fn execute(
        &mut self,
        alpha: T,
        a: &[T],
        b: &[T],
        beta: T,
        cd: &mut [T],
    ) -> crate::Result<()> {
        let Self {
            plan,
            exec,
            storage,
            last_routes,
        } = self;
        match storage {
            RunStorage::Caller(slice) => {
                plan.run_layout(exec, slice, last_routes, alpha, a, b, beta, cd)
            }
            RunStorage::Team { placed, .. } => {
                let bytes = placed.as_mut().map(threadteam::PlacedBytes::as_bytes_mut);
                let slice: &mut [T] = match bytes {
                    Some(bytes) if !bytes.is_empty() => bytemuck::try_cast_slice_mut(bytes)
                        .map_err(|_| {
                            crate::Error::BlockSparseContract(
                                BlockSparseContractError::ScratchLength {
                                    needed: plan.scratch_len(),
                                    have: 0,
                                },
                            )
                        })?,
                    _ => &mut [],
                };
                plan.run_layout(exec, slice, last_routes, alpha, a, b, beta, cd)
            }
        }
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
