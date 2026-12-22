//! Layout, lowering and replay of block-sparse binary contractions.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use tcontract::api::Op;
use tcontract::{Plan, PlanConfig};

use crate::grouped::{GroupedGemmJob, GroupedPlan, GroupedRoute};
use crate::{Error, Exec, Scalar};

use super::{BlockSparseContractError, BlockSparseDesc, BlockSparsePlan};

/// How one destination block's contribution pairs were lowered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockSparseLowering {
    /// No (A, B) pair reaches this destination block; it gets `beta * C`.
    Unreachable,
    /// Contributions were traversed in ordered waves, one pair per wave.
    Waves {
        /// Number of matched input pairs for this destination.
        pairs: usize,
    },
    /// Equal K tiles were merged into a single larger GEMM.
    Merged {
        /// Number of merged input tiles.
        tiles: usize,
        /// Total contracted extent of the merged GEMM.
        contracted: usize,
    },
}

/// Structure report of a prepared block-sparse plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSparseStructure {
    /// Total matched (A block, B block) pairs over the supplied D pattern.
    pub pairs: usize,
    /// Number of execution waves.
    pub waves: usize,
    /// Scratch bytes needed, including packed inputs, staged D and merged operands.
    pub packed_bytes: usize,
    /// Number of GEMM jobs in each wave.
    pub jobs_per_wave: Vec<usize>,
    /// Estimated `M * K * N` work in each wave.
    pub work_per_wave: Vec<u128>,
    /// Lowering chosen for each D block, in descriptor order.
    pub lowerings: Vec<BlockSparseLowering>,
    /// Scratch length in elements, as a function of the plan's scalar type.
    pub scratch_len: usize,
}

/// Storage supplied to [`BlockSparsePlan::bind`].
pub enum BlockSparseStorage<'s, T> {
    /// Caller-owned initialized scratch of at least `plan.scratch_len()` elements.
    Caller(&'s mut [T]),
    /// Team-placed storage first-written by the bound persistent Team.
    TeamLocal {
        /// Maximum rounded mapping bytes this allocation may charge.
        max_mapped_bytes: usize,
    },
}

impl<T> std::fmt::Debug for BlockSparseStorage<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Caller(slice) => f.debug_tuple("Caller").field(&slice.len()).finish(),
            Self::TeamLocal { max_mapped_bytes } => f
                .debug_struct("TeamLocal")
                .field("max_mapped_bytes", max_mapped_bytes)
                .finish(),
        }
    }
}

/// Maximum number of non-unit (`extent >= 2`) modes a non-empty block can have:
/// `2^BITS` overflows `usize`, so at most `BITS - 1` modes have `extent >= 2`.
/// Squeezing out unit modes lets [`BlockWalk::for_each`] run iteratively on a
/// fixed-size stack odometer for arbitrary tensor rank (including high-rank
/// all-extent-1 blocks) with zero recursion and zero replay allocation.
const MAX_NON_UNIT_DIMS: usize = usize::BITS as usize;

/// One mode of a [`BlockWalk`].
#[derive(Clone, Copy, Debug)]
struct WalkDim {
    extent: usize,
    /// Element stride in the operand buffer.
    src: usize,
    /// Element stride in the compact copy in canonical axis order.
    dst: usize,
}

/// Element traversal of one block, built at prepare time so that replay does
/// not allocate.
#[derive(Debug)]
pub(super) struct BlockWalk {
    base: usize,
    empty: bool,
    /// Only modes with `extent > 1`; unit modes have fixed coordinate 0.
    dims: Vec<WalkDim>,
}

impl BlockWalk {
    fn new(
        desc: &BlockSparseDesc,
        block: usize,
        req_axes: &[usize],
    ) -> Result<Self, BlockSparseContractError> {
        let base = desc.block_offset(block);
        if desc.block_is_empty(block) {
            // Visits nothing; strides of an empty block are never formed.
            return Ok(Self {
                base,
                empty: true,
                dims: Vec::new(),
            });
        }
        let src = block_strides_original(desc, block);
        let dst = canonical_strides(desc, block, req_axes)?;
        let dims: Vec<WalkDim> = desc
            .block_extents(block)
            .zip(src.into_iter().zip(dst))
            .filter_map(|(extent, (src, dst))| (extent > 1).then_some(WalkDim { extent, src, dst }))
            .collect();
        if dims.len() > MAX_NON_UNIT_DIMS {
            return Err(BlockSparseContractError::Overflow {
                what: "canonical block element count",
            });
        }
        Ok(Self {
            base,
            empty: false,
            dims,
        })
    }

    /// Call `f(buffer index, compact index)` once per element of the block.
    fn for_each(&self, mut f: impl FnMut(usize, usize)) {
        if self.empty {
            return;
        }
        let n = self.dims.len();
        if n == 0 {
            f(self.base, 0);
            return;
        }
        // Iterative mixed-radix odometer on the stack; mode 0 is innermost.
        let mut coords = [0usize; MAX_NON_UNIT_DIMS];
        let mut src = self.base;
        let mut dst = 0usize;
        loop {
            f(src, dst);
            let mut mode = 0usize;
            loop {
                let dim = self.dims[mode];
                coords[mode] += 1;
                if coords[mode] < dim.extent {
                    src += dim.src;
                    dst += dim.dst;
                    break;
                }
                coords[mode] = 0;
                src -= (dim.extent - 1) * dim.src;
                dst -= (dim.extent - 1) * dim.dst;
                mode += 1;
                if mode == n {
                    return;
                }
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct PackBlock {
    pub(super) walk: BlockWalk,
    pub(super) dst: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StagedBlock {
    pub(super) block: usize,
    pub(super) dst: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MergedTile {
    pub(super) a_block: usize,
    pub(super) b_block: usize,
    pub(super) a_offset: usize,
    pub(super) b_offset: usize,
    pub(super) a_direct: bool,
    pub(super) b_direct: bool,
    pub(super) k_start: usize,
    pub(super) k: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MergedPlan {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) total_k: usize,
    pub(super) a_off: usize,
    pub(super) b_off: usize,
    pub(super) tiles: Vec<MergedTile>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum InputSource {
    Direct,
    Packed,
    Merged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum OutSource {
    Direct,
    Staged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct SourceKey {
    pub(super) lhs: InputSource,
    pub(super) rhs: InputSource,
    pub(super) out: OutSource,
}

#[derive(Debug)]
pub(super) struct WavePlan<T: Scalar> {
    pub(super) key: SourceKey,
    pub(super) plan: GroupedPlan<T>,
}

// Scratch regions, in order: packed A, packed B, staged D, merged A, merged B.
pub(super) const REGION_COUNT: usize = 5;
pub(super) const PACKED_A: usize = 0;
pub(super) const PACKED_B: usize = 1;
pub(super) const STAGED_D: usize = 2;
pub(super) const MERGED_A: usize = 3;
pub(super) const MERGED_B: usize = 4;

#[derive(Debug)]
pub(super) struct LayoutPlan<T: Scalar> {
    pub(super) region_len: [usize; REGION_COUNT],
    pub(super) scratch_len: usize,
    pub(super) pack_a: Vec<PackBlock>,
    pub(super) pack_b: Vec<PackBlock>,
    pub(super) staged_d: Vec<StagedBlock>,
    /// One walk per D block, in descriptor order.
    pub(super) walk_d: Vec<BlockWalk>,
    pub(super) unreachable_d: Vec<usize>,
    pub(super) merged: Vec<MergedPlan>,
    pub(super) waves: Vec<Vec<WavePlan<T>>>,
}

impl<T: Scalar> LayoutPlan<T> {
    pub(super) fn wave_plan_count(&self) -> usize {
        self.waves.iter().map(Vec::len).sum()
    }
}

struct Axes {
    req_a: Vec<usize>,
    req_b: Vec<usize>,
    req_d: Vec<usize>,
    m_count: usize,
    n_count: usize,
    k_count: usize,
}

fn axis_map(
    modes: &[i32],
    operand: &'static str,
) -> Result<HashMap<i32, usize>, BlockSparseContractError> {
    let mut map = HashMap::new();
    for (i, &mode) in modes.iter().enumerate() {
        if map.insert(mode, i).is_some() {
            return Err(BlockSparseContractError::Duplicate { operand, mode });
        }
    }
    Ok(map)
}

fn classify_axes(
    modes_a: &[i32],
    modes_b: &[i32],
    modes_d: &[i32],
) -> Result<Axes, BlockSparseContractError> {
    let a_axes = axis_map(modes_a, "A")?;
    let b_axes = axis_map(modes_b, "B")?;
    let d_axes = axis_map(modes_d, "D")?;
    // K labels: shared by A and B, not in D, in A axis order.
    let mut k_labels = Vec::new();
    for &mode in modes_a {
        if b_axes.contains_key(&mode) && !d_axes.contains_key(&mode) {
            k_labels.push(mode);
        }
    }
    // M/N/batch labels in modes_d order.
    let mut m_labels = Vec::new();
    let mut n_labels = Vec::new();
    let mut batch_labels = Vec::new();
    for &mode in modes_d {
        let in_a = a_axes.contains_key(&mode);
        let in_b = b_axes.contains_key(&mode);
        match (in_a, in_b) {
            (true, false) => m_labels.push(mode),
            (false, true) => n_labels.push(mode),
            (true, true) => batch_labels.push(mode),
            (false, false) => return Err(BlockSparseContractError::Mode(mode)),
        }
    }
    let mut req_a = Vec::with_capacity(modes_a.len());
    for &mode in &m_labels {
        req_a.push(a_axes[&mode]);
    }
    for &mode in &k_labels {
        req_a.push(a_axes[&mode]);
    }
    for &mode in &batch_labels {
        req_a.push(a_axes[&mode]);
    }
    let mut req_b = Vec::with_capacity(modes_b.len());
    for &mode in &k_labels {
        req_b.push(b_axes[&mode]);
    }
    for &mode in &n_labels {
        req_b.push(b_axes[&mode]);
    }
    for &mode in &batch_labels {
        req_b.push(b_axes[&mode]);
    }
    let mut req_d = Vec::with_capacity(modes_d.len());
    for &mode in m_labels.iter().chain(&n_labels).chain(&batch_labels) {
        req_d.push(d_axes[&mode]);
    }
    Ok(Axes {
        req_a,
        req_b,
        req_d,
        m_count: m_labels.len(),
        n_count: n_labels.len(),
        k_count: k_labels.len(),
    })
}

fn block_strides_original(desc: &BlockSparseDesc, block: usize) -> Vec<usize> {
    if let Some(strides) = desc.block_strides(block) {
        return strides.to_vec();
    }
    let n = desc.num_modes();
    let mut out = Vec::with_capacity(n);
    let mut stride = 1usize;
    for mode in 0..n {
        out.push(stride);
        stride = stride.saturating_mul(desc.block_extent(block, mode));
    }
    out
}

fn canonical_strides(
    desc: &BlockSparseDesc,
    block: usize,
    req_axes: &[usize],
) -> Result<Vec<usize>, BlockSparseContractError> {
    let n = desc.num_modes();
    let mut out = vec![0usize; n];
    let mut stride = 1usize;
    for &axis in req_axes {
        out[axis] = stride;
        stride = stride.checked_mul(desc.block_extent(block, axis)).ok_or(
            BlockSparseContractError::Overflow {
                what: "canonical block element count",
            },
        )?;
    }
    Ok(out)
}

fn block_is_direct(
    desc: &BlockSparseDesc,
    block: usize,
    req_axes: &[usize],
) -> Result<bool, BlockSparseContractError> {
    if desc.block_is_empty(block) {
        return Ok(true);
    }
    let canon = canonical_strides(desc, block, req_axes)?;
    let orig = block_strides_original(desc, block);
    for axis in 0..desc.num_modes() {
        if desc.block_extent(block, axis) > 1 && orig[axis] != canon[axis] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn canonical_len(
    desc: &BlockSparseDesc,
    block: usize,
    req_axes: &[usize],
) -> Result<usize, BlockSparseContractError> {
    let mut len = 1usize;
    for &axis in req_axes {
        len = len.checked_mul(desc.block_extent(block, axis)).ok_or(
            BlockSparseContractError::Overflow {
                what: "canonical block element count",
            },
        )?;
    }
    Ok(len)
}

fn product_axes(
    desc: &BlockSparseDesc,
    block: usize,
    axes: &[usize],
) -> Result<usize, BlockSparseContractError> {
    let mut prod = 1usize;
    for &axis in axes {
        prod = prod.checked_mul(desc.block_extent(block, axis)).ok_or(
            BlockSparseContractError::Overflow {
                what: "block extent product",
            },
        )?;
    }
    Ok(prod)
}

fn pack_block<T: Scalar>(walk: &BlockWalk, src: &[T], dst: &mut [T], dst_offset: usize) {
    walk.for_each(|src_i, dst_i| dst[dst_offset + dst_i] = src[src_i]);
}

fn scatter_block<T: Scalar>(walk: &BlockWalk, staged: &[T], src_offset: usize, cd: &mut [T]) {
    walk.for_each(|cd_i, staged_i| cd[cd_i] = staged[src_offset + staged_i]);
}

fn apply_beta_block<T: Scalar>(walk: &BlockWalk, beta: T, cd: &mut [T]) {
    let zero = beta == T::default();
    walk.for_each(|cd_i, _| {
        if zero {
            // Strong zero: do not read the previous value (which may be NaN).
            cd[cd_i] = T::default();
        } else {
            cd[cd_i] = cd[cd_i] * beta;
        }
    });
}

fn scratch_split<'a, T>(
    scratch: &'a mut [T],
    lens: &[usize; REGION_COUNT],
) -> [&'a mut [T]; REGION_COUNT] {
    let mut rest = scratch;
    let mut out: [&'a mut [T]; REGION_COUNT] =
        std::array::from_fn(|_| &mut [][..] as &'a mut [T]);
    for (i, &len) in lens.iter().enumerate() {
        let (head, tail) = rest.split_at_mut(len);
        out[i] = head;
        rest = tail;
    }
    out
}

impl<T: Scalar> BlockSparsePlan<T> {
    pub(super) fn build_layout(
        a: &BlockSparseDesc,
        modes_a: &[i32],
        b: &BlockSparseDesc,
        modes_b: &[i32],
        d: &BlockSparseDesc,
        modes_d: &[i32],
        pairs: &[Vec<(usize, usize)>],
    ) -> Result<(LayoutPlan<T>, BlockSparseStructure), BlockSparseContractError> {
        let info = classify_axes(modes_a, modes_b, modes_d)?;
        let Axes {
            req_a,
            req_b,
            req_d,
            m_count,
            n_count,
            k_count,
        } = info;
        let a_k_axes = &req_a[m_count..m_count + k_count];
        let d_m_axes = &req_d[..m_count];
        let d_n_axes = &req_d[m_count..m_count + n_count];
        let d_batch_axes = &req_d[m_count + n_count..];

        // Input block layouts: direct packed views or packed into scratch.
        let mut region_len = [0usize; REGION_COUNT];
        let mut pack_a = Vec::new();
        let mut a_direct = Vec::with_capacity(a.num_blocks());
        let mut a_offset = Vec::with_capacity(a.num_blocks());
        for block in 0..a.num_blocks() {
            if block_is_direct(a, block, &req_a)? {
                a_direct.push(true);
                a_offset.push(a.block_offset(block));
            } else {
                let len = canonical_len(a, block, &req_a)?;
                a_direct.push(false);
                a_offset.push(region_len[PACKED_A]);
                pack_a.push(PackBlock {
                    walk: BlockWalk::new(a, block, &req_a)?,
                    dst: region_len[PACKED_A],
                });
                region_len[PACKED_A] = region_len[PACKED_A].checked_add(len).ok_or(
                    BlockSparseContractError::Overflow {
                        what: "packed A scratch length",
                    },
                )?;
            }
        }
        let mut pack_b = Vec::new();
        let mut b_direct = Vec::with_capacity(b.num_blocks());
        let mut b_offset = Vec::with_capacity(b.num_blocks());
        for block in 0..b.num_blocks() {
            if block_is_direct(b, block, &req_b)? {
                b_direct.push(true);
                b_offset.push(b.block_offset(block));
            } else {
                let len = canonical_len(b, block, &req_b)?;
                b_direct.push(false);
                b_offset.push(region_len[PACKED_B]);
                pack_b.push(PackBlock {
                    walk: BlockWalk::new(b, block, &req_b)?,
                    dst: region_len[PACKED_B],
                });
                region_len[PACKED_B] = region_len[PACKED_B].checked_add(len).ok_or(
                    BlockSparseContractError::Overflow {
                        what: "packed B scratch length",
                    },
                )?;
            }
        }

        // Destination layout and per-block staging decision.
        let mut d_direct = Vec::with_capacity(d.num_blocks());
        let mut d_offset = Vec::with_capacity(d.num_blocks());
        let mut d_len = Vec::with_capacity(d.num_blocks());
        let mut staged_d = Vec::new();
        let mut walk_d = Vec::with_capacity(d.num_blocks());
        for block in 0..d.num_blocks() {
            let len = canonical_len(d, block, &req_d)?;
            d_len.push(len);
            walk_d.push(BlockWalk::new(d, block, &req_d)?);
            if block_is_direct(d, block, &req_d)? {
                d_direct.push(true);
                d_offset.push(d.block_offset(block));
            } else {
                d_direct.push(false);
                if pairs[block].is_empty() {
                    d_offset.push(0);
                } else {
                    d_offset.push(region_len[STAGED_D]);
                    staged_d.push(StagedBlock {
                        block,
                        dst: region_len[STAGED_D],
                    });
                    region_len[STAGED_D] = region_len[STAGED_D].checked_add(len).ok_or(
                        BlockSparseContractError::Overflow {
                            what: "staged D scratch length",
                        },
                    )?;
                }
            }
        }

        // Build waves, merged operands and the structure counters.
        let mut wave_jobs: BTreeMap<usize, BTreeMap<SourceKey, Vec<GroupedGemmJob>>> =
            BTreeMap::new();
        let mut merged = Vec::new();
        let mut unreachable_d = Vec::new();
        let mut lowerings = Vec::with_capacity(d.num_blocks());
        let mut max_wave = 0usize;
        let mut total_pairs = 0usize;

        for (di, d_pairs) in pairs.iter().enumerate() {
            total_pairs += d_pairs.len();
            if d_pairs.is_empty() {
                unreachable_d.push(di);
                lowerings.push(BlockSparseLowering::Unreachable);
                continue;
            }
            let m = product_axes(d, di, d_m_axes)?;
            let n = product_axes(d, di, d_n_axes)?;
            let batch = product_axes(d, di, d_batch_axes)?;
            let mut ks = Vec::with_capacity(d_pairs.len());
            for &(ai, _bi) in d_pairs {
                ks.push(product_axes(a, ai, a_k_axes)?);
            }
            let mergeable = d_pairs.len() > 1
                && batch == 1
                && m > 0
                && n > 0
                && ks.iter().all(|&k| k > 0 && k == ks[0]);
            let out_source = if d_direct[di] {
                OutSource::Direct
            } else {
                OutSource::Staged
            };
            if mergeable {
                let tile_k = ks[0];
                let total_k = tile_k.checked_mul(d_pairs.len()).ok_or(
                    BlockSparseContractError::Overflow {
                        what: "merged contracted extent",
                    },
                )?;
                let a_len = m
                    .checked_mul(total_k)
                    .ok_or(BlockSparseContractError::Overflow {
                        what: "merged A extent",
                    })?;
                let b_len = total_k
                    .checked_mul(n)
                    .ok_or(BlockSparseContractError::Overflow {
                        what: "merged B extent",
                    })?;
                let a_off = region_len[MERGED_A];
                let b_off = region_len[MERGED_B];
                region_len[MERGED_A] = region_len[MERGED_A].checked_add(a_len).ok_or(
                    BlockSparseContractError::Overflow {
                        what: "merged A scratch length",
                    },
                )?;
                region_len[MERGED_B] = region_len[MERGED_B].checked_add(b_len).ok_or(
                    BlockSparseContractError::Overflow {
                        what: "merged B scratch length",
                    },
                )?;
                let mut tiles = Vec::with_capacity(d_pairs.len());
                for (tile_index, &(ai, bi)) in d_pairs.iter().enumerate() {
                    let k_start = tile_index * tile_k;
                    tiles.push(MergedTile {
                        a_block: ai,
                        b_block: bi,
                        a_offset: a_offset[ai],
                        b_offset: b_offset[bi],
                        a_direct: a_direct[ai],
                        b_direct: b_direct[bi],
                        k_start,
                        k: tile_k,
                    });
                }
                merged.push(MergedPlan {
                    rows: m,
                    cols: n,
                    total_k,
                    a_off,
                    b_off,
                    tiles,
                });
                let job = GroupedGemmJob::new(a_off, b_off, d_offset[di], m, total_k, n);
                wave_jobs
                    .entry(0)
                    .or_default()
                    .entry(SourceKey {
                        lhs: InputSource::Merged,
                        rhs: InputSource::Merged,
                        out: out_source,
                    })
                    .or_default()
                    .push(job);
                max_wave = max_wave.max(1);
                lowerings.push(BlockSparseLowering::Merged {
                    tiles: d_pairs.len(),
                    contracted: total_k,
                });
            } else {
                for (w, &(ai, bi)) in d_pairs.iter().enumerate() {
                    let k = ks[w];
                    let lhs_source = if a_direct[ai] {
                        InputSource::Direct
                    } else {
                        InputSource::Packed
                    };
                    let rhs_source = if b_direct[bi] {
                        InputSource::Direct
                    } else {
                        InputSource::Packed
                    };
                    let key = SourceKey {
                        lhs: lhs_source,
                        rhs: rhs_source,
                        out: out_source,
                    };
                    for batch_index in 0..batch {
                        let a_slice =
                            m.checked_mul(k).ok_or(BlockSparseContractError::Overflow {
                                what: "A slice extent",
                            })?;
                        let b_slice =
                            k.checked_mul(n).ok_or(BlockSparseContractError::Overflow {
                                what: "B slice extent",
                            })?;
                        let d_slice =
                            m.checked_mul(n).ok_or(BlockSparseContractError::Overflow {
                                what: "D slice extent",
                            })?;
                        let a_off = a_offset[ai]
                            .checked_add(batch_index.checked_mul(a_slice).ok_or(
                                BlockSparseContractError::Overflow {
                                    what: "A batch offset",
                                },
                            )?)
                            .ok_or(BlockSparseContractError::Overflow {
                                what: "A batch offset",
                            })?;
                        let b_off = b_offset[bi]
                            .checked_add(batch_index.checked_mul(b_slice).ok_or(
                                BlockSparseContractError::Overflow {
                                    what: "B batch offset",
                                },
                            )?)
                            .ok_or(BlockSparseContractError::Overflow {
                                what: "B batch offset",
                            })?;
                        let out_off = d_offset[di]
                            .checked_add(batch_index.checked_mul(d_slice).ok_or(
                                BlockSparseContractError::Overflow {
                                    what: "D batch offset",
                                },
                            )?)
                            .ok_or(BlockSparseContractError::Overflow {
                                what: "D batch offset",
                            })?;
                        let job = GroupedGemmJob::new(a_off, b_off, out_off, m, k, n);
                        wave_jobs
                            .entry(w)
                            .or_default()
                            .entry(key)
                            .or_default()
                            .push(job);
                    }
                }
                max_wave = max_wave.max(d_pairs.len());
                lowerings.push(BlockSparseLowering::Waves {
                    pairs: d_pairs.len(),
                });
            }
        }

        let scratch_len = region_len.iter().try_fold(0usize, |acc, &len| {
            acc.checked_add(len)
                .ok_or(BlockSparseContractError::Overflow {
                    what: "total scratch length",
                })
        })?;
        let packed_bytes = scratch_len.checked_mul(core::mem::size_of::<T>()).ok_or(
            BlockSparseContractError::Overflow {
                what: "packed byte count",
            },
        )?;

        // Build one reusable grouped plan per (wave, source combination).
        let config = PlanConfig::default();
        let mut cache: HashMap<crate::ChildKey, Arc<Plan<T>>> = HashMap::new();
        let mut waves = Vec::with_capacity(max_wave);
        let mut jobs_per_wave = Vec::with_capacity(max_wave);
        let mut work_per_wave = Vec::with_capacity(max_wave);
        for w in 0..max_wave {
            let mut plans = Vec::new();
            let mut jobs_count = 0usize;
            let mut work = 0u128;
            if let Some(by_key) = wave_jobs.remove(&w) {
                for (key, jobs) in by_key {
                    jobs_count += jobs.len();
                    for job in &jobs {
                        let job_work = (job.rows as u128)
                            .saturating_mul(job.contracted as u128)
                            .saturating_mul(job.cols as u128);
                        work = work.saturating_add(job_work);
                    }
                    let prepared = GroupedPlan::<T>::prepare_jobs(&jobs).map_err(|e| {
                        BlockSparseContractError::Build {
                            message: e.to_string(),
                        }
                    })?;
                    let plan = GroupedPlan::<T>::from_prepared_with(
                        prepared,
                        [Op::Identity; 3],
                        &config,
                        |child_key| {
                            if let Some(existing) = cache.get(child_key) {
                                return Ok(Arc::clone(existing));
                            }
                            let built = Arc::new(child_key.build::<T>()?);
                            cache.insert(child_key.clone(), Arc::clone(&built));
                            Ok(built)
                        },
                    )
                    .map_err(|e| BlockSparseContractError::Build {
                        message: e.to_string(),
                    })?;
                    plans.push(WavePlan { key, plan });
                }
            }
            jobs_per_wave.push(jobs_count);
            work_per_wave.push(work);
            waves.push(plans);
        }

        let structure = BlockSparseStructure {
            pairs: total_pairs,
            waves: max_wave,
            packed_bytes,
            jobs_per_wave,
            work_per_wave,
            lowerings,
            scratch_len,
        };
        let layout = LayoutPlan {
            region_len,
            scratch_len,
            pack_a,
            pack_b,
            staged_d,
            walk_d,
            unreachable_d,
            merged,
            waves,
        };
        Ok((layout, structure))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layout(
        &self,
        exec: &mut Exec<'_>,
        scratch: &mut [T],
        routes: &mut Vec<GroupedRoute>,
        alpha: T,
        a: &[T],
        b: &[T],
        beta: T,
        cd: &mut [T],
    ) -> Result<(), Error> {
        let contract = |e: BlockSparseContractError| Error::BlockSparseContract(e);
        if a.len() < self.desc_a.required_len() {
            return Err(contract(BlockSparseContractError::Length {
                operand: "A",
                needed: self.desc_a.required_len(),
                have: a.len(),
            }));
        }
        if b.len() < self.desc_b.required_len() {
            return Err(contract(BlockSparseContractError::Length {
                operand: "B",
                needed: self.desc_b.required_len(),
                have: b.len(),
            }));
        }
        if cd.len() < self.desc_d.required_len() {
            return Err(contract(BlockSparseContractError::Length {
                operand: "C/D",
                needed: self.desc_d.required_len(),
                have: cd.len(),
            }));
        }
        if scratch.len() < self.layout.scratch_len {
            return Err(contract(BlockSparseContractError::ScratchLength {
                needed: self.layout.scratch_len,
                have: scratch.len(),
            }));
        }

        routes.clear();

        // Zero alpha or no products: apply only the beta rule, reading no input.
        if alpha == T::default() {
            for walk in &self.layout.walk_d {
                apply_beta_block(walk, beta, cd);
            }
            return Ok(());
        }

        let scratch = &mut scratch[..self.layout.scratch_len];
        let [packed_a, packed_b, staged_d, merged_a, merged_b] =
            scratch_split(scratch, &self.layout.region_len);

        for pack in &self.layout.pack_a {
            pack_block(&pack.walk, a, packed_a, pack.dst);
        }
        for pack in &self.layout.pack_b {
            pack_block(&pack.walk, b, packed_b, pack.dst);
        }

        if beta != T::default() {
            for staged in &self.layout.staged_d {
                // Gathering is packing from C/D into the staged copy.
                pack_block(&self.layout.walk_d[staged.block], cd, staged_d, staged.dst);
            }
        }

        // Pack merged operands from already packed/direct input blocks.
        for mp in &self.layout.merged {
            for tile in &mp.tiles {
                let (a_src, a_off) = if tile.a_direct {
                    (a, tile.a_offset)
                } else {
                    (&*packed_a, tile.a_offset)
                };
                let a_len = mp.rows * tile.k;
                let a_dst = mp.a_off + mp.rows * tile.k_start;
                merged_a[a_dst..a_dst + a_len].copy_from_slice(&a_src[a_off..a_off + a_len]);

                let (b_src, b_off) = if tile.b_direct {
                    (b, tile.b_offset)
                } else {
                    (&*packed_b, tile.b_offset)
                };
                for col in 0..mp.cols {
                    for k in 0..tile.k {
                        merged_b[mp.b_off + (tile.k_start + k) + mp.total_k * col] =
                            b_src[b_off + k + tile.k * col];
                    }
                }
            }
        }

        // Apply beta to destination blocks no pair reaches.
        for &di in &self.layout.unreachable_d {
            apply_beta_block(&self.layout.walk_d[di], beta, cd);
        }

        for (w, wave) in self.layout.waves.iter().enumerate() {
            let beta_wave = if w == 0 { beta } else { T::ONE };
            for wp in wave {
                let lhs: &[T] = match wp.key.lhs {
                    InputSource::Direct => a,
                    InputSource::Packed => packed_a,
                    InputSource::Merged => merged_a,
                };
                let rhs: &[T] = match wp.key.rhs {
                    InputSource::Direct => b,
                    InputSource::Packed => packed_b,
                    InputSource::Merged => merged_b,
                };
                let out: &mut [T] = match wp.key.out {
                    OutSource::Direct => &mut *cd,
                    OutSource::Staged => &mut *staged_d,
                };
                let route = wp
                    .plan
                    .execute_into_accum(exec, alpha, lhs, rhs, beta_wave, out)?;
                routes.push(route);
            }
        }

        for staged in &self.layout.staged_d {
            scatter_block(&self.layout.walk_d[staged.block], staged_d, staged.dst, cd);
        }
        Ok(())
    }
}
