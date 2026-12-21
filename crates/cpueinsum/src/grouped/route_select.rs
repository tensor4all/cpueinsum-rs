//! Data-driven `Auto` kernel-route selection for [`GroupedPlan`] (cpueinsum-rs#80).
//!
//! Each fitted row is plain data keyed by [`t4a_cost::CpuClass`] and
//! [`tcontract::api::DType`], fitted offline from the `cpueinsum-benchmark#18`
//! corpus timings using `benchmarks/issue80/fit_routes.py` and carrying its
//! provenance (corpus digest, campaign commit, host description, nominal
//! `cpu_mhz`, and logical CPU count `nproc`). Each route's
//! predicted time is evaluated through [`t4a_cost::ItemFit::item_time`] and
//! [`t4a_cost::ItemTime::at`] at the prepare-time width, so the predictor is
//! data, not hand-tuned code.
//!
//! With no fitted row for the host class and dtype, `Auto` keeps the historical
//! per-job behaviour (or batched strided runs when opted in via
//! [`GroupedOptions::with_strided_runs`]).

use t4a_cost::{CpuClass, ItemFit};
use tcontract::api::DType;

use super::{GroupedExecution, GroupedSummary};

/// Provenance recorded alongside every offline-fitted route row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FitProvenance {
    /// SHA-256 digest (or pinned identifier) of the corpus capture set.
    #[allow(dead_code)]
    pub corpus_digest: &'static str,
    /// Git commit SHA of the benchmark campaign that produced the timings.
    #[allow(dead_code)]
    pub campaign_commit: &'static str,
    /// Human-readable description of the host class.
    #[allow(dead_code)]
    pub host: &'static str,
    /// Nominal CPU clock in MHz on the measurement host (boost off).
    #[allow(dead_code)]
    pub cpu_mhz: u32,
    /// Logical CPU count on the measurement host.
    #[allow(dead_code)]
    pub nproc: usize,
}

/// Static host-class key matched against [`t4a_cost::CpuClass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostClassKey {
    pub vendor: &'static str,
    pub family: u32,
    pub model: u32,
    pub cpus: usize,
}

impl HostClassKey {
    pub(crate) fn matches(&self, class: &CpuClass) -> bool {
        class.vendor == self.vendor
            && class.family == self.family
            && class.model == self.model
            && class.cpus == self.cpus
    }
}

/// Offline-fitted cost parameters for one grouped-GEMM kernel route.
///
/// The parallel scaling terms live in [`t4a_cost::ItemFit`]; the route-specific
/// features are `task_ns` (per-round task overhead), `per_geometry_ns` (child
/// dispatch/setup per distinct geometry) and `tile_muladds` (non-zero for
/// tile-parallel fused execution, zero for job-parallel routes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RouteFit {
    /// Generic `t4a-cost` item-time fit (`F, R, O, C, Q0, Q1, gain_margin`).
    pub fit: ItemFit,
    /// Nanoseconds each round of tasks adds besides its work share.
    pub task_ns: f64,
    /// Fixed nanoseconds added per distinct `(m, k, n, ld)` geometry.
    pub per_geometry_ns: f64,
    /// Reference multiply-adds per fused tile (0.0 for job-level routes).
    pub tile_muladds: f64,
}

impl RouteFit {
    /// Predicted call time in nanoseconds for `summary` at `width` threads.
    pub(crate) fn predict_ns(
        &self,
        summary: &GroupedSummary,
        total_work: u128,
        width: usize,
        is_complex: bool,
    ) -> f64 {
        let factor = if is_complex { 4.0 } else { 1.0 };
        let muladds = total_work as f64 * factor;
        let width = width.max(1);
        let (tasks, largest_share) = if self.tile_muladds > 0.0 && muladds > 0.0 {
            // Fused execution parallelises across jobs and tiles: each positive-
            // work job contributes ceil(job_muladds / tile_muladds) tiles, and
            // no single tile exceeds `tile_muladds` (or the largest job).
            let mut tile_tasks = 0usize;
            for &jw in &summary.job_work {
                if jw > 0 {
                    let tiles = ((jw as f64 * factor) / self.tile_muladds).ceil().max(1.0) as usize;
                    tile_tasks = tile_tasks.saturating_add(tiles);
                }
            }
            let tasks = tile_tasks.max(1);
            let max_job_muladds = summary.job_work.last().copied().unwrap_or(0) as f64 * factor;
            let largest_tile = max_job_muladds.min(self.tile_muladds);
            let share = (largest_tile / muladds).clamp(1.0 / tasks as f64, 1.0);
            (tasks, share)
        } else {
            let tasks = summary.job_count.max(1);
            let share = if summary.largest_job_work_share > 0.0 {
                summary
                    .largest_job_work_share
                    .clamp(1.0 / tasks as f64, 1.0)
            } else {
                1.0
            };
            (tasks, share)
        };
        let time = self
            .fit
            .item_time(muladds, tasks, largest_share, self.task_ns, 0);
        time.at(width) + self.per_geometry_ns * summary.distinct_geometries as f64
    }
}

/// One offline-fitted route-selection table entry for a `(CpuClass, DType)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RouteTableRow {
    pub class: HostClassKey,
    pub dtype: DType,
    #[allow(dead_code)]
    pub provenance: FitProvenance,
    /// Width assumed when the caller does not specify
    /// [`super::GroupedOptions::with_expected_width`].
    pub default_width: usize,
    /// Fitted cost model for the per-job route (baseline).
    pub per_job: RouteFit,
    /// Fitted cost model for the fused route.
    pub fused: RouteFit,
    /// Optional fitted cost model for the batched strided-runs route.
    pub strided_runs: Option<RouteFit>,
}

/// Which candidate kernel routes a given plan is eligible to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteEligibility {
    pub fused: bool,
    pub strided_runs: bool,
}

/// Checked-in offline-fitted route rows, one per `(CpuClass, DType)` with
/// accepted corpus timings.
///
/// Currently empty: `minisforum` (`GenuineIntel`, family 6, model 183, 24
/// logical CPUs, shared worker host, `powersave`, `no_turbo=1`, nominal 2200
/// MHz, widths 1/4/8/24) has been measured and fitted for `DType::F64` and
/// `DType::C64` (see `docs/worklogs/grouped-auto-route.md` for the generated
/// `RouteTableRow` entries and >10% regret tables). Those rows are recorded in
/// the worklog only and do not yet meet the A/A-gated, exclusive-host,
/// `performance`-governor bar in `docs/worklogs/grouped-auto-route.md`, while
/// exclusive `evo2` timings remain pending. Activating any non-empty row in
/// `FITTED_ROWS` also currently requires code changes beyond this table:
///
/// 1. On Linux, the first `host_row` call triggers `CpuClass::detect()`
///    (`std::fs::read_to_string("/proc/cpuinfo")`, 13 allocations), breaking
///    the first-call / empty-group allocation gates in
///    `crates/cpueinsum/tests/grouped_prepare_alloc.rs` and
///    `crates/cpueinsum-blas/tests/alloc_free.rs`.
/// 2. When a row matches the host, `select_with_row` ignores
///    `legacy_strided_runs`, breaking 13 existing tests/doctests that call
///    `GroupedOptions::default().with_strided_runs(true)` and expect batched
///    strided runs to be planned (12 asserting `strided_runs()` counts or
///    entries, one of which also asserts `selected_execution() ==
///    GroupedExecution::StridedRuns`, and 1 asserting the batched-run child
///    and item layout).
/// 3. High-width (>10%) regret outliers (up to 4620.8% on `f64` at width 24)
///    stem from `RouteFit::predict_ns` not modelling `per_job` intra-job lane
///    parallelism and full-width fused barrier variance on a shared host.
///
/// See `docs/worklogs/grouped-auto-route.md` for details and follow-up items.
pub(crate) const FITTED_ROWS: &[RouteTableRow] = &[];

/// Look up the fitted row for `class` and `dtype` in `table`.
pub(crate) fn row_in<'a>(
    table: &'a [RouteTableRow],
    class: &CpuClass,
    dtype: DType,
) -> Option<&'a RouteTableRow> {
    table
        .iter()
        .find(|row| row.dtype == dtype && row.class.matches(class))
}

/// The fitted row for this host's [`CpuClass`] and `dtype`, if one is shipped.
pub(crate) fn host_row(dtype: DType) -> Option<&'static RouteTableRow> {
    // Avoid reading `/proc/cpuinfo` when no row is shipped (keeps preparation
    // allocation-free on hosts without fitted rows).
    if FITTED_ROWS.is_empty() {
        return None;
    }
    CpuClass::detect().and_then(|class| row_in(FITTED_ROWS, class, dtype))
}

/// Choose a concrete kernel route (`PerJob`, `StridedRuns`, or `Fused`) once
/// at prepare time from `row` and `summary`.
///
/// When `row` is `None`, keeps the historical per-job behaviour (using
/// `StridedRuns` only when `legacy_strided_runs` was explicitly opted in and
/// at least one batched strided run exists).
///
/// When `row` is `Some`, predicts each eligible route's time at
/// `expected_width.unwrap_or(row.default_width).max(1)` and picks the fastest
/// route. A non-baseline route must beat `PerJob` by more than its
/// [`ItemFit::gain_margin`] (`predicted * (1 + gain_margin) < per_job_ns`),
/// matching `t4a-cost`'s margin contract.
pub(crate) fn select_with_row(
    row: Option<&RouteTableRow>,
    summary: &GroupedSummary,
    total_work: u128,
    is_complex: bool,
    expected_width: Option<usize>,
    eligible: RouteEligibility,
    legacy_strided_runs: bool,
) -> GroupedExecution {
    let Some(row) = row else {
        return if legacy_strided_runs && eligible.strided_runs {
            GroupedExecution::StridedRuns
        } else {
            GroupedExecution::PerJob
        };
    };
    let width = expected_width.unwrap_or(row.default_width).max(1);
    let per_job_ns = row
        .per_job
        .predict_ns(summary, total_work, width, is_complex);
    let mut best_route = GroupedExecution::PerJob;
    let mut best_ns = per_job_ns;

    if eligible.fused {
        let fused_ns = row.fused.predict_ns(summary, total_work, width, is_complex);
        let margin = row.fused.fit.gain_margin.max(0.0);
        if fused_ns * (1.0 + margin) < per_job_ns && fused_ns < best_ns {
            best_ns = fused_ns;
            best_route = GroupedExecution::Fused;
        }
    }
    if eligible.strided_runs {
        if let Some(sr) = &row.strided_runs {
            let sr_ns = sr.predict_ns(summary, total_work, width, is_complex);
            let margin = sr.fit.gain_margin.max(0.0);
            if sr_ns * (1.0 + margin) < per_job_ns && sr_ns < best_ns {
                best_route = GroupedExecution::StridedRuns;
            }
        }
    }
    best_route
}
