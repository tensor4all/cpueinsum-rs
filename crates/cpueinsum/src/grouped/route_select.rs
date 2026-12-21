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
//! [`GroupedOptions::with_strided_runs`]). The same legacy behaviour applies
//! when a row exists but the prepare-time width is not one of the row's
//! [`RouteTableRow::fitted_widths`], and an explicit
//! [`GroupedOptions::with_strided_runs`] opt-in always wins over a row.
//!
//! The host class is read by [`HostCpu::detect`], which streams
//! `/proc/cpuinfo` through a fixed stack buffer and never allocates, so
//! grouped-plan preparation stays inside its allocation budget even on the
//! first call.

use std::sync::OnceLock;

use t4a_cost::ItemFit;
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

/// Static host-class key matched against [`HostCpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostClassKey {
    pub vendor: &'static str,
    pub family: u32,
    pub model: u32,
    pub cpus: usize,
}

impl HostClassKey {
    pub(crate) fn matches(&self, class: &HostCpu) -> bool {
        class.vendor() == self.vendor.as_bytes()
            && class.family == self.family
            && class.model == self.model
            && class.cpus == self.cpus
    }
}

/// Capacity of [`HostCpu`]'s inline vendor string (x86 vendor ids are 12 bytes).
const VENDOR_CAP: usize = 32;

/// This host's CPU class (same fields and parsing rules as
/// [`t4a_cost::CpuClass`]: the first CPU's `vendor_id`, `cpu family` and
/// `model`, and the number of `processor` entries), stored inline so that
/// detection never touches the heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostCpu {
    vendor: [u8; VENDOR_CAP],
    vendor_len: usize,
    pub family: u32,
    pub model: u32,
    pub cpus: usize,
}

impl HostCpu {
    /// Vendor id bytes.
    pub(crate) fn vendor(&self) -> &[u8] {
        &self.vendor[..self.vendor_len]
    }

    /// This host's class, read once per process without allocating; `None`
    /// off Linux or when `/proc/cpuinfo` cannot be read or parsed.
    pub(crate) fn detect() -> Option<&'static HostCpu> {
        static CLASS: OnceLock<Option<HostCpu>> = OnceLock::new();
        CLASS.get_or_init(read_host_cpu).as_ref()
    }
}

#[cfg(target_os = "linux")]
fn read_host_cpu() -> Option<HostCpu> {
    // `File::open` converts a short path on the stack; reads go into a fixed
    // stack buffer. Nothing here allocates.
    let file = std::fs::File::open("/proc/cpuinfo").ok()?;
    parse_cpuinfo_stream::<_, 4096>(file)
}

/// Uncached [`HostCpu::detect`] reader, for allocation tests.
#[cfg(test)]
pub(crate) fn read_host_cpu_for_test() -> Option<HostCpu> {
    read_host_cpu()
}

#[cfg(not(target_os = "linux"))]
fn read_host_cpu() -> Option<HostCpu> {
    None
}

/// Incremental `/proc/cpuinfo` parser state.
#[derive(Default)]
struct CpuinfoParser {
    vendor: Option<([u8; VENDOR_CAP], usize)>,
    vendor_seen: bool,
    family: Option<Option<u32>>,
    model: Option<Option<u32>>,
    cpus: usize,
}

impl CpuinfoParser {
    fn line(&mut self, line: &[u8]) {
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return;
        };
        let key = line[..colon].trim_ascii();
        let value = line[colon + 1..].trim_ascii();
        let parse_u32 = |v: &[u8]| std::str::from_utf8(v).ok()?.parse::<u32>().ok();
        match key {
            b"processor" => self.cpus += 1,
            b"vendor_id" if !self.vendor_seen => {
                self.vendor_seen = true;
                if value.len() <= VENDOR_CAP {
                    let mut buf = [0u8; VENDOR_CAP];
                    buf[..value.len()].copy_from_slice(value);
                    self.vendor = Some((buf, value.len()));
                }
            }
            b"cpu family" if self.family.is_none() => self.family = Some(parse_u32(value)),
            b"model" if self.model.is_none() => self.model = Some(parse_u32(value)),
            _ => {}
        }
    }

    fn finish(self) -> Option<HostCpu> {
        let (vendor, vendor_len) = self.vendor?;
        Some(HostCpu {
            vendor,
            vendor_len,
            family: self.family??,
            model: self.model??,
            cpus: self.cpus,
        })
    }
}

/// Parse `/proc/cpuinfo` text from `reader` line by line through an `N`-byte
/// stack buffer. A line longer than `N` bytes (for example a very long `flags`
/// line) is skipped; it never carries one of the keys read here.
pub(crate) fn parse_cpuinfo_stream<R: std::io::Read, const N: usize>(
    mut reader: R,
) -> Option<HostCpu> {
    let mut buf = [0u8; N];
    let mut parser = CpuinfoParser::default();
    let mut filled = 0usize;
    let mut skipping = false;
    loop {
        let read = match reader.read(&mut buf[filled..]) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        let eof = read == 0;
        filled += read;
        let mut start = 0usize;
        while let Some(pos) = buf[start..filled].iter().position(|&b| b == b'\n') {
            if !skipping {
                parser.line(&buf[start..start + pos]);
            }
            skipping = false;
            start += pos + 1;
        }
        if eof {
            if !skipping && start < filled {
                parser.line(&buf[start..filled]);
            }
            return parser.finish();
        }
        if start == 0 && filled == N {
            // Overlong line: drop what we have and skip to the next newline.
            skipping = true;
            filled = 0;
        } else {
            buf.copy_within(start..filled, 0);
            filled -= start;
        }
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
    /// Widths the row was actually fitted (and routed) at. At any other
    /// prepare-time width the selector keeps the legacy behaviour.
    pub fitted_widths: &'static [usize],
    /// Fitted cost model for the per-job route (baseline).
    pub per_job: RouteFit,
    /// Fitted cost model for the fused route.
    pub fused: RouteFit,
    /// Optional fitted cost model for the batched strided-runs route.
    pub strided_runs: Option<RouteFit>,
}

impl RouteTableRow {
    /// Effective prepare-time width for `expected_width` on this row.
    pub(crate) fn effective_width(&self, expected_width: Option<usize>) -> usize {
        expected_width.unwrap_or(self.default_width).max(1)
    }

    /// Whether `expected_width` resolves to one of this row's `fitted_widths`.
    pub(crate) fn routes_width(&self, expected_width: Option<usize>) -> bool {
        self.fitted_widths
            .contains(&self.effective_width(expected_width))
    }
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
/// The `minisforum` row (`GenuineIntel`, family 6, model 183, 24 logical
/// CPUs, shared worker host, `powersave`, `no_turbo=1`, nominal 2200 MHz,
/// widths 1/4/8/32) is fitted from
/// `benchmarks/issue80/exports/export-minisforum-w5.json` (campaign commit
/// `98b470f28ef8fc064d6a00946a290c4111acb016`, corpus digest
/// `7a791baf44a119d2`). See `docs/worklogs/grouped-auto-route.md` for the
/// >10% regret tables and follow-up items.
pub(crate) const FITTED_ROWS: &[RouteTableRow] = &[
    RouteTableRow {
        class: HostClassKey {
            vendor: "GenuineIntel",
            family: 6,
            model: 183,
            cpus: 24,
        },
        dtype: DType::C64,
        provenance: FitProvenance {
            corpus_digest: "7a791baf44a119d2",
            campaign_commit: "98b470f28ef8fc064d6a00946a290c4111acb016",
            host:
                "minisforum-i9-13900hx (shared worker host, powersave, no_turbo=1, widths=1/4/8/32)",
            cpu_mhz: 2200,
            nproc: 24,
        },
        default_width: 1,
        fitted_widths: &[1, 4, 8, 32],
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 52.597,
                muladds_per_ns: 6.205176,
                parallel_ns: 7.864,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1700,
            },
            task_ns: 10.196,
            per_geometry_ns: 311.787,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 252.762,
                muladds_per_ns: 1.742736,
                parallel_ns: 24.380,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.2851,
            },
            task_ns: 36.060,
            per_geometry_ns: 385.656,
            tile_muladds: 17884.5,
        },
        strided_runs: Some(RouteFit {
            fit: ItemFit {
                fixed_ns: 565.600,
                muladds_per_ns: 5.688320,
                parallel_ns: 0.000,
                per_width_ns: 50.767,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.3473,
            },
            task_ns: 0.000,
            per_geometry_ns: 65.373,
            tile_muladds: 0.0,
        }),
    },
    RouteTableRow {
        class: HostClassKey {
            vendor: "GenuineIntel",
            family: 6,
            model: 183,
            cpus: 24,
        },
        dtype: DType::F64,
        provenance: FitProvenance {
            corpus_digest: "7a791baf44a119d2",
            campaign_commit: "98b470f28ef8fc064d6a00946a290c4111acb016",
            host:
                "minisforum-i9-13900hx (shared worker host, powersave, no_turbo=1, widths=1/4/8/32)",
            cpu_mhz: 2200,
            nproc: 24,
        },
        default_width: 1,
        fitted_widths: &[1, 4, 8, 32],
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 58.330,
                muladds_per_ns: 4.391675,
                parallel_ns: 14.852,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1791,
            },
            task_ns: 2.545,
            per_geometry_ns: 248.226,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 118.213,
                muladds_per_ns: 1.129412,
                parallel_ns: 13.433,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.2619,
            },
            task_ns: 46.195,
            per_geometry_ns: 437.474,
            tile_muladds: 28253.9,
        },
        strided_runs: Some(RouteFit {
            fit: ItemFit {
                fixed_ns: 344.896,
                muladds_per_ns: 3.839588,
                parallel_ns: 3175.803,
                per_width_ns: 272.292,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.5460,
            },
            task_ns: 1.098,
            per_geometry_ns: 100.000,
            tile_muladds: 0.0,
        }),
    },
];

/// Look up the fitted row for `class` and `dtype` in `table`.
pub(crate) fn row_in<'a>(
    table: &'a [RouteTableRow],
    class: &HostCpu,
    dtype: DType,
) -> Option<&'a RouteTableRow> {
    table
        .iter()
        .find(|row| row.dtype == dtype && row.class.matches(class))
}

/// The fitted row for this host's [`HostCpu`] and `dtype`, if one is shipped.
pub(crate) fn host_row(dtype: DType) -> Option<&'static RouteTableRow> {
    // Avoid reading `/proc/cpuinfo` when no row is shipped. Detection itself
    // never allocates (see `HostCpu::detect`).
    if FITTED_ROWS.is_empty() {
        return None;
    }
    HostCpu::detect().and_then(|class| row_in(FITTED_ROWS, class, dtype))
}

/// Choose a concrete kernel route (`PerJob`, `StridedRuns`, or `Fused`) once
/// at prepare time from `row` and `summary`.
///
/// An explicit `legacy_strided_runs` opt-in with at least one batched strided
/// run always selects `StridedRuns`, with or without a row.
///
/// When `row` is `None`, or the effective width
/// (`expected_width.unwrap_or(row.default_width).max(1)`) is not one of
/// `row.fitted_widths`, keeps the historical per-job behaviour.
///
/// Otherwise predicts each eligible route's time at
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
    if legacy_strided_runs && eligible.strided_runs {
        return GroupedExecution::StridedRuns;
    }
    let Some(row) = row else {
        return GroupedExecution::PerJob;
    };
    let width = row.effective_width(expected_width);
    if !row.fitted_widths.contains(&width) {
        return GroupedExecution::PerJob;
    }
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
