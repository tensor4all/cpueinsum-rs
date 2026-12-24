#!/usr/bin/env python3
"""Offline route-selection fitter and regret evaluator for cpueinsum-rs#80.

Reads one or more `cpueinsum-replay-export/1` JSON files produced by
`cpueinsum-replay export`, fits `t4a-cost`-style `RouteFit` / `ItemFit` rows
per `(host_class, dtype)` for `per_job`, `fused`, and (when present)
`strided_runs`, evaluates Auto's regret distribution against the best fixed
route on every call, lists every call with >10% regret, and prints the Rust
`RouteTableRow` source with provenance.

Standard library only (no NumPy/SciPy required).

Example:
    python3 benchmarks/issue80/fit_routes.py \
        --vendor GenuineIntel --family 6 --model 85 --cpus 96 \
        --host-mhz 2500 --nproc 96 --default-width 16 \
        export-xeon9242.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


EXPECTED_FORMAT = "cpueinsum-replay-export/1"
PER_JOB_ALIASES = ("per_job", "auto")
# Candidate `gain_margin` values. The last entry means "never leave per_job".
MARGIN_GRID = (
    0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7,
    1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, math.inf,
)
CV_FOLDS = 5


@dataclass(frozen=True)
class CallSummary:
    call_id: str
    dtype: str
    multiplicity: int
    job_count: int
    distinct_geometries: int
    job_work: Tuple[int, ...]
    total_work: int
    largest_job_work_share: float
    run_coverage: float


@dataclass(frozen=True)
class RouteFitParams:
    fixed_ns: float
    muladds_per_ns: float
    parallel_ns: float
    per_width_ns: float
    task_ns: float
    per_geometry_ns: float
    tile_muladds: float
    gain_margin: float


def is_complex_dtype(dtype: str) -> bool:
    return dtype in ("complex128", "complex64", "c64", "c32")


def rust_dtype(dtype: str) -> str:
    mapping = {
        "float64": "DType::F64",
        "f64": "DType::F64",
        "float32": "DType::F32",
        "f32": "DType::F32",
        "complex128": "DType::C64",
        "c64": "DType::C64",
        "complex64": "DType::C32",
        "c32": "DType::C32",
    }
    if dtype not in mapping:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return mapping[dtype]


def predict_ns(
    params: RouteFitParams,
    summary: CallSummary,
    width: int,
) -> float:
    """Exact mirror of `route_select::RouteFit::predict_ns` in Rust."""
    factor = 4.0 if is_complex_dtype(summary.dtype) else 1.0
    muladds = float(summary.total_work) * factor
    w = max(1, width)
    if params.tile_muladds > 0.0 and muladds > 0.0:
        tile_tasks = 0
        for jw in summary.job_work:
            if jw > 0:
                tile_tasks += max(1, math.ceil((float(jw) * factor) / params.tile_muladds))
        tasks = max(1, tile_tasks)
        max_job_muladds = float(summary.job_work[-1] if summary.job_work else 0) * factor
        largest_tile = min(max_job_muladds, params.tile_muladds)
        largest_share = max(1.0 / tasks, min(1.0, largest_tile / muladds))
    else:
        tasks = max(1, summary.job_count)
        if summary.largest_job_work_share > 0.0:
            largest_share = max(1.0 / tasks, min(1.0, summary.largest_job_work_share))
        else:
            largest_share = 1.0

    work_ns = muladds / params.muladds_per_ns
    if w <= 1:
        base = params.fixed_ns + work_ns
    else:
        rounds = float(math.ceil(tasks / w))
        base = (
            params.fixed_ns
            + params.parallel_ns
            + work_ns * min(1.0, rounds * largest_share)
            + rounds * params.task_ns
            + params.per_width_ns * float(w - 1)
        )
    return base + params.per_geometry_ns * float(summary.distinct_geometries)


def select_route(
    per_job: RouteFitParams,
    fused: RouteFitParams,
    strided_runs: Optional[RouteFitParams],
    summary: CallSummary,
    width: int,
    available_routes: Sequence[str],
) -> str:
    """Exact mirror of `route_select::select_with_row` in Rust."""
    pj_ns = predict_ns(per_job, summary, width)
    f_ns = predict_ns(fused, summary, width) if "fused" in available_routes else None
    # Strided-run eligibility follows whether replay timed the forced
    # `strided_runs` row (`"strided_runs" in available_routes`), matching
    # native preparation rather than capture `run_job_coverage` (which may be
    # 0/null when capture `runs` is empty even though native jobs form a run).
    sr_ns = (
        predict_ns(strided_runs, summary, width)
        if "strided_runs" in available_routes and strided_runs is not None
        else None
    )
    return _choose(
        pj_ns,
        f_ns,
        sr_ns,
        fused.gain_margin,
        strided_runs.gain_margin if strided_runs is not None else 0.0,
    )


def _choose(
    pj_ns: float,
    f_ns: Optional[float],
    sr_ns: Optional[float],
    fused_margin: float,
    strided_margin: float,
) -> str:
    """Margin-gated choice among predicted times (`None`: route ineligible)."""
    best_route = "per_job"
    best_ns = pj_ns

    if f_ns is not None:
        if f_ns * (1.0 + max(0.0, fused_margin)) < pj_ns and f_ns < best_ns:
            best_ns = f_ns
            best_route = "fused"

    if sr_ns is not None:
        if sr_ns * (1.0 + max(0.0, strided_margin)) < pj_ns and sr_ns < best_ns:
            best_route = "strided_runs"

    return best_route


Calls = Dict[Tuple[str, int], Dict[str, float]]
Fits = Tuple[RouteFitParams, RouteFitParams, Optional[RouteFitParams]]


def tune_margins(
    fits: Fits,
    calls: Calls,
    summaries: Dict[str, CallSummary],
) -> Fits:
    """Pick the fused/strided `gain_margin` pair that minimises mean regret.

    The route timing parameters are fitted to predict time, not to rank routes,
    so the margin is fitted separately on the quantity Auto is judged by: the
    chosen route's measured time over the best measured route's. Ties keep the
    larger margins, that is, stay closer to the per-job baseline.
    """
    per_job, fused, strided = fits
    cases = []
    for (cid, width), rmap in sorted(calls.items()):
        if "per_job" not in rmap or len(rmap) < 2:
            continue
        summary = summaries[cid]
        cases.append(
            (
                rmap,
                min(rmap.values()),
                predict_ns(per_job, summary, width),
                predict_ns(fused, summary, width) if "fused" in rmap else None,
                predict_ns(strided, summary, width)
                if "strided_runs" in rmap and strided is not None
                else None,
            )
        )
    if not cases:
        return fits

    best = None
    for fused_margin in reversed(MARGIN_GRID):
        for strided_margin in reversed(MARGIN_GRID) if strided is not None else (0.0,):
            total = sum(
                rmap[_choose(pj, f, sr, fused_margin, strided_margin)] / fastest
                for rmap, fastest, pj, f, sr in cases
            )
            if best is None or total < best[0] - 1e-9:
                best = (total, fused_margin, strided_margin)
    _, fused_margin, strided_margin = best
    return (
        per_job,
        dataclasses.replace(fused, gain_margin=fused_margin),
        None if strided is None else dataclasses.replace(strided, gain_margin=strided_margin),
    )


def fit_routes(calls: Calls, summaries: Dict[str, CallSummary]) -> Fits:
    """Fit every route's timing parameters, then the gain margins."""
    samples = {
        route: [
            (summaries[cid], width, rmap[route])
            for (cid, width), rmap in sorted(calls.items())
            if route in rmap
        ]
        for route in ("per_job", "fused", "strided_runs")
    }
    fits = (
        _fit_route_params(samples["per_job"], is_fused=False),
        _fit_route_params(samples["fused"], is_fused=True),
        _fit_route_params(samples["strided_runs"], is_fused=False)
        if samples["strided_runs"]
        else None,
    )
    return tune_margins(fits, calls, summaries)


def regrets_of(fits: Fits, calls: Calls, summaries: Dict[str, CallSummary]) -> List[float]:
    """Auto's regret on every call with `per_job` and at least one other route."""
    out = []
    for (cid, width), rmap in sorted(calls.items()):
        if "per_job" not in rmap or len(rmap) < 2:
            continue
        chosen = select_route(*fits, summaries[cid], width, list(rmap.keys()))
        out.append(rmap[chosen] / min(rmap.values()) - 1.0)
    return out


def held_out_regrets(
    calls: Calls, summaries: Dict[str, CallSummary], folds: int = CV_FOLDS
) -> List[float]:
    """Regret of fits evaluated on calls they were not fitted on.

    Folds split by call id, so one call's widths are never on both sides.
    """
    ids = sorted({cid for cid, _ in calls})
    out: List[float] = []
    for fold in range(folds):
        held = set(ids[fold::folds])
        train = {k: v for k, v in calls.items() if k[0] not in held}
        test = {k: v for k, v in calls.items() if k[0] in held}
        if not test or not all(
            any(route in rmap for rmap in train.values()) for route in ("per_job", "fused")
        ):
            continue
        out.extend(regrets_of(fit_routes(train, summaries), test, summaries))
    return sorted(out)


def regret_line(label: str, regrets: Sequence[float]) -> str:
    """One-line summary of a sorted regret distribution."""
    mean = statistics.fmean(regrets) if regrets else 0.0
    return (
        f"{label}: p50={quantile(regrets, 0.50):.4f} "
        f"p90={quantile(regrets, 0.90):.4f} "
        f"p95={quantile(regrets, 0.95):.4f} "
        f"max={quantile(regrets, 1.00):.4f} "
        f"mean={mean:.4f} "
        f"over_10pct={sum(r > 0.10 for r in regrets)}/{len(regrets)}"
    )


def _fit_route_params(
    samples: Sequence[Tuple[CallSummary, int, float]],
    is_fused: bool,
) -> RouteFitParams:
    """Deterministic coordinate-search fit in log-relative-error space."""
    if not samples:
        raise ValueError("cannot fit a route with zero samples")

    # Initial serial rate estimate from largest-work width-1 (or minimum-width) rows.
    min_w = min(w for _, w, _ in samples)
    rates = []
    for summary, w, ns in samples:
        if w == min_w and summary.total_work > 0 and ns > 0:
            factor = 4.0 if is_complex_dtype(summary.dtype) else 1.0
            rates.append((summary.total_work * factor) / ns)
    init_rate = statistics.median(rates) if rates else 10.0
    init_rate = max(1e-3, init_rate)

    # Parameter vector: [fixed_ns, muladds_per_ns, parallel_ns, per_width_ns,
    #                    task_ns, per_geometry_ns, tile_muladds]
    x = [
        200.0,
        init_rate,
        2000.0,
        50.0,
        50.0,
        100.0,
        262_144.0 if is_fused else 0.0,
    ]
    bounds = [
        (1.0, 1e8),
        (1e-3, 1e6),
        (0.0, 1e8),
        (0.0, 1e7),
        (0.0, 1e7),
        (0.0, 1e7),
        (1024.0, 1e11) if is_fused else (0.0, 0.0),
    ]

    def loss(vec: Sequence[float]) -> float:
        p = RouteFitParams(
            fixed_ns=vec[0],
            muladds_per_ns=vec[1],
            parallel_ns=vec[2],
            per_width_ns=vec[3],
            task_ns=vec[4],
            per_geometry_ns=vec[5],
            tile_muladds=vec[6],
            gain_margin=0.0,
        )
        total = 0.0
        for summary, w, meas in samples:
            if meas <= 0.0:
                continue
            pred = max(1e-3, predict_ns(p, summary, w))
            err = abs(math.log(pred / meas))
            # Huber-like damping at 0.5 log-error to limit single-outlier dominance.
            total += err if err <= 0.5 else 0.5 + 0.25 * (err - 0.5)
        return total / max(1, len(samples))

    best_loss = loss(x)
    active = [0, 1, 2, 3, 4, 5, 6] if is_fused else [0, 1, 2, 3, 4, 5]
    # Coarse grid over `tile_muladds` first so `ceil(work / tile_muladds)` does
    # not stall on a flat single-tile plateau before local coordinate search.
    if is_fused:
        for cand in (1024.0, 4096.0, 16384.0, 65536.0, 262144.0, 1048576.0, 4194304.0):
            cur = x[6]
            x[6] = cand
            val = loss(x)
            if val + 1e-12 < best_loss:
                best_loss = val
            else:
                x[6] = cur
    # Multi-scale multiplicative coordinate search (deterministic, pure Python).
    for factor in (2.0, 1.4, 1.15, 1.05, 1.01):
        improved = True
        passes = 0
        while improved and passes < 25:
            improved = False
            passes += 1
            for idx in active:
                lo, hi = bounds[idx]
                cur = x[idx]
                candidates = []
                if cur == 0.0:
                    candidates = [10.0, 100.0, 1000.0]
                else:
                    candidates = [cur * factor, cur / factor]
                    if lo == 0.0 and cur < 1.0:
                        candidates.append(0.0)
                for cand in candidates:
                    cand = max(lo, min(hi, cand))
                    if cand == cur:
                        continue
                    x[idx] = cand
                    val = loss(x)
                    if val + 1e-12 < best_loss:
                        best_loss = val
                        cur = cand
                        improved = True
                    else:
                        x[idx] = cur

    prelim = RouteFitParams(
        fixed_ns=x[0],
        muladds_per_ns=x[1],
        parallel_ns=x[2],
        per_width_ns=x[3],
        task_ns=x[4],
        per_geometry_ns=x[5],
        tile_muladds=x[6],
        gain_margin=0.0,
    )
    rel_errors = [
        abs(predict_ns(prelim, summary, w) / meas - 1.0)
        for summary, w, meas in samples
        if meas > 0.0
    ]
    margin = statistics.median(rel_errors) if rel_errors else 0.0
    return RouteFitParams(
        fixed_ns=prelim.fixed_ns,
        muladds_per_ns=prelim.muladds_per_ns,
        parallel_ns=prelim.parallel_ns,
        per_width_ns=prelim.per_width_ns,
        task_ns=prelim.task_ns,
        per_geometry_ns=prelim.per_geometry_ns,
        tile_muladds=prelim.tile_muladds,
        gain_margin=round(margin, 4),
    )


def load_exports(paths: Sequence[Path]):
    """Load one or more `cpueinsum-replay-export/1` JSON files."""
    captures_digest: Dict[str, str] = {}
    commits = set()
    hosts = set()
    calls_meta: Dict[str, dict] = {}
    job_works: Dict[str, Dict[int, int]] = {}
    call_timings: Dict[Tuple[str, str, int, str], List[float]] = {}

    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("format") != EXPECTED_FORMAT:
            raise ValueError(f"{path}: expected format {EXPECTED_FORMAT!r}, got {doc.get('format')!r}")
        meta = doc["metadata"]
        commits.add(meta["campaign_commit"])
        hosts.add(meta["host_class"])
        for cap in meta.get("captures", []):
            captures_digest[cap["stem"]] = cap["sha256"]
        for c in meta.get("calls", []):
            calls_meta[c["call_id"]] = c
        for row in doc.get("rows", []):
            kind = row.get("kind")
            if kind == "job":
                cid = row["call_id"]
                jidx = int(row["job"])
                work = int(row["m"]) * int(row["n"]) * int(row["k"])
                job_works.setdefault(cid, {})[jidx] = work
            elif kind == "call":
                measured = row.get("measured_ns")
                if measured is None or not math.isfinite(float(measured)):
                    continue
                key = (row["dtype"], row["call_id"], int(row["width"]), row["route"])
                call_timings.setdefault(key, []).append(float(measured))

    summaries: Dict[str, CallSummary] = {}
    for cid, meta in calls_meta.items():
        works_map = job_works.get(cid, {})
        if works_map:
            works = tuple(sorted(works_map.values()))
        else:
            works = (int(meta["work"]),) if int(meta["jobs"]) == 1 else ()
        # Capture-reported coverage (may be None/0.0 when capture `runs` is
        # empty even if native preparation forms runs; eligibility comes from
        # timed `strided_runs` replay rows, not this field).
        cov = meta.get("run_job_coverage")
        summaries[cid] = CallSummary(
            call_id=cid,
            dtype=meta["dtype"],
            multiplicity=int(meta.get("multiplicity", 1)),
            job_count=int(meta["jobs"]),
            distinct_geometries=int(meta["distinct_geometries"]),
            job_work=works,
            total_work=int(meta["work"]),
            largest_job_work_share=float(meta["largest_job_share"]),
            run_coverage=float(cov) if cov is not None else 0.0,
        )

    digest_hash = hashlib.sha256(
        "\n".join(f"{k}:{v}" for k, v in sorted(captures_digest.items())).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "hosts": sorted(hosts),
        "commits": sorted(commits),
        "corpus_digest": digest_hash,
        "captures": captures_digest,
        "summaries": summaries,
        "timings": {k: statistics.median(v) for k, v in call_timings.items()},
    }


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _rust_margin(margin: float) -> str:
    return "f64::INFINITY" if math.isinf(margin) else f"{margin:.4f}"


def format_route_fit(name: str, p: RouteFitParams, indent: str = "        ") -> str:
    return (
        f"{indent}{name}: RouteFit {{\n"
        f"{indent}    fit: ItemFit {{\n"
        f"{indent}        fixed_ns: {p.fixed_ns:.3f},\n"
        f"{indent}        muladds_per_ns: {p.muladds_per_ns:.6f},\n"
        f"{indent}        parallel_ns: {p.parallel_ns:.3f},\n"
        f"{indent}        per_width_ns: {p.per_width_ns:.3f},\n"
        f"{indent}        slow: 0.0,\n"
        f"{indent}        slow_per_width_ns: 0.0,\n"
        f"{indent}        gain_margin: {_rust_margin(p.gain_margin)},\n"
        f"{indent}    }},\n"
        f"{indent}    task_ns: {p.task_ns:.3f},\n"
        f"{indent}    per_geometry_ns: {p.per_geometry_ns:.3f},\n"
        f"{indent}    tile_muladds: {p.tile_muladds:.1f},\n"
        f"{indent}}}"
    )


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path, help="cpueinsum-replay export JSON file(s)")
    parser.add_argument("--vendor", required=True, help="t4a_cost::CpuClass vendor_id (e.g. GenuineIntel)")
    parser.add_argument("--family", required=True, type=int, help="t4a_cost::CpuClass family")
    parser.add_argument("--model", required=True, type=int, help="t4a_cost::CpuClass model")
    parser.add_argument("--cpus", required=True, type=int, help="t4a_cost::CpuClass logical CPUs")
    parser.add_argument(
        "--host-mhz",
        required=True,
        type=int,
        help="nominal CPU clock in MHz supplied from the measurement host (boost off)",
    )
    parser.add_argument(
        "--nproc",
        required=True,
        type=int,
        help="logical CPU count supplied from the measurement host (must match --cpus)",
    )
    parser.add_argument("--default-width", type=int, default=1, help="default width when caller omits hint")
    parser.add_argument("--emit-rust", action="store_true", help="emit Rust RouteTableRow source")
    args = parser.parse_args(argv)
    if args.host_mhz <= 0 or args.nproc <= 0:
        print("error: --host-mhz and --nproc must be positive", file=sys.stderr)
        return 2
    if args.nproc != args.cpus:
        print(
            f"error: --nproc ({args.nproc}) must equal --cpus ({args.cpus})",
            file=sys.stderr,
        )
        return 2

    data = load_exports(args.exports)
    if len(data["hosts"]) != 1:
        print(f"error: expected one host_class across exports, found {data['hosts']}", file=sys.stderr)
        return 2
    host = data["hosts"][0]
    commit = ",".join(data["commits"])
    corpus_digest = data["corpus_digest"]
    summaries: Dict[str, CallSummary] = data["summaries"]
    timings: Dict[Tuple[str, str, int, str], float] = data["timings"]

    dtypes = sorted({dt for (dt, _, _, _) in timings})
    print(
        f"provenance: host={host} cpu_mhz={args.host_mhz} nproc={args.nproc} "
        f"corpus_digest={corpus_digest} campaign_commit={commit}"
    )
    rust_rows = []

    for dtype in dtypes:
        per_job_samples = []
        fused_samples = []
        strided_samples = []
        by_call_width: Dict[Tuple[str, int], Dict[str, float]] = {}

        for (dt, cid, width, route), ns in timings.items():
            if dt != dtype or cid not in summaries:
                continue
            canonical = "per_job" if route in PER_JOB_ALIASES else route
            if canonical not in ("per_job", "fused", "strided_runs"):
                continue
            by_call_width.setdefault((cid, width), {})
            # Prefer explicit `per_job` over `auto` if both exist.
            if canonical == "per_job" and route == "auto" and "per_job" in by_call_width[(cid, width)]:
                continue
            by_call_width[(cid, width)][canonical] = ns

        for (cid, width), rmap in sorted(by_call_width.items()):
            summary = summaries[cid]
            if "per_job" in rmap:
                per_job_samples.append((summary, width, rmap["per_job"]))
            if "fused" in rmap:
                fused_samples.append((summary, width, rmap["fused"]))
            if "strided_runs" in rmap:
                strided_samples.append((summary, width, rmap["strided_runs"]))

        if not per_job_samples or not fused_samples:
            print(
                f"# skipping {dtype}: need both per_job ({len(per_job_samples)}) "
                f"and fused ({len(fused_samples)}) call rows",
                file=sys.stderr,
            )
            continue

        fitted_widths = sorted(
            {
                width
                for (_, width), rmap in by_call_width.items()
                if "per_job" in rmap and len(rmap) >= 2
            }
        )
        if not fitted_widths:
            print(
                f"# skipping {dtype}: no width has both per_job and another route",
                file=sys.stderr,
            )
            continue

        pj_fit, fused_fit, sr_fit = fit_routes(by_call_width, summaries)

        regrets: List[float] = []
        over_10pct: List[Tuple[str, int, str, str, float, float, float, str]] = []
        for (cid, width), rmap in sorted(by_call_width.items()):
            if "per_job" not in rmap or len(rmap) < 2:
                continue
            summary = summaries[cid]
            chosen = select_route(pj_fit, fused_fit, sr_fit, summary, width, list(rmap.keys()))
            auto_ns = rmap[chosen]
            best_route, best_ns = min(rmap.items(), key=lambda kv: kv[1])
            regret = (auto_ns / best_ns) - 1.0 if best_ns > 0 else 0.0
            regrets.append(regret)
            if regret > 0.10:
                # Forced routes with an ok timed row for this call/width. An
                # absent route means there is no ok timed row for this route at
                # this call/width (refused, failed, or not replayed), so Auto
                # could not select it in this evaluation.
                eligible = ",".join(
                    route for route in ("fused", "strided_runs") if route in rmap
                )
                over_10pct.append(
                    (cid, width, chosen, best_route, auto_ns, best_ns, regret, eligible)
                )

        regrets.sort()
        print(f"=== host={host} dtype={dtype} calls={len(regrets)} ===")
        print(regret_line("regret", regrets))
        print(regret_line(f"held-out ({CV_FOLDS}-fold)", held_out_regrets(by_call_width, summaries)))
        per_job_only = sorted(
            rmap["per_job"] / min(rmap.values()) - 1.0
            for rmap in by_call_width.values()
            if "per_job" in rmap and len(rmap) >= 2
        )
        print(regret_line("always per_job", per_job_only))
        for cid, w, chosen, best_r, auto_ns, best_ns, reg, eligible in over_10pct:
            print(
                f"  >10%: call={cid} w={w} auto={chosen}({auto_ns:.1f}ns) "
                f"best={best_r}({best_ns:.1f}ns) regret={reg * 100:.1f}% "
                f"eligible={eligible}"
            )

        fitted_widths_rust = ", ".join(str(w) for w in fitted_widths)

        sr_block = (
            "        strided_runs: None,"
            if sr_fit is None
            else "        strided_runs: Some("
            + format_route_fit("", sr_fit, indent="        ").replace("        : ", "", 1)
            + "),"
        )
        rust_rows.append(
            "    RouteTableRow {\n"
            "        class: HostClassKey {\n"
            f"            vendor: {args.vendor!r},\n".replace("'", '"')
            + f"            family: {args.family},\n"
            + f"            model: {args.model},\n"
            + f"            cpus: {args.cpus},\n"
            + "        },\n"
            + f"        dtype: {rust_dtype(dtype)},\n"
            + "        provenance: FitProvenance {\n"
            + f'            corpus_digest: "{corpus_digest}",\n'
            + f'            campaign_commit: "{commit}",\n'
            + f'            host: "{host}",\n'
            + f"            cpu_mhz: {args.host_mhz},\n"
            + f"            nproc: {args.nproc},\n"
            + "        },\n"
            + f"        default_width: {args.default_width},\n"
            + f"        fitted_widths: &[{fitted_widths_rust}],\n"
            + format_route_fit("per_job", pj_fit)
            + ",\n"
            + format_route_fit("fused", fused_fit)
            + ",\n"
            + sr_block
            + "\n    },"
        )

    if args.emit_rust:
        print("\n// Generated by benchmarks/issue80/fit_routes.py")
        print("pub(crate) const FITTED_ROWS: &[RouteTableRow] = &[")
        for block in rust_rows:
            print(block)
        print("];")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
