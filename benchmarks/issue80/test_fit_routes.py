#!/usr/bin/env python3
"""Regression tests for `benchmarks/issue80/fit_routes.py`."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_routes


def _fit(fixed_ns: float, muladds_per_ns: float, gain_margin: float = 0.0) -> fit_routes.RouteFitParams:
    return fit_routes.RouteFitParams(
        fixed_ns=fixed_ns,
        muladds_per_ns=muladds_per_ns,
        parallel_ns=0.0,
        per_width_ns=0.0,
        task_ns=0.0,
        per_geometry_ns=0.0,
        tile_muladds=0.0,
        gain_margin=gain_margin,
    )


class FitRoutesEligibilityTests(unittest.TestCase):
    def test_select_route_uses_timed_strided_row_even_when_capture_runs_empty(self) -> None:
        # Capture had `runs: []` (`run_coverage == 0.0`), yet replay timed the
        # forced `strided_runs` row (native preparation found a run).
        summary = fit_routes.CallSummary(
            call_id="c0",
            dtype="float64",
            multiplicity=1,
            job_count=8,
            distinct_geometries=1,
            job_work=(8,) * 8,
            total_work=64,
            largest_job_work_share=0.125,
            run_coverage=0.0,
        )
        pj = _fit(fixed_ns=100.0, muladds_per_ns=10.0)
        fused = _fit(fixed_ns=500.0, muladds_per_ns=10.0)
        sr = _fit(fixed_ns=20.0, muladds_per_ns=10.0, gain_margin=0.05)

        # When replay timed `strided_runs`, it must be eligible and selected.
        chosen = fit_routes.select_route(
            pj, fused, sr, summary, width=1, available_routes=["per_job", "fused", "strided_runs"]
        )
        self.assertEqual(chosen, "strided_runs")

        # When replay skipped `strided_runs` (absent from available_routes),
        # `select_route` must not pick it.
        chosen_no_sr = fit_routes.select_route(
            pj, fused, sr, summary, width=1, available_routes=["per_job", "fused"]
        )
        self.assertEqual(chosen_no_sr, "per_job")

    def test_tuned_margin_keeps_per_job_when_the_model_ranks_routes_wrongly(self) -> None:
        # The fused model predicts a win on both calls (a large one on
        # `small_gain`, a 1% one on `big_gain`). The margin is chosen on the
        # measured times, not on those predictions.
        def summary(call_id: str, work: int) -> fit_routes.CallSummary:
            return fit_routes.CallSummary(
                call_id=call_id,
                dtype="float64",
                multiplicity=1,
                job_count=1,
                distinct_geometries=1,
                job_work=(work,),
                total_work=work,
                largest_job_work_share=1.0,
                run_coverage=0.0,
            )

        summaries = {"small_gain": summary("small_gain", 100), "big_gain": summary("big_gain", 10000)}
        fits = (_fit(fixed_ns=100.0, muladds_per_ns=1.0), _fit(fixed_ns=1.0, muladds_per_ns=1.0), None)
        calls = {
            ("small_gain", 1): {"per_job": 200.0, "fused": 300.0},
            ("big_gain", 1): {"per_job": 10100.0, "fused": 9000.0},
        }
        # Predicted per_job / fused: 200/101 and 10100/10001. Here the large
        # predicted gain is a measured loss that outweighs the other call's
        # measured gain, and no margin separates them that way round.
        tuned = fit_routes.tune_margins(fits, calls, summaries)
        self.assertEqual(tuned[1].gain_margin, float("inf"))
        self.assertEqual(
            sum(fit_routes.regrets_of(tuned, calls, summaries)), 10100.0 / 9000.0 - 1.0
        )

        # Swap which gain is real: the large predicted gain is measured, the small one is not,
        # and the margin separates the two calls.
        calls = {
            ("small_gain", 1): {"per_job": 200.0, "fused": 100.0},
            ("big_gain", 1): {"per_job": 5000.0, "fused": 10100.0},
        }
        tuned = fit_routes.tune_margins(fits, calls, summaries)
        self.assertEqual(fit_routes.regrets_of(tuned, calls, summaries), [0.0, 0.0])

    def test_end_to_end_regret_not_underreported_when_capture_runs_empty(self) -> None:
        # Build an export where capture `run_job_coverage` is null on every call,
        # `strided_runs` is timed on every call, and on one call `strided_runs`
        # is predicted faster (matching the other calls) while actually slower
        # than `per_job` by >100%. The old code gated on `run_coverage > 0.0`,
        # refused to predict `strided_runs`, fell back to `per_job`, and
        # underreported regret on that call as 0%.
        calls = []
        rows = []
        specs = [
            # Three calls where strided_runs is much faster than per_job -> fitter
            # learns strided_runs is faster for this work regime.
            ("fast_1", 1000, 1000.0, 2000.0, 100.0),
            ("fast_2", 2000, 2000.0, 4000.0, 200.0),
            ("fast_3", 4000, 4000.0, 8000.0, 400.0),
            # One outlier call where strided_runs is actually 3x slower than per_job,
            # though the fitted model predicts strided_runs to win.
            ("bad_sr", 1500, 500.0, 3000.0, 1500.0),
        ]
        for cid, work, pj_ns, fused_ns, sr_ns in specs:
            calls.append(
                {
                    "call_id": cid,
                    "dtype": "float64",
                    "multiplicity": 1,
                    "jobs": 4,
                    "distinct_geometries": 1,
                    "work": work,
                    "largest_job_share": 0.25,
                    "run_job_coverage": None,
                }
            )
            for j in range(4):
                rows.append(
                    {
                        "kind": "job",
                        "call_id": cid,
                        "job": j,
                        "m": 5,
                        "n": 5,
                        "k": work // 100,
                    }
                )
            for route, ns in (("per_job", pj_ns), ("fused", fused_ns), ("strided_runs", sr_ns)):
                rows.append(
                    {
                        "kind": "call",
                        "dtype": "float64",
                        "call_id": cid,
                        "width": 1,
                        "route": route,
                        "measured_ns": ns,
                    }
                )

        doc = {
            "format": fit_routes.EXPECTED_FORMAT,
            "metadata": {
                "campaign_commit": "test",
                "host_class": "test-host",
                "captures": [{"stem": "cap0", "sha256": "0" * 64}],
                "calls": calls,
            },
            "rows": rows,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = Path(tmpdir) / "export.json"
            export_path.write_text(json.dumps(doc), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = fit_routes.main(
                    [
                        "--vendor",
                        "TestVendor",
                        "--family",
                        "6",
                        "--model",
                        "99",
                        "--cpus",
                        "16",
                        "--host-mhz",
                        "3200",
                        "--nproc",
                        "16",
                        "--default-width",
                        "1",
                        str(export_path),
                    ]
                )
            emit_buf = io.StringIO()
            with contextlib.redirect_stdout(emit_buf):
                emit_rc = fit_routes.main(
                    [
                        "--vendor",
                        "TestVendor",
                        "--family",
                        "6",
                        "--model",
                        "99",
                        "--cpus",
                        "16",
                        "--host-mhz",
                        "3200",
                        "--nproc",
                        "16",
                        "--default-width",
                        "1",
                        "--emit-rust",
                        str(export_path),
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertEqual(emit_rc, 0)
        out = buf.getvalue()
        emitted = emit_buf.getvalue()
        self.assertIn(
            "provenance: host=test-host cpu_mhz=3200 nproc=16 corpus_digest=",
            out,
            out,
        )
        # `bad_sr` must be predicted as `strided_runs` and reported as >10%
        # regret (200%), NOT masked by `run_job_coverage: None`; the
        # forced-route rows timed ok are the eligibility signal.
        self.assertIn("over_10pct=1", out, out)
        self.assertIn(
            "call=bad_sr w=1 auto=strided_runs(1500.0ns) best=per_job(500.0ns) "
            "regret=200.0% eligible=fused,strided_runs",
            out,
        )
        self.assertIn("cpu_mhz: 3200,", emitted)
        self.assertIn("nproc: 16,", emitted)
        self.assertIn("fitted_widths: &[1],", emitted)

    def test_absent_forced_route_omitted_from_eligible_and_selection(self) -> None:
        # Three calls with all routes where strided_runs is fastest and fused
        # is second fastest, plus two calls where one forced route has no ok
        # timed row (strided_runs omitted on `no_sr`, fused has measured_ns=None
        # on `no_fused`). Absence only means no ok timed row for that route at
        # this call/width; Auto must not pick the absent route and `eligible=`
        # must list only the forced routes with an ok timed row.
        calls = []
        rows = []
        specs = [
            ("train_1", 1000, 1000.0, 300.0, 100.0),
            ("train_2", 2000, 2000.0, 600.0, 200.0),
            ("train_3", 4000, 4000.0, 1200.0, 400.0),
            # `strided_runs` has no ok row: Auto falls back from strided_runs
            # (predicted fastest) to fused, which is actually 3x slower than
            # per_job (200% regret), and eligible lists only `fused`.
            ("no_sr", 1500, 500.0, 1500.0, None),
            # `fused` has measured_ns=None (ignored by load_exports): Auto
            # picks strided_runs, which is actually 2.4x slower than per_job
            # (140% regret), and eligible lists only `strided_runs`.
            ("no_fused", 1500, 500.0, None, 1200.0),
        ]
        for cid, work, pj_ns, fused_ns, sr_ns in specs:
            calls.append(
                {
                    "call_id": cid,
                    "dtype": "float64",
                    "multiplicity": 1,
                    "jobs": 4,
                    "distinct_geometries": 1,
                    "work": work,
                    "largest_job_share": 0.25,
                    "run_job_coverage": None,
                }
            )
            for j in range(4):
                rows.append(
                    {
                        "kind": "job",
                        "call_id": cid,
                        "job": j,
                        "m": 5,
                        "n": 5,
                        "k": work // 100,
                    }
                )
            rows.append(
                {
                    "kind": "call",
                    "dtype": "float64",
                    "call_id": cid,
                    "width": 1,
                    "route": "per_job",
                    "measured_ns": pj_ns,
                }
            )
            if fused_ns is not None or cid == "no_fused":
                rows.append(
                    {
                        "kind": "call",
                        "dtype": "float64",
                        "call_id": cid,
                        "width": 1,
                        "route": "fused",
                        "measured_ns": fused_ns,
                    }
                )
            if sr_ns is not None:
                rows.append(
                    {
                        "kind": "call",
                        "dtype": "float64",
                        "call_id": cid,
                        "width": 1,
                        "route": "strided_runs",
                        "measured_ns": sr_ns,
                    }
                )

        doc = {
            "format": fit_routes.EXPECTED_FORMAT,
            "metadata": {
                "campaign_commit": "test",
                "host_class": "test-host",
                "captures": [{"stem": "cap0", "sha256": "0" * 64}],
                "calls": calls,
            },
            "rows": rows,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = Path(tmpdir) / "export.json"
            export_path.write_text(json.dumps(doc), encoding="utf-8")
            buf = io.StringIO()
            # Margin tuning would learn to avoid both losing routes; this test
            # is about eligibility, so keep the timing fit's margins.
            untuned = mock.patch.object(fit_routes, "tune_margins", lambda fits, *_: fits)
            with untuned, contextlib.redirect_stdout(buf):
                rc = fit_routes.main(
                    [
                        "--vendor",
                        "TestVendor",
                        "--family",
                        "6",
                        "--model",
                        "99",
                        "--cpus",
                        "16",
                        "--host-mhz",
                        "3200",
                        "--nproc",
                        "16",
                        "--default-width",
                        "1",
                        str(export_path),
                    ]
                )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("over_10pct=2", out, out)
        self.assertIn(
            "call=no_sr w=1 auto=fused(1500.0ns) best=per_job(500.0ns) "
            "regret=200.0% eligible=fused\n",
            out,
        )
        self.assertIn(
            "call=no_fused w=1 auto=strided_runs(1200.0ns) best=per_job(500.0ns) "
            "regret=140.0% eligible=strided_runs\n",
            out,
        )

    def test_rejects_missing_non_positive_or_mismatched_host_provenance(self) -> None:
        base_prefix = [
            "--vendor",
            "TestVendor",
            "--family",
            "6",
            "--model",
            "99",
            "--cpus",
            "16",
        ]
        # Missing --host-mhz or --nproc must fail argument parsing.
        for missing_argv in (
            [*base_prefix, "--nproc", "16", "unused.json"],
            [*base_prefix, "--host-mhz", "3200", "unused.json"],
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                fit_routes.main(missing_argv)
            self.assertEqual(cm.exception.code, 2)

        # Non-positive --host-mhz or --nproc must be rejected.
        for bad_mhz, bad_nproc in (("0", "16"), ("-3200", "16"), ("3200", "0"), ("3200", "-16")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = fit_routes.main(
                    [
                        *base_prefix,
                        "--host-mhz",
                        bad_mhz,
                        "--nproc",
                        bad_nproc,
                        "unused.json",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("positive", err.getvalue())

        # --nproc must equal --cpus.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = fit_routes.main(
                [
                    *base_prefix,
                    "--host-mhz",
                    "3200",
                    "--nproc",
                    "32",
                    "unused.json",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("--nproc (32) must equal --cpus (16)", err.getvalue())

    def test_emit_rust_includes_sorted_fitted_widths(self) -> None:
        calls = [
            {
                "call_id": "c0",
                "dtype": "float64",
                "multiplicity": 1,
                "jobs": 4,
                "distinct_geometries": 1,
                "work": 1000,
                "largest_job_share": 0.25,
                "run_job_coverage": None,
            }
        ]
        rows = [
            {"kind": "job", "call_id": "c0", "job": j, "m": 5, "n": 5, "k": 10}
            for j in range(4)
        ]
        # Deliberately unsorted widths (8, 1, 4) with both per_job and fused,
        # plus width 16 with only per_job (must not be listed as fitted).
        for width in (8, 1, 4):
            rows.append(
                {
                    "kind": "call",
                    "dtype": "float64",
                    "call_id": "c0",
                    "width": width,
                    "route": "per_job",
                    "measured_ns": 1000.0 / width,
                }
            )
            rows.append(
                {
                    "kind": "call",
                    "dtype": "float64",
                    "call_id": "c0",
                    "width": width,
                    "route": "fused",
                    "measured_ns": 1200.0 / width,
                }
            )
        rows.append(
            {
                "kind": "call",
                "dtype": "float64",
                "call_id": "c0",
                "width": 16,
                "route": "per_job",
                "measured_ns": 100.0,
            }
        )

        doc = {
            "format": fit_routes.EXPECTED_FORMAT,
            "metadata": {
                "campaign_commit": "test",
                "host_class": "test-host",
                "captures": [{"stem": "cap0", "sha256": "0" * 64}],
                "calls": calls,
            },
            "rows": rows,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = Path(tmpdir) / "export.json"
            export_path.write_text(json.dumps(doc), encoding="utf-8")
            emit_buf = io.StringIO()
            with contextlib.redirect_stdout(emit_buf):
                rc = fit_routes.main(
                    [
                        "--vendor",
                        "TestVendor",
                        "--family",
                        "6",
                        "--model",
                        "99",
                        "--cpus",
                        "16",
                        "--host-mhz",
                        "3200",
                        "--nproc",
                        "16",
                        "--default-width",
                        "1",
                        "--emit-rust",
                        str(export_path),
                    ]
                )
        self.assertEqual(rc, 0)
        emitted = emit_buf.getvalue()
        self.assertIn("default_width: 1,\n        fitted_widths: &[1, 4, 8],", emitted)

    def test_disjoint_widths_skip_emitting_row(self) -> None:
        calls = [
            {
                "call_id": "c0",
                "dtype": "float64",
                "multiplicity": 1,
                "jobs": 4,
                "distinct_geometries": 1,
                "work": 1000,
                "largest_job_share": 0.25,
                "run_job_coverage": None,
            }
        ]
        rows = [
            {"kind": "job", "call_id": "c0", "job": j, "m": 5, "n": 5, "k": 10}
            for j in range(4)
        ]
        # per_job is timed only at width 1, fused only at width 4: no width has
        # a comparable route pair, so no row may be emitted.
        rows.append(
            {
                "kind": "call",
                "dtype": "float64",
                "call_id": "c0",
                "width": 1,
                "route": "per_job",
                "measured_ns": 1000.0,
            }
        )
        rows.append(
            {
                "kind": "call",
                "dtype": "float64",
                "call_id": "c0",
                "width": 4,
                "route": "fused",
                "measured_ns": 300.0,
            }
        )

        doc = {
            "format": fit_routes.EXPECTED_FORMAT,
            "metadata": {
                "campaign_commit": "test",
                "host_class": "test-host",
                "captures": [{"stem": "cap0", "sha256": "0" * 64}],
                "calls": calls,
            },
            "rows": rows,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = Path(tmpdir) / "export.json"
            export_path.write_text(json.dumps(doc), encoding="utf-8")
            emit_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(emit_buf), contextlib.redirect_stderr(err_buf):
                rc = fit_routes.main(
                    [
                        "--vendor",
                        "TestVendor",
                        "--family",
                        "6",
                        "--model",
                        "99",
                        "--cpus",
                        "16",
                        "--host-mhz",
                        "3200",
                        "--nproc",
                        "16",
                        "--default-width",
                        "1",
                        "--emit-rust",
                        str(export_path),
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertNotIn("RouteTableRow {", emit_buf.getvalue())
        self.assertIn("skipping float64: no width has both per_job and another route", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
