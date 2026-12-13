"""The six comparison reads of models (``client.evals.model_table``, ``model_diff``,
``model_effects``, ``model_seeds``, ``model_progress`` and ``model_best``): each call's route and
query, how an answer is read (scored and reported results apart, warnings, the scan and the gaps as
sent, no difference or interval made up), and the checks that happen before a request, sync and
async. The fixtures have the shape of ``database/crates/lbb-api/src/eval_model_compare.rs``; their
values are synthetic."""

from __future__ import annotations

import copy
import inspect
import json
import unittest
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbCapabilityError, LbbClient, LbbError, models
from lbb import model_comparison as mine
from lbb._client_base import _EvalsNamespace
from lbb.model_comparison import (
    MODEL_COMPARISON_CAPABILITY,
    MODEL_COMPARISON_DIRECTION_CAPABILITY,
    MODEL_TABLE_COLUMNS_MAX,
    EvalBestEntry,
    EvalCompareDirection,
    EvalCompareVerdict,
    EvalCompareWarningCode,
    EvalIntervalMethod,
    EvalModelBest,
    EvalModelDiff,
    EvalModelEffects,
    EvalModelProgressSeries,
    EvalModelSeeds,
    EvalModelTable,
    EvalResultKind,
)

from test_client import capturing_transport  # isort: skip

M1 = "mdl_51f9339358200b9c4a8c04f5"
M2 = "mdl_a3c0d9e871b24f56a7e1c308"
SCORED_COL = "col_0b6f3c1a9d2e4f7a8c5d1e02"
REPORTED_COL = "col_c41d9e2f7a05b3861d4e7f90"
SINGLE_SEED = {
    "code": "single_seed",
    "detail": "each side has one seed with a result on this column and no re-run",
}

SCAN_COMPLETE = {
    "complete": True,
    "models": {"total": 2, "read": 2, "skipped": 0},
    "experiments": {"total": 1, "read": 1, "skipped": 0},
    "reports": {"total": 1, "read": 1, "skipped": 0},
    "arms": {"total": 2, "read": 2, "skipped": 0},
}
# A read that reached a bound: its figures are those of the part that was read.
SCAN_PARTIAL = {
    "complete": False,
    "models": {"total": 800, "read": 500, "skipped": 0},
    "experiments": {"total": 9, "read": 9, "skipped": 0},
    "reports": {"total": 2, "read": 1, "skipped": 1},
    "arms": {"total": 11, "read": 2, "skipped": 9},
    "arms_not_joined": {"no_evidence": 1, "no_model": 8},
    "limits": [{"what": "models", "limit": 500, "total": 800}],
}

SCORED = {
    "key": SCORED_COL,
    "kind": "scored",
    "metric": "f1",
    "label": "all",
    "task": "detect",
    "test": {"name": "symbols-test", "dataset": "ds_7f3a", "examples": 609},
    "scorer": {"name": "box_f1", "version": "b1", "params": {"iou": "0.3"}},
    "models": 2,
}
REPORTED = {
    "key": REPORTED_COL,
    "kind": "reported",
    "metric": "f1_10mm_from_text",
    "label": "dims",
    "test": {"name": "clean-set-160", "reference": "v2b", "examples": 160},
    "scorer": {"name": "f1_10mm_from_text", "version": "metrics.py@a396bdeef"},
    "models": 1,
}
MODEL_A = {
    "id": M1,
    "name": "rf-detr-s1",
    "source": "trained",
    "status": "done",
    "created": "2026-12-10T08:12:41Z",
    "base": {"name": "rf-detr-large"},
    "seed": 1,
}
MODEL_B = {
    **MODEL_A,
    "id": M2,
    "name": "rf-detr-s2",
    "created": "2026-12-11T09:40:02Z",
    "seed": 2,
    "seed_group": {"key": "group-1", "size": 2},
}
SCORED_DELTA = {
    "column": SCORED_COL,
    "a": M2,
    "b": M1,
    "a_value": 0.975,
    "b_value": 0.9798,
    "value": -0.0048,
    "interval": {
        "low": -0.0101,
        "high": 0.0004,
        "method": "paired_bootstrap",
        "draws": 1000,
        "units": 609,
    },
    "verdict": "not_distinguishable",
    "warnings": [SINGLE_SEED],
}
# A difference between two reported results: no paired interval of LBB's own.
REPORTED_DELTA = {
    "column": REPORTED_COL,
    "a": M2,
    "b": M1,
    "a_value": 0.81,
    "b_value": 0.676,
    "value": 0.134,
    "interval_missing": "reported",
    "verdict": "no_paired_interval",
    "warnings": [{"code": "reported_only", "detail": "both results are stated numbers"}, SINGLE_SEED],
}
SCORED_CELL = {
    "column": SCORED_COL,
    "model": M2,
    "value": 0.975,
    "figures": {"precision": 0.9812, "recall": 0.9689, "tp": 1873, "fp": 36, "fn": 60},
    "overlap": 0,
    "evidence": {
        "basis": "same_pod_evaluation",
        "experiment": "exp_0f12",
        "arm": "rf-detr-s2",
        "predictions": "e3b0c442",
        "at": "2026-12-11T10:31:09Z",
    },
    "runs": 1,
    "vs_baseline": SCORED_DELTA,
}
REPORTED_CELL = {
    "column": REPORTED_COL,
    "model": M2,
    "value": 0.929,
    "stated_ci": [0.921, 0.937],
    "evidence": {
        "basis": "reported",
        "at": "2026-12-10T21:04:00Z",
        "by": "key:k_01",
        "location": "R26 line",
    },
    "runs": 1,
}
TABLE = {
    "object": "eval_model_table",
    "columns": [SCORED, REPORTED],
    "columns_total": 2,
    "param_columns": ["lr"],
    "baseline": MODEL_A,
    "rows": [
        {
            "model": MODEL_B,
            "params": {"lr": "0.0001"},
            "cells": [SCORED_CELL, REPORTED_CELL],
            "gaps": [{"column": "col_aaaa", "reason": "predictions_deleted"}],
        }
    ],
    "total": 4,
    "has_more": True,
    "next_cursor": f"c:1781171402000000:{M2}",
    "scan": SCAN_PARTIAL,
}
DIFF = {
    "object": "eval_model_diff",
    "a": MODEL_B,
    "b": MODEL_A,
    "families": [
        {
            "family": "seed",
            "counted": True,
            "differs": True,
            "changes": [{"item": "seed", "a": "2", "b": "1"}],
        },
        {"family": "data", "counted": True, "differs": False, "same": ["symbols-train"]},
        {"family": "base", "counted": True, "unknown_for": [M1]},
    ],
    "families_differing": ["seed"],
    "declared_control": False,
    "columns": [SCORED, REPORTED],
    "results": [
        {
            "column": SCORED_COL,
            "a": SCORED_CELL,
            "b": {**SCORED_CELL, "model": M1, "value": 0.9798, "vs_baseline": None},
            "delta": SCORED_DELTA,
        },
        {
            "column": REPORTED_COL,
            "a": REPORTED_CELL,
            "b": {**REPORTED_CELL, "model": M1, "value": 0.676},
            "delta": REPORTED_DELTA,
            "warnings": REPORTED_DELTA["warnings"],
        },
    ],
    "not_comparable": [
        {
            "a": "col_x1",
            "b": "col_y2",
            "warnings": [{"code": "different_scorer", "detail": "the scorer versions differ"}],
        }
    ],
    "only_a": ["col_only_a"],
    "scan": SCAN_COMPLETE,
}
EFFECTS = {
    "object": "eval_model_effects",
    "columns": [REPORTED],
    "models": [MODEL_A, MODEL_B],
    "groups": [
        {
            "family": "params",
            "pairs": [
                {"basis": "one_factor", "families": ["params"], "a": M2, "b": M1, "delta": REPORTED_DELTA}
            ],
        }
    ],
    "pairs_total": 3,
    "scan": SCAN_COMPLETE,
}
SEEDS = {
    "object": "eval_model_seeds",
    "status": "group",
    "model": MODEL_B,
    "members": [MODEL_A, MODEL_B],
    "columns": [SCORED],
    "bands": [
        {
            "column": SCORED_COL,
            "seeds": {"source": "seeds", "n": 2, "min": 0.975, "max": 0.9798, "spread": 0.0048},
            "values": [{"model": M1, "value": 0.9798}, {"model": M2, "value": 0.975}],
        }
    ],
    "scan": SCAN_COMPLETE,
}
PROGRESS = {
    "object": "eval_model_progress",
    "column": SCORED,
    "color_by": "method",
    "colors": ["fine-tune"],
    "points": [
        {
            "model": M1,
            "name": "rf-detr-s1",
            "at": "2026-12-10T08:12:41Z",
            "value": 0.9798,
            "color": "fine-tune",
            "decision": "keep",
            "best_so_far": True,
            "kind": "scored",
        },
        {
            "model": M2,
            "name": "rf-detr-s2",
            "at": "2026-12-11T09:40:02Z",
            "value": 0.975,
            "color": "fine-tune",
            "best_so_far": False,
            "kind": "scored",
        },
    ],
    "scan": SCAN_COMPLETE,
}
BEST = {
    "object": "eval_model_best",
    "columns": [SCORED],
    "models": [MODEL_A, MODEL_B],
    "best": [
        {
            "column": SCORED_COL,
            "best": {**SCORED_CELL, "model": M1, "value": 0.9798, "vs_baseline": None},
            "candidates": 3,
            "tied": [{"model": M2, "value": 0.975, "delta": SCORED_DELTA}],
            "unresolved": [
                {
                    "model": "mdl_77",
                    "value": 0.9,
                    "delta": {
                        **REPORTED_DELTA,
                        "column": SCORED_COL,
                        "warnings": [{"code": "incomplete", "detail": "predictions deleted"}],
                    },
                }
            ],
        }
    ],
    "scan": SCAN_COMPLETE,
}


def params_of(request: httpx.Request) -> dict[str, str]:
    """The query of a request without the ``graph`` the client adds."""
    return {key: value for key, value in request.url.params.items() if key != "graph"}


def client_with(seen: list[httpx.Request], *answers: dict[str, Any]) -> LbbClient:
    return LbbClient("http://h", graph="g", transport=capturing_transport(seen, list(answers)))


class ModelTableTests(unittest.TestCase):
    def test_it_sends_only_what_is_set_as_the_route_names_it(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": TABLE}) as client:
            page = client.evals.model_table(
                source="trained",
                status="done",
                method="lora",
                base_family="qwen3-vl",
                tag="window",
                decision="none",
                group="D",
                used="ds_7f3a",
                created_from="2026-12-01",
                created_to="2026-12-12T00:00:00Z",
                param="lr=0.0001",
                baseline="rf-detr-s1",
                column=[SCORED_COL, REPORTED_COL],
                columns=5,
                kind="scored",
                group_by="param:lr",
                sort="name",
                limit=2,
                cursor="c:1:x",
            )
        self.assertIsInstance(page, EvalModelTable)
        (request,) = seen
        self.assertEqual((request.method, request.url.path), ("GET", "/v1/evals/models/table"))
        self.assertEqual(request.content, b"")
        self.assertEqual(request.url.params["graph"], "g")
        self.assertEqual(
            params_of(request),
            {
                "source": "trained",
                "status": "done",
                "method": "lora",
                "base_family": "qwen3-vl",
                "tag": "window",
                "decision": "none",
                "group": "D",
                "used": "ds_7f3a",
                "created_from": "2026-12-01",
                "created_to": "2026-12-12T00:00:00Z",
                "param": "lr=0.0001",
                "baseline": "rf-detr-s1",
                "column": f"{SCORED_COL},{REPORTED_COL}",
                "columns": "5",
                "kind": "scored",
                "group_by": "param:lr",
                "sort": "name",
                "limit": "2",
                "cursor": "c:1:x",
            },
        )

    def test_no_argument_sends_no_filter(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": TABLE}) as client:
            client.evals.model_table()
        self.assertEqual(params_of(seen[0]), {})

    def test_a_single_column_key_goes_as_it_is(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": TABLE}) as client:
            client.evals.model_table(column=SCORED_COL)
        self.assertEqual(params_of(seen[0]), {"column": SCORED_COL})

    def test_more_than_fifty_column_keys_are_refused_before_a_request(self) -> None:
        seen: list[httpx.Request] = []
        keys = [f"col_{i}" for i in range(MODEL_TABLE_COLUMNS_MAX + 1)]
        with client_with(seen, {"json": TABLE}) as client:
            with self.assertRaises(ValueError):
                client.evals.model_table(column=keys)
            self.assertEqual(seen, [])
            client.evals.model_table(column=keys[:MODEL_TABLE_COLUMNS_MAX])
        self.assertEqual(len(seen), 1)

    def test_scored_and_reported_cells_stay_apart_and_the_scan_is_as_sent(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": TABLE}) as client:
            page = client.evals.model_table(baseline=M1)
        self.assertEqual([c.kind for c in page.columns], [EvalResultKind.scored, "reported"])
        self.assertEqual(page.columns[0].kind, "scored")
        row = page.rows[0]
        scored, reported = row.cells
        # The scored cell has LBB's paired interval; the reported cell has the interval the caller
        # stated and no difference of its own.
        assert scored.vs_baseline is not None and scored.vs_baseline.interval is not None
        self.assertEqual(scored.vs_baseline.interval.method, EvalIntervalMethod.paired_bootstrap)
        self.assertEqual(scored.vs_baseline.verdict, EvalCompareVerdict.not_distinguishable)
        self.assertEqual([w.code for w in scored.vs_baseline.warnings or []], ["single_seed"])
        self.assertIsNone(reported.vs_baseline)
        self.assertEqual(reported.stated_ci, [0.921, 0.937])
        self.assertEqual(reported.evidence.basis, "reported")
        self.assertEqual(scored.evidence.basis, "same_pod_evaluation")
        assert scored.figures is not None
        self.assertEqual((scored.figures.tp, scored.figures.fp, scored.figures.fn), (1873, 36, 60))
        assert row.gaps is not None
        self.assertEqual((row.gaps[0].column, row.gaps[0].reason), ("col_aaaa", "predictions_deleted"))
        # A read that reached a bound says so, and nothing calls it whole.
        self.assertFalse(page.scan.complete)
        assert page.scan.limits is not None
        self.assertEqual((page.scan.limits[0].what, page.scan.limits[0].total), ("models", 800))
        self.assertEqual(page.scan.arms_not_joined, {"no_evidence": 1, "no_model": 8})
        self.assertTrue(page.has_more)
        self.assertEqual(page.next_cursor, TABLE["next_cursor"])

    def test_a_value_a_newer_server_adds_is_kept(self) -> None:
        body = copy.deepcopy(TABLE)
        body["rows"][0]["cells"][0]["evidence"]["basis"] = "a_new_basis"
        body["rows"][0]["cells"][0]["vs_baseline"]["verdict"] = "a_new_verdict"
        body["rows"][0]["new_field"] = {"x": 1}
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": body}) as client:
            page = client.evals.model_table()
        cell = page.rows[0].cells[0]
        self.assertEqual(cell.evidence.basis, "a_new_basis")
        assert cell.vs_baseline is not None
        self.assertEqual(cell.vs_baseline.verdict, "a_new_verdict")
        self.assertEqual(page.rows[0].model_extra, {"new_field": {"x": 1}})

    def test_pages_follow_next_cursor_and_stop_at_the_last_one(self) -> None:
        last = {**TABLE, "has_more": False, "next_cursor": None, "scan": SCAN_COMPLETE}
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": TABLE}, {"json": last}) as client:
            pages = list(client.evals.model_table_pages(limit=1, kind="scored"))
        self.assertEqual(len(pages), 2)
        self.assertFalse(pages[0].scan.complete)
        self.assertTrue(pages[1].scan.complete)
        self.assertNotIn("cursor", params_of(seen[0]))
        self.assertEqual(params_of(seen[1])["cursor"], TABLE["next_cursor"])
        self.assertEqual((params_of(seen[1])["kind"], params_of(seen[1])["limit"]), ("scored", "1"))

    def test_pages_stop_when_a_page_says_more_but_has_no_cursor(self) -> None:
        stuck = {**TABLE, "has_more": True, "next_cursor": None}
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": stuck}) as client:
            pages = list(client.evals.model_table_pages(cursor="c:5:y"))
        self.assertEqual(len(pages), 1)
        self.assertEqual(params_of(seen[0]), {"cursor": "c:5:y"})


class ModelDiffTests(unittest.TestCase):
    def test_it_sends_a_and_b_and_reads_the_pair(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": DIFF}) as client:
            diff = client.evals.model_diff("rf-detr-s2", M1)
        self.assertIsInstance(diff, EvalModelDiff)
        (request,) = seen
        self.assertEqual((request.method, request.url.path), ("GET", "/v1/evals/models/diff"))
        self.assertEqual(params_of(request), {"a": "rf-detr-s2", "b": M1})
        self.assertEqual(diff.families_differing, ["seed"])
        self.assertFalse(diff.declared_control)
        self.assertEqual(diff.families[0].changes[0].a, "2")  # type: ignore[index]
        # A family whose value a model does not know has no `differs`.
        self.assertIsNone(diff.families[2].differs)
        self.assertEqual(diff.families[2].unknown_for, [M1])
        scored, reported = diff.results
        assert scored.delta is not None and reported.delta is not None
        self.assertEqual(scored.delta.interval.method, "paired_bootstrap")  # type: ignore[union-attr]
        # The reported pair has no paired interval and says why; the client adds none.
        self.assertIsNone(reported.delta.interval)
        self.assertEqual(reported.delta.interval_missing, "reported")
        self.assertEqual(reported.delta.verdict, EvalCompareVerdict.no_paired_interval)
        # A pair that cannot share a difference stays in not_comparable with its warning.
        assert diff.not_comparable is not None
        self.assertEqual(diff.not_comparable[0].warnings[0].code, "different_scorer")  # type: ignore[index]
        self.assertEqual((diff.only_a, diff.only_b), (["col_only_a"], None))

    def test_both_models_are_needed_and_nothing_is_sent_without_them(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen) as client:
            for a, b in (("", M1), (M1, "  ")):
                with self.assertRaises(ValueError):
                    client.evals.model_diff(a, b)
        self.assertEqual(seen, [])

    def test_a_model_the_graph_does_not_have_raises_404(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {"error": {"type": "not_found", "code": "not_found", "message": "no model nope"}}
        with client_with(seen, {"status": 404, "json": refusal}) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.model_diff("nope", M1)
        self.assertEqual(raised.exception.status_code, 404)


class ModelEffectsSeedsProgressBestTests(unittest.TestCase):
    def test_effects_send_the_selector_family_and_limit(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": EFFECTS}) as client:
            effects = client.evals.model_effects(
                metric="f1", label="window", test="clean-set-160", kind="reported", family="params", limit=10
            )
        self.assertIsInstance(effects, EvalModelEffects)
        (request,) = seen
        self.assertEqual((request.method, request.url.path), ("GET", "/v1/evals/models/effects"))
        self.assertEqual(
            params_of(request),
            {
                "metric": "f1",
                "label": "window",
                "test": "clean-set-160",
                "kind": "reported",
                "family": "params",
                "limit": "10",
            },
        )
        # More pairs matched than were listed: the count is the server's.
        self.assertEqual(effects.pairs_total, 3)
        pair = effects.groups[0].pairs[0]
        self.assertEqual(pair.basis, "one_factor")
        self.assertIsNone(pair.delta.interval)
        self.assertEqual([w.code for w in pair.delta.warnings or []], ["reported_only", "single_seed"])

    def test_effects_with_a_column_key_send_that_key_only(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": EFFECTS}) as client:
            client.evals.model_effects(column=REPORTED_COL)
        self.assertEqual(params_of(seen[0]), {"column": REPORTED_COL})

    def test_seeds_send_the_model_as_id_with_the_selector(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": SEEDS}) as client:
            seeds = client.evals.model_seeds("rf-detr-s2", column=SCORED_COL, kind="scored")
        self.assertIsInstance(seeds, EvalModelSeeds)
        (request,) = seen
        self.assertEqual((request.method, request.url.path), ("GET", "/v1/evals/models/seeds"))
        self.assertEqual(
            params_of(request), {"id": "rf-detr-s2", "column": SCORED_COL, "kind": "scored"}
        )
        self.assertEqual(seeds.status, "group")
        assert seeds.bands[0].seeds is not None
        self.assertEqual(seeds.bands[0].seeds.spread, 0.0048)
        self.assertIsNone(seeds.bands[0].reruns)

    def test_seeds_read_a_model_with_no_group_as_the_server_says(self) -> None:
        body = {
            **SEEDS,
            "status": "unknown_factors",
            "members": [MODEL_A],
            "bands": [],
            "warnings": [{"code": "single_seed", "detail": "no band exists"}],
        }
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": body}) as client:
            seeds = client.evals.model_seeds(M1)
            with self.assertRaises(ValueError):
                client.evals.model_seeds("")
        self.assertEqual(seeds.status, "unknown_factors")
        self.assertEqual(seeds.bands, [])
        self.assertEqual(len(seen), 1)

    def test_progress_sends_the_selector_and_color_by(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": PROGRESS}) as client:
            series = client.evals.model_progress(column=SCORED_COL, color_by="base_family")
        self.assertIsInstance(series, EvalModelProgressSeries)
        (request,) = seen
        self.assertEqual((request.method, request.url.path), ("GET", "/v1/evals/models/progress"))
        self.assertEqual(params_of(request), {"column": SCORED_COL, "color_by": "base_family"})
        self.assertEqual([p.best_so_far for p in series.points], [True, False])
        # `status` and `decision` are the generated enums, as `get_model` has them.
        self.assertEqual(models.EvalModelDecision(series.points[0].decision), models.EvalModelDecision.keep)
        self.assertIsNone(series.points[1].decision)
        self.assertEqual(series.points[0].kind, EvalResultKind.scored)

    def test_progress_passes_the_400_of_a_selector_that_names_no_single_column(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {
            "error": {
                "type": "invalid_request",
                "code": "invalid_request",
                "param": "column",
                "message": "the selector matches 2 columns: col_a, col_b",
            }
        }
        with client_with(seen, {"status": 400, "json": refusal}) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.model_progress(metric="f1")
        error = raised.exception
        self.assertEqual((error.status_code, error.code, error.param), (400, "invalid_request", "column"))
        self.assertIn("col_a, col_b", str(error))

    def test_best_keeps_the_ties_apart_from_the_models_with_no_interval(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": BEST}) as client:
            best = client.evals.model_best(metric="f1", kind="scored")
        self.assertIsInstance(best, EvalModelBest)
        (request,) = seen
        self.assertEqual((request.method, request.url.path), ("GET", "/v1/evals/models/best"))
        self.assertEqual(params_of(request), {"metric": "f1", "kind": "scored"})
        entry = best.best[0]
        self.assertIsInstance(entry, EvalBestEntry)
        assert entry.tied is not None and entry.unresolved is not None
        assert entry.tied[0].delta.interval is not None
        self.assertEqual(entry.tied[0].delta.interval.method, "paired_bootstrap")
        self.assertIsNone(entry.unresolved[0].delta.interval)
        self.assertEqual(entry.unresolved[0].delta.verdict, "no_paired_interval")
        self.assertEqual(entry.candidates, 3)

    def test_empty_ties_are_as_the_server_sent_them(self) -> None:
        body = {**BEST, "best": [{"column": SCORED_COL, "best": SCORED_CELL, "candidates": 1}]}
        seen: list[httpx.Request] = []
        with client_with(seen, {"json": body}) as client:
            best = client.evals.model_best()
        self.assertIsNone(best.best[0].tied)
        self.assertIsNone(best.best[0].unresolved)
        self.assertEqual(params_of(seen[0]), {})

    def test_every_read_is_a_get_with_no_body_in_the_graph_of_the_client(self) -> None:
        seen: list[httpx.Request] = []
        answers = [
            {"json": TABLE},
            {"json": DIFF},
            {"json": EFFECTS},
            {"json": SEEDS},
            {"json": PROGRESS},
            {"json": BEST},
        ]
        with client_with(seen, *answers) as client:
            client.evals.model_table()
            client.evals.model_diff("a", "b")
            client.evals.model_effects()
            client.evals.model_seeds("a")
            client.evals.model_progress(column=SCORED_COL)
            client.evals.model_best()
        self.assertEqual(
            [(r.method, r.url.path) for r in seen],
            [
                ("GET", "/v1/evals/models/table"),
                ("GET", "/v1/evals/models/diff"),
                ("GET", "/v1/evals/models/effects"),
                ("GET", "/v1/evals/models/seeds"),
                ("GET", "/v1/evals/models/progress"),
                ("GET", "/v1/evals/models/best"),
            ],
        )
        for request in seen:
            self.assertEqual(request.content, b"")
            self.assertEqual(request.url.params["graph"], "g")

    def test_a_503_read_timeout_is_raised_for_the_caller_to_retry(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {"error": {"type": "api_error", "code": "read_timeout", "message": "timed out"}}
        transport = capturing_transport(seen, {"status": 503, "json": refusal})
        with LbbClient("http://h", max_retries=0, transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.model_best()
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(len(seen), 1)


VERSION = {"capabilities": ["model_comparison_reads_v1", "model_comparison_direction_v1"]}
LOWER = {"column": REPORTED_COL, "direction": "lower"}
LOWER_PROGRESS = {
    **PROGRESS,
    "column": REPORTED,
    "direction": "lower",
    "points": [
        {**point, "kind": "reported", "value": value, "best_so_far": True}
        for point, value in zip(PROGRESS["points"], [8, 3], strict=True)
    ],
}
LOWER_DELTA = {
    **REPORTED_DELTA,
    "a_value": 3,
    "b_value": 8,
    "value": -5,
    "interval_missing": None,
    "interval": {"low": -6, "high": 0, "method": "stated"},
}
LOWER_EFFECTS = {
    **EFFECTS,
    "direction": "lower",
    "scan": SCAN_PARTIAL,
    "groups": [{"family": "params", "pairs": [{**EFFECTS["groups"][0]["pairs"][0], "delta": LOWER_DELTA}]}],
}
LOWER_BEST = {
    **BEST,
    "direction": "lower",
    "columns": [REPORTED],
    "best": [
        {
            "column": REPORTED_COL,
            "best": {**REPORTED_CELL, "value": 3, "stated_ci": [2, 4]},
            "candidates": 2,
            "tied": [{"model": M1, "value": 8, "delta": LOWER_DELTA}],
        }
    ],
}
EMPTY_EFFECTS = {**EFFECTS, "columns": [], "groups": [], "models": [], "pairs_total": 0}


class DirectionTests(unittest.TestCase):
    def test_lower_direction_round_trips_as_a_string(self) -> None:
        self.assertEqual(EvalCompareDirection.lower, "lower")
        self.assertIs(EvalCompareDirection("lower"), EvalCompareDirection.lower)

    def test_explicit_direction_checks_version_and_keeps_server_order_and_evidence(self) -> None:
        seen: list[httpx.Request] = []
        bodies = (VERSION, LOWER_PROGRESS, LOWER_BEST, LOWER_EFFECTS, {**EMPTY_EFFECTS, "direction": "higher"})
        with client_with(seen, *({"json": body} for body in bodies)) as client:
            self.assertTrue(client.evals.supports_model_comparison_direction())
            progress = client.evals.model_progress(column=REPORTED_COL, direction="lower")
            best = client.evals.model_best(column=REPORTED_COL, direction=EvalCompareDirection.lower)
            effects = client.evals.model_effects(column=REPORTED_COL, direction="lower", limit=1)
            empty = client.evals.model_effects(column=REPORTED_COL, direction="higher")
        self.assertEqual([r.url.path for r in seen], [
            "/version", "/v1/evals/models/progress", "/v1/evals/models/best",
            "/v1/evals/models/effects", "/v1/evals/models/effects",
        ])
        self.assertTrue(all(r.method == "GET" and not r.content for r in seen))
        self.assertTrue(all(r.url.params.get("graph") == "g" for r in seen[1:]))
        self.assertEqual([params_of(r) for r in seen[1:]], [
            LOWER, LOWER, {**LOWER, "limit": "1"}, {**LOWER, "direction": "higher"},
        ])
        for answer, expected in zip((progress, best, effects, empty), bodies[1:], strict=True):
            self.assertEqual(answer.model_dump(mode="json", exclude_unset=True), expected)
        self.assertIs(best.direction, EvalCompareDirection.lower)
        self.assertIs(empty.direction, EvalCompareDirection.higher)

    def test_neither_capability_is_enough_alone(self) -> None:
        for bit in (MODEL_COMPARISON_CAPABILITY, MODEL_COMPARISON_DIRECTION_CAPABILITY):
            seen: list[httpx.Request] = []
            with client_with(seen, {"json": {"capabilities": [bit]}}) as client:
                self.assertFalse(client.evals.supports_model_comparison_direction())
                with self.assertRaises(LbbCapabilityError):
                    client.evals.model_best(column=REPORTED_COL, direction="higher")
            self.assertEqual([r.url.path for r in seen], ["/version"])

    def test_ranked_reads_never_fall_back_even_when_empty(self) -> None:
        seen: list[httpx.Request] = []
        bodies = (VERSION, EMPTY_EFFECTS, {**LOWER_BEST, "direction": "higher"},
                  {**LOWER_PROGRESS, "points": [], "direction": None}, {**BEST, "direction": "lower"})
        with client_with(seen, *({"json": body} for body in bodies)) as client:
            with self.assertRaisesRegex(ValueError, "direction=lower"):
                client.evals.model_effects(column=REPORTED_COL, direction="lower")
            with self.assertRaisesRegex(ValueError, "direction=lower"):
                client.evals.model_best(column=REPORTED_COL, direction="lower")
            with self.assertRaisesRegex(ValueError, "direction=lower"):
                client.evals.model_progress(column=REPORTED_COL, direction="lower")
            with self.assertRaisesRegex(ValueError, "column"):
                client.evals.model_best(column=REPORTED_COL, direction="lower")
        self.assertEqual(len(seen), len(bodies))

    def test_only_exact_reported_columns_on_the_three_ranking_reads(self) -> None:
        seen: list[httpx.Request] = []
        with client_with(seen) as client:
            for params in (
                {"direction": "lower", "metric": "loss"},
                {**LOWER, "column": REPORTED_COL + ","},
                {**LOWER, "column": " " + REPORTED_COL},
                {**LOWER, "kind": "scored"},
                {**LOWER, "direction": "LOWER"},
                {**LOWER, "direction": ""},
            ):
                with self.assertRaisesRegex(ValueError, "direction"):
                    client.evals.model_best(**params)
            for name in ("model_table", "model_diff", "model_seeds"):
                self.assertNotIn("direction", inspect.signature(getattr(client.evals, name)).parameters)
        self.assertEqual(seen, [])


class CapabilityAndVocabularyTests(unittest.TestCase):
    def test_supports_model_comparison_reads_the_capability_of_version(self) -> None:
        for body, expected in (
            ({"capabilities": [MODEL_COMPARISON_CAPABILITY]}, True),
            ({"capabilities": ["graph_activity_v1"]}, False),
            ({}, False),
        ):
            seen: list[httpx.Request] = []
            with client_with(seen, {"json": body}) as client:
                self.assertIs(client.evals.supports_model_comparison(), expected)
            self.assertEqual(seen[0].url.path, "/version")
        self.assertEqual(MODEL_COMPARISON_CAPABILITY, "model_comparison_reads_v1")

    def test_the_warning_codes_are_the_twelve_of_the_fixed_list(self) -> None:
        self.assertEqual(
            {w.value for w in EvalCompareWarningCode},
            {
                "different_test",
                "different_scorer",
                "reference_changed",
                "within_seed_noise",
                "single_seed",
                "several_factors",
                "small_test",
                "incomplete",
                "train_test_overlap",
                "reported_only",
                "test_settings_differ",
                "compute_differs",
            },
        )

    def test_an_enum_member_equals_its_plain_string(self) -> None:
        self.assertEqual(EvalResultKind.scored, "scored")
        self.assertEqual(EvalCompareVerdict.finding, "finding")

    def test_each_read_has_an_async_counterpart_with_the_same_arguments(self) -> None:
        from lbb._async_client import _AsyncEvalsNamespace
        from lbb._sync_client import _SyncEvalsNamespace

        for name in (
            "model_table",
            "model_diff",
            "model_effects",
            "model_seeds",
            "model_progress",
            "model_best",
            "supports_model_comparison",
            "supports_model_comparison_direction",
            "model_table_pages",
        ):
            self.assertTrue(hasattr(_EvalsNamespace, name) or name in vars(_SyncEvalsNamespace), name)
            sync = getattr(_SyncEvalsNamespace, name)
            asynchronous = getattr(_AsyncEvalsNamespace, name)
            self.assertEqual(
                list(inspect.signature(sync).parameters),
                list(inspect.signature(asynchronous).parameters),
                name,
            )
            if name == "model_table_pages":
                # The pages take the arguments of the table, one for one.
                self.assertEqual(
                    list(inspect.signature(sync).parameters),
                    list(inspect.signature(_SyncEvalsNamespace.model_table).parameters),
                )
                self.assertTrue(inspect.isasyncgenfunction(asynchronous), name)
            else:
                self.assertTrue(inspect.iscoroutinefunction(asynchronous), name)


class AsyncModelComparisonTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_six_reads_send_the_same_requests_and_return_the_same_types(self) -> None:
        seen: list[httpx.Request] = []
        answers: list[dict[str, Any]] = [
            {"json": TABLE},
            {"json": DIFF},
            {"json": EFFECTS},
            {"json": SEEDS},
            {"json": PROGRESS},
            {"json": BEST},
        ]
        async with AsyncLbbClient(
            "http://h", graph="g", transport=capturing_transport(seen, answers)
        ) as client:
            table = await client.evals.model_table(baseline=M1, column=[SCORED_COL], limit=2)
            diff = await client.evals.model_diff("a", "b")
            effects = await client.evals.model_effects(metric="f1", family="data")
            seeds = await client.evals.model_seeds("a", kind="scored")
            progress = await client.evals.model_progress(column=SCORED_COL, color_by="method")
            best = await client.evals.model_best(label="all")
        self.assertIsInstance(table, EvalModelTable)
        self.assertIsInstance(diff, EvalModelDiff)
        self.assertIsInstance(effects, EvalModelEffects)
        self.assertIsInstance(seeds, EvalModelSeeds)
        self.assertIsInstance(progress, EvalModelProgressSeries)
        self.assertIsInstance(best, EvalModelBest)
        self.assertEqual(
            [(r.method, r.url.path) for r in seen],
            [("GET", f"/v1/evals/models/{name}") for name in
             ("table", "diff", "effects", "seeds", "progress", "best")],
        )
        self.assertEqual(
            params_of(seen[0]), {"baseline": M1, "column": SCORED_COL, "limit": "2"}
        )
        self.assertEqual(params_of(seen[1]), {"a": "a", "b": "b"})
        self.assertEqual(params_of(seen[2]), {"metric": "f1", "family": "data"})
        self.assertEqual(params_of(seen[3]), {"id": "a", "kind": "scored"})
        self.assertEqual(params_of(seen[4]), {"column": SCORED_COL, "color_by": "method"})
        self.assertEqual(params_of(seen[5]), {"label": "all"})
        assert table.rows[0].cells[0].vs_baseline is not None
        self.assertEqual(table.rows[0].cells[0].vs_baseline.verdict, "not_distinguishable")
        self.assertFalse(table.scan.complete)

    async def test_ranked_reads_await_both_capabilities_and_check_each_answer(self) -> None:
        seen: list[httpx.Request] = []
        bodies = (VERSION, LOWER_EFFECTS, LOWER_PROGRESS, LOWER_BEST, EMPTY_EFFECTS,
                  {**LOWER_BEST, "direction": "higher"}, {**LOWER_PROGRESS, "direction": None})
        async with AsyncLbbClient(
            "http://h", graph="g", transport=capturing_transport(seen, [{"json": b} for b in bodies])
        ) as client:
            self.assertTrue(await client.evals.supports_model_comparison_direction())
            effects = await client.evals.model_effects(column=REPORTED_COL, direction="lower", limit=1)
            progress = await client.evals.model_progress(
                column=REPORTED_COL, direction=EvalCompareDirection.lower
            )
            best = await client.evals.model_best(column=REPORTED_COL, direction="lower", kind="reported")
            with self.assertRaisesRegex(ValueError, "direction=lower"):
                await client.evals.model_effects(column=REPORTED_COL, direction="lower")
            with self.assertRaisesRegex(ValueError, "direction=lower"):
                await client.evals.model_best(column=REPORTED_COL, direction="lower")
            with self.assertRaisesRegex(ValueError, "direction=higher"):
                await client.evals.model_progress(column=REPORTED_COL, direction="higher")
        self.assertEqual(len(seen), len(bodies))
        self.assertEqual(seen[0].url.path, "/version")
        self.assertEqual([params_of(r) for r in seen[1:]], [
            {**LOWER, "limit": "1"}, LOWER, {**LOWER, "kind": "reported"},
            LOWER, LOWER, {**LOWER, "direction": "higher"},
        ])
        self.assertIs(progress.direction, EvalCompareDirection.lower)
        for answer, expected in zip((effects, progress, best), bodies[1:4], strict=True):
            self.assertEqual(answer.model_dump(mode="json", exclude_unset=True), expected)

    async def test_no_ranked_request_to_an_unsupported_server(self) -> None:
        for bit in (MODEL_COMPARISON_CAPABILITY, MODEL_COMPARISON_DIRECTION_CAPABILITY):
            seen: list[httpx.Request] = []
            transport = capturing_transport(seen, {"json": {"capabilities": [bit]}})
            async with AsyncLbbClient("http://h", transport=transport) as client:
                with self.assertRaises(ValueError):
                    await client.evals.model_effects(metric="error", direction="lower")
                self.assertEqual(seen, [])
                with self.assertRaises(LbbCapabilityError):
                    await client.evals.model_progress(column=REPORTED_COL, direction="lower")
                self.assertFalse(await client.evals.supports_model_comparison_direction())
            self.assertEqual([r.url.path for r in seen], ["/version"])

    async def test_no_fallback_on_a_stale_column(self) -> None:
        seen: list[httpx.Request] = []
        error = {"error": {"code": "invalid_request", "param": "column", "message": "stale key"}}
        transport = capturing_transport(seen, [{"json": VERSION}, {"status": 400, "json": error}])
        async with AsyncLbbClient("http://h", transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                await client.evals.model_best(column=REPORTED_COL, direction="higher")
        self.assertEqual((raised.exception.status_code, raised.exception.param), (400, "column"))
        self.assertEqual(raised.exception.code, "invalid_request")
        self.assertEqual(len(seen), 2)

    async def test_the_async_checks_come_before_a_request(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen)) as client:
            with self.assertRaises(ValueError):
                await client.evals.model_diff("", "b")
            with self.assertRaises(ValueError):
                await client.evals.model_seeds(" ")
            with self.assertRaises(ValueError):
                await client.evals.model_table(column=["c"] * (MODEL_TABLE_COLUMNS_MAX + 1))
        self.assertEqual(seen, [])

    async def test_the_async_pages_follow_the_cursor(self) -> None:
        last = {**TABLE, "has_more": False, "next_cursor": None, "scan": SCAN_COMPLETE}
        seen: list[httpx.Request] = []
        answers: list[dict[str, Any]] = [{"json": TABLE}, {"json": last}]
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport(seen, answers)
        ) as client:
            pages = [page async for page in client.evals.model_table_pages(limit=1)]
        self.assertEqual(len(pages), 2)
        self.assertNotIn("cursor", params_of(seen[0]))
        self.assertEqual(params_of(seen[1])["cursor"], TABLE["next_cursor"])

    async def test_the_async_capability_check(self) -> None:
        for body, expected in (
            ({"capabilities": [MODEL_COMPARISON_CAPABILITY]}, True),
            ({"capabilities": []}, False),
        ):
            seen: list[httpx.Request] = []
            async with AsyncLbbClient(
                "http://h", transport=capturing_transport(seen, {"json": body})
            ) as client:
                self.assertIs(await client.evals.supports_model_comparison(), expected)
            self.assertEqual(seen[0].url.path, "/version")

    async def test_an_async_refusal_raises_with_its_code_and_param(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {"error": {"code": "invalid_request", "param": "family", "message": "no family x"}}
        transport = capturing_transport(seen, {"status": 400, "json": refusal})
        async with AsyncLbbClient("http://h", transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                await client.evals.model_effects(family="data")
        self.assertEqual((raised.exception.status_code, raised.exception.param), (400, "family"))


# ---- against the contract ----------------------------------------------------------------------
#
# These tests wait for the server lane: they run once ``contracts/openapi.json`` lists the six routes
# and their schemas (and ``lbb.models`` has their generated twins), and skip before that. They check
# that every query field a read sends is a parameter of its route, that the answers above are valid
# against the contract's schemas (no field the contract lacks, every required field present, every
# enum value one of its values), and that each class here has the fields and the enum values of its
# generated twin.


def _contract() -> dict[str, Any]:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "contracts" / "openapi.json"
        if candidate.is_file():
            return json.loads(candidate.read_text())  # type: ignore[no-any-return]
    raise FileNotFoundError("contracts/openapi.json not found in any ancestor")


SPEC = _contract()
LISTED = "/v1/evals/models/table" in SPEC["paths"]
WAITS = (
    "waits for the server lane: contracts/openapi.json does not list the six /v1/evals/models "
    "comparison reads yet"
)


def problems(schema: dict[str, Any], value: Any, at: str, out: list[str]) -> None:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        problems(SPEC["components"]["schemas"][name], value, at, out)
        return
    options = schema.get("oneOf") or schema.get("anyOf")
    if options:
        fits = []
        for option in options:
            found: list[str] = []
            problems(option, value, at, found)
            fits.append(not found)
        if not any(fits):
            out.append(f"{at}: fits none of the {len(options)} options")
        return
    for part in schema.get("allOf", []):
        problems(part, value, at, out)
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else list(types)
    if value is None:
        if types and "null" not in types:
            out.append(f"{at}: null")
        return
    kind = (
        "array"
        if isinstance(value, list)
        else "object"
        if isinstance(value, dict)
        else "boolean"
        if isinstance(value, bool)
        else "integer"
        if isinstance(value, int)
        else "number"
        if isinstance(value, float)
        else "string"
        if isinstance(value, str)
        else "?"
    )
    if types and kind not in types and not (kind == "integer" and "number" in types):
        out.append(f"{at}: {kind} is not {' or '.join(types)}")
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{at}: {value} is not one of {', '.join(schema['enum'])}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            problems(schema.get("items", {}), item, f"{at}[{index}]", out)
    elif isinstance(value, dict):
        known = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                out.append(f"{at}: {name} is missing")
        for name, field in value.items():
            child = known.get(name, schema.get("additionalProperties"))
            if child is None or child is False:
                out.append(f"{at}: {name} is not in the contract")
            elif child is not True:
                problems(child, field, f"{at}.{name}", out)


@unittest.skipUnless(LISTED and hasattr(models, "EvalModelTable"), WAITS)
class ContractConformanceTests(unittest.TestCase):
    def test_the_query_fields_of_each_read_are_parameters_of_its_route(self) -> None:
        seen: list[httpx.Request] = []
        selector: dict[str, Any] = {
            "column": "col_a",
            "metric": "f1",
            "label": "all",
            "test": "t",
            "kind": "scored",
        }
        answers = [{"json": a} for a in (TABLE, DIFF, EFFECTS, SEEDS, PROGRESS, BEST)]
        with client_with(seen, *answers) as client:
            client.evals.model_table(
                source="trained",
                status="done",
                method="m",
                base_family="f",
                tag="t",
                decision="keep",
                group="g",
                used="ds_1",
                created_from="2026-12-01",
                created_to="2026-12-02",
                param="k=v",
                baseline="b",
                column=["col_a"],
                columns=1,
                kind="scored",
                group_by="group",
                sort="name",
                limit=1,
                cursor="c",
            )
            client.evals.model_diff("a", "b")
            client.evals.model_effects(**selector, family="data", limit=1)
            client.evals.model_seeds("a", **selector)
            client.evals.model_progress(**selector, color_by="method")
            client.evals.model_best(**selector)
        self.assertEqual(len(seen), 6)
        for request in seen:
            declared = {
                p["name"] for p in SPEC["paths"][request.url.path]["get"].get("parameters", [])
            }
            self.assertTrue(declared, f"{request.url.path} is not in the contract")
            self.assertEqual(
                [key for key in params_of(request) if key not in declared],
                [],
                f"{request.url.path} gets a field its route does not take",
            )

    @unittest.skipUnless("EvalModelTable" in SPEC["components"]["schemas"], "no schema yet")
    def test_the_answers_of_these_tests_are_valid_against_the_contract_and_the_generated_models(
        self,
    ) -> None:
        answers = {
            "EvalModelTable": TABLE,
            "EvalModelDiff": DIFF,
            "EvalModelEffects": EFFECTS,
            "EvalModelSeeds": SEEDS,
            "EvalModelProgressSeries": PROGRESS,
            "EvalModelBest": BEST,
        }
        for name, answer in answers.items():
            found: list[str] = []
            problems({"$ref": f"#/components/schemas/{name}"}, answer, name, found)
            self.assertEqual(found, [], name)
            generated = getattr(models, name)
            self.assertIsInstance(generated.model_validate(answer), generated, name)

    def test_ranked_answers_match_the_contract_and_generated_models(self) -> None:
        for name, answer in (
            ("EvalModelBest", LOWER_BEST),
            ("EvalModelProgressSeries", LOWER_PROGRESS),
            ("EvalModelEffects", LOWER_EFFECTS),
        ):
            found: list[str] = []
            problems({"$ref": f"#/components/schemas/{name}"}, answer, name, found)
            self.assertEqual(found, [], name)
            generated = getattr(models, name).model_validate(answer)
            self.assertEqual(generated.model_dump(mode="json")["direction"], "lower")

    def test_each_class_has_the_fields_and_enum_values_of_its_generated_twin(self) -> None:
        checked = 0
        for name, own in vars(mine).items():
            if not (inspect.isclass(own) and name.startswith("Eval") and own.__module__ == mine.__name__):
                continue
            twin = getattr(models, name, None)
            self.assertIsNotNone(twin, f"lbb.models has no {name}")
            if issubclass(own, Enum):
                self.assertEqual({m.value for m in own}, {m.value for m in twin}, name)
            else:
                self.assertEqual(set(own.model_fields), set(twin.model_fields), name)
                self.assertEqual(
                    {k for k, f in own.model_fields.items() if f.is_required()},
                    {k for k, f in twin.model_fields.items() if f.is_required()},
                    f"{name}: required fields",
                )
            checked += 1
        self.assertGreater(checked, 40)


if __name__ == "__main__":
    unittest.main()
