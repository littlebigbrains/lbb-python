"""``client.evals.experiments.boxes``: each operation maps to its route with
typed answers, the sync and async clients page the same way, and the three
writes carry idempotency keys while a read carries none."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbClient, LbbError, models

from test_client import capturing_transport  # isort: skip

EXPERIMENT_ID = "exp_1791967648726a1b2c3d4e5f6"
DATASET_ID = "ds_1791967648726a1b2c3d4e5f6"
SHA = "ab" * 32
ARM = {
    "name": "D4",
    "predictions": SHA,
    "format": "jsonl",
    "model": "rf-detr d4 s1",
    "params": {"imgsz": "1280"},
}

SCORE = {
    "images": 15,
    "precision": 0.8,
    "recall": 0.5,
    "f1": 0.6154,
    "tp": 4,
    "fp": 1,
    "fn": 4,
    "fp_types": {"duplicate": 0, "localisation": 1, "class": 0, "background": 0},
    "miss_types": {"localisation": 0, "class": 0, "low_confidence": 2, "missed": 2},
}


def experiment(id: str = EXPERIMENT_ID, report: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": id,
        "object": "eval_experiment",
        "kind": "boxes",
        "created": "2026-11-28T10:00:00.000000Z",
        "name": "cvc test",
        "dataset": {"id": DATASET_ID, "name": "cvc test", "items": 15},
        "matching": {"iou": 0.3, "centre_scale": 1.5, "confidence": 0.5},
        "arms": [{**ARM, "added": "2026-11-28T10:00:00.000000Z"}],
    }
    if report:
        body["report"] = {
            "items": 15,
            "baseline": "D4",
            "labels_etag": "etag#b1",
            "arms": [
                {
                    "name": "D4",
                    "input": {"rows": 15, "images": 15, "boxes": 300, "ignored": 0},
                    "total": SCORE,
                    "labels": [{**SCORE, "label": "door"}],
                }
            ],
        }
    return body


class EvalBoxExperimentsTests(unittest.TestCase):
    def test_each_operation_maps_to_its_route_with_typed_answers(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": experiment()},
            {"json": experiment()},
            {"json": experiment(report=True)},
            {"json": {"id": EXPERIMENT_ID, "object": "eval_experiment", "deleted": True}},
        ]
        with LbbClient("http://h", graph="drawings", transport=capturing_transport(seen, responses)) as client:
            boxes = client.evals.experiments.boxes
            created = boxes.create(
                DATASET_ID, [ARM], name="cvc test", matching={"confidence": 0.25}
            )
            added = boxes.add_arm(
                EXPERIMENT_ID, {"name": "D7", "predictions": SHA, "format": "coco_results"}
            )
            read = boxes.get(EXPERIMENT_ID, baseline="D7")
            deleted = boxes.delete(EXPERIMENT_ID)
        self.assertIsInstance(created, models.EvalBoxExperiment)
        self.assertEqual(created.kind, models.EvalDatasetKind.boxes)
        self.assertEqual(created.arms[0].format, models.EvalBoxPredictionsFormat.jsonl)
        self.assertIsNone(created.report)
        self.assertEqual(added.id, EXPERIMENT_ID)
        assert read.report is not None
        self.assertEqual(read.report.baseline, "D4")
        self.assertEqual(read.report.arms[0].labels[0].label, "door")
        self.assertEqual(read.report.arms[0].total.fn, 4)
        self.assertIsInstance(deleted, models.EvalBoxExperimentDeleted)
        self.assertTrue(deleted.deleted)
        self.assertEqual(
            [(r.method, r.url.path, dict(r.url.params)) for r in seen],
            [
                ("POST", "/v1/evals/experiments/boxes", {"graph": "drawings"}),
                (
                    "POST",
                    "/v1/evals/experiments/boxes/arms",
                    {"graph": "drawings", "id": EXPERIMENT_ID},
                ),
                (
                    "GET",
                    "/v1/evals/experiments/boxes/get",
                    {"graph": "drawings", "id": EXPERIMENT_ID, "baseline": "D7"},
                ),
                (
                    "DELETE",
                    "/v1/evals/experiments/boxes",
                    {"graph": "drawings", "id": EXPERIMENT_ID},
                ),
            ],
        )
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "dataset": DATASET_ID,
                "arms": [ARM],
                "name": "cvc test",
                "matching": {"confidence": 0.25},
            },
        )
        self.assertEqual(
            json.loads(seen[1].content),
            {"name": "D7", "predictions": SHA, "format": "coco_results"},
        )
        self.assertTrue(
            seen[0].headers["idempotency-key"].startswith("eval-box-experiments.create:")
        )
        self.assertTrue(
            seen[1].headers["idempotency-key"].startswith("eval-box-experiments.add-arm:")
        )
        self.assertNotIn("idempotency-key", seen[2].headers)
        self.assertTrue(
            seen[3].headers["idempotency-key"].startswith("eval-box-experiments.delete:")
        )

    def test_a_read_without_a_baseline_sends_none_and_a_key_is_kept(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [{"json": experiment()}, {"json": experiment()}]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            client.evals.experiments.boxes.get(EXPERIMENT_ID)
            client.evals.experiments.boxes.create(DATASET_ID, [ARM], idempotency_key="mine-1")
        self.assertNotIn("baseline", dict(seen[0].url.params))
        self.assertEqual(seen[1].headers["idempotency-key"], "mine-1")
        self.assertEqual(json.loads(seen[1].content), {"dataset": DATASET_ID, "arms": [ARM]})

    def test_all_pages_through_the_list_with_its_filter(self) -> None:
        seen: list[httpx.Request] = []
        first = "exp_1791967648726a1b2c3d4e5f8"
        second = "exp_1791967648726a1b2c3d4e5f7"
        responses: list[dict[str, Any]] = [
            {"json": {"object": "list", "data": [experiment(id=first)], "has_more": True, "next_cursor": second}},
            {"json": {"object": "list", "data": [experiment(id=second)], "has_more": False}},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            ids = [
                item.id
                for item in client.evals.experiments.boxes.all(dataset=DATASET_ID, limit=1)
            ]
        self.assertEqual(ids, [first, second])
        self.assertEqual(dict(seen[0].url.params).get("dataset"), DATASET_ID)
        self.assertEqual(dict(seen[0].url.params).get("limit"), "1")
        self.assertEqual(dict(seen[1].url.params).get("cursor"), second)

    def test_an_experiment_with_a_kind_or_format_a_newer_server_adds_still_parses(self) -> None:
        seen: list[httpx.Request] = []
        newer = experiment()
        newer["kind"] = "future_kind"
        newer["arms"] = [{**ARM, "added": "2026-11-28T10:00:00.000000Z", "format": "yolo_txt"}]
        responses: list[dict[str, Any]] = [
            {"json": {"object": "list", "data": [experiment(), newer], "has_more": False}},
            {"json": newer},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            page = client.evals.experiments.boxes.list()
            read = client.evals.experiments.boxes.get(EXPERIMENT_ID)
        known, unknown = page.data
        self.assertIs(known.kind, models.EvalDatasetKind.boxes)
        self.assertIs(known.arms[0].format, models.EvalBoxPredictionsFormat.jsonl)
        self.assertEqual(unknown.kind, "future_kind")
        self.assertEqual(unknown.arms[0].format, "yolo_txt")
        self.assertEqual(read.arms[0].name, "D4")

    def test_a_request_keeps_the_strict_enums(self) -> None:
        with self.assertRaises(ValueError) as raised:
            models.EvalBoxArmRequest.model_validate({"name": "D4", "format": "yolo_txt"})
        self.assertIn("format", str(raised.exception))

    def test_a_refusal_raises_with_its_param(self) -> None:
        seen: list[httpx.Request] = []
        body = {
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_request",
                "message": "`arms[0].predictions` names a file the graph does not have",
                "param": "arms",
            }
        }
        with LbbClient("http://h", transport=capturing_transport(seen, {"status": 400, "json": body})) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.experiments.boxes.create(DATASET_ID, [ARM])
        self.assertEqual(raised.exception.code, "invalid_request")
        self.assertEqual(raised.exception.param, "arms")

    def test_the_boxes_namespace_sits_beside_the_experiments_of_workflows(self) -> None:
        with LbbClient("http://h") as client:
            self.assertIsNot(client.evals.experiments.boxes, client.evals.experiments)
            self.assertTrue(callable(client.evals.experiments.create))
            self.assertTrue(callable(client.evals.experiments.boxes.create))


class AsyncEvalBoxExperimentsTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_namespace_awaits_each_method(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": experiment()},
            {"json": experiment()},
            {"json": experiment(report=True)},
            {"json": {"object": "list", "data": [experiment()], "has_more": False}},
            {"json": {"object": "list", "data": [experiment()], "has_more": False}},
            {"json": {"id": EXPERIMENT_ID, "object": "eval_experiment", "deleted": True}},
        ]
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            boxes = client.evals.experiments.boxes
            created = await boxes.create(DATASET_ID, [ARM])
            added = await boxes.add_arm(EXPERIMENT_ID, ARM)
            read = await boxes.get(EXPERIMENT_ID, baseline="D4")
            page = await boxes.list(dataset=DATASET_ID)
            ids = [item.id async for item in boxes.all()]
            deleted = await boxes.delete(EXPERIMENT_ID)
        self.assertEqual(created.id, EXPERIMENT_ID)
        self.assertEqual(added.id, EXPERIMENT_ID)
        assert read.report is not None
        self.assertEqual(read.report.items, 15)
        self.assertEqual(page.data[0].id, EXPERIMENT_ID)
        self.assertEqual(ids, [EXPERIMENT_ID])
        self.assertTrue(deleted.deleted)


VERDICT = {
    "experiment": EXPERIMENT_ID,
    "arm": "D4",
    "item": "plan-1",
    "file": SHA,
    "n": 2,
    "verdict": "right",
    "label": "door",
    "box": [1.0, 2.0, 11.0, 12.0],
    "conf": 0.9,
    "by": "key:k1",
    "at": "2026-11-28T10:00:00.000000Z",
    "commit_seq": 7,
    "label_change": "added",
}


class VerdictTests(unittest.IsolatedAsyncioTestCase):
    def test_a_verdict_is_one_write_and_verdicts_and_predictions_read_back(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": VERDICT},
            {"json": {"object": "list", "data": [VERDICT], "has_more": True, "next_cursor": "c1"}},
            {"json": {"object": "list", "data": [VERDICT], "has_more": False}},
            {
                "json": {
                    "object": "list",
                    "arm": "D4",
                    "item": "plan-1",
                    "file": SHA,
                    "data": [
                        {"n": 0, "label": "door", "box": [1.0, 2.0, 11.0, 12.0], "conf": 0.9},
                        {
                            "n": 1,
                            "label": "window",
                            "box": [20.0, 0.0, 40.0, 4.0],
                            "conf": 0.4,
                            "verdict": "wrong",
                            "by": "key:k1",
                            "at": "2026-11-28T10:00:00.000000Z",
                        },
                    ],
                }
            },
        ]
        client = LbbClient("http://h", transport=capturing_transport(seen, responses))
        boxes = client.evals.experiments.boxes
        written = boxes.verdict(
            EXPERIMENT_ID, arm="D4", item="plan-1", n=2, verdict="right", fix="box"
        )
        self.assertIsInstance(written, models.EvalBoxVerdict)
        self.assertEqual(written.label_change, models.EvalBoxLabelChange.added)
        self.assertEqual(written.verdict, models.EvalBoxVerdictKind.right)
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(seen[0].url.path, "/v1/evals/experiments/boxes/verdicts")
        self.assertEqual(seen[0].url.params["id"], EXPERIMENT_ID)
        self.assertEqual(
            json.loads(seen[0].content),
            {"arm": "D4", "item": "plan-1", "n": 2, "verdict": "right", "fix": "box"},
        )
        self.assertTrue(
            seen[0].headers["idempotency-key"].startswith("eval-box-experiments.verdict:")
        )
        found = [
            verdict.n
            for verdict in boxes.all_verdicts(
                EXPERIMENT_ID, arm="D4", verdict="right", limit=1, as_of_commit_seq=7
            )
        ]
        self.assertEqual(found, [2, 2])
        self.assertEqual(seen[1].url.params["arm"], "D4")
        self.assertEqual(seen[1].url.params["as_of_commit_seq"], "7")
        self.assertNotIn("cursor", seen[1].url.params)
        self.assertEqual(seen[2].url.params["cursor"], "c1")
        predictions = boxes.predictions(EXPERIMENT_ID, arm="D4", item="plan-1")
        self.assertEqual(predictions.data[1].verdict, models.EvalBoxVerdictKind.wrong)
        self.assertEqual(seen[3].url.path, "/v1/evals/experiments/boxes/predictions")
        self.assertEqual(seen[3].url.params["item"], "plan-1")

    async def test_the_async_namespace_awaits_the_verdict_methods(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": VERDICT},
            {"json": {"object": "list", "data": [VERDICT], "has_more": False}},
            {"json": {"object": "list", "data": [VERDICT], "has_more": False}},
            {"json": {"object": "list", "arm": "D4", "item": "plan-1", "file": SHA, "data": []}},
        ]
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            boxes = client.evals.experiments.boxes
            written = await boxes.verdict(
                EXPERIMENT_ID, arm="D4", item="plan-1", n=2, verdict="wrong"
            )
            page = await boxes.verdicts(EXPERIMENT_ID, arm="D4")
            found = [verdict.n async for verdict in boxes.all_verdicts(EXPERIMENT_ID)]
            predictions = await boxes.predictions(EXPERIMENT_ID, arm="D4", item="plan-1")
        self.assertEqual(written.n, 2)
        self.assertEqual(page.data[0].arm, "D4")
        self.assertEqual(found, [2])
        self.assertEqual(predictions.data, [])
        self.assertNotIn("fix", json.loads(seen[0].content))


RUN_ARM = {
    "name": "rf-1",
    "format": "coco_results",
    "added": "2026-11-29T10:00:00.000000Z",
    "status": "starting",
    "run": {
        "model": "detector-a",
        "gpu": "fake-gpu-24",
        "region": "EU-RO-1",
        "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-11-29T10:05:00.000000Z"},
        "max_eur": 10.0,
        "max_minutes": 120,
        "reserved_eur": 1.43,
    },
}
GPUS = {
    "object": "list",
    "data": [
        {
            "id": "fake-gpu-24",
            "name": "Fake 24 GB",
            "memory_gb": 24,
            "price": {"eur_per_hour": 0.7134},
            "available": True,
            "regions": [{"id": "EU-RO-1", "name": "Romania", "available": True, "stock": "high"}],
        }
    ],
}
RUN_MODELS = {
    "object": "list",
    "data": [
        {"id": "detector-a", "name": "Detector A", "task": "detect", "min_memory_gb": 16, "contract": 1}
    ],
}
ESTIMATE = {
    "seconds": 98,
    "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-11-29T10:05:00.000000Z"},
    "max_eur": 1.43,
}
LOGS = {
    "object": "list",
    "data": [
        {
            "at": "2026-11-29T10:00:01.000000Z",
            "level": "info",
            "source": "lbb",
            "text": "the model is running",
        }
    ],
    "has_more": False,
    "next_cursor": "c1.0",
    "status": "running",
}


def with_run_arm() -> dict[str, Any]:
    body = experiment()
    body["arms"] = [*body["arms"], RUN_ARM]
    return body


class EvalBoxRunTests(unittest.TestCase):
    def test_each_operation_maps_to_its_route_with_typed_answers(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": GPUS},
            {"json": RUN_MODELS},
            {"json": ESTIMATE},
            {"json": with_run_arm()},
            {"json": LOGS},
            {"json": with_run_arm()},
        ]
        with LbbClient("http://h", graph="drawings", transport=capturing_transport(seen, responses)) as client:
            gpus = client.compute.gpus()
            run_models = client.evals.run_models()
            boxes = client.evals.experiments.boxes
            estimate = boxes.estimate(DATASET_ID, model="detector-a", gpu="fake-gpu-24", region="EU-RO-1")
            added = boxes.add_run(
                EXPERIMENT_ID,
                "rf-1",
                model="detector-a",
                gpu="fake-gpu-24",
                region="EU-RO-1",
                max_minutes=60,
            )
            logs = boxes.logs(EXPERIMENT_ID, "rf-1", cursor="c0.0")
            cancelled = boxes.cancel_arm(EXPERIMENT_ID, "rf-1")
        self.assertIsInstance(gpus, models.ComputeGpuList)
        self.assertEqual(gpus.data[0].regions[0].stock, models.ComputeStock.high)
        self.assertIsInstance(run_models, models.EvalRunModelList)
        self.assertEqual(run_models.data[0].contract, 1)
        self.assertIsInstance(estimate, models.EvalBoxRunEstimate)
        self.assertEqual(estimate.max_eur, 1.43)
        self.assertEqual(added.arms[1].status, models.EvalBoxArmStatus.starting)
        assert added.arms[1].run is not None
        self.assertEqual(added.arms[1].run.reserved_eur, 1.43)
        self.assertIsNone(added.arms[1].predictions)
        self.assertIsInstance(logs, models.EvalBoxArmLogs)
        self.assertEqual(logs.next_cursor, "c1.0")
        self.assertEqual(cancelled.arms[1].name, "rf-1")
        self.assertEqual(
            [(r.method, r.url.path) for r in seen],
            [
                ("GET", "/v1/compute/gpus"),
                ("GET", "/v1/evals/models"),
                ("POST", "/v1/evals/experiments/boxes/estimate"),
                ("POST", "/v1/evals/experiments/boxes/arms"),
                ("GET", "/v1/evals/experiments/boxes/arms/logs"),
                ("POST", "/v1/evals/experiments/boxes/arms/cancel"),
            ],
        )
        self.assertEqual(
            json.loads(seen[2].content),
            {"dataset": DATASET_ID, "model": "detector-a", "gpu": "fake-gpu-24", "region": "EU-RO-1"},
        )
        self.assertEqual(dict(seen[3].url.params)["id"], EXPERIMENT_ID)
        self.assertEqual(
            json.loads(seen[3].content),
            {
                "name": "rf-1",
                "run": {"model": "detector-a", "gpu": "fake-gpu-24", "region": "EU-RO-1", "max_minutes": 60},
            },
        )
        self.assertTrue(
            seen[3].headers["idempotency-key"].startswith("eval-box-experiments.add-run:")
        )
        self.assertEqual(dict(seen[4].url.params)["arm"], "rf-1")
        self.assertEqual(dict(seen[4].url.params)["cursor"], "c0.0")
        self.assertNotIn("idempotency-key", seen[4].headers)
        self.assertTrue(
            seen[5].headers["idempotency-key"].startswith("eval-box-experiments.cancel-arm:")
        )
        self.assertNotIn("idempotency-key", seen[2].headers)

    def test_a_refusal_carries_its_code_and_details(self) -> None:
        seen: list[httpx.Request] = []
        body = {
            "error": {
                "type": "quota_error",
                "code": "balance_insufficient",
                "message": "the prepaid balance does not cover this run",
                "param": None,
                "details": {"balance_eur": 1.0, "max_eur": 1.43, "short_eur": 0.43},
            }
        }
        with LbbClient("http://h", transport=capturing_transport(seen, {"status": 402, "json": body})) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.experiments.boxes.add_run(
                    EXPERIMENT_ID, "rf-1", model="detector-a", gpu="fake-gpu-24", region="EU-RO-1"
                )
        self.assertEqual(raised.exception.code, "balance_insufficient")
        self.assertEqual(raised.exception.status_code, 402)
        self.assertEqual(
            raised.exception.details, {"balance_eur": 1.0, "max_eur": 1.43, "short_eur": 0.43}
        )


class AsyncEvalBoxRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_namespace_awaits_each_run_method(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": GPUS},
            {"json": RUN_MODELS},
            {"json": ESTIMATE},
            {"json": with_run_arm()},
            {"json": LOGS},
            {"json": with_run_arm()},
        ]
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            gpus = await client.compute.gpus()
            run_models = await client.evals.run_models()
            boxes = client.evals.experiments.boxes
            estimate = await boxes.estimate(DATASET_ID, model="detector-a", gpu="fake-gpu-24", region="EU-RO-1")
            added = await boxes.add_run(
                EXPERIMENT_ID, "rf-1", model="detector-a", gpu="fake-gpu-24", region="EU-RO-1"
            )
            logs = await boxes.logs(EXPERIMENT_ID, "rf-1")
            cancelled = await boxes.cancel_arm(EXPERIMENT_ID, "rf-1")
        self.assertEqual(gpus.data[0].id, "fake-gpu-24")
        self.assertEqual(run_models.data[0].id, "detector-a")
        self.assertEqual(estimate.seconds, 98)
        self.assertEqual(added.arms[1].name, "rf-1")
        self.assertEqual(logs.status, models.EvalBoxArmStatus.running)
        self.assertEqual(cancelled.id, EXPERIMENT_ID)

FAILED_ARM = {**RUN_ARM, "name": "rf-0", "status": "failed", "reason": "oom"}
# A status, a reason and a format that a newer server can write and this SDK has no member for.
NEWER_ARM = {
    **RUN_ARM,
    "name": "rf-2",
    "format": "yolo_txt",
    "status": "paused",
    "reason": "preempted",
}


def with_newer_arms() -> dict[str, Any]:
    body = experiment()
    body["arms"] = [*body["arms"], FAILED_ARM, NEWER_ARM]
    return body


class UnknownRunValueTests(unittest.TestCase):
    def check_arms(self, arms: list[models.EvalBoxArm]) -> None:
        plain, failed, newer = arms
        # A known value is still the enum member, so code that compares it keeps working.
        self.assertIs(plain.format, models.EvalBoxPredictionsFormat.jsonl)
        self.assertIsNone(plain.status)
        self.assertIs(failed.status, models.EvalBoxArmStatus.failed)
        self.assertIs(failed.reason, models.EvalBoxArmReason.oom)
        # An unknown value parses and stays available as the plain string.
        self.assertEqual(newer.status, "paused")
        self.assertEqual(newer.reason, "preempted")
        self.assertEqual(newer.format, "yolo_txt")
        self.assertIsInstance(newer.status, str)
        self.assertEqual(newer.name, "rf-2")
        assert newer.run is not None
        self.assertEqual(newer.run.reserved_eur, 1.43)
        dumped = newer.model_dump(mode="json")
        self.assertEqual(
            (dumped["status"], dumped["reason"], dumped["format"]),
            ("paused", "preempted", "yolo_txt"),
        )

    def test_a_list_and_a_get_with_a_status_or_reason_a_newer_server_adds_still_parse(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": {"object": "list", "data": [experiment(), with_newer_arms()], "has_more": False}},
            {"json": with_newer_arms()},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            page = client.evals.experiments.boxes.list()
            read = client.evals.experiments.boxes.get(EXPERIMENT_ID)
        self.assertEqual(len(page.data), 2)
        self.assertEqual(page.data[0].arms[0].name, "D4")
        self.check_arms(page.data[1].arms)
        self.check_arms(read.arms)

    def test_the_log_of_an_arm_in_a_status_a_newer_server_adds_still_parses(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": {**LOGS, "status": "paused"}},
            {"json": {**LOGS, "status": "uploading"}},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            unknown = client.evals.experiments.boxes.logs(EXPERIMENT_ID, "rf-2")
            known = client.evals.experiments.boxes.logs(EXPERIMENT_ID, "rf-2")
        self.assertEqual(unknown.status, "paused")
        self.assertEqual(unknown.data[0].text, "the model is running")
        self.assertIs(known.status, models.EvalBoxArmStatus.uploading)

    def test_a_trained_model_with_a_reason_a_newer_server_adds_still_parses(self) -> None:
        seen: list[httpx.Request] = []
        body = {
            "id": "mdl_0123456789abcdef01234567",
            "object": "eval_model",
            "name": "d4c-s1",
            "source": "trained",
            "task": "detect",
            "status": "failed",
            "reason": "preempted",
            "run": {
                "gpu": "fake-gpu-24",
                "region": "EU-RO-1",
                "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-12-09T10:05:00Z"},
                "max_eur": 5,
                "max_minutes": 120,
                "reserved_eur": 1.43,
                "attempts": 1,
            },
            "recipe": "train-a",
            "base": {"kind": "recipe"},
            "datasets": [{"id": "ds_1", "role": "train", "items": 4}],
            "params": {},
            "figures": {},
            "outputs": {},
            "created": "2026-12-09T09:00:00Z",
        }
        known = {**body, "reason": "oom"}
        responses: list[dict[str, Any]] = [{"json": body}, {"json": known}]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            unknown = client.evals.get_model(body["id"])
            oom = client.evals.get_model(body["id"])
        self.assertEqual(unknown.reason, "preempted")
        self.assertIs(unknown.status, models.EvalModelStatus.failed)
        self.assertIs(oom.reason, models.EvalBoxArmReason.oom)

    def test_a_container_event_keeps_the_strict_enums(self) -> None:
        with self.assertRaises(ValueError) as state:
            models.EvalRunEvent4.model_validate({"type": "state", "state": "paused"})
        self.assertIn("state", str(state.exception))
        with self.assertRaises(ValueError) as reason:
            models.EvalRunEvent5.model_validate(
                {"type": "error", "reason": "preempted", "message": "stopped"}
            )
        self.assertIn("reason", str(reason.exception))
        models.EvalRunEvent4.model_validate({"type": "state", "state": "running"})


class AsyncUnknownRunValueTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_parses_an_unknown_status_and_reason_too(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": with_newer_arms()},
            {"json": {**LOGS, "status": "paused"}},
        ]
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            read = await client.evals.experiments.boxes.get(EXPERIMENT_ID)
            logs = await client.evals.experiments.boxes.logs(EXPERIMENT_ID, "rf-2")
        UnknownRunValueTests.check_arms(self, read.arms)  # type: ignore[arg-type]
        self.assertEqual(logs.status, "paused")


class TrainedModelTests(unittest.TestCase):
    def test_a_trained_model_is_read_by_its_id(self) -> None:
        seen: list[httpx.Request] = []
        body = {
            "id": "mdl_0123456789abcdef01234567",
            "object": "eval_model",
            "name": "d4c-s1",
            "source": "trained",
            "task": "detect",
            "status": "running",
            "run": {
                "gpu": "fake-gpu-24",
                "region": "EU-RO-1",
                "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-12-09T10:05:00.000000Z"},
                "max_eur": 5,
                "max_minutes": 120,
                "reserved_eur": 1.43,
                "attempts": 1,
                "progress": {"step": 10, "total_steps": 100},
            },
            "recipe": "train-a",
            "base": {"kind": "recipe", "name": "rfdetr-large"},
            "datasets": [{"id": "ds_1", "role": "train", "items": 4}],
            "params": {"epochs": "5"},
            "figures": {},
            "outputs": {},
            "runs_with": "detector-a",
            "created": "2026-12-09T09:00:00.000000Z",
        }
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, [{"json": body}])
        ) as client:
            model = client.evals.get_model("mdl_0123456789abcdef01234567")
        self.assertIsInstance(model, models.EvalModel)
        self.assertEqual(model.status, models.EvalModelStatus.running)
        assert model.run.progress is not None
        self.assertEqual(model.run.progress.total_steps, 100)
        self.assertEqual(model.runs_with, "detector-a")
        self.assertEqual(seen[0].url.path, "/v1/evals/models/get")
        self.assertEqual(seen[0].url.params["id"], "mdl_0123456789abcdef01234567")

class TrainingRunTests(unittest.TestCase):
    def test_each_operation_maps_to_its_route(self) -> None:
        seen: list[httpx.Request] = []
        model = {
            "id": "mdl_0123456789abcdef01234567",
            "object": "eval_model",
            "name": "d4c-s1",
            "source": "trained",
            "task": "detect",
            "status": "starting",
            "run": {
                "gpu": "fake-gpu-24",
                "region": "EU-RO-1",
                "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-12-09T10:05:00Z"},
                "max_eur": 10,
                "max_minutes": 120,
                "reserved_eur": 1.43,
                "attempts": 1,
            },
            "recipe": "train-a",
            "base": {"kind": "recipe"},
            "datasets": [{"id": "ds_1", "role": "train", "items": 4}],
            "params": {},
            "figures": {},
            "outputs": {},
            "created": "2026-12-09T09:00:00Z",
        }
        responses: list[dict[str, Any]] = [
            {"json": {"seconds": 192, "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-12-09T10:05:00Z"}, "max_eur": 1.43}},
            {"json": model},
            {"json": {"object": "list", "data": [], "has_more": False, "next_cursor": "c0.0", "status": "starting"}},
            {"json": {**model, "status": "cancelled"}},
            {"json": model},
        ]
        datasets = [{"id": "ds_1", "role": "train"}]
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, responses)
        ) as client:
            estimate = client.evals.estimate_model(
                recipe="train-a", datasets=datasets, gpu="fake-gpu-24", region="EU-RO-1"
            )
            trained = client.evals.train_model(
                "d4c-s1", recipe="train-a", datasets=datasets, gpu="fake-gpu-24", region="EU-RO-1"
            )
            logs = client.evals.model_logs(model["id"], cursor="c0.0")
            cancelled = client.evals.cancel_model(model["id"])
            continued = client.evals.continue_model(model["id"], "d4c-s2")
        self.assertIsInstance(estimate, models.EvalModelEstimate)
        self.assertEqual(estimate.max_eur, 1.43)
        self.assertIsInstance(trained, models.EvalModel)
        self.assertIsInstance(logs, models.EvalModelLogs)
        self.assertEqual(cancelled.status, models.EvalModelStatus.cancelled)
        self.assertIsInstance(continued, models.EvalModel)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("POST", "/v1/evals/models/estimate"),
                ("POST", "/v1/evals/models"),
                ("GET", "/v1/evals/models/logs"),
                ("POST", "/v1/evals/models/cancel"),
                ("POST", "/v1/evals/models/continue"),
            ],
        )
        self.assertTrue(seen[1].headers["idempotency-key"].startswith("evals.train-model:"))
        self.assertEqual(seen[2].url.params["cursor"], "c0.0")


MODEL_ID = "mdl_0123456789abcdef01234567"
QUOTE = {
    "eur_per_hour": 0.7134,
    "per_hour": {"amount": 0.7134, "currency": "usd"},
    "locked_until": "2026-12-12T10:05:00Z",
}
TRAINED: dict[str, Any] = {
    "id": MODEL_ID,
    "object": "eval_model",
    "name": "d4c-s1",
    "source": "trained",
    "task": "detect",
    "status": "queued",
    "run": {
        "gpu": "fake-gpu-24",
        "region": "EU-RO-1",
        "quote": QUOTE,
        "max_eur": 5,
        "max_cost": {"amount": 5, "currency": "usd"},
        "max_minutes": 60,
        "reserved_eur": 5,
        "reserved": {"amount": 5, "currency": "usd"},
        "attempts": 1,
    },
    "recipe": "train-a",
    "base": {"kind": "recipe"},
    "datasets": [{"id": "ds_1", "role": "train", "items": 4}],
    "params": {"epochs": "20"},
    "figures": {},
    "outputs": {},
    "created": "2026-12-12T09:00:00Z",
}


class TrainingRunParameterTests(unittest.TestCase):
    """The wrappers send what the routes take: evaluations, params, limits and a key."""

    def test_train_model_sends_the_evaluations_the_params_and_the_limits(self) -> None:
        seen: list[httpx.Request] = []
        datasets: list[dict[str, Any]] = [
            {"id": "ds_1", "role": "train", "weight": 2},
            {"id": "ds_2", "role": "val"},
        ]
        evaluate: list[dict[str, Any]] = [
            {"dataset": "ds_eval"},
            {"dataset": "ds_eval2", "experiment": "exp_1"},
        ]
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, [{"json": TRAINED}])
        ) as client:
            trained = client.evals.train_model(
                "d4c-s1",
                recipe="train-a",
                datasets=datasets,
                gpu="fake-gpu-24",
                region="EU-RO-1",
                params={"epochs": "20"},
                evaluate=evaluate,
                max_eur=5,
                max_minutes=60,
                idempotency_key="train-d4c-s1-1",
            )
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(seen[0].url.path, "/v1/evals/models")
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "name": "d4c-s1",
                "recipe": "train-a",
                "datasets": datasets,
                "params": {"epochs": "20"},
                "evaluate": evaluate,
                "run": {
                    "gpu": "fake-gpu-24",
                    "region": "EU-RO-1",
                    "max_eur": 5,
                    "max_minutes": 60,
                },
            },
        )
        self.assertEqual(seen[0].headers["idempotency-key"], "train-d4c-s1-1")
        # The money of the run has its currency next to the old fields.
        self.assertEqual(trained.run.max_eur, 5)
        assert trained.run.max_cost is not None
        assert trained.run.reserved is not None
        assert trained.run.quote.per_hour is not None
        self.assertEqual(trained.run.max_cost.amount, 5)
        self.assertEqual(trained.run.reserved.currency, models.MoneyCurrency.usd)
        self.assertEqual(trained.run.quote.per_hour.amount, 0.7134)
        self.assertIsNone(trained.run.charged)

    def test_train_model_without_evaluations_sends_none_and_the_client_makes_the_key(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, [{"json": TRAINED}])
        ) as client:
            client.evals.train_model(
                "d4c-s1",
                recipe="train-a",
                datasets=[{"id": "ds_1", "role": "train"}],
                gpu="fake-gpu-24",
                region="EU-RO-1",
            )
        body = json.loads(seen[0].content)
        self.assertEqual(
            body,
            {
                "name": "d4c-s1",
                "recipe": "train-a",
                "datasets": [{"id": "ds_1", "role": "train"}],
                "params": {},
                "run": {"gpu": "fake-gpu-24", "region": "EU-RO-1"},
            },
        )
        self.assertNotIn("evaluate", body)
        self.assertTrue(seen[0].headers["idempotency-key"].startswith("evals.train-model:"))

    def test_estimate_model_writes_nothing_and_shows_the_money_with_its_currency(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {
                "json": {
                    "seconds": 860,
                    "quote": QUOTE,
                    "max_eur": 10,
                    "max_cost": {"amount": 10, "currency": "usd"},
                }
            },
            {
                "json": {
                    "seconds": 192,
                    "quote": {"eur_per_hour": 0.7134, "locked_until": "2026-12-12T10:05:00Z"},
                    "max_eur": 1.43,
                }
            },
        ]
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, responses)
        ) as client:
            estimate = client.evals.estimate_model(
                recipe="train-a",
                datasets=[{"id": "ds_1", "role": "train"}],
                gpu="fake-gpu-24",
                region="EU-RO-1",
                params={"epochs": "20"},
            )
            old = client.evals.estimate_model(
                recipe="train-a",
                datasets=[{"id": "ds_1", "role": "train"}],
                gpu="fake-gpu-24",
                region="EU-RO-1",
            )
        self.assertEqual(seen[0].url.path, "/v1/evals/models/estimate")
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "recipe": "train-a",
                "datasets": [{"id": "ds_1", "role": "train"}],
                "gpu": "fake-gpu-24",
                "region": "EU-RO-1",
                "params": {"epochs": "20"},
            },
        )
        # An estimate writes nothing: no key of its own.
        self.assertNotIn("idempotency-key", seen[0].headers)
        assert estimate.max_cost is not None
        assert estimate.quote.per_hour is not None
        self.assertEqual(estimate.seconds, 860)
        self.assertEqual(estimate.max_eur, 10)
        self.assertEqual(estimate.max_cost.amount, 10)
        self.assertEqual(estimate.quote.per_hour.amount, 0.7134)
        # A reply without the twins has the old fields.
        self.assertIsNone(old.max_cost)
        self.assertIsNone(old.quote.per_hour)
        self.assertEqual(old.max_eur, 1.43)

    def test_continue_and_cancel_keep_the_callers_key_and_send_the_run_only_when_it_changes(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": {**TRAINED, "name": "d4c-s2"}},
            {"json": {**TRAINED, "name": "d4c-s2"}},
            {"json": {**TRAINED, "status": "cancelled"}},
            {"json": {**TRAINED, "status": "cancelled"}},
        ]
        run = {"gpu": "fake-gpu-48", "region": "EU-DE-1", "max_eur": 20, "max_minutes": 90}
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, responses)
        ) as client:
            client.evals.continue_model(MODEL_ID, "d4c-s2")
            client.evals.continue_model(
                MODEL_ID,
                "d4c-s2",
                run=run,
                idempotency_key="continue-1",
            )
            cancelled = client.evals.cancel_model(
                MODEL_ID,
                idempotency_key="stop-1",
            )
            client.evals.cancel_model(MODEL_ID)
        self.assertEqual(seen[0].url.path, "/v1/evals/models/continue")
        self.assertEqual(seen[0].url.params["id"], MODEL_ID)
        self.assertEqual(json.loads(seen[0].content), {"name": "d4c-s2"})
        self.assertTrue(seen[0].headers["idempotency-key"].startswith("evals.continue-model:"))
        self.assertEqual(json.loads(seen[1].content), {"name": "d4c-s2", "run": run})
        self.assertEqual(seen[1].headers["idempotency-key"], "continue-1")
        self.assertEqual(seen[2].url.path, "/v1/evals/models/cancel")
        self.assertEqual(seen[2].url.params["id"], MODEL_ID)
        self.assertEqual(seen[2].headers["idempotency-key"], "stop-1")
        self.assertEqual(cancelled.status, models.EvalModelStatus.cancelled)
        self.assertTrue(seen[3].headers["idempotency-key"].startswith("evals.cancel-model:"))

    def test_model_logs_passes_the_cursor_and_the_last_page_has_one_too(self) -> None:
        seen: list[httpx.Request] = []
        line = {
            "at": "2026-12-12T09:00:00Z",
            "level": "info",
            "source": "model",
            "text": "step",
        }
        responses: list[dict[str, Any]] = [
            {
                "json": {
                    "object": "list",
                    "data": [line, line],
                    "has_more": True,
                    "next_cursor": "c0.2",
                    "status": "running",
                }
            },
            {
                "json": {
                    "object": "list",
                    "data": [line],
                    "has_more": False,
                    "next_cursor": "c0.3",
                    "status": "done",
                }
            },
        ]
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, responses)
        ) as client:
            first = client.evals.model_logs(MODEL_ID)
            second = client.evals.model_logs(
                MODEL_ID,
                cursor=first.next_cursor,
            )
        self.assertNotIn("cursor", seen[0].url.params)
        self.assertEqual(seen[1].url.params["cursor"], "c0.2")
        self.assertTrue(first.has_more)
        self.assertFalse(second.has_more)
        self.assertEqual(second.next_cursor, "c0.3")
        self.assertEqual(second.status, models.EvalModelStatus.done)

    def test_add_run_keeps_the_params_and_the_arms_model_on_the_arm(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, [{"json": with_run_arm()}])
        ) as client:
            client.evals.experiments.boxes.add_run(
                EXPERIMENT_ID,
                "rf-1",
                model="detector-a",
                gpu="fake-gpu-24",
                region="EU-RO-1",
                max_eur=5,
                arm_model="detector-a checkpoint 3",
                params={"imgsz": "1280"},
                idempotency_key="arm-1",
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "name": "rf-1",
                "run": {
                    "model": "detector-a",
                    "gpu": "fake-gpu-24",
                    "region": "EU-RO-1",
                    "max_eur": 5,
                },
                "model": "detector-a checkpoint 3",
                "params": {"imgsz": "1280"},
            },
        )
        self.assertEqual(seen[0].headers["idempotency-key"], "arm-1")


class AsyncTrainingRunParameterTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_wrappers_send_the_same_parameters(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": TRAINED},
            {"json": {**TRAINED, "name": "d4c-s2"}},
            {"json": {**TRAINED, "status": "cancelled"}},
        ]
        async with AsyncLbbClient(
            "http://h", graph="drawings", transport=capturing_transport(seen, responses)
        ) as client:
            await client.evals.train_model(
                "d4c-s1",
                recipe="train-a",
                datasets=[{"id": "ds_1", "role": "train"}],
                gpu="fake-gpu-24",
                region="EU-RO-1",
                evaluate=[{"dataset": "ds_eval"}],
                max_eur=5,
                max_minutes=60,
                idempotency_key="train-1",
            )
            await client.evals.continue_model(
                MODEL_ID,
                "d4c-s2",
                run={"gpu": "fake-gpu-48", "region": "EU-DE-1"},
                idempotency_key="continue-1",
            )
            cancelled = await client.evals.cancel_model(
                MODEL_ID,
                idempotency_key="stop-1",
            )
        body = json.loads(seen[0].content)
        self.assertEqual(body["evaluate"], [{"dataset": "ds_eval"}])
        self.assertEqual(body["run"]["max_eur"], 5)
        self.assertEqual(body["run"]["max_minutes"], 60)
        self.assertEqual(seen[0].headers["idempotency-key"], "train-1")
        self.assertEqual(
            json.loads(seen[1].content),
            {"name": "d4c-s2", "run": {"gpu": "fake-gpu-48", "region": "EU-DE-1"}},
        )
        self.assertEqual(seen[1].headers["idempotency-key"], "continue-1")
        self.assertEqual(seen[2].headers["idempotency-key"], "stop-1")
        self.assertEqual(cancelled.status, models.EvalModelStatus.cancelled)


if __name__ == "__main__":
    unittest.main()
