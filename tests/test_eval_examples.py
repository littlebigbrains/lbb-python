"""Examples datasets (``client.evals.examples`` and the profile and report
routes of ``client.evals.datasets``): each method's route, query, body and
idempotency key, ``all`` following the cursor, the reasons of a refused save
and the answer types (sync and async)."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx
from pydantic import ValidationError

import lbb
from lbb import AsyncLbbClient, LbbClient, LbbError, models

DS = "ds_1765263000000a1b2c3d4e5f6"
EX = "ex_0123456789abcdef01234567"
REV = "rv_aaaaaaaaaaaaaaaaaaaaaaaa"
SHA = "a" * 64
PROFILE: dict[str, Any] = {"v": 1, "slots": [], "labels": []}

DATASET: dict[str, Any] = {
    "id": DS,
    "object": "eval_dataset",
    "created": "2026-12-09T10:00:00Z",
    "name": "plans",
    "kind": "examples",
    "item_count": 0,
    "storage": "graph",
    "profile": PROFILE,
    "profile_rev": 1,
    "origin": {"kind": "upload"},
    "counts": {"examples": 0, "by_status": {}, "by_split": {}},
}

SAVED: dict[str, Any] = {
    "object": "example_save",
    "dataset": DS,
    "commit_seq": 12,
    "results": [
        {"key": "plan-01", "id": EX, "outcome": "created", "rev": REV, "annotation_ids": ["a1"]}
    ],
}

READ: dict[str, Any] = {
    "object": "example",
    "dataset": DS,
    "id": EX,
    "rev": REV,
    "commit_seq": 12,
    "example": {
        "key": "plan-01",
        "status": "todo",
        "slots": [{"name": "image", "file": SHA, "width": 640, "height": 480}],
        "annotations": [
            {
                "id": "a1",
                "body": {"kind": "label", "label": "Flow"},
                "selector": {"t": "polyline", "v": [[0, 0], [10, 10]]},
                "stance": "gold",
                "agent": "account:42",
                "via": "mcp",
            }
        ],
        "judgments": [],
    },
    "files": [{"sha256": SHA, "name": "p.png", "bytes": 3}],
}


def summary(key: str) -> dict[str, Any]:
    return {
        "id": EX,
        "key": key,
        "status": "done",
        "position": 0,
        "annotations": 2,
        "judgments": 0,
        "uncertain": False,
    }


PAGE_ONE: dict[str, Any] = {
    "object": "example_list",
    "dataset": DS,
    "data": [summary("a")],
    "has_more": True,
    "next_cursor": "c1",
}
PAGE_TWO: dict[str, Any] = {
    "object": "example_list",
    "dataset": DS,
    "data": [summary("b")],
    "has_more": False,
}

HISTORY: dict[str, Any] = {
    "object": "example_history",
    "dataset": DS,
    "id": EX,
    "commits": [{"seq": 12, "at": "2026-12-09T10:00:00Z", "added": 5, "removed": 0}],
    "has_more": False,
}

DELETED: dict[str, Any] = {"id": EX, "object": "example", "deleted": True, "commit_seq": 13}

ADJUDICATION: dict[str, Any] = {
    "mode": "majority",
    "raters": 2,
    "items": [{"result": "decisive", "judgments": ["j1", "j2"], "gold": "g1"}],
    "resolved": False,
}
JUDGED: dict[str, Any] = {
    "object": "example",
    "dataset": DS,
    "id": EX,
    "rater": "account:42",
    "annotation_ids": ["j1"],
    "commit_seq": 14,
    "adjudication": ADJUDICATION,
}
ADJUDICATED: dict[str, Any] = {
    "object": "example",
    "dataset": DS,
    "id": EX,
    "adjudication": {**ADJUDICATION, "mode": "owner", "resolved": True},
}

REPORT: dict[str, Any] = {
    "object": "examples_report",
    "dataset": DS,
    "profile_rev": 2,
    "counts": {"examples": 3, "by_status": {"done": 3}, "by_split": {"unassigned": 3}},
    "queues": {"todo": 0, "disagree": 1, "uncertain": 0, "audit": 3, "proposals": 0},
    "agreement": {
        "examples_judged": 3,
        "items": 4,
        "with_majority": 3,
        "share_with_majority": 0.75,
        "examples_all_items_with_majority": 2,
        "kappa": 0.5,
        "judgments": 8,
        "abstain": 0,
        "tie": 0,
    },
    "labels": [{"code": 1, "name": "Flow", "selectors": ["polyline"]}],
}

EXAMPLE_WRITE: dict[str, Any] = {
    "key": "plan-01",
    "status": "todo",
    "slots": [{"name": "image", "file": SHA}],
    "annotations": [
        {
            "id": "a1",
            "body": {"kind": "label", "label": "Flow"},
            "selector": {"t": "polyline", "v": [[0, 0], [10, 10]]},
        }
    ],
}

ANSWERS: list[dict[str, Any]] = [
    DATASET,  # datasets.create (examples)
    {**DATASET, "profile_rev": 2},  # datasets.update_profile
    DATASET,  # datasets.get
    REPORT,  # datasets.report
    SAVED,  # examples.save
    PAGE_ONE,  # examples.list
    PAGE_ONE,  # examples.all, first page
    PAGE_TWO,  # examples.all, second page
    READ,  # examples.get
    HISTORY,  # examples.history
    DELETED,  # examples.delete
    JUDGED,  # examples.judge
    ADJUDICATED,  # examples.adjudicate
]

ROUTES = [
    ("POST", "/v1/evals/datasets"),
    ("POST", "/v1/evals/datasets/profile"),
    ("GET", "/v1/evals/datasets/get"),
    ("GET", "/v1/evals/datasets/report"),
    ("POST", "/v1/evals/examples"),
    ("GET", "/v1/evals/examples"),
    ("GET", "/v1/evals/examples"),
    ("GET", "/v1/evals/examples"),
    ("GET", "/v1/evals/examples/get"),
    ("GET", "/v1/evals/examples/history"),
    ("DELETE", "/v1/evals/examples"),
    ("POST", "/v1/evals/examples/judgments"),
    ("POST", "/v1/evals/examples/adjudicate"),
]


def capturing_transport(
    captured: list[httpx.Request], responses: list[dict[str, Any]]
) -> httpx.MockTransport:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=queue.pop(0) if queue else {})

    return httpx.MockTransport(handler)


def refusing_transport(status: int, body: dict[str, Any]) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(status, json=body))


NOT_ENABLED: dict[str, Any] = {
    "error": {
        "type": "conflict_error",
        "code": "examples_not_enabled",
        "message": "examples datasets are off on this server",
    }
}
INVALID: dict[str, Any] = {
    "error": {
        "type": "invalid_request_error",
        "code": "example_invalid",
        "message": "the example breaks 1 rule",
        "param": None,
        "request_id": "req_1",
        "details": [
            {
                "example": "plan-01",
                "annotation": "a1",
                "path": "selector",
                "message": "polyline not allowed for Valve",
                "code": "selector_not_allowed",
            }
        ],
    }
}


class EvalExamplesTests(unittest.TestCase):
    def check(self, seen: list[httpx.Request], answers: list[Any]) -> None:
        self.assertEqual([(r.method, r.url.path) for r in seen], ROUTES)
        create, profile, get, report, save, listed, first, second = seen[:8]
        read, history, delete, judge, adjudicate = seen[8:]

        # datasets
        self.assertEqual(
            json.loads(create.content),
            {
                "name": "plans",
                "kind": "examples",
                "template": "vision.measure",
                "origin": {"kind": "upload"},
            },
        )
        self.assertTrue(create.headers["idempotency-key"].startswith("eval-datasets.create:"))
        self.assertEqual(
            json.loads(profile.content), {"id": DS, "profile": PROFILE, "expected_rev": 1}
        )
        self.assertTrue(profile.headers["idempotency-key"].startswith("eval-datasets.profile:"))
        self.assertEqual(get.url.params["id"], DS)
        self.assertEqual(report.url.params["id"], DS)
        self.assertEqual(report.content, b"")
        self.assertNotIn("idempotency-key", report.headers)

        # examples
        self.assertEqual(
            json.loads(save.content),
            {"dataset": DS, "examples": [EXAMPLE_WRITE], "via": "mcp"},
        )
        self.assertEqual(save.headers["idempotency-key"], "save-1")
        self.assertEqual(
            dict(listed.url.params),
            {
                "graph": "plans",
                "dataset": DS,
                "status": "done",
                "split": "unassigned",
                "label": "Flow",
                "queue": "disagree",
                "resolved": "false",
                "limit": "1",
                "cursor": "c0",
            },
        )
        self.assertNotIn("idempotency-key", listed.headers)
        self.assertEqual(
            dict(first.url.params),
            {"graph": "plans", "dataset": DS, "queue": "disagree", "resolved": "true", "limit": "1"},
        )
        self.assertEqual(second.url.params["cursor"], "c1")
        self.assertEqual(second.url.params["dataset"], DS)
        self.assertEqual(
            dict(read.url.params),
            {"graph": "plans", "dataset": DS, "example": "plan-01", "as_of_commit_seq": "11"},
        )
        self.assertEqual(
            dict(history.url.params),
            {"graph": "plans", "dataset": DS, "example": "plan-01", "limit": "5", "cursor": "h1"},
        )
        self.assertEqual(
            dict(delete.url.params), {"graph": "plans", "dataset": DS, "example": EX}
        )
        self.assertEqual(delete.content, b"")
        self.assertTrue(delete.headers["idempotency-key"].startswith("eval-examples.delete:"))
        self.assertEqual(
            json.loads(judge.content),
            {
                "dataset": DS,
                "example": "plan-01",
                "annotations": [{"body": {"kind": "abstain"}}],
                "rater": "alice",
                "via": "mcp",
            },
        )
        self.assertTrue(judge.headers["idempotency-key"].startswith("eval-examples.judge:"))
        self.assertEqual(
            json.loads(adjudicate.content), {"dataset": DS, "example": EX, "pick": ["j1"]}
        )
        self.assertTrue(
            adjudicate.headers["idempotency-key"].startswith("eval-examples.adjudicate:")
        )

        # answers
        made, updated, got, rep = answers[:4]
        for dataset in (made, updated, got):
            self.assertIsInstance(dataset, lbb.EvalExamplesDataset)
            self.assertIsInstance(dataset, models.EvalDataset)
            self.assertEqual(dataset.kind, models.EvalDatasetKind.examples)
        self.assertEqual(made.profile_rev, 1)
        self.assertEqual(made.profile, PROFILE)
        self.assertEqual(made.origin.kind, lbb.EvalExampleOriginKind.upload)
        self.assertEqual(made.counts.examples, 0)
        self.assertEqual(updated.profile_rev, 2)
        self.assertEqual(got.counts.by_status, {})
        self.assertIsInstance(rep, lbb.EvalExamplesReport)
        self.assertEqual(rep.queues.disagree, 1)
        self.assertEqual(rep.agreement.kappa, 0.5)
        self.assertEqual(rep.labels[0].name, "Flow")

        saved, page, every, got_example, hist, deleted, judged, adjudicated = answers[4:]
        self.assertIsInstance(saved, lbb.EvalExamplesSaved)
        self.assertEqual(saved.commit_seq, 12)
        self.assertEqual(saved.results[0].id, EX)
        self.assertIs(saved.results[0].outcome, lbb.EvalExampleSaveOutcome.created)
        self.assertEqual(saved.results[0].rev, REV)
        self.assertEqual(page.next_cursor, "c1")
        self.assertEqual([row.key for row in every], ["a", "b"])
        self.assertIsInstance(every[0], lbb.EvalExampleSummary)
        self.assertIsInstance(got_example, lbb.EvalExampleRead)
        self.assertEqual(got_example.rev, REV)
        self.assertIs(got_example.example.status, lbb.EvalExampleStatus.todo)
        self.assertEqual(got_example.example.slots[0].width, 640)
        annotation = got_example.example.annotations[0]
        self.assertEqual(annotation.body.kind, "label")
        self.assertEqual(annotation.body.label, "Flow")
        self.assertEqual(annotation.selector, {"t": "polyline", "v": [[0, 0], [10, 10]]})
        self.assertIs(annotation.stance, lbb.EvalExampleStance.gold)
        self.assertEqual(annotation.via, "mcp")
        self.assertEqual(got_example.files[0].bytes, 3)
        self.assertIsNone(got_example.adjudication)
        self.assertIsInstance(hist, lbb.EvalExampleHistory)
        self.assertEqual(hist.commits[0].seq, 12)
        self.assertIsInstance(deleted, lbb.EvalExampleDeleted)
        self.assertTrue(deleted.deleted)
        self.assertIsInstance(judged, lbb.EvalExampleJudged)
        self.assertEqual(judged.rater, "account:42")
        self.assertIs(judged.adjudication.items[0].result, lbb.EvalExampleItemResult.decisive)
        self.assertEqual(judged.adjudication.items[0].gold, "g1")
        self.assertIsInstance(adjudicated, lbb.EvalExampleJudged)
        self.assertTrue(adjudicated.adjudication.resolved)
        self.assertIsNone(adjudicated.rater)

    def test_each_method_sends_its_route_query_body_and_key(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="plans", transport=capturing_transport(seen, ANSWERS)
        ) as client:
            datasets, examples = client.evals.datasets, client.evals.examples
            answers: list[Any] = [
                datasets.create(
                    "plans",
                    kind="examples",
                    template="vision.measure",
                    origin={"kind": "upload"},
                ),
                datasets.update_profile(DS, PROFILE, 1),
                datasets.get(DS),
                datasets.report(DS),
                examples.save(DS, [EXAMPLE_WRITE], via="mcp", idempotency_key="save-1"),
                examples.list(
                    DS,
                    status="done",
                    split="unassigned",
                    label="Flow",
                    queue="disagree",
                    resolved=False,
                    limit=1,
                    cursor="c0",
                ),
                list(examples.all(DS, queue="disagree", resolved=True, limit=1)),
                examples.get(DS, "plan-01", as_of_commit_seq=11),
                examples.history(DS, "plan-01", limit=5, cursor="h1"),
                examples.delete(DS, EX),
                examples.judge(
                    DS,
                    "plan-01",
                    [{"body": {"kind": "abstain"}}],
                    rater="alice",
                    via="mcp",
                ),
                examples.adjudicate(DS, EX, pick=["j1"]),
            ]
        self.check(seen, answers)


class EvalExamplesDatasetTests(unittest.TestCase):
    def test_a_values_or_boxes_dataset_keeps_its_class_and_fields(self) -> None:
        seen: list[httpx.Request] = []
        values = {**DATASET, "kind": "values", "profile_rev": None}
        boxes = {**DATASET, "kind": "boxes", "storage": "graph"}
        with LbbClient(
            "http://h", transport=capturing_transport(seen, [values, boxes, values])
        ) as client:
            made = client.evals.datasets.create("sinks", items=[])
            read = client.evals.datasets.get(DS)
            paged = client.evals.datasets.get(DS, limit=5)
        for dataset in (made, read, paged):
            self.assertIs(type(dataset), models.EvalDataset)
        self.assertEqual(
            json.loads(seen[0].content), {"name": "sinks", "kind": "values", "items": []}
        )
        self.assertIs(read.kind, models.EvalDatasetKind.boxes)

    def test_an_examples_dataset_in_a_list_stays_a_plain_dataset(self) -> None:
        seen: list[httpx.Request] = []
        answer = {"object": "list", "data": [DATASET], "has_more": False}
        with LbbClient("http://h", transport=capturing_transport(seen, [answer])) as client:
            page = client.evals.datasets.list()
        self.assertEqual(page.data[0].kind, models.EvalDatasetKind.examples)
        self.assertIsInstance(page.data[0], models.EvalDataset)

    def test_create_refuses_fields_of_the_other_kind(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, [])) as client:
            datasets = client.evals.datasets
            with self.assertRaisesRegex(ValueError, "template, origin are for"):
                datasets.create("sinks", template="vision.measure", origin={"kind": "upload"})
            with self.assertRaisesRegex(ValueError, "no items, install or source"):
                datasets.create("plans", kind="examples", items=[{"name": "x"}])
            with self.assertRaisesRegex(ValueError, "no items, install or source"):
                datasets.create("plans", kind="examples", source={"kind": "test", "id": "w"})
        self.assertEqual(seen, [])

    def test_create_from_a_profile_sends_the_profile_and_an_origin(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, [DATASET])) as client:
            client.evals.datasets.create(
                "plans",
                kind="examples",
                profile=PROFILE,
                origin={"kind": "synthetic"},
                idempotency_key="k1",
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "name": "plans",
                "kind": "examples",
                "profile": PROFILE,
                "origin": {"kind": "synthetic"},
            },
        )
        self.assertEqual(seen[0].headers["idempotency-key"], "k1")

    def test_resolved_goes_on_the_wire_as_true_or_false(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, [PAGE_TWO] * 3)) as client:
            client.evals.examples.list(DS, resolved=True)
            client.evals.examples.list(DS, resolved=False)
            client.evals.examples.list(DS)
        self.assertEqual([r.url.params.get("resolved") for r in seen], ["true", "false", None])

    def test_a_filter_takes_an_enum_member(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, [PAGE_TWO])) as client:
            client.evals.examples.list(
                DS, status=lbb.EvalExampleStatus.in_progress, split=lbb.EvalExampleSplit.holdout
            )
        self.assertEqual(seen[0].url.params["status"], "in_progress")
        self.assertEqual(seen[0].url.params["split"], "holdout")


class EvalExamplesAnswerTests(unittest.TestCase):
    def test_a_newer_server_adds_fields_and_values_without_breaking_the_parse(self) -> None:
        newer = {
            **READ,
            "added_later": {"x": 1},
            "example": {
                **READ["example"],
                "status": "archived",
                "split": "calibration",
                "annotations": [
                    {
                        **READ["example"]["annotations"][0],
                        "stance": "hint",
                        "body": {"kind": "ocr", "text": "Valve"},
                    }
                ],
            },
        }
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, [newer])) as client:
            read = client.evals.examples.get(DS, "plan-01")
        self.assertEqual(read.model_extra, {"added_later": {"x": 1}})
        self.assertEqual(read.example.status, "archived")
        self.assertEqual(read.example.split, "calibration")
        annotation = read.example.annotations[0]
        self.assertEqual(annotation.stance, "hint")
        self.assertEqual(annotation.body.kind, "ocr")
        self.assertEqual(annotation.body.model_extra, {"text": "Valve"})

    def test_a_preference_body_and_a_value_body_parse(self) -> None:
        pair = lbb.EvalExampleBody.model_validate(
            {"kind": "preference", "a": "a1", "b": "a2", "outcome": "tie", "margin": 2}
        )
        self.assertIs(pair.outcome, lbb.EvalExampleOutcome.tie)
        self.assertEqual((pair.a, pair.b, pair.margin), ("a1", "a2", 2))
        value = lbb.EvalExampleBody.model_validate(
            {"kind": "value", "property": "width", "value": 2.5, "unit": "m", "accept": ["2.5"]}
        )
        self.assertEqual((value.property, value.value, value.unit, value.accept), ("width", 2.5, "m", ["2.5"]))
        self.assertEqual(lbb.EvalExampleBody.model_validate({"kind": "abstain"}).kind, "abstain")

    def test_the_examples_types_are_public(self) -> None:
        for name in (
            "EvalExamplesDataset",
            "EvalExampleRead",
            "EvalExampleList",
            "EvalExamplesReport",
            "EvalExampleStatus",
        ):
            self.assertIn(name, lbb.__all__)
            self.assertTrue(hasattr(lbb, name))
        self.assertTrue(issubclass(lbb.EvalExamplesDataset, models.EvalDataset))


class RefusedExamplesTests(unittest.TestCase):
    def test_a_refused_save_keeps_the_code_and_the_reasons_of_the_server(self) -> None:
        with LbbClient(
            "http://h", transport=refusing_transport(400, INVALID), max_retries=0
        ) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.examples.save(DS, [EXAMPLE_WRITE])
        error = raised.exception
        self.assertEqual(error.status_code, 400)
        self.assertEqual(error.code, "example_invalid")
        self.assertEqual(error.request_id, "req_1")
        self.assertEqual(error.details[0]["code"], "selector_not_allowed")
        self.assertEqual(error.details[0]["example"], "plan-01")
        self.assertEqual(error.details[0]["annotation"], "a1")
        self.assertEqual(error.details[0]["path"], "selector")

    def test_a_server_with_examples_off_answers_409_examples_not_enabled(self) -> None:
        with LbbClient(
            "http://h", transport=refusing_transport(409, NOT_ENABLED), max_retries=0
        ) as client:
            calls = (
                lambda: client.evals.examples.list(DS),
                lambda: client.evals.examples.get(DS, "plan-01"),
                lambda: client.evals.datasets.create("plans", kind="examples", template="pref.pairs"),
                lambda: client.evals.datasets.report(DS),
            )
            for call in calls:
                with self.assertRaises(LbbError) as raised:
                    call()
                self.assertEqual(raised.exception.status_code, 409)
                self.assertEqual(raised.exception.code, "examples_not_enabled")

    def test_the_other_conflicts_keep_their_codes(self) -> None:
        for code, call in (
            ("example_rev_mismatch", lambda c: c.evals.datasets.update_profile(DS, PROFILE, 1)),
            ("profile_in_use", lambda c: c.evals.datasets.update_profile(DS, PROFILE, 1)),
            ("rater_twice", lambda c: c.evals.examples.judge(DS, "plan-01", [])),
        ):
            body = {"error": {"type": "conflict_error", "code": code, "message": "no"}}
            with LbbClient(
                "http://h", transport=refusing_transport(409, body), max_retries=0
            ) as client:
                with self.assertRaises(LbbError) as raised:
                    call(client)
            self.assertEqual(raised.exception.code, code)

    def test_a_profile_in_use_answer_carries_its_counts(self) -> None:
        body = {
            "error": {
                "type": "conflict_error",
                "code": "profile_in_use",
                "message": "2 annotations use the label Flow",
                "details": {"label": "Flow", "annotations": 2},
            }
        }
        with LbbClient(
            "http://h", transport=refusing_transport(409, body), max_retries=0
        ) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.datasets.update_profile(DS, PROFILE, 1)
        self.assertEqual(raised.exception.details, {"label": "Flow", "annotations": 2})


class AsyncEvalExamplesTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_awaits_each_method(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h", graph="plans", transport=capturing_transport(seen, ANSWERS)
        ) as client:
            datasets, examples = client.evals.datasets, client.evals.examples
            answers: list[Any] = [
                await datasets.create(
                    "plans",
                    kind="examples",
                    template="vision.measure",
                    origin={"kind": "upload"},
                ),
                await datasets.update_profile(DS, PROFILE, 1),
                await datasets.get(DS),
                await datasets.report(DS),
                await examples.save(DS, [EXAMPLE_WRITE], via="mcp", idempotency_key="save-1"),
                await examples.list(
                    DS,
                    status="done",
                    split="unassigned",
                    label="Flow",
                    queue="disagree",
                    resolved=False,
                    limit=1,
                    cursor="c0",
                ),
                [row async for row in examples.all(DS, queue="disagree", resolved=True, limit=1)],
                await examples.get(DS, "plan-01", as_of_commit_seq=11),
                await examples.history(DS, "plan-01", limit=5, cursor="h1"),
                await examples.delete(DS, EX),
                await examples.judge(
                    DS,
                    "plan-01",
                    [{"body": {"kind": "abstain"}}],
                    rater="alice",
                    via="mcp",
                ),
                await examples.adjudicate(DS, EX, pick=["j1"]),
            ]
        EvalExamplesTests().check(seen, answers)

    async def test_the_async_client_parses_an_examples_dataset_and_keeps_other_kinds(self) -> None:
        seen: list[httpx.Request] = []
        values = {**DATASET, "kind": "values"}
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport(seen, [DATASET, values, values])
        ) as client:
            examples = await client.evals.datasets.get(DS)
            plain = await client.evals.datasets.get(DS)
            made = await client.evals.datasets.create("sinks", items=[])
        self.assertIsInstance(examples, lbb.EvalExamplesDataset)
        self.assertIs(type(plain), models.EvalDataset)
        self.assertIs(type(made), models.EvalDataset)

    async def test_the_async_client_refuses_a_save_with_its_reasons(self) -> None:
        async with AsyncLbbClient(
            "http://h", transport=refusing_transport(400, INVALID), max_retries=0
        ) as client:
            with self.assertRaises(LbbError) as raised:
                await client.evals.examples.save(DS, [EXAMPLE_WRITE])
            self.assertEqual(raised.exception.code, "example_invalid")
            self.assertEqual(raised.exception.details[0]["code"], "selector_not_allowed")

    async def test_the_async_create_refuses_fields_of_the_other_kind(self) -> None:
        async with AsyncLbbClient("http://h", transport=capturing_transport([], [])) as client:
            with self.assertRaises(ValueError):
                await client.evals.datasets.create("sinks", template="pref.pairs")


if __name__ == "__main__":
    unittest.main()


MEASUREMENT: dict[str, Any] = {
    "object": "measurements",
    "dataset": DS,
    "profile_rev": 1,
    "measurement": "length",
    "quantity": "length",
    "group_by": ["group", "label"],
    "labels": ["Line"],
    "unit": "m",
    "scaled": True,
    "commit_seq": 21,
    "complete": False,
    "account": {
        "examples": 5,
        "measured": 3,
        "not_done": {"todo": 1, "in_progress": 0, "skipped": 1},
        "saving": 0,
        "invalid": 0,
        "uncalibrated": 2,
        "uncalibrated_examples": 1,
        "left_out": [{"example": "plan-03", "reason": "uncalibrated"}],
    },
    "total_groups": 1,
    "groups": [
        {
            "key": {"group": "Level 0", "label": "Line"},
            "value": 7.0,
            "examples": 2,
            "annotations": 3,
        }
    ],
    "has_more": False,
}
CAPABLE: dict[str, Any] = {"capabilities": ["evals_measurements_v1"]}


def group_row(name: str) -> dict[str, Any]:
    return {"key": {"group": name}, "value": 1.0, "examples": 1, "annotations": 1}


REPORT_INPUT = {
    "release": "rel_" + "a" * 24,
    "root_digest": "blake3:" + SHA,
    "graph_epoch": "18446744073709551615",
    "task": "route",
    "baseline_sha256": SHA,
    "candidate_sha256": "b" * 64,
}
REPORT_ARM = dict(
    examples=1, predicted=0, failed=1, accuracy=0, macro_f1=0, calibrated=0, ece=None, brier=None
)
REPORT = dict(
    object="example_classification_report",
    dataset=DS,
    release=REPORT_INPUT["release"],
    root_digest=REPORT_INPUT["root_digest"],
    graph_epoch=REPORT_INPUT["graph_epoch"],
    task="route",
    split="test",
    attribution="unverified",
    promotion_eligible=False,
    groups=1,
    baseline=dict(REPORT_ARM, sha256=SHA),
    candidate=dict(REPORT_ARM, sha256="b" * 64),
    accuracy_delta=0,
    ci_low=None,
    ci_high=None,
    scorer="classify#c1",
    params="fixture",
)
REPORT_CAP = {"capabilities": ["examples_classification_report_v1"]}


class ClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_uses_the_same_pins_sync_and_async(self) -> None:
        seen: list[httpx.Request] = []
        transport = capturing_transport(seen, [REPORT_CAP, REPORT, REPORT_CAP, REPORT])
        with LbbClient("http://h", graph="plans", transport=transport) as client:
            report = client.evals.examples.classification_report(DS, **REPORT_INPUT)
        async with AsyncLbbClient("http://h", graph="plans", transport=transport) as other:
            self.assertEqual(
                await other.evals.examples.classification_report(DS, **REPORT_INPUT), report
            )
        self.assertIsInstance(report, lbb.EvalClassificationReport)
        self.assertFalse(report.promotion_eligible)
        self.assertIsNone(report.ci_low)
        self.assertIsNone(report.baseline.ece)
        self.assertEqual(len(seen), 4)
        for req in seen[1::2]:
            self.assertEqual(req.method, "GET")
            self.assertEqual(req.content, b"")
            self.assertEqual(req.url.path, "/v1/evals/examples/classification-report")
            self.assertEqual(dict(req.url.params), dict(REPORT_INPUT, graph="plans", dataset=DS))

    def test_missing_report_capability(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, [CAPABLE])) as client:
            with self.assertRaises(lbb.LbbCapabilityError):
                client.evals.examples.classification_report(DS, **REPORT_INPUT)
        self.assertEqual([r.url.path for r in seen], ["/version"])


ROUTE_CAP = {"capabilities": ["examples_route_comparison_v1"]}
ROUTE_PATH = "/v1/evals/examples/route-comparison"
ROUTE_RELEASE = {
    "dataset": DS,
    "release": "rel_" + "a" * 24,
    "root_digest": "blake3:" + SHA,
    "graph_epoch": "18446744073709551615",
}
ROUTE_PINS = {
    "model": "mdl_" + "1" * 24,
    "adapter_sha256": SHA,
    "base_sha256": "b" * 64,
    "config_sha256": "c" * 64,
}
ROUTE_ESTIMATE_INPUT = {**ROUTE_RELEASE, "model": ROUTE_PINS["model"]}
ROUTE_RUN_INPUT = {
    **ROUTE_RELEASE,
    "expected_jev": {"provider": "typesafe", "model": "jev-latest"},
    "pins": ROUTE_PINS,
    "expected_estimate_digest": "d" * 64,
    "stop_micro_usd": 1000,
}
ROUTE_REQUESTS = [
    ("route_comparison_estimate", ROUTE_ESTIMATE_INPUT),
    ("route_comparison", ROUTE_RUN_INPUT),
]
ROUTE_COMMON = {
    **ROUTE_RELEASE,
    "baseline": ROUTE_RUN_INPUT["expected_jev"],
    "candidate": ROUTE_PINS,
    "destination": "gpu_pod",
    "processor": "route-pod",
    "diagnostic_only": True,
    "qualifies": False,
    "test_rows": 2,
}
ROUTE_SPEND = {
    "estimated_micro_usd": 100, "baseline_ceiling_verified": False, "gpu_time_separate": True,
}
ROUTE_ESTIMATE = {
    **ROUTE_COMMON,
    "object": "example_route_comparison_estimate",
    "estimate_digest": ROUTE_RUN_INPUT["expected_estimate_digest"],
    "verified_training_sources": 1,
    "overlapping_test_rows": 0,
    "suggested_stop_micro_usd": 1000,
    "spend": {
        **ROUTE_SPEND,
        "baseline_estimated_micro_usd": 100,
        "candidate_estimated_micro_usd": 0,
        "candidate_per_call_micro_usd": 0,
    },
}
ROUTE_RESULT = {
    **ROUTE_COMMON,
    "object": "example_route_comparison",
    "metrics": {"accuracy_delta": 0.5},
    "spend": {**ROUTE_SPEND, "actual_micro_usd": 85, "stop_micro_usd": 1000},
}


class RouteComparisonTests(unittest.IsolatedAsyncioTestCase):
    def test_new_baseline_fields_round_trip_in_responses_but_not_in_requests(self) -> None:
        baseline = {**ROUTE_RUN_INPUT["expected_jev"], "region": "eu"}
        for model, payload in (
            (lbb.EvalExamplesRouteComparisonEstimate, ROUTE_ESTIMATE),
            (lbb.EvalExamplesRouteComparison, ROUTE_RESULT),
        ):
            with self.subTest(response=model.__name__):
                read = model.model_validate({**payload, "baseline": baseline})
                self.assertIsInstance(read.baseline, models.ModelTrialModel)
                dumped = read.model_dump(mode="json", exclude_unset=True)
                self.assertEqual(dumped["baseline"], baseline)
        with self.assertRaises(ValidationError):
            lbb.EvalExamplesRouteComparisonRequest.model_validate(
                {**ROUTE_RUN_INPUT, "expected_jev": baseline}
            )

    async def test_estimate_and_run_send_exact_pins_without_idempotency_keys(self) -> None:
        seen: list[httpx.Request] = []
        transport = capturing_transport(seen, [ROUTE_CAP, ROUTE_ESTIMATE, ROUTE_RESULT] * 2)
        headers = {"iDeMpOtEnCy-KeY": "unsupported", "x-trace-id": "trace"}
        options = {"headers": headers, "idempotency_key": "unsupported", "retry": True}
        epoch = ROUTE_RELEASE["graph_epoch"]
        with LbbClient("http://h", graph="plans", transport=transport) as client:
            estimate = client.evals.examples.route_comparison_estimate(
                lbb.EvalExamplesRouteComparisonEstimateRequest.model_validate(ROUTE_ESTIMATE_INPUT),
                expected_graph_epoch=epoch,
                options=options,
            )
            result = client.evals.examples.route_comparison(
                {**ROUTE_RUN_INPUT, "idempotency_key": "unsupported"},
                expected_graph_epoch=epoch,
                options=options,
            )
        async with AsyncLbbClient("http://h", graph="plans", transport=transport) as other:
            async_estimate = await other.evals.examples.route_comparison_estimate(
                {**ROUTE_ESTIMATE_INPUT, "idempotency_key": "unsupported"},
                expected_graph_epoch=epoch,
                options=options,
            )
            async_result = await other.evals.examples.route_comparison(
                lbb.EvalExamplesRouteComparisonRequest.model_validate(ROUTE_RUN_INPUT),
                expected_graph_epoch=epoch,
                options=options,
            )
        self.assertEqual(async_estimate, estimate)
        self.assertEqual(async_result, result)
        self.assertIsInstance(estimate, lbb.EvalExamplesRouteComparisonEstimate)
        self.assertIsInstance(estimate.candidate, lbb.EvalExamplesRouteComparisonCandidatePins)
        self.assertIsInstance(estimate.spend, lbb.EvalExamplesRouteComparisonEstimateSpend)
        self.assertEqual(estimate.estimate_digest, ROUTE_RUN_INPUT["expected_estimate_digest"])
        self.assertIsInstance(result, lbb.EvalExamplesRouteComparison)
        self.assertIsInstance(result.spend, lbb.EvalExamplesRouteComparisonSpend)
        self.assertEqual(result.spend.actual_micro_usd, 85)
        self.assertEqual(
            [(r.method, r.url.path) for r in seen],
            [("GET", "/version"), ("POST", ROUTE_PATH + "/estimate"), ("POST", ROUTE_PATH)] * 2,
        )
        for req in (seen[1], seen[2], seen[4], seen[5]):
            body = ROUTE_RUN_INPUT if req.url.path == ROUTE_PATH else ROUTE_ESTIMATE_INPUT
            self.assertEqual(json.loads(req.content), body)
            self.assertEqual(dict(req.url.params), {"graph": "plans", "expected_graph_epoch": epoch})
            self.assertNotIn("Idempotency-Key", req.headers)
            self.assertEqual(req.headers["x-trace-id"], "trace")
        self.assertTrue(options["retry"])
        self.assertIn("iDeMpOtEnCy-KeY", headers)

    async def test_both_routes_require_the_route_comparison_capability(self) -> None:
        for method, body in ROUTE_REQUESTS:
            with self.subTest(method=method):
                seen: list[httpx.Request] = []
                transport = capturing_transport(seen, [REPORT_CAP, REPORT_CAP])
                with LbbClient("http://h", transport=transport) as client:
                    with self.assertRaises(lbb.LbbCapabilityError) as sync_error:
                        getattr(client.evals.examples, method)(body)
                async with AsyncLbbClient("http://h", transport=transport) as other:
                    with self.assertRaises(lbb.LbbCapabilityError) as async_error:
                        await getattr(other.evals.examples, method)(body)
                for error in (sync_error.exception, async_error.exception):
                    self.assertEqual(error.capability, "examples_route_comparison_v1")
                self.assertEqual([r.url.path for r in seen], ["/version", "/version"])

    async def test_conflicting_epochs_are_rejected_even_before_capability_lookup(self) -> None:
        seen: list[httpx.Request] = []
        transport = capturing_transport(seen, [])
        for method, body in ROUTE_REQUESTS:
            with self.subTest(method=method):
                with LbbClient("http://h", transport=transport) as client:
                    with self.assertRaisesRegex(ValueError, "expected_graph_epoch"):
                        getattr(client.evals.examples, method)(body, expected_graph_epoch="1")
                async with AsyncLbbClient("http://h", transport=transport) as other:
                    with self.assertRaisesRegex(ValueError, "expected_graph_epoch"):
                        await getattr(other.evals.examples, method)(body, expected_graph_epoch="1")
        self.assertEqual(seen, [])

    async def test_paid_dispatch_never_retries_on_503(self) -> None:
        await self._check_run_error(503, "unavailable")

    async def test_paid_dispatch_surfaces_estimate_drift(self) -> None:
        await self._check_run_error(409, "route_comparison_estimate_changed")

    async def _check_run_error(self, status: int, code: str) -> None:
        seen: list[httpx.Request] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(req)
            if req.url.path == "/version":
                return httpx.Response(200, json=ROUTE_CAP)
            return httpx.Response(status, json={"error": {"code": code, "message": code}})

        options = {"retry": True, "max_retries": 3}
        transport = httpx.MockTransport(handler)
        with LbbClient("http://h", retry_delay=0, transport=transport) as client:
            with self.assertRaises(LbbError) as sync_error:
                client.evals.examples.route_comparison(ROUTE_RUN_INPUT, options=options)
        async with AsyncLbbClient("http://h", retry_delay=0, transport=transport) as other:
            with self.assertRaises(LbbError) as async_error:
                await other.evals.examples.route_comparison(ROUTE_RUN_INPUT, options=options)
        for error in (sync_error.exception, async_error.exception):
            self.assertEqual((error.status_code, error.code), (status, code))
        self.assertEqual([r.url.path for r in seen], ["/version", ROUTE_PATH] * 2)
        self.assertTrue(all("expected_graph_epoch" not in r.url.params for r in seen))


class MeasurementsTests(unittest.TestCase):
    def test_a_measurement_checks_the_capability_then_reads_a_page_with_its_account(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="plans",
            transport=capturing_transport(seen, [CAPABLE, MEASUREMENT, MEASUREMENT]),
        ) as client:
            page = client.evals.examples.measurements(DS, measurement="length", limit=50)
            client.evals.examples.measurements(DS)
        self.assertEqual(
            [r.url.path for r in seen],
            ["/version", "/v1/evals/measurements", "/v1/evals/measurements"],
        )
        request = seen[1]
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.url.params["dataset"], DS)
        self.assertEqual(request.url.params["measurement"], "length")
        self.assertEqual(request.url.params["limit"], "50")
        self.assertNotIn("version", request.url.params)
        self.assertNotIn("format", request.url.params)
        self.assertIsInstance(page, lbb.EvalMeasurements)
        self.assertEqual(page.unit, "m")
        self.assertTrue(page.scaled)
        self.assertFalse(page.complete)
        self.assertEqual(page.account.uncalibrated, 2)
        self.assertEqual(page.account.left_out[0].reason, "uncalibrated")
        self.assertEqual((page.groups[0].examples, page.groups[0].annotations), (2, 3))
        self.assertIsNone(page.next_cursor)

    def test_a_server_without_the_capability_raises_and_a_404_is_not_no_data(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, [{"capabilities": []}])
        ) as client:
            with self.assertRaises(lbb.LbbCapabilityError) as raised:
                client.evals.examples.measurements(DS)
        self.assertEqual(raised.exception.capability, "evals_measurements_v1")
        self.assertEqual([r.url.path for r in seen], ["/version"])
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if request.url.path == "/version":
                return httpx.Response(200, json=CAPABLE)
            return httpx.Response(
                404,
                json={
                    "error": {
                        "type": "not_found_error",
                        "code": "not_found",
                        "message": "no",
                    }
                },
            )

        with LbbClient("http://h", transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(LbbError) as missing:
                client.evals.examples.measurements(DS)
        self.assertEqual(missing.exception.status_code, 404)

    def test_the_server_refusals_keep_their_codes(self) -> None:
        for status, code in [
            (409, "examples_not_enabled"),
            (400, "measurement_units_mixed"),
        ]:

            def handler(
                request: httpx.Request, status: int = status, code: str = code
            ) -> httpx.Response:
                if request.url.path == "/version":
                    return httpx.Response(200, json=CAPABLE)
                return httpx.Response(
                    status,
                    json={
                        "error": {
                            "type": "invalid_request_error",
                            "code": code,
                            "message": "m",
                        }
                    },
                )

            with LbbClient("http://h", transport=httpx.MockTransport(handler)) as client:
                with self.assertRaises(LbbError) as raised:
                    client.evals.examples.measurements(DS, measurement="cost_total")
            self.assertEqual((raised.exception.status_code, raised.exception.code), (status, code))

    def test_measurements_all_follows_the_cursor_and_returns_every_group_once(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        pages = [
            CAPABLE,
            {
                **MEASUREMENT,
                "groups": [group_row("A"), group_row("B")],
                "total_groups": 3,
                "has_more": True,
                "next_cursor": "m1.abc",
            },
            {**MEASUREMENT, "groups": [group_row("C")], "total_groups": 3},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, pages)) as client:
            everything = client.evals.examples.measurements_all(DS, measurement="spots", limit=2)
        self.assertEqual([g.key["group"] for g in everything.groups], ["A", "B", "C"])
        self.assertFalse(everything.has_more)
        self.assertIsNone(everything.next_cursor)
        self.assertEqual(everything.account.measured, 3)
        self.assertEqual(seen[2].url.params["cursor"], "m1.abc")
        self.assertNotIn("cursor", seen[1].url.params)

    def test_the_csv_is_asked_for_by_format_and_never_comes_back_empty(self) -> None:
        csv = "group,label,value,unit,examples,annotations,complete\r\n'=1+1,Line,1,m,1,1,false\r\n"
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, [CAPABLE, {**MEASUREMENT, "groups": [], "csv": csv}, MEASUREMENT]
            ),
        ) as client:
            exported = client.evals.examples.measurements_csv(DS, measurement="length")
            self.assertEqual(exported.csv, csv)
            self.assertFalse(exported.complete)
            self.assertEqual(seen[1].url.params["format"], "measurements_csv")
            self.assertNotIn("limit", seen[1].url.params)
            self.assertNotIn("cursor", seen[1].url.params)
            with self.assertRaises(ValueError):
                client.evals.examples.measurements_csv(DS, measurement="length")

    def test_a_newer_server_adds_fields_without_breaking_the_parse(self) -> None:
        richer = {
            **MEASUREMENT,
            "later": 1,
            "account": {**MEASUREMENT["account"], "extra": True},
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, [CAPABLE, richer])
        ) as client:
            page = client.evals.examples.measurements(DS)
        self.assertEqual(page.model_extra, {"later": 1})


class AsyncMeasurementsTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_awaits_the_capability_then_each_page(self) -> None:
        seen: list[httpx.Request] = []
        pages = [
            CAPABLE,
            {
                **MEASUREMENT,
                "groups": [group_row("A")],
                "total_groups": 2,
                "has_more": True,
                "next_cursor": "m1.x",
            },
            {**MEASUREMENT, "groups": [group_row("B")], "total_groups": 2},
            {
                **MEASUREMENT,
                "groups": [],
                "csv": "value,unit,examples,annotations,complete\r\n",
            },
        ]
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen, pages)) as client:
            everything = await client.evals.examples.measurements_all(DS, measurement="spots")
            exported = await client.evals.examples.measurements_csv(DS, measurement="spots")
        self.assertEqual([g.key["group"] for g in everything.groups], ["A", "B"])
        self.assertEqual(exported.csv, "value,unit,examples,annotations,complete\r\n")
        self.assertEqual(
            [r.url.path for r in seen],
            [
                "/version",
                "/v1/evals/measurements",
                "/v1/evals/measurements",
                "/v1/evals/measurements",
            ],
        )

    async def test_the_async_client_raises_without_the_capability(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"capabilities": ["other"]}]),
        ) as client:
            with self.assertRaises(lbb.LbbCapabilityError):
                await client.evals.examples.measurements(DS)
        self.assertEqual([r.url.path for r in seen], ["/version"])
