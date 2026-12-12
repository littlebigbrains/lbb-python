"""Reported results and import of models (``client.evals.report_model_results`` and
``client.evals.import_models``): each method's route, query, body and return type, the retry of a
call that can be sent again, and the checks that happen before a request (sync and async)."""

from __future__ import annotations

import inspect
import json
import unittest
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbClient, LbbError, models
from lbb._client_base import REPORTED_RESULTS_BATCH_MAX, _EvalsNamespace

from test_client import capturing_transport  # isort: skip
from test_model_run import MODEL_ID, external_model, result_of  # isort: skip

DATASET_ID = "ds_0123456789abcdef01234567"
BUSY = {"status": 503, "json": {"error": {"message": "busy"}}}
DESCRIBED = {
    "name": "public-pool-x",
    "version": "2024-1",
    "rows": 1200,
    "digest": "sha256:" + "ab" * 32,
}


def receipt(accepted: int = 2, updated: int = 1, unchanged: int = 3) -> dict[str, Any]:
    return {
        "object": "eval_model_results",
        "model": MODEL_ID,
        "accepted": accepted,
        "updated": updated,
        "unchanged": unchanged,
        "total": accepted + updated + unchanged,
    }


def import_report(*, dry_run: bool) -> dict[str, Any]:
    return {
        "object": "eval_model_import",
        "dry_run": dry_run,
        "applied": not dry_run,
        "datasets": [
            {"name": "public-pool-x", "version": "2024-1", "id": DATASET_ID, "action": "create"}
        ],
        "models": [
            {
                "name": "reader-v1",
                "id": MODEL_ID,
                "action": "create",
                "known": ["method", "params"],
                "unknown": ["seed"],
            }
        ],
        "results": [
            {"model": MODEL_ID, "name": "reader-v1", "create": 1, "update": 0, "unchanged": 0}
        ],
        "fields": {"method": {"known": 1, "unknown": 0, "conflicts": 0}},
        "issues": [],
    }


IMPORT_MODEL = {
    "name": "reader-v1",
    "method": "lora",
    "status": "done",
    "datasets": [{"described": DESCRIBED, "role": "train"}],
    "unknown": ["seed"],
}
IMPORT_RESULT = {"model": "reader-v1", "result": result_of()}


class ReportModelResultsTests(unittest.TestCase):
    def test_it_posts_the_results_to_the_model_and_returns_the_receipt(self) -> None:
        seen: list[httpx.Request] = []
        results = [
            result_of(),
            result_of(
                "dims",
                0.25,
                ci=[0.2, 0.3],
                n_unit="image",
                vs={"model": "detector-a", "delta": 0.05},
                test_settings={"zoom": "2"},
                source={"file": "ab" * 32, "location": "page 3"},
                notes="a note",
            ),
        ]
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen, {"json": receipt()})
        ) as client:
            answer = client.evals.report_model_results(MODEL_ID, results)
        self.assertIsInstance(answer, models.EvalModelResultsReceipt)
        self.assertEqual(
            (answer.object, answer.model, answer.accepted, answer.updated, answer.unchanged),
            ("eval_model_results", MODEL_ID, 2, 1, 3),
        )
        self.assertEqual(answer.total, 6)
        (request,) = seen
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, "/v1/evals/models/results")
        self.assertEqual(dict(request.url.params), {"graph": "g", "id": MODEL_ID})
        self.assertEqual(json.loads(request.content), {"results": results})
        # The call can be sent again, so it needs no key.
        self.assertNotIn("idempotency-key", request.headers)

    def test_a_tuple_of_results_is_sent_as_a_list(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, {"json": receipt()})) as c:
            c.evals.report_model_results(MODEL_ID, (result_of(),))
        self.assertEqual(json.loads(seen[0].content), {"results": [result_of()]})

    def test_it_is_retried_after_a_failure(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [BUSY, {"json": receipt()}]
        with LbbClient(
            "http://h", retry_delay=0.0, transport=capturing_transport(seen, responses)
        ) as client:
            answer = client.evals.report_model_results(MODEL_ID, [result_of()])
        self.assertEqual(answer.accepted, 2)
        self.assertEqual([r.url.path for r in seen], ["/v1/evals/models/results"] * 2)
        self.assertEqual(seen[0].content, seen[1].content)

    def test_one_to_two_hundred_results_are_sent_and_nothing_else_is(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [{"json": receipt()}] * 2
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as c:
            c.evals.report_model_results(MODEL_ID, [result_of()])
            c.evals.report_model_results(MODEL_ID, [result_of()] * REPORTED_RESULTS_BATCH_MAX)
            for results in ([], [result_of()] * (REPORTED_RESULTS_BATCH_MAX + 1)):
                with self.assertRaises(ValueError, msg=str(len(results))):
                    c.evals.report_model_results(MODEL_ID, results)
        self.assertEqual(REPORTED_RESULTS_BATCH_MAX, 200)
        self.assertEqual(len(seen), 2)

    def test_a_refusal_raises_with_its_code(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_request",
                "message": "a test needs a name, a release, a dataset or a described dataset",
            }
        }
        transport = capturing_transport(seen, {"status": 400, "json": refusal})
        with LbbClient("http://h", transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.report_model_results(MODEL_ID, [result_of()])
        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.code, "invalid_request")
        self.assertEqual(len(seen), 1)


class ImportModelsTests(unittest.TestCase):
    def test_it_posts_the_whole_request_and_returns_the_report(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": import_report(dry_run=True)},
            {"json": import_report(dry_run=False)},
        ]
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen, responses)
        ) as client:
            dry = client.evals.import_models(
                dry_run=True, datasets=[DESCRIBED], models=[IMPORT_MODEL], results=[IMPORT_RESULT]
            )
            done = client.evals.import_models(
                dry_run=False,
                datasets=(DESCRIBED,),
                models=(IMPORT_MODEL,),
                results=(IMPORT_RESULT,),
            )
        for report in (dry, done):
            self.assertIsInstance(report, models.EvalModelImportReport)
            self.assertEqual(report.object, "eval_model_import")
            self.assertEqual(report.datasets[0].action, "create")
            self.assertEqual(report.datasets[0].version, "2024-1")
            self.assertEqual(report.models[0].known, ["method", "params"])
            self.assertEqual(report.models[0].unknown, ["seed"])
            self.assertEqual((report.results[0].create, report.results[0].unchanged), (1, 0))
            self.assertEqual(report.fields["method"].known, 1)
            self.assertEqual(report.issues, [])
        self.assertEqual((dry.dry_run, dry.applied), (True, False))
        self.assertEqual((done.dry_run, done.applied), (False, True))
        for request, dry_run in zip(seen, (True, False), strict=True):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/v1/evals/models/import")
            self.assertEqual(dict(request.url.params), {"graph": "g"})
            self.assertEqual(
                json.loads(request.content),
                {
                    "dry_run": dry_run,
                    "datasets": [DESCRIBED],
                    "models": [IMPORT_MODEL],
                    "results": [IMPORT_RESULT],
                },
            )
            self.assertNotIn("idempotency-key", request.headers)

    def test_a_part_that_is_not_passed_is_not_sent(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [{"json": import_report(dry_run=True)}] * 3
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            client.evals.import_models(dry_run=True)
            client.evals.import_models(dry_run=True, results=[IMPORT_RESULT])
            client.evals.import_models(dry_run=False, datasets=[])
        self.assertEqual(
            [json.loads(request.content) for request in seen],
            [
                {"dry_run": True},
                {"dry_run": True, "results": [IMPORT_RESULT]},
                {"dry_run": False, "datasets": []},
            ],
        )

    def test_dry_run_is_a_required_keyword_and_a_flag(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen)) as client:
            with self.assertRaises(TypeError):
                client.evals.import_models()  # type: ignore[call-arg]
            with self.assertRaises(TypeError):
                client.evals.import_models(models=[IMPORT_MODEL])  # type: ignore[call-arg]
            with self.assertRaises(TypeError):
                client.evals.import_models(True)  # type: ignore[call-arg]
            for flag in (None, 0, 1, "true"):
                with self.assertRaises(TypeError, msg=repr(flag)):
                    client.evals.import_models(dry_run=flag)  # type: ignore[arg-type]
        self.assertEqual(seen, [])

    def test_the_signature_has_no_default_for_dry_run_in_either_client(self) -> None:
        from lbb._async_client import _AsyncEvalsNamespace

        for namespace in (_EvalsNamespace, _AsyncEvalsNamespace):
            parameter = inspect.signature(namespace.import_models).parameters["dry_run"]
            self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY, namespace)
            self.assertIs(parameter.default, inspect.Parameter.empty, namespace)

    def test_it_is_retried_after_a_failure(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [BUSY, {"json": import_report(dry_run=False)}]
        with LbbClient(
            "http://h", retry_delay=0.0, transport=capturing_transport(seen, responses)
        ) as client:
            report = client.evals.import_models(dry_run=False, models=[IMPORT_MODEL])
        self.assertTrue(report.applied)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0].content, seen[1].content)

    def test_a_refusal_raises_with_its_status_and_code(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {
            "error": {
                "type": "conflict_error",
                "code": "described_dataset_conflict",
                "message": "`public-pool-x` 2024-1 is stated with another row count",
            }
        }
        transport = capturing_transport(seen, {"status": 409, "json": refusal})
        with LbbClient("http://h", transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.import_models(dry_run=False, datasets=[DESCRIBED])
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.code, "described_dataset_conflict")


class ModelWithReportedResultsTests(unittest.TestCase):
    def test_get_model_shows_reported_results_and_described_datasets(self) -> None:
        reported = {
            **result_of(ci=[0.4, 0.6], vs={"model": MODEL_ID, "delta": 0.1}),
            "kind": "reported",
            "reported_at": "2026-12-12T10:00:00Z",
            "reported_by": "key_abc",
        }
        body = {
            **external_model(),
            "datasets": [
                {
                    "id": DATASET_ID,
                    "described": DESCRIBED,
                    "role": "train",
                    "items": 0,
                    "name": "public-pool-x",
                }
            ],
            "reported_results": [reported],
        }
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen, {"json": body})) as c:
            model = c.evals.get_model(MODEL_ID)
        assert model.reported_results is not None
        (result,) = model.reported_results
        self.assertEqual(result.kind, "reported")
        self.assertEqual((result.label, result.value, result.ci), ("all", 0.5, [0.4, 0.6]))
        self.assertEqual(result.scorer.name, "score-a")
        self.assertEqual(result.test.reference, "v2b")
        self.assertEqual(result.reported_by, "key_abc")
        assert result.vs is not None
        self.assertEqual(result.vs.delta, 0.1)
        described = model.datasets[0].described
        assert described is not None
        self.assertEqual(
            (described.name, described.version, described.rows), ("public-pool-x", "2024-1", 1200)
        )


class AsyncReportedResultsTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_awaits_both_methods(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            {"json": receipt()},
            {"json": import_report(dry_run=True)},
        ]
        async with AsyncLbbClient(
            "http://h", graph="g", transport=capturing_transport(seen, responses)
        ) as client:
            answer = await client.evals.report_model_results(MODEL_ID, [result_of()])
            report = await client.evals.import_models(
                dry_run=True, datasets=[DESCRIBED], models=[IMPORT_MODEL], results=[IMPORT_RESULT]
            )
        self.assertIsInstance(answer, models.EvalModelResultsReceipt)
        self.assertEqual((answer.accepted, answer.updated, answer.unchanged), (2, 1, 3))
        self.assertIsInstance(report, models.EvalModelImportReport)
        self.assertTrue(report.dry_run)
        self.assertFalse(report.applied)
        self.assertEqual(
            [(r.method, r.url.path, dict(r.url.params)) for r in seen],
            [
                ("POST", "/v1/evals/models/results", {"graph": "g", "id": MODEL_ID}),
                ("POST", "/v1/evals/models/import", {"graph": "g"}),
            ],
        )
        self.assertEqual(json.loads(seen[0].content), {"results": [result_of()]})
        self.assertEqual(
            json.loads(seen[1].content),
            {
                "dry_run": True,
                "datasets": [DESCRIBED],
                "models": [IMPORT_MODEL],
                "results": [IMPORT_RESULT],
            },
        )

    async def test_the_async_calls_are_retried_after_a_failure(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            BUSY,
            {"json": receipt()},
            BUSY,
            {"json": import_report(dry_run=False)},
        ]
        async with AsyncLbbClient(
            "http://h", retry_delay=0.0, transport=capturing_transport(seen, responses)
        ) as client:
            await client.evals.report_model_results(MODEL_ID, [result_of()])
            await client.evals.import_models(dry_run=False, models=[IMPORT_MODEL])
        self.assertEqual(
            [r.url.path.rsplit("/", 1)[-1] for r in seen],
            ["results", "results", "import", "import"],
        )

    async def test_the_async_calls_check_before_they_send(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen)) as client:
            with self.assertRaises(ValueError):
                await client.evals.report_model_results(MODEL_ID, [])
            with self.assertRaises(ValueError):
                await client.evals.report_model_results(MODEL_ID, [result_of()] * 201)
            with self.assertRaises(TypeError):
                await client.evals.import_models(dry_run=None)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await client.evals.import_models()  # type: ignore[call-arg]
        self.assertEqual(seen, [])

    async def test_an_async_refusal_raises_with_its_code(self) -> None:
        seen: list[httpx.Request] = []
        refusal = {"error": {"code": "model_source_conflict", "message": "no"}}
        transport = capturing_transport(seen, {"status": 409, "json": refusal})
        async with AsyncLbbClient("http://h", transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                await client.evals.import_models(dry_run=False, models=[IMPORT_MODEL])
        self.assertEqual(
            (raised.exception.status_code, raised.exception.code), (409, "model_source_conflict")
        )


if __name__ == "__main__":
    unittest.main()
