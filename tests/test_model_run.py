"""A model that ran outside LBB: the client methods, the run helper and its journal.

The routes are called through ``client.evals``; the run writes each call to a journal file before
it sends it; a run that cannot reach LBB goes offline and ``sync_model_journal`` sends the journal
later, in order, with a cursor file."""

from __future__ import annotations

import inspect
import json
import re
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

import lbb
from lbb import AsyncLbbClient, LbbClient, LbbError, models
from lbb import model_run as model_run_module
from lbb._client_base import _EvalsNamespace

from test_client import capturing_transport  # isort: skip

MODEL_ID = "mdl_0123456789abcdef01234567"
SHA = "ab" * 32
NAME = "sft-lr3e-4"
PARAM_CONFLICT = {
    "error": {
        "type": "invalid_request_error",
        "code": "param_conflict",
        "message": "`lr` is already logged with another value",
    }
}


def external_model(status: str = "running") -> dict[str, Any]:
    return {
        "id": MODEL_ID,
        "object": "eval_model",
        "name": NAME,
        "source": "external",
        "task": "external",
        "status": status,
        "run": {
            "gpu": "local",
            "region": "local",
            "quote": {"eur_per_hour": 0, "locked_until": "2026-12-12T10:05:00Z"},
            "max_eur": 0,
            "max_minutes": 0,
            "reserved_eur": 0,
            "attempts": 1,
        },
        "recipe": "",
        "base": {"kind": "external", "name": "base-1"},
        "datasets": [],
        "params": {"lr": "0.0003"},
        "figures": {},
        "outputs": {},
        "created": "2026-12-12T09:00:00Z",
    }


def result_of(label: str = "all", value: float = 0.5, **extra: Any) -> dict[str, Any]:
    """One reported result, as a caller states it."""
    return {
        "test": {"name": "clean-set-160", "reference": "v2b"},
        "scorer": {"name": "score-a", "version": "v1"},
        "label": label,
        "value": value,
        **extra,
    }


class FakeLbb:
    """The routes of a model that ran outside LBB, with a model that answers each, and the means
    to take LBB down, to refuse a route or the nth request, or to look at each request."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []
        self.down = False
        self.refuse: dict[str, tuple[int, dict[str, Any]]] = {}
        self.refuse_nth: dict[int, tuple[int, dict[str, Any]]] = {}
        self.on_request: Callable[[httpx.Request], None] | None = None
        self.points = 0
        self.results = 0
        self.transport = httpx.MockTransport(self.handler)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if self.on_request is not None:
            self.on_request(request)
        if self.down:
            raise httpx.ConnectError("LBB is down", request=request)
        refusal = self.refuse_nth.get(len(self.seen)) or self.refuse.get(request.url.path)
        if refusal is not None:
            return httpx.Response(refusal[0], json=refusal[1])
        if request.url.path == "/v1/evals/models/metrics":
            sent = len(json.loads(request.content)["points"])
            self.points += sent
            return httpx.Response(
                200,
                json={
                    "object": "eval_model_metrics",
                    "model": request.url.params["id"],
                    "accepted": sent,
                    "duplicates": 0,
                    "points": self.points,
                    "names": 1,
                },
            )
        if request.url.path == "/v1/evals/models/results":
            sent = len(json.loads(request.content)["results"])
            self.results += sent
            return httpx.Response(
                200,
                json={
                    "object": "eval_model_results",
                    "model": request.url.params["id"],
                    "accepted": sent,
                    "updated": 0,
                    "unchanged": 0,
                    "total": self.results,
                },
            )
        return httpx.Response(200, json=external_model())

    def calls(self) -> list[tuple[str, dict[str, Any]]]:
        """The path and body of each request, in order."""
        return [(request.url.path, json.loads(request.content)) for request in self.seen]


def read_journal(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)


class ExternalModelMethodTests(unittest.TestCase):
    def test_each_method_maps_to_its_route(self) -> None:
        seen: list[httpx.Request] = []
        receipt = {
            "object": "eval_model_metrics",
            "model": MODEL_ID,
            "accepted": 2,
            "duplicates": 1,
            "points": 7,
            "names": 2,
            "last_step": 9,
        }
        responses: list[dict[str, Any]] = [
            {"json": external_model()},
            {"json": external_model()},
            {"json": receipt},
            {"json": external_model()},
            {"json": external_model("done")},
            {"json": external_model("done")},
        ]
        points = [
            {"step": 9, "name": "train/loss", "value": 0.5},
            {"step": 9, "name": "val/acc", "value": 0.8, "context": {"split": "val"}},
        ]
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen, responses)
        ) as client:
            started = client.evals.start_external_model(
                NAME,
                method="lora",
                base={"name": "base-1", "revision": "r1"},
                params={"lr": "0.0003"},
                non_semantic=["save_steps"],
                tags=["a"],
                seed=3,
                status="planned",
            )
            updated = client.evals.update_external_model(
                MODEL_ID,
                params={"epochs": "3"},
                tags=["b"],
                notes="n",
                outputs=[{"kind": "weights", "sha256": SHA, "uri": "s3://bucket/w"}],
                figures={"steps_done": 10},
                step=9,
            )
            sent = client.evals.log_model_metrics(MODEL_ID, points)
            noted = client.evals.note_model(
                MODEL_ID,
                hypothesis="h",
                decision="keep",
                decision_note="why",
                tags=["c"],
                notes="m",
            )
            finished = client.evals.finish_external_model(
                MODEL_ID,
                "done",
                figures={"steps_done": 10},
                cost={"amount": 1.5, "currency": "usd"},
                outputs=[{"kind": "log", "sha256": SHA}],
                params={"final": "yes"},
            )
            repeated = client.evals.finish_external_model(MODEL_ID, "done")
        self.assertEqual(started.source, "external")
        self.assertEqual(started.id, MODEL_ID)
        self.assertIsInstance(updated, models.EvalModel)
        self.assertIsInstance(sent, models.EvalModelMetricsReceipt)
        self.assertEqual(
            (sent.accepted, sent.duplicates, sent.points, sent.last_step), (2, 1, 7, 9)
        )
        self.assertEqual(noted.id, MODEL_ID)
        self.assertEqual(finished.status, models.EvalModelStatus.done)
        self.assertEqual(repeated.id, MODEL_ID)
        self.assertEqual(
            [(r.method, r.url.path, dict(r.url.params)) for r in seen],
            [
                ("POST", "/v1/evals/models/external", {"graph": "g"}),
                ("POST", "/v1/evals/models/external/update", {"graph": "g", "id": MODEL_ID}),
                ("POST", "/v1/evals/models/metrics", {"graph": "g", "id": MODEL_ID}),
                ("POST", "/v1/evals/models/note", {"graph": "g", "id": MODEL_ID}),
                ("POST", "/v1/evals/models/external/finish", {"graph": "g", "id": MODEL_ID}),
                ("POST", "/v1/evals/models/external/finish", {"graph": "g", "id": MODEL_ID}),
            ],
        )
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "name": NAME,
                "status": "planned",
                "tags": ["a"],
                "base": {"name": "base-1", "revision": "r1"},
                "method": "lora",
                "params": {"lr": "0.0003"},
                "non_semantic": ["save_steps"],
                "seed": 3,
            },
        )
        self.assertEqual(
            json.loads(seen[1].content),
            {
                "params": {"epochs": "3"},
                "tags": ["b"],
                "notes": "n",
                "outputs": [{"kind": "weights", "sha256": SHA, "uri": "s3://bucket/w"}],
                "figures": {"steps_done": 10},
                "step": 9,
            },
        )
        self.assertEqual(json.loads(seen[2].content), {"points": points})
        self.assertEqual(
            json.loads(seen[3].content),
            {
                "hypothesis": "h",
                "decision": "keep",
                "decision_note": "why",
                "tags": ["c"],
                "notes": "m",
            },
        )
        self.assertEqual(
            json.loads(seen[4].content),
            {
                "status": "done",
                "figures": {"steps_done": 10},
                "cost": {"amount": 1.5, "currency": "usd"},
                "outputs": [{"kind": "log", "sha256": SHA}],
                "params": {"final": "yes"},
            },
        )
        self.assertEqual(json.loads(seen[5].content), {"status": "done"})

    def test_only_the_start_carries_an_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [{"json": external_model()}] * 4
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as c:
            c.evals.start_external_model(NAME)
            c.evals.start_external_model(NAME, idempotency_key="mine-1")
            c.evals.update_external_model(MODEL_ID)
            c.evals.note_model(MODEL_ID)
        self.assertTrue(
            seen[0].headers["idempotency-key"].startswith("evals.start-external-model:")
        )
        self.assertEqual(seen[1].headers["idempotency-key"], "mine-1")
        self.assertNotIn("idempotency-key", seen[2].headers)
        self.assertNotIn("idempotency-key", seen[3].headers)

    def test_an_update_with_no_argument_is_a_heartbeat_with_an_empty_body(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": external_model()})
        ) as c:
            c.evals.update_external_model(MODEL_ID)
        self.assertEqual(json.loads(seen[0].content), {})

    def test_the_four_calls_that_can_be_repeated_are_retried_after_a_failure(self) -> None:
        busy = {"status": 503, "json": {"error": {"message": "busy"}}}
        seen: list[httpx.Request] = []
        responses: list[dict[str, Any]] = [
            busy,
            {"json": external_model()},
            busy,
            {
                "json": {
                    "object": "eval_model_metrics",
                    "model": MODEL_ID,
                    "accepted": 1,
                    "duplicates": 0,
                    "points": 1,
                    "names": 1,
                }
            },
        ]
        with LbbClient(
            "http://h", retry_delay=0.0, transport=capturing_transport(seen, responses)
        ) as client:
            client.evals.update_external_model(MODEL_ID, tags=["a"])
            client.evals.log_model_metrics(MODEL_ID, [{"step": 1, "name": "x", "value": 1.0}])
        self.assertEqual(
            [r.url.path.rsplit("/", 1)[-1] for r in seen],
            ["update", "update", "metrics", "metrics"],
        )

    def test_a_refusal_raises_with_its_code(self) -> None:
        seen: list[httpx.Request] = []
        transport = capturing_transport(seen, {"status": 409, "json": PARAM_CONFLICT})
        with LbbClient("http://h", transport=transport) as client:
            with self.assertRaises(LbbError) as raised:
                client.evals.update_external_model(MODEL_ID, params={"lr": "1"})
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.code, "param_conflict")

    def test_start_run_takes_the_fields_of_start_external_model(self) -> None:
        start = inspect.signature(_EvalsNamespace.start_external_model).parameters
        fields = set(start) - {"self", "name", "idempotency_key"}
        self.assertEqual(set(model_run_module._START_FIELDS), fields)


class AsyncExternalModelMethodTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_awaits_each_method(self) -> None:
        seen: list[httpx.Request] = []
        receipt = {
            "object": "eval_model_metrics",
            "model": MODEL_ID,
            "accepted": 1,
            "duplicates": 0,
            "points": 1,
            "names": 1,
        }
        responses: list[dict[str, Any]] = [
            {"json": external_model()},
            {"json": external_model()},
            {"json": receipt},
            {"json": external_model()},
            {"json": external_model("failed")},
        ]
        async with AsyncLbbClient("http://h", transport=capturing_transport(seen, responses)) as c:
            started = await c.evals.start_external_model(NAME, method="sft")
            updated = await c.evals.update_external_model(MODEL_ID, tags=["a"])
            sent = await c.evals.log_model_metrics(
                MODEL_ID, [{"step": 1, "name": "train/loss", "value": 0.5}]
            )
            noted = await c.evals.note_model(MODEL_ID, decision="drop")
            finished = await c.evals.finish_external_model(MODEL_ID, "failed")
        self.assertEqual(started.id, MODEL_ID)
        self.assertEqual(updated.id, MODEL_ID)
        self.assertIsInstance(sent, models.EvalModelMetricsReceipt)
        self.assertEqual(noted.id, MODEL_ID)
        self.assertEqual(finished.status, models.EvalModelStatus.failed)
        self.assertEqual(
            [r.url.path for r in seen],
            [
                "/v1/evals/models/external",
                "/v1/evals/models/external/update",
                "/v1/evals/models/metrics",
                "/v1/evals/models/note",
                "/v1/evals/models/external/finish",
            ],
        )
        self.assertTrue(
            seen[0].headers["idempotency-key"].startswith("evals.start-external-model:")
        )
        self.assertEqual(json.loads(seen[3].content), {"decision": "drop"})
        self.assertEqual(json.loads(seen[4].content), {"status": "failed"})


class JournalFormatTests(TempDirCase):
    def start(self, name: str = NAME, **fields: Any) -> tuple[FakeLbb, lbb.ModelRun]:
        server = FakeLbb()
        client = LbbClient("http://h", max_retries=0, transport=server.transport)
        self.addCleanup(client.close)
        run = client.evals.start_run(name, journal_dir=self.dir, **fields)
        return server, run

    def test_the_journal_has_a_header_and_one_line_per_call(self) -> None:
        server, run = self.start(method="lora", params={"lr": 3e-4, "bf16": True, "epochs": 3})
        run.log_params({"warmup": 10}, non_semantic=["warmup"])
        run.log_tags(["a", "b"])
        run.log_output("weights", SHA, uri="s3://bucket/w")
        run.log_output("log", SHA)
        run.note(hypothesis="h", decision="keep")
        run.heartbeat()
        run.log({"train/loss": 0.5}, step=3)
        run.finish("done", figures={"steps_done": 3}, cost={"amount": 2, "currency": "eur"})
        raw = run.journal_path.read_text(encoding="utf-8")
        self.assertEqual(run.journal_path, self.dir / f"{NAME}.jsonl")
        self.assertTrue(raw.endswith("\n"))
        self.assertNotIn("\r", raw)
        header, *lines = read_journal(run.journal_path)
        self.assertEqual(list(header), ["format", "name", "created"])
        self.assertEqual(header["format"], "lbb-model-journal/1")
        self.assertEqual(header["name"], NAME)
        self.assertRegex(header["created"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z$")
        self.assertEqual(raw.splitlines()[0], json.dumps(header, separators=(",", ":")))
        self.assertEqual([line["seq"] for line in lines], list(range(1, 10)))
        for line in lines:
            self.assertEqual(list(line), ["seq", "at", "call", "body"])
            self.assertIsInstance(line["at"], int)
            self.assertGreater(line["at"], 1_700_000_000_000)
        self.assertEqual(
            [(line["call"], line["body"]) for line in lines if line["call"] != "metrics"],
            [
                (
                    "start",
                    {
                        "name": NAME,
                        "method": "lora",
                        "params": {"lr": "0.0003", "bf16": "true", "epochs": "3"},
                    },
                ),
                ("update", {"params": {"warmup": "10"}, "non_semantic": ["warmup"]}),
                ("update", {"tags": ["a", "b"]}),
                (
                    "update",
                    {"outputs": [{"kind": "weights", "sha256": SHA, "uri": "s3://bucket/w"}]},
                ),
                ("update", {"outputs": [{"kind": "log", "sha256": SHA}]}),
                ("note", {"hypothesis": "h", "decision": "keep"}),
                ("update", {}),
                (
                    "finish",
                    {
                        "status": "done",
                        "figures": {"steps_done": 3},
                        "cost": {"amount": 2, "currency": "eur"},
                    },
                ),
            ],
        )
        # What the server received is what the journal holds.
        self.assertEqual([body for _, body in server.calls()], [line["body"] for line in lines])
        self.assertEqual(run.model_id, MODEL_ID)
        self.assertFalse(run.offline)

    def test_the_lines_are_compact_json_and_keep_unicode(self) -> None:
        _, run = self.start(hypothesis="more \u00fcber data \u2192 better")
        raw = run.journal_path.read_text(encoding="utf-8").splitlines()[1]
        self.assertTrue(raw.startswith('{"seq":1,"at":'))
        self.assertNotIn(", ", raw)
        self.assertNotIn(": ", raw)
        self.assertIn("more \u00fcber data \u2192 better", raw)

    def test_the_file_name_replaces_each_character_outside_the_safe_set(self) -> None:
        _, run = self.start("sft/lr:3e-4 v1@x.y_z")
        self.assertEqual(run.journal_path.name, "sft_lr_3e-4_v1@x.y_z.jsonl")
        self.assertEqual(read_journal(run.journal_path)[0]["name"], "sft/lr:3e-4 v1@x.y_z")
        _, other = self.start("na\u00efve model")
        self.assertEqual(other.journal_path.name, "na_ve_model.jsonl")

    def test_the_default_folder_is_dot_lbb_models_under_the_working_directory(self) -> None:
        self.assertEqual(model_run_module._journal_directory(None), Path.cwd() / ".lbb" / "models")
        self.assertEqual(model_run_module._journal_directory(self.dir), self.dir)

    def test_a_point_has_its_step_name_value_time_and_context(self) -> None:
        server, run = self.start()
        run.log({"train/loss": 0.5, "lr": 1}, step=7)
        run.log({"val/acc": 0.9}, step=7, context={"split": "val"})
        self.assertEqual(len(server.seen), 1)  # the points wait for a flush
        run.flush()
        run.flush()  # nothing more to send
        self.assertEqual(len(server.seen), 2)
        points = server.calls()[1][1]["points"]
        self.assertEqual(
            [{k: v for k, v in point.items() if k != "at"} for point in points],
            [
                {"step": 7, "name": "train/loss", "value": 0.5},
                {"step": 7, "name": "lr", "value": 1.0},
                {"step": 7, "name": "val/acc", "value": 0.9, "context": {"split": "val"}},
            ],
        )
        self.assertTrue(all(isinstance(point["at"], int) for point in points))

    def test_points_go_in_batches_of_at_most_a_thousand(self) -> None:
        server, run = self.start()
        for step in range(1249):
            run.log({"a": 1.0, "b": 2.0}, step=step)
        # 2,498 points: two full batches went out, 498 wait.
        self.assertEqual([len(body["points"]) for _, body in server.calls()[1:]], [1000, 1000])
        run.log({"a": 1.0}, step=2000)
        self.assertEqual(len(server.seen), 3)
        run.finish("done")
        sizes = [
            len(line["body"]["points"])
            for line in read_journal(run.journal_path)[1:]
            if line["call"] == "metrics"
        ]
        self.assertEqual(sizes, [1000, 1000, 499])
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in server.calls()],
            ["external", "metrics", "metrics", "metrics", "finish"],
        )
        self.assertEqual(server.points, 2499)

    def test_one_large_log_call_is_cut_into_batches(self) -> None:
        server, run = self.start()
        run.log({f"m/{index}": 1.0 for index in range(2500)}, step=1)
        self.assertEqual([len(body["points"]) for _, body in server.calls()[1:]], [1000, 1000])
        run.flush()
        self.assertEqual([len(body["points"]) for _, body in server.calls()[1:]], [1000, 1000, 500])

    def test_a_point_the_route_would_refuse_is_refused_before_it_is_journaled(self) -> None:
        server, run = self.start()
        for values, step, context in [
            ({"Train Loss": 1.0}, 1, None),
            ({"": 1.0}, 1, None),
            ({"x" * 101: 1.0}, 1, None),
            ({"loss": float("nan")}, 1, None),
            ({"loss": float("inf")}, 1, None),
            ({"loss": 1.0}, -1, None),
            ({"loss": 1.0}, 1, {f"k{index}": "v" for index in range(9)}),
            ({"loss": 1.0}, 1, {"k" * 41: "v"}),
            ({"loss": 1.0}, 1, {"k": "v" * 201}),
        ]:
            with self.assertRaises(ValueError, msg=repr(values)):
                run.log(values, step=step, context=context)
        with self.assertRaises(TypeError):
            run.log({"loss": 1.0}, step=1.5)  # type: ignore[arg-type]
        run.flush()
        self.assertEqual(len(server.seen), 1)
        self.assertEqual(len(read_journal(run.journal_path)), 2)

    def test_the_status_of_a_finish_is_checked_before_it_is_journaled(self) -> None:
        server, run = self.start()
        with self.assertRaises(ValueError):
            run.finish("cancelled")  # type: ignore[arg-type]
        self.assertEqual(len(read_journal(run.journal_path)), 2)
        self.assertEqual(len(server.seen), 1)

    def test_a_finished_run_takes_no_more_calls(self) -> None:
        _, run = self.start()
        run.finish("stopped")
        for call in (
            lambda: run.log({"a": 1.0}, step=1),
            lambda: run.log_params({"a": 1}),
            lambda: run.log_tags(["a"]),
            lambda: run.heartbeat(),
            lambda: run.note(notes="n"),
            lambda: run.finish("done"),
        ):
            with self.assertRaises(RuntimeError):
                call()

    def test_start_run_refuses_an_unknown_field_before_it_writes_a_file(self) -> None:
        server = FakeLbb()
        with LbbClient("http://h", transport=server.transport) as client:
            with self.assertRaises(TypeError):
                client.evals.start_run(NAME, journal_dir=self.dir, mehod="lora")
            with self.assertRaises(ValueError):
                client.evals.start_run("", journal_dir=self.dir)
        self.assertEqual(list(self.dir.iterdir()), [])
        self.assertEqual(server.seen, [])

    def test_a_run_of_the_same_model_continues_its_journal(self) -> None:
        _, first = self.start(params={"lr": "1"})
        first.log({"a": 1.0}, step=1)
        first.flush()
        _, second = self.start(params={"lr": "1"})
        second.heartbeat()
        header, *lines = read_journal(first.journal_path)
        self.assertEqual(header["format"], "lbb-model-journal/1")
        self.assertEqual([line["call"] for line in lines], ["start", "metrics", "start", "update"])
        self.assertEqual([line["seq"] for line in lines], [1, 2, 3, 4])

    def test_a_line_that_a_killed_process_left_half_written_is_cut(self) -> None:
        _, first = self.start()
        with first.journal_path.open("a", encoding="utf-8") as handle:
            handle.write('{"seq":2,"at":1,"call":"upd')
        _, second = self.start()
        second.heartbeat()
        lines = read_journal(first.journal_path)
        self.assertEqual([line.get("seq") for line in lines[1:]], [1, 2, 3])
        self.assertEqual([line.get("call") for line in lines[1:]], ["start", "start", "update"])

    def test_a_journal_of_another_model_is_not_continued(self) -> None:
        _, run = self.start("a/b")
        self.assertEqual(run.journal_path.name, "a_b.jsonl")
        with self.assertRaises(ValueError) as raised:
            self.start("a_b")
        self.assertIn("a/b", str(raised.exception))


class OfflineRunTests(TempDirCase):
    def test_a_run_that_cannot_reach_lbb_journals_everything_and_a_sync_replays_it(self) -> None:
        server = FakeLbb()
        server.down = True
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir, method="lora")
            self.assertTrue(run.offline)
            self.assertIsNone(run.model_id)
            self.assertIsNone(run.model)
            run.log_params({"lr": 3e-4})
            run.log({"train/loss": 0.5}, step=1)
            run.log({"train/loss": 0.4}, step=2)
            run.flush()
            run.note(decision="keep")
            run.heartbeat()
            self.assertIsNone(run.finish("done", figures={"steps_done": 2}))
        # LBB was tried once; after that the run only journaled.
        self.assertEqual(len(server.seen), 1)
        lines = read_journal(run.journal_path)[1:]
        self.assertEqual(
            [line["call"] for line in lines],
            ["start", "update", "metrics", "note", "update", "finish"],
        )
        self.assertEqual([line["seq"] for line in lines], [1, 2, 3, 4, 5, 6])
        self.assertEqual(len(lines[2]["body"]["points"]), 2)
        cursor = run.journal_path.with_suffix(".cursor")
        self.assertFalse(cursor.exists())

        back = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=back.transport) as online:
            result = lbb.sync_model_journal(online, run.journal_path)
        self.assertEqual(result, {"sent": 6, "skipped": 0, "failed": []})
        # The journal is replayed in order, body for body.
        self.assertEqual(
            [(path.rsplit("/", 1)[-1], body) for path, body in back.calls()],
            list(
                zip(
                    ["external", "update", "metrics", "note", "update", "finish"],
                    [line["body"] for line in lines],
                    strict=True,
                )
            ),
        )
        # Each call after the start names the model that the start answered.
        self.assertEqual(
            [request.url.params.get("id") for request in back.seen],
            [None, MODEL_ID, MODEL_ID, MODEL_ID, MODEL_ID, MODEL_ID],
        )
        self.assertEqual(cursor.read_text(encoding="utf-8"), "6\n")

        again = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=again.transport) as online:
            second = lbb.sync_model_journal(online, run.journal_path)
        self.assertEqual(second, {"sent": 0, "skipped": 6, "failed": []})
        self.assertEqual(again.seen, [])

    def test_a_5xx_answer_after_the_retries_takes_the_run_offline_too(self) -> None:
        server = FakeLbb()
        server.refuse["/v1/evals/models/metrics"] = (503, {"error": {"message": "busy"}})
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            self.assertFalse(run.offline)
            run.log({"a": 1.0}, step=1)
            run.flush()
            self.assertTrue(run.offline)
            run.heartbeat()
        self.assertEqual(len(server.seen), 2)
        self.assertEqual(len(read_journal(run.journal_path)), 4)

    def test_a_timeout_takes_the_run_offline(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        with LbbClient("http://h", max_retries=0, transport=httpx.MockTransport(handler)) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
        self.assertTrue(run.offline)

    def test_a_4xx_answer_is_raised_and_the_run_stays_online(self) -> None:
        server = FakeLbb()
        server.refuse["/v1/evals/models/external/update"] = (409, PARAM_CONFLICT)
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            with self.assertRaises(LbbError) as raised:
                run.log_params({"lr": "1"})
            self.assertEqual(raised.exception.code, "param_conflict")
            self.assertFalse(run.offline)
            run.log({"a": 1.0}, step=1)
            run.flush()
        self.assertEqual(len(server.seen), 3)
        # The call is in the journal: it was written before it was sent.
        self.assertEqual(
            [line["call"] for line in read_journal(run.journal_path)[1:]],
            ["start", "update", "metrics"],
        )

    def test_a_sync_that_stops_continues_from_its_cursor_and_finds_the_model_again(self) -> None:
        server = FakeLbb()
        server.down = True
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            run.log_params({"lr": "1"})
            run.log({"a": 1.0}, step=1)
            run.flush()
            run.finish("done")
        flaky = FakeLbb()
        flaky.refuse_nth[3] = (503, {"error": {"message": "busy"}})
        with LbbClient("http://h", max_retries=0, transport=flaky.transport) as client:
            first = lbb.sync_model_journal(client, run.journal_path)
        self.assertEqual(first["sent"], 2)
        self.assertEqual(first["skipped"], 0)
        self.assertEqual([failure["seq"] for failure in first["failed"]], [3])
        self.assertIn("503", first["failed"][0]["error"])
        self.assertEqual(len(flaky.seen), 3)
        cursor = run.journal_path.with_suffix(".cursor")
        self.assertEqual(cursor.read_text(encoding="utf-8"), "2\n")

        healthy = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=healthy.transport) as client:
            second = lbb.sync_model_journal(client, run.journal_path)
        self.assertEqual(second, {"sent": 2, "skipped": 2, "failed": []})
        # The start comes again, only to find the id of the model; the sync sends the rest.
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in healthy.calls()],
            ["external", "metrics", "finish"],
        )
        self.assertEqual(healthy.seen[1].url.params["id"], MODEL_ID)
        self.assertEqual(cursor.read_text(encoding="utf-8"), "4\n")

    def test_a_param_conflict_stops_the_sync_at_its_line(self) -> None:
        server = FakeLbb()
        server.down = True
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            run.log_params({"lr": "1"})
            run.log({"a": 1.0}, step=1)
            run.finish("done")
        refusing = FakeLbb()
        refusing.refuse["/v1/evals/models/external/update"] = (409, PARAM_CONFLICT)
        with LbbClient("http://h", max_retries=0, transport=refusing.transport) as client:
            result = lbb.sync_model_journal(client, run.journal_path)
        self.assertEqual(result["sent"], 1)
        self.assertEqual(result["skipped"], 0)
        self.assertEqual(len(result["failed"]), 1)
        self.assertEqual(result["failed"][0]["seq"], 2)
        self.assertIn("param_conflict", result["failed"][0]["error"])
        self.assertIn("409", result["failed"][0]["error"])
        # The metrics and the finish after the refused line were not sent.
        self.assertEqual(len(refusing.seen), 2)
        self.assertEqual(run.journal_path.with_suffix(".cursor").read_text(encoding="utf-8"), "1\n")

    def test_a_journal_written_by_another_sdk_is_synced(self) -> None:
        path = self.dir / "other_run.jsonl"
        lines = [
            '{"format":"lbb-model-journal/1","name":"other.run","created":"2026-12-12T09:00:00.000Z"}',
            '{"seq":1,"at":1790000000000,"call":"start","body":{"name":"other.run","tags":["x"]}}',
            '{"seq":2,"at":1790000000100,"call":"metrics","body":{"points":'
            '[{"step":1,"name":"loss","value":0.5,"at":1790000000050}]}}',
            '{"seq":3,"at":1790000000200,"call":"update","body":{"future_field":1}}',
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        server = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            result = lbb.sync_model_journal(client, path)
        # A field this SDK does not know stops the sync at its line, with the reason.
        self.assertEqual(result["sent"], 2)
        self.assertEqual([failure["seq"] for failure in result["failed"]], [3])
        self.assertIn("future_field", result["failed"][0]["error"])
        self.assertEqual(
            server.calls()[:2],
            [
                ("/v1/evals/models/external", {"name": "other.run", "tags": ["x"]}),
                (
                    "/v1/evals/models/metrics",
                    {"points": [{"step": 1, "name": "loss", "value": 0.5, "at": 1790000000050}]},
                ),
            ],
        )
        self.assertEqual(path.with_suffix(".cursor").read_text(encoding="utf-8"), "2\n")

    def test_a_file_that_is_not_a_journal_is_refused(self) -> None:
        path = self.dir / "not.jsonl"
        path.write_text('{"hello":"world"}\n', encoding="utf-8")
        with LbbClient("http://h", transport=FakeLbb().transport) as client:
            with self.assertRaises(ValueError):
                lbb.sync_model_journal(client, path)

    def test_a_half_written_last_line_is_not_sent(self) -> None:
        path = self.dir / "cut.jsonl"
        path.write_text(
            '{"format":"lbb-model-journal/1","name":"cut","created":"2026-12-12T09:00:00.000Z"}\n'
            '{"seq":1,"at":1,"call":"start","body":{"name":"cut"}}\n'
            '{"seq":2,"at":2,"call":"upd',
            encoding="utf-8",
        )
        server = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            result = lbb.sync_model_journal(client, path)
        self.assertEqual(result, {"sent": 1, "skipped": 0, "failed": []})

    def test_a_cursor_that_is_not_a_number_or_is_ahead_of_the_journal_is_an_error(self) -> None:
        server = FakeLbb()
        server.down = True
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
        cursor = run.journal_path.with_suffix(".cursor")
        for text in ("junk", "-1", "", "1.5", "2"):
            cursor.write_text(text, encoding="utf-8")
            healthy = FakeLbb()
            with LbbClient("http://h", max_retries=0, transport=healthy.transport) as client:
                with self.assertRaises(ValueError, msg=text) as raised:
                    lbb.sync_model_journal(client, run.journal_path)
                with self.assertRaises(ValueError, msg=text):
                    client.evals.start_run(NAME, journal_dir=self.dir)
            self.assertIn("fix it or delete it", str(raised.exception))
            self.assertEqual(healthy.seen, [])
        cursor.write_text("1\n", encoding="utf-8")
        with LbbClient("http://h", max_retries=0, transport=FakeLbb().transport) as client:
            self.assertEqual(
                lbb.sync_model_journal(client, run.journal_path),
                {"sent": 0, "skipped": 1, "failed": []},
            )

    def test_a_new_journal_forgets_the_cursor_of_a_journal_that_is_gone(self) -> None:
        server = FakeLbb()
        server.down = True
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            run.journal_path.with_suffix(".cursor").write_text("1\n", encoding="utf-8")
            run.journal_path.unlink()
            fresh = client.evals.start_run(NAME, journal_dir=self.dir)
        self.assertFalse(fresh.journal_path.with_suffix(".cursor").exists())


class CursorOfARunTests(TempDirCase):
    def cursor(self, run: lbb.ModelRun) -> str | None:
        path = run.journal_path.with_suffix(".cursor")
        return path.read_text(encoding="utf-8") if path.exists() else None

    def test_a_run_that_stays_online_moves_the_cursor_after_each_call(self) -> None:
        server = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            self.assertEqual(self.cursor(run), "1\n")
            run.log({"a": 1.0}, step=1)
            self.assertEqual(self.cursor(run), "1\n")  # the points wait for a flush
            run.flush()
            self.assertEqual(self.cursor(run), "2\n")
            run.heartbeat()
            run.finish("done")
            self.assertEqual(self.cursor(run), "4\n")
            # Nothing is left to send.
            again = FakeLbb()
            with LbbClient("http://h", max_retries=0, transport=again.transport) as other:
                result = lbb.sync_model_journal(other, run.journal_path)
        self.assertEqual(result, {"sent": 0, "skipped": 4, "failed": []})
        self.assertEqual(again.seen, [])

    def test_the_cursor_stays_before_the_first_call_that_did_not_get_through(self) -> None:
        server = FakeLbb()
        server.refuse_nth[3] = (503, {"error": {"message": "busy"}})
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            run.heartbeat()
            self.assertEqual(self.cursor(run), "2\n")
            run.log({"a": 1.0}, step=1)
            run.flush()
            self.assertTrue(run.offline)
            run.heartbeat()
            run.finish("done")
        self.assertEqual(self.cursor(run), "2\n")
        healthy = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=healthy.transport) as client:
            result = lbb.sync_model_journal(client, run.journal_path)
        # The start comes again for the id of the model; the lines after the cursor follow.
        self.assertEqual(result, {"sent": 3, "skipped": 2, "failed": []})
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in healthy.calls()],
            ["external", "metrics", "update", "finish"],
        )
        self.assertEqual(self.cursor(run), "5\n")

    def test_a_refused_call_keeps_the_cursor_before_it_and_the_sync_meets_it_again(self) -> None:
        server = FakeLbb()
        server.refuse["/v1/evals/models/external/update"] = (409, PARAM_CONFLICT)
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            with self.assertRaises(LbbError):
                run.log_params({"lr": "1"})
            run.log({"a": 1.0}, step=1)
            run.finish("done")
        self.assertEqual(self.cursor(run), "1\n")
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            result = lbb.sync_model_journal(client, run.journal_path)
        self.assertEqual(result["sent"], 0)
        self.assertEqual([failure["seq"] for failure in result["failed"]], [2])
        self.assertIn("param_conflict", result["failed"][0]["error"])

    def test_a_run_that_goes_on_a_journal_with_unsent_lines_does_not_move_the_cursor(self) -> None:
        down = FakeLbb()
        down.down = True
        with LbbClient("http://h", max_retries=0, transport=down.transport) as client:
            first = client.evals.start_run(NAME, journal_dir=self.dir)
            first.heartbeat()
        server = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            second = client.evals.start_run(NAME, journal_dir=self.dir)
            second.heartbeat()
            self.assertFalse(second.offline)
        self.assertEqual(len(server.seen), 2)
        self.assertIsNone(self.cursor(second))
        with LbbClient("http://h", max_retries=0, transport=FakeLbb().transport) as client:
            result = lbb.sync_model_journal(client, second.journal_path)
        self.assertEqual(result, {"sent": 4, "skipped": 0, "failed": []})


class ReportedResultsRunTests(TempDirCase):
    def start(self, **fields: Any) -> tuple[FakeLbb, lbb.ModelRun]:
        server = FakeLbb()
        client = LbbClient("http://h", max_retries=0, transport=server.transport)
        self.addCleanup(client.close)
        return server, client.evals.start_run(NAME, journal_dir=self.dir, **fields)

    def test_the_results_are_journaled_before_they_are_sent(self) -> None:
        server = FakeLbb()
        journal = self.dir / f"{NAME}.jsonl"
        in_journal: list[list[str]] = []

        def look(request: httpx.Request) -> None:
            lines = read_journal(journal)[1:]
            in_journal.append([line["call"] for line in lines])

        server.on_request = look
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            run.report_results([result_of(), result_of("dims", 0.25)])
        # At the start request the journal held the start; at the results request, the results.
        self.assertEqual(in_journal, [["start"], ["start", "results"]])
        _, line = read_journal(journal)[1:]
        self.assertEqual(list(line), ["seq", "at", "call", "body"])
        self.assertEqual(line["seq"], 2)
        self.assertEqual(line["call"], "results")
        self.assertEqual(line["body"], {"results": [result_of(), result_of("dims", 0.25)]})
        path, body = server.calls()[1]
        self.assertEqual(path, "/v1/evals/models/results")
        self.assertEqual(server.seen[1].url.params["id"], MODEL_ID)
        self.assertEqual(body, line["body"])
        self.assertEqual(journal.with_suffix(".cursor").read_text(encoding="utf-8"), "2\n")

    def test_a_result_the_run_cannot_write_is_refused_before_anything_is_journaled(self) -> None:
        server, run = self.start()
        for results, error in [
            ([], ValueError),
            ([result_of(value=float("nan"))], ValueError),
            ([result_of(value=float("inf"))], ValueError),
            ([result_of(), "not-a-result"], TypeError),
            ([result_of(), {"value": object()}], TypeError),
        ]:
            with self.assertRaises(error, msg=repr(results)):
                run.report_results(results)  # type: ignore[arg-type]
        self.assertEqual(len(read_journal(run.journal_path)), 2)
        self.assertEqual(len(server.seen), 1)

    def test_more_than_200_results_are_sent_as_calls_of_200_in_order(self) -> None:
        server, run = self.start()
        results = [result_of(label=f"label-{index}", value=index / 1000) for index in range(450)]
        run.report_results(results)
        run.report_results(results[:200])
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in server.calls()],
            ["external", "results", "results", "results", "results"],
        )
        sent = [body["results"] for _, body in server.calls()[1:]]
        self.assertEqual([len(batch) for batch in sent], [200, 200, 50, 200])
        self.assertEqual(sent[0] + sent[1] + sent[2], results)
        lines = read_journal(run.journal_path)[1:]
        self.assertEqual([line["call"] for line in lines][1:], ["results"] * 4)
        self.assertEqual([line["seq"] for line in lines], [1, 2, 3, 4, 5])
        self.assertEqual([line["body"]["results"] for line in lines[1:]], sent)
        self.assertEqual(server.results, 650)
        self.assertEqual(model_run_module.BATCH_RESULTS, 200)

    def test_a_run_that_cannot_reach_lbb_journals_the_results_and_a_sync_delivers_them(
        self,
    ) -> None:
        down = FakeLbb()
        down.down = True
        with LbbClient("http://h", max_retries=0, transport=down.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            self.assertTrue(run.offline)
            run.report_results([result_of(label=f"label-{index}") for index in range(201)])
            run.report_results([result_of("dims", 0.25, ci=[0.2, 0.3], n_unit="image")])
        self.assertEqual(len(down.seen), 1)
        lines = read_journal(run.journal_path)[1:]
        self.assertEqual(
            [line["call"] for line in lines], ["start", "results", "results", "results"]
        )
        self.assertEqual([len(line["body"]["results"]) for line in lines[1:]], [200, 1, 1])
        cursor = run.journal_path.with_suffix(".cursor")
        self.assertFalse(cursor.exists())

        back = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=back.transport) as online:
            result = lbb.sync_model_journal(online, run.journal_path)
        self.assertEqual(result, {"sent": 4, "skipped": 0, "failed": []})
        self.assertEqual(
            [(path.rsplit("/", 1)[-1], body) for path, body in back.calls()],
            list(
                zip(
                    ["external", "results", "results", "results"],
                    [line["body"] for line in lines],
                    strict=True,
                )
            ),
        )
        self.assertEqual(
            [request.url.params.get("id") for request in back.seen],
            [None, MODEL_ID, MODEL_ID, MODEL_ID],
        )
        self.assertEqual(cursor.read_text(encoding="utf-8"), "4\n")

        again = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=again.transport) as online:
            second = lbb.sync_model_journal(online, run.journal_path)
        self.assertEqual(second, {"sent": 0, "skipped": 4, "failed": []})
        self.assertEqual(again.seen, [])

    def test_a_replay_of_the_results_is_safe(self) -> None:
        server, run = self.start()
        run.report_results([result_of()])
        cursor = run.journal_path.with_suffix(".cursor")
        cursor.unlink()
        # The cursor is lost: the sync sends every line again, and none fails.
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            result = lbb.sync_model_journal(client, run.journal_path)
        self.assertEqual(result, {"sent": 2, "skipped": 0, "failed": []})
        results_calls = [body for path, body in server.calls() if path.endswith("/results")]
        self.assertEqual(results_calls, [{"results": [result_of()]}] * 2)

    def test_a_journal_written_by_another_sdk_with_results_is_synced(self) -> None:
        path = self.dir / "other_run.jsonl"
        results = [{"test": {"name": "t"}, "scorer": {"name": "s"}, "label": "all", "value": 1.5}]
        lines = [
            '{"format":"lbb-model-journal/1","name":"other.run","created":"2026-12-12T09:00:00.000Z"}',
            '{"seq":1,"at":1790000000000,"call":"start","body":{"name":"other.run"}}',
            json.dumps(
                {"seq": 2, "at": 1790000000100, "call": "results", "body": {"results": results}}
            ),
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        server = FakeLbb()
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            result = lbb.sync_model_journal(client, path)
        self.assertEqual(result, {"sent": 2, "skipped": 0, "failed": []})
        self.assertEqual(server.calls()[1], ("/v1/evals/models/results", {"results": results}))
        self.assertEqual(server.seen[1].url.params["id"], MODEL_ID)

    def test_a_4xx_answer_is_raised_and_the_run_stays_online(self) -> None:
        server, run = self.start()
        server.refuse["/v1/evals/models/results"] = (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                    "message": "a test needs a name, a release, a dataset or a described dataset",
                }
            },
        )
        with self.assertRaises(LbbError) as raised:
            run.report_results([result_of()])
        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.code, "invalid_request")
        self.assertFalse(run.offline)
        # The refused call stays in the journal, and the cursor stays before it.
        self.assertEqual(
            [line["call"] for line in read_journal(run.journal_path)[1:]], ["start", "results"]
        )
        self.assertEqual(run.journal_path.with_suffix(".cursor").read_text(encoding="utf-8"), "1\n")
        run.heartbeat()
        self.assertEqual(len(server.seen), 3)
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            result = lbb.sync_model_journal(client, run.journal_path)
        self.assertEqual(result["sent"], 0)
        self.assertEqual([failure["seq"] for failure in result["failed"]], [2])
        self.assertIn("invalid_request", result["failed"][0]["error"])

    def test_a_5xx_answer_takes_the_run_offline_and_the_results_stay_in_the_journal(self) -> None:
        server, run = self.start()
        server.refuse["/v1/evals/models/results"] = (503, {"error": {"message": "busy"}})
        run.report_results([result_of()])
        self.assertTrue(run.offline)
        run.report_results([result_of("dims")])
        self.assertEqual(len(server.seen), 2)
        self.assertEqual(
            [line["call"] for line in read_journal(run.journal_path)[1:]],
            ["start", "results", "results"],
        )

    def test_a_finished_run_takes_no_more_results(self) -> None:
        server, run = self.start()
        run.finish("done")
        with self.assertRaises(RuntimeError):
            run.report_results([result_of()])
        self.assertEqual(len(server.seen), 2)

    def test_a_run_starts_with_data_that_is_not_in_lbb(self) -> None:
        described = {"name": "public-pool-x", "version": "2024-1", "rows": 1200}
        datasets = [
            {"described": described, "role": "train"},
            {"dataset": "ds_0123456789abcdef01234567", "role": "val"},
        ]
        server, run = self.start(datasets=datasets)
        self.assertEqual(
            server.calls()[0], ("/v1/evals/models/external", {"name": NAME, "datasets": datasets})
        )
        self.assertEqual(
            read_journal(run.journal_path)[1]["body"], {"name": NAME, "datasets": datasets}
        )
        # The body is what the generated start type accepts: exactly one of the two keys.
        for entry in datasets:
            models.EvalExternalDataset.model_validate(entry)


class ContextManagerTests(TempDirCase):
    def run_with(self, body: Any) -> tuple[FakeLbb, lbb.ModelRun, BaseException | None]:
        server = FakeLbb()
        raised: BaseException | None = None
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            try:
                with run:
                    body(run)
            except BaseException as error:
                raised = error
        return server, run, raised

    def finish_of(self, server: FakeLbb) -> dict[str, Any]:
        finishes = [body for path, body in server.calls() if path.endswith("/finish")]
        self.assertEqual(len(finishes), 1)
        return finishes[0]

    def test_a_clean_exit_finishes_the_model_done_after_sending_the_points(self) -> None:
        server, run, raised = self.run_with(lambda run: run.log({"a": 1.0}, step=1))
        self.assertIsNone(raised)
        self.assertEqual(self.finish_of(server), {"status": "done"})
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in server.calls()],
            ["external", "metrics", "finish"],
        )

    def test_an_exception_finishes_the_model_failed_and_is_raised_again(self) -> None:
        def body(run: lbb.ModelRun) -> None:
            run.log({"a": 1.0}, step=1)
            raise RuntimeError("out of memory")

        server, _, raised = self.run_with(body)
        self.assertIsInstance(raised, RuntimeError)
        self.assertEqual(str(raised), "out of memory")
        self.assertEqual(self.finish_of(server), {"status": "failed"})
        self.assertEqual(server.calls()[1][0], "/v1/evals/models/metrics")

    def test_ctrl_c_finishes_the_model_stopped(self) -> None:
        def body(run: lbb.ModelRun) -> None:
            raise KeyboardInterrupt

        server, _, raised = self.run_with(body)
        self.assertIsInstance(raised, KeyboardInterrupt)
        self.assertEqual(self.finish_of(server), {"status": "stopped"})

    def test_the_error_of_the_log_does_not_hide_the_error_of_the_script(self) -> None:
        def body(run: lbb.ModelRun) -> None:
            raise RuntimeError("out of memory")

        server = FakeLbb()
        server.refuse["/v1/evals/models/external/finish"] = (409, PARAM_CONFLICT)
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            with self.assertRaises(RuntimeError) as raised:
                with run:
                    body(run)
        self.assertEqual(str(raised.exception), "out of memory")

    def test_the_error_of_the_finish_is_raised_when_the_script_is_clean(self) -> None:
        server = FakeLbb()
        server.refuse["/v1/evals/models/external/finish"] = (409, PARAM_CONFLICT)
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = client.evals.start_run(NAME, journal_dir=self.dir)
            with self.assertRaises(LbbError):
                with run:
                    pass

    def test_a_run_that_finished_by_itself_is_not_finished_again(self) -> None:
        def body(run: lbb.ModelRun) -> None:
            run.finish("stopped")

        server, _, raised = self.run_with(body)
        self.assertIsNone(raised)
        self.assertEqual(self.finish_of(server), {"status": "stopped"})

    def test_an_offline_run_finishes_into_the_journal(self) -> None:
        server = FakeLbb()
        server.down = True
        with LbbClient("http://h", max_retries=0, transport=server.transport) as client:
            with client.evals.start_run(NAME, journal_dir=self.dir) as run:
                run.log({"a": 1.0}, step=1)
        self.assertEqual(
            [line["call"] for line in read_journal(run.journal_path)[1:]],
            ["start", "metrics", "finish"],
        )
        self.assertEqual(read_journal(run.journal_path)[-1]["body"], {"status": "done"})


class AsyncModelRunTests(TempDirCase, unittest.IsolatedAsyncioTestCase):
    async def test_an_async_run_logs_and_finishes_through_the_same_journal(self) -> None:
        server = FakeLbb()
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            async with await client.evals.start_run(
                NAME, journal_dir=self.dir, params={"lr": 3e-4}
            ) as run:
                self.assertIsInstance(run, lbb.AsyncModelRun)
                await run.log_params({"epochs": 2})
                for step in range(1001):
                    await run.log({"a": 1.0}, step=step)
                await run.log_tags(["x"])
                await run.log_output("weights", SHA)
                await run.note(decision="keep")
                await run.heartbeat()
            self.assertEqual(run.model_id, MODEL_ID)
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in server.calls()],
            [
                "external",
                "update",
                "metrics",
                "update",
                "update",
                "note",
                "update",
                "metrics",
                "finish",
            ],
        )
        self.assertEqual(
            [len(body["points"]) for path, body in server.calls() if path.endswith("/metrics")],
            [1000, 1],
        )
        self.assertEqual(server.calls()[-1][1], {"status": "done"})
        self.assertEqual(len(read_journal(run.journal_path)), 10)

    async def test_an_async_exception_finishes_failed_and_is_raised_again(self) -> None:
        server = FakeLbb()
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            with self.assertRaises(ValueError):
                async with await client.evals.start_run(NAME, journal_dir=self.dir):
                    raise ValueError("diverged")
        self.assertEqual(server.calls()[-1][1], {"status": "failed"})

    async def test_an_async_offline_run_is_synced_by_the_async_sync(self) -> None:
        server = FakeLbb()
        server.down = True
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = await client.evals.start_run(NAME, journal_dir=self.dir)
            self.assertTrue(run.offline)
            await run.log({"a": 1.0}, step=1)
            await run.finish("done")
        back = FakeLbb()
        async with AsyncLbbClient("http://h", max_retries=0, transport=back.transport) as client:
            result = await lbb.sync_model_journal_async(client, run.journal_path)
            again = await lbb.sync_model_journal_async(client, run.journal_path)
        self.assertEqual(result, {"sent": 3, "skipped": 0, "failed": []})
        self.assertEqual(again, {"sent": 0, "skipped": 3, "failed": []})
        self.assertEqual(len(back.seen), 3)
        self.assertEqual(run.journal_path.with_suffix(".cursor").read_text(encoding="utf-8"), "3\n")

    async def test_an_async_run_reports_results_in_batches_through_the_journal(self) -> None:
        server = FakeLbb()
        results = [result_of(label=f"label-{index}") for index in range(201)]
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = await client.evals.start_run(NAME, journal_dir=self.dir)
            await run.report_results(results)
            with self.assertRaises(ValueError):
                await run.report_results([])
            with self.assertRaises(TypeError):
                await run.report_results(["no"])  # type: ignore[list-item]
            await run.finish("done")
            with self.assertRaises(RuntimeError):
                await run.report_results(results)
        self.assertEqual(
            [path.rsplit("/", 1)[-1] for path, _ in server.calls()],
            ["external", "results", "results", "finish"],
        )
        sent = [body["results"] for path, body in server.calls() if path.endswith("/results")]
        self.assertEqual([len(batch) for batch in sent], [200, 1])
        self.assertEqual(sent[0] + sent[1], results)
        self.assertEqual(server.seen[1].url.params["id"], MODEL_ID)
        self.assertEqual(
            [line["call"] for line in read_journal(run.journal_path)[1:]],
            ["start", "results", "results", "finish"],
        )

    async def test_an_async_offline_run_syncs_its_results(self) -> None:
        server = FakeLbb()
        server.down = True
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = await client.evals.start_run(NAME, journal_dir=self.dir)
            await run.report_results([result_of()])
        self.assertEqual(len(server.seen), 1)
        back = FakeLbb()
        async with AsyncLbbClient("http://h", max_retries=0, transport=back.transport) as client:
            result = await lbb.sync_model_journal_async(client, run.journal_path)
            again = await lbb.sync_model_journal_async(client, run.journal_path)
        self.assertEqual(result, {"sent": 2, "skipped": 0, "failed": []})
        self.assertEqual(again, {"sent": 0, "skipped": 2, "failed": []})
        self.assertEqual(back.calls()[1], ("/v1/evals/models/results", {"results": [result_of()]}))

    async def test_an_async_4xx_answer_for_results_is_raised_to_the_caller(self) -> None:
        server = FakeLbb()
        server.refuse["/v1/evals/models/results"] = (
            400,
            {"error": {"code": "invalid_request", "message": "no"}},
        )
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = await client.evals.start_run(NAME, journal_dir=self.dir)
            with self.assertRaises(LbbError) as raised:
                await run.report_results([result_of()])
            self.assertEqual(raised.exception.status_code, 400)
            self.assertFalse(run.offline)

    async def test_an_async_param_conflict_is_raised_to_the_caller(self) -> None:
        server = FakeLbb()
        server.refuse["/v1/evals/models/external/update"] = (409, PARAM_CONFLICT)
        async with AsyncLbbClient("http://h", max_retries=0, transport=server.transport) as client:
            run = await client.evals.start_run(NAME, journal_dir=self.dir)
            with self.assertRaises(LbbError):
                await run.log_params({"lr": "1"})
            self.assertFalse(run.offline)


class PublicSurfaceTests(unittest.TestCase):
    def test_the_helpers_are_exported_from_the_package(self) -> None:
        self.assertIs(lbb.ModelRun, model_run_module.ModelRun)
        self.assertIs(lbb.AsyncModelRun, model_run_module.AsyncModelRun)
        self.assertIs(lbb.sync_model_journal, model_run_module.sync_model_journal)
        self.assertIs(lbb.sync_model_journal_async, model_run_module.sync_model_journal_async)
        self.assertEqual(model_run_module.JOURNAL_FORMAT, "lbb-model-journal/1")
        self.assertEqual(model_run_module.BATCH_POINTS, 1000)
        self.assertEqual(model_run_module.DEFAULT_JOURNAL_DIR, ".lbb/models")

    def test_no_domain_word_is_in_the_journal_module(self) -> None:
        source = inspect.getsource(model_run_module)
        self.assertIsNone(re.search(r"drawing|sheet|door|floor", source, re.IGNORECASE))


if __name__ == "__main__":
    unittest.main()
