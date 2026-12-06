"""Workflow activities: ``reason_activity``, ``decide_activity`` and
``embed_activity`` on the client, ``graph(name)`` and the async client."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbClient, LbbError
from lbb.models import (
    DecideActivityResponse,
    EmbedActivityResponse,
    ReasonActivityResponse,
    ReasonImage,
)

SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "description": {"type": "string"}},
    "required": ["code", "description"],
}
REASONED = {
    "value": {"code": "P3", "description": "Drip tray 55x45"},
    "model": "claude-sonnet-5-5",
    "tokens_in": 92,
    "tokens_out": 21,
    "cost_micro_usd": 591,
    "cached": False,
}
QUESTIONS = {
    "kind": {
        "instructions": "What is the document?",
        "criteria": {"invoice": "an invoice", "letter": "a letter"},
    }
}
DECIDED = {
    "answers": {
        "kind": {
            "choice": "invoice",
            "confidence": 0.97,
            "probabilities": {"invoice": 0.97, "letter": 0.03},
        }
    },
    "model": "jev-latest",
    "tokens_in": 214,
    "tokens_out": 12,
    "cost_micro_usd": 0,
    "cached": True,
}
EMBEDDED = {
    "vectors": [[0.1, 0.2]],
    "model": "openai/text-embedding-3-small",
    "dim": 2,
    "tokens_in": 5,
    "cost_micro_usd": 0,
    "cached": False,
}
EFFECT = "0f3c9a51e2d84b7aa1c6d2e9b0f47a13/define-p3"


def capturing_transport(
    captured: list[httpx.Request], responses: list[tuple[int, dict[str, Any]]]
) -> httpx.MockTransport:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        status, body = queue.pop(0) if queue else (200, {})
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def refusal(code: str, status: int) -> tuple[int, dict[str, Any]]:
    return status, {"error": {"code": code, "message": code, "retryable": False}}


class WorkflowActivityTests(unittest.TestCase):
    def test_reason_sends_schema_and_the_effect_id_as_given(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(seen, [(200, REASONED)]),
        ) as client:
            answer = client.reason_activity(
                'Which code does this row define? "P3 Drip tray 55x45"',
                SCHEMA,
                system="You read parts lists.",
                max_tokens=2_000,
                effect_id=EFFECT,
                label="define P3",
            )
        self.assertEqual(answer["value"]["code"], "P3")
        self.assertEqual(
            ReasonActivityResponse.model_validate(answer).cost_micro_usd, 591
        )
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(seen[0].url.path, "/v1/workflows/activities/reason")
        self.assertEqual(dict(seen[0].url.params), {"graph": "docs"})
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "prompt": 'Which code does this row define? "P3 Drip tray 55x45"',
                "schema": SCHEMA,
                "system": "You read parts lists.",
                "max_tokens": 2_000,
                "effect_id": EFFECT,
                "label": "define P3",
            },
        )

    def test_reason_sends_images_of_the_graph_in_their_order(self) -> None:
        first, second, third = "ab" * 32, "01" * 32, "ef" * 32
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(
                seen, [(200, REASONED), (200, REASONED), (200, REASONED)]
            ),
        ) as client:
            # A bare SHA-256, the wire mapping and the model mix.
            client.reason_activity(
                "What is shown?",
                SCHEMA,
                effect_id=EFFECT,
                images=[first, {"file_sha256": second}, ReasonImage(file_sha256=third)],
            )
            # An empty list is no field: an older server, which refuses
            # `images`, still takes the call.
            client.reason_activity("What is shown?", SCHEMA, images=[])
            client.reason_activity("What is shown?", SCHEMA)
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "prompt": "What is shown?",
                "schema": SCHEMA,
                "effect_id": EFFECT,
                "images": [
                    {"file_sha256": first},
                    {"file_sha256": second},
                    {"file_sha256": third},
                ],
            },
        )
        for request in seen[1:]:
            self.assertEqual(
                json.loads(request.content), {"prompt": "What is shown?", "schema": SCHEMA}
            )

    def test_the_refusals_of_images_raise_with_their_code(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            refusal("model_no_image_input", 400),
            refusal("file_not_found", 404),
            refusal("image_unsupported", 400),
            refusal("image_too_large", 400),
        ]
        with LbbClient(
            "http://h", graph="docs", transport=capturing_transport(seen, responses)
        ) as client:
            codes = []
            for _ in responses:
                with self.assertRaises(LbbError) as raised:
                    client.reason_activity("p", SCHEMA, images=["ab" * 32])
                codes.append((raised.exception.status_code, raised.exception.code))
        self.assertEqual(
            codes,
            [
                (400, "model_no_image_input"),
                (404, "file_not_found"),
                (400, "image_unsupported"),
                (400, "image_too_large"),
            ],
        )
        # A refusal is final: one request each.
        self.assertEqual(len(seen), 4)

    def test_reason_sends_the_model_a_call_names(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(seen, [(200, REASONED), (200, REASONED)]),
        ) as client:
            client.reason_activity("p", SCHEMA, model="claude-sonnet-5-5")
            # The model and the images of one call go together: the model that
            # runs the call is the one that has to take the images.
            client.reason_activity(
                "p", SCHEMA, model="claude-sonnet-5-5", images=["ab" * 32]
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {"prompt": "p", "schema": SCHEMA, "model": "claude-sonnet-5-5"},
        )
        self.assertEqual(
            json.loads(seen[1].content),
            {
                "prompt": "p",
                "schema": SCHEMA,
                "model": "claude-sonnet-5-5",
                "images": [{"file_sha256": "ab" * 32}],
            },
        )

    def test_a_call_without_an_effect_id_sends_neither_effect_id_nor_label(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(seen, [(200, DECIDED), (200, EMBEDDED)]),
        ) as client:
            decided = client.decide_activity({"text": "Invoice 2026-118"}, QUESTIONS)
            embedded = client.graph("other").embed_activity(["P3 Drip tray 55x45"])
        self.assertEqual(
            DecideActivityResponse.model_validate(decided).answers["kind"].choice,
            "invoice",
        )
        self.assertEqual(EmbedActivityResponse.model_validate(embedded).dim, 2)
        self.assertEqual(
            json.loads(seen[0].content),
            {"state": {"text": "Invoice 2026-118"}, "questions": QUESTIONS},
        )
        self.assertEqual(seen[1].url.path, "/v1/workflows/activities/embed")
        self.assertEqual(dict(seen[1].url.params), {"graph": "other"})
        self.assertEqual(json.loads(seen[1].content), {"texts": ["P3 Drip tray 55x45"]})

    def test_decide_and_embed_pass_the_effect_id_and_label(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(seen, [(200, DECIDED), (200, EMBEDDED)]),
        ) as client:
            client.graph("docs").decide_activity(
                "x", QUESTIONS, effect_id="abc/triage", label="triage"
            )
            client.embed_activity(["a"], effect_id="abc/triage")
        self.assertEqual(json.loads(seen[0].content)["effect_id"], "abc/triage")
        self.assertEqual(json.loads(seen[0].content)["label"], "triage")
        self.assertEqual(
            json.loads(seen[1].content), {"texts": ["a"], "effect_id": "abc/triage"}
        )

    def test_embed_refuses_one_string(self) -> None:
        with LbbClient("http://h", transport=capturing_transport([], [])) as client:
            with self.assertRaises(TypeError):
                client.embed_activity("one text")

    def test_a_refused_request_raises_at_once(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, [refusal("activity_request_refused", 422)] * 2
            ),
            max_retries=2,
            retry_delay=0,
        ) as client:
            with self.assertRaises(LbbError) as raised:
                client.reason_activity("p", {"type": "object"}, effect_id="a/b")
        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(raised.exception.code, "activity_request_refused")
        self.assertEqual(len(seen), 1)

    def test_a_5xx_is_retried_only_with_an_effect_id(self) -> None:
        answers = [(503, {"error": {"message": "busy"}}), (200, EMBEDDED)]
        kept: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(kept, answers),
            max_retries=1,
            retry_delay=0,
        ) as client:
            client.embed_activity(["a"], effect_id="t/embed")
        self.assertEqual(len(kept), 2)

        unkept: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(unkept, answers),
            max_retries=1,
            retry_delay=0,
        ) as client:
            with self.assertRaises(LbbError):
                client.embed_activity(["a"])
        self.assertEqual(len(unkept), 1)


class AsyncWorkflowActivityTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_activities_are_awaitable(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(
                seen, [(200, REASONED), (200, DECIDED), (200, EMBEDDED)]
            ),
        ) as client:
            reasoned = await client.reason_activity(
                "p", SCHEMA, effect_id=EFFECT
            )
            decided = await client.graph("docs").decide_activity(
                {"text": "x"}, QUESTIONS, label="triage"
            )
            embedded = await client.embed_activity(["a", "b"], effect_id="e/1")
        self.assertEqual(reasoned["value"]["code"], "P3")
        self.assertTrue(decided["cached"])
        self.assertEqual(embedded["dim"], 2)
        self.assertEqual(
            [request.url.path for request in seen],
            [
                "/v1/workflows/activities/reason",
                "/v1/workflows/activities/decide",
                "/v1/workflows/activities/embed",
            ],
        )
        self.assertEqual(
            json.loads(seen[0].content),
            {"prompt": "p", "schema": SCHEMA, "effect_id": EFFECT},
        )
        self.assertEqual(json.loads(seen[1].content)["label"], "triage")

    async def test_async_reason_sends_images(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="docs",
            transport=capturing_transport(seen, [(200, REASONED)]),
        ) as client:
            await client.reason_activity("p", SCHEMA, images=["cd" * 32])
        self.assertEqual(
            json.loads(seen[0].content),
            {"prompt": "p", "schema": SCHEMA, "images": [{"file_sha256": "cd" * 32}]},
        )


if __name__ == "__main__":
    unittest.main()
