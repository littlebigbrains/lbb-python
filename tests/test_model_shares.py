"""Shared trained models: the sharing of a graph's models with the environment, and what other
graphs shared with this environment (``client.models.shares``, ``client.models.shared``)."""

from __future__ import annotations

import json
import unittest

import httpx

from lbb import AsyncLbbClient, LbbClient, models

from test_client import capturing_transport  # isort: skip

MODEL = "mdl_0123456789abcdef01234567"


def share_payload(scope: str = "environment") -> dict:
    shared = scope != "graph"
    return {
        "object": "model_share",
        "model": MODEL,
        "name": "clef-sft-1",
        "base": "Clef-flash",
        "task": "decide",
        "serves": ["decide", "route", "fit"],
        "scope": scope,
        "since": "2026-12-18T21:40:00Z" if shared else None,
        "by": "key:key_1" if shared else None,
        "shareable": True,
        "not_shareable_because": None,
    }


def shared_payload() -> dict:
    return {
        "object": "shared_model",
        "model": MODEL,
        "name": "clef-sft-1",
        "base": "Clef-flash",
        "task": "decide",
        "serves": ["decide", "route", "fit"],
        "scope": "environment",
        "source": {
            "scope": "environment",
            "environment": {"name": "Production", "slug": "prod"},
            "graph": "drawings",
        },
        "served_here": False,
        "not_served_because": "not_pro",
    }


class ModelSharesTests(unittest.TestCase):
    def test_shares_map_each_operation_to_its_route_with_typed_answers(self) -> None:
        seen: list[httpx.Request] = []
        listing = {
            "object": "list",
            "scopes_available": ["graph", "environment"],
            "data": [share_payload("graph")],
        }
        responses = [
            {"json": listing},
            {"json": share_payload("environment")},
            {"json": share_payload("graph")},
            {"json": {"object": "list", "data": [shared_payload()]}},
        ]
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, responses)
        ) as client:
            listed = client.models.shares.list()
            shared_now = client.models.shares.set(model=MODEL, scope="environment")
            narrowed = client.models.shares.set(
                model=MODEL, scope=models.ModelShareScope.graph, graph="other"
            )
            others = client.models.shared()
        self.assertEqual(
            [scope.value for scope in listed.scopes_available], ["graph", "environment"]
        )
        self.assertIs(listed.data[0].scope, models.ModelShareScope.graph)
        self.assertIs(shared_now.scope, models.ModelShareScope.environment)
        self.assertEqual(shared_now.by, "key:key_1")
        self.assertIs(narrowed.scope, models.ModelShareScope.graph)
        self.assertEqual(others.data[0].source.environment.slug, "prod")
        self.assertEqual(others.data[0].source.graph, "drawings")
        self.assertEqual(others.data[0].not_served_because, "not_pro")
        self.assertEqual(
            [(request.method, request.url.path, dict(request.url.params)) for request in seen],
            [
                ("GET", "/v1/models/shares", {"graph": "crm"}),
                ("PUT", "/v1/models/shares", {"graph": "crm"}),
                ("PUT", "/v1/models/shares", {"graph": "other"}),
                ("GET", "/v1/models/shared", {"graph": "crm"}),
            ],
        )
        self.assertEqual(json.loads(seen[1].content), {"model": MODEL, "scope": "environment"})
        self.assertEqual(json.loads(seen[2].content), {"model": MODEL, "scope": "graph"})

    def test_a_candidate_names_where_a_shared_model_comes_from(self) -> None:
        candidate = models.ModelTrialCandidate.model_validate(
            {
                "provider": "lbb",
                "model": MODEL,
                "label": "Trained Clef-flash model · clef-sft-1 · shared from drawings",
                "available": True,
                "shared": shared_payload()["source"],
            }
        )
        assert candidate.shared is not None
        self.assertEqual(candidate.shared.graph, "drawings")
        own = models.ModelTrialCandidate.model_validate(
            {"provider": "lbb", "model": MODEL, "label": "Trained", "available": True}
        )
        self.assertIsNone(own.shared)


class AsyncModelSharesTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_has_the_same_calls(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            {"json": {"object": "list", "scopes_available": ["graph"], "data": []}},
            {"json": share_payload("environment")},
            {"json": {"object": "list", "data": []}},
        ]
        async with AsyncLbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, responses)
        ) as client:
            listed = await client.models.shares.list()
            row = await client.models.shares.set(model=MODEL, scope="environment")
            shared = await client.models.shared()
        self.assertEqual(listed.data, [])
        self.assertIs(row.scope, models.ModelShareScope.environment)
        self.assertEqual(shared.data, [])
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("GET", "/v1/models/shares"),
                ("PUT", "/v1/models/shares"),
                ("GET", "/v1/models/shared"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
