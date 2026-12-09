"""A use of a model that a newer server adds (slice 0c of the examples datasets).

A roll or a rollback can leave a client older than the server. The ``use`` of a
response row (a model choice, or what an experiment changes) then takes any
string too, so one unknown use does not fail a whole page. A known use stays the
enum member. A request keeps the strict enum."""

from __future__ import annotations

import unittest

import httpx
from pydantic import ValidationError

from lbb import AsyncLbbClient, LbbClient, models

from test_client import capturing_transport, choice_payload  # isort: skip


def mixed_rows() -> list[dict]:
    """One row of each use: two the SDK knows and one a newer server adds."""
    return [choice_payload(use) for use in ("extract", "annotate", "embed")]


class UnknownModelUseTests(unittest.TestCase):
    def check(self, page: models.ModelChoiceList, more: list[models.ModelChoice]) -> None:
        self.assertEqual(len(page.data), 3)
        # A known use is still the enum, so existing code that compares it keeps working.
        self.assertIs(page.data[0].use, models.ModelUse.extract)
        self.assertIs(page.data[2].use, models.ModelUse.embed)
        # An unknown use parses and stays available as the plain string.
        self.assertEqual(page.data[1].use, "annotate")
        self.assertIsInstance(page.data[1], models.ModelChoice)
        self.assertEqual(page.data[1].source.value, "person")
        self.assertEqual(page.data[1].model_dump(mode="json")["use"], "annotate")
        self.assertEqual([row.use for row in more][1], "annotate")

    def test_a_list_with_a_use_a_newer_server_adds_still_parses(self) -> None:
        seen: list[httpx.Request] = []
        page = {"object": "list", "data": mixed_rows(), "has_more": False}
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, [{"json": page}] * 2)
        ) as client:
            listed = client.models.choices.list()
            more = list(client.models.choices.all())
        self.check(listed, more)

    def test_an_experiment_that_changes_a_use_a_newer_server_adds_still_parses(self) -> None:
        known = models.EvalExperimentChange.model_validate({"kind": "model", "use": "extract"})
        self.assertIs(known.use, models.ModelUse.extract)
        unknown = models.EvalExperimentChange.model_validate({"kind": "model", "use": "annotate"})
        self.assertEqual(unknown.use, "annotate")
        self.assertEqual(unknown.model_dump(mode="json", exclude_none=True)["use"], "annotate")
        revision = models.EvalExperimentChange.model_validate({"kind": "revision"})
        self.assertIsNone(revision.use)

    def test_a_request_keeps_the_strict_use(self) -> None:
        with self.assertRaises(ValidationError):
            models.ModelChoicePutRequest.model_validate(
                {"use": "annotate", "model": {"provider": "mock", "model": "m"}}
            )
        with self.assertRaises(ValidationError):
            models.EvalExperimentModelChange.model_validate(
                {"use": "annotate", "model": {"provider": "mock", "model": "m"}}
            )


class AsyncUnknownModelUseTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_parses_an_unknown_use_too(self) -> None:
        seen: list[httpx.Request] = []
        page = {"object": "list", "data": mixed_rows(), "has_more": False}
        async with AsyncLbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, [{"json": page}] * 2)
        ) as client:
            listed = await client.models.choices.list()
            more = [row async for row in client.models.choices.all()]
        UnknownModelUseTests.check(self, listed, more)  # type: ignore[arg-type]
