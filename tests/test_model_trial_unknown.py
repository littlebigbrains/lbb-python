"""A model with a field that a newer server adds (slice 0e of the examples datasets).

A roll or a rollback can leave a client older than the server. The model of a
response row (a trial's candidate, a switch, a choice, an experiment's arm, a
workflow test) then keeps any field the SDK does not know, so one newer model
does not fail a whole page. It is still a ``ModelTrialModel``. A request keeps
the strict model."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx
from pydantic import ValidationError

from lbb import AsyncLbbClient, LbbClient, models

from test_client import (  # isort: skip
    HAIKU_LOW,
    TRIAL_ID,
    capturing_transport,
    choice_payload,
    switch_payload,
    trial_payload,
)
from test_workflow_tests import ID as TEST_ID, workflow_test  # isort: skip

# What a newer server may write beside the three fields of a model.
NEWER = {**HAIKU_LOW, "region": "eu", "thinking": {"budget": 2048}}


class UnknownModelFieldTests(unittest.TestCase):
    def test_a_trial_a_switch_and_the_options_keep_the_field_a_newer_server_adds(self) -> None:
        trial = {**trial_payload("running", 3), "candidate": NEWER, "current": NEWER}
        switch = {**switch_payload(), "model": NEWER, "previous": NEWER}
        option = {
            "job": "ask",
            "checked": 24,
            "candidates": [],
            "current": NEWER,
            "default": NEWER,
            "switched": switch,
        }
        options = {
            "jobs": [option],
            "available": True,
            "budget_micro_usd": 3_000_000,
            "budget_max_micro_usd": 5_000_000,
            "target_default": 40,
            "target_max": 100,
        }
        seen: list[httpx.Request] = []
        responses = [
            {"json": {"trials": [trial]}},
            {"json": trial},
            {"json": {"switches": [switch]}},
            {"json": options},
        ]
        with LbbClient("http://h", graph="crm", transport=capturing_transport(seen, responses)) as client:
            listed = client.models.trials.list()
            got = client.models.trials.get(TRIAL_ID)
            switches = client.models.switches.list()
            offered = client.models.trials.options()
        for read in (listed.trials[0], got):
            self.assertEqual(read.candidate.provider, "anthropic")
            self.assertEqual(read.candidate.model_dump(mode="json")["region"], "eu")
            assert read.current is not None
            self.assertEqual(read.current.model_dump(mode="json")["thinking"], {"budget": 2048})
            # What the page shows of the model reads as before.
            self.assertIsInstance(read.candidate, models.ModelTrialModel)
            self.assertEqual(read.candidate.effort, "low")
        self.assertEqual(switches.switches[0].model.model_dump(mode="json")["region"], "eu")
        previous = switches.switches[0].previous
        assert previous is not None
        self.assertEqual(previous.model_dump(mode="json")["region"], "eu")
        shown = offered.jobs[0]
        assert shown.current is not None and shown.default is not None
        self.assertEqual(shown.current.model_dump(mode="json")["region"], "eu")
        self.assertEqual(shown.default.model_dump(mode="json")["region"], "eu")
        assert shown.switched is not None
        self.assertEqual(shown.switched.model.model_dump(mode="json")["region"], "eu")

    def test_a_choice_and_a_workflow_test_keep_the_field_a_newer_server_adds(self) -> None:
        choice = {**choice_payload("extract"), "model": NEWER, "default": NEWER}
        test = {**workflow_test("done"), "models": {"extract": NEWER, "decide": HAIKU_LOW}}
        page = {"object": "list", "data": [choice], "has_more": False}
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="crm", transport=capturing_transport(seen, [{"json": page}, {"json": test}])) as client:
            choices = client.models.choices.list()
            read = client.workflows.tests.get(TEST_ID)
        row = choices.data[0]
        assert row.model is not None and row.default is not None
        self.assertEqual(row.model.model_dump(mode="json")["thinking"], {"budget": 2048})
        self.assertEqual(row.default.model_dump(mode="json")["region"], "eu")
        assert read.models is not None
        self.assertEqual(read.models["extract"].model_dump(mode="json")["region"], "eu")
        # A model of a field the SDK knows is the same type, with nothing beside it.
        self.assertEqual(read.models["decide"].model_extra, {})

    def test_an_arm_of_an_experiment_keeps_the_field_a_newer_server_adds(self) -> None:
        arm = models.EvalExperimentArm.model_validate(
            {
                "cost_micro_usd": 0,
                "fingerprint": "ab" * 16,
                "models": {"extract": NEWER},
                "revision": "wrev_" + "ab" * 16,
                "test": TEST_ID,
            }
        )
        self.assertEqual(arm.models["extract"].model_dump(mode="json")["region"], "eu")

    def test_a_request_keeps_the_strict_model(self) -> None:
        with self.assertRaises(ValidationError):
            models.ModelTrialModel.model_validate(NEWER)
        with self.assertRaises(ValidationError):
            models.ModelTrialStartRequest.model_validate({"candidate": NEWER})
        with self.assertRaises(ValidationError):
            models.ModelChoicePutRequest.model_validate({"use": "extract", "model": NEWER})
        with self.assertRaises(ValidationError):
            models.WorkflowTestModels.model_validate({"extract": NEWER})
        with self.assertRaises(ValidationError):
            models.EvalExperimentModelChange.model_validate({"use": "extract", "model": NEWER})

    def test_a_request_sends_what_a_person_sets(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="crm", transport=capturing_transport(seen, {"json": {"trials": []}})) as client:
            client.models.trials.create(candidate=HAIKU_LOW)
        self.assertEqual(json.loads(seen[0].content), {"candidate": HAIKU_LOW})


class AsyncUnknownModelFieldTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_keeps_the_field_too(self) -> None:
        trial: dict[str, Any] = {**trial_payload(), "candidate": NEWER}
        seen: list[httpx.Request] = []
        async with AsyncLbbClient("http://h", graph="crm", transport=capturing_transport(seen, [{"json": {"trials": [trial]}}])) as client:
            listed = await client.models.trials.list()
        self.assertEqual(listed.trials[0].candidate.model_dump(mode="json")["region"], "eu")
