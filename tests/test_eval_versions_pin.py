"""The pin of a dataset version create: ``expected_commit_seq``, ``expected_graph_epoch`` and
``expected_profile_rev`` go in the query of ``POST /v1/evals/releases``, never in the body, and a
request without them is the request that has always worked (sync and async clients)."""

from __future__ import annotations

import json
import unittest
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbCapabilityError, LbbClient, LbbError

DS = "ds_1765263000000a1b2c3d4e5f6"
REL = "rel_c9010ce7392c57e41328f47e"
CAPABILITIES = ["dataset_versions_v1", "dataset_versions_pin_v1", "examples_read_v1"]


def version(state: str, **extra: Any) -> dict[str, Any]:
    return {
        "object": "release",
        "id": "" if state == "dry_run" else REL,
        "dataset": DS,
        "name": "v1",
        "state": state,
        "job": None if state == "dry_run" else "job_example_release",
        "error": None,
        "refusal": None,
        "as_of_commit_seq": 41,
        "graph_epoch": "7",
        "profile_rev": 3,
        "root": None,
        **extra,
    }


def server(
    seen: list[httpx.Request],
    answers: list[dict[str, Any]],
    capabilities: list[str] | None = None,
    status: int = 200,
) -> httpx.MockTransport:
    """``/version`` answers the capabilities; each other call takes the next answer."""
    queue = list(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/version":
            return httpx.Response(
                200, json={"capabilities": CAPABILITIES if capabilities is None else capabilities}
            )
        return httpx.Response(status, json=queue.pop(0) if queue else {})

    return httpx.MockTransport(handler)


def posts(seen: list[httpx.Request]) -> list[httpx.Request]:
    return [request for request in seen if request.method == "POST"]


def body_of(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content) if request.content else {}


class PinTests(unittest.TestCase):
    def test_a_create_without_a_pin_is_the_request_that_has_always_worked(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=server(seen, [version("queued")])) as c:
            c.evals.versions.create(DS, "v1", idempotency_key="k-old")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].url.path, "/v1/evals/releases")
        self.assertEqual(sorted(seen[0].url.params.keys()), ["graph"])
        self.assertEqual(body_of(seen[0]), {"dataset": DS, "name": "v1"})
        self.assertEqual(seen[0].headers["idempotency-key"], "k-old")

    def test_the_pin_goes_in_the_query_as_canonical_strings_and_never_in_the_body(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=server(seen, [version("queued")])) as c:
            c.evals.versions.create(
                DS,
                "v1",
                actions=["train"],
                idempotency_key="k-1",
                expected_commit_seq="18446744073709551615",
                expected_graph_epoch=7,
                expected_profile_rev="3",
            )
        (send,) = posts(seen)
        self.assertEqual(send.url.params["expected_commit_seq"], "18446744073709551615")
        self.assertEqual(send.url.params["expected_graph_epoch"], "7")
        self.assertEqual(send.url.params["expected_profile_rev"], "3")
        self.assertEqual(body_of(send), {"dataset": DS, "name": "v1", "actions": ["train"]})
        self.assertEqual(send.headers["idempotency-key"], "k-1")
        self.assertEqual([r.url.path for r in seen], ["/version", "/v1/evals/releases"])

    def test_a_server_without_the_pin_capability_fails_closed_and_sends_nothing(self) -> None:
        for capabilities in (["dataset_versions_v1"], []):
            seen: list[httpx.Request] = []
            with LbbClient(
                "http://h",
                graph="plans",
                transport=server(seen, [version("queued")], capabilities=capabilities),
            ) as c:
                with self.assertRaises(LbbCapabilityError) as raised:
                    c.evals.versions.create(
                        DS,
                        "v1",
                        expected_commit_seq="41",
                        expected_graph_epoch="7",
                        expected_profile_rev="3",
                    )
            self.assertEqual(raised.exception.capability, "dataset_versions_pin_v1")
            self.assertEqual(posts(seen), [])

    def test_a_value_that_is_not_a_canonical_counter_is_refused_before_any_request(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=server(seen, [])) as c:
            for bad in ("", "01", "+1", "-1", " 1", "1 ", "1.0", "0x10", "1e3", "١٢"):
                with self.assertRaises(ValueError, msg=repr(bad)):
                    c.evals.versions.create(
                        DS,
                        "v1",
                        expected_commit_seq=bad,
                        expected_graph_epoch="7",
                        expected_profile_rev="3",
                    )
            for bad_int in (-1, 2**64):
                with self.assertRaises(ValueError, msg=repr(bad_int)):
                    c.evals.versions.create(
                        DS,
                        "v1",
                        expected_commit_seq=bad_int,
                        expected_graph_epoch="7",
                        expected_profile_rev="3",
                    )
            with self.assertRaises(ValueError):
                c.evals.versions.create(
                    DS,
                    "v1",
                    expected_commit_seq="41",
                    expected_graph_epoch="7",
                    expected_profile_rev=2**32,
                )
            for wrong in (True, 1.5, b"1"):
                with self.assertRaises(TypeError, msg=repr(wrong)):
                    c.evals.versions.create(
                        DS,
                        "v1",
                        expected_commit_seq="41",
                        expected_graph_epoch=wrong,  # type: ignore[arg-type]
                        expected_profile_rev="3",
                    )
        self.assertEqual(seen, [])

    def test_the_biggest_u64_is_exact(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=server(seen, [version("queued")])) as c:
            c.evals.versions.create(
                DS,
                "v1",
                expected_commit_seq=2**64 - 1,
                expected_graph_epoch=2**63 + 1,
                expected_profile_rev=2**32 - 1,
            )
        (send,) = posts(seen)
        self.assertEqual(send.url.params["expected_commit_seq"], "18446744073709551615")
        self.assertEqual(send.url.params["expected_graph_epoch"], "9223372036854775809")

    def test_a_pin_is_all_three_or_none(self) -> None:
        seen: list[httpx.Request] = []
        full = {
            "expected_commit_seq": "41",
            "expected_graph_epoch": "7",
            "expected_profile_rev": "3",
        }
        with LbbClient("http://h", graph="plans", transport=server(seen, [])) as c:
            for left in full:
                partial = {name: value for name, value in full.items() if name != left}
                with self.assertRaises(ValueError, msg=left) as raised:
                    c.evals.versions.create(DS, "v1", **partial)  # type: ignore[arg-type]
                self.assertIn(left, str(raised.exception))
        self.assertEqual(seen, [])

    def test_pin_of_reads_the_preview_as_canonical_strings(self) -> None:
        seen: list[httpx.Request] = []
        answers = [
            version(
                "dry_run",
                as_of_commit_seq="18446744073709551615",
                graph_epoch="9",
                profile_rev=3,
            )
        ]
        with LbbClient("http://h", graph="plans", transport=server(seen, answers)) as c:
            preview = c.evals.versions.create(DS, "v1", dry_run=True)
            pin = c.evals.versions.pin_of(preview)
        self.assertEqual(
            pin,
            {
                "expected_commit_seq": "18446744073709551615",
                "expected_graph_epoch": "9",
                "expected_profile_rev": "3",
            },
        )

    def test_pin_of_refuses_what_is_not_a_preview_and_what_lacks_a_field(self) -> None:
        seen: list[httpx.Request] = []
        answers = [
            version("queued"),
            version("dry_run", graph_epoch=None),
            version("dry_run", profile_rev=None),
            version("dry_run", as_of_commit_seq=None),
            version("dry_run", graph_epoch="007"),
        ]
        with LbbClient("http://h", graph="plans", transport=server(seen, answers)) as c:
            previews = [c.evals.versions.create(DS, "v1") for _ in answers]
            for index in (0, 1, 2, 3):
                with self.assertRaises(TypeError, msg=str(index)):
                    c.evals.versions.pin_of(previews[index])
            with self.assertRaises(ValueError):
                c.evals.versions.pin_of(previews[4])

    def test_a_preview_pins_the_create_and_a_retry_repeats_the_same_request(self) -> None:
        seen: list[httpx.Request] = []
        answers = [version("dry_run"), version("queued"), version("queued")]
        with LbbClient("http://h", graph="plans", transport=server(seen, answers)) as c:
            preview = c.evals.versions.create(DS, "v1", dry_run=True)
            pin = c.evals.versions.pin_of(preview)
            c.evals.versions.create(DS, "v1", **pin, idempotency_key="k-2")
            # A retry after the head moved: the same key and the same pin.
            c.evals.versions.create(DS, "v1", **pin, idempotency_key="k-2")
        _, first, second = posts(seen)
        self.assertEqual(str(first.url), str(second.url))
        self.assertEqual(body_of(first), body_of(second))
        self.assertEqual(first.headers["idempotency-key"], "k-2")
        self.assertEqual(second.headers["idempotency-key"], "k-2")
        self.assertEqual(first.url.params["expected_commit_seq"], "41")

    def test_a_moved_head_is_a_409_with_its_code_and_is_not_retried(self) -> None:
        seen: list[httpx.Request] = []
        refused = {
            "error": {
                "type": "conflict_error",
                "code": "release_head_moved",
                "message": "the graph is at commit 42, not 41",
                "param": "expected_commit_seq",
            }
        }
        with LbbClient(
            "http://h", graph="plans", transport=server(seen, [refused], status=409)
        ) as c:
            with self.assertRaises(LbbError) as raised:
                c.evals.versions.create(
                    DS,
                    "v1",
                    expected_commit_seq="41",
                    expected_graph_epoch="7",
                    expected_profile_rev="3",
                )
        self.assertEqual(raised.exception.code, "release_head_moved")
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(len(posts(seen)), 1)


class AsyncPinTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_async_client_pins_the_create_and_gates_on_the_capability(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h", graph="plans", transport=server(seen, [version("dry_run"), version("queued")])
        ) as c:
            preview = await c.evals.versions.create(DS, "v1", dry_run=True)
            pin = c.evals.versions.pin_of(preview)
            await c.evals.versions.create(DS, "v1", **pin, idempotency_key="k-a")
        _, send = posts(seen)
        self.assertEqual(send.url.params["expected_commit_seq"], "41")
        self.assertEqual(send.url.params["expected_graph_epoch"], "7")
        self.assertEqual(send.url.params["expected_profile_rev"], "3")
        self.assertNotIn("expected_commit_seq", body_of(send))
        self.assertEqual(send.headers["idempotency-key"], "k-a")

    async def test_the_async_client_fails_closed_without_the_capability(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="plans",
            transport=server(seen, [version("queued")], capabilities=["dataset_versions_v1"]),
        ) as c:
            with self.assertRaises(LbbCapabilityError):
                await c.evals.versions.create(
                    DS,
                    "v1",
                    expected_commit_seq="41",
                    expected_graph_epoch="7",
                    expected_profile_rev="3",
                )
        self.assertEqual(posts(seen), [])

    async def test_the_async_client_refuses_a_bad_value_before_any_request(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient("http://h", graph="plans", transport=server(seen, [])) as c:
            with self.assertRaises(ValueError):
                await c.evals.versions.create(
                    DS,
                    "v1",
                    expected_commit_seq="041",
                    expected_graph_epoch="7",
                    expected_profile_rev="3",
                )
        self.assertEqual(seen, [])

    async def test_an_unpinned_async_create_sends_no_query_and_reads_no_capability(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h", graph="plans", transport=server(seen, [version("queued")])
        ) as c:
            await c.evals.versions.create(DS, "v1", idempotency_key="k-old")
        self.assertEqual(len(seen), 1)
        self.assertEqual(sorted(seen[0].url.params.keys()), ["graph"])


if __name__ == "__main__":
    unittest.main()
