"""Wire-level tests: no write without explicit approval of the exact reviewed window."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from lbb import AsyncLbbClient, LbbCapabilityError, LbbClient, LbbError

CAP = "examples_import_guard_v1"
SOURCE = "a" * 64
GUARD = {
    "mode": "confirm",
    "source_digest": SOURCE,
    "expected_preview_digest": "b" * 64,
    "revisions": [None, "rev_2"],
}


class Server:
    def __init__(self) -> None:
        self.posts: list[dict[str, Any]] = []
        self.keys: list[str] = []
        self.capabilities = [CAP]
        self.reads = 0
        self.override: dict[str, Any] = {}
        self.conflict = False
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.params["graph"] == "sandbox"
        assert request.headers["authorization"] == "Bearer caller"
        if request.method == "GET":
            assert request.url.path == "/version"
            self.reads += 1
            return httpx.Response(200, json={"capabilities": self.capabilities})
        assert (request.method, request.url.path) == ("POST", "/v1/evals/examples/import")
        body = json.loads(request.content)
        self.posts.append(body)
        self.keys.append(request.headers["idempotency-key"])
        dry, src = body["dry_run"], body["source"]
        if self.conflict and not dry:
            return httpx.Response(
                409, json={"error": {"code": "import_preview_changed", "message": "changed"}}
            )
        paged = src["kind"] != "files" and not src.get("offset")
        return httpx.Response(
            200,
            json={
                "object": "example_import",
                "dataset": body["dataset"],
                "id": "imp_1",
                "dry_run": dry,
                "state": "dry_run" if dry else "done",
                "source": {"files": [], "file": None, "dataset": None, **src},
                "mapping": {"as": "gold"},
                "counts": {
                    "total": 52 if src["kind"] != "files" else 2,
                    "read": 2,
                    "created": 1,
                    "updated": 1,
                    "unchanged": 0,
                    "dropped_annotations": 0,
                    "skipped": 48 if paged else 0,
                    "files_stored": 0,
                },
                **({"guard": GUARD} if dry else {}),
                **({"next_offset": 50} if paged else {}),
                **self.override,
            },
        )

    def client(self) -> LbbClient:
        return LbbClient("http://test", graph="sandbox", api_key="caller", transport=self.transport)


def test_approval_and_continuation_use_snapshots_not_mutable_request_or_display() -> None:
    server = Server()
    src = {"kind": "coco", "files": ["image-a", "image-b"], "file": "coco"}
    mapping = {"key": {"from": "name"}, "labels": {"source": "target"}}
    with server.client() as client:
        plan = client.evals.examples.preview_ordinary_import("ds", src, mapping=mapping, via="mcp")
        first = server.posts[0]
        assert first == {
            "dataset": "ds",
            "source": {**src, "limit": 50},
            "mapping": mapping,
            "via": "mcp",
            "dry_run": True,
            "guard": {"mode": "preview"},
        }
        assert plan.preview.counts.updated == 1
        src["files"] = []
        mapping["key"]["from"] = "changed"
        plan.preview.guard.revisions.reverse()
        plan.preview.guard.source_digest = "f" * 64
        plan.preview.guard.expected_preview_digest = "0" * 64
        plan.preview.next_offset = 7
        plan.preview.mapping.labels.clear()
        assert len(server.posts) == 1
        assert plan.confirm().state == "done"
        assert plan.confirm().state == "done"  # unchanged replay, not another preview
        assert server.posts[1] == server.posts[2] == {**first, "dry_run": False, "guard": GUARD}
        second_guard = {**GUARD, "revisions": ["rev_3", None], "expected_preview_digest": "c" * 64}
        server.override = {"guard": second_guard}
        following = plan.preview_next()
        assert following is not None
        assert server.posts[3] == {
            **first,
            "source": {**first["source"], "offset": 50},
            "guard": {"mode": "preview", "expected_source_digest": SOURCE},
        }
        assert following.preview_next() is None
        assert len(server.posts) == 4
        server.override = {}
        following.confirm()
        assert server.posts[-1] == {**server.posts[3], "dry_run": False, "guard": second_guard}
        assert server.keys == [plan.idempotency_key] * 5 and plan.idempotency_key
        assert server.reads == 1


def test_files_have_no_pagination_and_conflict_is_never_reapproved() -> None:
    server = Server()
    files = ["a", "b"]
    with server.client() as client:
        plan = client.evals.examples.preview_ordinary_import(
            "ds", {"kind": "files", "files": files}, idempotency_key="explicit"
        )
        files.reverse()
        assert plan.preview_next() is None
        server.conflict = True
        with pytest.raises(LbbError) as err:
            plan.confirm()
        assert err.value.code == "import_preview_changed"
    assert server.keys == ["explicit"] * 2
    assert [b["dry_run"] for b in server.posts] == [True, False]
    assert all(b["source"] == {"kind": "files", "files": ["a", "b"]} for b in server.posts)


def test_older_server_never_receives_an_import() -> None:
    server = Server()
    server.capabilities = ["examples_import_v1"]
    with server.client() as client, pytest.raises(LbbCapabilityError):
        client.evals.examples.preview_ordinary_import("ds", {"kind": "jsonl", "file": "f"})
    assert server.reads == 1 and not server.posts


@pytest.mark.parametrize(
    ("source", "opts", "message"),
    [
        ({"kind": "files", "files": ["x"] * 51}, {}, "split larger lists"),
        ({"kind": "files", "files": ["x"], "limit": 1}, {}, "no offset or limit"),
        ({"kind": "files", "files": ["x"], "offset": 0}, {}, "no offset or limit"),
        ({"kind": "archive", "limit": 51}, {}, "1–50"),
        ({"kind": "archive", "limit": 0}, {}, "1–50"),
        ({"kind": "dataset", "offset": -1}, {}, "offset"),
        ({"kind": "dataset", "offset": 50}, {"idempotency_key": "k"}, "expected_source_digest"),
        ({"kind": "jsonl"}, {"expected_source_digest": "A" * 64}, "lowercase hex"),
        ({"kind": "jsonl"}, {"idempotency_key": " "}, "blank"),
        ({"kind": "unknown"}, {}, "ordinary imports"),
        ({"kind": "synthetic_routes"}, {}, "ordinary imports"),
    ],
)
def test_invalid_inputs_never_send(
    source: dict[str, Any], opts: dict[str, Any], message: str
) -> None:
    server = Server()
    with server.client() as client, pytest.raises(ValueError, match=message):
        client.evals.examples.preview_ordinary_import("ds", source, **opts)
    assert server.reads == 0 and not server.posts


@pytest.mark.parametrize(
    "override",
    [
        {"guard": None},
        {"guard": {"mode": "preview"}},
        {"guard": {**GUARD, "source_digest": ""}},
        {"guard": {**GUARD, "expected_preview_digest": "a" * 64 + "\n"}},
        {"guard": {**GUARD, "revisions": [None]}},
        {"guard": {**GUARD, "revisions": [1, None]}},
        {"guard": {**GUARD, "revisions": [None] * 51}},
        {"dataset": "elsewhere"},
        {"source": {"kind": "files", "files": ["b", "a"]}},
        {"dry_run": False},
        {"next_offset": 0},
    ],
)
def test_invalid_preview_never_yields_confirmation(override: dict[str, Any]) -> None:
    server = Server()
    server.override = override
    with server.client() as client, pytest.raises(ValueError):
        client.evals.examples.preview_ordinary_import("ds", {"kind": "files", "files": ["a", "b"]})
    assert [b["dry_run"] for b in server.posts] == [True]


def test_refuse_a_preview_larger_than_the_requested_window() -> None:
    server = Server()  # answers two mapped rows
    with server.client() as client, pytest.raises(ValueError, match="guard"):
        client.evals.examples.preview_ordinary_import(
            "ds", {"kind": "jsonl", "file": "f", "limit": 1}
        )
    assert [b["dry_run"] for b in server.posts] == [True]


def test_async_manual_resume_requires_continuity_and_explicit_approval() -> None:
    server = Server()

    async def run() -> None:
        async with AsyncLbbClient(
            "http://test", graph="sandbox", api_key="caller", transport=server.transport
        ) as client:
            src = {"kind": "dataset", "dataset": "source", "offset": 50, "limit": 2}
            review = client.evals.examples.preview_ordinary_import
            with pytest.raises(ValueError, match="guard"):
                await review("ds", src, idempotency_key="original", expected_source_digest="d" * 64)
            pending = review("ds", src, idempotency_key="original", expected_source_digest=SOURCE)
            src["offset"] = 0  # changed before awaiting; preserve the original window
            plan = await pending
            assert server.posts[-1]["source"]["offset"] == 50
            assert server.posts[-1]["guard"] == {
                "mode": "preview",
                "expected_source_digest": SOURCE,
            }
            src["limit"] = 1
            assert await plan.preview_next() is None
            assert (await plan.confirm()).state == "done"
            assert server.posts[-1] == {**server.posts[-2], "dry_run": False, "guard": GUARD}
            assert server.keys == ["original"] * 3

    asyncio.run(run())
