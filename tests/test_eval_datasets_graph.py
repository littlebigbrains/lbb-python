"""A boxes dataset that keeps its items in the graph (``storage: graph``) reads
by page and item by item: ``get(limit, cursor)``, ``all_items``, ``item`` with
its history, and the files route's ``dataset`` filter and ``files.datasets``
(sync and async)."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbClient, LbbError, models

ID = "ds_1791967648726a1b2c3d4e5f6"
SHA_A = "a" * 64

DATASET: dict[str, Any] = {
    "id": ID,
    "object": "eval_dataset",
    "created": "2026-11-28T10:00:00.000000Z",
    "name": "plans",
    "kind": "boxes",
    "install": {"properties": {}, "labels": ["door"]},
    "item_count": 3,
    "storage": "graph",
    "commit_seq": 41,
}


def image(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "file": SHA_A,
        "width": 100,
        "height": 80,
        "boxes": [{"label": "door", "box": [1.0, 2.0, 11.0, 12.0], "by": "key:k1"}],
        "values": [],
        "leave_out": [],
    }


SUMMARY: dict[str, Any] = {
    "object": "eval_dataset_summary",
    "id": ID,
    "kind": "boxes",
    "item_count": 6,
    "commit_seq": 41,
    "status": {"todo": 2, "done": 3, "skipped": 1},
    "boxes": 11,
    "labels": [
        {"label": "car", "boxes": 5},
        {"label": "person", "boxes": 4},
        {"label": "axe", "boxes": 2},
    ],
}

ENTRY = {
    "sha256": SHA_A,
    "dataset": ID,
    "name": "plans",
    "item": "a",
    "status": "done",
    "boxes": 1,
    "ignore": 0,
}


def handler(seen: list[tuple[str, str, dict[str, str]]]):
    def handle(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append((request.method, request.url.path, params))
        if request.url.path == "/v1/evals/datasets/get":
            if params.get("cursor") == "1:x":
                return httpx.Response(200, json={**DATASET, "items": [image("c")]})
            return httpx.Response(
                200,
                json={**DATASET, "items": [image("a"), image("b")], "next_cursor": "1:x"},
            )
        if request.url.path == "/v1/evals/datasets/summary":
            if params.get("id") != ID:
                return httpx.Response(
                    404,
                    json={"error": {"type": "not_found", "code": "not_found", "message": "no"}},
                )
            return httpx.Response(200, json=SUMMARY)
        if request.url.path == "/v1/evals/datasets/item":
            return httpx.Response(
                200,
                json={
                    "object": "dataset_item",
                    "dataset": ID,
                    "item": image(params.get("name", "a")),
                    "commit_seq": int(params.get("as_of_commit_seq", "41")),
                },
            )
        if request.url.path == "/v1/evals/datasets/labels":
            body = json.loads(request.content)
            if body["labels"] == ["window"]:
                return httpx.Response(
                    409,
                    json={
                        "error": {
                            "type": "conflict_error",
                            "code": "eval_dataset_label_in_use",
                            "message": 'label "door" is used by 214 boxes on 37 images',
                        }
                    },
                )
            return httpx.Response(
                200,
                json={**DATASET, "install": {"properties": {}, "labels": body["labels"]}},
            )
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"files": [], "datasets": [ENTRY]})
        if request.url.path == "/v1/files/datasets":
            return httpx.Response(200, json={"object": "list", "data": [ENTRY]})
        return httpx.Response(404, json={"error": {"type": "not_found", "code": "not_found", "message": "no"}})

    return handle


class GraphDatasets(unittest.TestCase):
    def test_get_reads_one_page_and_all_items_follows_the_cursor(self) -> None:
        seen: list[tuple[str, str, dict[str, str]]] = []
        client = LbbClient("http://lbb.test", transport=httpx.MockTransport(handler(seen)))
        page = client.evals.datasets.get(ID, limit=2, cursor="0:y")
        self.assertIsInstance(page, models.EvalDataset)
        self.assertEqual(page.next_cursor, "1:x")
        self.assertEqual(seen[0][2]["limit"], "2")
        self.assertEqual(seen[0][2]["cursor"], "0:y")
        seen.clear()
        names = [item.name for item in client.evals.datasets.all_items(ID, limit=2)]
        self.assertEqual(names, ["a", "b", "c"])
        self.assertNotIn("cursor", seen[0][2])
        self.assertEqual(seen[1][2]["cursor"], "1:x")
        self.assertEqual(seen[1][2]["limit"], "2")

    def test_summary_reads_the_counts_without_a_page(self) -> None:
        seen: list[tuple[str, str, dict[str, str]]] = []
        client = LbbClient("http://lbb.test", transport=httpx.MockTransport(handler(seen)))
        summary = client.evals.datasets.summary(ID)
        self.assertIsInstance(summary, models.EvalDatasetSummary)
        self.assertEqual(seen, [("GET", "/v1/evals/datasets/summary", {"id": ID})])
        self.assertEqual(summary.item_count, 6)
        self.assertEqual(summary.commit_seq, 41)
        assert summary.status is not None
        self.assertEqual(
            (summary.status.todo, summary.status.done, summary.status.skipped), (2, 3, 1)
        )
        self.assertEqual(summary.boxes, 11)
        assert summary.labels is not None
        self.assertEqual(
            [(entry.label, entry.boxes) for entry in summary.labels],
            [("car", 5), ("person", 4), ("axe", 2)],
        )
        with self.assertRaises(LbbError) as raised:
            client.evals.datasets.summary("ds_1791967648726a1b2c3d4e5f7")
        self.assertEqual(raised.exception.status_code, 404)

    def test_a_summary_of_a_kind_a_newer_server_adds_still_reads(self) -> None:
        answer = {"object": "eval_dataset_summary", "id": ID, "kind": "tables", "item_count": 2}
        client = LbbClient(
            "http://lbb.test",
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)),
        )
        summary = client.evals.datasets.summary(ID)
        self.assertEqual(summary.kind, "tables")
        self.assertEqual(summary.item_count, 2)
        self.assertIsNone(summary.status)
        self.assertIsNone(summary.boxes)
        self.assertIsNone(summary.labels)

    def test_item_reads_by_name_or_file_and_as_of_a_commit(self) -> None:
        seen: list[tuple[str, str, dict[str, str]]] = []
        client = LbbClient("http://lbb.test", transport=httpx.MockTransport(handler(seen)))
        named = client.evals.datasets.item(ID, name="a")
        self.assertIsInstance(named, models.EvalDatasetItemRead)
        self.assertEqual(named.commit_seq, 41)
        earlier = client.evals.datasets.item(ID, file=SHA_A, as_of_commit_seq=12)
        self.assertEqual(earlier.commit_seq, 12)
        self.assertEqual(seen[1][2]["file"], SHA_A)
        self.assertEqual(seen[1][2]["as_of_commit_seq"], "12")
        self.assertNotIn("name", seen[1][2])
        with self.assertRaises(ValueError):
            client.evals.datasets.item(ID)
        with self.assertRaises(ValueError):
            client.evals.datasets.item(ID, name="a", file=SHA_A)

    def test_the_files_of_a_dataset_and_the_datasets_of_a_file(self) -> None:
        seen: list[tuple[str, str, dict[str, str]]] = []
        client = LbbClient("http://lbb.test", transport=httpx.MockTransport(handler(seen)))
        listed = client.files.list(dataset=ID, limit=10)
        self.assertEqual(listed["datasets"][0]["item"], "a")
        self.assertEqual(seen[0][2]["dataset"], ID)
        self.assertEqual(seen[0][2]["limit"], "10")
        of = client.files.datasets(SHA_A)
        self.assertEqual(of["data"][0]["boxes"], 1)
        self.assertEqual(seen[1][1], "/v1/files/datasets")
        self.assertEqual(seen[1][2]["sha256"], SHA_A)


class SetLabels(unittest.TestCase):
    def test_labels_go_in_one_write_and_a_rename_only_when_given(self) -> None:
        seen: list[tuple[str, str, dict[str, str]]] = []
        client = LbbClient("http://lbb.test", transport=httpx.MockTransport(handler(seen)))
        renamed = client.evals.datasets.set_labels(
            ID, ["portal", "window"], rename={"door": "portal"}
        )
        self.assertIsInstance(renamed, models.EvalDataset)
        assert renamed.install is not None
        self.assertEqual(renamed.install.labels, ["portal", "window"])
        self.assertEqual(seen[0][:2], ("POST", "/v1/evals/datasets/labels"))
        self.assertEqual(seen[0][2]["id"], ID)
        client.evals.datasets.set_labels(ID, ["door"])
        with self.assertRaises(LbbError) as raised:
            client.evals.datasets.set_labels(ID, ["window"])
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.code, "eval_dataset_label_in_use")
        self.assertIn("214 boxes on 37 images", str(raised.exception))

    def test_the_async_client_sets_labels_too(self) -> None:
        async def run() -> list[str]:
            seen: list[tuple[str, str, dict[str, str]]] = []
            async with AsyncLbbClient(
                "http://lbb.test", transport=httpx.MockTransport(handler(seen))
            ) as client:
                dataset = await client.evals.datasets.set_labels(
                    ID, ["a", "b"], rename={"x": "a"}
                )
                assert dataset.install is not None
                return list(dataset.install.labels or [])

        self.assertEqual(asyncio.run(run()), ["a", "b"])


class AsyncGraphDatasets(unittest.TestCase):
    def test_the_async_client_pages_the_same_way(self) -> None:
        async def run() -> list[str]:
            seen: list[tuple[str, str, dict[str, str]]] = []
            client = AsyncLbbClient(
                "http://lbb.test", transport=httpx.MockTransport(handler(seen))
            )
            try:
                page = await client.evals.datasets.get(ID, limit=2)
                self.assertEqual(page.next_cursor, "1:x")
                item = await client.evals.datasets.item(ID, name="a", as_of_commit_seq=7)
                self.assertEqual(item.commit_seq, 7)
                summary = await client.evals.datasets.summary(ID)
                self.assertEqual(summary.boxes, 11)
                return [item.name async for item in client.evals.datasets.all_items(ID)]
            finally:
                await client.aclose()

        self.assertEqual(asyncio.run(run()), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
