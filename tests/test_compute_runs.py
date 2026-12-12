"""``client.compute.runs``: the GPU runs of the environment, one page over many
graphs. The call maps to its route with the filters as query parameters, the
answer is typed, a status, reason or unit that a newer server adds does not fail
the page, and ``all_runs`` follows ``next_cursor`` on the sync and the async
client."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from lbb import AsyncLbbClient, LbbClient, models

ARM_ROW: dict[str, Any] = {
    "task": "detect",
    "id": "run_0123456789abcdef01234567",
    "name": "rf-1",
    "graph_id": "plans",
    "status": "running",
    "model": "detector-a",
    "experiment": "exp_1",
    "dataset": "ds_1",
    "gpu": "gpu-24",
    "region": "EU-RO-1",
    "created": "2026-12-10T10:00:00.000000Z",
    "started": "2026-12-10T10:00:01.000000Z",
    "max_eur": 5.0,
    "reserved_eur": 1.43,
    "progress": {"done": 2, "total": 8, "unit": "images"},
}
TRAIN_ROW: dict[str, Any] = {
    "task": "train",
    "id": "mdl_0123456789abcdef01234567",
    "name": "d4c",
    "graph_id": "drawings",
    "status": "failed",
    "reason": "bad_output",
    "error": "no weights",
    "recipe": "train-a",
    "evaluations": [{"dataset": "ds_eval", "experiment": "exp_eval"}],
    "gpu": "gpu-24",
    "region": "EU-RO-1",
    "created": "2026-12-10T09:00:00.000000Z",
    "max_eur": 3.0,
    "reserved_eur": 3.0,
    "charged_eur": 0.12,
    "progress": {"done": 10, "total": 100, "unit": "steps"},
}


def pages(seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.params.get("cursor") == "drawings/1/mdl_x":
            return httpx.Response(
                200,
                json={"object": "list", "data": [TRAIN_ROW], "has_more": False, "incomplete": []},
            )
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [ARM_ROW],
                "has_more": True,
                "next_cursor": "drawings/1/mdl_x",
                "incomplete": [{"graph_id": "stuck", "reason": "timeout"}],
            },
        )

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_runs_reads_a_page_with_the_filters(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []

    async def run() -> models.ComputeRunList:
        async with AsyncLbbClient("http://h", graph="main", transport=pages(seen)) as client:
            return await client.compute.runs(task="detect", status="live", graph_id="plans", limit=50)

    if asynchronous:
        page = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=pages(seen)) as client:
            page = client.compute.runs(task="detect", status="live", graph_id="plans", limit=50)

    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1/compute/runs"
    assert seen[0].url.params["task"] == "detect"
    assert seen[0].url.params["status"] == "live"
    assert seen[0].url.params["graph_id"] == "plans"
    assert seen[0].url.params["limit"] == "50"
    assert "cursor" not in seen[0].url.params
    assert page.has_more is True
    assert page.next_cursor == "drawings/1/mdl_x"
    assert page.incomplete[0].reason == models.ComputeRunIncompleteReason.timeout
    row = page.data[0]
    assert row.task == "detect"
    assert row.status == models.EvalModelStatus.running
    assert row.progress is not None
    assert row.progress.unit == models.ComputeRunProgressUnit.images
    assert (row.progress.done, row.progress.total) == (2, 8)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_all_runs_follows_the_cursor(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []

    async def run() -> list[models.ComputeRun]:
        async with AsyncLbbClient("http://h", graph="main", transport=pages(seen)) as client:
            return [row async for row in client.compute.all_runs(limit=1)]

    if asynchronous:
        rows = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=pages(seen)) as client:
            rows = list(client.compute.all_runs(limit=1))

    assert [row.id for row in rows] == [ARM_ROW["id"], TRAIN_ROW["id"]]
    assert [request.url.params.get("cursor") for request in seen] == [None, "drawings/1/mdl_x"]
    assert rows[1].error == "no weights"
    assert rows[1].evaluations is not None
    assert rows[1].evaluations[0].experiment == "exp_eval"
    assert rows[1].reason == models.EvalBoxArmReason.bad_output


def test_a_status_a_reason_and_a_unit_of_a_newer_server_do_not_fail_the_page() -> None:
    newer = {
        **ARM_ROW,
        "status": "paused",
        "reason": "gpu_on_fire",
        "progress": {"done": 1, "total": 2, "unit": "tiles"},
    }

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [newer],
                "has_more": False,
                "incomplete": [{"graph_id": "g", "reason": "moved"}],
            },
        )

    with LbbClient("http://h", graph="main", transport=httpx.MockTransport(handler)) as client:
        page = client.compute.runs()
    row = page.data[0]
    assert row.status == "paused"
    assert row.reason == "gpu_on_fire"
    assert row.progress is not None and row.progress.unit == "tiles"
    assert page.incomplete[0].reason == "moved"


def test_a_row_names_the_currency_of_its_money_and_a_newer_currency_does_not_fail_the_page() -> None:
    usd = {
        **ARM_ROW,
        "max_cost": {"amount": 5.0, "currency": "usd"},
        "reserved": {"amount": 1.43, "currency": "usd"},
        "charged_eur": 0.12,
        "charged": {"amount": 0.12, "currency": "usd"},
    }
    newer = {**TRAIN_ROW, "max_cost": {"amount": 3.0, "currency": "gbp"}}

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"object": "list", "data": [usd, newer, ARM_ROW], "has_more": False, "incomplete": []},
        )

    with LbbClient("http://h", graph="main", transport=httpx.MockTransport(handler)) as client:
        page = client.compute.runs()
    row, later, bare = page.data
    # `max_eur` keeps its number; on a USD account it is a dollar amount, and `max_cost` says so.
    assert row.max_eur == 5.0
    assert row.max_cost is not None
    assert (row.max_cost.amount, row.max_cost.currency) == (5.0, models.MoneyCurrency.usd)
    assert row.reserved is not None and row.reserved.amount == 1.43
    assert row.charged is not None and row.charged.currency == models.MoneyCurrency.usd
    # A currency that this SDK does not know stays a plain string.
    assert later.max_cost is not None and later.max_cost.currency == "gbp"
    # A server that does not name the currency leaves the new fields out.
    assert bare.max_cost is None and bare.reserved is None and bare.charged is None
