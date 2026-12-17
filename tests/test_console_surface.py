"""Workflow status and retry safety of the model-work SDK wrappers."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from lbb import AsyncLbbClient, LbbClient, LbbError, models

STATUS = {
    "active_runs": 2,
    "archive_error": False,
    "archive_lag_ms": 0,
    "archived_sequence": 7,
    "durability": "object_storage",
    "enabled": True,
    "local_sequence": 7,
    "pending_archive_bytes": 0,
    "unarchived_events": 0,
}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("epoch", [None, "18446744073709551615"])
def test_workflow_status_returns_a_model_and_preserves_the_epoch(
    asynchronous: bool, epoch: str | None
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=STATUS)

    transport = httpx.MockTransport(handler)

    async def run() -> models.WorkflowStatusResponse:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            return await client.workflows.status(expected_graph_epoch=epoch)

    if asynchronous:
        result = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=transport) as client:
            result = client.workflows.status(expected_graph_epoch=epoch)

    assert isinstance(result, models.WorkflowStatusResponse)
    assert result.active_runs == 2
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1/workflows/status"
    assert seen[0].url.params["graph"] == "main"
    assert seen[0].url.params.get("expected_graph_epoch") == epoch


CLAIM_REQUEST = {
    "worker": "w1",
    "workflows": [{"workflow_type": "counter", "version": "v1"}],
    "wait_ms": 0,
}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_environment_claim_posts_once_and_returns_the_graph_with_the_claim(
    asynchronous: bool,
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"claim": None})

    transport = httpx.MockTransport(handler)
    body = models.WorkflowTurnClaimRequest(
        worker="w1",
        workflows=[models.WorkflowWorkerType(workflow_type="counter", version="v1")],
        wait_ms=0,
    )

    async def run() -> models.WorkflowEnvironmentClaimResponse:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            return await client.workflows.claim_environment_turn(body)

    if asynchronous:
        result = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=transport) as client:
            result = client.workflows.claim_environment_turn(body)

    assert isinstance(result, models.WorkflowEnvironmentClaimResponse)
    assert result.claim is None
    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/v1/workflows/environment/turns/claim"
    assert json.loads(seen[0].content)["workflows"] == CLAIM_REQUEST["workflows"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_environment_claim_is_not_retried(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(503, json={"error": {"message": "busy"}})

    transport = httpx.MockTransport(handler)
    body = models.WorkflowTurnClaimRequest.model_validate(CLAIM_REQUEST)

    async def run() -> None:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            await client.workflows.claim_environment_turn(body)

    with pytest.raises(LbbError):
        if asynchronous:
            asyncio.run(run())
        else:
            with LbbClient("http://h", graph="main", transport=transport) as client:
                client.workflows.claim_environment_turn(body)
    assert len(seen) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_environment_claim_carries_a_deadline_that_outlasts_a_shorter_client_timeout(
    asynchronous: bool,
) -> None:
    seen: list[tuple[int, float | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((json.loads(request.content)["wait_ms"], request.extensions["timeout"]["read"]))
        return httpx.Response(200, json={"claim": None})

    transport = httpx.MockTransport(handler)

    def claim_of(wait_ms: int) -> models.WorkflowTurnClaimRequest:
        return models.WorkflowTurnClaimRequest(
            worker="w1",
            workflows=[models.WorkflowWorkerType(workflow_type="counter", version="v1")],
            wait_ms=wait_ms,
        )

    async def run() -> None:
        async with AsyncLbbClient(
            "http://h", graph="main", timeout=0.005, transport=transport
        ) as client:
            for wait_ms in (60_000, 250, 0):
                await client.workflows.claim_environment_turn(claim_of(wait_ms))

    if asynchronous:
        asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", timeout=0.005, transport=transport) as client:
            for wait_ms in (60_000, 250, 0):
                client.workflows.claim_environment_turn(claim_of(wait_ms))
    # A claim's deadline is its wait and 15 seconds; an immediate claim keeps the client's.
    assert seen == [(60_000, 75.0), (250, 15.25), (0, 0.005)]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_environment_summary_reads_the_environment_route(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"state": "off", "attention": []})

    transport = httpx.MockTransport(handler)

    async def run() -> models.WorkflowEnvironmentSummaryResponse:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            return await client.workflows.environment_summary()

    if asynchronous:
        result = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=transport) as client:
            result = client.workflows.environment_summary()

    assert isinstance(result, models.WorkflowEnvironmentSummaryResponse)
    assert result.state == models.WorkflowEnvironmentSummaryState.off
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1/workflows/environment/summary"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_environment_triggered_reads_a_page_of_the_environment(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [],
                "has_more": False,
                "unread": [{"graph_id": "main", "reason": "timeout"}],
            },
        )

    transport = httpx.MockTransport(handler)

    async def run() -> models.WorkflowEnvironmentList:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            return await client.workflows.environment_triggered(cursor="alpha", limit=50)

    if asynchronous:
        result = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=transport) as client:
            result = client.workflows.environment_triggered(cursor="alpha", limit=50)

    assert result.unread[0].reason == models.WorkflowEnvironmentUnreadReason.timeout
    assert seen[0].url.path == "/v1/workflows/environment/triggered"
    assert seen[0].url.params["cursor"] == "alpha"
    assert seen[0].url.params["limit"] == "50"
    assert "observed_writes" not in seen[0].url.params


@pytest.mark.parametrize("asynchronous", [False, True])
def test_environment_triggered_asks_for_the_kinds_and_reads_them(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []
    instance = {
        "id": "sync-1",
        "workflow_type": "acme.sync",
        "version": "v1",
        "state": {},
        "status": "idle",
        "created_at_ms": 1,
        "updated_at_ms": 2,
        "sequence": 3,
        "completed_turns": 0,
        "pending_messages": 0,
        "history_through": 0,
        "current_turn": None,
    }
    row = {
        "graph_id": "main",
        "name": "crawl",
        "starter": "workflow",
        "workflow": {"workflow_type": "acme.crawl", "version": "v1"},
        "runs_in": "worker",
        "triggers": [],
        "paused": False,
        "status": {"state": "ready"},
        "last_run": {
            "id": "1796348640000-starter.crawl-1",
            "outcome": "done",
            "started_at_ms": 1,
            "ended_at_ms": 2,
            "cost_micro_usd": 4200,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body: dict[str, object] = {
            "object": "list",
            "data": [row],
            "has_more": False,
            "unread": [],
        }
        if "include" in request.url.params:
            body["message_workflows"] = [{"graph_id": "main", "instance": instance}]
            body["activity_graph_runs"] = []
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    kinds = ["message_workflows", "activity_graph_runs"]

    async def run() -> tuple[models.WorkflowEnvironmentList, models.WorkflowEnvironmentList]:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            asked = await client.workflows.environment_triggered(include=kinds)
            plain = await client.workflows.environment_triggered()
            return asked, plain

    if asynchronous:
        asked, plain = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=transport) as client:
            asked = client.workflows.environment_triggered(include=kinds)
            plain = client.workflows.environment_triggered()

    assert seen[0].url.params["include"] == "message_workflows,activity_graph_runs"
    assert "include" not in seen[1].url.params
    last_run = asked.data[0].last_run
    assert last_run is not None
    assert last_run.cost_micro_usd == 4200
    assert asked.message_workflows is not None
    assert asked.message_workflows[0].graph_id == "main"
    assert asked.message_workflows[0].instance.id == "sync-1"
    assert asked.activity_graph_runs == []
    # A server that does not know `include` leaves both arrays out.
    assert plain.message_workflows is None
    assert plain.activity_graph_runs is None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_workflow_lists_ask_for_observed_writes(asynchronous: bool) -> None:
    seen: list[httpx.Request] = []
    observed = {
        "classes": [{"class": "https://example.com/Publication", "last_seen_ms": 2, "commits": 1}],
        "window": {"since_ms": 1, "through_commit_seq": 4},
        "complete": True,
    }
    row = {
        "graph_id": "main",
        "name": "crawl",
        "starter": "workflow",
        "workflow": {"workflow_type": "acme.crawl", "version": "v1"},
        "runs_in": "worker",
        "triggers": [],
        "paused": False,
        "status": {"state": "ready"},
        "observed_writes": observed,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        data = [row] if request.url.path.endswith("/environment/triggered") else []
        return httpx.Response(
            200, json={"object": "list", "data": data, "has_more": False, "unread": []}
        )

    transport = httpx.MockTransport(handler)

    async def run() -> models.WorkflowEnvironmentList:
        async with AsyncLbbClient("http://h", graph="main", transport=transport) as client:
            page = await client.workflows.environment_triggered(observed_writes=True)
            await client.workflows.named.list(observed_writes=True)
            return page

    if asynchronous:
        page = asyncio.run(run())
    else:
        with LbbClient("http://h", graph="main", transport=transport) as client:
            page = client.workflows.environment_triggered(observed_writes=True)
            client.workflows.named.list(observed_writes=True)

    seen_writes = page.data[0].observed_writes
    assert seen_writes is not None
    assert seen_writes.classes[0].commits == 1
    assert [request.url.params["observed_writes"] for request in seen] == ["true", "true"]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("route", ["fit-text", "calibration"])
@pytest.mark.parametrize("failure", ["lost-response", "server-error", "rate-limited"])
def test_model_work_retries_only_rate_limit_responses(
    asynchronous: bool, route: str, failure: str
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if failure == "lost-response":
            raise httpx.ReadError("response connection lost", request=request)
        status = 429 if failure == "rate-limited" and len(seen) == 1 else 503
        return httpx.Response(status, json={"error": {"message": "busy"}})

    transport = httpx.MockTransport(handler)
    error = httpx.ReadError if failure == "lost-response" else LbbError

    async def run() -> None:
        async with AsyncLbbClient(
            "http://h", graph="main", transport=transport, max_retries=2, retry_delay=0
        ) as client:
            with pytest.raises(error):
                if route == "fit-text":
                    await client.ontology.fit_text({"text": "one text"})
                else:
                    await client.models.calibration.start(job="route")

    if asynchronous:
        asyncio.run(run())
    else:
        with LbbClient(
            "http://h", graph="main", transport=transport, max_retries=2, retry_delay=0
        ) as client:
            with pytest.raises(error):
                if route == "fit-text":
                    client.ontology.fit_text({"text": "one text"})
                else:
                    client.models.calibration.start(job="route")

    assert len(seen) == (2 if failure == "rate-limited" else 1)
    expected_path = "/v1/ontology/fit-text" if route == "fit-text" else "/v1/models/calibration"
    assert all(request.method == "POST" and request.url.path == expected_path for request in seen)
