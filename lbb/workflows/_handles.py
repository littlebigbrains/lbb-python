"""``client.workflows``: instances of a workflow definition, and the blobs of
the workflow engine (the TypeScript ``WorkflowNamespace``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from .. import models
from .._client_base import _claim_options
from ._worker import WorkflowDefinition, _copy

if TYPE_CHECKING:
    from .._async_client import AsyncLbbClient

_BASE = "/v1/workflows"
_BLOB_MAX_BYTES = 8 * 1024 * 1024


class WorkflowHandle:
    """One workflow instance: its status, its inbox and its controls."""

    def __init__(self, client: AsyncLbbClient, id: str) -> None:
        self._client = client
        self.id = id

    async def status(self) -> models.WorkflowInstance:
        """The instance (``GET /v1/workflows/instances/get``)."""
        return await self._client._model_request(
            models.WorkflowInstance, "GET", f"{_BASE}/instances/get", params={"id": self.id}
        )

    async def send(
        self,
        message: Any,
        *,
        id: str,
        origin: models.WorkflowMessageOrigin | Mapping[str, Any] | None = None,
    ) -> models.WorkflowTurn:
        """Append ``message`` to the inbox (``POST /v1/workflows/instances/message``).

        Reuse ``id`` when you send the same message again, also after a
        restart: a repeated id answers the turn it admitted. ``origin`` says
        where the message came from; it is stored with the turn and shown in
        the inbox.
        """
        body = models.WorkflowMessageRequest(
            workflow_id=self.id,
            id=id,
            message=_copy(message, "message"),
            origin=models.WorkflowMessageOrigin.model_validate(origin) if origin else None,
        )
        return await self._client._model_request(
            models.WorkflowTurn,
            "POST",
            f"{_BASE}/instances/message",
            body=body,
            options={"retry": True},
        )

    async def signal(self, name: str, value: Any, *, turn: int, id: str) -> models.WorkflowTurn:
        """Deliver a signal to turn ``turn``, also while it waits
        (``POST /v1/workflows/turns/signal``). The same ``id`` again is
        delivered once."""
        body = models.WorkflowTurnSignalRequest(
            workflow_id=self.id, turn=turn, id=id, name=name, value=_copy(value, f'signal "{name}"')
        )
        return await self._client._model_request(
            models.WorkflowTurn, "POST", f"{_BASE}/turns/signal", body=body, options={"retry": True}
        )

    async def inbox(
        self, *, after: int | None = None, limit: int | None = None, payloads: bool = False
    ) -> models.WorkflowInboxResponse:
        """The messages that wait in the inbox, oldest first
        (``GET /v1/workflows/instances/inbox``); payloads only with
        ``payloads=True``."""
        return await self._client._model_request(
            models.WorkflowInboxResponse,
            "GET",
            f"{_BASE}/instances/inbox",
            params={
                "id": self.id,
                "after": after,
                "limit": limit,
                "payloads": "true" if payloads else None,
            },
        )

    async def history(
        self, *, after: int | None = None, limit: int | None = None
    ) -> models.WorkflowTurnHistoryResponse:
        """The finished turns (``GET /v1/workflows/instances/history``)."""
        return await self._client._model_request(
            models.WorkflowTurnHistoryResponse,
            "GET",
            f"{_BASE}/instances/history",
            params={"id": self.id, "after": after, "limit": limit},
        )

    async def _control(
        self, action: str, turn: int | None = None
    ) -> models.WorkflowInstance:
        # The turn number keeps a repeated command off the next turn.
        body = models.WorkflowInstanceControlRequest(
            workflow_id=self.id, action=models.WorkflowInstanceAction(action), turn=turn
        )
        return await self._client._model_request(
            models.WorkflowInstance,
            "POST",
            f"{_BASE}/instances/control",
            body=body,
            options={"retry": False},
        )

    async def pause(self) -> models.WorkflowInstance:
        """Stop claiming turns of this instance."""
        return await self._control("pause")

    async def resume(self) -> models.WorkflowInstance:
        """Claim turns again; a turn that waits after a failure runs now."""
        return await self._control("resume")

    async def retry(self, turn: int) -> models.WorkflowInstance:
        """Run the failed turn ``turn`` again."""
        return await self._control("retry", turn)

    async def skip(self, turn: int) -> models.WorkflowInstance:
        """Leave the failed turn ``turn`` in the history and go on."""
        return await self._control("skip", turn)

    async def cancel_turn(self, turn: int) -> models.WorkflowInstance:
        """Cancel the unfinished turn ``turn``."""
        return await self._control("cancel_turn", turn)

    async def wake(self) -> models.WorkflowInstance:
        """End a wait of the current turn that counts no attempt
        (``retry_at_ms``): a run now."""
        return await self._control("wake")


class WorkflowBlobsNamespace:
    """``client.workflows.blobs``: blobs of the workflow engine, large step
    outputs and shared reads, keyed by their SHA-256."""

    def __init__(self, client: AsyncLbbClient) -> None:
        self._client = client

    async def put(self, data: bytes | str, *, workflow_id: str) -> models.WorkflowBlob:
        """Store ``data`` (at most 8 MiB) as a blob of the identity
        ``workflow_id``'s workflow (``POST /v1/workflows/blobs``), and answer
        its key, ``<workflow>/<sha256>``.

        Name the key in a step's output, the state or a message: a blob stays
        while a live identity names it, and at least a day after its last
        write. The same bytes again answer the same key, so a failed call is
        retried.
        """
        content = data.encode() if isinstance(data, str) else bytes(data)
        if len(content) > _BLOB_MAX_BYTES:
            raise ValueError("a blob holds at most 8 MiB")
        return await self._client._model_request(
            models.WorkflowBlob,
            "POST",
            f"{_BASE}/blobs",
            params={"workflow_id": workflow_id},
            content=content,
            content_type="application/octet-stream",
            options={"retry": True},
        )

    async def get(self, key: str) -> bytes:
        """The bytes of blob ``key`` (``GET /v1/workflows/blobs``)."""
        return await self._client._bytes_request("GET", f"{_BASE}/blobs", params={"key": key})

    async def get_text(self, key: str) -> str:
        """The text of blob ``key``, decoded as UTF-8."""
        return (await self.get(key)).decode()

    async def put_json(self, value: Any, *, workflow_id: str) -> models.WorkflowBlob:
        """Store a JSON value as a blob: :meth:`put` of its text."""
        return await self.put(
            json.dumps(_copy(value), separators=(",", ":"), ensure_ascii=False),
            workflow_id=workflow_id,
        )

    async def get_json(self, key: str) -> Any:
        """The JSON value of blob ``key``."""
        return json.loads(await self.get_text(key))


class WorkflowNamespace:
    """``client.workflows`` of an :class:`~lbb.AsyncLbbClient`: start an
    instance of a workflow definition, address one by its id, the workflows
    of the graph by name, the blobs of the workflow engine, and the tests of
    a workflow."""

    def __init__(self, client: AsyncLbbClient) -> None:
        # The client module imports this one when it needs it; this import
        # runs once both are loaded.
        from .._async_client import _AsyncNamedWorkflowsNamespace, _AsyncWorkflowTestsNamespace

        self._client = client
        #: The workflows of the graph by name: list, read, change, run,
        #: pause, delete, and their queue, runs and documents.
        self.named = _AsyncNamedWorkflowsNamespace(client)
        #: Blobs: large step outputs and shared reads, keyed by their SHA-256.
        self.blobs = WorkflowBlobsNamespace(client)
        #: Tests: a workflow runs on chosen inputs and writes nothing; a
        #: person answers each value, and the answers export as a dataset.
        self.tests = _AsyncWorkflowTestsNamespace(client)

    def handle(self, id: str) -> WorkflowHandle:
        """The instance ``id``."""
        return WorkflowHandle(self._client, id)

    async def status(
        self, *, expected_graph_epoch: str | None = None
    ) -> models.WorkflowStatusResponse:
        """The workflow engine's state on this graph: enabled and its
        durability, the generation of the scheduling index
        (``local_sequence``), the unarchived count, and ``active_runs``."""
        params: dict[str, Any] = {"graph": self._client._graph or ""}
        if expected_graph_epoch is not None:
            params["expected_graph_epoch"] = expected_graph_epoch
        return cast(
            models.WorkflowStatusResponse,
            await self._client._model_request(
                models.WorkflowStatusResponse,
                "GET",
                "/v1/workflows/status",
                params=params,
            ),
        )

    async def claim_environment_turn(
        self, request: models.WorkflowTurnClaimRequest
    ) -> models.WorkflowEnvironmentClaimResponse:
        """Claim one turn from any graph of the environment that has work,
        through the environment's ready index
        (``POST /v1/workflows/environment/turns/claim``). ``request`` is the
        claim of the per-graph worker. The answer's ``claim`` is ``None`` when
        no graph had a claimable turn within ``wait_ms``, else the graph
        (``graph_id``, ``branch_id``, ``graph_epoch``) and the ``task``; its turn
        calls go to that graph's own routes, with ``expected_graph_epoch`` set to
        ``graph_epoch``.

        ``wait_ms`` may be up to 60000; a server older than the 60-second claim
        accepts 10000 and refuses more with 400. The request's own deadline is
        ``wait_ms`` plus 15 seconds (an immediate claim keeps the client's), so
        the client's default timeout does not end an idle claim: a claim the
        client abandons is held by the server until it sees the disconnect, and
        can take a turn that nobody receives.

        The credential must be the environment's (the environment key or a
        console session): a credential of one graph, a worker pool credential
        and an application token get 403. A 404 means this server or this
        environment does not offer the route: use the per-graph claim, which
        stays; it never means there is no work. Not retried: a lost answer must
        not claim a second turn. Hosted workers still take LBB's own work
        through the work board."""
        return cast(
            models.WorkflowEnvironmentClaimResponse,
            await self._client._model_request(
                models.WorkflowEnvironmentClaimResponse,
                "POST",
                "/v1/workflows/environment/turns/claim",
                body=request,
                options=_claim_options(request.wait_ms or 0),
            ),
        )

    async def environment_summary(self) -> models.WorkflowEnvironmentSummaryResponse:
        """What the environment's graphs have waiting, in counts, from the
        ready index and no graph read (``GET /v1/workflows/environment/summary``):
        ``state`` is ``off``, ``building`` or ``ready``."""
        return cast(
            models.WorkflowEnvironmentSummaryResponse,
            await self._client._model_request(
                models.WorkflowEnvironmentSummaryResponse,
                "GET",
                "/v1/workflows/environment/summary",
            ),
        )

    async def environment_triggered(
        self,
        *,
        cursor: str | None = None,
        limit: int | None = None,
        include: Sequence[str] | None = None,
        observed_writes: bool = False,
    ) -> models.WorkflowEnvironmentList:
        """Every workflow of the environment's graphs, one page over many
        graphs (``GET /v1/workflows/environment/triggered``). ``data`` holds
        the workflows with a trigger. ``include`` adds the kinds
        ``"message_workflows"`` and ``"activity_graph_runs"`` of the same
        graphs, each as the graph's own list route shows it; ``limit`` counts
        the rows of every kind together, and a server that does not know
        ``include`` leaves both arrays out (they are ``None``). Pass
        ``next_cursor`` as ``cursor`` while ``has_more``; a page can be empty
        and still have more. A graph of the page that could not be read is in
        ``unread``. ``observed_writes`` adds the classes your worker's
        workflows were seen to write, as on ``named.list``."""
        return cast(
            models.WorkflowEnvironmentList,
            await self._client._model_request(
                models.WorkflowEnvironmentList,
                "GET",
                "/v1/workflows/environment/triggered",
                params={
                    "cursor": cursor,
                    "limit": limit,
                    "include": ",".join(include) if include else None,
                    "observed_writes": observed_writes or None,
                },
            ),
        )

    async def start(
        self,
        definition: WorkflowDefinition[Any, Any],
        id: str,
        *,
        lease_ms: int = 60_000,
        max_attempts: int = 3,
        on_exhausted: models.WorkflowOnExhausted | Literal["block", "skip"] | None = None,
    ) -> WorkflowHandle:
        """Create the instance ``id`` of ``definition`` with its initial state
        (``POST /v1/workflows/instances``), and return its handle. The same
        request again answers the instance it created.

        ``on_exhausted`` says what a turn that failed for good does: ``block``
        (the default) holds the inbox until a person retries or skips it;
        ``skip`` keeps the failed turn in the history and goes on.
        """
        body = models.WorkflowInstanceCreateRequest(
            id=id,
            workflow_type=definition.name,
            version=definition.version,
            state=definition.initial_state,
            lease_ms=lease_ms,
            max_attempts=max_attempts,
            on_exhausted=models.WorkflowOnExhausted(on_exhausted) if on_exhausted else None,
        )
        await self._client._request(
            "POST", f"{_BASE}/instances", body=body, options={"retry": True}
        )
        return self.handle(id)


__all__ = ["WorkflowBlobsNamespace", "WorkflowHandle", "WorkflowNamespace"]
