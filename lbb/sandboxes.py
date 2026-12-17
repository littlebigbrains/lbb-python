"""Sandboxes (``/v1/sandboxes*``): isolated code runs.

A sandbox is a VM-like workspace with a disk. It has network (HTTPS to public
hosts, through a proxy) when ``network`` says so, or when it says nothing and the
server gives network by default; the sandbox, its template or the environment can
turn it off. LBB keeps the records of what ran, on which inputs, with which result.

One resource on three levels in this SDK, with the same records on each:

* **L1** ``sandboxes.run(code=..., input=...)``: one call; the sandbox is
  destroyed after the run.
* **L2** ``sandboxes.run(template="name", input=...)``: a saved template names
  the code and the limits.
* **L3** ``sandboxes.scoped(spec)`` and ``sandboxes.create(...)``: the
  resource API, with files, commands, stop and resume.

Level 4 (``ctx.sandboxes`` in a workflow handler) is not in this SDK yet.

A GPU sandbox is the same resource with a GPU: ``sandboxes.gpu(gpu=..., max_eur=...,
network_mode="supplier_open")`` names a price cap, accepts the open network of the
GPU supplier and waits until the sandbox runs. ``sandboxes.gpu_options()`` lists
the GPU types, their prices and their stock.

Every call that runs code carries an ``Idempotency-Key``, which the SDK makes
when you give none, so a retry after a ``5xx`` or a lost connection answers the
same record and never runs the code twice.

``LbbClient.sandboxes`` has plain methods and ``with``; ``AsyncLbbClient.sandboxes``
has the same names with ``await`` and ``async with``.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, NoReturn

from ._client_base import LbbError, RequestOptions, _BaseLbbClient

#: The most ``wait_ms`` holds the answer of a create, and the SDK's default.
SANDBOX_WAIT_MS_MAX: Final = 30_000
#: The most a lost run goes again: the design says twice for the class ``fresh``.
LOST_RETRIES_MAX: Final = 2
#: The base template of a GPU sandbox: CUDA, Python, PyTorch and the LBB SDK.
SANDBOX_GPU_TEMPLATE: Final = "lbb/python-gpu"
#: How long ``gpu`` and ``wait_running`` wait for a start by default: 20 minutes. The
#: server ends a GPU start that takes 15 minutes, so a start that fails answers
#: ``failed`` before this wait ends.
SANDBOX_GPU_START_WAIT_MS: Final = 20 * 60_000
#: The statuses from which a sandbox never reaches ``running`` on its own.
_START_ENDED: Final = frozenset({"failed", "lost", "stopping", "stopped", "destroying", "destroyed"})


#: Where a person tops up the prepaid balance that pays for sandboxes: the Sandboxes page of the console.
CONSOLE_TOP_UP_URL: Final = "https://cloud.littlebigbrain.com/#/sandboxes"


def _amount(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class SandboxBalanceError(LbbError):
    """``402 balance_insufficient``: the prepaid balance does not cover the first
    hour of a sandbox.

    A start (``create``, ``run``, ``scoped``) and a ``resume`` hold one hour of
    the sandbox's size before anything starts, so nothing was made and nothing
    was held. Sandboxes and GPUs are paid from the prepaid balance, separate
    from the plan.

    It is an :class:`LbbError` with its ``status_code`` (402), ``code``
    (``"balance_insufficient"``) and ``details``. It adds the figures in the
    currency of the account (``currency``: ``"eur"`` with VAT, ``"usd"`` before
    tax): ``balance`` (what can be spent), ``required`` (what the first hour
    holds back), ``shortfall`` and ``top_up_url`` in the console. Top up, then
    send the same call again.

    A GPU sandbox holds its whole cap (``max_eur``) first, so a GPU start that the
    balance cannot cover raises the same error with ``scope`` ``"cap"``:
    ``required`` is the cap.
    """

    def __init__(self, source: LbbError, scope: str = "first_hour") -> None:
        super().__init__(source.status_code, source.body, source.error)
        #: What ``required`` is: the ``"first_hour"`` of a sandbox, or the ``"cap"`` of a GPU sandbox.
        self.scope: str = scope
        details = source.details if isinstance(source.details, Mapping) else {}
        #: What the balance can spend now.
        self.balance: float | None = _amount(details.get("balance_eur"))
        #: What the first hour of the sandbox holds back.
        self.required: float | None = _amount(details.get("max_eur"))
        #: How far the balance is short of ``required``.
        self.shortfall: float | None = _amount(details.get("short_eur"))
        #: The currency of the three amounts, and of the account's balance.
        self.currency: str = "usd" if details.get("currency") == "usd" else "eur"
        #: The console page where the balance is topped up.
        self.top_up_url: str = CONSOLE_TOP_UP_URL
        symbol = "$" if self.currency == "usd" else "\u20ac"
        what = "the cap of this GPU sandbox" if scope == "cap" else "the first hour of this sandbox"
        if self.shortfall is not None:
            figures = f" is short by {symbol}{self.shortfall:.2f} for {what}"
            if self.balance is not None and self.required is not None:
                figures += (
                    f" (balance {symbol}{self.balance:.2f}, needed {symbol}{self.required:.2f})"
                )
        else:
            figures = f" does not cover {what}"
        self.args = (
            f"Your prepaid balance{figures}. Top up at {self.top_up_url}, then try again.",
        )


class SandboxGpuError(LbbError):
    """A refusal of a GPU sandbox call that has a next step.

    It is an :class:`LbbError` with its ``status_code``, ``code`` and ``details``,
    and ``next_step``: the server's ``details["next_step"]`` when it sends one, else
    the SDK's own sentence. The message ends with the next step. Each refusal below
    has its own class, so ``except`` tells them apart; ``code`` says the same.
    """

    def __init__(self, source: LbbError, next_step: str) -> None:
        super().__init__(source.status_code, source.body, source.error)
        details = source.details if isinstance(source.details, Mapping) else {}
        given = details.get("next_step")
        #: What the caller does next.
        self.next_step: str = given if isinstance(given, str) and given else next_step
        message = str(source)
        self.args = (message if self.next_step in message else f"{message} {self.next_step}",)


class SandboxGpuNotEnabledError(SandboxGpuError):
    """``409 sandbox_gpu_not_enabled``: the environment has no GPU sandboxes. Retrying does not help."""

    def __init__(self, source: LbbError) -> None:
        super().__init__(
            source,
            "GPU sandboxes are not on for this environment, so nothing was made. Ask an owner of "
            "the environment, or LBB, to turn them on. Retrying does not help.",
        )


class SandboxGpuBusyError(SandboxGpuError):
    """``409 sandbox_gpu_busy``: the environment runs one GPU job at a time (a GPU sandbox, a
    detect run or a training run), and one is running. Nothing was made or held."""

    def __init__(self, source: LbbError) -> None:
        super().__init__(
            source,
            "This environment already runs a GPU job: a GPU sandbox, a detect run or a training "
            "run. Nothing was made. Wait until it ends, or end it, then send the same call again.",
        )


class SandboxCapacityUnavailableError(SandboxGpuError):
    """``503 sandbox_capacity_unavailable`` on a GPU create: the supplier has no free GPU of this
    type now. Nothing was started and the hold on the balance is given back. The refused sandbox is
    recorded as ``failed``, so send the next try under a new idempotency key."""

    def __init__(self, source: LbbError) -> None:
        super().__init__(
            source,
            "The supplier has no free GPU of this type now. Nothing was started and nothing is "
            "held. Read gpu_options() and pick a type or a region with stock, or try again in a "
            "few minutes. Send the new call under a new idempotency key: the old key answers the "
            "sandbox that failed.",
        )


class SandboxResumeNotSupportedError(SandboxGpuError):
    """``409 sandbox_resume_not_supported``: a GPU sandbox ends when it is stopped, so it cannot resume."""

    def __init__(self, source: LbbError) -> None:
        super().__init__(
            source,
            "A GPU sandbox ends when you stop it, so it cannot resume. Keep what you need as "
            "Files before you stop it (files.keep), then make a new GPU sandbox.",
        )


class SandboxEgressNotAvailableError(SandboxGpuError):
    """``409 sandbox_egress_not_available`` on a GPU create: the create said ``network=False``.
    A GPU sandbox always has the open network of the supplier."""

    def __init__(self, source: LbbError) -> None:
        super().__init__(
            source,
            "A GPU sandbox always has the open network of the GPU supplier, and LBB cannot turn it "
            'off. Leave out network, and pass network_mode="supplier_open" to accept it.',
        )


def _reraise_balance(error: LbbError, gpu: bool = False) -> NoReturn:
    """Raise ``error`` as its class: a ``402 balance_insufficient`` as a
    :class:`SandboxBalanceError` and the codes of GPU sandboxes as the GPU errors.

    A GPU call is a create that asks for a GPU. ``sandbox_capacity_unavailable`` and
    ``sandbox_egress_not_available`` also answer a create with no GPU, so they get their GPU
    class only there. Any other error is raised as it is."""
    if error.status_code == 402 and error.code == "balance_insufficient":
        raise SandboxBalanceError(error, "cap" if gpu else "first_hour") from error
    if error.code == "sandbox_gpu_not_enabled":
        raise SandboxGpuNotEnabledError(error) from error
    if error.code == "sandbox_gpu_busy":
        raise SandboxGpuBusyError(error) from error
    if error.code == "sandbox_resume_not_supported":
        raise SandboxResumeNotSupportedError(error) from error
    if gpu and error.code == "sandbox_capacity_unavailable":
        raise SandboxCapacityUnavailableError(error) from error
    if gpu and error.code == "sandbox_egress_not_available":
        raise SandboxEgressNotAvailableError(error) from error
    raise error


async def _holding_async(call: Any, gpu: bool = False) -> Any:
    try:
        return await call
    except LbbError as error:
        _reraise_balance(error, gpu)


def _holding(call: Callable[[], Any], gpu: bool = False) -> Any:
    """Run a call that holds money from the balance. A short balance raises a
    :class:`SandboxBalanceError`, and the other refusals of :func:`_reraise_balance` raise
    their classes. The call is sync or async, as the client is: an async client answers an
    awaitable, which is wrapped the same way."""
    try:
        result = call()
    except LbbError as error:
        _reraise_balance(error, gpu)
    if inspect.isawaitable(result):
        return _holding_async(result, gpu)
    return result


def _lost_retries(requested: int) -> int:
    """How often a lost run goes again: 0 to 2, whatever was asked for."""
    return min(LOST_RETRIES_MAX, max(0, int(requested)))


class _Unset:
    """The type of :data:`UNSET`: an argument that was not given."""

    def __repr__(self) -> str:
        return "UNSET"


#: An argument left out, as opposed to ``None`` (JSON ``null``).
UNSET: Final = _Unset()


@dataclass(frozen=True)
class SandboxRunResult:
    """What an L1 or L2 call comes to."""

    #: What ``run(input, config)`` returned (JSON, 48 KiB at most); ``None`` when
    #: the run made no result.
    result: Any
    #: The command's status: ``exited`` with ``exit_code`` 0 is a run that worked.
    status: str
    exit_code: int | None
    #: The command's id (``cmd_``).
    command: str
    #: The run exited with code 0. Check it before you use ``result``.
    ok: bool
    #: The sandbox record of the run.
    sandbox: dict[str, Any]


class SandboxWaitError(RuntimeError):
    """The run did not end within ``max_wait_ms``. The sandbox and the command
    stay; read them by their ids."""

    def __init__(self, sandbox: dict[str, Any], waited_ms: float) -> None:
        run = sandbox.get("run") or {}
        super().__init__(
            f"sandbox {sandbox.get('id')} did not finish its run within "
            f"{int(waited_ms)} ms (status {run.get('status') or sandbox.get('status')})"
        )
        self.sandbox = sandbox
        self.waited_ms = waited_ms


@dataclass(frozen=True)
class SandboxStartProgress:
    """One step of the start of a sandbox, as ``on_progress`` gets it."""

    #: The status of the sandbox: ``starting`` until it runs.
    status: str
    #: Where a GPU start is: ``pulling_image`` (the pod pulls the image) or
    #: ``connecting`` (the pod is up and the guest has not answered yet). ``None``
    #: when the server says nothing.
    detail: str | None
    #: Milliseconds since the wait began.
    elapsed_ms: float
    #: The sandbox record the step comes from.
    sandbox: dict[str, Any]


class SandboxStartError(RuntimeError):
    """A sandbox did not reach ``running``: its start ended (``reason`` is ``"ended"``, with
    the ``status`` it ended in) or the wait ran out (``reason`` is ``"timeout"``). The sandbox
    record is on the error. A sandbox that is still starting costs money; the message says
    how to read it and how to end it."""

    def __init__(self, sandbox: dict[str, Any], reason: str, waited_ms: float) -> None:
        sandbox_id = sandbox.get("id")
        status = sandbox.get("status")
        why = f" ({sandbox['status_reason']})" if sandbox.get("status_reason") else ""
        if reason == "timeout":
            next_step = (
                f'The sandbox is still starting and costs money. Read it with retrieve("{sandbox_id}"), '
                f'or end it with delete("{sandbox_id}").'
            )
            message = (
                f"sandbox {sandbox_id} did not run within {int(waited_ms)} ms (status {status}). {next_step}"
            )
        else:
            next_step = (
                f'Read the record with retrieve("{sandbox_id}"): cost.so_far says what it cost. Then '
                "make a new sandbox under a new idempotency key, because the old key answers this "
                "one. After a start_timeout, try another GPU type or region from gpu_options()."
            )
            message = f"sandbox {sandbox_id} did not start: {status}{why}. {next_step}"
        super().__init__(message)
        self.sandbox = sandbox
        self.reason = reason
        self.waited_ms = waited_ms
        #: What to do next.
        self.next_step = next_step


def _gpu_limits(limits: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The ``limits`` of a request. A ``gpu`` with no ``count`` asks for one."""
    if limits is None:
        return None
    body = dict(limits)
    gpu = body.get("gpu")
    if isinstance(gpu, Mapping) and "count" not in gpu:
        body["gpu"] = {**gpu, "count": 1}
    return body


def _asks_for_gpu(limits: Mapping[str, Any] | None, max_eur: float | None = None) -> bool:
    return (limits is not None and limits.get("gpu") is not None) or max_eur is not None


def _drop_none(values: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


def _given(value: Any) -> bool:
    return not isinstance(value, _Unset)


def _create_body(
    *,
    template: str | None,
    limits: Mapping[str, Any] | None,
    auto_stop_seconds: int | None,
    expires_in_seconds: int | None,
    metadata: Mapping[str, str] | None,
    network: bool | None = None,
    region: str | None = None,
    max_eur: float | None = None,
    network_mode: str | None = None,
) -> dict[str, Any]:
    return _drop_none(
        {
            "template": template,
            "limits": _gpu_limits(limits),
            "auto_stop_seconds": auto_stop_seconds,
            "expires_in_seconds": expires_in_seconds,
            "metadata": dict(metadata) if metadata is not None else None,
            "network": network,
            "region": region,
            "max_eur": max_eur,
            "network_mode": network_mode,
        }
    )


def _run_body(
    *,
    code: str | None | _Unset,
    input: Any,
    config: Any,
    timeout_ms: int | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if code is not None and _given(code):
        body["code"] = code
    if _given(input):
        body["input"] = input
    if _given(config):
        body["config"] = config
    if timeout_ms is not None:
        body["timeout_ms"] = timeout_ms
    return body


def _fenced(
    body: dict[str, Any], fence: Mapping[str, Any] | None, attempt: int
) -> dict[str, Any]:
    """The body of one attempt of a run: with the turn's fence, whose step is
    ``<step>.<attempt>`` after the first, as the key is ``<key>.<attempt>``."""
    if fence is None:
        return body
    step = str(fence["step"])
    return {
        **body,
        "workflow_fence": {**fence, "step": step if attempt == 1 else f"{step}.{attempt}"},
    }


def _result_of(sandbox: dict[str, Any]) -> SandboxRunResult:
    run = sandbox.get("run") or {}
    status = run.get("status") or "failed"
    exit_code = run.get("exit_code")
    return SandboxRunResult(
        result=run.get("result"),
        status=status,
        exit_code=exit_code,
        command=run.get("command") or "",
        ok=status == "exited" and exit_code == 0,
        sandbox=sandbox,
    )


def _run_is_final(sandbox: dict[str, Any]) -> bool:
    run = sandbox.get("run")
    return not run or run.get("status") not in ("queued", "running")


def _file_bytes(data: str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


def _text_of(data: bytes | bytearray | memoryview) -> str:
    """The text of file bytes, decoded as UTF-8. A byte that is not UTF-8 reads
    as U+FFFD, as the TypeScript SDK's ``readText`` does."""
    return bytes(data).decode("utf-8", errors="replace")


def _start_step(
    record: dict[str, Any],
    began: float,
    shown: str,
    on_progress: Callable[[SandboxStartProgress], None] | None,
) -> str:
    """Tell ``on_progress`` about the record when its status or detail changed since ``shown``.
    A callback that raises never stops the wait. Answers the mark of this step."""
    detail = record.get("status_detail") or None
    mark = f"{record.get('status')}/{detail or ''}"
    if mark != shown and on_progress is not None:
        try:
            on_progress(
                SandboxStartProgress(
                    status=str(record.get("status")),
                    detail=detail,
                    elapsed_ms=(time.monotonic() - began) * 1000,
                    sandbox=record,
                )
            )
        except Exception:
            pass
    return mark


def _gpu_options_list(answer: Any) -> dict[str, Any]:
    """The answer of ``gpu_options``: a bare list is wrapped in the envelope of every other list."""
    if isinstance(answer, list):
        return {"object": "list", "data": answer}
    return dict(answer)


def _gpu_run_refusal() -> TypeError:
    return TypeError(
        "run makes a sandbox that is destroyed after one run, and goes again with a new sandbox "
        "when the host loses it: a GPU costs money for each one. Make a GPU sandbox with "
        "sandboxes.gpu(...) and run commands on it."
    )


class _SandboxFiles:
    """The files of a sandbox's ``/workspace``. Each method returns the answer
    (an awaitable on :class:`AsyncLbbClient`)."""

    def __init__(self, client: _BaseLbbClient, sandbox: str) -> None:
        self._client = client
        self._sandbox = sandbox

    def read(
        self, path: str, *, start: int | None = None, end: int | None = None
    ) -> Any:
        """A file's bytes (``GET /v1/sandboxes/files/content``), at most 4 MiB;
        a larger file needs ``start`` (and ``end``, both included). A path is
        under ``/workspace``; a relative path is."""
        options: RequestOptions | None = None
        if start is not None:
            options = {"headers": {"range": f"bytes={start}-{'' if end is None else end}"}}
        return self._client._bytes_request(
            "GET",
            "/v1/sandboxes/files/content",
            params={"sandbox": self._sandbox, "path": path},
            options=options,
        )

    def write(self, path: str, data: str | bytes | bytearray | memoryview) -> Any:
        """Write a file (``PUT /v1/sandboxes/files/content``), 4 MiB at most,
        and the directories above it. The same bytes again change nothing, so
        a retry is safe. Answers the file entry."""
        return self._client._request(
            "PUT",
            "/v1/sandboxes/files/content",
            params={"sandbox": self._sandbox, "path": path},
            content=_file_bytes(data),
            content_type="application/octet-stream",
            options={"retry": True},
        )

    def import_file(
        self, path: str, *, source_graph: str, source_sha256: str, idempotency_key: str | None = None
    ) -> Any:
        """Copy a File from the named graph into the workspace."""
        return self._client._request(
            "PUT", "/v1/sandboxes/files/content",
            params={"sandbox": self._sandbox, "path": path, "source_graph": source_graph, "source_sha256": source_sha256},
            idempotency_key=idempotency_key,
        )

    def keep(self, path: str, *, graph: str, idempotency_key: str | None = None) -> Any:
        """Keep a workspace file in the named destination graph."""
        return self._client._request(
            "POST", "/v1/files",
            params={"source_sandbox": self._sandbox, "source_path": path, "graph": graph},
            idempotency_key=idempotency_key,
        )

    def list(
        self,
        path: str = "/workspace",
        *,
        recursive: bool = False,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> Any:
        """One page of a directory (``GET /v1/sandboxes/files``), in path order."""
        return self._client._request(
            "GET",
            "/v1/sandboxes/files",
            params=_drop_none(
                {
                    "sandbox": self._sandbox,
                    "path": path,
                    "recursive": True if recursive else None,
                    "limit": limit,
                    "cursor": cursor,
                }
            ),
        )

    def delete(self, path: str, *, recursive: bool = False) -> Any:
        """Delete a file, or a directory with ``recursive``."""
        return self._client._request(
            "DELETE",
            "/v1/sandboxes/files",
            params=_drop_none(
                {
                    "sandbox": self._sandbox,
                    "path": path,
                    "recursive": True if recursive else None,
                }
            ),
            options={"retry": True},
        )


class _SyncSandboxFiles(_SandboxFiles):
    def read_text(self, path: str, *, start: int | None = None, end: int | None = None) -> str:
        """A file's text, decoded as UTF-8: :meth:`read`, decoded. The same size
        limit and the same ``start`` and ``end`` apply."""
        return _text_of(self.read(path, start=start, end=end))


class _AsyncSandboxFiles(_SandboxFiles):
    async def read_text(self, path: str, *, start: int | None = None, end: int | None = None) -> str:
        """A file's text, decoded as UTF-8: :meth:`read`, decoded. The same size
        limit and the same ``start`` and ``end`` apply."""
        return _text_of(await self.read(path, start=start, end=end))


class _SandboxCommands:
    """The commands of a sandbox. Each method returns the answer (an awaitable
    on :class:`AsyncLbbClient`)."""

    def __init__(self, client: _BaseLbbClient, sandbox: str) -> None:
        self._client = client
        self._sandbox = sandbox

    def create(
        self,
        *,
        argv: Sequence[str] | None = None,
        run: Mapping[str, Any] | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        stdin: str | None = None,
        timeout_ms: int | None = None,
        wait_ms: int = SANDBOX_WAIT_MS_MAX,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """Start a command (``POST /v1/sandboxes/commands``) and wait up to
        ``wait_ms`` for it to end. ``argv`` is the program and its arguments (a
        shell is explicit: ``["bash", "-lc", "..."]``); ``run`` is
        ``{"code", "input", "config"}`` for the template's harness. The call
        carries an ``Idempotency-Key`` (made when you give none): a retry
        answers the same command and never runs it twice. A command whose
        outcome cannot be settled ends ``lost`` and is not run again."""
        body = _drop_none(
            {
                "argv": list(argv) if argv is not None else None,
                "run": dict(run) if run is not None else None,
                "cwd": cwd,
                "env": dict(env) if env is not None else None,
                "stdin": stdin,
                "timeout_ms": timeout_ms,
                "wait_ms": wait_ms,
            }
        )
        return self._client._request(
            "POST",
            "/v1/sandboxes/commands",
            params={"sandbox": self._sandbox},
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("sandboxes.commands.create"),
            options=options,
        )

    def list(
        self,
        *,
        status: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> Any:
        """One page of commands, the newest first."""
        return self._client._request(
            "GET",
            "/v1/sandboxes/commands",
            params=_drop_none(
                {
                    "sandbox": self._sandbox,
                    "status": status,
                    "limit": limit,
                    "cursor": cursor,
                }
            ),
        )

    def retrieve(self, id: str) -> Any:
        """One command: its status and, once it ended, its exit code, output
        tails and result."""
        return self._client._request(
            "GET",
            "/v1/sandboxes/commands/get",
            params={"sandbox": self._sandbox, "id": id},
        )

    def logs(
        self,
        id: str,
        *,
        stream: str | None = None,
        offset: int | None = None,
        limit: int | None = None,
    ) -> Any:
        """One page of a command's output by byte offset. The server keeps the
        first 256 KiB and the last 768 KiB of each stream; ``gap`` marks what
        lies between them."""
        return self._client._request(
            "GET",
            "/v1/sandboxes/commands/logs",
            params=_drop_none(
                {
                    "sandbox": self._sandbox,
                    "id": id,
                    "stream": stream,
                    "offset": offset,
                    "limit": limit,
                }
            ),
        )

    def cancel(self, id: str, *, grace_ms: int | None = None) -> Any:
        """End a command: ``SIGTERM`` to its processes, then ``SIGKILL`` after
        ``grace_ms`` (default 5,000). A repeat on an ended command answers its
        record."""
        return self._client._request(
            "POST",
            "/v1/sandboxes/commands/cancel",
            params={"sandbox": self._sandbox, "id": id},
            body={} if grace_ms is None else {"grace_ms": grace_ms},
            options={"retry": True},
        )


class _SandboxHandleBase:
    """A sandbox you hold: its files, its commands and its life."""

    #: The kind of ``files`` the handle has: the sync and the async handle each
    #: set their own (``read_text`` is a call or a coroutine).
    _files_type: type[_SandboxFiles] = _SandboxFiles

    def __init__(self, client: _BaseLbbClient, record: dict[str, Any]) -> None:
        self._client = client
        #: The last record the SDK read. :meth:`refresh` reads it again.
        self.record = record
        self.files = self._files_type(client, record["id"])
        self.commands = _SandboxCommands(client, record["id"])

    def _keep(self, record: dict[str, Any]) -> dict[str, Any]:
        """Remember ``record`` as the last one read and give it back. ``_request`` answers
        ``Any``; passing it through this typed parameter keeps ``return`` a ``dict`` for
        strict mypy (2.5 narrows an ``Any`` assignment to ``self.record`` to ``Any``)."""
        self.record = record
        return record

    @property
    def id(self) -> str:
        """The sandbox id (``sbx_``)."""
        return str(self.record["id"])

    def run(
        self,
        *,
        code: str | None | _Unset = UNSET,
        input: Any = UNSET,
        config: Any = UNSET,
        timeout_ms: int | None = None,
        wait_ms: int = SANDBOX_WAIT_MS_MAX,
        cwd: str | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """Run ``run(input, config)`` on this sandbox: ``commands.create(run=...)``.
        Answers the command record, whose ``result`` is what ``run`` returned.
        The sandbox keeps its files between calls, so a later call sees what an
        earlier one wrote."""
        return self.commands.create(
            run=_run_body(code=code, input=input, config=config, timeout_ms=None),
            timeout_ms=timeout_ms,
            wait_ms=wait_ms,
            cwd=cwd,
            idempotency_key=idempotency_key,
            options=options,
        )

    def _params(self) -> dict[str, Any]:
        return {"id": self.id}


class _SyncSandboxHandle(_SandboxHandleBase):
    _files_type = _SyncSandboxFiles
    files: _SyncSandboxFiles

    def refresh(self) -> dict[str, Any]:
        """Read the sandbox again."""
        return self._keep(self._client._request("GET", "/v1/sandboxes/get", params=self._params()))

    def wait_running(
        self,
        *,
        max_wait_ms: int = SANDBOX_GPU_START_WAIT_MS,
        poll_ms: int = 2_000,
        on_progress: Callable[[SandboxStartProgress], None] | None = None,
        options: RequestOptions | None = None,
    ) -> dict[str, Any]:
        """Wait until the sandbox runs, reading it every ``poll_ms``. A GPU sandbox takes
        minutes to start (it pulls its image, then connects), so ``sandboxes.gpu`` calls
        this; call it yourself after ``sandboxes.create`` with a GPU. ``on_progress`` hears
        each change of ``status`` and ``status_detail``. Raises :class:`SandboxStartError`
        when the start ends in ``failed`` or another final status, or when ``max_wait_ms``
        pass. A sandbox that is ``running`` answers at once. The reads carry no
        idempotency key."""
        began = time.monotonic()
        shown = ""
        while True:
            record = self.record
            shown = _start_step(record, began, shown, on_progress)
            status = record.get("status")
            if status == "running":
                return record
            waited_ms = (time.monotonic() - began) * 1000
            if status in _START_ENDED:
                raise SandboxStartError(record, "ended", waited_ms)
            if waited_ms >= max_wait_ms:
                raise SandboxStartError(record, "timeout", waited_ms)
            time.sleep(max(0.0, min(poll_ms, max_wait_ms - waited_ms)) / 1000)
            self.record = self._client._request(
                "GET", "/v1/sandboxes/get", params=self._params(), options=options
            )

    def stop(self) -> dict[str, Any]:
        """Stop the VM and keep the disk. A repeat answers the sandbox as it is. A GPU
        sandbox ends instead: its pod and its workspace are destroyed, so keep what you
        need first (``files.keep``)."""
        return self._keep(
            self._client._request(
                "POST", "/v1/sandboxes/stop", params=self._params(), options={"retry": True}
            )
        )

    def resume(self) -> dict[str, Any]:
        """Start a stopped sandbox from its disk. A balance that does not cover
        the first hour raises :class:`SandboxBalanceError`. A GPU sandbox cannot resume:
        :class:`SandboxResumeNotSupportedError` (``record["resumable"]`` is ``False``)."""
        try:
            self._keep(
                self._client._request(
                    "POST", "/v1/sandboxes/resume", params=self._params(), options={"retry": True}
                )
            )
        except LbbError as error:
            _reraise_balance(error)
        return self.record

    def update(
        self,
        *,
        auto_stop_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Change ``auto_stop_seconds`` or the whole ``metadata``."""
        return self._keep(
            self._client._request(
                "POST",
                "/v1/sandboxes/update",
                params=self._params(),
                body=_drop_none(
                    {
                        "auto_stop_seconds": auto_stop_seconds,
                        "metadata": dict(metadata) if metadata is not None else None,
                    }
                ),
            )
        )

    def delete(self) -> dict[str, Any]:
        """Destroy the VM and its disk. A repeat answers the sandbox as it is."""
        return self._keep(
            self._client._request(
                "DELETE", "/v1/sandboxes", params=self._params(), options={"retry": True}
            )
        )


class _AsyncSandboxHandle(_SandboxHandleBase):
    _files_type = _AsyncSandboxFiles
    files: _AsyncSandboxFiles

    async def refresh(self) -> dict[str, Any]:
        """Read the sandbox again."""
        return self._keep(
            await self._client._request("GET", "/v1/sandboxes/get", params=self._params())
        )

    async def wait_running(
        self,
        *,
        max_wait_ms: int = SANDBOX_GPU_START_WAIT_MS,
        poll_ms: int = 2_000,
        on_progress: Callable[[SandboxStartProgress], None] | None = None,
        options: RequestOptions | None = None,
    ) -> dict[str, Any]:
        """Wait until the sandbox runs, as the sync handle's ``wait_running`` does."""
        began = time.monotonic()
        shown = ""
        while True:
            record = self.record
            shown = _start_step(record, began, shown, on_progress)
            status = record.get("status")
            if status == "running":
                return record
            waited_ms = (time.monotonic() - began) * 1000
            if status in _START_ENDED:
                raise SandboxStartError(record, "ended", waited_ms)
            if waited_ms >= max_wait_ms:
                raise SandboxStartError(record, "timeout", waited_ms)
            await asyncio.sleep(max(0.0, min(poll_ms, max_wait_ms - waited_ms)) / 1000)
            self.record = await self._client._request(
                "GET", "/v1/sandboxes/get", params=self._params(), options=options
            )

    async def stop(self) -> dict[str, Any]:
        """Stop the VM and keep the disk. A repeat answers the sandbox as it is. A GPU
        sandbox ends instead: its pod and its workspace are destroyed, so keep what you
        need first (``files.keep``)."""
        return self._keep(
            await self._client._request(
                "POST", "/v1/sandboxes/stop", params=self._params(), options={"retry": True}
            )
        )

    async def resume(self) -> dict[str, Any]:
        """Start a stopped sandbox from its disk. A balance that does not cover
        the first hour raises :class:`SandboxBalanceError`."""
        try:
            self._keep(
                await self._client._request(
                    "POST", "/v1/sandboxes/resume", params=self._params(), options={"retry": True}
                )
            )
        except LbbError as error:
            _reraise_balance(error)
        return self.record

    async def update(
        self,
        *,
        auto_stop_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Change ``auto_stop_seconds`` or the whole ``metadata``."""
        return self._keep(
            await self._client._request(
                "POST",
                "/v1/sandboxes/update",
                params=self._params(),
                body=_drop_none(
                    {
                        "auto_stop_seconds": auto_stop_seconds,
                        "metadata": dict(metadata) if metadata is not None else None,
                    }
                ),
            )
        )

    async def delete(self) -> dict[str, Any]:
        """Destroy the VM and its disk. A repeat answers the sandbox as it is."""
        return self._keep(
            await self._client._request(
                "DELETE", "/v1/sandboxes", params=self._params(), options={"retry": True}
            )
        )


class _SandboxTemplates:
    """Saved templates: each save of a name is a new immutable version."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def create(
        self,
        *,
        name: str,
        base: str | None = None,
        code: str | None = None,
        files: list[Mapping[str, str]] | None = None,
        limits: Mapping[str, Any] | None = None,
        timeout_ms: int | None = None,
        config: Any = UNSET,
        network: bool | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """Save a new version of a template (``POST /v1/sandboxes/templates``).
        ``name`` is 1 to 64 of ``a-z``, ``0-9``, ``.``, ``_`` and ``-``;
        ``base`` is ``lbb/python`` (the default), ``lbb/node``, ``lbb/shell`` or
        ``lbb/ocr``;
        ``limits`` has ``vcpus``, ``memory_mib`` and ``disk_mib``; ``timeout_ms``
        is the default command timeout and ``config`` the default config of a
        ``run``.

        ``network`` says whether a sandbox of the template has network:
        ``True`` is HTTPS to public hosts through the proxy of the host,
        ``False`` is none. A create may overrule it with its own ``network``.
        Left out, the default of the server applies, and the template record
        shows no ``network``."""
        body = _drop_none(
            {
                "name": name,
                "base": base,
                "code": code,
                "limits": dict(limits) if limits is not None else None,
                "files": files,
                "timeout_ms": timeout_ms,
                "network": network,
            }
        )
        if _given(config):
            body["config"] = config
        return self._client._request(
            "POST",
            "/v1/sandboxes/templates",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("sandboxes.templates.create"),
            options=options,
        )

    def list(self, *, limit: int | None = None, cursor: str | None = None) -> Any:
        """One page of saved templates, the newest version first."""
        return self._client._request(
            "GET",
            "/v1/sandboxes/templates",
            params=_drop_none({"limit": limit, "cursor": cursor}),
        )

    def retrieve(self, id: str) -> Any:
        """One version by its ``sbt_`` id, or a base template (``sbt_lbb_python``)."""
        return self._client._request("GET", "/v1/sandboxes/templates/get", params={"id": id})


class _SandboxesBase:
    """The sandboxes of the environment."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client
        #: Saved templates.
        self.templates = _SandboxTemplates(client)

    def _create_body(
        self,
        *,
        template: str | None,
        limits: Mapping[str, Any] | None,
        auto_stop_seconds: int | None,
        expires_in_seconds: int | None,
        metadata: Mapping[str, str] | None,
        network: bool | None = None,
        region: str | None = None,
        max_eur: float | None = None,
        network_mode: str | None = None,
    ) -> dict[str, Any]:
        return _create_body(
            template=template,
            limits=limits,
            auto_stop_seconds=auto_stop_seconds,
            expires_in_seconds=expires_in_seconds,
            metadata=metadata,
            network=network,
            region=region,
            max_eur=max_eur,
            network_mode=network_mode,
        )

    def _spec(
        self, spec: Mapping[str, Any] | None, overrides: Mapping[str, Any]
    ) -> dict[str, Any]:
        """A create body from a spec mapping (``template``, ``limits``,
        ``auto_stop_seconds``, ``expires_in_seconds``, ``metadata``, ``network``,
        and for a GPU sandbox ``region``, ``max_eur`` and ``network_mode``)
        and keyword arguments of the same names."""
        merged = {**(spec or {}), **{k: v for k, v in overrides.items() if v is not None}}
        unknown = set(merged) - {
            "template",
            "limits",
            "auto_stop_seconds",
            "expires_in_seconds",
            "metadata",
            "network",
            "region",
            "max_eur",
            "network_mode",
        }
        if unknown:
            raise TypeError(f"unknown sandbox spec field(s): {', '.join(sorted(unknown))}")
        return self._create_body(
            template=merged.get("template"),
            limits=merged.get("limits"),
            auto_stop_seconds=merged.get("auto_stop_seconds"),
            expires_in_seconds=merged.get("expires_in_seconds"),
            metadata=merged.get("metadata"),
            network=merged.get("network"),
            region=merged.get("region"),
            max_eur=merged.get("max_eur"),
            network_mode=merged.get("network_mode"),
        )

    def _gpu_body(
        self,
        *,
        gpu: str,
        max_eur: float,
        network_mode: str,
        region: str | None,
        disk_mib: int | None,
        auto_stop_seconds: int | None,
        expires_in_seconds: int | None,
        metadata: Mapping[str, str] | None,
    ) -> dict[str, Any]:
        """The create body of a GPU sandbox. A call that lacks the type, the cap or the
        consent is refused here, before any request."""
        if not isinstance(gpu, str) or not gpu.strip():
            raise TypeError(
                'gpu is required: a GPU type of sandboxes.gpu_options(), for example "NVIDIA RTX PRO 4000 Blackwell".'
            )
        if (
            isinstance(max_eur, bool)
            or not isinstance(max_eur, (int, float))
            or not math.isfinite(max_eur)
            or max_eur <= 0
        ):
            raise TypeError(
                "max_eur is required: the most the sandbox may cost, a number above 0 in the "
                "currency of your prepaid balance. Show it to the person first."
            )
        if network_mode != "supplier_open":
            raise TypeError(
                'network_mode is required: pass "supplier_open" to accept the open network of '
                "the GPU supplier. A GPU sandbox cannot have no network."
            )
        limits: dict[str, Any] = {"gpu": {"type": gpu, "count": 1}}
        if disk_mib is not None:
            limits["disk_mib"] = disk_mib
        return self._create_body(
            template=SANDBOX_GPU_TEMPLATE,
            limits=limits,
            auto_stop_seconds=auto_stop_seconds,
            expires_in_seconds=expires_in_seconds,
            metadata=metadata,
            region=region,
            max_eur=max_eur,
            network_mode=network_mode,
        )

    def retrieve(self, id: str, *, options: RequestOptions | None = None) -> Any:
        """One sandbox."""
        return self._client._request(
            "GET", "/v1/sandboxes/get", params={"id": id}, options=options
        )

    def list(
        self,
        *,
        status: str | None = None,
        template: str | None = None,
        workflow: str | None = None,
        created_by: str | None = None,
        kind: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> Any:
        """One page of sandboxes, the newest first. ``kind`` is ``run`` for the
        sandboxes of an L1 call and ``sandbox`` for the others."""
        return self._client._request(
            "GET",
            "/v1/sandboxes",
            params=_drop_none(
                {
                    "status": status,
                    "template": template,
                    "workflow": workflow,
                    "created_by": created_by,
                    "kind": kind,
                    "limit": limit,
                    "cursor": cursor,
                }
            ),
        )

    def update(
        self,
        id: str,
        *,
        auto_stop_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> Any:
        """Change ``auto_stop_seconds`` or the whole ``metadata`` of a sandbox."""
        return self._client._request(
            "POST",
            "/v1/sandboxes/update",
            params={"id": id},
            body=_drop_none(
                {
                    "auto_stop_seconds": auto_stop_seconds,
                    "metadata": dict(metadata) if metadata is not None else None,
                }
            ),
        )

    def stop(self, id: str) -> Any:
        """Stop a sandbox's VM and keep its disk."""
        return self._client._request(
            "POST", "/v1/sandboxes/stop", params={"id": id}, options={"retry": True}
        )

    def resume(self, id: str) -> Any:
        """Start a stopped sandbox from its disk. A balance that does not cover
        the first hour raises :class:`SandboxBalanceError`."""
        return _holding(
            lambda: self._client._request(
                "POST", "/v1/sandboxes/resume", params={"id": id}, options={"retry": True}
            )
        )

    def delete(self, id: str) -> Any:
        """Destroy a sandbox's VM and disk."""
        return self._client._request(
            "DELETE", "/v1/sandboxes", params={"id": id}, options={"retry": True}
        )


class _SyncScoped:
    """``with client.sandboxes.scoped(spec) as sb``: the sandbox is destroyed
    when the block ends, also after an error."""

    def __init__(
        self,
        owner: _SyncSandboxes,
        body: dict[str, Any],
        key: str | None,
        wait: Mapping[str, Any] | None = None,
    ) -> None:
        self._owner = owner
        self._body = body
        self._key = key
        self._wait = dict(wait or {})
        self._handle: _SyncSandboxHandle | None = None

    def __enter__(self) -> _SyncSandboxHandle:
        handle = self._owner._create_handle(self._body, self._key)
        if _asks_for_gpu(self._body.get("limits"), self._body.get("max_eur")):
            # A GPU sandbox takes minutes to start: the block gets it once it runs.
            try:
                handle.wait_running(**self._wait)
            except BaseException:
                try:
                    handle.delete()
                except Exception:
                    pass
                raise
        self._handle = handle
        return handle

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        handle = self._handle
        if handle is None:
            return
        try:
            handle.delete()
        except LbbError as error:
            # A failure to destroy never hides the error of the block; a
            # sandbox that is not destroyed ends at its ``expires_at``.
            if exc is None and error.status_code != 404:
                raise
        except Exception:
            if exc is None:
                raise


class _AsyncScoped:
    """``async with client.sandboxes.scoped(spec) as sb``: the sandbox is
    destroyed when the block ends, also after an error."""

    def __init__(
        self,
        owner: _AsyncSandboxes,
        body: dict[str, Any],
        key: str | None,
        wait: Mapping[str, Any] | None = None,
    ) -> None:
        self._owner = owner
        self._body = body
        self._key = key
        self._wait = dict(wait or {})
        self._handle: _AsyncSandboxHandle | None = None

    async def __aenter__(self) -> _AsyncSandboxHandle:
        handle = await self._owner._create_handle(self._body, self._key)
        if _asks_for_gpu(self._body.get("limits"), self._body.get("max_eur")):
            try:
                await handle.wait_running(**self._wait)
            except BaseException:
                try:
                    await handle.delete()
                except Exception:
                    pass
                raise
        self._handle = handle
        return handle

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        handle = self._handle
        if handle is None:
            return
        try:
            await handle.delete()
        except LbbError as error:
            if exc is None and error.status_code != 404:
                raise
        except Exception:
            if exc is None:
                raise


class _SyncSandboxes(_SandboxesBase):
    """Sandboxes: :meth:`run` (one call), :meth:`scoped` and :meth:`create` (a
    handle), and the resource calls."""

    def handle(self, record: Mapping[str, Any]) -> _SyncSandboxHandle:
        """The handle of a sandbox that exists, from its record (the answer of
        :meth:`retrieve`, or of a list). It makes no request: files, commands
        and the life of the sandbox are on the handle, as on the one
        :meth:`create` answers. The handle holds a copy of the record;
        :meth:`refresh <_SyncSandboxHandle.refresh>` reads it again."""
        return _SyncSandboxHandle(self._client, dict(record))

    def _create_handle(
        self, body: dict[str, Any], key: str | None, options: RequestOptions | None = None
    ) -> _SyncSandboxHandle:
        try:
            record = self._client._request(
                "POST",
                "/v1/sandboxes",
                body=body,
                idempotency_key=key or self._client.idempotency_key("sandboxes.create"),
                options=options,
            )
        except LbbError as error:
            _reraise_balance(error, _asks_for_gpu(body.get("limits"), body.get("max_eur")))
        return _SyncSandboxHandle(self._client, record)

    def create(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        template: str | None = None,
        limits: Mapping[str, Any] | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        network: bool | None = None,
        region: str | None = None,
        max_eur: float | None = None,
        network_mode: str | None = None,
        idempotency_key: str | None = None,
    ) -> _SyncSandboxHandle:
        """Level 3: make a sandbox that you keep. Stop, resume, files and
        commands are on the handle. It lives until you delete it or it expires
        (``expires_in_seconds``, one hour by default). ``network`` is explained
        on :meth:`run`."""
        body = self._spec(
            spec,
            {
                "template": template,
                "limits": limits,
                "auto_stop_seconds": auto_stop_seconds,
                "expires_in_seconds": expires_in_seconds,
                "metadata": metadata,
                "network": network,
                "region": region,
                "max_eur": max_eur,
                "network_mode": network_mode,
            },
        )
        return self._create_handle(body, idempotency_key)

    def gpu(
        self,
        *,
        gpu: str,
        max_eur: float,
        network_mode: str,
        region: str | None = None,
        disk_mib: int | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        on_progress: Callable[[SandboxStartProgress], None] | None = None,
        max_wait_ms: int = SANDBOX_GPU_START_WAIT_MS,
        poll_ms: int = 2_000,
        options: RequestOptions | None = None,
    ) -> _SyncSandboxHandle:
        """Make a GPU sandbox and wait until it runs. The call sets the template
        ``lbb/python-gpu`` and asks for one ``gpu``. It needs ``max_eur``, the most the
        sandbox may cost, and ``network_mode="supplier_open"``, which accepts the open
        network of the GPU supplier; it refuses to send a call that lacks either. Show
        the price (from :meth:`gpu_options`) and the cap to the person before you call
        it: the create holds the whole cap from the prepaid balance and gives back what
        the sandbox did not use. ``max_eur`` is in the currency of your balance, up to
        2 decimals.

        The create sends an ``Idempotency-Key``, the one you give or one the SDK makes,
        so a retry makes one sandbox. Pass your own key if you may call again after a
        lost connection: the same key answers the same sandbox. ``on_progress`` hears
        the start (``starting``, ``pulling_image``, ``connecting``, ``running``). The
        wait raises :class:`SandboxStartError` when the start ends badly or takes longer
        than ``max_wait_ms`` (20 minutes), and leaves a sandbox that is still starting:
        read it with ``retrieve`` or end it with ``delete``.

        A stop ends the pod, and the workspace with it: keep results with ``files.keep``
        first. The refusals are :class:`SandboxGpuNotEnabledError`,
        :class:`SandboxGpuBusyError`, :class:`SandboxCapacityUnavailableError`,
        :class:`SandboxEgressNotAvailableError` and :class:`SandboxBalanceError`; each one
        has a ``next_step``."""
        body = self._gpu_body(
            gpu=gpu,
            max_eur=max_eur,
            network_mode=network_mode,
            region=region,
            disk_mib=disk_mib,
            auto_stop_seconds=auto_stop_seconds,
            expires_in_seconds=expires_in_seconds,
            metadata=metadata,
        )
        handle = self._create_handle(body, idempotency_key, options)
        handle.wait_running(max_wait_ms=max_wait_ms, poll_ms=poll_ms, on_progress=on_progress, options=options)
        return handle

    def gpu_options(self, *, options: RequestOptions | None = None) -> dict[str, Any]:
        """The GPU types a sandbox can have (``GET /v1/sandboxes/gpu-options``), in
        Europe: the memory, the live price of an hour in the currency of your prepaid
        balance (``price.per_hour``) and the stock of each region (``high``, ``medium``,
        ``low`` or ``none``). Read it before :meth:`gpu`, and show the price to the
        person. A server without GPU sandboxes raises :class:`SandboxGpuNotEnabledError`."""
        try:
            answer = self._client._request("GET", "/v1/sandboxes/gpu-options", options=options)
        except LbbError as error:
            _reraise_balance(error, True)
        return _gpu_options_list(answer)

    def scoped(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        template: str | None = None,
        limits: Mapping[str, Any] | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        network: bool | None = None,
        region: str | None = None,
        max_eur: float | None = None,
        network_mode: str | None = None,
        idempotency_key: str | None = None,
        max_wait_ms: int = SANDBOX_GPU_START_WAIT_MS,
        poll_ms: int = 2_000,
        on_progress: Callable[[SandboxStartProgress], None] | None = None,
        options: RequestOptions | None = None,
    ) -> _SyncScoped:
        """Level 3: ``with client.sandboxes.scoped({"template": "normalize"}) as
        sb:`` makes a sandbox, hands over its handle and destroys it when the
        block ends, also after an error. The create carries an
        ``Idempotency-Key``, so a retry makes one sandbox. ``network`` is
        explained on :meth:`run`."""
        body = self._spec(
            spec,
            {
                "template": template,
                "limits": limits,
                "auto_stop_seconds": auto_stop_seconds,
                "expires_in_seconds": expires_in_seconds,
                "metadata": metadata,
                "network": network,
                "region": region,
                "max_eur": max_eur,
                "network_mode": network_mode,
            },
        )
        wait = {
            "max_wait_ms": max_wait_ms,
            "poll_ms": poll_ms,
            "on_progress": on_progress,
            "options": options,
        }
        return _SyncScoped(self, body, idempotency_key, wait)

    def run(
        self,
        *,
        code: str | None | _Unset = UNSET,
        input: Any = UNSET,
        config: Any = UNSET,
        template: str | None = None,
        limits: Mapping[str, Any] | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        network: bool | None = None,
        timeout_ms: int | None = None,
        wait_ms: int = SANDBOX_WAIT_MS_MAX,
        max_wait_ms: int = 600_000,
        lost_retries: int = 2,
        idempotency_key: str | None = None,
        workflow_fence: Mapping[str, Any] | None = None,
        options: RequestOptions | None = None,
    ) -> SandboxRunResult:
        """Level 1 and 2: run code once. The call makes a sandbox, runs
        ``run(input, config)`` in it, and the sandbox is destroyed when the run
        ends. ``template`` names a saved template instead of passing ``code``.
        ``timeout_ms`` is the command's own timeout.

        ``network`` gives the sandbox network or none. ``True``: HTTPS (port 443)
        to any public host name through the proxy of the host, for programs that
        honor ``HTTPS_PROXY``, which the sandbox sets for its commands. Private,
        loopback, link-local and internal addresses stay blocked. ``False``: no
        network. Left out, the template decides, and a template that does not say
        gets the default of the server (on where the server gives network by
        default, off otherwise). When an owner or an admin switched network off
        for the environment, every create that does not pass ``network=False``
        here raises ``LbbError`` 409 ``sandbox_network_disabled``, also when its
        template says no network: pass ``network=False``, or ask an owner. A
        template that was saved with a retired network policy raises 409
        ``sandbox_template_network_unset`` on a create that does not pass
        ``network``: pass it, or save the template again with ``network``. A
        create that asks for network raises 409 ``sandbox_egress_not_available`` when the server cannot give
        network at all (retrying does not help), and the retryable 503
        ``sandbox_capacity_unavailable`` when it cannot right now. Nothing is made
        then. The sandbox keeps what it got: its record shows ``network``.

        The call sends an ``Idempotency-Key``: the one you give, else one the
        SDK makes. A retry after a ``5xx`` answers the same record. A run whose
        VM the host lost (status ``lost``) goes again in a new sandbox under the
        key ``<key>.2``, at most ``lost_retries`` times, because a lost VM took
        its effects with it. ``lost_retries`` is 0 to 2 (default 2, which is also
        the most: the design allows a fresh run twice again at most, so a larger
        number is 2). A run that failed in your code is not run again.

        ``max_wait_ms`` (default 10 minutes) is how long the SDK waits for a run
        that outlives ``wait_ms`` before it raises :class:`SandboxWaitError`. It
        is **per attempt**: a run that goes again gets a new wait.

        The reads of that wait carry your ``options`` (timeouts, headers), as the
        create does.

        Check ``ok`` before you use ``result``: a run whose code raised is a
        result with ``exit_code`` 1, not an error.

        ``workflow_fence`` names the workflow turn that makes the sandbox: the
        server records it as the sandbox's owner, and the call needs the step's
        effect id as its ``idempotency_key``. ``ctx.sandboxes.run`` of a
        workflow worker sets both; set it yourself only from a worker of your
        own. A run that goes again after a loss sends the step ``<step>.2``
        with the key ``<key>.2``.

        A GPU is not made here: a ``limits`` with ``gpu`` raises ``TypeError``, because
        a lost run goes again with a new sandbox and each GPU costs money. Use
        :meth:`gpu`."""
        if _asks_for_gpu(limits):
            raise _gpu_run_refusal()
        body = {
            **self._create_body(
                template=template,
                limits=limits,
                auto_stop_seconds=auto_stop_seconds,
                expires_in_seconds=expires_in_seconds,
                metadata=metadata,
                network=network,
            ),
            "run": _run_body(code=code, input=input, config=config, timeout_ms=timeout_ms),
            "wait_ms": wait_ms,
        }
        base_key = idempotency_key or self._client.idempotency_key("sandboxes.run")
        max_runs = 1 + _lost_retries(lost_retries)
        attempt = 1
        while True:
            key = base_key if attempt == 1 else f"{base_key}.{attempt}"
            try:
                sandbox: dict[str, Any] = self._client._request(
                    "POST",
                    "/v1/sandboxes",
                    body=_fenced(body, workflow_fence, attempt),
                    idempotency_key=key,
                    options=options,
                )
            except LbbError as error:
                _reraise_balance(error)
            began = time.monotonic()
            pause = 0.25
            while not _run_is_final(sandbox):
                waited_ms = (time.monotonic() - began) * 1000
                if waited_ms >= max_wait_ms:
                    raise SandboxWaitError(sandbox, waited_ms)
                time.sleep(pause)
                pause = min(pause * 2, 2.0)
                # The reads of the wait carry the caller's options (timeouts,
                # headers), as the create does.
                sandbox = self.retrieve(str(sandbox["id"]), options=options)
            if (sandbox.get("run") or {}).get("status") == "lost" and attempt < max_runs:
                attempt += 1
                continue
            return _result_of(sandbox)


class _AsyncSandboxes(_SandboxesBase):
    """Sandboxes: :meth:`run` (one call), :meth:`scoped` and :meth:`create` (a
    handle), and the resource calls. Every method returns an awaitable, except
    :meth:`handle` and :meth:`scoped`, which make no request."""

    def handle(self, record: Mapping[str, Any]) -> _AsyncSandboxHandle:
        """The handle of a sandbox that exists, from its record (the answer of
        :meth:`retrieve`, or of a list). It makes no request, so it is a plain
        call and no coroutine: files, commands and the life of the sandbox are on
        the handle, as on the one :meth:`create` answers. The handle holds a copy
        of the record; :meth:`refresh <_AsyncSandboxHandle.refresh>` reads it
        again."""
        return _AsyncSandboxHandle(self._client, dict(record))

    async def _create_handle(
        self, body: dict[str, Any], key: str | None, options: RequestOptions | None = None
    ) -> _AsyncSandboxHandle:
        try:
            record = await self._client._request(
                "POST",
                "/v1/sandboxes",
                body=body,
                idempotency_key=key or self._client.idempotency_key("sandboxes.create"),
                options=options,
            )
        except LbbError as error:
            _reraise_balance(error, _asks_for_gpu(body.get("limits"), body.get("max_eur")))
        return _AsyncSandboxHandle(self._client, record)

    async def create(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        template: str | None = None,
        limits: Mapping[str, Any] | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        network: bool | None = None,
        region: str | None = None,
        max_eur: float | None = None,
        network_mode: str | None = None,
        idempotency_key: str | None = None,
    ) -> _AsyncSandboxHandle:
        """Level 3: make a sandbox that you keep. Stop, resume, files and
        commands are on the handle. It lives until you delete it or it expires
        (``expires_in_seconds``, one hour by default). ``network`` is explained
        on :meth:`run`."""
        body = self._spec(
            spec,
            {
                "template": template,
                "limits": limits,
                "auto_stop_seconds": auto_stop_seconds,
                "expires_in_seconds": expires_in_seconds,
                "metadata": metadata,
                "network": network,
                "region": region,
                "max_eur": max_eur,
                "network_mode": network_mode,
            },
        )
        return await self._create_handle(body, idempotency_key)

    async def gpu(
        self,
        *,
        gpu: str,
        max_eur: float,
        network_mode: str,
        region: str | None = None,
        disk_mib: int | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
        on_progress: Callable[[SandboxStartProgress], None] | None = None,
        max_wait_ms: int = SANDBOX_GPU_START_WAIT_MS,
        poll_ms: int = 2_000,
        options: RequestOptions | None = None,
    ) -> _AsyncSandboxHandle:
        """Make a GPU sandbox and wait until it runs. The call sets the template
        ``lbb/python-gpu`` and asks for one ``gpu``. It needs ``max_eur``, the most the
        sandbox may cost, and ``network_mode="supplier_open"``, which accepts the open
        network of the GPU supplier; it refuses to send a call that lacks either. Show
        the price (from :meth:`gpu_options`) and the cap to the person before you call
        it: the create holds the whole cap from the prepaid balance and gives back what
        the sandbox did not use. ``max_eur`` is in the currency of your balance, up to
        2 decimals.

        The create sends an ``Idempotency-Key``, the one you give or one the SDK makes,
        so a retry makes one sandbox. Pass your own key if you may call again after a
        lost connection: the same key answers the same sandbox. ``on_progress`` hears
        the start (``starting``, ``pulling_image``, ``connecting``, ``running``). The
        wait raises :class:`SandboxStartError` when the start ends badly or takes longer
        than ``max_wait_ms`` (20 minutes), and leaves a sandbox that is still starting:
        read it with ``retrieve`` or end it with ``delete``.

        A stop ends the pod, and the workspace with it: keep results with ``files.keep``
        first. The refusals are :class:`SandboxGpuNotEnabledError`,
        :class:`SandboxGpuBusyError`, :class:`SandboxCapacityUnavailableError`,
        :class:`SandboxEgressNotAvailableError` and :class:`SandboxBalanceError`; each one
        has a ``next_step``."""
        body = self._gpu_body(
            gpu=gpu,
            max_eur=max_eur,
            network_mode=network_mode,
            region=region,
            disk_mib=disk_mib,
            auto_stop_seconds=auto_stop_seconds,
            expires_in_seconds=expires_in_seconds,
            metadata=metadata,
        )
        handle = await self._create_handle(body, idempotency_key, options)
        await handle.wait_running(
            max_wait_ms=max_wait_ms, poll_ms=poll_ms, on_progress=on_progress, options=options
        )
        return handle

    async def gpu_options(self, *, options: RequestOptions | None = None) -> dict[str, Any]:
        """The GPU types a sandbox can have (``GET /v1/sandboxes/gpu-options``), in
        Europe: the memory, the live price of an hour in the currency of your prepaid
        balance (``price.per_hour``) and the stock of each region (``high``, ``medium``,
        ``low`` or ``none``). Read it before :meth:`gpu`, and show the price to the
        person. A server without GPU sandboxes raises :class:`SandboxGpuNotEnabledError`."""
        try:
            answer = await self._client._request(
                "GET", "/v1/sandboxes/gpu-options", options=options
            )
        except LbbError as error:
            _reraise_balance(error, True)
        return _gpu_options_list(answer)

    def scoped(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        template: str | None = None,
        limits: Mapping[str, Any] | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        network: bool | None = None,
        region: str | None = None,
        max_eur: float | None = None,
        network_mode: str | None = None,
        idempotency_key: str | None = None,
        max_wait_ms: int = SANDBOX_GPU_START_WAIT_MS,
        poll_ms: int = 2_000,
        on_progress: Callable[[SandboxStartProgress], None] | None = None,
        options: RequestOptions | None = None,
    ) -> _AsyncScoped:
        """Level 3: ``async with client.sandboxes.scoped({"template":
        "normalize"}) as sb:`` makes a sandbox, hands over its handle and
        destroys it when the block ends, also after an error. The create
        carries an ``Idempotency-Key``, so a retry makes one sandbox. ``network``
        is explained on :meth:`run`."""
        body = self._spec(
            spec,
            {
                "template": template,
                "limits": limits,
                "auto_stop_seconds": auto_stop_seconds,
                "expires_in_seconds": expires_in_seconds,
                "metadata": metadata,
                "network": network,
                "region": region,
                "max_eur": max_eur,
                "network_mode": network_mode,
            },
        )
        wait = {
            "max_wait_ms": max_wait_ms,
            "poll_ms": poll_ms,
            "on_progress": on_progress,
            "options": options,
        }
        return _AsyncScoped(self, body, idempotency_key, wait)

    async def run(
        self,
        *,
        code: str | None | _Unset = UNSET,
        input: Any = UNSET,
        config: Any = UNSET,
        template: str | None = None,
        limits: Mapping[str, Any] | None = None,
        auto_stop_seconds: int | None = None,
        expires_in_seconds: int | None = None,
        metadata: Mapping[str, str] | None = None,
        network: bool | None = None,
        timeout_ms: int | None = None,
        wait_ms: int = SANDBOX_WAIT_MS_MAX,
        max_wait_ms: int = 600_000,
        lost_retries: int = 2,
        idempotency_key: str | None = None,
        workflow_fence: Mapping[str, Any] | None = None,
        options: RequestOptions | None = None,
    ) -> SandboxRunResult:
        """Level 1 and 2: run code once, as the sync client's ``run`` does."""
        if _asks_for_gpu(limits):
            raise _gpu_run_refusal()
        body = {
            **self._create_body(
                template=template,
                limits=limits,
                auto_stop_seconds=auto_stop_seconds,
                expires_in_seconds=expires_in_seconds,
                metadata=metadata,
                network=network,
            ),
            "run": _run_body(code=code, input=input, config=config, timeout_ms=timeout_ms),
            "wait_ms": wait_ms,
        }
        base_key = idempotency_key or self._client.idempotency_key("sandboxes.run")
        max_runs = 1 + _lost_retries(lost_retries)
        attempt = 1
        while True:
            key = base_key if attempt == 1 else f"{base_key}.{attempt}"
            try:
                sandbox: dict[str, Any] = await self._client._request(
                    "POST",
                    "/v1/sandboxes",
                    body=_fenced(body, workflow_fence, attempt),
                    idempotency_key=key,
                    options=options,
                )
            except LbbError as error:
                _reraise_balance(error)
            began = time.monotonic()
            pause = 0.25
            while not _run_is_final(sandbox):
                waited_ms = (time.monotonic() - began) * 1000
                if waited_ms >= max_wait_ms:
                    raise SandboxWaitError(sandbox, waited_ms)
                await asyncio.sleep(pause)
                pause = min(pause * 2, 2.0)
                sandbox = await self.retrieve(str(sandbox["id"]), options=options)
            if (sandbox.get("run") or {}).get("status") == "lost" and attempt < max_runs:
                attempt += 1
                continue
            return _result_of(sandbox)
