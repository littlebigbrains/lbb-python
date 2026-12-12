"""A model that ran outside LBB: log its training from a script, with an offline journal.

``client.evals.start_run(name, ...)`` starts (or resumes) a model of source ``external`` and
returns a :class:`ModelRun`. The script logs params, metric points, outputs, notes and reported
results on it and ends it with :meth:`ModelRun.finish`::

    with client.evals.start_run("sft-lr3e-4", method="lora", params={"lr": 3e-4}) as run:
        for step in range(1000):
            run.log({"train/loss": loss(step)}, step=step)

Every call goes into a journal on disk before it is sent. When LBB cannot be reached, the data
is not lost: the run goes offline, keeps journaling, and :func:`sync_model_journal` sends the
journal later, from the same machine or another. The journal is a text file, so a run in one
language can be synced by an SDK in another.

The journal, ``lbb-model-journal/1``: the file ``<journal_dir>/<safe_name>.jsonl`` (by default
``.lbb/models`` under the working directory), where ``safe_name`` is the model name with every
character outside ``[A-Za-z0-9._@-]`` replaced by ``_``. Line 1 is the header::

    {"format":"lbb-model-journal/1","name":"<model name>","created":"<RFC 3339>"}

Every later line is one call::

    {"seq":1,"at":1790000000000,"call":"start","body":{...}}

``seq`` counts from 1, ``at`` is milliseconds since the Unix epoch, ``call`` is ``start``,
``update``, ``finish``, ``metrics``, ``note`` or ``results``, and ``body`` is the exact request body
of ``POST /v1/evals/models/external``, ``.../external/update``, ``.../external/finish``,
``/v1/evals/models/metrics``, ``/v1/evals/models/note`` or ``/v1/evals/models/results``. A
``metrics`` line holds one batch of at most 1,000 points, and a ``results`` line one batch of at
most 200 results. The call name ``results`` was added later: a new call name is additive, so the
format stays ``lbb-model-journal/1``, and a reader that does not know a call stops at its line,
says why and sends nothing after it. A line is written (appended, flushed and synced)
before its call is sent. The
cursor file ``<safe_name>.cursor`` next to the journal holds the last ``seq`` that was sent, as a
number and a newline: a sync writes it after each line it sends, and a run that is online writes it
after each call, until a call fails or is refused (the lines after that are not sent in order).
"""

from __future__ import annotations

import json
import math
import numbers
import operator
import os
import re
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import httpx

from . import models
from ._client_base import REPORTED_RESULTS_BATCH_MAX, LbbError

if TYPE_CHECKING:
    from ._async_client import AsyncLbbClient, _AsyncEvalsNamespace
    from ._sync_client import LbbClient, _SyncEvalsNamespace

__all__ = [
    "AsyncModelRun",
    "ModelJournalFailure",
    "ModelJournalSync",
    "ModelRun",
    "sync_model_journal",
    "sync_model_journal_async",
]

JOURNAL_FORMAT = "lbb-model-journal/1"
DEFAULT_JOURNAL_DIR = ".lbb/models"
#: Points a ``metrics`` call holds at most (the limit of the route).
BATCH_POINTS = 1_000
#: Results a ``results`` call holds at most (the limit of the route).
BATCH_RESULTS = REPORTED_RESULTS_BATCH_MAX

_METRIC_NAME = re.compile(r"[a-z0-9_./-]{1,100}")
_CONTEXT_PAIRS_MAX = 8
_CONTEXT_KEY_MAX = 40
_CONTEXT_VALUE_MAX = 200
_FINISH_STATUSES = ("done", "failed", "stopped")
# The arguments of ``client.evals.start_external_model``, in its order.
_START_FIELDS = (
    "status",
    "group",
    "tags",
    "base",
    "architecture",
    "method",
    "parent",
    "control",
    "factor_declared",
    "hypothesis",
    "notes",
    "datasets",
    "reward",
    "params",
    "non_semantic",
    "seed",
    "code",
    "compute",
)

FinishStatus = Literal["done", "failed", "stopped"]


class ModelJournalFailure(TypedDict):
    """A call of a journal that a sync could not send: its ``seq`` and what went wrong."""

    seq: int
    error: str


class ModelJournalSync(TypedDict):
    """What :func:`sync_model_journal` did: the lines it ``sent`` now, the lines it
    ``skipped`` because an earlier sync sent them, and the ``failed`` line (at most one:
    a sync stops at the first failure)."""

    sent: int
    skipped: int
    failed: list[ModelJournalFailure]


# ---- the journal ---------------------------------------------------------------------------------


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]", "_", name)


def _dumps(value: Any) -> str:
    # ``allow_nan=False`` keeps NaN and infinity out of a file that other SDKs read.
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _now_ms() -> int:
    return int(time.time() * 1000)


class _Journal:
    """The journal file of one model. Each line is appended, flushed and synced to the disk as it
    is written; the file is opened for each line, so no handle stays open between calls."""

    def __init__(self, directory: Path, name: str) -> None:
        if not name:
            raise ValueError("a model needs a name")
        self.name = name
        self.path = directory / f"{_safe_name(name)}.jsonl"
        self.cursor_path = _cursor_path(self.path)
        self._seq = 0
        directory.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            self._resume()
        else:
            # The cursor of a journal that is gone says nothing about this one.
            self.cursor_path.unlink(missing_ok=True)
            self._write_header()

    @property
    def last_seq(self) -> int:
        """The ``seq`` of the last line; 0 when the journal holds only its header."""
        return self._seq

    def _resume(self) -> None:
        """Continue a journal of an earlier run of the same model: read the last ``seq`` and
        cut a last line that a killed process left half written."""
        last_seq = 0
        good_end = 0
        unterminated = False
        header_seen = False
        with self.path.open("rb") as handle:
            for index, raw in enumerate(handle):
                complete = raw.endswith(b"\n")
                if not raw.strip():
                    if not complete:
                        break
                    good_end += len(raw)
                    continue
                try:
                    value = json.loads(raw)
                except ValueError:
                    if complete:
                        raise ValueError(f"{self.path}: line {index + 1} is not JSON") from None
                    break
                if not header_seen:
                    if not isinstance(value, dict) or value.get("format") != JOURNAL_FORMAT:
                        raise ValueError(f"{self.path} is not a {JOURNAL_FORMAT} journal")
                    if value.get("name") != self.name:
                        raise ValueError(
                            f"{self.path} is the journal of model {value.get('name')!r}, "
                            f"not {self.name!r}"
                        )
                    header_seen = True
                elif isinstance(value, dict) and isinstance(value.get("seq"), int):
                    last_seq = value["seq"]
                good_end += len(raw)
                unterminated = not complete
        if good_end < self.path.stat().st_size:
            os.truncate(self.path, good_end)
        if not header_seen:
            self._write_header()
        elif unterminated:
            self._write("")
        self._seq = last_seq

    def _write_header(self) -> None:
        created = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        header = {
            "format": JOURNAL_FORMAT,
            "name": self.name,
            "created": created.replace("+00:00", "Z"),
        }
        self._write(_dumps(header))

    def _write(self, line: str) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def append(self, call: str, body: Mapping[str, Any]) -> int:
        """Write one call and return its ``seq``. Nothing is written when the body cannot be
        encoded."""
        seq = self._seq + 1
        self._write(_dumps({"seq": seq, "at": _now_ms(), "call": call, "body": body}))
        self._seq = seq
        return seq


@dataclass
class _Line:
    seq: int
    call: str
    body: Mapping[str, Any]
    # Set for a line that cannot be read: the sync stops there and says why.
    problem: str | None = None


def _read_journal(path: Path) -> list[_Line]:
    """The calls of a journal, in order. A last line that a killed process left half
    written was never sent, so it is left out."""
    lines: list[_Line] = []
    header_seen = False
    with path.open(encoding="utf-8") as handle:
        for index, raw in enumerate(handle):
            text = raw.rstrip("\r\n")
            if not text.strip():
                continue
            try:
                value = json.loads(text)
            except ValueError:
                if not raw.endswith("\n"):
                    break
                value = None
            if not header_seen:
                if not isinstance(value, dict) or value.get("format") != JOURNAL_FORMAT:
                    raise ValueError(f"{path} is not a {JOURNAL_FORMAT} journal")
                header_seen = True
                continue
            if (
                isinstance(value, dict)
                and isinstance(value.get("seq"), int)
                and isinstance(value.get("call"), str)
                and isinstance(value.get("body"), dict)
            ):
                lines.append(_Line(value["seq"], value["call"], value["body"]))
            else:
                expected = lines[-1].seq + 1 if lines else 1
                lines.append(_Line(expected, "", {}, f"line {index + 1} is not a call"))
    if not header_seen:
        raise ValueError(f"{path} is not a {JOURNAL_FORMAT} journal")
    return lines


def _cursor_path(journal_path: Path) -> Path:
    """The cursor file of a journal: ``<name>.cursor`` next to ``<name>.jsonl``."""
    name = journal_path.name
    stem = name[: -len(".jsonl")] if name.endswith(".jsonl") else name
    return journal_path.with_name(f"{stem}.cursor")


def _cursor_of(path: Path, last_seq: int) -> int:
    """The last ``seq`` that was sent (0 when there is no cursor). The cursor cannot be ahead
    of the lines of the journal, and a file that is not a number is not a cursor: both are
    errors, so a sync never skips lines that LBB does not have."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return 0
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"{path} does not hold a sequence number: fix it or delete it")
    cursor = int(text)
    if cursor > last_seq:
        raise ValueError(
            f"{path} says line {cursor} was sent, but the journal ends at line {last_seq}: "
            "fix it or delete it"
        )
    return cursor


def _write_cursor(path: Path, seq: int) -> None:
    # Whole or not at all: a killed process never leaves half a number.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(f"{seq}\n", encoding="utf-8")
    os.replace(temporary, path)


# ---- the calls -----------------------------------------------------------------------------------


def _dispatch(evals: Any, call: str, model_id: str | None, body: Mapping[str, Any]) -> Any:
    """The client method of a journal call, called with the body as its arguments. It returns
    what the client returns: an awaitable on the async client."""
    if call == "start":
        return evals.start_external_model(**body)
    if model_id is None:
        raise ValueError(f"the model is not started: there is no id for the {call} call")
    if call == "update":
        return evals.update_external_model(model_id, **body)
    if call == "finish":
        return evals.finish_external_model(model_id, **body)
    if call == "metrics":
        return evals.log_model_metrics(model_id, **body)
    if call == "note":
        return evals.note_model(model_id, **body)
    if call == "results":
        return evals.report_model_results(model_id, **body)
    raise ValueError(f"unknown call {call!r}")


def _is_offline_error(error: BaseException) -> bool:
    """Whether a call got no usable answer, so that LBB may not have seen it: the connection
    failed or timed out, or LBB answered a ``5xx`` (the client has already retried), ``408``
    or ``429``. Any other answer is the server's verdict on the call."""
    if isinstance(error, httpx.RequestError):
        return True
    if isinstance(error, LbbError):
        return error.status_code >= 500 or error.status_code in (408, 429)
    return False


def _describe(error: BaseException) -> str:
    if isinstance(error, LbbError):
        code = f" {error.code}" if error.code else ""
        return f"{error.status_code}{code}: {error}"
    return f"{type(error).__name__}: {error}"


# ---- the run -------------------------------------------------------------------------------------


def _param_text(value: object) -> str:
    """A param as the text the route takes: a number or a flag is written as JSON writes it."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return repr(float(value))
    return str(value)


def _param_map(params: Mapping[str, object]) -> dict[str, str]:
    return {str(key): _param_text(value) for key, value in params.items()}


def _journal_directory(journal_dir: str | os.PathLike[str] | None) -> Path:
    return Path(DEFAULT_JOURNAL_DIR if journal_dir is None else journal_dir).expanduser().absolute()


def _has_unsent_lines(journal: _Journal) -> bool:
    """Whether the journal of an earlier run holds lines that LBB has not got: the cursor of
    this run stays before them until a sync sends them."""
    return _cursor_of(journal.cursor_path, journal.last_seq) < journal.last_seq


def _start_body(name: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(fields) - set(_START_FIELDS))
    if unknown:
        raise TypeError(f"start_run() got unexpected keyword argument {unknown[0]!r}")
    body: dict[str, Any] = {"name": name}
    for key in _START_FIELDS:
        value = fields.get(key)
        if value is not None:
            body[key] = _param_map(value) if key == "params" else value
    return body


def _update_body(**fields: Any) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


def _result_batches(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The bodies of the ``results`` calls for ``results``, cut into batches of at most 200 in
    order. They are checked here because a line that the route would refuse stays in the journal
    and stops every later sync."""
    entries: list[dict[str, Any]] = []
    for entry in results:
        if not isinstance(entry, Mapping):
            raise TypeError("a result is a mapping with a test, a scorer, a label and a value")
        entries.append(dict(entry))
    if not entries:
        raise ValueError("report_results needs at least one result")
    try:
        _dumps(entries)
    except ValueError:
        raise ValueError("a result holds a value that is not a finite number") from None
    return [
        {"results": entries[start : start + BATCH_RESULTS]}
        for start in range(0, len(entries), BATCH_RESULTS)
    ]


def _check_status(status: str) -> None:
    if status not in _FINISH_STATUSES:
        raise ValueError(f"status must be one of {', '.join(_FINISH_STATUSES)}, not {status!r}")


def _exit_status(exc_type: type[BaseException] | None) -> FinishStatus:
    """How a ``with`` block ended: a clean exit is ``done``, Ctrl-C is ``stopped``, any other
    exception is ``failed``."""
    if exc_type is None:
        return "done"
    return "stopped" if issubclass(exc_type, KeyboardInterrupt) else "failed"


def _points(
    values: Mapping[str, float], step: int, context: Mapping[str, str] | None
) -> list[dict[str, Any]]:
    """The metric points of one ``log`` call, checked here because a point that the route
    refuses would stay in the journal and stop every later sync."""
    at = _now_ms()
    index = operator.index(step)
    if index < 0:
        raise ValueError("step must be 0 or more")
    pairs = {str(key): str(value) for key, value in (context or {}).items()}
    if len(pairs) > _CONTEXT_PAIRS_MAX:
        raise ValueError(f"context holds at most {_CONTEXT_PAIRS_MAX} pairs")
    for key, value in pairs.items():
        if len(key) > _CONTEXT_KEY_MAX or len(value) > _CONTEXT_VALUE_MAX:
            raise ValueError(
                f"a context key is at most {_CONTEXT_KEY_MAX} characters and a value "
                f"at most {_CONTEXT_VALUE_MAX}"
            )
    points: list[dict[str, Any]] = []
    for name, raw in values.items():
        if not _METRIC_NAME.fullmatch(name):
            raise ValueError(f"metric name {name!r} must be 1 to 100 characters of [a-z0-9_./-]")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError(f"metric {name!r} at step {index} is not a finite number")
        point: dict[str, Any] = {"step": index, "name": name, "value": number, "at": at}
        if pairs:
            point["context"] = dict(pairs)
        points.append(point)
    return points


class _RunCore:
    """What the sync and the async run share: the journal, the buffer of points and the
    state. It does no I/O but the journal."""

    def __init__(self, evals: Any, journal: _Journal, *, gap: bool) -> None:
        self.evals = evals
        self.journal = journal
        self.points: list[dict[str, Any]] = []
        self.model: models.EvalModel | None = None
        self.model_id: str | None = None
        self.offline = False
        self.finished = False
        # A line that LBB has not got sits before the next one: the cursor stays where it is.
        self.gap = gap

    def check_open(self) -> None:
        if self.finished:
            raise RuntimeError(f"the run of {self.journal.name!r} is finished")

    def take_batch(self, *, full_only: bool) -> tuple[int, dict[str, Any]] | None:
        """Journal the next batch of buffered points (up to 1,000) and return its ``seq`` and
        body. With ``full_only`` it takes a batch only when the buffer holds a full one."""
        size = len(self.points)
        if size == 0 or (full_only and size < BATCH_POINTS):
            return None
        body = {"points": self.points[:BATCH_POINTS]}
        seq = self.journal.append("metrics", body)
        del self.points[: len(body["points"])]
        return seq, body

    def can_send(self) -> bool:
        """Whether a call that is in the journal goes to LBB. An offline run only journals."""
        if self.offline:
            self.gap = True
            return False
        return True

    def failed(self, error: Exception) -> bool:
        """A call failed. It returns whether the run is now offline; if not, the error is the
        server's verdict and the caller raises it. The line stays unsent in either case."""
        self.gap = True
        if _is_offline_error(error):
            self.offline = True
            return True
        return False

    def delivered(self, seq: int, call: str, answer: Any) -> None:
        """A call was answered. The cursor moves to it unless an earlier line is unsent."""
        if call == "start":
            self.model = answer
            self.model_id = str(answer.id)
        if not self.gap:
            _write_cursor(self.journal.cursor_path, seq)


class ModelRun:
    """A model that runs outside LBB, as a script logs it (from
    ``client.evals.start_run``). Use it as a context manager: a clean exit finishes the model
    ``done``, ``KeyboardInterrupt`` finishes it ``stopped``, any other exception finishes it
    ``failed`` and is raised again.

    Every call is written to the journal (:attr:`journal_path`) before it is sent. If LBB
    cannot be reached (the connection fails, a call times out, or LBB answers ``5xx`` after
    the client's retries), the run goes :attr:`offline`: it keeps journaling and sends no more.
    :func:`sync_model_journal` sends the journal later. An answer of ``4xx`` (for example
    ``409 param_conflict``) is raised as :class:`lbb.LbbError`.

    Points of :meth:`log` are buffered and sent in batches of 1,000. A model holds at most
    1,000 batches, so do not call :meth:`flush` at every step. A call from several threads is
    safe."""

    def __init__(self, evals: _SyncEvalsNamespace, journal: _Journal, *, gap: bool) -> None:
        self._core = _RunCore(evals, journal, gap=gap)
        self._lock = threading.RLock()

    @classmethod
    def _begin(
        cls,
        evals: _SyncEvalsNamespace,
        name: str,
        journal_dir: str | os.PathLike[str] | None,
        fields: Mapping[str, Any],
    ) -> ModelRun:
        body = _start_body(name, fields)
        journal = _Journal(_journal_directory(journal_dir), name)
        run = cls(evals, journal, gap=_has_unsent_lines(journal))
        run._send("start", body)
        return run

    @property
    def name(self) -> str:
        return self._core.journal.name

    @property
    def model(self) -> models.EvalModel | None:
        """The model as the start answered it; ``None`` while the run is offline."""
        return self._core.model

    @property
    def model_id(self) -> str | None:
        """The id of the model (``mdl_…``); ``None`` when the start has not been sent."""
        return self._core.model_id

    @property
    def offline(self) -> bool:
        """Whether LBB could not be reached: later calls are only journaled."""
        return self._core.offline

    @property
    def journal_path(self) -> Path:
        return self._core.journal.path

    def _deliver(self, seq: int, call: str, body: Mapping[str, Any]) -> Any:
        core = self._core
        if not core.can_send():
            return None
        try:
            answer = _dispatch(core.evals, call, core.model_id, body)
        except Exception as error:
            if core.failed(error):
                return None
            raise
        core.delivered(seq, call, answer)
        return answer

    def _send(self, call: str, body: Mapping[str, Any]) -> Any:
        with self._lock:
            seq = self._core.journal.append(call, body)
            return self._deliver(seq, call, body)

    def _flush(self, *, full_only: bool) -> None:
        with self._lock:
            while (batch := self._core.take_batch(full_only=full_only)) is not None:
                self._deliver(batch[0], "metrics", batch[1])

    def log(
        self, values: Mapping[str, float], step: int, context: Mapping[str, str] | None = None
    ) -> None:
        """Log metric points: one per entry of ``values`` (a name of ``[a-z0-9_./-]`` such as
        ``"train/loss"``, and a finite number), at ``step``. ``context`` is at most 8 pairs
        of strings (``{"split": "val"}``) that tell apart points of one name and step. The
        points are buffered; each full batch of 1,000 is journaled and sent. A point sent
        twice is kept once."""
        with self._lock:
            self._core.check_open()
            self._core.points.extend(_points(values, step, context))
            self._flush(full_only=True)

    def flush(self) -> None:
        """Journal and send the buffered points now."""
        with self._lock:
            self._flush(full_only=False)

    def log_params(
        self, params: Mapping[str, object], non_semantic: Sequence[str] | None = None
    ) -> None:
        """Add params. A value is written as text (``3e-4`` as ``"0.0003"``, ``True`` as
        ``"true"``). A param does not change once it is logged: another value for a key that
        LBB holds is ``409 param_conflict``. ``non_semantic`` names the keys that do not change
        what the model is."""
        with self._lock:
            self._core.check_open()
            body = _update_body(
                params=_param_map(params),
                non_semantic=None if non_semantic is None else list(non_semantic),
            )
            self._send("update", body)

    def log_tags(self, tags: Sequence[str]) -> None:
        """Add tags."""
        with self._lock:
            self._core.check_open()
            self._send("update", {"tags": list(tags)})

    def log_output(self, kind: str, sha256: str, uri: str | None = None) -> None:
        """Name a file the training made: ``kind`` is ``weights``, ``adapter``, ``config``,
        ``metrics``, ``log``, ``samples``, ``rewards``, ``code`` or ``other``; ``sha256`` is the
        SHA-256 of its bytes in lower-case hex; ``uri`` says where an object outside LBB is."""
        with self._lock:
            self._core.check_open()
            self._send("update", {"outputs": [_update_body(kind=kind, sha256=sha256, uri=uri)]})

    def note(
        self,
        *,
        hypothesis: str | None = None,
        decision: Literal["keep", "drop", "park"] | None = None,
        decision_note: str | None = None,
        tags: Sequence[str] | None = None,
        notes: str | None = None,
    ) -> None:
        """Record the intent and the decision, as ``client.evals.note_model`` does: a field you
        do not pass is not changed."""
        with self._lock:
            self._core.check_open()
            self._send(
                "note",
                _update_body(
                    hypothesis=hypothesis,
                    decision=decision,
                    decision_note=decision_note,
                    tags=None if tags is None else list(tags),
                    notes=notes,
                ),
            )

    def report_results(self, results: Sequence[Mapping[str, Any]]) -> None:
        """State numbers the model got on a test that ran outside LBB, as
        ``client.evals.report_model_results`` takes them (``{"test": ..., "scorer": ...,
        "label": ..., "value": ...}`` and the optional fields). A list of more than 200
        results is sent as several calls of 200, in order; each is journaled (call name
        ``results``) before it is sent. The same result again changes nothing and another
        number replaces it, so a replay is safe. An empty list, an entry that is not a
        mapping and a value that is not finite raise before anything is written. A run that
        has finished takes no more calls: use ``client.evals.report_model_results`` with the
        ``model_id`` for a result stated after the end."""
        batches = _result_batches(results)
        with self._lock:
            self._core.check_open()
            for body in batches:
                self._send("results", body)

    def heartbeat(self) -> None:
        """Tell LBB that the script still runs. A running model with no call for 24 hours
        shows ``stopped``."""
        with self._lock:
            self._core.check_open()
            self._send("update", {})

    def finish(
        self,
        status: FinishStatus,
        figures: Mapping[str, Any] | None = None,
        cost: Mapping[str, Any] | None = None,
        outputs: Sequence[Mapping[str, Any]] | None = None,
    ) -> models.EvalModel | None:
        """Send the buffered points, then end the model with ``status`` (``done``, ``failed``
        or ``stopped``). ``figures``, ``cost`` and ``outputs`` are as for
        ``client.evals.finish_external_model``. It returns the model as LBB answers, or
        ``None`` while the run is offline. The run takes no more calls."""
        _check_status(status)
        with self._lock:
            self._core.check_open()
            self._flush(full_only=False)
            body = {"status": status}
            body.update(_update_body(figures=figures, cost=cost, outputs=outputs))
            seq = self._core.journal.append("finish", body)
            self._core.finished = True
            return cast("models.EvalModel | None", self._deliver(seq, "finish", body))

    def __enter__(self) -> ModelRun:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._core.finished:
            return
        try:
            self.finish(_exit_status(exc_type))
        except Exception:
            # The exception of the script is the one to show, not one of the log.
            if exc_type is None:
                raise


class AsyncModelRun:
    """:class:`ModelRun` for :class:`lbb.AsyncLbbClient` (from ``await
    client.evals.start_run(...)``): the methods that send are coroutines, and it is an async
    context manager. The journal is the same."""

    def __init__(self, evals: _AsyncEvalsNamespace, journal: _Journal, *, gap: bool) -> None:
        self._core = _RunCore(evals, journal, gap=gap)

    @classmethod
    async def _begin(
        cls,
        evals: _AsyncEvalsNamespace,
        name: str,
        journal_dir: str | os.PathLike[str] | None,
        fields: Mapping[str, Any],
    ) -> AsyncModelRun:
        body = _start_body(name, fields)
        journal = _Journal(_journal_directory(journal_dir), name)
        run = cls(evals, journal, gap=_has_unsent_lines(journal))
        await run._send("start", body)
        return run

    @property
    def name(self) -> str:
        return self._core.journal.name

    @property
    def model(self) -> models.EvalModel | None:
        """The model as the start answered it; ``None`` while the run is offline."""
        return self._core.model

    @property
    def model_id(self) -> str | None:
        """The id of the model (``mdl_…``); ``None`` when the start has not been sent."""
        return self._core.model_id

    @property
    def offline(self) -> bool:
        """Whether LBB could not be reached: later calls are only journaled."""
        return self._core.offline

    @property
    def journal_path(self) -> Path:
        return self._core.journal.path

    async def _deliver(self, seq: int, call: str, body: Mapping[str, Any]) -> Any:
        core = self._core
        if not core.can_send():
            return None
        try:
            answer = await _dispatch(core.evals, call, core.model_id, body)
        except Exception as error:
            if core.failed(error):
                return None
            raise
        core.delivered(seq, call, answer)
        return answer

    async def _send(self, call: str, body: Mapping[str, Any]) -> Any:
        seq = self._core.journal.append(call, body)
        return await self._deliver(seq, call, body)

    async def _flush(self, *, full_only: bool) -> None:
        while (batch := self._core.take_batch(full_only=full_only)) is not None:
            await self._deliver(batch[0], "metrics", batch[1])

    async def log(
        self, values: Mapping[str, float], step: int, context: Mapping[str, str] | None = None
    ) -> None:
        """As :meth:`ModelRun.log`."""
        self._core.check_open()
        self._core.points.extend(_points(values, step, context))
        await self._flush(full_only=True)

    async def flush(self) -> None:
        """As :meth:`ModelRun.flush`."""
        await self._flush(full_only=False)

    async def log_params(
        self, params: Mapping[str, object], non_semantic: Sequence[str] | None = None
    ) -> None:
        """As :meth:`ModelRun.log_params`."""
        self._core.check_open()
        body = _update_body(
            params=_param_map(params),
            non_semantic=None if non_semantic is None else list(non_semantic),
        )
        await self._send("update", body)

    async def log_tags(self, tags: Sequence[str]) -> None:
        """As :meth:`ModelRun.log_tags`."""
        self._core.check_open()
        await self._send("update", {"tags": list(tags)})

    async def log_output(self, kind: str, sha256: str, uri: str | None = None) -> None:
        """As :meth:`ModelRun.log_output`."""
        self._core.check_open()
        await self._send("update", {"outputs": [_update_body(kind=kind, sha256=sha256, uri=uri)]})

    async def note(
        self,
        *,
        hypothesis: str | None = None,
        decision: Literal["keep", "drop", "park"] | None = None,
        decision_note: str | None = None,
        tags: Sequence[str] | None = None,
        notes: str | None = None,
    ) -> None:
        """As :meth:`ModelRun.note`."""
        self._core.check_open()
        await self._send(
            "note",
            _update_body(
                hypothesis=hypothesis,
                decision=decision,
                decision_note=decision_note,
                tags=None if tags is None else list(tags),
                notes=notes,
            ),
        )

    async def report_results(self, results: Sequence[Mapping[str, Any]]) -> None:
        """As :meth:`ModelRun.report_results`."""
        batches = _result_batches(results)
        self._core.check_open()
        for body in batches:
            await self._send("results", body)

    async def heartbeat(self) -> None:
        """As :meth:`ModelRun.heartbeat`."""
        self._core.check_open()
        await self._send("update", {})

    async def finish(
        self,
        status: FinishStatus,
        figures: Mapping[str, Any] | None = None,
        cost: Mapping[str, Any] | None = None,
        outputs: Sequence[Mapping[str, Any]] | None = None,
    ) -> models.EvalModel | None:
        """As :meth:`ModelRun.finish`."""
        _check_status(status)
        self._core.check_open()
        await self._flush(full_only=False)
        body = {"status": status}
        body.update(_update_body(figures=figures, cost=cost, outputs=outputs))
        seq = self._core.journal.append("finish", body)
        self._core.finished = True
        return cast("models.EvalModel | None", await self._deliver(seq, "finish", body))

    async def __aenter__(self) -> AsyncModelRun:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._core.finished:
            return
        try:
            await self.finish(_exit_status(exc_type))
        except Exception:
            if exc_type is None:
                raise


# ---- the sync ------------------------------------------------------------------------------------

_Call = tuple[str, str | None, Mapping[str, Any]]


def _replay_plan(path: Path) -> Generator[_Call, Any, ModelJournalSync]:
    """The replay of a journal as a generator that does no network I/O. It yields each call to
    send, ``(call, model_id, body)``, and takes the answer with ``send`` or the error with
    ``throw``. Its return value is the result. The sync and the async functions drive it."""
    lines = _read_journal(path)
    cursor_path = _cursor_path(path)
    cursor = _cursor_of(cursor_path, lines[-1].seq if lines else 0)
    result: ModelJournalSync = {"sent": 0, "skipped": 0, "failed": []}
    model_id: str | None = None
    for line in lines:
        if line.seq <= cursor:
            result["skipped"] += 1
            continue
        if line.problem is None and model_id is None and line.call != "start":
            # A line that follows a start an earlier sync sent: the id of the model comes
            # again from that start, which the server answers by name.
            anchor = next(
                (p for p in reversed(lines) if p.call == "start" and p.seq <= cursor), None
            )
            if anchor is None:
                result["failed"].append(
                    {"seq": line.seq, "error": "the journal has no start call before this one"}
                )
                return result
            try:
                answer = yield ("start", None, anchor.body)
            except Exception as error:
                result["failed"].append({"seq": anchor.seq, "error": _describe(error)})
                return result
            model_id = str(answer.id)
        if line.problem is not None:
            result["failed"].append({"seq": line.seq, "error": line.problem})
            return result
        try:
            answer = yield (line.call, model_id, line.body)
        except Exception as error:
            result["failed"].append({"seq": line.seq, "error": _describe(error)})
            return result
        if line.call == "start":
            model_id = str(answer.id)
        _write_cursor(cursor_path, line.seq)
        result["sent"] += 1
    return result


def sync_model_journal(client: LbbClient, path: str | os.PathLike[str]) -> ModelJournalSync:
    """Send the calls of a model journal (``lbb-model-journal/1``) that LBB has not got yet.

    The lines are replayed in order: ``start`` first (the server finds a model by its name, so
    a start sent twice is one model, and its answer gives the model id), then ``update``,
    ``metrics``, ``note``, ``results`` and ``finish`` of that model. The cursor file next to the
    journal (``<name>.cursor``: the last ``seq`` sent, and a newline) is written after each line,
    so the next sync sends only later lines. A replay is safe: the server keeps each metric point once,
    a param with the same value again changes nothing, and a result stated again is not added
    twice.

    It stops at the first failure and returns ``{"sent": ..., "skipped": ..., "failed":
    [{"seq": ..., "error": ...}]}``: a connection that fails is retried by the next sync; an
    answer such as ``409 param_conflict`` stays until the journal or the model is fixed. A path
    that is not a journal, and a cursor that is not a number or is ahead of the journal, raise
    :class:`ValueError`."""
    plan = _replay_plan(Path(path))
    try:
        call = next(plan)
        while True:
            try:
                answer = _dispatch(client.evals, *call)
            except Exception as error:
                call = plan.throw(error)
            else:
                call = plan.send(answer)
    except StopIteration as done:
        result: ModelJournalSync = done.value
        return result


async def sync_model_journal_async(
    client: AsyncLbbClient, path: str | os.PathLike[str]
) -> ModelJournalSync:
    """:func:`sync_model_journal` for :class:`lbb.AsyncLbbClient`."""
    plan = _replay_plan(Path(path))
    try:
        call = next(plan)
        while True:
            try:
                answer = await _dispatch(client.evals, *call)
            except Exception as error:
                call = plan.throw(error)
            else:
                call = plan.send(answer)
    except StopIteration as done:
        result: ModelJournalSync = done.value
        return result
