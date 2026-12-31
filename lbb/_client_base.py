"""HTTP client for a little big brain graph server.

Talks to ``lbb-server`` over HTTP with an environment API key
(``lbb_sk_test_…`` / ``lbb_sk_live_…``) or
single-mode token as a bearer credential — the same surface the TypeScript SDK,
CLI, and MCP server use. Request/response shapes are available as Pydantic
models in :mod:`lbb.models` (generated from the committed OpenAPI spec); the
methods here accept either a model instance or a plain ``dict`` and return the
parsed JSON response. For stronger IDE/type-checker help without changing that
default, the ``*_model`` and ``*_page`` helpers validate selected responses into
the generated Pydantic models. Synchronous and asynchronous transports are provided by the public
:mod:`lbb.client` facade.

For the local ``lbb-testctl`` shell-out wrapper (tests, notebooks), see
:mod:`lbb.local`.
"""

from __future__ import annotations

import codecs
import contextlib
import enum
import inspect
import json
import mimetypes
import os
import random
import re
import tempfile
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import (
    IO,
    Any,
    Final,
    Generic,
    Literal,
    NamedTuple,
    NoReturn,
    TypedDict,
    TypeVar,
    cast,
    overload,
)

import httpx
from pydantic import BaseModel, RootModel

from . import models
from . import models as _models  # for a function whose `models` names the models a test runs
from ._examples_models import (
    EvalExampleDeleted,
    EvalExampleHistory,
    EvalExampleJudged,
    EvalExampleList,
    EvalExampleRead,
    EvalExamplesDataset,
    EvalExampleSplit,
    EvalExamplesReport,
    EvalExamplesSaved,
    EvalExampleStatus,
    EvalMeasurements,
)
from ._version import __version__
from ._versions import (
    EvalExamplesImported,
    _EvalRightsNamespace,
    _EvalVersionsNamespace,
    _request_import,
    _request_upload_url,
)
from .bases import StarterTerms, base_terms
from .entities import ENTITY_ID_KEY_SENTINEL
from .model_comparison import _ModelComparisonReads

DEFAULT_BASE_URL = "http://127.0.0.1:7400"
# The integrations API that ``client.integrations`` calls with the same key.
DEFAULT_INTEGRATIONS_URL = "https://api.littlebigbrain.com"
# Generous default: commits over a large corpus and long administration calls
# can run well past a few seconds.
DEFAULT_TIMEOUT = 120.0
# Retry count is now a secondary safety ceiling; the binding limit is the
# deadline budget below. Raised 2 → 6 so a multi-second `Retry-After` sequence
# (WAL depth-scaled backpressure, breaker cooldown) fits inside the budget
# instead of exhausting a tiny count first.
DEFAULT_MAX_RETRIES = 6
# Deadline-based retry budget (ms): keep retrying an idempotent op until this
# much wall-clock has elapsed, so a server's advertised backpressure window is
# actually honored rather than truncated by the count cap. 60s matches the
# `Retry-After` safety cap.
DEFAULT_RETRY_BUDGET_MS = 60_000.0
# How long (ms) a request waits for a commit that the server answered with
# `429 commit_in_progress`. That answer means the commit runs on; the same
# request with the same `Idempotency-Key` finds it. These waits count against
# neither `max_retries` nor `retry_budget_ms`. 10 minutes.
DEFAULT_COMMIT_WAIT_MS = 600_000.0
# The wait before the same commit goes again when the answer names none.
_COMMIT_IN_PROGRESS_DEFAULT_SECONDS = 2.0
# Upper bound on any single computed backoff, matching the server's Retry-After cap.
_RETRY_DELAY_CAP_SECONDS = 60.0

# A request body: a plain mapping, or anything with a Pydantic ``model_dump``.
Body = Mapping[str, Any] | Any


class _Reset(enum.Enum):
    """The type of :data:`RESET`."""

    RESET = "RESET"

    def __repr__(self) -> str:
        return "RESET"


#: Pass as a setting to set it back to its default. The client sends it as
#: JSON ``null``; a setting left at ``None`` stays off the wire and keeps its
#: value. Example: ``client.embeddings.set_search_settings(blend=RESET)``.
RESET: Final = _Reset.RESET
ModelT = TypeVar("ModelT", bound=BaseModel)
RowT = TypeVar("RowT", bound=BaseModel)


class RequestOptions(TypedDict, total=False):
    """Per-request transport overrides accepted by :meth:`raw_request`.

    ``retry`` overrides the retry-safety classification: ``True`` retries a
    ``429``, a ``5xx`` and a transport failure; ``"rate_limited"`` retries only
    a retryable ``429``, which the server returns before it runs the request.
    """

    max_retries: int
    retry: bool | Literal["rate_limited"]
    retry_budget_ms: float
    commit_wait_ms: float
    timeout: float
    headers: Mapping[str, str]


def _read_options(options: RequestOptions | None = None) -> RequestOptions:
    """Mark a semantically read-only POST as retry-safe unless explicitly disabled."""
    return {"retry": True, **(options or {})}


# A claim holds its request open for up to its wait, so the request's own
# deadline is that wait plus this margin, in seconds. The client's default
# deadline would end an idle claim early with an error, and the server then
# holds the abandoned claim until it sees the disconnect: it can take a turn
# that no worker receives.
_CLAIM_DEADLINE_MARGIN_S = 15.0


def _claim_options(wait_ms: int) -> RequestOptions:
    """The transport options of a claim: never retried, and a deadline that
    outlasts the wait it asks for (an immediate claim keeps the client's)."""
    options: RequestOptions = {"retry": False}
    if wait_ms > 0:
        options["timeout"] = wait_ms / 1000 + _CLAIM_DEADLINE_MARGIN_S
    return options


class LbbError(RuntimeError):
    """Raised when the server responds with a non-2xx status."""

    def __init__(
        self, status_code: int, body: str, error: Mapping[str, Any] | None = None
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.error = dict(error or {})
        self.type = self.error.get("type")
        self.code = self.error.get("code")
        self.param = self.error.get("param")
        self.request_id = self.error.get("request_id")
        self.doc_url = self.error.get("doc_url")
        self.retryable = self.error.get("retryable")
        self.retry_after_seconds = self.error.get("retry_after_seconds")
        # When a spent budget lets the call run again (Unix milliseconds), as
        # ``429 model_budget_exceeded`` or ``429 workflow_budget_exceeded`` names it.
        self.retry_at_ms = self.error.get("retry_at_ms")
        self.endpoint_hint = _endpoint_migration_hint(self.code)
        # Per-item reasons for a refusal, e.g. ``conflicts`` of ``starter_conflict``.
        self.details = self.error.get("details")
        super().__init__(
            self.error.get("message") or f"Little Big Brain {status_code}: {body}"
        )


_TRANSPORT_FAILURE = "_lbb_transport_failure"


def _mark_transport_failure(error: BaseException) -> None:
    """Mark an error of a request to LBB that got no answer (the connection
    failed, or the request timed out). A workflow worker reads the mark: LBB
    was not there, so the turn waits."""
    try:
        setattr(error, _TRANSPORT_FAILURE, True)
    except AttributeError:  # pragma: no cover - an error with __slots__
        pass


def _is_transport_failure(error: BaseException) -> bool:
    """Whether a request to LBB failed with no answer (:func:`_mark_transport_failure`)."""
    return getattr(error, _TRANSPORT_FAILURE, False) is True


class LbbCapabilityError(RuntimeError):
    """Raised when the server cannot supply a required additive capability."""

    def __init__(self, capability: str) -> None:
        self.capability = capability
        super().__init__(
            f"Little Big Brain server does not advertise {capability}; "
            "upgrade the server before using this SDK method"
        )


def _endpoint_migration_hint(code: str | None) -> str | None:
    if code in ("stack_endpoint_required", "environment_endpoint_required"):
        return "Copy endpoint_url from the environment's Connect page and use it as base_url."
    if code in ("stack_endpoint_mismatch", "environment_endpoint_mismatch"):
        return "Use the endpoint_url and API key from the same environment."
    return None


@dataclass(frozen=True)
class RawLbbResponse:
    data: Any
    status_code: int
    request_id: str | None
    version: str | None
    headers: httpx.Headers
    attempts: int
    retry_count: int
    elapsed_ms: float

    def model(self, model_cls: type[ModelT]) -> ModelT:
        """Validate this response's JSON payload as a generated Pydantic model."""
        return _parse_model(model_cls, self.data)


@dataclass(frozen=True)
class RetryEvent:
    """Passed to a client's ``on_retry`` callback immediately before each backoff
    sleep, so callers can observe the backpressure the retry loop is absorbing —
    the visibility the ergonomic methods (``commit``, ``search``, …) otherwise
    hide by returning only ``.data``. Fires once per retry; sum ``delay_seconds``
    for the total wait, and read the final :attr:`RawLbbResponse.attempts` for the
    count.
    """

    method: str
    path: str
    #: 1-based number of the attempt that just failed and triggered this retry.
    attempt: int
    #: HTTP status of the failed attempt, or ``None`` for a transport error.
    status_code: int | None
    #: Parsed ``error.code`` of the failed attempt, when the body carried one.
    error_code: str | None
    #: The backoff (seconds) about to be slept — Retry-After header, the server's
    #: body ``retry_after_seconds`` hint, or full-jitter exponential backoff.
    delay_seconds: float
    #: Inclusive wall-clock elapsed (ms) across attempts and waits so far.
    elapsed_ms: float


@dataclass(frozen=True)
class ListPage(Generic[RowT]):
    """Typed view of LBB's unified list envelope.

    The server returns ``{object, data, has_more, next_cursor, snapshot,
    total_count}`` for browsable collections. Existing SDK methods keep
    returning that envelope as a dict; ``*_page`` helpers return this wrapper
    with each row validated as a generated Pydantic model.
    """

    object: str
    data: list[RowT]
    has_more: bool
    next_cursor: str | None
    snapshot: models.SnapshotView
    total_count: int

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], row_model: type[RowT]
    ) -> ListPage[RowT]:
        return cls(
            object=str(payload.get("object", "list")),
            data=[_parse_model(row_model, row) for row in payload.get("data", [])],
            has_more=bool(payload.get("has_more", False)),
            next_cursor=payload.get("next_cursor"),
            snapshot=_parse_model(models.SnapshotView, payload["snapshot"]),
            total_count=int(payload.get("total_count", len(payload.get("data", [])))),
        )

    def __iter__(self) -> Iterator[RowT]:
        return iter(self.data)


@dataclass(frozen=True)
class SparqlResults:
    """Parsed SPARQL 1.1 Query Results, returned by :meth:`LbbClient.sparql`.

    Wraps the standard results document (``{"head": {"vars": …}, "results":
    {"bindings": …}}`` for SELECT, ``{"head": …, "boolean": …}`` for ASK) so the
    caller never has to parse the engine's serialized JSON by hand.

    - :attr:`vars` — the projected variable names (the result ``head``).
    - :attr:`boolean` — the ASK answer, or ``None`` for a SELECT.
    - :attr:`bindings` — the raw typed bindings: each row maps a variable to a
      ``{"type", "value", "datatype"/"xml:lang"}`` term object (unbound
      variables are omitted, per the spec).
    - :meth:`rows` — the bindings flattened to plain ``{var: lexical_value}``
      dicts, the form most callers want. Iterating a ``SparqlResults`` yields
      these rows.
    - :attr:`row_page` — the server's pagination envelope (``returned``,
      ``total``, ``has_more``, ``next_offset``), when present.
    - :attr:`next_cursor` — pass to ``sparql(query, cursor=...)`` to continue the
      same snapshot; start with ``cursor=""`` and an indexed ordered LIMIT.
    - :attr:`snapshot` — served watermark and current head metadata, when present.
    - :attr:`profile` — what the server measured for the request (timings,
      reads, plan counters, the join order with estimates), when the call
      passed ``profile=True``.
    - :attr:`search` — how the search by meaning in the query ran (the plan,
      the hits asked for and bound, ``complete``, the lag of the vectors),
      when the query holds a ``search:similarTo`` triple.
    - :attr:`trace_id` — the eval trace the server recorded, when the call
      passed ``request``. Label the rows with ``evals.label(trace_id, …)``.
    """

    vars: list[str]
    bindings: list[dict[str, Any]]
    boolean: bool | None
    row_page: dict[str, Any] | None
    next_cursor: str | None = None
    snapshot: dict[str, Any] | None = None
    profile: dict[str, Any] | None = None
    search: dict[str, Any] | None = None
    trace_id: str | None = None

    @classmethod
    def from_results_json(
        cls,
        doc: Mapping[str, Any],
        row_page: Mapping[str, Any] | None = None,
        *,
        next_cursor: str | None = None,
        snapshot: Mapping[str, Any] | None = None,
        profile: Mapping[str, Any] | None = None,
        search: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> SparqlResults:
        """Build from a parsed SPARQL Results JSON document."""
        head = doc.get("head") or {}
        variables = list(head.get("vars") or [])
        page = dict(row_page) if row_page is not None else None
        retained = dict(snapshot) if snapshot is not None else None
        measured = dict(profile) if profile is not None else None
        searched = dict(search) if search is not None else None
        if "boolean" in doc:
            return cls(
                vars=variables,
                bindings=[],
                boolean=bool(doc["boolean"]),
                row_page=page,
                next_cursor=next_cursor,
                snapshot=retained,
                profile=measured,
                search=searched,
                trace_id=trace_id,
            )
        results = doc.get("results") or {}
        bindings = [dict(binding) for binding in results.get("bindings") or []]
        return cls(
            vars=variables,
            bindings=bindings,
            boolean=None,
            row_page=page,
            next_cursor=next_cursor,
            snapshot=retained,
            profile=measured,
            search=searched,
            trace_id=trace_id,
        )

    @classmethod
    def from_envelope(cls, envelope: Mapping[str, Any]) -> SparqlResults:
        """Build from the ``/v1/query/sparql-text`` envelope.

        That route carries the results document as a JSON *string* in
        ``results`` plus a sibling ``row_page``; this unwraps both.
        """
        raw = envelope.get("results")
        doc = json.loads(raw) if isinstance(raw, str) else (raw or {})
        return cls.from_results_json(
            doc,
            row_page=envelope.get("row_page"),
            next_cursor=envelope.get("next_cursor"),
            snapshot=envelope.get("snapshot"),
            profile=envelope.get("profile"),
            search=envelope.get("search"),
            trace_id=envelope.get("trace_id"),
        )

    def rows(self) -> list[dict[str, Any]]:
        """The bindings as plain ``{variable: lexical_value}`` dicts."""
        return [
            {name: term.get("value") for name, term in binding.items()}
            for binding in self.bindings
        ]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows())

    def __len__(self) -> int:
        return len(self.bindings)


@dataclass(frozen=True)
class QueryAskResult:
    """What ``query.ask`` returns: the answer, the query that holds it, and its rows.

    - :attr:`answer` — the answer in plain words. ``None`` when the loop
      stopped before it answered (``error`` says why; ``rows`` then hold the
      best rows it read), and for ``mode="route"``.
    - :attr:`citations` — the IRIs the answer names. Each one appeared in the
      rows the loop read.
    - :attr:`chart` — how to draw :attr:`rows`: ``kind`` (``bar``, ``line``,
      ``scatter`` or ``table``) and the columns ``x``, ``y`` and ``series``.
      The server checked the hint against the rows: the columns exist, and
      ``y`` holds numbers for ``bar`` and ``line`` (``x`` and ``y`` for
      ``scatter``). ``title``, ``x_label`` and ``y_label``, when present, are
      plain words for the reader. ``None`` when the rows make no chart.
    - :attr:`steps` — the tool calls of the loop, in order (``n``, ``tool``,
      ``input``, ``ok``, ``rows``, ``error``, ``ms``).
    - :attr:`route` — the kind of question (``kind``), who chose it (``by``),
      and how sure the choice is (``confidence``).
    - :attr:`query` — the query whose rows hold the answer (``sparql``,
      ``entailment``, ``as_of_commit_seq``). For a comparison, the query at
      the later point. ``None`` for ``mode="route"``, and when no query
      answers the question.
    - :attr:`rationale` — one sentence: which rows answer the question, or
      why the loop stopped. For ``mode="route"``, who chose the route.
    - :attr:`rows` — the rows of :attr:`query` as ``{variable:
      lexical_value}`` dicts. Empty for a comparison and for ``mode="route"``.
    - :attr:`vars` — the projected variables.
    - :attr:`boolean` — the answer of an ``ASK`` query, ``None`` for a ``SELECT``.
    - :attr:`snapshot` — the snapshot the rows were read from, when the server
      names it.
    - :attr:`error` — why the loop stopped before it answered.
    - :attr:`trace_id` — the eval trace of the rows; label them with
      ``evals.label``.
    - :attr:`linked` — the names of the question the server linked to
      entities (``text``, ``iri``, ``label``, ``class``, ``score``, ``by``),
      for a "Did you mean …?"; empty when nothing linked.
    - :attr:`anchors` — what the server read about each anchored IRI
      (``iri``, ``found``, ``label``, ``types``, ``note``).
    - :attr:`history` — where a history answer read the graph: the date
      (``as_of_date``), its commit (``as_of_commit_seq``) and how the loop
      found it (``resolved_by``). For a comparison (``compare`` is ``True``):
      the rows ``added`` and ``removed``, and with a ``key`` the entities
      ``changed``, with ``totals``. ``None`` for other questions.
    - :attr:`response` — the whole ``POST /v1/query/ask`` response.
    """

    route: dict[str, Any]
    query: dict[str, Any] | None
    rationale: str
    rows: list[dict[str, Any]]
    vars: list[str]
    boolean: bool | None
    snapshot: dict[str, Any] | None
    error: str | None
    trace_id: str | None
    response: dict[str, Any]
    linked: list[dict[str, Any]] = dataclass_field(default_factory=list)
    anchors: list[dict[str, Any]] = dataclass_field(default_factory=list)
    history: dict[str, Any] | None = None
    answer: str | None = None
    citations: list[str] = dataclass_field(default_factory=list)
    steps: list[dict[str, Any]] = dataclass_field(default_factory=list)
    chart: dict[str, Any] | None = None

    @classmethod
    def from_response(cls, response: Mapping[str, Any]) -> QueryAskResult:
        """Build from a ``POST /v1/query/ask`` response."""
        result = response.get("result")
        parsed = (
            SparqlResults.from_envelope(result) if isinstance(result, Mapping) else None
        )
        query = response.get("query")
        answer = response.get("answer")
        answer = answer if isinstance(answer, Mapping) else None
        return cls(
            route=dict(response.get("route") or {}),
            query=dict(query) if isinstance(query, Mapping) else None,
            rationale=str(response.get("rationale") or ""),
            rows=parsed.rows() if parsed is not None else [],
            vars=list(parsed.vars) if parsed is not None else [],
            boolean=parsed.boolean if parsed is not None else None,
            snapshot=parsed.snapshot if parsed is not None else None,
            error=response.get("error"),
            trace_id=result.get("trace_id") if isinstance(result, Mapping) else None,
            response=dict(response),
            linked=[dict(link) for link in response.get("linked") or []],
            anchors=[dict(anchor) for anchor in response.get("anchors") or []],
            history=(
                dict(response["history"])
                if isinstance(response.get("history"), Mapping)
                else None
            ),
            answer=str(answer["text"]) if answer is not None else None,
            citations=[str(iri) for iri in (answer or {}).get("citations") or []],
            steps=[dict(step) for step in response.get("steps") or []],
            chart=(
                dict(answer["chart"])
                if answer is not None and isinstance(answer.get("chart"), Mapping)
                else None
            ),
        )


#: The generated model of one event of a streamed question.
QueryAskEventModel = (
    models.QueryRewriteEventGrounding
    | models.QueryRewriteEventRoute
    | models.QueryRewriteEventStep
    | models.QueryRewriteEventAnswer
    | models.QueryRewriteEventDone
    | models.QueryRewriteEventError
)


@dataclass(frozen=True)
class QueryAskStreamEvent:
    """One event of ``query.ask_stream``.

    - :attr:`event` — the step: ``grounding``, ``route``, a ``step`` per tool
      call of the loop, ``answer``, and last ``done``. A second ``route``
      comes before ``answer`` when the loop chose another route.
      ``mode="route"`` sends ``grounding``, ``route`` and ``done``.
    - :attr:`data` — the event's JSON object as a dict. The ``data`` of
      ``done`` is the whole ``POST /v1/query/ask`` response.
      ``QueryAskResult.from_response(event.data)`` parses it as
      ``query.ask`` does.

    The stream raises an ``error`` event as :class:`LbbError`; it never
    yields one.
    """

    event: str
    data: dict[str, Any]

    def model(self) -> QueryAskEventModel:
        """Validate the event as its generated model, for example
        ``models.QueryRewriteEventRoute``."""
        return models.QueryRewriteEvent.model_validate(
            {"event": self.event, "data": self.data}
        ).root


def _coerce_body(body: Body | None) -> Any:
    if body is None:
        return None
    if isinstance(body, BaseModel):
        # The wire names: a field such as ``schema_`` or ``class_`` is sent
        # under its alias (``schema``, ``class``).
        return body.model_dump(
            mode="json", by_alias=True, exclude=_unset_optional_fields(body) or None
        )
    dump = getattr(body, "model_dump", None)
    if callable(dump):
        return dump(mode="json", by_alias=True)
    return body


def _unset_optional_fields(value: Any) -> dict[Any, Any]:
    """The ``model_dump`` exclude spec for every ``None`` optional field in ``value``.

    The generated models declare an omitted field as ``X | None = None``, but
    the server decodes many of them as ``#[serde(default)] Vec<_>`` or
    ``bool``, which reject an explicit ``null`` (HTTP 400). No server field
    gives ``null`` a meaning apart from absence, so these fields are left off
    the wire. A required field keeps an explicit ``None``: a required JSON value
    such as ``WorkflowSignalRequest.value`` accepts ``null`` and rejects absence.
    """
    if isinstance(value, RootModel):
        return _unset_optional_fields(value.root)
    if isinstance(value, BaseModel):
        spec: dict[Any, Any] = {}
        for name, field in type(value).model_fields.items():
            item = getattr(value, name)
            if item is None:
                if not field.is_required():
                    spec[name] = True
            elif nested := _unset_optional_fields(item):
                spec[name] = nested
        return spec
    if isinstance(value, (list, tuple)):
        return {
            i: s for i, item in enumerate(value) if (s := _unset_optional_fields(item))
        }
    if isinstance(value, Mapping):
        return {
            k: s for k, item in value.items() if (s := _unset_optional_fields(item))
        }
    return {}


# --- graphs that store RDF -----------------------------------------------------
#
# Every new graph is RDF-native. The server refuses two record routes there
# with ``400 rdf_native_graph``: a commit without ``replace_owned`` and a
# retract of whole entities. The client sends the same facts in the form the
# graph accepts, so ``commit``, ``commit_dry_run``, ``facts.create`` and
# ``retract`` work on both kinds of graph:
#
# - A commit becomes an owned commit that owns nothing: ``replace_owned`` with
#   one subject and no relations or properties. The commit removes no link or
#   field that it does not name. It replaces only what a commit on a graph of
#   records replaces too: the other values of a field it sets (whoever wrote
#   them), the label of a record it names, the target of a relation that keeps
#   one target and, with ``property_merge="replace"``, the other fields of the
#   records it names. A record left with no field and no link by such a
#   replacement loses its type and label. History stays readable.
# - Confidence and valid time live on a link's evidence. A link without
#   evidence would lose them, so such a commit is refused before it is sent.
# - A retract of entities becomes ``replace_owned.retract_entities``, only when
#   the caller asks for ``purge_entity_properties``. That removes the whole
#   record, so it is never done silently.
# - What the graph cannot take stays refused, with a message that names what to
#   do instead: client-computed vectors (``entity_embeddings``) and
#   ``preconditions``.

_RDF_NATIVE_GRAPH: Final = "rdf_native_graph"
_RDF_NATIVE_DOC_URL: Final = (
    "https://docs.littlebigbrain.com/sdks/errors/#rdf_native_graph"
)
_EMBEDDINGS_MESSAGE: Final = (
    "entity_embeddings are not accepted on this graph. A new graph stores RDF "
    "statements, and the platform embeds text with a managed model, so a caller "
    "cannot write its own vectors. Declare an embedding on a class "
    "(embeddings.declare, POST /v1/embeddings). Then search with POST /v1/search "
    "or a SPARQL search:similarTo pattern. Nothing was written."
)
_PRECONDITIONS_MESSAGE: Final = (
    "preconditions are not accepted on this graph. A new graph stores RDF "
    "statements, and its commits do not check a head sequence, an ontology "
    "version or a snapshot token. Send the commit without preconditions. "
    "Nothing was written."
)
_EMPTY_COMMIT_MESSAGE: Final = (
    "this commit has no triplet and no entity_properties row to write on this "
    "graph. Nothing was written."
)
_IMPORT_JOB_MESSAGE: Final = (
    "an NDJSON import job is not available on this graph. A new graph stores RDF "
    "statements, and an import job commits JSON records, so it would fail at its "
    "first commit. Load RDF with import_rdf (POST /v1/graph/import/rdf), or add "
    "records with commit, which adds facts on this graph. Nothing was uploaded."
)
# A commit no graph can accept, sent as a dry run to learn the kind of graph. A
# graph that stores RDF refuses it with ``rdf_native_graph`` before it reads the
# ontology; a graph of records answers that the type is unknown. Nothing is
# written either way.
_NATIVE_PROBE_BODY: Final = {
    "triplets": [
        {
            "source": {"type": "Probe", "name": "probe"},
            "relation": "PROBE",
            "target": {"type": "Probe", "name": "probe"},
        }
    ]
}
_ENTITY_RETRACT_MESSAGE: Final = (
    "retract of entities needs purge_entity_properties=True on this graph. A new "
    "graph stores RDF statements, so a record has no state of links only: "
    "retracting it removes all of its statements (links, field values, type and "
    "label). A record that is left with no link and no field because of it loses "
    "its type and label too. History stays readable with as_of_commit_seq. Set "
    "purge_entity_properties to remove whole records, or retract exact links with "
    "edges. Nothing was removed."
)
# Entities one ``replace_owned`` names at most (the server's limit).
_MAX_RETRACT_ENTITIES: Final = 1000
_TOO_MANY_ENTITIES_MESSAGE: Final = (
    f"retract of entities names more than {_MAX_RETRACT_ENTITIES} records. On this "
    f"graph the records go in one commit, which takes at most {_MAX_RETRACT_ENTITIES}. "
    "Retract them in batches of that size. Nothing was removed."
)


def _is_rdf_native_refusal(error: BaseException) -> bool:
    """Whether ``error`` is the refusal of a record route by an RDF-native graph."""
    return isinstance(error, LbbError) and error.code == _RDF_NATIVE_GRAPH


def _rdf_native_error(message: str, cause: LbbError | None = None) -> LbbError:
    """A refusal the client raises itself, in the shape the server sends. After a
    server refusal (``cause``), the request id of that refusal is kept."""
    payload = {
        "type": "invalid_request_error",
        "code": _RDF_NATIVE_GRAPH,
        "message": message,
        "param": None,
        "request_id": cause.request_id if cause is not None else None,
        "doc_url": _RDF_NATIVE_DOC_URL,
    }
    return LbbError(400, json.dumps({"error": payload}), payload)


def _daily_activity_params(
    month: str | None, only_graph: str | None, only_namespace: str | None
) -> dict[str, str] | None:
    params = {
        key: value
        for key, value in (
            ("month", month),
            ("only_graph", only_graph),
            ("only_namespace", only_namespace),
        )
        if value is not None
    }
    return params or None


def _first_subject(body: Mapping[str, Any]) -> dict[str, Any] | None:
    """The record the first fact of a commit is about."""
    triplets = body.get("triplets") or []
    if triplets:
        return dict(triplets[0]["source"])
    rows = body.get("entity_properties") or []
    if not rows:
        return None
    row = rows[0]
    entity_id = row.get("entity_id")
    key = f"{ENTITY_ID_KEY_SENTINEL}{entity_id}" if entity_id else row.get("key")
    subject: dict[str, Any] = {"type": row["type"], "name": row["name"]}
    if key is not None:
        subject["key"] = key
    return subject


def _has_evidence(triplet: Mapping[str, Any]) -> bool:
    """Whether a triplet carries evidence: a string, or an object with a ``text``.
    The server stores nothing of a link's confidence or valid time without it."""
    evidence = triplet.get("evidence")
    if isinstance(evidence, str):
        return True
    return isinstance(evidence, Mapping) and isinstance(evidence.get("text"), str)


def _lost_without_evidence(triplet: Mapping[str, Any], observed_at: bool) -> list[str]:
    """What a triplet without evidence would lose, as words; empty when nothing."""
    lost: list[str] = []
    confidence = triplet.get("confidence")
    if confidence is not None and confidence != 1:
        lost.append("confidence")
    valid = triplet.get("valid_time")
    if isinstance(valid, Mapping) and any(value is not None for value in valid.values()):
        lost.append("valid_time")
    elif observed_at:
        lost.append("the valid-time start from observed_at")
    return lost


def _dropped_fields_message(body: Mapping[str, Any]) -> str | None:
    """The words of the refusal when some link would lose its confidence or valid
    time, else ``None``. Only a link with evidence keeps them on this graph."""
    observed_at = bool(str(body.get("observed_at") or "").strip())
    offenders: list[str] = []
    count = 0
    for index, triplet in enumerate(body.get("triplets") or []):
        if _has_evidence(triplet):
            continue
        lost = _lost_without_evidence(triplet, observed_at)
        if not lost:
            continue
        count += 1
        if len(offenders) < 3:
            source, target = triplet["source"], triplet["target"]
            offenders.append(
                f'triplets[{index}] ({source["type"]} "{source["name"]}" '
                f'{triplet["relation"]} {target["type"]} "{target["name"]}": '
                f'{", ".join(lost)})'
            )
    if not count:
        return None
    plural = "" if count == 1 else "s"
    return (
        f"{count} link{plural} of this commit carry confidence or valid time and no "
        "evidence, and this graph would store none of it. A graph that stores RDF "
        "statements keeps confidence and valid time on the evidence of a link (the "
        "observed_at start too). Put the reason for each link in evidence, or leave "
        f"confidence and valid time out. First: {'; '.join(offenders)}. "
        "Nothing was written."
    )


def _owned_form_refusal(body: Mapping[str, Any]) -> str | None:
    """Why the commit ``body`` cannot go to an RDF-native graph, as words; ``None``
    when it can. The client sends nothing for such a body."""
    if body.get("entity_embeddings"):
        return _EMBEDDINGS_MESSAGE
    if body.get("preconditions"):
        return _PRECONDITIONS_MESSAGE
    if _first_subject(body) is None:
        return _EMPTY_COMMIT_MESSAGE
    return _dropped_fields_message(body)


def _owned_form_of_commit(
    body: Mapping[str, Any], cause: LbbError | None = None
) -> dict[str, Any]:
    """The commit ``body`` in the form an RDF-native graph accepts: the same facts
    with a ``replace_owned`` that owns nothing. Raises the refusal for what the
    graph cannot take, before anything is sent."""
    refusal = _owned_form_refusal(body)
    if refusal is not None:
        raise _rdf_native_error(refusal, cause)
    subject = _first_subject(body)
    return {
        **body,
        "replace_owned": {"subjects": [subject], "relations": [], "properties": []},
    }


def _native_retract_refusal(body: Mapping[str, Any]) -> str | None:
    """Why the retract ``body`` cannot go to an RDF-native graph, as words; ``None``
    when it can. Both conditions are known before a request."""
    if not body.get("purge_entity_properties"):
        return _ENTITY_RETRACT_MESSAGE
    if len(body.get("entities") or []) > _MAX_RETRACT_ENTITIES:
        return _TOO_MANY_ENTITIES_MESSAGE
    return None


def _native_retract_plan(
    body: Mapping[str, Any], cause: LbbError | None = None
) -> tuple[list[Any], dict[str, Any]]:
    """The exact edges to retract and the commit that removes the entities of
    ``body`` on an RDF-native graph, or the refusal."""
    refusal = _native_retract_refusal(body)
    if refusal is not None:
        raise _rdf_native_error(refusal, cause)
    commit = {
        "replace_owned": {
            "subjects": [],
            "relations": [],
            "properties": [],
            "retract_entities": list(body.get("entities") or []),
        }
    }
    return list(body.get("edges") or []), commit


def _native_retract_response(
    edges: Mapping[str, Any] | None, committed: Mapping[str, Any]
) -> dict[str, Any]:
    """The retract response for a plan: the edges' answer and the commit's."""
    owned = committed.get("owned") or {}
    removed = owned.get("entities_retracted", 0)
    edge_ids = (edges or {}).get("edge_event_ids") or []
    response: dict[str, Any] = {
        "commit_seq": committed["commit_seq"],
        "visibility_token": committed["visibility_token"],
        "retracted_edges": (edges or {}).get("retracted_edges", 0)
        + owned.get("edges_retracted", 0),
        "retracted_entities": removed,
        "purged_entities": removed,
    }
    if edge_ids:
        response["edge_event_ids"] = list(edge_ids)
    if committed.get("no_op") and (edges is None or edges.get("no_op")):
        response["no_op"] = True
    if committed.get("replayed") and (edges is None or edges.get("idempotent_replay")):
        response["idempotent_replay"] = True
    return response


class _Step(NamedTuple):
    """One request of a flow: what a transport sends and answers back."""

    method: str
    path: str
    params: Mapping[str, Any] | None
    body: Any
    idempotency_key: str | None
    model: type[BaseModel] | None = None


def _parse_model(model_cls: type[ModelT], data: Any) -> ModelT:
    return model_cls.model_validate(data)


def _first_pattern_variable(patterns: Sequence[Mapping[str, Any]]) -> str:
    for pattern in patterns:
        subject = pattern.get("subject") or {}
        subject_var = subject.get("var") if isinstance(subject, Mapping) else None
        if isinstance(subject_var, str):
            return subject_var
        obj = pattern.get("object") or {}
        object_var = obj.get("var") if isinstance(obj, Mapping) else None
        if isinstance(object_var, str):
            return object_var
    return "entity"


def _attribute_filter_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"bool": value}
    if isinstance(value, int):
        return {"i64": value}
    if isinstance(value, float):
        return {"f64": value}
    if isinstance(value, str):
        return {"str": value}
    if isinstance(value, Mapping):
        if "date_time" in value:
            return {"date_time": value["date_time"]}
        if "dateTime" in value:
            return {"date_time": value["dateTime"]}
        if "entity" in value:
            return {"entity": value["entity"]}
    raise TypeError(f"unsupported attribute filter value: {value!r}")


def _attribute_filter(where: Mapping[str, Any], default_var: str) -> dict[str, Any]:
    return {
        "compare": {
            "op": where.get("op", "eq"),
            "left": {
                "property": {
                    "var": where.get("var", default_var),
                    "field": where["field"],
                }
            },
            "right": {"value": _attribute_filter_value(where["value"])},
        }
    }


def _retry_after_header_seconds(value: str | None) -> int | float | None:
    """A ``Retry-After`` header in seconds, uncapped, or ``None`` when it is
    absent or unparseable. An HTTP date counts from now."""
    if not value:
        return None
    seconds = _parse_retry_after_header(value, None)
    if seconds is None:
        return None
    seconds = max(0.0, seconds)
    return int(seconds) if seconds.is_integer() else seconds


def _parse_error(
    status_code: int,
    body: str,
    request_id: str | None,
    retry_after: str | None = None,
) -> LbbError:
    """The :class:`LbbError` for a failed response.

    It reads the data plane's envelope ``{"error": {"code", "message", …}}``
    and the integrations API's ``{"ok": false, "error", "code", "details"}``.
    ``retry_after_seconds`` comes from the body's hint, else from the
    ``Retry-After`` header.
    """
    header_seconds = _retry_after_header_seconds(retry_after)
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        parsed = {}
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(error, str) and isinstance(parsed, dict):
        details = parsed.get("details")
        return LbbError(
            status_code,
            body,
            {
                "code": parsed.get("code") if isinstance(parsed.get("code"), str) else None,
                "message": error,
                "request_id": request_id,
                "retry_after_seconds": header_seconds,
                "details": details if isinstance(details, dict) else None,
            },
        )
    if isinstance(error, dict):
        if error.get("request_id") is None:
            error = {**error, "request_id": request_id}
        if error.get("retry_after_seconds") is None and header_seconds is not None:
            error = {**error, "retry_after_seconds": header_seconds}
        return LbbError(status_code, body, error)
    fallback: dict[str, Any] = {
        "type": "api_error",
        "code": "unstructured_error",
        "message": body or f"Little Big Brain {status_code}",
        "request_id": request_id,
    }
    if header_seconds is not None:
        fallback["retry_after_seconds"] = header_seconds
    return LbbError(status_code, body, fallback)


def _decode_response_data(response: httpx.Response) -> Any:
    content_type = response.headers.get("content-type", "").lower()
    if "application/x-ndjson" in content_type:
        # JSON lines: a list of the lines' values; an empty body is an empty list.
        return [json.loads(line) for line in response.text.splitlines() if line.strip()]
    if not response.content:
        return None
    if any(
        rdf_type in content_type
        for rdf_type in (
            "text/turtle",
            "application/n-triples",
            "application/trig",
            "application/n-quads",
        )
    ):
        return response.text
    return response.json()


def _retryable(status_code: int) -> bool:
    # A 429 or any 5xx is retryable by status alone. A naked LB `502/503/504`
    # with an HTML body (no parseable error envelope) is a transient
    # server_busy-equivalent and is retried here just like a typed overload.
    return status_code == 429 or status_code >= 500


def _retry_allowed(method: str, idempotency_key: str | None) -> bool:
    return method.upper() in {"GET", "HEAD", "OPTIONS"} or idempotency_key is not None


def _retries_transport_error(retry: bool | str) -> bool:
    """Whether a request's ``retry`` classification covers a transport failure.
    ``"rate_limited"`` does not: the request may have run on the server."""
    return retry != "rate_limited" and bool(retry)


def _retries_status(retry: bool | str, status_code: int) -> bool:
    """Whether a request's ``retry`` classification covers a retryable status.
    ``"rate_limited"`` covers only ``429``."""
    if retry == "rate_limited":
        return status_code == 429
    return bool(retry)


def _error_body_field(response: httpx.Response, name: str) -> Any:
    """Read ``error.<name>`` from a JSON error body, or ``None`` when the body is
    absent, naked (a bare LB 5xx), or not an error envelope. The integrations
    API's ``{"ok": false, "error": "…", "code": …}`` holds its fields at the
    top level."""
    try:
        parsed = json.loads(response.text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(error, dict):
        return error.get(name)
    if isinstance(error, str) and isinstance(parsed, dict):
        return parsed.get(name)
    return None


def _body_marks_terminal(response: httpx.Response) -> bool:
    """True iff the server explicitly marked this error non-retryable in the body
    (``error.retryable == false``) — a durable rejection (e.g. an exhausted quota)
    the client must surface immediately instead of spending its retry budget."""
    return _error_body_field(response, "retryable") is False


def _jittered_backoff(base_delay: float, attempt: int) -> float:
    """Full-jitter exponential backoff: ``uniform(0, base * 2**attempt)``, capped.

    Replaces the old linear ``base * (attempt + 1)`` so many clients recovering
    from one outage do not retry in lockstep (a thundering herd that re-triggers
    the overload).
    """
    ceiling = min(max(0.0, base_delay) * (2**attempt), _RETRY_DELAY_CAP_SECONDS)
    return random.uniform(0.0, ceiling)


def _jitter_above_floor(floor: float) -> float:
    """Use a server hint as a floor and add bounded full jitter above it:
    ``uniform(floor, 2 * floor)``, never above the 60 s cap. A constant
    ``Retry-After: 1`` would otherwise make every client retry in lockstep."""
    return min(floor + random.uniform(0.0, floor), _RETRY_DELAY_CAP_SECONDS)


def _rfc3339(value: str | datetime | None) -> str | None:
    """A time parameter: a ``datetime`` in RFC 3339, a string as it is."""
    return value.isoformat() if isinstance(value, datetime) else value


def _parse_retry_after_header(value: str, now: datetime | None) -> float | None:
    """Parse a Retry-After delta-seconds or HTTP-date value into seconds (may be
    negative for a past date; ``None`` when unparseable)."""
    try:
        return float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return (retry_at - (now or datetime.now(timezone.utc))).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None


def _retry_delay_seconds(
    response: httpx.Response,
    base_delay: float,
    attempt: int,
    *,
    now: datetime | None = None,
) -> float:
    """The backoff before the next attempt, in seconds:

    1. the ``Retry-After`` header (delta-seconds or HTTP-date) as a floor, with
       bounded full jitter above it (``uniform(ra, 2 * ra)``), capped at 60s;
    2. else the server's own body hint ``error.retry_after_seconds`` (the server
       advertises this even on the rare path where the header is absent), used
       the same way;
    3. else full-jitter exponential backoff (see :func:`_jittered_backoff`).
    """
    value = response.headers.get("retry-after")
    if value:
        seconds = _parse_retry_after_header(value, now)
        if seconds is not None and seconds >= 0:
            return _jitter_above_floor(min(seconds, _RETRY_DELAY_CAP_SECONDS))
    body_hint = _error_body_field(response, "retry_after_seconds")
    if (
        isinstance(body_hint, (int, float))
        and not isinstance(body_hint, bool)
        and body_hint >= 0
    ):
        return _jitter_above_floor(min(float(body_hint), _RETRY_DELAY_CAP_SECONDS))
    return _jittered_backoff(base_delay, attempt)


def _is_commit_in_progress(response: httpx.Response) -> bool:
    """``429 commit_in_progress``: the commit runs on, and the same request with
    the same ``Idempotency-Key`` finds it."""
    return (
        response.status_code == 429
        and _error_body_field(response, "code") == "commit_in_progress"
    )


def _commit_in_progress_delay_seconds(
    response: httpx.Response, *, now: datetime | None = None
) -> float:
    """The wait before the same commit goes again, in seconds: the ``Retry-After``
    header, else the body's ``retry_after_seconds``, else 2 s, plus up to a
    quarter of it as jitter. The server's hint is the floor: the commit runs on,
    and a shorter wait only asks again before it can have ended."""
    floor = _COMMIT_IN_PROGRESS_DEFAULT_SECONDS
    value = response.headers.get("retry-after")
    seconds = _parse_retry_after_header(value, now) if value else None
    body_hint = _error_body_field(response, "retry_after_seconds")
    if seconds is not None and seconds >= 0:
        floor = min(seconds, _RETRY_DELAY_CAP_SECONDS)
    elif (
        isinstance(body_hint, (int, float))
        and not isinstance(body_hint, bool)
        and body_hint >= 0
    ):
        floor = min(float(body_hint), _RETRY_DELAY_CAP_SECONDS)
    return floor + random.uniform(0.0, floor * 0.25)


def _raw_response(
    response: httpx.Response,
    *,
    attempts: int = 1,
    elapsed_ms: float = 0.0,
    binary: bool = False,
) -> RawLbbResponse:
    """The response as a :class:`RawLbbResponse`. ``binary`` keeps a 2xx body
    as bytes, whatever its content type (a file's content)."""
    request_id = response.headers.get("x-request-id")
    if response.status_code // 100 != 2:
        raise _parse_error(
            response.status_code,
            response.text.strip(),
            request_id,
            response.headers.get("retry-after"),
        )
    try:
        data = response.content if binary else _decode_response_data(response)
    except ValueError as error:
        request = f" (request {request_id})" if request_id else ""
        raise ValueError(
            f"Little Big Brain returned invalid JSON with HTTP {response.status_code}{request}"
        ) from error
    return RawLbbResponse(
        data=data,
        status_code=response.status_code,
        request_id=request_id,
        version=response.headers.get("lbb-version"),
        headers=response.headers,
        attempts=attempts,
        retry_count=max(0, attempts - 1),
        elapsed_ms=max(0.0, elapsed_ms),
    )


def _triggered_workflow_body(
    starter: str,
    name: str | None,
    class_: str | None,
    fields: Sequence[str | Mapping[str, Any]] | None,
    exclude: Sequence[str] | None,
    params: Mapping[str, Any] | None,
    gate: float | None,
    budget_usd_per_month: float | None,
    workflow: Mapping[str, Any] | None,
    owns: Mapping[str, Any] | None,
    batch: int | None,
) -> dict[str, Any]:
    """The body that creates or previews a triggered workflow.

    ``class_``, ``fields`` and ``exclude`` form the wire field ``watch``.
    """
    body: dict[str, Any] = {"starter": starter}
    if name is not None:
        body["name"] = name
    if class_ is not None:
        watch: dict[str, Any] = {"class": class_}
        if fields is not None:
            watch["fields"] = [
                field if isinstance(field, str) else dict(field) for field in fields
            ]
        if exclude is not None:
            watch["exclude"] = [str(item) for item in exclude]
        body["watch"] = watch
    elif fields is not None or exclude is not None:
        raise ValueError("fields and exclude need class_ (the watched class)")
    if params is not None:
        body["params"] = dict(params)
    if gate is not None:
        body["gate"] = {"below": gate}
    if budget_usd_per_month is not None:
        body["budget_usd_per_month"] = budget_usd_per_month
    if workflow is not None:
        body["workflow"] = dict(workflow)
    if owns is not None:
        body["owns"] = dict(owns)
    if batch is not None:
        body["batch"] = batch
    return body


_REASON_TIMEOUT_SECONDS: Final = 300.0


def _activity_body(
    body: dict[str, Any], effect_id: str | None, label: str | None
) -> dict[str, Any]:
    """A workflow activity's body with its optional ``effect_id`` and ``label``."""
    if effect_id is not None:
        body["effect_id"] = effect_id
    if label is not None:
        body["label"] = label
    return body


def _activity_images(
    images: Sequence[str | Mapping[str, Any] | BaseModel] | None,
) -> list[dict[str, Any]] | None:
    """The ``images`` of a ``reason`` request as the server reads them: each a
    file's SHA-256 as a string, a ``{"file_sha256": ...}`` mapping or a
    ``models.ReasonImage``, in the order given. ``None`` for no images or an
    empty list: the field is then left out (the server takes 1 to 20)."""
    if not images:
        return None
    return [
        {"file_sha256": image} if isinstance(image, str) else dict(_coerce_body(image))
        for image in images
    ]


def _activity_options(
    effect_id: str | None, extra: RequestOptions | None = None
) -> RequestOptions:
    """With an effect id a repeat returns the kept answer, so a ``5xx`` and a
    transport failure are retried; without one only a ``429`` the server
    returns before it runs the request is."""
    options: RequestOptions = {"retry": True if effect_id is not None else "rate_limited"}
    options.update(extra or {})
    return options


class _WorkflowActivityMethods:
    """Workflow activities: LBB's own model calls for a workflow's code, and
    the derivations a workflow checks and records
    (``check_derivation``, ``record_derivation``).

    ``reason_activity``, ``decide_activity`` and ``embed_activity`` call
    ``POST /v1/workflows/activities/{reason,decide,embed}``. LBB meters each
    call against the environment's model budget for workflows
    (``429 workflow_budget_exceeded`` past it) and writes it to the call
    log under ``label``. With ``effect_id`` (a durable step's effect id) the
    server keeps the first answer: the same request again returns it with
    ``cached: True`` at no cost, and another request under the same
    ``effect_id`` fails with ``409 activity_effect_conflict``. A request the
    model cannot answer fails with ``422 activity_request_refused``: split
    it. A call with ``effect_id`` retries a ``5xx`` and a transport failure;
    one without retries only a ``429`` the server returns before it runs
    the request.

    :class:`LbbClient`, :class:`AsyncLbbClient` and ``graph(name)`` have
    these methods; on ``graph(name)`` they address that graph. Each returns
    the JSON answer (an awaitable on :class:`AsyncLbbClient`).
    """

    def _workflows_client(self) -> _BaseLbbClient:
        """The client that sends the requests."""
        raise NotImplementedError

    def _workflows_scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The query parameters, with the graph these methods address."""
        raise NotImplementedError

    def reason_activity(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        effect_id: str | None = None,
        label: str | None = None,
        images: Sequence[str | Mapping[str, Any] | BaseModel] | None = None,
    ) -> Any:
        """The reasoning model answers ``prompt`` with JSON that follows
        ``schema``, a JSON Schema object
        (``POST /v1/workflows/activities/reason``).

        ``system`` is the system prompt; ``prompt`` and ``system`` hold at
        most 200,000 characters together. ``max_tokens`` is 1 to 32,000
        (default 8,000). ``model`` runs this call on another model than the
        model choices give it: a model id of the ``extract`` use's
        ``options`` (``GET /v1/models/choices?use=extract``). ``images`` are
        files of the graph that the model sees before the prompt, in this
        order: 1 to 20 PNG, JPEG, WebP or GIF files, each given as its SHA-256
        (``FileRecord.sha256``), a ``{"file_sha256": ...}`` mapping or a
        ``models.ReasonImage``; at most 5 MiB each and 24 MiB together. The
        model that runs the call (``model``, else the workflow's) must take
        images (the Claude models of the Anthropic API do): ``400
        model_no_image_input`` otherwise. A SHA-256 the graph does not hold is
        ``404 file_not_found``; a file that is no image is ``400
        image_unsupported``, a file past its size ``400 image_too_large``.
        The images are part of the effect's request, so the same
        ``effect_id`` with other images fails with ``409
        activity_effect_conflict``. An empty list sends no images. An older
        server refuses either field. The answer has ``value``, ``model``,
        ``tokens_in``, ``tokens_out``, ``cost_micro_usd`` and ``cached``.
        Validate it with ``models.ReasonActivityResponse``. One attempt
        waits up to 5 minutes.
        """
        body: dict[str, Any] = {"prompt": prompt, "schema": dict(schema)}
        if system is not None:
            body["system"] = system
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if model is not None:
            body["model"] = model
        image_bodies = _activity_images(images)
        if image_bodies is not None:
            body["images"] = image_bodies
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/activities/reason",
            params=self._workflows_scope(),
            body=_activity_body(body, effect_id, label),
            options=_activity_options(effect_id, {"timeout": _REASON_TIMEOUT_SECONDS}),
        )

    def decide_activity(
        self,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        effect_id: str | None = None,
        label: str | None = None,
    ) -> Any:
        """The decision model answers each choice question about ``state``
        (``POST /v1/workflows/activities/decide``).

        ``questions`` maps a question id to ``{"instructions": ...,
        "criteria": {option id: what the option means}}``: 1 to 64
        questions of 2 to 64 options each. ``state`` is any JSON, at most
        200,000 characters. The answer's ``answers`` maps each question id
        to ``choice``, ``confidence`` and ``probabilities``; a question the
        model did not answer is missing. Validate it with
        ``models.DecideActivityResponse``.
        """
        body: dict[str, Any] = {
            "state": state,
            "questions": {key: dict(question) for key, question in questions.items()},
        }
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/activities/decide",
            params=self._workflows_scope(),
            body=_activity_body(body, effect_id, label),
            options=_activity_options(effect_id),
        )

    def embed_activity(
        self,
        texts: Sequence[str],
        *,
        effect_id: str | None = None,
        label: str | None = None,
    ) -> Any:
        """The server's embedding model embeds ``texts``: 1 to 256, each at
        most 8,000 characters (``POST /v1/workflows/activities/embed``).

        The answer has ``vectors`` (one per text, in order), ``model``,
        ``dim``, ``tokens_in``, ``cost_micro_usd`` and ``cached``. Validate
        it with ``models.EmbedActivityResponse``. The call also counts
        against the environment's embedding budget.
        """
        if isinstance(texts, str):
            raise TypeError("texts is a sequence of strings, not one string")
        body: dict[str, Any] = {"texts": [str(text) for text in texts]}
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/activities/embed",
            params=self._workflows_scope(),
            body=_activity_body(body, effect_id, label),
            options=_activity_options(effect_id),
        )


    def check_derivation(
        self,
        sha256: str,
        workflow_type: str,
        version: str,
        settings_digest: str = "none",
    ) -> Any:
        """Whether one version of a workflow made something of one content
        with one set of settings (``POST /v1/workflows/derivations/check``).

        The key is the content's SHA-256, your ``workflow_type`` and
        ``version``, and a digest of the settings (``none`` without
        settings). The answer has ``exists`` and, when it does,
        ``derivation``. Check before you work on a content and skip it when
        a derivation exists: identical bytes under two names are then worked
        on once. ``content_uploaded_at`` names the upload of the content's
        live file: pass it to ``record_derivation``. A deleted file has no
        upload and no derivation. A read, so a failure is retried.
        """
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/derivations/check",
            params=self._workflows_scope(),
            body=_derivation_key(sha256, workflow_type, version, settings_digest),
            options={"retry": True},
        )

    def record_derivation(
        self,
        sha256: str,
        workflow_type: str,
        version: str,
        settings_digest: str = "none",
        *,
        run_id: str | None = None,
        outputs: Any = None,
        content_uploaded_at: str | None = None,
    ) -> Any:
        """Record a derivation once (``POST /v1/workflows/derivations/record``):
        the key, ``run_id`` (your run's id) and ``outputs`` (at most 16 KiB
        of JSON).

        The answer has ``recorded`` and the ``derivation`` the server keeps.
        A second record of the key answers the stored one with
        ``recorded: False``, so a failure is retried. Validate it with
        ``models.DerivationRecordResponse``.

        Pass the check's ``content_uploaded_at``: the upload the work was
        done for. When the file was deleted since the check, nothing is
        recorded and the call raises ``LbbError`` with status 409 and code
        ``derivation_upload_changed``. End the run without an error: the run
        of the current upload does the work.
        """
        body = _derivation_key(sha256, workflow_type, version, settings_digest)
        if run_id is not None:
            body["run_id"] = run_id
        if outputs is not None:
            body["outputs"] = outputs
        if content_uploaded_at is not None:
            body["content_uploaded_at"] = content_uploaded_at
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/derivations/record",
            params=self._workflows_scope(),
            body=body,
            options={"retry": True},
        )


def _derivation_key(
    sha256: str, workflow_type: str, version: str, settings_digest: str
) -> dict[str, Any]:
    """The key of a derivation as the routes take it."""
    return {
        "sha256": sha256,
        "workflow_type": workflow_type,
        "version": version,
        "settings_digest": settings_digest,
    }


class _StarterWorkflowMethods(_WorkflowActivityMethods):
    """Starter workflows and the triggered workflows created from them.

    A starter workflow is a template in the server's catalog
    (``search.embed``, ``ontology.fit``, ``workflow`` and others). A
    triggered workflow is a workflow created from one on a graph, under a
    name. It has a watch (a class and the fields whose change marks an
    instance dirty) and parameters. It gets the instances that each
    published generation adds or changes.

    Embeddings on classes (``search.embed``) and fit sources
    (``ontology.fit``) are triggered workflows: ``client.embeddings`` and
    ``client.ontology.fit_sources`` read and write the same documents. A
    triggered workflow of ``workflow`` sends the instances to a workflow of
    your worker as messages. Your code writes the facts it owns with a
    commit that carries ``replace_owned``. Ontology starters (base
    ontologies) are ``client.ontology.starters``.

    :class:`LbbClient`, :class:`AsyncLbbClient` and ``graph(name)`` have
    these methods; on ``graph(name)`` they address that graph. Each returns
    the JSON answer (an awaitable on :class:`AsyncLbbClient`).

    ``client.workflows.named`` reads and changes the same workflows by name,
    with typed answers. The methods here that it covers name it in their
    docstrings; ``use_workflow_starter`` (a workflow from one of LBB's
    templates) and ``preview_triggered_workflow`` have no named form.
    """

    def workflow_starters(self) -> Any:
        """The starter workflows of this server (``GET /v1/workflows/starters``).

        Each one has its watch rule, its parameters, its group on the
        Workflows page, the graph kinds it supports, and whether it can run
        here (``available``, with ``unavailable_reason`` when it cannot).
        Validate the answer with ``models.StarterWorkflowCatalog``.
        """
        return self._workflows_client()._request(
            "GET", "/v1/workflows/starters", params=self._workflows_scope()
        )

    def try_workflow_starter(
        self, starter: str, *, params: Mapping[str, Any] | None = None
    ) -> Any:
        """Try a starter workflow on its samples
        (``POST /v1/workflows/starters/try``, SaaS mode).

        The server creates a new graph ``try-<starter>-<hex>`` in this
        environment, loads the starter workflow's samples, and creates the
        workflow there with its defaults; ``params`` replace them key by
        key. The answer names the graph (``graph``) and its workflows. Each
        call makes a new graph, so it is never retried. Delete the graph
        when done.
        """
        body: dict[str, Any] = {"starter": starter}
        if params is not None:
            body["params"] = dict(params)
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/starters/try",
            params=self._workflows_scope(),
            body=body,
        )

    def use_workflow_starter(
        self,
        starter: str,
        *,
        name: str | None = None,
        class_: str | None = None,
        fields: Sequence[str | Mapping[str, Any]] | None = None,
        exclude: Sequence[str] | None = None,
        params: Mapping[str, Any] | None = None,
        gate: float | None = None,
        budget_usd_per_month: float | None = None,
        workflow: Mapping[str, Any] | None = None,
        owns: Mapping[str, Any] | None = None,
        batch: int | None = None,
    ) -> Any:
        """Create a workflow from a starter workflow, or change one
        (``PUT /v1/workflows/triggered``). Returns the triggered workflow.

        ``starter`` is the catalog id (``"search.embed"``,
        ``"ontology.fit@v1"``). ``class_`` and ``fields`` form the watch
        (the wire field ``watch``): the class, and its fields in the path
        syntax of embeddings (``"transcript"``, ``"about/label"``). Without
        ``fields`` the starter workflow's default fields apply. ``exclude``
        names fields to leave out. ``fields`` or ``exclude`` without
        ``class_`` raises ``ValueError`` before a request.

        ``params`` holds the starter workflow's own settings: ``model``,
        ``dim`` and ``title`` for ``search.embed``, ``context`` for
        ``ontology.fit``. ``gate`` sends outputs below that confidence to
        review. ``workflow``, ``owns`` and ``batch`` are for the
        ``workflow`` starter workflow. Without ``name`` the server takes the
        class's local name. The same request again changes nothing, so a
        failed call is retried.
        """
        return self._workflows_client()._request(
            "PUT",
            "/v1/workflows/triggered",
            params=self._workflows_scope(),
            body=_triggered_workflow_body(
                starter,
                name,
                class_,
                fields,
                exclude,
                params,
                gate,
                budget_usd_per_month,
                workflow,
                owns,
                batch,
            ),
            options={"retry": True},
        )

    def triggered_workflows(self) -> Any:
        """Every triggered workflow of the graph with its status, by starter,
        then name (``GET /v1/workflows/triggered``). The answer lists them in
        ``starters``; validate it with ``models.TriggeredWorkflowList``.

        Deprecated: use ``client.workflows.named.list()`` or
        ``client.workflows.named.all()``."""
        return self._workflows_client()._request(
            "GET", "/v1/workflows/triggered", params=self._workflows_scope()
        )

    def triggered_workflow(self, starter: str, name: str) -> Any:
        """One triggered workflow (``GET /v1/workflows/triggered`` with
        ``starter`` and ``name``).

        The answer has its resolved watch, its settings, its status (state,
        lag, counters, spend, last error) and the workflow's own status in
        ``details``. An unknown name answers
        ``404 triggered_workflow_not_found``.

        Deprecated: use ``client.workflows.named.get(name)``.
        """
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/triggered",
            params=self._workflows_scope({"starter": starter, "name": name}),
        )

    def triggered_calibration(
        self, *, include_batch: bool = False
    ) -> models.WorkflowGateCalibrationReport:
        """The calibrations of the graph's triggered-workflow gates, measured
        from the review inbox's decisions: per workflow, its bands, their
        labels and a proposal. ``include_batch`` fills each band with the
        unseen batch labels. The read is bounded like the inbox (at most
        1,000 items) and ``truncated`` says when it was. Applying a proposal
        stays a console session."""
        return self._workflows_client()._model_request(
            models.WorkflowGateCalibrationReport,
            "GET",
            "/v1/workflows/triggered/calibration",
            params=self._workflows_scope({"include_batch": include_batch}),
        )

    def preview_triggered_workflow(
        self,
        starter: str,
        *,
        name: str | None = None,
        class_: str | None = None,
        fields: Sequence[str | Mapping[str, Any]] | None = None,
        exclude: Sequence[str] | None = None,
        params: Mapping[str, Any] | None = None,
        gate: float | None = None,
        budget_usd_per_month: float | None = None,
        workflow: Mapping[str, Any] | None = None,
        owns: Mapping[str, Any] | None = None,
        batch: int | None = None,
        sample: int | None = None,
        iris: Sequence[str] | None = None,
        propose: bool = False,
    ) -> Any:
        """What creating or changing a triggered workflow would do
        (``POST /v1/workflows/triggered/preview``). Writes nothing.

        Takes the arguments of :meth:`use_workflow_starter`. The answer has
        the resolved watch, the instance count, and the starter workflow's
        own preview in ``details``. ``sample`` is the number of instances to
        show; ``iris`` shows these instances instead of a sample. With
        ``propose=True`` the starter workflow's models run on the sample (a
        dry run of ``ontology.fit``) and spend model budget, so that call is
        not retried. Past the budget it answers
        ``429 workflow_budget_exceeded``.
        """
        body = _triggered_workflow_body(
            starter,
            name,
            class_,
            fields,
            exclude,
            params,
            gate,
            budget_usd_per_month,
            workflow,
            owns,
            batch,
        )
        if sample is not None:
            body["sample"] = sample
        if iris is not None:
            body["iris"] = [str(iri) for iri in iris]
        if propose:
            body["propose"] = True
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/triggered/preview",
            params=self._workflows_scope(),
            body=body,
            options={"retry": not propose},
        )

    def refresh_triggered_workflow(self, starter: str, name: str) -> Any:
        """Ask a triggered workflow's job to run now
        (``POST /v1/workflows/triggered/refresh``).

        Answers at once with the triggered workflow (in ``starter``) and
        ``queued``; read :meth:`triggered_workflow` for the progress.

        Deprecated: use ``client.workflows.named.run(name)``.
        """
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/triggered/refresh",
            params=self._workflows_scope({"starter": starter, "name": name}),
        )

    def pause_triggered_workflow(
        self, starter: str, name: str, paused: bool = True
    ) -> Any:
        """Pause (``paused=True``, the default) or resume (``paused=False``) a
        triggered workflow (``POST /v1/workflows/triggered/pause``).

        A paused workflow reads and sends nothing; a resumed one catches up
        from where it stopped. ``search.embed`` and ``ontology.fit`` answer
        ``400 workflow_pause_unsupported`` to a pause. Returns the triggered
        workflow. The same call again changes nothing, so a failed call is
        retried.

        Deprecated: use ``client.workflows.named.pause(name, paused)``.
        """
        return self._workflows_client()._request(
            "POST",
            "/v1/workflows/triggered/pause",
            params=self._workflows_scope({"starter": starter, "name": name}),
            body={"paused": paused},
            options={"retry": True},
        )

    def triggered_workflow_runs(
        self,
        starter: str,
        name: str,
        *,
        before: str | None = None,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> Any:
        """The runs of a triggered workflow, newest first, by starter and
        name (``GET /v1/workflows/triggered/runs``). ``before`` is the
        ``next_cursor`` of the previous page. ``search.embed`` and
        ``ontology.fit`` keep no runs (``400 workflow_param_invalid``).
        Validate the answer with ``models.WorkflowRunList``.

        Deprecated: use ``client.workflows.named.runs(name)``, which reads
        the earlier shape of an older server too.
        """
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/triggered/runs",
            params=self._workflows_scope(
                {
                    "starter": starter,
                    "name": name,
                    "before": before,
                    "limit": limit,
                    "outcome": _enum_value(outcome),
                }
            ),
        )

    def triggered_workflow_run(self, starter: str, name: str, run: str) -> Any:
        """One run with its model calls in time order, by starter and name
        (``GET /v1/workflows/triggered/runs/get``). Validate the answer with
        ``models.WorkflowRunDetail``.

        Deprecated: use ``client.workflows.named.get_run(name, run)``."""
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/triggered/runs/get",
            params=self._workflows_scope(
                {"starter": starter, "name": name, "run": run}
            ),
        )

    def triggered_workflow_run_stats(
        self, starter: str, name: str, *, hours: int | None = None
    ) -> Any:
        """The runs of a triggered workflow by hour, by starter and name
        (``GET /v1/workflows/triggered/runs/stats``). Validate the answer
        with ``models.WorkflowRunStats``.

        Deprecated: use ``client.workflows.named.run_stats(name)``."""
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/triggered/runs/stats",
            params=self._workflows_scope(
                {"starter": starter, "name": name, "hours": hours}
            ),
        )

    def named_workflow_runs(
        self,
        name: str,
        *,
        before: str | None = None,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> Any:
        """The runs of a named workflow, newest first
        (``GET /v1/workflows/named/runs``).

        A run is a turn of one of its shards (each attempt: one that failed
        and runs again is ``retried``), or a step of LBB's own document,
        values and review workflows: its origin, outcome, the queue before
        and after, what it finished, a sample, its steps and phases, and the
        usage of its model calls. Runs are kept 30 days. ``before`` is the
        ``next_cursor`` of the previous page; ``limit`` is 1 to 200 (default
        50); ``outcome`` keeps the runs that ended so (``done``, ``more``,
        ``failed``, ``retried``, ``budget``, ``cancelled``, ``paused``).
        Validate the answer with ``models.WorkflowRunList``.

        Deprecated: use ``client.workflows.named.runs(name)``, which returns
        the model and reads the earlier shape of an older server too.
        """
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/named/runs",
            params=self._workflows_scope(
                {
                    "name": name,
                    "before": before,
                    "limit": limit,
                    "outcome": _enum_value(outcome),
                }
            ),
        )

    def named_workflow_run(self, name: str, run: str) -> Any:
        """One run of a named workflow with its model calls in time order,
        at most 1,000 (``GET /v1/workflows/named/runs/get``). A node writes
        its calls every 10 s, so the calls of a run that just ended can come
        a little later. A run the workflow does not have answers
        ``404 workflow_run_not_found``. Validate the answer with
        ``models.WorkflowRunDetail``.

        Deprecated: use ``client.workflows.named.get_run(name, run)``."""
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/named/runs/get",
            params=self._workflows_scope({"name": name, "run": run}),
        )

    def named_workflow_run_stats(self, name: str, *, hours: int | None = None) -> Any:
        """The runs of a named workflow by hour, oldest first, up to the
        current hour (``GET /v1/workflows/named/runs/stats``): runs, what
        they finished, calls, errors, tokens, cost, failed runs, the largest
        and the last queue, and the time the runs took. ``hours`` is 1 to
        168 (default 24). Validate the answer with
        ``models.WorkflowRunStats``.

        Deprecated: use ``client.workflows.named.run_stats(name)``."""
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/named/runs/stats",
            params=self._workflows_scope({"name": name, "hours": hours}),
        )

    def triggered_workflow_documents(
        self,
        starter: str,
        name: str,
        *,
        q: str | None = None,
        sort: str | models.TriggeredDocumentSort | None = None,
        after: str | None = None,
        limit: int | None = None,
    ) -> Any:
        """One page of the documents of a ``documents.link`` or
        ``documents.map`` workflow (``GET /v1/workflows/triggered/documents``),
        rows as in its ``details.documents``, which lists only the 20 with
        the most review items.

        ``q`` keeps the documents whose name holds the text (any case);
        ``sort`` is ``review`` (the most review items first; the default),
        ``name`` or ``recent``; ``after`` is the ``next_cursor`` of the
        previous page; ``limit`` is 1 to 200 (default 50). Validate the
        answer with ``models.TriggeredDocumentPage``.

        Deprecated: use ``client.workflows.named.documents(name)``.
        """
        return self._workflows_client()._request(
            "GET",
            "/v1/workflows/triggered/documents",
            params=self._workflows_scope(
                {
                    "starter": starter,
                    "name": name,
                    "q": q,
                    "sort": _enum_value(sort),
                    "after": after,
                    "limit": limit,
                }
            ),
        )

    def delete_triggered_workflow(
        self,
        starter: str,
        name: str,
        *,
        open_review_items: str | models.WorkflowOpenReviewItems | None = None,
    ) -> Any:
        """Delete a triggered workflow (``DELETE /v1/workflows/triggered``);
        the client repeats the name as ``confirm``. ``open_review_items``
        (``withdraw`` or ``keep``) is required when the workflow has open live
        review items, as for ``client.workflows.named.delete``.

        Deleting ``search.embed`` deletes the embedding and its vectors.
        The suggestions an ``ontology.fit`` filed stay in the inbox. A
        ``workflow`` keeps its workflow instance ``starter.<name>`` and the
        facts its code wrote.

        Deprecated: use ``client.workflows.named.delete(name, confirm=name)``.
        """
        return self._workflows_client()._request(
            "DELETE",
            "/v1/workflows/triggered",
            params=self._workflows_scope(
                _delete_params(
                    {"starter": starter, "name": name, "confirm": name},
                    open_review_items,
                )
            ),
        )


class _BaseLbbClient(_StarterWorkflowMethods):
    """Shared configuration and the route method table.

    Each route method returns ``self._request(...)``; in :class:`LbbClient`
    that is a value, in :class:`AsyncLbbClient` it is an awaitable.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key: str | None = None,
        graph: str | None = None,
        environment: str | None = None,
        api_version: str = "2026-10-27",
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = 0.1,
        retry_budget_ms: float = DEFAULT_RETRY_BUDGET_MS,
        commit_wait_ms: float = DEFAULT_COMMIT_WAIT_MS,
        on_retry: Callable[[RetryEvent], None] | None = None,
        default_consistency: str | None = None,
        integrations_url: str = DEFAULT_INTEGRATIONS_URL,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._integrations_url = (
            integrations_url.strip() or DEFAULT_INTEGRATIONS_URL
        ).rstrip("/")
        self._api_key = api_key
        self._graph = graph
        self._environment = environment
        self._api_version = api_version
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._retry_budget_ms = retry_budget_ms
        if commit_wait_ms < 0:
            raise ValueError("commit_wait_ms must be non-negative")
        self._commit_wait_ms = commit_wait_ms
        self._on_retry = on_retry
        # A5: read consistency applied when a read omits its own value. Since A5
        # the server default is ``eventual``; set ``"strong"`` to keep reads
        # head-exact by default. A per-call ``consistency`` always wins.
        self._default_consistency = default_consistency
        # Graphs this client learned to store RDF (see ``_facts_flow``).
        self._native_graphs: set[str] = set()
        from ._records import RecordsNamespace

        self.records = RecordsNamespace(self)
        self.entities = _EntityNamespace(self)
        self.ontology = _OntologyNamespace(self)
        self.query = _QueryNamespace(self)
        self.schema = _SchemaNamespace(self)

    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {
            "lbb-version": self._api_version,
            "user-agent": f"littlebigbrain/{__version__}",
        }
        if self._api_key is not None:
            headers["authorization"] = f"Bearer {self._api_key}"
        if idempotency_key is not None:
            headers["idempotency-key"] = idempotency_key
        return headers

    @property
    def integrations_url(self) -> str:
        """The integrations API, ``https://api.littlebigbrain.com`` by default."""
        return self._integrations_url

    def _params(
        self,
        extra: Mapping[str, Any] | None = None,
        *,
        scoped: bool = True,
        graph_scoped: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if scoped and graph_scoped and self._graph is not None:
            params["graph"] = self._graph
        if scoped and self._environment is not None:
            # Keep the deployed wire contract while using environment in the SDK.
            params["stack"] = self._environment
        if extra:
            for key, value in extra.items():
                if value is not None:
                    params[key] = value
        return params

    def _resolve_consistency(self, consistency: str | None) -> str | None:
        """A5: a per-call consistency wins over the client ``default_consistency``."""
        return consistency if consistency is not None else self._default_consistency

    def _consistency_params(
        self, consistency: str | None, min_indexed_seq: int | None
    ) -> dict[str, Any]:
        """A5: read-consistency options as URL query params (SPARQL-text, summary)."""
        params: dict[str, Any] = {}
        resolved = self._resolve_consistency(consistency)
        if resolved is not None:
            params["consistency"] = resolved
        if min_indexed_seq is not None:
            params["min_indexed_seq"] = min_indexed_seq
        return params

    def _with_consistency(
        self, body: Body, consistency: str | None, min_indexed_seq: int | None
    ) -> Body:
        """A5: fold read-consistency options into a request body's own
        ``consistency`` / ``min_indexed_seq`` fields (full-text, embedding,
        structured-SPARQL bodies). An explicit body field wins over both the
        per-call value and the client default."""
        resolved = self._resolve_consistency(consistency)
        if resolved is None and min_indexed_seq is None:
            return body
        merged = dict(body) if isinstance(body, Mapping) else body
        if isinstance(merged, dict):
            if resolved is not None and merged.get("consistency") is None:
                merged["consistency"] = resolved
            if min_indexed_seq is not None and merged.get("min_indexed_seq") is None:
                merged["min_indexed_seq"] = min_indexed_seq
        return merged

    def _request_kwargs(
        self,
        *,
        params: Mapping[str, Any] | None,
        body: Body | None,
        content: Any | None,
        content_type: str | None,
        idempotency_key: str | None,
        headers: Mapping[str, str] | None = None,
        scoped: bool = True,
        graph_scoped: bool = True,
    ) -> dict[str, Any]:
        """Build identical request options for the sync and async transports.

        ``scoped=False`` leaves out the client's graph and environment: the
        integrations routes name their graph and use the credential's scope.
        ``graph_scoped=False`` retains the environment for namespace queries.
        """
        request_headers = self._headers(idempotency_key)
        request_headers.update(headers or {})
        kwargs: dict[str, Any] = {
            "params": self._params(params, scoped=scoped, graph_scoped=graph_scoped),
            "headers": request_headers,
        }
        if isinstance(content, _PathUpload):
            kwargs["content"] = self._path_content(content.path)
            request_headers["content-length"] = str(content.size)
            request_headers["content-type"] = content_type or "application/octet-stream"
        elif content is not None:
            kwargs["content"] = content
            request_headers["content-type"] = content_type or "application/octet-stream"
        elif body is not None:
            kwargs["json"] = _coerce_body(body)
        return kwargs

    def _path_content(self, path: str) -> Any:
        """The chunks of a file an upload sends; the async client reads them
        off the event loop."""
        return _FileChunks(path)

    def _emit_retry(
        self,
        method: str,
        path: str,
        *,
        attempt: int,
        status_code: int | None,
        error_code: str | None,
        delay_seconds: float,
        elapsed_ms: float,
    ) -> None:
        """Fire the ``on_retry`` callback for one absorbed retry (no-op if unset)."""
        on_retry = self._on_retry
        if on_retry is None:
            return
        on_retry(
            RetryEvent(
                method=method.upper(),
                path=path,
                attempt=attempt,
                status_code=status_code,
                error_code=error_code,
                delay_seconds=delay_seconds,
                elapsed_ms=elapsed_ms,
            )
        )

    def idempotency_key(self, prefix: str = "request") -> str:
        return f"{prefix}:{int(time.time() * 1_000_000)}:{uuid.uuid4().hex}"

    def graph(self, name: str) -> _GraphNamespace:
        return _GraphNamespace(self, name)

    def _workflows_client(self) -> _BaseLbbClient:
        return self

    def _workflows_scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        # The client adds its own graph to every request.
        return dict(params or {})

    def _require_capability(self, capability: str) -> Any:
        """Concrete transports check additive capabilities before execution."""
        raise NotImplementedError

    def raw_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        content: Any | None = None,
        content_type: str | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        raise NotImplementedError

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        content: Any | None = None,
        content_type: str | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:  # noqa: D401
        raise NotImplementedError

    def _integrations_call(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """A request to the integrations API (``integrations_url``) with the
        same key, retries and errors; the client's graph is not added."""
        raise NotImplementedError

    # --- writes ---

    def create_graph(self) -> models.CreateGraphResponse:
        """Create the scoped graph with an empty ontology.

        Call :meth:`ontology.define` before the first typed commit. Defining an
        ontology can also create the graph head when it does not exist yet.
        """
        return self._model_request(
            models.CreateGraphResponse, "POST", "/v1/graph/create"
        )

    def _native_key(self, params: Mapping[str, Any] | None) -> str:
        """The key of the graph a request targets, in ``_native_graphs``."""
        graph = (params or {}).get("graph") or self._graph or ""
        return f"{self._environment or ''}\0{graph}"

    def _remember_native(self, key: str) -> None:
        if len(self._native_graphs) >= 256:
            self._native_graphs.discard(next(iter(self._native_graphs)))
        self._native_graphs.add(key)

    def _flow_request(self, step: _Step) -> Any:
        """Send one step of a flow: a value, or an awaitable on the async client."""
        raise NotImplementedError

    def _run_flow(self, flow: Generator[_Step, Any, Any]) -> Any:
        """Run a flow: send each step it yields, and give it the answer or the
        ``LbbError``. The sync client returns the flow's value; the async client
        returns an awaitable of it."""
        raise NotImplementedError

    def _facts_flow(
        self,
        body: Body,
        *,
        params: Mapping[str, Any] | None,
        idempotency_key: str | None,
        dry_run: bool = False,
        model: type[BaseModel] | None = None,
    ) -> Generator[_Step, Any, Any]:
        """``POST /v1/graph/commit`` (or its ``dry_run``) on either kind of graph.

        A graph that stores RDF refuses a commit without ``replace_owned``
        (``rdf_native_graph``). The same facts then go again, under the same key,
        in the form such a graph accepts: a ``replace_owned`` that owns nothing.
        The client remembers the graph and sends that form first from then on. A
        body that already carries ``replace_owned`` is sent as given.

        What the graph would drop or cannot take is never sent. A body of that
        kind still goes to the server once as it is, whatever the client
        remembers, so a graph that turns out to hold records is not refused by
        the client alone.
        """
        facts = _coerce_body(body)
        sent_params = {**(params or {}), "dry_run": "true"} if dry_run else params

        def step(sent: Any) -> _Step:
            return _Step(
                "POST", "/v1/graph/commit", sent_params, sent, idempotency_key, model
            )

        if not isinstance(facts, Mapping) or facts.get("replace_owned") is not None:
            return (yield step(facts))
        key = self._native_key(params)
        known = key in self._native_graphs
        if known and _owned_form_refusal(facts) is None:
            return (yield step(_owned_form_of_commit(facts)))
        try:
            response = yield step(facts)
        except LbbError as error:
            if not _is_rdf_native_refusal(error):
                raise
            self._remember_native(key)
            return (yield step(_owned_form_of_commit(facts, error)))
        # The server took a plain commit: the remembered graph is not RDF-native.
        self._native_graphs.discard(key)
        return response

    def _retract_flow(
        self,
        body: Body,
        *,
        params: Mapping[str, Any] | None,
        idempotency_key: str,
        model: type[BaseModel] | None = None,
    ) -> Generator[_Step, Any, Any]:
        """``POST /v1/graph/retract`` on either kind of graph.

        A graph that stores RDF has no state of links only, so ``entities`` there
        need ``purge_entity_properties`` and go as ``replace_owned.retract_entities``
        (the whole record, history kept), at most 1,000 in a call. Exact ``edges``
        retract on both kinds.

        With ``edges`` and ``entities`` together the call is two writes: the links
        first under the key ``<key>:edges``, then the records under ``<key>:rdf``.
        The records are checked first with a dry run, so an unknown type fails
        before anything changes. A failure after that (a concurrent change, a
        storage error, a ``reject``-mode shape) leaves the links retracted. Repeat
        the call with the same key: both parts replay.
        """
        request = _coerce_body(body)

        def post(path: str, sent: Any, key: str, answer: Any = None) -> _Step:
            return _Step("POST", path, params, sent, key, answer)

        if not isinstance(request, Mapping) or not request.get("entities"):
            return (yield post("/v1/graph/retract", request, idempotency_key, model))
        key = self._native_key(params)
        known = key in self._native_graphs
        cause: LbbError | None = None
        # A remembered graph skips the plain request only when the native path
        # will run. A refusal then comes from the server, not from the client alone.
        if not (known and _native_retract_refusal(request) is None):
            try:
                response = yield post(
                    "/v1/graph/retract", request, idempotency_key, model
                )
            except LbbError as error:
                if not _is_rdf_native_refusal(error):
                    raise
                self._remember_native(key)
                cause = error
            else:
                self._native_graphs.discard(key)
                return response
        edges, commit = _native_retract_plan(request, cause)
        # Exact links retract on every graph. They go first, under a key of their
        # own, so a retry of the whole call replays both parts. Before they change
        # anything, the commit that removes the records is checked with a dry run,
        # so a record of an unknown type fails while nothing has changed.
        edge_response = None
        if edges:
            yield _Step(
                "POST",
                "/v1/graph/commit",
                {**(params or {}), "dry_run": "true"},
                commit,
                None,
            )
            edge_response = yield post(
                "/v1/graph/retract",
                {"edges": edges, "entities": []},
                f"{idempotency_key}:edges",
            )
        committed = yield post("/v1/graph/commit", commit, f"{idempotency_key}:rdf")
        response = _native_retract_response(edge_response, committed)
        return _parse_model(model, response) if model is not None else response

    def _import_job_guard_flow(self) -> Generator[_Step, Any, None]:
        """Stop an NDJSON import job before the upload when the graph stores RDF.

        An import job commits JSON records. A graph that stores RDF (every new
        graph) accepts the upload and then fails the job at its first commit.
        The check is a dry run that writes nothing, sent on every call; any answer
        but the refusal lets the job go ahead.
        """
        try:
            yield _Step(
                "POST",
                "/v1/graph/commit",
                {"dry_run": "true"},
                _NATIVE_PROBE_BODY,
                None,
            )
        except LbbError as error:
            if _is_rdf_native_refusal(error):
                self._remember_native(self._native_key(None))
                raise _rdf_native_error(_IMPORT_JOB_MESSAGE) from None

    def commit(self, body: Body, *, idempotency_key: str | None = None) -> Any:
        """Commit triplets and entity properties.

        The body is sent as given, so ``replace_owned`` (``subjects``,
        ``relations``, ``properties``, ``retract_entities``) replaces a
        writer's owned edges and fields on its subjects in the same commit;
        the answer reports what it removed in ``owned``.

        On a graph that stores RDF (every new graph) a commit without
        ``replace_owned`` adds the facts and replaces only what a commit on a
        graph of records replaces: the other values of a field it sets (whoever
        wrote them), the label of a record it names, the target of a relation
        that keeps one target and, with ``property_merge="replace"``, the other
        fields of the records it names. A record left with no field and no link
        by such a replacement loses its type and label. History stays readable
        with ``as_of_commit_seq``. A link written twice is one statement.
        Confidence and valid time are stored on a link's evidence only, so a link
        with them and without evidence is refused before anything is sent.
        Writing the same evidence again with another confidence adds a second
        value to the evidence node. ``entity_embeddings`` and ``preconditions``
        are refused, with the reason in the error.
        """
        return self._run_flow(
            self._facts_flow(
                body,
                params=None,
                idempotency_key=idempotency_key or self.idempotency_key("facts.create"),
            )
        )

    def commit_model(
        self, body: Body, *, idempotency_key: str | None = None
    ) -> models.GraphCommitResponse:
        """Commit and validate the response as ``GraphCommitResponse``."""
        return self._run_flow(
            self._facts_flow(
                body,
                params=None,
                idempotency_key=idempotency_key or self.idempotency_key("facts.create"),
                model=models.GraphCommitResponse,
            )
        )

    def commit_dry_run(self, body: Body) -> Any:
        """Validate-only preflight: run the same ontology/schema validation a real
        commit would and report the would-be effect (``op_count``,
        ``written_properties``, ``schema_validation``) without writing. A rejected
        request fails exactly as a real commit would, so it is a safe check before
        mutating. No idempotency key is needed — nothing is persisted.
        """
        return self._run_flow(
            self._facts_flow(body, params=None, idempotency_key=None, dry_run=True)
        )

    def commit_dry_run_model(self, body: Body) -> models.GraphCommitDryRunResponse:
        """Validate-only preflight with a typed ``GraphCommitDryRunResponse``."""
        return self._run_flow(
            self._facts_flow(
                body,
                params=None,
                idempotency_key=None,
                dry_run=True,
                model=models.GraphCommitDryRunResponse,
            )
        )

    def delete_graph(self, *, confirm: str) -> models.GraphDeleteResponse:
        """Delete the scoped graph, including its graph-scoped jobs."""
        return self._model_request(
            models.GraphDeleteResponse,
            "POST",
            "/v1/graph/delete",
            params={"confirm": confirm},
            options={"retry": True},
        )

    def fork_graph(self, src: str, dst: str) -> models.GraphForkResponse:
        """Fork a whole graph into a brand-new destination graph in the same tenant.

        The copy runs as a durable background job (``confirm`` is fixed to ``dst``,
        which the route requires to authorize the fork); the destination must not
        already exist, so the create-only CAS on the server side makes the call
        safe to retry. The id of a deleted graph is refused with 409: fork into a
        new id. The response only acknowledges the enqueue — poll the
        destination graph's metadata (see ``response.poll``) to observe the fork
        completing: the destination becomes readable once its head is published.
        """
        return self._model_request(
            models.GraphForkResponse,
            "POST",
            "/v1/graph/fork",
            params={"src": src, "dst": dst, "confirm": dst},
            options={"retry": True},
        )

    def import_ndjson(
        self,
        lines: Sequence[Mapping[str, Any]] | str,
        *,
        batch: int | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        expected_graph_epoch: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Bulk-ingest a dataset as NDJSON.

        ``lines`` is a sequence of triplet / entity-properties records (each
        serialized to one NDJSON line here) or a pre-built NDJSON string. Lines are
        batched into bounded internal commits server-side, so a whole dataset loads
        in one streamed request without a single oversized commit.

        A successful import durably enqueues one complete published-generation
        build after the final batch. It does not wait for visibility;
        ``published_generation`` carries the durable job identity and due
        sequence to observe.
        """
        ndjson = (
            lines
            if isinstance(lines, str)
            else "\n".join(json.dumps(_coerce_body(line)) for line in lines)
        )
        return self._request(
            "POST",
            "/v1/graph/import",
            params={
                "batch": batch,
                "strict": strict,
                "observed_at": observed_at,
                "expected_graph_epoch": expected_graph_epoch,
            },
            content=ndjson,
            content_type="application/x-ndjson",
            idempotency_key=idempotency_key or self.idempotency_key("import"),
        )

    def reload(
        self,
        lines: Sequence[Mapping[str, Any]] | str,
        *,
        confirm: str,
        dry_run: bool | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.GraphReloadResponse:
        """Declarative full-state replace: reconcile the scoped graph so its current
        state matches exactly the NDJSON payload.

        ``lines`` uses the same grammar as :meth:`import_ndjson` — triplet /
        entity-properties records passed as a sequence (serialized to one NDJSON
        line each here) or a pre-built NDJSON string. The whole reconciliation
        lands as one atomic cutover: payload records are upserted, and entities
        present at the pre-reload head but absent from the payload leave current
        state (retraction semantics — history is preserved, so an ``as_of`` read
        pinned before the cutover still sees the old state).

        ``confirm`` must equal the target graph id (reload is semi-destructive).
        ``dry_run=True`` previews the full delta with zero durable changes. The
        response carries ``prior_commit_seq`` / ``prior_snapshot_token`` as the
        rollback anchor — read them back with ``?as_of_commit_seq=<prior_commit_seq>``
        to see the pre-reload state. An idempotency key scopes the single cutover
        commit, so a retry replays rather than re-applying.
        """
        ndjson = (
            lines
            if isinstance(lines, str)
            else "\n".join(json.dumps(_coerce_body(line)) for line in lines)
        )
        return self._model_request(
            models.GraphReloadResponse,
            "POST",
            "/v1/graph/reload",
            params={
                "confirm": confirm,
                "dry_run": dry_run,
                "strict": strict,
                "observed_at": observed_at,
            },
            content=ndjson,
            content_type="application/x-ndjson",
            idempotency_key=idempotency_key or self.idempotency_key("reload"),
        )

    def import_rdf(
        self,
        rdf: str,
        *,
        format: str = "ntriples",
        base_iri: str | None = None,
        graph_uri: str | None = None,
        blank_node_scope: str | None = None,
        batch: int | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        resource_type: str | None = None,
        edge_idempotency: str | None = None,
        build: bool | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Bulk-ingest N-Triples, Turtle, N-Quads, or TriG through the native RDF import endpoint.

        Statements are committed through the fixed ``RDF_TRIPLE`` relation;
        source RDF predicates and literal term details are preserved as edge
        metadata. Pass ``build=False`` on intermediate chunks to suppress the
        publication enqueue; every request still commits durable truth and an
        exact per-commit F3 delta. Omit it on the last chunk to advance one
        final coalesced publication fence.
        """
        content_types = {
            "ntriples": "application/n-triples",
            "turtle": "text/turtle",
            "nquads": "application/n-quads",
            "trig": "application/trig",
        }
        if format not in content_types:
            raise ValueError("format must be 'ntriples', 'turtle', 'nquads', or 'trig'")
        return self._request(
            "POST",
            "/v1/graph/import/rdf",
            params={
                "batch": batch,
                "strict": strict,
                "observed_at": observed_at,
                "format": format,
                "base_iri": base_iri,
                "graph_uri": graph_uri,
                "blank_node_scope": blank_node_scope,
                "resource_type": resource_type,
                "edge_idempotency": edge_idempotency,
                "build": "false" if build is False else None,
            },
            content=rdf,
            content_type=content_types[format],
            idempotency_key=idempotency_key or self.idempotency_key("import-rdf"),
        )

    def retract(
        self, body: Body, *, idempotency_key: str | None = None,
        expected_graph_epoch: str | None = None,
    ) -> Any:
        """Retract specific edges and/or every edge touching given entities.

        Appends superseding retract events rather than deleting — history stays
        visible in an ``as_of`` read before the retraction, but the edges drop out
        of current-state reads. The surgical alternative to :meth:`delete_graph`.

        A graph that stores RDF (every new graph) has no state of links only, so
        ``entities`` there need ``purge_entity_properties=True`` and remove each
        record whole: its links, field values, type and label. A record that is
        left with no link and no field because of it loses its type and label
        too. History stays readable. Without the flag the call raises
        ``rdf_native_graph`` and removes nothing, and so does a call that names
        more than 1,000 records. ``edges`` retract exactly on both kinds of
        graph. With ``edges`` and ``entities`` together the call is two writes:
        see ``_retract_flow`` for the order, the dry run and what remains.
        """
        return self._run_flow(
            self._retract_flow(
                body,
                params={"expected_graph_epoch": expected_graph_epoch},
                idempotency_key=idempotency_key or self.idempotency_key("retract"),
            )
        )

    # --- models as runs (training-run registry + eval machinery) ---

    def read_signals(
        self,
        *,
        from_seq: int | None = None,
        to_seq: int | None = None,
        limit: int | None = None,
    ) -> Any:
        """Captured signals by flush-seq range, oldest first — the model-training
        feed; ``seq`` is the temporal-split coordinate
        (``GET /v1/signals``)."""
        return self._request(
            "GET",
            "/v1/signals",
            params={"from": from_seq, "to": to_seq, "limit": limit},
        )

    def record_model_run(self, manifest: Body) -> Any:
        """Record one immutable model-as-run manifest (``POST
        /v1/models/record``); runs number sequentially per kind. Trainers MUST
        train on data <= ``trained_at_commit_seq`` and evaluate past it —
        ``model_split_audit`` verifies the recorded lineage."""
        return self._request("POST", "/v1/models/record", body=manifest)

    def promote_model_run(self, *, kind: str, run: int) -> Any:
        """CAS-promote a recorded run to CURRENT for its kind (``POST
        /v1/models/promote``); replay is a no-op."""
        return self._request(
            "POST", "/v1/models/promote", params={"kind": kind, "run": run}
        )

    def model_registry(self, *, kind: str) -> Any:
        """A kind's model runs, newest first, with effective promotion state
        (``GET /v1/models/registry``)."""
        return self._request("GET", "/v1/models/registry", params={"kind": kind})

    def model_registry_gc(self, *, kind: str, keep: int | None = None) -> Any:
        """GC run prefixes beyond the promoted run + the last ``keep``;
        reports deletions (``POST /v1/models/registry/gc``)."""
        return self._request(
            "POST", "/v1/models/registry/gc", params={"kind": kind, "keep": keep}
        )

    def model_split_audit(self, *, kind: str, run: int) -> Any:
        """Verify a run's temporal-split obligation from its recorded lineage
        (``GET /v1/models/split-audit``)."""
        return self._request(
            "GET", "/v1/models/split-audit", params={"kind": kind, "run": run}
        )

    def shadow_eval(self, body: Body) -> Any:
        """Legacy champion/challenger semantic-search replay, deprecated for adoption.

        Execution is unchanged; managed model trials/Evals are separate.
        See the legacy_model_consumers_deprecation_v1 capability and policy Link.
        """
        return self._request("POST", "/v1/models/shadow-eval", body=body)

    def synthetic_eval(self, *, limit: int | None = None) -> Any:
        """Execution-verified QA probes generated from the graph's current
        edges — labels are the executed projections (``GET
        /v1/models/synthetic-eval``)."""
        return self._request(
            "GET", "/v1/models/synthetic-eval", params={"limit": limit}
        )

    def model_cadence(self, *, kind: str) -> Any:
        """The doubling retrain policy: is a retrain due for this kind?
        (``GET /v1/models/cadence``)."""
        return self._request("GET", "/v1/models/cadence", params={"kind": kind})

    def train_tick(self, body: Body) -> Any:
        """One deterministic trainer tick (``POST /v1/models/train-tick``):
        probe set (execution-verified synthetic pairs, or bring your own via
        ``probes``) -> bounded candidate search on the train slice -> held-out
        eval gate -> record the run either way -> CAS promote only when the
        gate passes. Deprecated legacy deterministic trainer selection, not current
        class search. Execution stays unchanged during the notice generation;
        inspect the linked legacy model-consumer policy before new adoption."""
        return self._request("POST", "/v1/models/train-tick", body=body)

    def train_submit(
        self, body: Body, *, idempotency_key: str
    ) -> models.TrainModelJobStatusResponse:
        """Submit a durable legacy deterministic trainer job with a stable id.

        Deprecated for new adoption; execution/idempotency and job/history reads
        stay unchanged during the notice generation. See the response policy Link.
        """
        return self._model_request(
            models.TrainModelJobStatusResponse,
            "POST",
            "/v1/models/train-jobs",
            body=body,
            idempotency_key=idempotency_key,
        )

    def train_job(self, job_id: str) -> models.TrainModelJobStatusResponse:
        """Read progress, terminal failure, or the complete gated result."""
        return self._model_request(
            models.TrainModelJobStatusResponse,
            "GET",
            "/v1/models/train-jobs",
            params={"job_id": job_id},
        )

    def training_config(self) -> Any:
        """The graph's automatic-training configuration (default: off)
        (``GET /v1/models/training-config``)."""
        return self._request("GET", "/v1/models/training-config")

    def set_training_config(self, body: Body) -> Any:
        """Set the automatic-training configuration — the ``auto_train``
        toggle + trainable kinds (``POST /v1/models/training-config``).

        Deprecated legacy trainer selection, separate from current class embeddings.
        Execution stays unchanged; disabling auto_train remains supported.
        """
        return self._request("POST", "/v1/models/training-config", body=body)

    def ingest_signals(self, body: Body, *, idempotency_key: str | None = None) -> Any:
        """Write a typed supervision batch with a durable replay-safe receipt."""
        return self._request(
            "POST",
            "/v1/signals",
            body=body,
            idempotency_key=idempotency_key or self.idempotency_key("signals"),
        )

    def suggestion_shown(
        self, payload: Body, *, idempotency_key: str | None = None
    ) -> Any:
        """Ingest one ``SuggestionShownV1`` payload."""
        validated = models.SuggestionShownV1.model_validate(payload)
        return self.ingest_signals(
            {
                "signals": [
                    {
                        "kind": "suggestion_shown",
                        "payload": validated.model_dump(mode="json"),
                    }
                ]
            },
            idempotency_key=idempotency_key,
        )

    def suggestion_adopted(
        self, payload: Body, *, idempotency_key: str | None = None
    ) -> Any:
        """Ingest one trainable ``SuggestionAdoptedV1`` payload."""
        validated = models.SuggestionAdoptedV1.model_validate(payload)
        return self.ingest_signals(
            {
                "signals": [
                    {
                        "kind": "suggestion_adopted",
                        "payload": validated.model_dump(mode="json"),
                    }
                ]
            },
            idempotency_key=idempotency_key,
        )

    def external_planner_trace(
        self, payload: Body, *, idempotency_key: str | None = None
    ) -> Any:
        """Ingest one versioned external planner trace."""
        validated = models.ExternalPlannerTraceV1.model_validate(payload)
        encoded = validated.model_dump(mode="json", exclude_none=True)
        return self.ingest_signals(
            {
                "signals": [
                    {
                        "kind": "external_planner_trace",
                        "request_id": validated.ask_id,
                        "snapshot_token": validated.snapshot_token,
                        "payload": encoded,
                    }
                ]
            },
            idempotency_key=idempotency_key,
        )

    def extractor_dataset(
        self, *, limit: int | None = None, split_seq: int | None = None
    ) -> Any:
        return self._request(
            "GET",
            "/v1/models/extractor-dataset",
            params={"limit": limit, "split_seq": split_seq},
        )

    def promote_extractor(
        self, *, run_id: str, allow_regression: bool | None = None
    ) -> Any:
        """Promote a finished ``extractor_lora`` run (``POST
        /v1/models/promote-extractor``): gated on held-out fact F1, recorded
        as a ``kind=extractor`` training run whose adapter resident extraction
        serves."""
        return self._request(
            "POST",
            "/v1/models/promote-extractor",
            params={"run_id": run_id, "allow_regression": allow_regression},
        )

    # --- relevance feedback (training data) ---

    def search_feedback(self, body: Body, *, idempotency_key: str | None = None) -> Any:
        """Append relevance labels for a set of ranked results.

        How little big brain gathers customer-specific qrels: grade the results
        (``3`` ideal/good, ``1`` partially relevant, ``0`` bad), referencing the
        ranking's ``search_id`` so the labels tie back to that exact ranking.
        Labels are stored apart from
        customer facts (in ``__lbb_feedback``) and exported via
        :meth:`search_feedback_export` as training/eval data for embedding
        fine-tuning. The body is a ``SearchFeedbackRequest`` (``query``,
        optional ``search_id``, and ``labels`` of
        ``{target, rank, score, grade, split}``).
        """
        return self._request(
            "POST", "/v1/search/feedback", body=body, idempotency_key=idempotency_key
        )

    def search_feedback_export(self) -> models.SearchFeedbackExportResponse:
        """Export labels as a typed ``SearchFeedbackExportResponse``."""
        return self._model_request(
            models.SearchFeedbackExportResponse, "GET", "/v1/search/feedback/export"
        )

    def search_feedback_summary(self) -> models.SearchFeedbackSummaryResponse:
        """Read constant-size feedback counts and promoted-model status."""
        return self._model_request(
            models.SearchFeedbackSummaryResponse, "GET", "/v1/search/feedback/summary"
        )

    # --- SPARQL ---

    def sparql_select(
        self,
        body: Body,
        *,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
    ) -> Any:
        """Structured SPARQL-subset SELECT/ASK/aggregate (``POST /v1/query/sparql``).

        Takes a ``SparqlSelectRequest`` (model or dict): conjunctive ``patterns``
        plus optional ``filters``, ``group_by``/``aggregates`` (COUNT/SUM/AVG/
        MIN/MAX), ``having``, ``order_by``, ``select``/``distinct``, ``ask``,
        and ``limit``/``offset``. GROUP BY is not
        limited to entity identity: ``group_keys`` adds typed scalar keys — a
        property value or a calendar bucket of a datetime property
        (``{"date_bucket": {"var", "field", "granularity", "as"}}``) — so a
        per-category breakdown or a time series is one server-side query; scalar
        keys come back in each ``groups[].value_keys[<as>]``. Returns the typed
        ``SparqlSelectResponse`` shape. For raw SPARQL *text*, use :meth:`sparql`.

        ``consistency`` / ``min_indexed_seq`` select the A5 read mode and the
        read-your-writes floor (body fields on this structured route). A floor
        with no explicit consistency implies a strong base-plus-delta read.
        """
        return self._request(
            "POST",
            "/v1/query/sparql",
            body=self._with_consistency(body, consistency, min_indexed_seq),
        )

    def sparql_select_model(self, body: Body) -> models.SparqlSelectResponse:
        """Structured SPARQL response validated as ``SparqlSelectResponse``."""
        return self._model_request(
            models.SparqlSelectResponse, "POST", "/v1/query/sparql", body=body
        )

    def save_dataset_view(self, body: Body, *, options: RequestOptions | None = None) -> Any:
        """Publish an immutable source selection as an environment administrator.

        The view grants no source access. Async clients return an awaitable.
        """
        return self._request("POST", "/v1/catalog/views", body=body, options=options)

    def get_dataset_view(self, revision: str, *, options: RequestOptions | None = None) -> Any:
        """Read an immutable saved source selection as an environment administrator."""
        return self._request("GET", "/v1/catalog/view", params={"revision": revision}, options=options)

    def sparql_dataset(self, body: Body, *, options: RequestOptions | None = None) -> Any:
        """Query exact primary/reference epochs; return results and source versions.

        Async clients return an awaitable. This preview requires a managed
        environment with reference datasets enabled and a grant for every source.
        """
        return self._request(
            "POST",
            "/v1/query/dataset",
            body=body,
            options={"retry": "rate_limited", **(options or {})},
        )

    def sparql_namespace(self, body: Body, *, options: RequestOptions | None = None) -> Any:
        """Query every ready graph in a customer namespace, up to 256 sources.

        Accepts a ``NamespaceQueryRequest`` model or dict. Ordinary patterns
        read the RDF set union; ``GRAPH`` preserves project provenance. Returns
        the JSON envelope with SPARQL ``results``, complete ``coverage`` and
        exact independent ``sources``. Use ``sparql_namespace_model`` to
        validate that envelope as a generated model.

        The environment credential and selector are retained; the client's
        graph is omitted. Requires enabled catalog/reference features and
        environment credentials. Delegated application read tokens do not
        authorize this endpoint. SELECT/ASK only; descendants default to true.
        By default only retryable 429s are retried, before query execution.
        """
        return self._request(
            "POST",
            "/v1/query/namespace",
            body=body,
            options={"retry": "rate_limited", **(options or {})},
        )

    def sparql_namespace_model(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> models.NamespaceQueryResponse:
        """Validate a namespace-query envelope, retaining decimal-string epochs."""
        return self._model_request(
            models.NamespaceQueryResponse,
            "POST",
            "/v1/query/namespace",
            body=body,
            options={"retry": "rate_limited", **(options or {})},
        )

    def _sparql_text_envelope(
        self,
        query: str,
        *,
        cursor: str | None = None,
        reason: bool | None = None,
        entailment: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
        as_of_commit_seq: int | None = None,
        profile: bool = False,
        request: str | None = None,
    ) -> Any:
        """POST raw SPARQL text to ``/v1/query/sparql-text``; returns the envelope.

        Value in :class:`LbbClient`, awaitable in :class:`AsyncLbbClient`; the
        concrete :meth:`sparql` wrappers parse it into :class:`SparqlResults`.

        The query is read-only, so a retryable ``429`` (for example
        ``read_your_writes_pending`` while publication catches up to
        ``min_indexed_seq``) is retried within the client's retry budget. A
        ``5xx`` is not retried: a query that timed out would run again.
        """
        body: dict[str, Any] = {"query": query}
        if as_of_commit_seq is not None:
            body["as_of_commit_seq"] = as_of_commit_seq
        if cursor is not None:
            body["cursor"] = cursor
        if reason is not None:
            body["reason"] = reason
        if entailment is not None:
            body["entailment"] = entailment
        if limit is not None:
            body["limit"] = limit
        if offset is not None:
            body["offset"] = offset
        if profile:
            body["profile"] = True
        if request is not None:
            body["request"] = request
        # A5: the text dialect carries consistency/floor on the URL, not the body.
        params = self._consistency_params(consistency, min_indexed_seq)
        return self._request(
            "POST",
            "/v1/query/sparql-text",
            body=body,
            params=params or None,
            options={"retry": "rate_limited"},
        )

    # --- ontology ---

    def ontology_search(self, body: Body) -> Any:
        """Discover ontology concepts, terms, and relations."""
        return self._request("POST", "/v1/ontology/search", body=body)

    def ontology_resolve(self, body: Body) -> Any:
        """Resolve mentions to concepts/entities."""
        return self._request("POST", "/v1/ontology/resolve", body=body)

    def ontology_conformance(self, *, consistency: str | None = None) -> Any:
        """Read the durable ontology-conformance report.

        ``eventual`` serves the report referenced by the published read root.
        ``strong`` requires its validation watermark and ontology/shapes
        provenance to match current head; it never runs validation inline.
        """
        params = self._consistency_params(consistency, None)
        return self._request("GET", "/v1/ontology/conformance", params=params or None)

    def ontology_conformance_model(
        self, *, consistency: str | None = None
    ) -> models.SchemaAuditReport:
        """Ontology conformance report validated as ``SchemaAuditReport``."""
        params = self._consistency_params(consistency, None)
        return self._model_request(
            models.SchemaAuditReport,
            "GET",
            "/v1/ontology/conformance",
            params=params or None,
        )

    def ontology_view(self, *, counts: bool = False) -> Any:
        """The active ontology for the scoped graph: entity types and relations.

        Pass ``counts=True`` to include ``relation_defs[].edge_count`` — the
        number of current edges of each relation in the served snapshot — so
        you can see which declared relations are actually populated
        (``edge_count == 0`` is declared-but-unused). It is opt-in because the
        count costs a snapshot load; the field is omitted otherwise.
        """
        params = {"counts": "true"} if counts else None
        return self._request("GET", "/v1/ontology", params=params)

    def ontology_view_model(self, *, counts: bool = False) -> models.OntologyView:
        """Active ontology validated as ``OntologyView``."""
        params = {"counts": "true"} if counts else None
        return self._model_request(
            models.OntologyView, "GET", "/v1/ontology", params=params
        )

    def compact(
        self, *, min_tail_commits: int | None = None, max_segments: int | None = None
    ) -> Any:
        """Fold the WAL tail into snapshot segments."""
        return self._request(
            "POST",
            "/v1/graph/compact",
            params={"min_tail_commits": min_tail_commits, "max_segments": max_segments},
        )

    def demo_run(
        self,
        *,
        dataset: str | None = None,
        version: Literal["demo/1", "legacy"] = "demo/1"
    ) -> Any:
        """Run pinned RDF fixture checks, explicitly selecting and validating demo/1.

        A missing/partial/unsupported fixture never passes. This calls no model.
        Explicit legacy follows the finite response compatibility transition.
        """
        dataset = "semantic_graph" if dataset is None else dataset
        if version not in ("demo/1", "legacy"):
            raise ValueError("demo version must be demo/1 or legacy")
        if version == "demo/1":
            return _demo_current_response(self, dataset=dataset)
        return _checked_demo_response(
            self._request(
                "POST", "/v1/demo/run", params={"version": version, "dataset": dataset}
            ),
            version=version,
        )

    def demo_run_model(
        self, *, dataset: str | None = None
    ) -> models.DemoCurrentRunResponse:
        """Typed demo/1 result; also awaitable on the async client."""
        return _demo_current_response(
            self, dataset="semantic_graph" if dataset is None else dataset, typed=True
        )

    # --- inspection ---

    def status(self, *, version: Literal["status/1", "legacy"] | None = None) -> Any:
        """Status diagnostics. Explicit ``status/1`` is shape/version checked.

        Omitting ``version`` follows the server default (current on the first
        unified generation; legacy on older servers). Select ``status/1`` for
        checked current data or ``legacy`` for the finite compatibility window.
        Complete diagnostics and RDF/class readiness are independent signals.
        """
        if version not in (None, "status/1", "legacy"):
            raise ValueError("status version must be status/1 or legacy")
        payload = self._request("GET", "/v1/status", params={"version": version})
        return _checked_status_response(payload, version=version)

    def status_model(self) -> models.CurrentStatusResponse:
        """Typed bounded current status; refuses an older server's legacy 200."""
        return _checked_status_response(
            self._request("GET", "/v1/status", params={"version": "status/1"}),
            version="status/1",
            typed=True,
        )

    def metadata(
        self,
        *,
        include_indexes: bool | None = None,
    ) -> Any:
        """Graph footprint, WAL tail, and published-index coverage."""
        return self._request(
            "GET",
            "/v1/graph/metadata",
            params={
                "include_indexes": include_indexes,
            },
        )

    def metadata_model(
        self,
        *,
        include_indexes: bool | None = None,
    ) -> models.GraphMetadataResponse:
        """Graph metadata validated as ``GraphMetadataResponse``."""
        return self._model_request(
            models.GraphMetadataResponse,
            "GET",
            "/v1/graph/metadata",
            params={
                "include_indexes": include_indexes,
            },
        )

    def summary(
        self,
        *,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
    ) -> Any:
        """Graph counts and type/relation buckets. ``consistency`` /
        ``min_indexed_seq`` (A5) ride the URL query string."""
        return self._request(
            "GET",
            "/v1/graph/summary",
            params=self._consistency_params(consistency, min_indexed_seq) or None,
        )

    def summary_model(self) -> models.GraphSummaryResponse:
        """Graph counts validated as ``GraphSummaryResponse``."""
        return self._model_request(
            models.GraphSummaryResponse, "GET", "/v1/graph/summary"
        )

    def read_snapshot(self) -> Any:
        """Pinned published read root and same-epoch query/conformance lag."""
        return self._request("GET", "/v1/graph/read-snapshot")

    def read_snapshot_model(self) -> models.PublishedReadStatusResponse:
        """Published read status validated as ``PublishedReadStatusResponse``."""
        return self._model_request(
            models.PublishedReadStatusResponse,
            "GET",
            "/v1/graph/read-snapshot",
        )

    def schema_summary(self) -> Any:
        """Compact observed RDF schema attached to the immutable published
        base: class populations, resource- and literal-valued predicate
        counts, and bounded OWL/RDFS statements. ``literal_predicate_counts``
        is ``None`` when the stored summary artifact predates the field; the
        next full summary rebuild fills it."""
        return self._request("GET", "/v1/graph/schema-summary")

    def schema_summary_model(self) -> models.RdfSchemaSummaryResponse:
        """Observed schema validated as ``RdfSchemaSummaryResponse``."""
        return self._model_request(
            models.RdfSchemaSummaryResponse,
            "GET",
            "/v1/graph/schema-summary",
        )

    def planner_stats(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> Any:
        """The SPARQL planner's statistics for the published generation latest
        reads use: per-predicate triple and distinct counts (by triple count,
        paged by ``cursor``/``limit``, 200 by default and 500 at most),
        key-histogram, pair-count and trigram sidecars, and value-order index
        coverage. ``served_at_seq`` is ``None`` when the graph has no published
        generation."""
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        if limit is not None:
            params["limit"] = limit
        return self._request(
            "GET", "/v1/graph/planner-stats", params=params or None
        )

    def planner_stats_model(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> models.PlannerStatsResponse:
        """Planner statistics validated as ``PlannerStatsResponse``."""
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        if limit is not None:
            params["limit"] = limit
        return self._model_request(
            models.PlannerStatsResponse,
            "GET",
            "/v1/graph/planner-stats",
            params=params or None,
        )

    def publication_status(self) -> Any:
        """Automatic publication lifecycle, including pre-first-generation state."""
        return self._request("GET", "/v1/graph/publication-status")

    def managed_models(self) -> Any:
        """The managed models the platform uses per role (embedding, judge, rewriter)."""
        return self._request("GET", "/v1/managed-models")

    def model_activity(self, month: str | None = None) -> Any:
        """What each managed model did for the environment in one month.

        ``month`` is ``yyyy-mm`` (UTC); the current month by default. The
        answer holds totals, by day and by graph per feature (``index``,
        ``search``, ``fit``, ``judge``, ``training``) and model, the months
        with activity, and the model each feature uses now. An environment read:
        the graph scope is not used.
        """
        params = {"month": month} if month is not None else None
        return self._request("GET", "/v1/models/activity", params=params)

    def model_activity_model(
        self, month: str | None = None
    ) -> models.ModelActivityResponse:
        """Model activity validated as ``ModelActivityResponse``."""
        params = {"month": month} if month is not None else None
        return self._model_request(
            models.ModelActivityResponse,
            "GET",
            "/v1/models/activity",
            params=params,
        )

    def daily_activity(
        self,
        month: str | None = None,
        *,
        only_graph: str | None = None,
        only_namespace: str | None = None,
    ) -> Any:
        """The queries and the facts written of the environment in one month.

        The answer has a row per day and per graph. A query is a SPARQL read
        or a query over a namespace or a dataset (a failed one counts, with
        ``query_errors``). A fact is a statement a commit added. ``month`` is
        ``yyyy-mm`` (UTC); the current month by default. ``only_graph`` narrows
        the answer to one graph and ``only_namespace`` to the graphs of one
        catalog namespace and below it, not both. An environment read: the
        client's graph scope is not used.
        """
        return self._request(
            "GET",
            "/v1/activity/daily",
            params=_daily_activity_params(month, only_graph, only_namespace),
        )

    def daily_activity_model(
        self,
        month: str | None = None,
        *,
        only_graph: str | None = None,
        only_namespace: str | None = None,
    ) -> models.DailyActivityResponse:
        """Daily activity validated as ``DailyActivityResponse``."""
        return self._model_request(
            models.DailyActivityResponse,
            "GET",
            "/v1/activity/daily",
            params=_daily_activity_params(month, only_graph, only_namespace),
        )

    def model_budget(self, month: str | None = None) -> Any:
        """The environment's monthly model budget.

        The limit, what the month spent and what is left, the state against
        the warning line (``ok``, ``warning``, ``spent``, ``unlimited`` or
        ``not_recorded``), and the spend by feature, model and day. The spend
        is an estimate at list prices, not an invoice. ``month`` is ``yyyy-mm``
        (UTC); the current month by default. An environment read: the client's
        graph scope is not used.
        """
        return self._request(
            "GET",
            "/v1/models/budget",
            params={"month": month} if month is not None else None,
        )

    def model_budget_model(
        self, month: str | None = None
    ) -> models.ModelBudgetResponse:
        """The model budget validated as ``ModelBudgetResponse``."""
        return self._model_request(
            models.ModelBudgetResponse,
            "GET",
            "/v1/models/budget",
            params={"month": month} if month is not None else None,
        )

    def publication_status_model(self) -> models.PublicationStatusResponse:
        """Publication lifecycle validated as ``PublicationStatusResponse``."""
        return self._model_request(
            models.PublicationStatusResponse,
            "GET",
            "/v1/graph/publication-status",
        )

    def activity(self) -> Any:
        """Background work on the graph: publication, compaction, query
        statistics, validation, embeddings, and imports, exports, forks and
        index upgrades. Needs the server capability ``graph_activity_v1``."""
        return self._request("GET", "/v1/graph/activity")

    def activity_model(self) -> models.GraphActivityResponse:
        """Background work validated as ``GraphActivityResponse``."""
        return self._model_request(
            models.GraphActivityResponse,
            "GET",
            "/v1/graph/activity",
        )

    def list_graphs(self) -> Any:
        """List the graphs under the scoped tenant."""
        return self._request("GET", "/v1/graphs")

    def list_graphs_model(self) -> models.GraphListResponse:
        """List graphs with a typed ``GraphListResponse``."""
        return self._model_request(models.GraphListResponse, "GET", "/v1/graphs")

    def workflow_delete_instance(
        self, workflow_id: str
    ) -> models.WorkflowInstanceDeleteResponse:
        """Delete a message workflow instance with its turns and history.

        ``deleted`` is false when no instance had the id, or when a retry
        finished an earlier delete. The id can be created again afterwards.
        """
        return self._model_request(
            models.WorkflowInstanceDeleteResponse,
            "POST",
            "/v1/workflows/instances/delete",
            body={"workflow_id": workflow_id},
            options={"retry": True},
        )

    def _model_request(
        self,
        model_cls: type[ModelT],
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        content: Any | None = None,
        content_type: str | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        raise NotImplementedError

    def _bytes_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """A request whose 2xx body is returned as bytes (a file's content);
        the async client returns an awaitable."""
        raise NotImplementedError

    def _download_request(
        self,
        path: str,
        dest: str | os.PathLike[str],
        *,
        params: Mapping[str, Any] | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """``GET`` ``path`` and write its 2xx body to ``dest`` as it arrives;
        the number of bytes written (an awaitable on the async client)."""
        raise NotImplementedError

    def _file_head_request(
        self,
        path: str,
        sha256: str,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> Any:
        """``HEAD`` ``path``: a file's length, type and digest (an awaitable
        on the async client)."""
        raise NotImplementedError

    def _page_request(self, row_model: type[RowT], payload: Any) -> Any:
        raise NotImplementedError

    def sparql(
        self,
        query: str,
        *,
        cursor: str | None = None,
        reason: bool | None = None,
        entailment: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
        as_of_commit_seq: int | None = None,
        profile: bool = False,
        request: str | None = None,
    ) -> Any:
        """Run SPARQL text; concrete transports return or await parsed results."""
        raise NotImplementedError


class _GraphNamespace(_StarterWorkflowMethods):
    def __init__(self, client: _BaseLbbClient, graph: str) -> None:
        self._client = client
        self._graph = graph
        from ._records import RecordsNamespace

        self.records = RecordsNamespace(client, graph)
        self.facts = _FactsNamespace(client, graph)
        self.ontology = _OntologyNamespace(client, graph)
        # Files of this graph and their parsed pages.
        self.files = _FilesNamespace(client, graph)

    def _workflows_client(self) -> _BaseLbbClient:
        return self._client

    def _workflows_scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return _graph_scoped(self._graph, params)

    def delete(self, *, confirm: str) -> models.GraphDeleteResponse:
        """Delete and deregister this whole graph."""
        return self._client._model_request(
            models.GraphDeleteResponse,
            "POST",
            "/v1/graph/delete",
            params={"graph": self._graph, "confirm": confirm},
            options={"retry": True},
        )

    def publication_status(self) -> Any:
        """Read server-managed publication progress for this graph."""
        return self._client._request(
            "GET",
            "/v1/graph/publication-status",
            params={"graph": self._graph},
        )

    def publication_status_model(self) -> models.PublicationStatusResponse:
        """Read typed publication progress for this graph."""
        return self._client._model_request(
            models.PublicationStatusResponse,
            "GET",
            "/v1/graph/publication-status",
            params={"graph": self._graph},
        )

    def activity(self) -> Any:
        """Read the background work on this graph."""
        return self._client._request(
            "GET",
            "/v1/graph/activity",
            params={"graph": self._graph},
        )

    def activity_model(self) -> models.GraphActivityResponse:
        """Read the typed background work on this graph."""
        return self._client._model_request(
            models.GraphActivityResponse,
            "GET",
            "/v1/graph/activity",
            params={"graph": self._graph},
        )

    def planner_stats(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> Any:
        """Read the SPARQL planner's statistics for this graph."""
        params: dict[str, Any] = {"graph": self._graph}
        if cursor is not None:
            params["cursor"] = cursor
        if limit is not None:
            params["limit"] = limit
        return self._client._request(
            "GET", "/v1/graph/planner-stats", params=params
        )

    def index_upgrade_plan(
        self, *, target: str | None = None
    ) -> models.IndexUpgradePlan:
        """The plan of optional index upgrades the published generation can
        take: per-table state against the server's baked recipe, and the bytes
        a build would add. ``target`` pins an older recipe to inspect it."""
        params: dict[str, Any] = {"graph": self._graph}
        if target is not None:
            params["target"] = target
        return self._client._model_request(
            models.IndexUpgradePlan,
            "GET",
            "/v1/graph/index-upgrade",
            params=params,
        )

    def index_upgrade(
        self,
        *,
        dry_run: bool | None = None,
        target: str | None = None,
        retry_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.IndexUpgradeResponse:
        """Plan, or with ``dry_run=False`` queue, the durable maintenance work
        that builds the recipe's value-order and other tables."""
        body: dict[str, Any] = {}
        if dry_run is not None:
            body["dry_run"] = dry_run
        if target is not None:
            body["target"] = target
        if retry_id is not None:
            body["retry_id"] = retry_id
        return self._client._model_request(
            models.IndexUpgradeResponse,
            "POST",
            "/v1/graph/index-upgrade",
            params={"graph": self._graph},
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("graph.index-upgrade"),
        )

    def index_upgrade_job(self, job_id: str) -> Any:
        """Poll the continuation of one queued index upgrade by job id."""
        params: dict[str, Any] = {"graph": self._graph, "job_id": job_id}
        return self._client._request(
            "GET", "/v1/graph/index-upgrade/job", params=params
        )

    def wait_for_published(
        self,
        target_seq: int,
        *,
        timeout: float = 30.0,
        poll_interval: float = 0.25,
    ) -> models.PublicationStatusResponse:
        """Wait for this graph to publish an exact target sequence."""
        if target_seq < 0:
            raise ValueError("target_seq must be non-negative")
        if timeout < 0 or poll_interval < 0:
            raise ValueError("timeout and poll_interval must be non-negative")
        deadline = time.monotonic() + timeout
        while True:
            status = self.publication_status_model()
            if _publication_reached(status, target_seq):
                return status
            if status.state == models.PublicationState.blocked:
                raise RuntimeError(
                    f"publication blocked at {status.current_stage or 'unknown stage'}: "
                    f"{status.retry.message}"
                )
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(
                    f"publication did not reach {target_seq} within {timeout}s "
                    f"(state={status.state.value}, head={status.head_seq}, "
                    f"target={status.target_seq}, published={status.published_seq}, "
                    f"stage={status.current_stage or 'unknown'})"
                )
            retry_after = status.retry.retry_after_ms / 1000
            time.sleep(min(max(poll_interval, retry_after), deadline - now))

    def retract(
        self, body: Body, *, idempotency_key: str | None = None,
        expected_graph_epoch: str | None = None,
    ) -> Any:
        """Retract edges/entities from the scoped graph. See :meth:`LbbClient.retract`."""
        return self._client._run_flow(
            self._client._retract_flow(
                body,
                params={
                    "graph": self._graph,
                    "expected_graph_epoch": expected_graph_epoch,
                },
                idempotency_key=idempotency_key
                or self._client.idempotency_key("retract"),
            )
        )

    def retract_model(
        self, body: Body, *, idempotency_key: str | None = None,
        expected_graph_epoch: str | None = None,
    ) -> models.GraphRetractResponse:
        """Retract and validate the response as ``GraphRetractResponse``."""
        return self._client._run_flow(
            self._client._retract_flow(
                body,
                params={
                    "graph": self._graph,
                    "expected_graph_epoch": expected_graph_epoch,
                },
                idempotency_key=idempotency_key
                or self._client.idempotency_key("retract"),
                model=models.GraphRetractResponse,
            )
        )


class _FactsNamespace:
    def __init__(self, client: _BaseLbbClient, graph: str) -> None:
        self._client = client
        self._graph = graph

    def create(self, body: Body, *, idempotency_key: str | None = None) -> Any:
        """Commit facts. See :meth:`LbbClient.commit` for a graph that stores RDF."""
        return self._client._run_flow(
            self._client._facts_flow(
                body,
                params={"graph": self._graph},
                idempotency_key=idempotency_key
                or self._client.idempotency_key("facts.create"),
            )
        )

    def create_model(
        self, body: Body, *, idempotency_key: str | None = None
    ) -> models.GraphCommitResponse:
        """Create facts and validate the response as ``GraphCommitResponse``."""
        return self._client._run_flow(
            self._client._facts_flow(
                body,
                params={"graph": self._graph},
                idempotency_key=idempotency_key
                or self._client.idempotency_key("facts.create"),
                model=models.GraphCommitResponse,
            )
        )

    def import_ndjson(
        self,
        lines: Sequence[Mapping[str, Any]] | str,
        *,
        batch: int | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        expected_graph_epoch: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Bulk-load a dataset as NDJSON. See :meth:`LbbClient.import_ndjson`."""
        ndjson = (
            lines
            if isinstance(lines, str)
            else "\n".join(json.dumps(_coerce_body(line)) for line in lines)
        )
        return self._client._request(
            "POST",
            "/v1/graph/import",
            params={
                "graph": self._graph,
                "batch": batch,
                "strict": strict,
                "observed_at": observed_at,
                "expected_graph_epoch": expected_graph_epoch,
            },
            content=ndjson,
            content_type="application/x-ndjson",
            idempotency_key=idempotency_key or self._client.idempotency_key("import"),
        )

    def import_rdf(
        self,
        rdf: str,
        *,
        format: str = "ntriples",
        base_iri: str | None = None,
        graph_uri: str | None = None,
        blank_node_scope: str | None = None,
        batch: int | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        resource_type: str | None = None,
        edge_idempotency: str | None = None,
        build: bool | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Bulk-load N-Triples, Turtle, N-Quads, or TriG. See :meth:`LbbClient.import_rdf`."""
        content_types = {
            "ntriples": "application/n-triples",
            "turtle": "text/turtle",
            "nquads": "application/n-quads",
            "trig": "application/trig",
        }
        if format not in content_types:
            raise ValueError("format must be 'ntriples', 'turtle', 'nquads', or 'trig'")
        return self._client._request(
            "POST",
            "/v1/graph/import/rdf",
            params={
                "graph": self._graph,
                "batch": batch,
                "strict": strict,
                "observed_at": observed_at,
                "format": format,
                "base_iri": base_iri,
                "graph_uri": graph_uri,
                "blank_node_scope": blank_node_scope,
                "resource_type": resource_type,
                "edge_idempotency": edge_idempotency,
                "build": "false" if build is False else None,
            },
            content=rdf,
            content_type=content_types[format],
            idempotency_key=idempotency_key
            or self._client.idempotency_key("import-rdf"),
        )

    def import_rdf_many(
        self,
        documents: Sequence[str],
        *,
        format: str = "ntriples",
        base_iri: str | None = None,
        graph_uri: str | None = None,
        blank_node_scope: str | None = None,
        batch: int | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        resource_type: str | None = None,
        edge_idempotency: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Import RDF documents as truth-only chunks, then advance one final publication fence."""
        if not documents:
            raise ValueError("import_rdf_many requires at least one document")
        imports = []
        for index, document in enumerate(documents):
            imports.append(
                self.import_rdf(
                    document,
                    format=format,
                    base_iri=base_iri,
                    graph_uri=graph_uri,
                    blank_node_scope=blank_node_scope,
                    batch=batch,
                    strict=strict,
                    observed_at=observed_at,
                    resource_type=resource_type,
                    edge_idempotency=edge_idempotency,
                    build=index == len(documents) - 1,
                    idempotency_key=(
                        f"{idempotency_key}:{index + 1}" if idempotency_key else None
                    ),
                )
            )
        final = imports[-1]
        return {
            "imports": imports,
            "final_sequence": final.get("committed_commit_seq"),
            "publication": final.get("published_generation"),
        }


def _decision(reason: str, author: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {"reason": reason}
    if author is not None:
        body["author"] = author
    return body


def _graph_scoped(graph: str | None, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Query parameters with ``graph`` set when a namespace is graph-scoped.

    The client adds its own default graph first, so this one wins."""
    scoped = dict(params or {})
    if graph is not None:
        scoped["graph"] = graph
    return scoped


class _OntologyStartersNamespace:
    """Ontology starters: versioned base ontologies a graph starts from.

    ``list`` and ``get`` answer for a graph that does not exist yet. The status
    compares a starter's terms with the graph's ontology.
    """

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        self._client = client
        self._graph = graph

    def list(self) -> models.OntologyStarterList:
        """Every starter with its status on the graph."""
        return self._client._model_request(
            models.OntologyStarterList,
            "GET",
            "/v1/ontology/starters",
            params=_graph_scoped(self._graph, None),
        )

    def get(
        self, starter: str, *, version: str | None = None
    ) -> models.OntologyStarterDetail:
        """One starter's document, status and ``missing_ops``.

        ``version`` picks a version of a base ontology; omitted, the highest.
        A built-in starter has one version.
        """
        return self._client._model_request(
            models.OntologyStarterDetail,
            "GET",
            "/v1/ontology/starters/detail",
            params=_graph_scoped(
                self._graph,
                {"starter": starter, "version": version},
            ),
        )

    def apply(
        self,
        starter: str,
        *,
        dry_run: bool = False,
        expected_ontology_version: int | None = None,
        version: str | None = None,
    ) -> models.OntologyStarterApplyResponse:
        """Add what the graph lacks of a starter in one ontology version.

        A relation the graph has is widened. Applying again answers
        ``no_op: True``, so a retry is safe. A term the graph holds differently
        fails with ``409 starter_conflict`` and writes nothing. ``version``
        picks a version of a base ontology; omitted, the highest.
        """
        body: dict[str, Any] = {"starter": starter}
        if version is not None:
            body["version"] = version
        if dry_run:
            body["dry_run"] = True
        if expected_ontology_version is not None:
            body["expected_ontology_version"] = expected_ontology_version
        return self._client._model_request(
            models.OntologyStarterApplyResponse,
            "POST",
            "/v1/ontology/starters/apply",
            params=_graph_scoped(self._graph, None),
            body=body,
            options={"retry": True},
        )

    def update(
        self, starter: str, *, version: str | None = None
    ) -> models.OntologyStarterUpdateResponse:
        """File what the graph lacks of a starter as one change suggestion.

        The suggestion is keyed ``starter:<id>/<version>``: asking again
        returns the same one. ``version`` is as for ``apply``.
        """
        body: dict[str, Any] = {"starter": starter}
        if version is not None:
            body["version"] = version
        return self._client._model_request(
            models.OntologyStarterUpdateResponse,
            "POST",
            "/v1/ontology/starters/update",
            params=_graph_scoped(self._graph, None),
            body=body,
            options={"retry": True},
        )


class _OntologyBasesNamespace:
    """The base ontologies a developer stores in the environment.

    Behind the server's ``LBB_ONTOLOGY_BASES`` flag: a server with the flag off
    answers ``404``. A base uses the starter document form. Its ``id`` is the
    prefix of its terms (``acme.Agreement``), and a stored version never
    changes. A graph applies a base through ``ontology.starters``.
    """

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        self._client = client
        self._graph = graph

    def store(
        self, document: models.OntologyStarterDocument | Mapping[str, Any]
    ) -> models.OntologyBaseStoreResponse:
        """Store one version of a base.

        The version must be higher than every stored one and a superset of the
        highest (``409 base_not_superset``). Storing the same document again
        answers ``created: False``, so a retry is safe. A different document
        under a stored version fails with ``409 base_version_exists``.
        """
        if isinstance(document, Mapping):
            document = models.OntologyStarterDocument.model_validate(document)
        return self._client._model_request(
            models.OntologyBaseStoreResponse,
            "POST",
            "/v1/ontology/bases",
            params=_graph_scoped(self._graph, None),
            body={"document": document.model_dump(mode="json", exclude_none=True)},
            options={"retry": True},
        )

    def list(self) -> models.OntologyBaseList:
        """The bases of the environment with their stored versions."""
        return self._client._model_request(
            models.OntologyBaseList,
            "GET",
            "/v1/ontology/bases",
            params=_graph_scoped(self._graph, None),
        )

    def get(
        self, base: str, *, version: str | None = None
    ) -> models.OntologyBaseDetail:
        """One stored version: the document with its local term names.

        ``version`` omitted, the highest stored one.
        """
        return self._client._model_request(
            models.OntologyBaseDetail,
            "GET",
            "/v1/ontology/bases/detail",
            params=_graph_scoped(self._graph, {"base": base, "version": version}),
        )

    def terms(self, base: str, *, version: str | None = None) -> StarterTerms:
        """The terms of a stored version, with the IRIs SPARQL uses.

        Keyed by local name, with qualified names in ``name`` and the
        references. For attribute access that a type checker reads, generate a
        module from the document with ``gen-starter-terms.mjs --base``.
        """
        return base_terms(self.get(base, version=version).document)


class _FitSourcesNamespace:
    """Fit from text: fit sources declared on classes.

    A fit source names the properties of a class that hold text
    (transcripts, documents), like an embedding. A job reads the text of
    every instance, proposes ontology changes with verified quotes, and files
    them as suggestions (origin id ``fit:<name>``). Nothing changes the
    ontology until a suggestion is accepted.
    """

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        self._client = client
        self._graph = graph

    def _scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return _graph_scoped(self._graph, params)

    @staticmethod
    def _declaration(
        class_: str,
        name: str | None,
        from_: Sequence[str | Mapping[str, Any]] | None,
        exclude: Sequence[str] | None,
        context: str | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"class": class_}
        if name is not None:
            body["name"] = name
        if from_ is not None:
            body["from"] = list(from_)
        if exclude is not None:
            body["exclude"] = list(exclude)
        if context is not None:
            body["context"] = context
        return body

    def list(self) -> Any:
        """Every fit source of the graph with its status, and the environment's budget."""
        return self._client._request(
            "GET", "/v1/ontology/fit-sources", params=self._scope()
        )

    def get(self, name: str) -> Any:
        """One fit source: progress, lag, counters, spend, suggestions, last error."""
        return self._client._request(
            "GET", "/v1/ontology/fit-sources", params=self._scope({"name": name})
        )

    def declare(
        self,
        class_: str,
        *,
        name: str | None = None,
        from_: Sequence[str | Mapping[str, Any]] | None = None,
        exclude: Sequence[str] | None = None,
        context: str | None = None,
    ) -> Any:
        """Declare or change the fit source of a class (``PUT /v1/ontology/fit-sources``).

        ``from_`` (the wire field ``from``) takes the paths of an embedding
        (``"transcript"``, ``"label"``, ``"about/label"``); without it the
        server picks the long text facts. ``context`` is one sentence about
        the text. On an existing source only what you name changes; the same
        declaration again is a no-op.
        """
        return self._client._request(
            "PUT",
            "/v1/ontology/fit-sources",
            params=self._scope(),
            body=self._declaration(class_, name, from_, exclude, context),
        )

    def preview(
        self,
        class_: str,
        *,
        name: str | None = None,
        from_: Sequence[str | Mapping[str, Any]] | None = None,
        exclude: Sequence[str] | None = None,
        context: str | None = None,
        sample: int | None = None,
        iris: Sequence[str] | None = None,
        propose: bool = False,
    ) -> Any:
        """The text the fit would read for a few instances. With
        ``propose=True`` the models run on up to 3 instances and the
        proposals come back with their checks; nothing is filed."""
        body = self._declaration(class_, name, from_, exclude, context)
        if sample is not None:
            body["sample"] = sample
        if iris is not None:
            body["iris"] = list(iris)
        if propose:
            body["propose"] = True
        return self._client._request(
            "POST", "/v1/ontology/fit-sources/preview", params=self._scope(), body=body
        )

    def refresh(self, name: str) -> Any:
        """Ask the fit job to run now; returns the status at once (``queued``)."""
        return self._client._request(
            "POST",
            "/v1/ontology/fit-sources/refresh",
            params=self._scope({"name": name}),
        )

    def delete(self, name: str) -> Any:
        """Remove a fit source. Its suggestions stay in the inbox."""
        return self._client._request(
            "DELETE",
            "/v1/ontology/fit-sources",
            params=self._scope({"name": name, "confirm": name}),
        )


_SHA256 = re.compile(r"[0-9a-f]{64}")

FileData = bytes | bytearray | memoryview | str | os.PathLike[str]
"""What ``files.upload`` takes: the bytes, or the path of a file to read."""

_UPLOAD_CHUNK_BYTES = 1024 * 1024
"""The bytes ``files.upload`` reads from a file at a time while it sends it."""


@dataclass(frozen=True)
class _PathUpload:
    """An upload body read from a file on disk while it is sent, so the file
    is never held whole. The client turns it into chunks it can send again on
    a retry."""

    path: str
    size: int


class _FileChunks:
    """A file's bytes in chunks, read again from the start each time they are
    iterated (a retry sends the file again)."""

    def __init__(self, path: str) -> None:
        self._path = path

    def __iter__(self) -> Iterator[bytes]:
        with open(self._path, "rb") as handle:
            while chunk := handle.read(_UPLOAD_CHUNK_BYTES):
                yield chunk


FileByteRange = tuple[int | None, int | None]
"""One byte range of a file, 0-based, as HTTP names it: ``(start, end)``
with both bytes included, ``(start, None)`` from ``start`` to the end, and
``(None, n)`` for the last ``n`` bytes."""


def _range_header(range_: FileByteRange) -> str:
    """The ``Range`` header of a byte range: ``bytes=a-b``, ``bytes=a-`` or
    ``bytes=-n``."""
    start, end = range_

    def index(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a byte index (0 or more)")

    if start is None:
        if end is None:
            raise ValueError("a range needs a start, an end or both")
        index(end, "the suffix length")
        if end == 0:
            raise ValueError("the suffix length must be 1 or more")
        return f"bytes=-{end}"
    index(start, "start")
    if end is None:
        return f"bytes={start}-"
    index(end, "end")
    if end < start:
        raise ValueError("end must not be below start")
    return f"bytes={start}-{end}"


def _range_options(range_: FileByteRange | None) -> RequestOptions | None:
    if range_ is None:
        return None
    return {"headers": {"range": _range_header(range_)}}


def _open_download(dest: str | os.PathLike[str]) -> tuple[IO[bytes], str]:
    """A temporary file beside ``dest`` for a download, and its path."""
    directory = os.path.dirname(os.path.abspath(os.fspath(dest)))
    descriptor, temp = tempfile.mkstemp(prefix=".lbb-download-", dir=directory)
    return os.fdopen(descriptor, "wb"), temp


def _discard_download(temp: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(temp)


def _write_chunks(chunks: Iterable[bytes], dest: str | os.PathLike[str]) -> int:
    """Write ``chunks`` to a temporary file beside ``dest``, then put it in
    place of ``dest``; the number of bytes written."""
    handle, temp = _open_download(dest)
    written = 0
    try:
        with handle:
            for chunk in chunks:
                handle.write(chunk)
                written += len(chunk)
        os.replace(temp, os.fspath(dest))
    except BaseException:
        _discard_download(temp)
        raise
    return written


def _file_head(headers: httpx.Headers, sha256: str) -> dict[str, Any]:
    """What ``files.head`` answers, from the headers of ``HEAD
    /v1/files/content``."""
    try:
        length = int(headers.get("content-length", "0"))
    except ValueError:
        length = 0
    etag = headers.get("etag", "").removeprefix("W/").strip('"')
    return {
        "bytes": max(0, length),
        "content_type": headers.get("content-type", "application/octet-stream"),
        "sha256": etag or sha256,
    }


def _sha256_of(sha256: str) -> str:
    """A file's SHA-256 as the routes take it: 64 hex characters, lower case."""
    value = sha256.strip().lower()
    if not _SHA256.fullmatch(value):
        raise ValueError(f"sha256 must be 64 hexadecimal characters, got {sha256!r}")
    return value


def _page_index(value: int | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or value < 0):
        raise ValueError(f"{name} must be a page index (0 or more)")


def _row_number(value: int | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or value < 1):
        raise ValueError(f"{name} must be a row number (1 or more)")


class _FilesNamespace:
    """Files of a records graph (``/v1/files*``).

    A file is a document the graph holds: its bytes, stored once under their
    SHA-256, and a ``Document`` entity the graph's facts can point at. The
    document workflows read files: ``documents.parse`` reads the text layer
    of each PDF into pages, with every line and word and its box on the
    page, and ``documents.link`` connects mentions of the same thing across
    the documents. The methods return the JSON answers (an
    awaitable on :class:`AsyncLbbClient`); validate one with
    ``models.FileUploadResponse``, ``models.FileList``, ``models.FileCounts``
    or ``models.FilePages``.
    """

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        self._client = client
        self._graph = graph

    def _scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return _graph_scoped(self._graph, params)

    def upload(
        self,
        data: FileData,
        *,
        name: str | None = None,
        content_type: str | None = None,
        language: str | None = None,
        schema: str | None = None,
    ) -> Any:
        """Upload a file (``POST /v1/files?name=``, at most 1 GiB by default;
        a larger file raises :class:`LbbError` 413 ``file_too_large``). An
        empty file is a file.

        ``data`` is the bytes, or the path of a file to read (``str`` or a
        path object). ``name`` is the name the graph lists; a path's own file
        name by default. ``content_type`` defaults to the type the path's
        extension names, else ``application/octet-stream``; the server
        recognizes a PDF by its bytes. ``language`` (the natural language of
        the content, a BCP 47 tag such as ``"en"`` or ``"de-CH"``, at most 64
        characters) and ``schema`` (a name or a URL, at most 256) describe
        the content further; the ``Document`` stores each one given,
        and keeps the earlier upload's when a later one gives none. The
        server stores the bytes once and commits a ``Document`` entity for
        them, with a ``Content`` entity for the bytes. The same bytes under
        the same name again change nothing (``created`` is false), so a
        failed call is retried.
        """
        content: bytes | _PathUpload
        if isinstance(data, (str, os.PathLike)):
            path = os.fspath(data)
            # Sent from the file in chunks: a file of 1 GiB is never in memory.
            content = _PathUpload(path, os.path.getsize(path))
            name = name if name is not None else os.path.basename(path)
            if content_type is None:
                content_type = mimetypes.guess_type(path)[0]
        else:
            content = bytes(data)
        if not name or not name.strip():
            raise ValueError("files.upload needs the file's name")
        params: dict[str, Any] = {"name": name}
        if language is not None:
            params["language"] = language
        if schema is not None:
            params["schema"] = schema
        return self._client._request(
            "POST",
            "/v1/files",
            params=self._scope(params),
            content=content,
            content_type=content_type or "application/octet-stream",
            options={"retry": True},
        )

    def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        parse_status: str | None = None,
        name: str | None = None,
        dataset: str | None = None,
    ) -> Any:
        """One page of the graph's files (``GET /v1/files``), the newest
        upload first, with what the parse made of each (``parse``:
        ``status``, ``page_count``, ``parser``).

        Without ``limit``, the newest 1,000 (``limit`` is 1 to 1,000). Pass
        the answer's ``next`` as ``after`` for the next page; a page can
        hold fewer than ``limit`` files while ``next`` is set, and the list
        ends when no ``next`` comes back.

        ``parse_status`` (``parsed``, ``unsupported``, ``failed``, or
        ``waiting`` for a file without one) and ``name`` (a part of the
        name, in any case) filter the list: the server reads the
        ``Document`` facts of the published generation for the page, and
        ``as_of_commit_seq`` names the commit it read.

        ``dataset`` (``ds_…``) lists the files of a ``boxes`` dataset in the
        order of its items; ``datasets`` in the answer holds each file's place
        in the dataset (the item's ``item`` name, ``status`` and ``boxes``
        count), in the same order as ``files``. It takes no other filter.
        """
        if limit is not None and (isinstance(limit, bool) or not 1 <= limit <= 1000):
            raise ValueError("limit must be 1 to 1000")
        return self._client._request(
            "GET",
            "/v1/files",
            params=self._scope(
                {
                    "limit": limit,
                    "after": after or None,
                    "parse_status": parse_status or None,
                    "name": name or None,
                    "dataset": dataset or None,
                }
            ),
        )

    def upload_url(
        self,
        *,
        name: str,
        bytes: int,
        sha256: str,
        media: str,
        batch: bool | None = None,
    ) -> Any:
        """A signed URL to upload one File without the client's own credential
        (``POST /v1/files/upload-url``), for a caller that cannot stream the bytes
        itself, such as an agent on a hosted endpoint: send the bytes in the body
        of a ``PUT`` to the URL. The URL takes exactly the bytes named here (their
        size and SHA-256), for 15 minutes, and stores the File as :meth:`upload`
        does. It needs the server's ``LBB_EXAMPLES_DATASETS`` setting on for the
        environment (else :class:`LbbError` 409 ``examples_not_enabled``).
        **The URL is a credential: do not log it.** The answer is a
        :class:`lbb.FileUploadUrl`, which leaves the URL out of its ``repr``;
        :func:`lbb.redact_upload_url` makes a form that is safe to print. With
        ``batch=True`` the URL takes an archive (``.tar`` or ``.tar.zst``), which is
        stored as one File; an import turns its entries into items."""
        return _request_upload_url(
            self._client,
            name=name,
            bytes=bytes,
            sha256=sha256,
            media=media,
            batch=batch,
            params=self._scope(),
        )

    def datasets(self, sha256: str) -> Any:
        """The ``boxes`` datasets that hold one file
        (``GET /v1/files/datasets``), newest dataset first, at most 100: for
        each, the item's name, its status and how many boxes and ignore
        regions it has. A dataset made before graph storage and not written
        since is not searched. Validate with ``models.FileDatasetList``."""
        return self._client._request(
            "GET",
            "/v1/files/datasets",
            params=self._scope({"sha256": _sha256_of(sha256)}),
        )

    def get(self, sha256: str, *, deleted: bool = False) -> Any:
        """One file's record (``GET /v1/files/record``), read from one
        object: its name, type, size, upload time, ``Document`` IRI and
        parse. A SHA-256 the graph has no file for, or a deleted file,
        answers ``404 file_not_found``. With ``deleted=True`` a deleted file
        answers until its content is reclaimed (``deleted_at``), and every
        answer names the facts whose evidence cites the file (``cited_by``,
        at most 20): what ``delete(sha256, purge=True)`` retracts. Validate
        with ``models.FileRecord``."""
        return self._client._request(
            "GET",
            "/v1/files/record",
            params=self._scope(
                {"sha256": _sha256_of(sha256), "deleted": "true" if deleted else None}
            ),
        )

    def counts(self) -> Any:
        """The graph's files by parse status (``GET /v1/files/counts``): a
        count over the ``Document`` entities of the published generation,
        with the commit it holds (``as_of_commit_seq``). A file with no parse
        yet counts as ``waiting``. Validate with ``models.FileCounts``."""
        return self._client._request("GET", "/v1/files/counts", params=self._scope())

    def content(self, sha256: str, *, range: FileByteRange | None = None) -> Any:
        """A file's bytes (``GET /v1/files/content``), as ``bytes``, or the
        bytes of one ``range`` (:data:`FileByteRange`). A range past the end
        ends at the end; a range with no byte of the file raises
        :class:`LbbError` 416 ``range_not_satisfiable``. The answer is held
        whole: write a large file to disk with :meth:`download`."""
        return self._client._bytes_request(
            "GET",
            "/v1/files/content",
            params=self._scope({"sha256": _sha256_of(sha256)}),
            options=_range_options(range),
        )

    def download(
        self,
        sha256: str,
        path: str | os.PathLike[str],
        *,
        range: FileByteRange | None = None,
    ) -> Any:
        """Write a file's bytes (or one ``range`` of them) to ``path`` as they
        arrive, so a large file is never held whole, and return the number of
        bytes written. The bytes go to a temporary file beside ``path``, which
        replaces ``path`` once they are all there. A ``429`` or a ``5xx``
        before the bytes start is retried; the transfer is not."""
        return self._client._download_request(
            "/v1/files/content",
            path,
            params=self._scope({"sha256": _sha256_of(sha256)}),
            options=_range_options(range),
        )

    def head(self, sha256: str) -> Any:
        """A file's length, content type and SHA-256 without its bytes
        (``HEAD /v1/files/content``): ``{"bytes", "content_type",
        "sha256"}``. A missing file raises :class:`LbbError` with status
        404."""
        sha = _sha256_of(sha256)
        return self._client._file_head_request(
            "/v1/files/content", sha, params=self._scope({"sha256": sha})
        )

    def sheets(
        self,
        sha256: str,
        *,
        sheet: str | None = None,
        from_: int | None = None,
        to: int | None = None,
    ) -> Any:
        """The sheets of an XLSX workbook, or the rows of one sheet
        (``GET /v1/files/sheets``).

        Without ``sheet``: every sheet with its name, state and size, and
        no rows. With ``sheet``: that sheet's rows ``from_`` to ``to`` (A1
        rows from 1, both included; the answer's ``next`` names the row to go
        on from). A cell has the ``value`` its file stores, as text, and its
        ``formula`` apart: LBB never calculates a formula. The first read of
        a workbook parses it in a bounded child process; a workbook past a
        limit answers ``400 xlsx_refused``, a file that is no workbook
        ``400 file_not_spreadsheet``. Name a place in evidence with
        :func:`lbb.spreadsheet.spreadsheet_fragment`.
        """
        _row_number(from_, "from_")
        _row_number(to, "to")
        if from_ is not None and to is not None and to < from_:
            raise ValueError("to must not be below from_")
        if sheet is None and (from_ is not None or to is not None):
            raise ValueError("from_ and to need a sheet")
        return self._client._request(
            "GET",
            "/v1/files/sheets",
            params=self._scope(
                {"sha256": _sha256_of(sha256), "sheet": sheet, "from": from_, "to": to}
            ),
        )

    def pages(
        self, sha256: str, *, from_: int | None = None, to: int | None = None
    ) -> Any:
        """The parsed pages ``from_`` to ``to`` of a file
        (``GET /v1/files/pages``), 0-based; ``to`` is the first page not
        returned (default ``from_ + 10``, at most 50 pages per call).

        Each page has its size in PDF points and its lines, each line with
        its id (``p1-l114``), text, ``box`` and words. A box is
        ``[x0, y0, x1, y1]`` normalized to the page (0 to 1, origin top
        left). A file that ``documents.parse`` has not read answers
        ``404 file_not_parsed``.
        """
        _page_index(from_, "from_")
        _page_index(to, "to")
        if from_ is not None and to is not None and to < from_:
            raise ValueError("to must not be below from_")
        return self._client._request(
            "GET",
            "/v1/files/pages",
            params=self._scope({"sha256": _sha256_of(sha256), "from": from_, "to": to}),
        )

    def put_pages(
        self,
        sha256: str,
        parser: str,
        upload: Body,
        *,
        idempotency_key: str | None = None,
    ) -> Any:
        """Store what a parser outside the server made of one upload of a
        file (``PUT /v1/files/pages``): ``status`` ``parsed`` with every
        page, in the shape :meth:`pages` serves, or ``failed`` or
        ``unsupported`` with its ``error``, and ``uploaded_at``, the upload
        the parser read (the record's ``uploaded_at``, :meth:`get`). The
        pages are stored once under ``parser`` (a parser id such as
        ``poppler-26.03.0``): the same pages again store nothing
        (``stored: False``), other pages under the same id answer ``409
        file_pages_conflict``. A file deleted and uploaded again since
        answers ``409 file_upload_changed``, and a deleted file ``404
        file_not_found``: nothing is stored. An ``idempotency_key`` is bound
        to this parser and body; with another one it answers ``409
        idempotency_conflict``. Safe to retry. Validate the answer with
        ``models.FilePagesPutResponse``."""
        if not parser:
            raise ValueError("parser must not be empty")
        return self._client._request(
            "PUT",
            "/v1/files/pages",
            params=self._scope({"sha256": _sha256_of(sha256), "parser": parser}),
            body=upload,
            idempotency_key=idempotency_key,
        )

    def delete(self, sha256: str, *, purge: bool = False) -> Any:
        """Remove a file from the list and retract its ``Document`` entity;
        the client repeats the SHA-256 as ``confirm``. A ``documents.link``
        workflow retracts the entries and mentions it wrote for the
        document. The bytes and what the workflows stored stay for the
        grace (30 days by default), then the reclaim frees them, unless a
        fact's evidence still names the file. ``purge=True`` also retracts
        those facts (``purged_edges``); a deleted file can be purged."""
        sha = _sha256_of(sha256)
        return self._client._request(
            "DELETE",
            "/v1/files",
            params=self._scope(
                {"sha256": sha, "confirm": sha, "purge": "true" if purge else None}
            ),
        )

    def delete_expiry(self, sha256: str) -> Any:
        """Keep a generated file (one a workflow run wrote, with an
        ``origin``): remove its ``expires_at``, so it stays until a person
        deletes it and shows in :meth:`list` from now on. Returns the
        record. A repeat returns the same record, and a file without an
        expiry returns as it is. ``404 file_not_found`` for no file, a
        deleted one and a reclaimed one."""
        return self._client._request(
            "DELETE",
            "/v1/files/expiry",
            params=self._scope({"sha256": _sha256_of(sha256)}),
        )


class _OntologyNamespace:
    """Typed ontology discovery and lifecycle operations."""

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        self._client = client
        self._graph = graph
        self.starters = _OntologyStartersNamespace(client, graph)
        self.bases = _OntologyBasesNamespace(client, graph)
        # Fit from text: suggestions made from the text of a class's instances.
        self.fit_sources = _FitSourcesNamespace(client, graph)

    def _scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Query parameters, with this namespace's graph when it has one."""
        return _graph_scoped(self._graph, params)

    def view(
        self, *, counts: bool = False, options: RequestOptions | None = None
    ) -> models.OntologyView:
        return self._client._model_request(
            models.OntologyView,
            "GET",
            "/v1/ontology",
            params=self._scope({"counts": True if counts else None}),
            options=options,
        )

    def conformance(
        self,
        *,
        consistency: str | None = None,
        options: RequestOptions | None = None,
    ) -> models.SchemaAuditReport:
        return self._client._model_request(
            models.SchemaAuditReport,
            "GET",
            "/v1/ontology/conformance",
            params=self._scope(
                {"consistency": self._client._resolve_consistency(consistency)}
            ),
            options=options,
        )

    def search(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> models.OntologySearchResponse:
        return self._client._model_request(
            models.OntologySearchResponse,
            "POST",
            "/v1/ontology/search",
            body=body,
            options=_read_options(options),
            params=self._scope(),
        )

    def resolve(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> models.OntologyResolveResponse:
        return self._client._model_request(
            models.OntologyResolveResponse,
            "POST",
            "/v1/ontology/resolve",
            body=body,
            options=_read_options(options),
            params=self._scope(),
        )

    def fit_text(
        self,
        body: Body,
        *,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> models.FitTextResponse:
        """Fit one piece of text: reads pasted ``text`` or the parsed pages
        of an uploaded ``document`` (its SHA-256), runs the fit models and
        checks, and files what it finds as ontology suggestions (nothing with
        ``dry_run``). Ongoing sources read files wholesale with
        ``client.ontology.fit_sources``. By default only rate-limit responses
        are retried: a lost response may have already spent the model budget."""
        return self._client._model_request(
            models.FitTextResponse,
            "POST",
            "/v1/ontology/fit-text",
            body=body,
            params=self._scope(),
            idempotency_key=idempotency_key or self._client.idempotency_key("ontology.fit-text"),
            options={"retry": "rate_limited", **(options or {})},
        )

    def define(self, body: Body) -> models.OntologyDefineResponse:
        """Put the scoped graph on an imported ontology.

        Creates the graph when it does not exist yet. Safe to repeat: an
        unchanged ontology answers ``changed: False`` without writing. An
        additive difference is applied, including a wider relation domain or
        range and a new property field, and ``changed`` reports what was
        written. A document that narrows or drops what the graph already
        defines, or states a change no additive operation expresses, is refused
        with ``ontology_restrictive_change``,
        ``ontology_identity_breaking_change``, or
        ``ontology_unsupported_change``, and writes nothing.
        """
        return self._client._model_request(
            models.OntologyDefineResponse,
            "POST",
            "/v1/ontology/define",
            body=body,
            params=self._scope(),
        )

    def evolve(
        self, body: Body, *, dry_run: bool = False
    ) -> models.OntologyEvolveResponse:
        """Apply an ontology patch, or preview it without mutation."""
        return self._client._model_request(
            models.OntologyEvolveResponse,
            "POST",
            "/v1/ontology/evolve",
            params=self._scope({"dry_run": "true" if dry_run else None}),
            body=body,
        )

    def draft_create(self, body: Body) -> models.OntologyDraft:
        """Create a durable proposal from samples without ingesting them."""
        return self._client._model_request(
            models.OntologyDraft,
            "POST",
            "/v1/ontology/drafts",
            body=body,
            params=self._scope(),
        )

    def draft_get(self, draft_id: str) -> models.OntologyDraft:
        return self._client._model_request(
            models.OntologyDraft,
            "GET",
            "/v1/ontology/drafts",
            params=self._scope({"draft_id": draft_id}),
        )

    def draft_validate(self, draft_id: str) -> models.OntologyDraft:
        return self._client._model_request(
            models.OntologyDraft,
            "POST",
            "/v1/ontology/drafts/validate",
            params=self._scope({"draft_id": draft_id}),
            options=_read_options(),
        )

    def draft_promote(
        self, draft_id: str, *, idempotency_key: str | None = None
    ) -> models.OntologyDraft:
        return self._client._model_request(
            models.OntologyDraft,
            "POST",
            "/v1/ontology/drafts/promote",
            params=self._scope({"draft_id": draft_id}),
            idempotency_key=idempotency_key
            or self._client.idempotency_key("ontology-draft-promote"),
        )

    def draft_reject(self, draft_id: str, reason: str) -> models.OntologyDraft:
        return self._client._model_request(
            models.OntologyDraft,
            "POST",
            "/v1/ontology/drafts/reject",
            params=self._scope({"draft_id": draft_id, "reason": reason}),
        )

    def suggestions(
        self,
        *,
        status: str | None = None,
        origin_kind: str | None = None,
        origin_id: str | None = None,
        anchor: str | None = None,
        key: str | None = None,
        limit: int | None = None,
    ) -> models.OntologyChangeSuggestionList:
        """List ontology change suggestions, newest update first."""
        return self._client._model_request(
            models.OntologyChangeSuggestionList,
            "GET",
            "/v1/ontology/suggestions",
            params=self._scope(
                {
                    "status": status,
                    "origin_kind": origin_kind,
                    "origin_id": origin_id,
                    "anchor": anchor,
                    "key": key,
                    "limit": limit,
                }
            ),
        )

    def suggestion_patterns(
        self,
        *,
        status: str | None = None,
        origin_id: str | None = None,
        kind: str | None = None,
    ) -> models.OntologySuggestionPatternList:
        """The suggestions grouped by pattern, the largest first.

        A pattern holds the suggestions that ask one decision: per pattern
        the count, the confidence range, three samples and every id. ``kind``
        (the route's ``type``) is ``facts``, ``links``, ``ontology`` or
        ``other``.
        """
        return self._client._model_request(
            models.OntologySuggestionPatternList,
            "GET",
            "/v1/ontology/suggestions/patterns",
            params=self._scope(
                {"status": status, "origin_id": origin_id, "type": kind}
            ),
        )

    def suggestions_accept_batch(
        self, body: Body
    ) -> models.OntologySuggestionBatchResponse:
        """Accept up to 500 suggestions, each as ``suggestion_accept`` does.

        ``body`` holds ``suggestion_ids`` and optionally ``reason``,
        ``author``, ``shown`` (the samples a person saw) and ``pattern``.
        """
        return self._client._model_request(
            models.OntologySuggestionBatchResponse,
            "POST",
            "/v1/ontology/suggestions/accept-batch",
            body=body,
            options=_read_options(),
            params=self._scope(),
        )

    def suggestions_dismiss_batch(
        self, body: Body
    ) -> models.OntologySuggestionBatchResponse:
        """Dismiss up to 500 suggestions, each as ``suggestion_dismiss`` does."""
        return self._client._model_request(
            models.OntologySuggestionBatchResponse,
            "POST",
            "/v1/ontology/suggestions/dismiss-batch",
            body=body,
            options=_read_options(),
            params=self._scope(),
        )

    def suggestion_get(self, suggestion_id: str) -> models.OntologyChangeSuggestion:
        """One suggestion with its evidence, impact and discussion."""
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "GET",
            "/v1/ontology/suggestions/detail",
            params=self._scope({"suggestion_id": suggestion_id}),
        )

    def suggestion_create(self, body: Body) -> models.OntologyChangeSuggestion:
        """File a suggestion, or revise the one with the same ``key``.

        The server dry-runs the change and never changes the ontology here, so
        a retry is safe.
        """
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "POST",
            "/v1/ontology/suggestions",
            body=body,
            options=_read_options(),
            params=self._scope(),
        )

    def suggestion_validate(
        self, suggestion_id: str
    ) -> models.OntologyChangeSuggestion:
        """Dry-run the change against the current ontology."""
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "POST",
            "/v1/ontology/suggestions/validate",
            params=self._scope({"suggestion_id": suggestion_id}),
            options=_read_options(),
        )

    def suggestion_accept(
        self, suggestion_id: str, body: Body | None = None
    ) -> models.OntologyChangeSuggestion:
        """Apply the change (or an edited ``change``) to the current ontology."""
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "POST",
            "/v1/ontology/suggestions/accept",
            params=self._scope({"suggestion_id": suggestion_id}),
            body=body if body is not None else {},
            options=_read_options(),
        )

    def suggestion_dismiss(
        self, suggestion_id: str, reason: str, *, author: str | None = None
    ) -> models.OntologyChangeSuggestion:
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "POST",
            "/v1/ontology/suggestions/dismiss",
            params=self._scope({"suggestion_id": suggestion_id}),
            body=_decision(reason, author),
            options=_read_options(),
        )

    def suggestion_supersede(
        self, suggestion_id: str, reason: str, *, author: str | None = None
    ) -> models.OntologyChangeSuggestion:
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "POST",
            "/v1/ontology/suggestions/supersede",
            params=self._scope({"suggestion_id": suggestion_id}),
            body=_decision(reason, author),
            options=_read_options(),
        )

    def suggestion_comment(
        self, suggestion_id: str, text: str, *, author: str | None = None
    ) -> models.OntologyChangeSuggestion:
        body: dict[str, Any] = {"text": text}
        if author is not None:
            body["author"] = author
        return self._client._model_request(
            models.OntologyChangeSuggestion,
            "POST",
            "/v1/ontology/suggestions/comment",
            params=self._scope({"suggestion_id": suggestion_id}),
            body=body,
        )


class _QueryNamespace:
    """Typed structured and SPARQL-text queries."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def structured(
        self,
        body: Body,
        *,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
        options: RequestOptions | None = None,
    ) -> models.SparqlSelectResponse:
        return self._client._model_request(
            models.SparqlSelectResponse,
            "POST",
            "/v1/query/sparql",
            body=self._client._with_consistency(body, consistency, min_indexed_seq),
            options=_read_options(options),
        )

    def sparql(
        self,
        query: str,
        *,
        cursor: str | None = None,
        reason: bool | None = None,
        entailment: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
        as_of_commit_seq: int | None = None,
        profile: bool = False,
        request: str | None = None,
    ) -> Any:
        return self._client.sparql(
            query,
            cursor=cursor,
            reason=reason,
            entailment=entailment,
            limit=limit,
            offset=offset,
            consistency=consistency,
            min_indexed_seq=min_indexed_seq,
            as_of_commit_seq=as_of_commit_seq,
            profile=profile,
            request=request,
        )

    def update(
        self,
        update: str,
        *,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """Run a SPARQL 1.1 Update on the native ``/update`` endpoint.

        The server accepts ``INSERT DATA`` and answers every other form with
        400; one request is one commit. A graph whose first write comes
        through this route is RDF-native, and an RDF-native graph refuses the
        JSON write routes with ``400 rdf_native_graph``. Under ``reject``-mode
        SHACL shapes, a write that breaks them fails with 400 and writes
        nothing.

        The client sends an idempotency key (a new one per call unless you
        pass ``idempotency_key``), so a retry replays the write. The answer
        has no body: read the write back with a ``strong`` read.
        """
        return self._client._request(
            "POST",
            "/update",
            content=update.encode(),
            content_type="application/sparql-update",
            idempotency_key=idempotency_key
            or self._client.idempotency_key("sparql-update"),
            options=options,
        )

    def names(
        self,
        text: str,
        *,
        limit: int | None = None,
        min_commit_seq: int | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """The entities a question or a list of names names
        (``POST /v1/query/names``).

        Each name gets up to ``limit`` candidates (default 5) in
        ``candidates``, with its ``class``, ``label``, ``score`` and ``by``
        (how it matched); the candidates of one name share its ``text``, the
        one to prefer first. Use it in your own agent before you write a
        query: put the IRI in the query instead of matching the name.
        ``index_ready`` is ``False`` while the name index builds; ask again in
        a few seconds. ``commit_seq`` is the newest commit the index holds.
        Right after a write, pass its ``commit_seq`` as ``min_commit_seq``:
        the server waits a few seconds for the index to hold it, then answers
        the retryable ``429 read_your_writes_pending``. No model call.
        """
        body: dict[str, Any] = {"text": text}
        if limit is not None:
            body["limit"] = limit
        if min_commit_seq is not None:
            body["min_commit_seq"] = min_commit_seq
        return self._client._request(
            "POST",
            "/v1/query/names",
            body=body,
            options={"retry": True, **(options or {})},
        )

    def describe(
        self,
        *,
        question: str | None = None,
        classes: Sequence[str] | None = None,
        properties: Sequence[str] | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """The classes and properties a question needs, or the ones named by
        IRI (``POST /v1/query/describe``).

        Each class lists how many of its sampled instances hold each
        property (``instances`` of ``of``): a filter on a property that few
        instances hold returns few rows. A small class (at most 30
        instances: stages, statuses) lists its instances with their values.
        ``text`` holds the same description for a model's prompt.
        ``partial`` is ``True`` while the server still samples. No model
        call.
        """
        body: dict[str, Any] = {}
        if question is not None:
            body["question"] = question
        if classes:
            body["classes"] = list(classes)
        if properties:
            body["properties"] = list(properties)
        return self._client._request(
            "POST",
            "/v1/query/describe",
            body=body,
            options={"retry": True, **(options or {})},
        )

    def commit_at(
        self,
        *,
        date: str | None = None,
        moment: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """The commit of a date or a moment (``GET /v1/graph/commit-at``).

        Pass exactly one: ``date`` (``YYYY-MM-DD``) finds the last commit
        written by the end of that day, UTC; ``moment`` (RFC 3339) the last
        commit written at or before it. Read the graph as it was with
        ``query.sparql(..., as_of_commit_seq=...)``. ``as_of_commit_seq`` is
        absent, with a ``note``, when the moment is before the first commit
        or the commits record no time.
        """
        if (date is None) == (moment is None):
            raise ValueError("pass exactly one of date and moment")
        params = {"date": date} if date is not None else {"moment": moment}
        return self._client._request(
            "GET", "/v1/graph/commit-at", params=params, options=options
        )

    def compare(
        self,
        query: str,
        *,
        before: Mapping[str, Any] | models.QueryComparePoint,
        after: Mapping[str, Any] | models.QueryComparePoint | None = None,
        key: Sequence[str] | None = None,
        entailment: str | None = None,
        max_rows: int | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        consistency: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """Run one ``SELECT`` at two points and pair the rows
        (``POST /v1/query/compare``).

        ``before`` and ``after`` are each ``{"as_of_commit_seq": n}``,
        ``{"date": "YYYY-MM-DD"}`` or ``{"moment": "<RFC 3339>"}``; ``after``
        defaults to the latest commit. With ``key`` (for example
        ``["contact"]``) the rows are paired by those variables into
        ``added``, ``removed`` and ``changed``; without it whole rows are
        compared. ``totals`` counts each list. The server reads up to
        ``max_rows`` rows per point (default 20,000) and pages the lists by
        ``limit`` (default 100): pass ``next_cursor`` back as ``cursor`` with
        the same arguments. ``truncated`` means a point was not read whole.
        """
        def point(value: Mapping[str, Any] | models.QueryComparePoint) -> Any:
            return dict(value) if isinstance(value, Mapping) else _coerce_body(value)

        body: dict[str, Any] = {"query": query, "before": point(before)}
        if after is not None:
            body["after"] = point(after)
        if key:
            body["key"] = list(key)
        for name, value in (
            ("entailment", entailment),
            ("max_rows", max_rows),
            ("limit", limit),
            ("cursor", cursor),
        ):
            if value is not None:
                body[name] = value
        params = self._client._consistency_params(consistency, None)
        return self._client._request(
            "POST",
            "/v1/query/compare",
            body=body,
            params=params or None,
            options={"retry": True, **(options or {})},
        )

    def rewrite_profile(self, *, options: RequestOptions | None = None) -> Any:
        """The graph's rewrite profile (``GET /v1/query/rewrite/profile``):
        the notes and worked examples the model of ``query.ask`` reads for
        every question of the graph. ``version`` is 0 when the graph has none."""
        return self._client._request(
            "GET", "/v1/query/rewrite/profile", options=options
        )

    def set_rewrite_profile(
        self,
        *,
        notes: str = "",
        examples: Sequence[Mapping[str, Any] | models.QueryRewriteExample] = (),
        expected_version: int | None = None,
        dry_run: bool = False,
        options: RequestOptions | None = None,
    ) -> Any:
        """Store the graph's rewrite profile (``PUT /v1/query/rewrite/profile``).

        ``notes`` (at most 8,000 characters) say what the data means: which
        property holds the current state, what "me" means. ``examples`` (at
        most 20) each hold a ``question`` and the ``sparql`` ``SELECT`` or
        ``ASK`` query that answers it, with an optional ``note``; the server
        parses each query. Pass the ``version`` you read as
        ``expected_version``: when another write came first, the call raises
        a ``409 conflict`` and stores nothing. ``dry_run=True`` checks the
        profile and stores nothing. Empty notes and no examples clear it.
        ``query.ask`` reads the profile for every question; a call's
        ``context`` still adds notes.
        """
        body: dict[str, Any] = {
            "notes": notes,
            "examples": [
                dict(example) if isinstance(example, Mapping) else _coerce_body(example)
                for example in examples
            ],
        }
        if expected_version is not None:
            body["expected_version"] = expected_version
        return self._client._request(
            "PUT",
            "/v1/query/rewrite/profile",
            body=body,
            params={"dry_run": "true"} if dry_run else None,
            options=options,
        )

    def _ask_response(
        self,
        question: str,
        *,
        context: str | None,
        route: str | models.QueryRoute | None,
        mode: str | models.QueryRewriteMode | None,
        limit: int | None,
        as_of_commit_seq: int | None,
        today: str | None,
        include_grounding: bool | None,
        anchor: Sequence[str] | None,
        timeline: Sequence[Mapping[str, Any] | models.QueryRewriteTimelinePoint] | None,
        instructions: Mapping[str, str] | None,
        consistency: str | None,
        options: RequestOptions | None,
    ) -> Any:
        """Send ``POST /v1/query/ask`` and return the response as it came.

        ``LbbClient`` returns the dict, and ``AsyncLbbClient`` an awaitable
        of it. The call uses model tokens, so a failed call is not retried
        unless ``options={"retry": True}``.
        """
        body = _ask_body(
            question,
            context=context,
            route=route,
            mode=mode,
            limit=limit,
            as_of_commit_seq=as_of_commit_seq,
            today=today,
            include_grounding=include_grounding,
            anchor=anchor,
            timeline=timeline,
            instructions=instructions,
        )
        params = self._client._consistency_params(consistency, None)
        return self._client._request(
            "POST",
            "/v1/query/ask",
            body=body,
            params=params or None,
            options={"retry": False, **(options or {})},
        )


def _publication_reached(
    status: models.PublicationStatusResponse,
    target_seq: int,
) -> bool:
    """Return True once ``target_seq`` is folded into the immutable RDF base.

    For positive sequence targets, return as soon as ``published_seq >= target_seq``
    even while newer commits keep the graph in ``building``/``publishing`` (or
    block a later commit). For ``target_seq == 0``, keep requiring ``current``.
    """
    if target_seq > 0:
        return status.published_seq >= target_seq
    return status.state == models.PublicationState.current


def _ask_body(
    question: str,
    *,
    context: str | None,
    route: str | models.QueryRoute | None,
    mode: str | models.QueryRewriteMode | None,
    limit: int | None,
    as_of_commit_seq: int | None,
    today: str | None,
    include_grounding: bool | None = None,
    anchor: Sequence[str] | None = None,
    timeline: Sequence[Mapping[str, Any] | models.QueryRewriteTimelinePoint] | None = None,
    instructions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The ``QueryRewriteRequest`` body of ``POST /v1/query/ask``. A field
    the caller left at ``None`` stays off the wire: each one has a server
    default."""
    body: dict[str, Any] = {"question": question}
    if context is not None:
        body["context"] = context
    if route is not None:
        body["route"] = getattr(route, "value", route)
    if mode is not None:
        body["mode"] = getattr(mode, "value", mode)
    if limit is not None:
        body["limit"] = limit
    if as_of_commit_seq is not None:
        body["as_of_commit_seq"] = as_of_commit_seq
    if today is not None:
        body["today"] = today
    if include_grounding is not None:
        body["include_grounding"] = include_grounding
    if anchor:
        body["anchor"] = list(anchor)
    if timeline:
        body["timeline"] = [
            dict(point) if isinstance(point, Mapping) else _coerce_body(point)
            for point in timeline
        ]
    if instructions is not None:
        body["instructions"] = {"id": instructions["id"], "version": instructions["version"]}
    return body


#: The most text one server-sent event may hold before the parser stops: 64 MiB.
_MAX_SSE_EVENT_CHARS = 64 * 1024 * 1024
_SSE_LINE_END = re.compile(r"\r\n|\r|\n")


class _SseParser:
    """An incremental parser of a ``text/event-stream`` body, as the HTML
    standard defines it.

    Feed decoded text in pieces of any size; each call returns the
    ``(event, data)`` pairs that completed. A line ends with ``\\n``,
    ``\\r\\n`` or ``\\r``, also when ``\\r\\n`` arrives in two pieces.
    Comment lines (``:``) and unknown fields are skipped, and several
    ``data`` lines join with ``\\n``. One event may hold at most
    ``max_event_chars`` characters.
    """

    def __init__(self, max_event_chars: int = _MAX_SSE_EVENT_CHARS) -> None:
        self._max_event_chars = max_event_chars
        self._pending: list[str] = []
        self._pending_chars = 0
        self._skip_line_feed = False
        self._event = ""
        self._data: list[str] = []
        self._event_chars = 0

    def feed(self, text: str) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        start = 0
        if self._skip_line_feed and text:
            self._skip_line_feed = False
            if text[0] == "\n":
                start = 1
        for match in _SSE_LINE_END.finditer(text, start):
            piece = text[start : match.start()]
            if self._pending:
                piece = "".join(self._pending) + piece
                self._pending = []
                self._pending_chars = 0
            self._line(piece, events)
            if match.group() == "\r" and match.end() == len(text):
                self._skip_line_feed = True
            start = match.end()
        if start < len(text):
            self._pending.append(text[start:])
            self._pending_chars += len(text) - start
            self._check_size()
        return events

    def _line(self, line: str, events: list[tuple[str, str]]) -> None:
        if not line:
            if self._data:
                events.append((self._event or "message", "\n".join(self._data)))
            self._event = ""
            self._data = []
            self._event_chars = 0
            return
        if line.startswith(":"):
            return
        field, colon, value = line.partition(":")
        if colon and value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event = value
        elif field == "data":
            self._event_chars += len(value) + 1
            self._check_size()
            self._data.append(value)
        # ``id``, ``retry`` and unknown fields do not change what a client reads.

    def _check_size(self) -> None:
        if self._event_chars + self._pending_chars > self._max_event_chars:
            raise ValueError(
                f"a server-sent event is larger than {self._max_event_chars} "
                "characters; the stream was stopped"
            )


def _sse_decoder() -> codecs.IncrementalDecoder:
    """The UTF-8 decoder of an event stream: bytes may split a character, a
    leading byte-order mark is dropped, and bad bytes become U+FFFD."""
    return codecs.getincrementaldecoder("utf-8-sig")(errors="replace")


#: The event names of a streamed question. A client skips any other name.
_ASK_STREAM_EVENTS: Final = frozenset(
    {"grounding", "route", "step", "answer", "done", "error"}
)
_ASK_STREAM_ENDED = (
    "Little Big Brain ask stream ended before its done or error event"
)


def _error_type_for_status(status_code: int) -> str:
    """The ``type`` the server's JSON error carries for a status."""
    if status_code == 400:
        return "invalid_request_error"
    if status_code in (401, 403):
        return "auth_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 409:
        return "conflict_error"
    if status_code == 429:
        return "rate_limit_error"
    return "api_error"


def _ask_stream_event(
    name: str, text: str, request_id: str | None
) -> QueryAskStreamEvent | None:
    """One server-sent event of a streamed question: ``None`` for an event
    name the client does not know, the event otherwise. An ``error`` event
    raises the :class:`LbbError` the same request without a stream gets."""
    if name not in _ASK_STREAM_EVENTS:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f'Little Big Brain sent invalid JSON in a "{name}" event') from error
    if not isinstance(data, dict):
        raise ValueError(f'Little Big Brain sent a "{name}" event that is not a JSON object')
    if name == "error":
        status = data.get("status")
        status_code = status if isinstance(status, int) else 500
        envelope = {
            "error": {
                "type": _error_type_for_status(status_code),
                "code": data.get("code"),
                "message": data.get("message"),
            }
        }
        raise _parse_error(status_code, json.dumps(envelope), request_id)
    return QueryAskStreamEvent(event=name, data=data)


class _SchemaNamespace:
    """Active ontology/SHACL bundle metadata and atomic publication."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def view(self) -> Any:
        """Read active metadata without running request-time validation."""
        return self._client._request("GET", "/v1/schema")

    def view_model(self) -> models.SchemaBundleView:
        return self._client._model_request(models.SchemaBundleView, "GET", "/v1/schema")

    def publish(self, body: Body, *, idempotency_key: str | None = None) -> Any:
        """Atomically publish a bundle; conformance is produced asynchronously."""
        return self._client._request(
            "POST",
            "/v1/schema/publish",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("schema-publish"),
        )

    def publish_model(
        self, body: Body, *, idempotency_key: str | None = None
    ) -> models.SchemaPublishResponse:
        return self._client._model_request(
            models.SchemaPublishResponse,
            "POST",
            "/v1/schema/publish",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("schema-publish"),
        )


_SAFE_FILE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _coco_download_plan(
    coco: Any, *, only_done: bool
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """The annotations a download writes and the images it fetches, as
    ``(sha256, path under images/)``. An image's file name is its item name
    with any character outside ``A-Z a-z 0-9 . _ -`` replaced, so no name
    leaves the folder; a repeat gets ``-2``, ``-3``. ``only_done`` keeps the
    images labelling marked done, with their annotations."""
    data = coco.model_dump(mode="json", exclude_none=True) if hasattr(coco, "model_dump") else dict(coco)
    images = [
        image
        for image in data.get("images", [])
        if not only_done or image.get("lbb_status", "done") == "done"
    ]
    kept = {image["id"] for image in images}
    used: dict[str, int] = {}
    files: list[tuple[str, str]] = []
    for image in images:
        name = _SAFE_FILE_CHARS.sub("_", str(image["file_name"])).strip(".") or "image"
        n = used.get(name, 0) + 1
        used[name] = n
        if n > 1:
            name = f"{name}-{n}"
        image["file_name"] = name
        files.append((str(image["lbb_file"]), name))
    data["images"] = images
    data["annotations"] = [a for a in data.get("annotations", []) if a["image_id"] in kept]
    return data, files


def _write_coco_download(
    directory: str | os.PathLike[str], data: Mapping[str, Any]
) -> str:
    """Write ``annotations.json`` (COCO) and ``items.jsonl`` (one row per
    image with its boxes, ``[x0, y0, x1, y1]``) under ``directory``."""
    root = os.fspath(directory)
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    with open(os.path.join(root, "annotations.json"), "w", encoding="utf-8") as out:
        json.dump(data, out)
    names = {c["id"]: c["name"] for c in data.get("categories", [])}
    rows: dict[int, dict[str, Any]] = {}
    for image in data.get("images", []):
        rows[image["id"]] = {
            "file": f"images/{image['file_name']}",
            "width": image["width"],
            "height": image["height"],
            "status": image.get("lbb_status", "done"),
            **({"labels": image["lbb_labels"]} if image.get("lbb_labels") is not None else {}),
            "boxes": [],
            "ignore": [],
        }
    for a in data.get("annotations", []):
        x, y, w, h = a["bbox"]
        box = {"label": names.get(a["category_id"], str(a["category_id"])), "box": [x, y, x + w, y + h]}
        if a.get("lbb_uncertain"):
            box["uncertain"] = True
        rows[a["image_id"]]["ignore" if a.get("iscrowd") else "boxes"].append(box)
    with open(os.path.join(root, "items.jsonl"), "w", encoding="utf-8") as out:
        for row in rows.values():
            out.write(json.dumps(row) + "\n")
    return root


class _EvalDatasetsNamespace:
    """Evals datasets: examples with the outputs a correct run gives, which
    workflow tests, experiments and template evals share. An item of a
    ``values`` dataset holds an input ``text``, the ``values`` a correct run
    reads from it and the values it must ``leave_out``. A dataset exports as
    a template's samples (``records`` and ``expected``). A workflow test has
    one dataset: saving the test again brings that dataset up to date::

        dataset = client.evals.datasets.create(
            "sinks", kind="values", source={"kind": "test", "id": test.id}
        )
        client.evals.datasets.add_items(dataset.id, [item])
        files = client.evals.datasets.export(dataset.id)
        client.evals.datasets.delete(dataset.id)

    A ``boxes`` dataset holds images with labelled boxes. :meth:`coco` reads
    it in the COCO format; ``download`` writes it to a folder for a training
    or scoring run (``annotations.json``, ``items.jsonl``, ``images/``)::

        client.evals.datasets.download("ds_…", "data/plans", only_done=True)

    An ``examples`` dataset holds small sets of named slots (an image, a page,
    a text, a pair of answers) with annotations on them, under a task profile.
    It is made here (``kind="examples"``, from a ``template`` or a ``profile``)
    and kept up to date with :meth:`update_profile` and :meth:`report`; its
    examples are in ``client.evals.examples``::

        dataset = client.evals.datasets.create(
            "plans", kind="examples", template="vision.measure"
        )
        report = client.evals.datasets.report(dataset.id)
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    @overload
    def create(
        self,
        name: str,
        *,
        kind: Literal["examples"],
        template: str | None = None,
        profile: Mapping[str, Any] | None = None,
        origin: Mapping[str, Any] | None = None,
        about: Sequence[str] | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExamplesDataset: ...

    @overload
    def create(
        self,
        name: str,
        *,
        kind: str = "values",
        items: Sequence[Mapping[str, Any]] | None = None,
        install: Mapping[str, Any] | None = None,
        about: Sequence[str] | None = None,
        source: Mapping[str, Any] | None = None,
        template: str | None = None,
        profile: Mapping[str, Any] | None = None,
        origin: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalDataset: ...

    def create(
        self,
        name: str,
        *,
        kind: str = "values",
        items: Sequence[Mapping[str, Any]] | None = None,
        install: Mapping[str, Any] | None = None,
        about: Sequence[str] | None = None,
        source: Mapping[str, Any] | None = None,
        template: str | None = None,
        profile: Mapping[str, Any] | None = None,
        origin: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalDataset:
        """Create a dataset (``POST /v1/evals/datasets``) with its first
        ``items`` and the ``install`` it is graded with, or save a workflow
        test's answers (``source={"kind": "test", "id": ...}``). A test has
        one dataset, which the test names (``test.dataset``): saving the test
        again brings that dataset up to date and returns it with the same
        id. At most 500 items of a ``values`` dataset; a ``boxes`` dataset
        keeps its items as graph facts on their files, with no limit on their
        number and at most 4,000 boxes on an image. The client sends an
        idempotency key unless you pass one, so a retry answers the same
        dataset.

        ``kind="examples"`` makes a dataset of examples. Give a ``template``
        (for example ``"vision.measure"`` or ``"pref.pairs"``) or a ``profile`` (the task
        profile, at most 64 labels), and an ``origin`` (``{"kind": "upload"}``, the
        default; ``synthetic``, ``public_permissive``,
        ``public_non_commercial``, ``public_unknown`` and ``restricted`` are
        the other kinds). The answer is an :class:`EvalExamplesDataset`, with
        ``profile_rev`` 1 and no items. A server that has examples datasets off
        raises :class:`LbbError` 409 ``examples_not_enabled``; a profile or a
        template the server refuses, 400 ``invalid_request`` (``param`` names
        the field). ``items``, ``install`` and ``source`` are not for an
        examples dataset, and ``template``, ``profile`` and ``origin`` are for
        nothing else: either raises :class:`ValueError`."""
        body: dict[str, Any] = {"name": name, "kind": kind}
        if items is not None:
            body["items"] = [dict(item) for item in items]
        if install is not None:
            body["install"] = dict(install)
        if about is not None:
            body["about"] = [str(line) for line in about]
        if source is not None:
            body["source"] = dict(source)
        examples_only = {"template": template, "profile": profile, "origin": origin}
        if kind != "examples":
            given = [field for field, value in examples_only.items() if value is not None]
            if given:
                raise ValueError(f"{', '.join(given)} are for a dataset of kind 'examples'")
            return self._client._model_request(
                models.EvalDataset,
                "POST",
                "/v1/evals/datasets",
                body=body,
                idempotency_key=idempotency_key
                or self._client.idempotency_key("eval-datasets.create"),
            )
        if items is not None or install is not None or source is not None:
            raise ValueError("a dataset of kind 'examples' has no items, install or source")
        if template is not None:
            body["template"] = template
        if profile is not None:
            body["profile"] = dict(profile)
        if origin is not None:
            body["origin"] = dict(origin)
        return self._create_examples_dataset(
            body, idempotency_key or self._client.idempotency_key("eval-datasets.create")
        )

    def _create_examples_dataset(
        self, body: dict[str, Any], idempotency_key: str
    ) -> EvalExamplesDataset:
        return self._client._model_request(
            EvalExamplesDataset,
            "POST",
            "/v1/evals/datasets",
            body=body,
            idempotency_key=idempotency_key,
        )

    def list(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> models.EvalDatasetList:
        """One page of the graph's datasets, newest first, without their
        items (``GET /v1/evals/datasets``). Pass ``next_cursor`` as
        ``cursor`` for the next page; ``limit`` is 1 to 50 (default 20)."""
        return self._client._model_request(
            models.EvalDatasetList,
            "GET",
            "/v1/evals/datasets",
            params={"limit": limit, "cursor": cursor},
        )

    def get(
        self, dataset_id: str, *, limit: int | None = None, cursor: str | None = None
    ) -> models.EvalDataset:
        """One dataset with its items (``GET /v1/evals/datasets/get``). A
        ``boxes`` dataset keeps its items in the graph (``storage`` is
        ``graph``): the answer is one page of them (``limit`` 1 to 500,
        default 100) and ``next_cursor``, the ``cursor`` of the next page.
        :meth:`all_items` reads every page. A ``values`` dataset answers
        every item. An ``examples`` dataset has no items: the answer is an
        :class:`EvalExamplesDataset` with its ``profile``, ``profile_rev``,
        ``origin`` and ``counts`` (examples by status and split)."""
        return self._client._model_request(
            models.EvalDataset,
            "GET",
            "/v1/evals/datasets/get",
            params={"id": dataset_id, "limit": limit, "cursor": cursor},
        )

    def summary(self, dataset_id: str) -> models.EvalDatasetSummary:
        """A dataset's counts without its items
        (``GET /v1/evals/datasets/summary``), read from the graph at once
        however many items it has. A ``boxes`` dataset in the graph answers
        ``item_count``, ``status`` (``todo``, ``done`` and ``skipped``; an item
        with no status is ``done``), ``boxes`` (the boxes over all items,
        without ignore regions) and ``labels`` (``label`` and ``boxes`` for each
        label that has boxes, the most boxes first and by name among equals, at
        most 200). Any other dataset answers ``id``, ``kind`` and
        ``item_count`` only; the other fields are ``None``. A dataset that does
        not exist raises :class:`LbbError` with status 404. The route needs a
        server that has it: an older server answers 404."""
        return self._client._model_request(
            models.EvalDatasetSummary,
            "GET",
            "/v1/evals/datasets/summary",
            params={"id": dataset_id},
        )

    def item(
        self,
        dataset_id: str,
        *,
        name: str | None = None,
        file: str | None = None,
        as_of_commit_seq: int | None = None,
    ) -> models.EvalDatasetItemRead:
        """One item with its boxes (``GET /v1/evals/datasets/item``), by
        ``name`` or by ``file`` (the SHA-256 of its image). With
        ``as_of_commit_seq`` a ``boxes`` dataset in the graph answers the
        item as the save at that graph commit left it (the ``commit_seq`` of
        a save): the history of an image."""
        if (name is None) == (file is None):
            raise ValueError("name the item by name or by file, one of the two")
        return self._client._model_request(
            models.EvalDatasetItemRead,
            "GET",
            "/v1/evals/datasets/item",
            params={
                "id": dataset_id,
                "name": name,
                "file": file,
                "as_of_commit_seq": as_of_commit_seq,
            },
        )

    def add_items(
        self,
        dataset_id: str,
        items: Sequence[Mapping[str, Any]],
        *,
        idempotency_key: str | None = None,
    ) -> models.EvalDataset:
        """Add items (``POST /v1/evals/datasets/items``). An item with the
        name of an item the dataset has replaces it in its place. A ``boxes``
        dataset saves each item as graph facts (saving one image is one
        commit that replaces that item's boxes and status): the answer holds
        the items as sent and the graph commit (``commit_seq``). A dataset
        made before graph storage moves into the graph with its first write.
        The client sends an idempotency key unless you pass one, so a retry
        is safe."""
        return self._client._model_request(
            models.EvalDataset,
            "POST",
            "/v1/evals/datasets/items",
            body={"id": dataset_id, "items": [dict(item) for item in items]},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-datasets.items"),
        )

    def set_labels(
        self,
        dataset_id: str,
        labels: Sequence[str],
        *,
        rename: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalDataset:
        """Set the labels of a ``boxes`` dataset
        (``POST /v1/evals/datasets/labels``). ``labels`` is the full new
        ordered list (the order is what the number keys pick; 1 to 64 distinct
        labels of 1 to 64 characters). ``rename`` maps an old label to its new
        name. A label has an id that does not change (``install.label_ids``,
        in the order of ``install.labels``): a rename, a reorder or a new label
        is one graph commit that rewrites no box, and the history keeps the old
        names. Each new name is in ``labels`` and no label has it yet, each old
        name is a label and is not in ``labels``. A label of the dataset that
        is in neither is removed: that raises :class:`LbbError` 409
        ``eval_dataset_label_in_use`` (the message counts the boxes and images)
        while a box or an item uses it, and nothing is written. Box experiment
        arms keep what their files' labels meant when they were added, so no
        change of the labels changes a score. Change the labels of one dataset
        one request at a time. Answers the dataset's record, without its items.
        The client sends an idempotency key unless you pass one."""
        body: dict[str, Any] = {"labels": [str(label) for label in labels]}
        if rename:
            body["rename"] = dict(rename)
        return self._client._model_request(
            models.EvalDataset,
            "POST",
            "/v1/evals/datasets/labels",
            params={"id": dataset_id},
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-datasets.labels"),
        )

    def update_profile(
        self,
        dataset_id: str,
        profile: Mapping[str, Any],
        expected_rev: int,
        *,
        idempotency_key: str | None = None,
    ) -> EvalExamplesDataset:
        """Replace the profile of an ``examples`` dataset
        (``POST /v1/evals/datasets/profile``). ``expected_rev`` is the
        ``profile_rev`` you read: another value raises :class:`LbbError` 409
        ``example_rev_mismatch``. A label keeps its code by name, a new label
        takes the next code, and a code is never reused. A change that would
        make saved annotations invalid (a label or a slot they use, a selector
        type a label has annotations of) raises 409 ``profile_in_use``, with
        the counts in ``details``. A server that has examples datasets off
        raises 409 ``examples_not_enabled``. Answers the dataset, with its new
        ``profile_rev``. The client sends an idempotency key unless you pass
        one, so a retry is safe."""
        return self._client._model_request(
            EvalExamplesDataset,
            "POST",
            "/v1/evals/datasets/profile",
            body={"id": dataset_id, "profile": dict(profile), "expected_rev": expected_rev},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-datasets.profile"),
        )

    def report(self, dataset_id: str) -> EvalExamplesReport:
        """The state of an ``examples`` dataset
        (``GET /v1/evals/datasets/report``): ``counts`` (examples by status and
        split), the label-page ``queues`` (``todo``, ``disagree``,
        ``uncertain``, ``audit``, ``proposals``), the raters' ``agreement`` per
        judged item and the whole ``labels`` list. It reads every example (at
        most 5,000; a larger dataset raises 400 ``eval_dataset_too_large``), so
        use it for a dataset page, not in a loop."""
        return self._client._model_request(
            EvalExamplesReport,
            "GET",
            "/v1/evals/datasets/report",
            params={"id": dataset_id},
        )

    def export(self, dataset_id: str) -> models.EvalDatasetExport:
        """The dataset as a template's samples: ``records`` (records.json)
        and ``expected`` (expected.json) (``GET /v1/evals/datasets/export``)."""
        return self._client._model_request(
            models.EvalDatasetExport,
            "GET",
            "/v1/evals/datasets/export",
            params={"id": dataset_id},
        )

    def coco(self, dataset_id: str) -> models.EvalCocoExport:
        """A ``boxes`` dataset in the COCO object detection format
        (``GET /v1/evals/datasets/coco``): one image per item (``file_name``
        is the item's name, ``lbb_file`` the SHA-256 of its file,
        ``lbb_status`` where labelling stands), one annotation per box and
        per ignore region (``iscrowd`` 1), one category per label. A
        ``values`` dataset raises :class:`LbbError` 400. :meth:`download`
        writes it to a folder with its images."""
        return self._client._model_request(
            models.EvalCocoExport,
            "GET",
            "/v1/evals/datasets/coco",
            params={"id": dataset_id},
        )

    def delete(
        self, dataset_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalDatasetDeleted:
        """Delete a dataset and its items (``DELETE /v1/evals/datasets``).
        A get or an export of it then raises :class:`LbbError` (404), and the
        next save of its test makes a new dataset. A repeated delete returns
        the same answer. The client sends an idempotency key unless you pass
        one, so a retry is safe."""
        return self._client._model_request(
            models.EvalDatasetDeleted,
            "DELETE",
            "/v1/evals/datasets",
            params={"id": dataset_id},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-datasets.delete"),
        )


def _eval_dataset(data: Any) -> models.EvalDataset:
    """The dataset an answer holds. An ``examples`` dataset is an
    :class:`EvalExamplesDataset` (it keeps its profile, origin and counts);
    every other kind is a ``models.EvalDataset``, as before."""
    if isinstance(data, Mapping) and data.get("kind") == "examples":
        return _parse_model(EvalExamplesDataset, data)
    return _parse_model(models.EvalDataset, data)


def _example_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


class _EvalExamplesNamespace:
    """Examples of a dataset of kind ``examples`` (:attr:`evals.datasets`
    makes one): small sets of named slots (an image, a page, a text, a pair of
    answers) with annotations on them, under the dataset's task profile. An
    example has a ``key`` you choose; its id (``ex_…``) comes from the dataset
    and the key. Every method takes the key or the id::

        client.evals.examples.save(
            dataset.id,
            [
                {
                    "key": "plan-01",
                    "status": "todo",
                    "slots": [{"name": "image", "file": sha256}],
                    "annotations": [
                        {
                            "id": "a1",
                            "body": {"kind": "label", "label": "Flow"},
                            "selector": {"t": "polyline", "v": [[0, 0], [10, 10]]},
                        }
                    ],
                }
            ],
        )
        read = client.evals.examples.get(dataset.id, "plan-01")
        for row in client.evals.examples.all(dataset.id, queue="todo"):
            print(row.key)

    While the server's ``LBB_EXAMPLES_DATASETS`` is off, every method raises
    :class:`LbbError` 409 ``examples_not_enabled``. A request holds plain
    mappings; the answers are the ``Eval…`` types of the examples routes.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def save(
        self,
        dataset: str,
        examples: Sequence[Mapping[str, Any]],
        *,
        via: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExamplesSaved:
        """Save up to 50 examples in one commit (``POST /v1/evals/examples``).
        Each example is its whole state: ``key``, ``status`` (``todo``,
        ``in_progress``, ``done`` or ``skipped``), and, as you need them,
        ``name``, ``split``, ``independence``, ``group``, ``labelled_for``,
        ``position``, ``slots``, ``annotations`` and ``expected_rev``. An
        annotation the save leaves out is removed; one it keeps by ``id`` keeps
        its facts. A save does not touch the example's judgments. The server
        sets ``agent``, ``via``, ``proposed_by``, ``derived_from`` and
        ``adjudication`` of an annotation: a request that sends one is refused.
        ``via="mcp"`` is for an agent that saves through the MCP tools.

        One refused example refuses the request and writes nothing: :class:`LbbError`
        400 ``example_invalid`` lists every reason in ``details`` (a list of
        ``{example, annotation?, slot?, path, message, code}``), 400
        ``selector_text_mismatch`` a span whose text is not the slot's. A stale
        ``expected_rev`` (the ``rev`` you read) is 409 ``example_rev_mismatch``.
        The answer has each example's ``rev``, to pass as ``expected_rev`` of
        its next save. The client sends an idempotency key unless you pass one,
        so a retry answers the first answer."""
        body: dict[str, Any] = {"dataset": dataset, "examples": _example_rows(examples)}
        if via is not None:
            body["via"] = via
        return self._client._model_request(
            EvalExamplesSaved,
            "POST",
            "/v1/evals/examples",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-examples.save"),
        )

    def list(
        self,
        dataset: str,
        *,
        status: str | EvalExampleStatus | None = None,
        split: str | EvalExampleSplit | None = None,
        label: str | None = None,
        queue: str | None = None,
        resolved: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> EvalExampleList:
        """One page of the examples of a dataset, by position and key
        (``GET /v1/evals/examples``), without their slots and annotations.
        ``status`` is ``todo``, ``in_progress``, ``done`` or ``skipped``;
        ``split`` is ``train``, ``val``, ``test``, ``holdout`` or
        ``unassigned``; ``label`` keeps the examples with a gold annotation of
        that label name. ``queue`` is a label-page queue: ``todo``,
        ``disagree``, ``uncertain``, ``audit`` or ``proposals``; with
        ``queue="disagree"``, ``resolved=True`` lists the settled examples.
        ``limit`` is 1 to 500 (default 100). Pass ``next_cursor`` as ``cursor``
        for the next page."""
        return self._client._model_request(
            EvalExampleList,
            "GET",
            "/v1/evals/examples",
            params={
                "dataset": dataset,
                "status": _enum_value(status),
                "split": _enum_value(split),
                "label": label,
                "queue": queue,
                "resolved": None if resolved is None else ("true" if resolved else "false"),
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get(
        self, dataset: str, example: str, *, as_of_commit_seq: int | None = None
    ) -> EvalExampleRead:
        """One example in full, by key or id (``GET /v1/evals/examples/get``):
        its slots, annotations and judgments, its ``rev``, the Files it names
        (``files``) and, when it has judgments, where the adjudication stands.
        A dataset with blind raters answers only the caller's own judgments.
        ``as_of_commit_seq`` reads the example as that graph commit left it: a
        commit the graph no longer retains raises :class:`LbbError` 400
        ``historical_generation_unavailable``, and an example that did not
        exist then, 404."""
        return self._client._model_request(
            EvalExampleRead,
            "GET",
            "/v1/evals/examples/get",
            params={
                "dataset": dataset,
                "example": example,
                "as_of_commit_seq": as_of_commit_seq,
            },
        )

    def history(
        self,
        dataset: str,
        example: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> EvalExampleHistory:
        """The commits that changed an example, newest first
        (``GET /v1/evals/examples/history``): ``seq``, ``at`` and the
        statements the commit ``added`` and ``removed``. A commit older than
        the graph's retention is not listed. ``limit`` is 1 to 20 (default 20).
        Pass ``next_cursor`` as ``cursor`` for the next page."""
        return self._client._model_request(
            EvalExampleHistory,
            "GET",
            "/v1/evals/examples/history",
            params={"dataset": dataset, "example": example, "limit": limit, "cursor": cursor},
        )

    def classification_report(
        self,
        dataset: str,
        *,
        release: str,
        root_digest: str,
        graph_epoch: str,
        task: str,
        baseline_sha256: str,
        candidate_sha256: str,
    ) -> models.EvalClassificationReport:
        """Compare two uploaded prediction Files on the frozen test split.

        Attribution is unverified. This read never authorizes promotion.
        """
        return self._after_read_capability(
            lambda: self._client._model_request(
                models.EvalClassificationReport,
                "GET",
                "/v1/evals/examples/classification-report",
                params={
                    "dataset": dataset,
                    "release": release,
                    "root_digest": root_digest,
                    "graph_epoch": graph_epoch,
                    "task": task,
                    "baseline_sha256": baseline_sha256,
                    "candidate_sha256": candidate_sha256,
                },
            ),
            "examples_classification_report_v1",
        )

    @staticmethod
    def _route_comparison_inputs(
        request: Body, expected_graph_epoch: str | None, options: Mapping[str, Any] | None
    ) -> tuple[dict[str, Any], RequestOptions]:
        body = dict(_coerce_body(request))
        if expected_graph_epoch is not None and expected_graph_epoch != body.get("graph_epoch"):
            raise ValueError("expected_graph_epoch must match graph_epoch in the request")
        # Neither route supports replay by key, including a key supplied as a custom header.
        body.pop("idempotency_key", None)
        opts = dict(options or {})
        opts.pop("idempotency_key", None)
        if "headers" in opts:
            headers = httpx.Headers(opts["headers"])
            headers.pop("Idempotency-Key", None)
            opts["headers"] = headers
        return body, cast(RequestOptions, opts)

    def route_comparison_estimate(
        self,
        request: models.EvalExamplesRouteComparisonEstimateRequest | Mapping[str, Any],
        *,
        expected_graph_epoch: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> models.EvalExamplesRouteComparisonEstimate:
        """Estimate the cost of comparing the pinned routes on the frozen test split.
        The estimate reserves nothing and dispatches neither model.
        """
        body, opts = self._route_comparison_inputs(request, expected_graph_epoch, options)
        return self._after_read_capability(
            lambda: self._client._model_request(
                models.EvalExamplesRouteComparisonEstimate,
                "POST",
                "/v1/evals/examples/route-comparison/estimate",
                body=body,
                params={"expected_graph_epoch": expected_graph_epoch},
                options=_read_options(opts),
            ),
            "examples_route_comparison_v1",
        )

    def route_comparison(
        self,
        request: models.EvalExamplesRouteComparisonRequest | Mapping[str, Any],
        *,
        expected_graph_epoch: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> models.EvalExamplesRouteComparison:
        """Run the paid diagnostic comparison once. Repeating it can spend again.
        On 409 ``route_comparison_estimate_changed``, review a fresh estimate before calling again.
        """
        body, opts = self._route_comparison_inputs(request, expected_graph_epoch, options)
        opts["retry"] = False
        opts["max_retries"] = 0
        return self._after_read_capability(
            lambda: self._client._model_request(
                models.EvalExamplesRouteComparison,
                "POST",
                "/v1/evals/examples/route-comparison",
                body=body,
                params={"expected_graph_epoch": expected_graph_epoch},
                options=opts,
            ),
            "examples_route_comparison_v1",
        )

    def measurements(
        self,
        dataset: str,
        *,
        measurement: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> EvalMeasurements:
        """One page of one measurement of the profile over the completed gold
        of a dataset (``GET /v1/evals/measurements``): the ``groups`` with their
        ``value``, the ``examples`` that add to each and the ``annotations`` that
        make it, and the ``account`` of every example and shape that was left
        out. ``complete`` is false when any ``done`` example or shape was left
        out; examples that are not ``done`` are never measured. Lengths and areas
        are in the profile's calibration unit (``unit``, ``scaled``); a profile
        with no unit measures in ``px`` and ``px2``. Every page of one
        measurement is read at the commit of the first (``commit_seq``): pass
        ``next_cursor`` as ``cursor`` for the next page. ``measurement`` is the
        id of a measurement of the profile, optional when it declares one.
        ``limit`` is 1 to 2,000 (default 500).

        The client checks the server capability ``evals_measurements_v1`` first
        and raises :class:`LbbCapabilityError` on a server without the route, so
        a 404 is never read as "no data". A server where the feature is off for
        the environment raises :class:`LbbError` 409 ``examples_not_enabled``; a
        ``sum`` over values in two units, 400 ``measurement_units_mixed``."""
        return self._after_read_capability(
            lambda: self._client._model_request(
                EvalMeasurements,
                "GET",
                "/v1/evals/measurements",
                params={
                    "dataset": dataset,
                    "measurement": measurement,
                    "limit": limit,
                    "cursor": cursor,
                },
            )
        )

    def measurements_all(
        self,
        dataset: str,
        *,
        measurement: str | None = None,
        limit: int | None = None,
    ) -> EvalMeasurements:
        """Every group of a measurement, page after page at one commit, as one
        answer: the first page's fields with all the groups and ``has_more``
        false. ``limit`` is the size of a page."""
        first = self.measurements(dataset, measurement=measurement, limit=limit)
        groups = list(first.groups)
        page = first
        while page.has_more and page.next_cursor:
            page = self.measurements(
                dataset, measurement=measurement, limit=limit, cursor=page.next_cursor
            )
            groups.extend(page.groups)
        return first.model_copy(update={"groups": groups, "has_more": False, "next_cursor": None})

    def measurements_csv(
        self, dataset: str, *, measurement: str | None = None
    ) -> EvalMeasurements:
        """A measurement as CSV text (``format=measurements_csv``): a header, then
        a row for each group, with CRLF line ends, in ``csv``. Every text cell is
        guarded against a spreadsheet formula (a cell that begins with ``=``,
        ``+``, ``-`` or ``@`` gets a leading ``'``), and the last column,
        ``complete``, says whether any done example or shape was left out. The
        answer also holds the ``account``."""
        return self._csv_checked(
            self._after_read_capability(
                lambda: self._client._model_request(
                    EvalMeasurements,
                    "GET",
                    "/v1/evals/measurements",
                    params={
                        "dataset": dataset,
                        "measurement": measurement,
                        "format": "measurements_csv",
                    },
                )
            )
        )

    @staticmethod
    def _csv_checked(answer: Any) -> Any:
        if inspect.isawaitable(answer):

            async def checked() -> Any:
                return _EvalExamplesNamespace._csv_checked(await answer)

            return checked()
        if not isinstance(answer.csv, str):
            raise ValueError("the server answered no csv for measurements_csv")
        return answer

    def _after_read_capability(
        self, read: Callable[[], Any], name: str = "evals_measurements_v1"
    ) -> Any:
        # The capability is checked before the request, so a server without the
        # route is a capability error and never a swallowed 404.
        capability = self._client._require_capability(name)
        if inspect.isawaitable(capability):

            async def checked() -> Any:
                await capability
                return await read()

            return checked()
        return read()

    def delete(
        self, dataset: str, example: str, *, idempotency_key: str | None = None
    ) -> EvalExampleDeleted:
        """Delete an example (``DELETE /v1/evals/examples``): a save to the
        empty state, the judgments of its raters included. A repeated delete
        returns the same answer. The client sends an idempotency key unless you
        pass one, so a retry is safe."""
        return self._client._model_request(
            EvalExampleDeleted,
            "DELETE",
            "/v1/evals/examples",
            params={"dataset": dataset, "example": example},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-examples.delete"),
        )

    def judge(
        self,
        dataset: str,
        example: str,
        annotations: Sequence[Mapping[str, Any]],
        *,
        rater: str | None = None,
        via: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExampleJudged:
        """Save one rater's judgments of an example
        (``POST /v1/evals/examples/judgments``), only on a dataset whose
        profile has two raters or more. Each annotation is a ``judgment``; an
        abstention is one annotation with the body ``{"kind": "abstain"}``.
        ``rater`` (1 to 40 characters of ``A-Za-z0-9_-``) names the rater, so
        one key may judge as several raters; without it the caller is the
        rater. A rater judges an example once: other judgments by the same
        rater raise :class:`LbbError` 409 ``rater_twice``, and the same ones
        again answer the first answer. With ``raters.adjudication`` set to
        ``majority`` the save that completes the raters adjudicates by itself.
        The answer says where the adjudication stands. The client sends an
        idempotency key unless you pass one, so a retry is safe."""
        body: dict[str, Any] = {
            "dataset": dataset,
            "example": example,
            "annotations": _example_rows(annotations),
        }
        if rater is not None:
            body["rater"] = rater
        if via is not None:
            body["via"] = via
        return self._client._model_request(
            EvalExampleJudged,
            "POST",
            "/v1/evals/examples/judgments",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-examples.judge"),
        )

    def adjudicate(
        self,
        dataset: str,
        example: str,
        *,
        pick: Sequence[str] | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExampleJudged:
        """Adjudicate the judgments of an example now
        (``POST /v1/evals/examples/adjudicate``). With ``pick`` (judgment ids)
        the owner settles the items: the copy of each picked judgment becomes
        gold with ``adjudication`` ``owner``; an id that is not a judgment of
        the example raises :class:`LbbError` 400. Without ``pick`` the dataset's
        rule runs (``majority``), and a dataset with ``none`` or ``owner``
        answers where the adjudication stands. The client sends an idempotency
        key unless you pass one, so a retry is safe."""
        body: dict[str, Any] = {"dataset": dataset, "example": example}
        if pick is not None:
            body["pick"] = [str(judgment) for judgment in pick]
        return self._client._model_request(
            EvalExampleJudged,
            "POST",
            "/v1/evals/examples/adjudicate",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-examples.adjudicate"),
        )

    def import_examples(
        self,
        dataset: str,
        source: Mapping[str, Any],
        *,
        mapping: Mapping[str, Any] | None = None,
        dry_run: bool | None = None,
        via: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExamplesImported:
        """Bring items into a dataset from Files, an archive, another dataset, a COCO file or
        a JSON Lines file (``POST /v1/evals/examples/import``), at most 500 items an import.

        ``source`` is ``{"kind": ...}`` with ``files`` (the SHA-256 of each File, at most 500),
        ``file`` (the SHA-256 of an archive, a COCO file or a JSON Lines file) or ``dataset`` (a
        ``boxes`` or ``values`` dataset, copied with stable ids). ``kind`` is ``files``,
        ``archive``, ``dataset``, ``coco`` or ``jsonl``; ``query``, ``workflow_runs`` and
        ``reviews`` are not served yet (400 ``import_source_unsupported``). A source holds at most
        5,000 items; ``offset`` and ``limit`` of ``source`` take a window of at most 500 of them, and
        the answer's ``next_offset`` is the ``offset`` of the next call. Kind ``files`` takes no window
        (400): it names at most 500 Files. ``mapping`` is one
        object: ``key`` (a source field, or ``{"from": "file_name", "strip_ext": True}``), ``slots``
        (slot name to a source field or ``"file"``), ``labels`` (source label to profile label),
        ``drop_unmapped``, ``group``, ``independence`` and ``as`` (``gold``).

        **Preview first:** with ``dry_run=True`` nothing is written and the answer has the counts
        (``read``, ``created``, ``updated``, ``unchanged``), a sample of three items as they would
        be saved, the rights the items get (data trains by default) and the mapping with its
        defaults filled in. A label no profile label takes is in ``unmapped_labels`` and the import
        is refused unless ``drop_unmapped``. Without ``dry_run`` the items are saved in batches of
        50 by the same rules as :meth:`save`, and an existing item with the same key is replaced by
        its new state. The client sends an idempotency key unless you pass one: the same import with
        the same key writes nothing twice. ``via="mcp"`` is for an agent that imports through the MCP
        tools: the server records it on every annotation and refuses an agent's gold on an item that
        holds a ``test`` or ``holdout`` split."""
        return _request_import(
            self._client,
            dataset=dataset,
            source=source,
            mapping=mapping,
            dry_run=dry_run,
            via=via,
            idempotency_key=idempotency_key,
        )


_EVAL_EXPERIMENT_WAIT_TIMEOUT = 1800.0


def _eval_experiment_open(experiment: Any) -> bool:
    status = getattr(experiment, "status", None)
    value = getattr(status, "value", status)
    return value in ("queued", "running")


def _eval_experiment_timeout(experiment_id: str, experiment: Any) -> TimeoutError:
    """The error ``wait`` raises when the experiment is still open at its timeout."""
    return TimeoutError(
        f"experiment {experiment_id} is still {_enum_value(getattr(experiment, 'status', None))}"
    )


class _EvalExperimentsNamespace:
    """Evals experiments: two configurations of a workflow, A and B, on the
    items of one dataset, and the difference of B against A with a 95%
    interval. A is the workflow as it runs now; B changes one part of it, the
    model of one use or the settings revision. Each arm runs as a workflow
    test that writes nothing to the graph; each item is graded against the
    dataset's labels. An experiment goes ``queued``, ``running``, then
    ``done``, ``failed`` or ``cancelled``. To use B, make the same change
    yourself with the experiment's id (``models.choices.put(...,
    experiment=id)`` or ``workflows.named.activate_revision(name, revision,
    experiment=id)``)::

        request = {
            "workflow": "sinks",
            "dataset": dataset.id,
            "b": {"model": {"use": "extract", "model": {"provider": "anthropic",
                                                      "model": "claude-haiku-5-5"}}},
        }
        cost = client.evals.experiments.estimate(request)
        experiment = client.evals.experiments.create(request)
        done = client.evals.experiments.wait(experiment.id)
        print(done.report.delta, done.report.ci_low, done.report.ci_high)
    """

    boxes: _EvalBoxExperimentsNamespace

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client
        self.boxes = _EvalBoxExperimentsNamespace(client)

    def create(
        self,
        workflow: str,
        dataset: str,
        b: Mapping[str, Any],
        *,
        max_items: int | None = None,
        max_cost_usd: float | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalExperiment:
        """Start an experiment (``POST /v1/evals/experiments``). ``b`` changes
        one part of the workflow: ``{"model": {"use": "extract", "model":
        {...}}}`` (a model of the use's ``options``) or ``{"revision":
        "wrev_..."}`` (a kept settings revision), not both
        (:class:`LbbError` ``experiment_arms_mixed``). The first ``max_items``
        items of the dataset run (at most 200, default 200). The estimate must
        fit ``max_cost_usd`` (default 5, at most 100) and the environment's
        monthly workflow budget (429 ``workflow_budget_exceeded``);
        :meth:`estimate` shows it first. The experiment starts ``queued``; the
        experiments of a graph run one at a time. The client sends an
        idempotency key unless you pass one, so a retry answers the same
        experiment."""
        return self._client._model_request(
            models.EvalExperiment,
            "POST",
            "/v1/evals/experiments",
            body=_experiment_body(workflow, dataset, b, max_items, max_cost_usd),
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-experiments.create"),
        )

    def estimate(
        self,
        workflow: str,
        dataset: str,
        b: Mapping[str, Any],
        *,
        max_items: int | None = None,
        max_cost_usd: float | None = None,
    ) -> models.EvalExperimentEstimate:
        """What a start with the same arguments would estimate for both arms,
        with the cost limit and what is left of the monthly budget
        (``POST /v1/evals/experiments/estimate``). It runs no model and writes
        nothing, so a failed call is retried."""
        return self._client._model_request(
            models.EvalExperimentEstimate,
            "POST",
            "/v1/evals/experiments/estimate",
            body=_experiment_body(workflow, dataset, b, max_items, max_cost_usd),
            options={"retry": True},
        )

    def get(self, experiment_id: str) -> models.EvalExperiment:
        """One experiment with its items (``GET /v1/evals/experiments/get``).
        A final experiment whose dataset changed since it was scored says
        ``report.stale``; a turn then scores it again."""
        return self._client._model_request(
            models.EvalExperiment,
            "GET",
            "/v1/evals/experiments/get",
            params={"id": experiment_id},
        )

    def list(
        self,
        *,
        workflow: str | None = None,
        dataset: str | None = None,
        status: str | models.EvalExperimentStatus | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.EvalExperimentList:
        """One page of the graph's experiments, newest first, without their
        items (``GET /v1/evals/experiments``). Pass ``next_cursor`` as
        ``cursor`` for the next page; ``limit`` is 1 to 50 (default 20)."""
        return self._client._model_request(
            models.EvalExperimentList,
            "GET",
            "/v1/evals/experiments",
            params={
                "workflow": workflow,
                "dataset": dataset,
                "status": _enum_value(status) if status is not None else None,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def cancel(
        self, experiment_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalExperiment:
        """Stop an experiment that has not ended
        (``POST /v1/evals/experiments/cancel``). It keeps the items it
        compared; a batch in flight finishes and counts its cost. An
        experiment that ended stays as it is, so a failed call is retried."""
        return self._client._model_request(
            models.EvalExperiment,
            "POST",
            "/v1/evals/experiments/cancel",
            params={"id": experiment_id},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-experiments.cancel"),
            options={"retry": True},
        )


def _experiment_body(
    workflow: str,
    dataset: str,
    b: Mapping[str, Any],
    max_items: int | None,
    max_cost_usd: float | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"workflow": workflow, "dataset": dataset, "b": dict(b)}
    if max_items is not None:
        body["max_items"] = max_items
    if max_cost_usd is not None:
        body["max_cost_usd"] = max_cost_usd
    return body


class _EvalBoxExperimentsNamespace:
    """Box experiments (``client.evals.experiments.boxes``): models' uploaded
    predictions on a ``boxes`` dataset, scored on the server. An experiment
    has one to 20 arms. An arm is one model's predictions: an LBB file (COCO
    results or JSONL, uploaded with ``client.files.upload``) named by its
    SHA-256, with the model's name and settings. LBB runs no model. The report
    gives per arm and label the precision, recall and F1, the error types, a
    sweep over the confidence threshold, and each arm's F1 difference against a
    baseline arm with a paired bootstrap 95% interval over the images::

        file = client.files.upload("d4-predictions.jsonl")
        experiment = client.evals.experiments.boxes.create(
            dataset.id,
            [{"name": "D4", "predictions": file.file.sha256, "format": "jsonl",
              "model": "rf-detr d4 s1", "params": {"imgsz": "1280"}}],
        )
        report = client.evals.experiments.boxes.get(experiment.id).report
        print(report.arms[0].total.f1)
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def create(
        self,
        dataset: str,
        arms: Sequence[Mapping[str, Any]],
        *,
        name: str | None = None,
        matching: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalBoxExperiment:
        """Create a box experiment (``POST /v1/evals/experiments/boxes``) on a
        dataset of kind ``boxes`` with one to 20 ``arms``: each ``{"name",
        "predictions", "format", "model", "params"}``. ``predictions`` is the
        SHA-256 of a file of the graph; ``format`` is ``coco_results`` (a JSON
        array of ``{image_id, category_id, bbox: [x, y, width, height],
        score}`` with the ids of the dataset's COCO export) or ``jsonl`` (one
        ``{image, boxes: [{label, box: [x0, y0, x1, y1], conf}]}`` per line,
        ``image`` the item's name). ``matching`` sets ``iou`` (0.3),
        ``centre_scale`` (1.5) and ``confidence`` (0.5). The server refuses with
        400 ``invalid_request`` (and the ``param``) a file the graph does not
        have, a file that is not in its format or names no item, a dataset of
        another kind and more than 20 arms. The answer has no report: read it
        with :meth:`get`. The client sends an idempotency key unless you pass
        one, so a retry answers the same experiment."""
        body: dict[str, Any] = {"dataset": dataset, "arms": [dict(arm) for arm in arms]}
        if name is not None:
            body["name"] = name
        if matching is not None:
            body["matching"] = dict(matching)
        return self._client._model_request(
            models.EvalBoxExperiment,
            "POST",
            "/v1/evals/experiments/boxes",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-box-experiments.create"),
        )

    def add_arm(
        self,
        experiment_id: str,
        arm: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> models.EvalBoxExperiment:
        """Add an arm (``POST /v1/evals/experiments/boxes/arms``), checked as a
        create checks it. An experiment holds at most 20 arms. An arm added
        again with the same name and content answers the experiment as it
        stands; the same name with other content is 400 ``invalid_request``
        (``param: "name"``)."""
        return self._client._model_request(
            models.EvalBoxExperiment,
            "POST",
            "/v1/evals/experiments/boxes/arms",
            params={"id": experiment_id},
            body=dict(arm),
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-box-experiments.add-arm"),
        )

    def get(
        self, experiment_id: str, *, baseline: str | None = None
    ) -> models.EvalBoxExperiment:
        """One box experiment with its ``report``
        (``GET /v1/evals/experiments/boxes/get``), scored against the dataset's
        current labels: only items with status ``done`` count. ``baseline``
        names the arm the others are compared with (default: the first arm).
        The first read after a node restarts can take seconds on a large
        experiment."""
        return self._client._model_request(
            models.EvalBoxExperiment,
            "GET",
            "/v1/evals/experiments/boxes/get",
            params={"id": experiment_id, "baseline": baseline},
        )

    def list(
        self,
        *,
        dataset: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.EvalBoxExperimentList:
        """One page of the graph's box experiments, newest first, without
        reports (``GET /v1/evals/experiments/boxes``). Pass ``next_cursor`` as
        ``cursor`` for the next page; ``limit`` is 1 to 50 (default 20)."""
        return self._client._model_request(
            models.EvalBoxExperimentList,
            "GET",
            "/v1/evals/experiments/boxes",
            params={"dataset": dataset, "limit": limit, "cursor": cursor},
        )

    def verdict(
        self,
        experiment_id: str,
        *,
        arm: str,
        item: str,
        n: int,
        verdict: str,
        fix: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalBoxVerdict:
        """Give a verdict to one prediction of an arm
        (``POST /v1/evals/experiments/boxes/verdicts``). ``item`` is the item's
        name or the SHA-256 of its file. ``n`` is the prediction's place among
        the arm's predictions for that image, from 0, in file order, after the
        ones the scorer drops (:meth:`predictions` lists them). ``verdict`` is
        ``right`` or ``wrong``. It is one graph commit. ``right`` on a
        prediction that matches no label box also adds its box to the item's
        labels in the same commit (``label_change == "added"``), so the next
        :meth:`get` counts it. ``fix="box"`` moves the label box the prediction
        overlaps best to the prediction's coordinates, ``fix="label"`` gives
        that box the prediction's label. A prediction below
        ``matching.confidence`` changes no label and takes no fix; the report
        counts a ``right`` on one as ``right_below_threshold``. ``wrong``
        stores only the verdict. A later verdict on the same prediction
        replaces the earlier; the same verdict again changes nothing. The
        client sends an idempotency key unless you pass one."""
        body: dict[str, Any] = {"arm": arm, "item": item, "n": n, "verdict": verdict}
        if fix is not None:
            body["fix"] = fix
        return self._client._model_request(
            models.EvalBoxVerdict,
            "POST",
            "/v1/evals/experiments/boxes/verdicts",
            params={"id": experiment_id},
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-box-experiments.verdict"),
        )

    def verdicts(
        self,
        experiment_id: str,
        *,
        arm: str | None = None,
        item: str | None = None,
        verdict: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        as_of_commit_seq: int | None = None,
    ) -> models.EvalBoxVerdictList:
        """One page of the experiment's verdicts
        (``GET /v1/evals/experiments/boxes/verdicts``), filtered by arm, item
        (name or file SHA-256) and value (``right`` or ``wrong``). Pass
        ``next_cursor`` as ``cursor`` for the next page; ``limit`` is 1 to 500
        (default 100). ``as_of_commit_seq`` reads them as they were at that
        graph commit: who gave an earlier verdict, and when."""
        return self._client._model_request(
            models.EvalBoxVerdictList,
            "GET",
            "/v1/evals/experiments/boxes/verdicts",
            params={
                "id": experiment_id,
                "arm": arm,
                "item": item,
                "verdict": verdict,
                "limit": limit,
                "cursor": cursor,
                "as_of_commit_seq": as_of_commit_seq,
            },
        )

    def predictions(
        self, experiment_id: str, *, arm: str, item: str
    ) -> models.EvalBoxPredictionList:
        """An arm's predictions on one image, in file order
        (``GET /v1/evals/experiments/boxes/predictions``): each has its place
        ``n`` (what a verdict names), label, box, confidence and the verdict
        stored for it."""
        return self._client._model_request(
            models.EvalBoxPredictionList,
            "GET",
            "/v1/evals/experiments/boxes/predictions",
            params={"id": experiment_id, "arm": arm, "item": item},
        )

    def estimate(
        self, dataset: str, *, model: str, gpu: str, region: str
    ) -> models.EvalBoxRunEstimate:
        """What a run of ``model`` on ``dataset`` would take and cost
        (``POST /v1/evals/experiments/boxes/estimate``): ``seconds`` (start-up
        is billed), a ``quote`` that locks the price for 5 minutes (a run created
        in that time with the same GPU and region is billed at it), and
        ``max_eur``, the most a run with the default limits charges (``max_cost``:
        the same amount with its currency). It writes no
        run and holds nothing. 403 ``run_plan_unavailable`` without the Pro plan,
        409 ``run_gpu_unavailable`` when the region has no stock. Any ``boxes``
        dataset can run."""
        return self._client._model_request(
            models.EvalBoxRunEstimate,
            "POST",
            "/v1/evals/experiments/boxes/estimate",
            body={"dataset": dataset, "model": model, "gpu": gpu, "region": region},
        )

    def add_run(
        self,
        experiment_id: str,
        name: str,
        *,
        model: str,
        gpu: str,
        region: str,
        max_eur: float | None = None,
        max_minutes: int | None = None,
        arm_model: str | None = None,
        params: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalBoxExperiment:
        """Add an arm that runs a model on a rented GPU
        (``POST /v1/evals/experiments/boxes/arms`` with ``run``). The run uploads
        its own predictions and the arm is scored when its ``status`` is
        ``done``. ``model`` is a model of :meth:`~lbb.client._EvalsNamespace.run_models`,
        ``gpu`` and ``region`` come from ``client.compute.gpus()``. ``max_eur``
        (default 10, more than 0, two decimals, in the currency of the account's
        prepaid balance) and ``max_minutes`` (default 120,
        at most 720) limit it: the run holds what it can charge from the prepaid
        balance and stops at either. The name of the arm uses letters, digits and
        ``. _ : @ -``. One run at a time per environment. 402
        ``balance_insufficient``, 403 ``run_plan_unavailable``, 409
        ``run_in_progress``, 409 ``run_gpu_unavailable``. A call sent again
        answers the same arm."""
        run: dict[str, Any] = {"model": model, "gpu": gpu, "region": region}
        if max_eur is not None:
            run["max_eur"] = max_eur
        if max_minutes is not None:
            run["max_minutes"] = max_minutes
        body: dict[str, Any] = {"name": name, "run": run}
        if arm_model is not None:
            body["model"] = arm_model
        if params is not None:
            body["params"] = dict(params)
        return self._client._model_request(
            models.EvalBoxExperiment,
            "POST",
            "/v1/evals/experiments/boxes/arms",
            params={"id": experiment_id},
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-box-experiments.add-run"),
        )

    def logs(
        self, experiment_id: str, arm: str, *, cursor: str | None = None
    ) -> models.EvalBoxArmLogs:
        """The log of an arm that runs a model, oldest first
        (``GET /v1/evals/experiments/boxes/arms/logs``): the lines the model
        posted and the lines the service wrote. Pass ``next_cursor`` as ``cursor``
        to read what came after; the last page has one too, so a follower asks
        again."""
        return self._client._model_request(
            models.EvalBoxArmLogs,
            "GET",
            "/v1/evals/experiments/boxes/arms/logs",
            params={"id": experiment_id, "arm": arm, "cursor": cursor},
        )

    def cancel_arm(
        self, experiment_id: str, arm: str, *, idempotency_key: str | None = None
    ) -> models.EvalBoxExperiment:
        """Stop an arm that runs a model
        (``POST /v1/evals/experiments/boxes/arms/cancel``). The GPU is released
        at once and the run is charged for the time it held it (nothing when it
        never started). A run that ended stays as it is."""
        return self._client._model_request(
            models.EvalBoxExperiment,
            "POST",
            "/v1/evals/experiments/boxes/arms/cancel",
            params={"id": experiment_id, "arm": arm},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-box-experiments.cancel-arm"),
        )

    def delete(
        self, experiment_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalBoxExperimentDeleted:
        """Delete a box experiment (``DELETE /v1/evals/experiments/boxes``).
        Its predictions files stay in the graph's files. A repeated delete
        returns the same answer."""
        return self._client._model_request(
            models.EvalBoxExperimentDeleted,
            "DELETE",
            "/v1/evals/experiments/boxes",
            params={"id": experiment_id},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("eval-box-experiments.delete"),
        )


class _ComputeNamespace:
    """Compute (``client.compute``): the GPUs a run can use, and the GPU runs of
    the environment."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def gpus(self) -> models.ComputeGpuList:
        """The GPU types a run can use (``GET /v1/compute/gpus``), in Europe: the
        id to pass as ``gpu``, the memory, the price an hour in the currency of
        the account's prepaid balance (``price.eur_per_hour``, and
        ``price.per_hour``: the same number with its currency), and
        per region its id and the stock (``high``, ``medium``, ``low`` or
        ``none``). The price follows the supplier's live price; an estimate
        (``client.evals.experiments.boxes.estimate``) holds it for 5 minutes."""
        return self._client._model_request(
            models.ComputeGpuList, "GET", "/v1/compute/gpus"
        )

    def runs(
        self,
        *,
        task: str | None = None,
        status: str | None = None,
        graph_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.ComputeRunList:
        """Every GPU run of the environment, of both tasks
        (``GET /v1/compute/runs``), one page over many graphs. A row says its
        ``task`` (``detect``: an arm that runs a model, ``train``: a training
        run), graph, status, GPU, region, times, hold and charge, and for a
        failed run its ``reason`` and the last error line of its log
        (``error``). The pages follow the graphs in the order of their ids,
        and a graph's runs come newest first. ``status="live"`` answers at
        once with the run that goes now, if any. Pass ``next_cursor`` as
        ``cursor`` while ``has_more``; a page can be empty and still have
        more. A graph whose runs may be missing is in ``incomplete``. An
        environment read: the credential must be the environment's own."""
        return self._client._model_request(
            models.ComputeRunList,
            "GET",
            "/v1/compute/runs",
            params={
                "task": task,
                "status": status,
                "graph_id": graph_id,
                "since": since,
                "until": until,
                "limit": limit,
                "cursor": cursor,
            },
        )


#: Results a ``report_model_results`` call holds at most (the limit of the route).
REPORTED_RESULTS_BATCH_MAX = 200


class _EvalsNamespace(_ModelComparisonReads):
    """Managed evals: traces, labels (thumbs up or down), goldens, runs,
    datasets (:attr:`datasets`), examples of ``examples`` datasets
    (:attr:`examples`), their dataset versions (:attr:`versions`) and rights
    (:attr:`rights`), and experiments (:attr:`experiments`). The comparison
    reads of models are :meth:`model_table`, :meth:`model_diff`,
    :meth:`model_effects`, :meth:`model_seeds`, :meth:`model_progress` and
    :meth:`model_best`."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client
        self.datasets = _EvalDatasetsNamespace(client)
        self.examples = _EvalExamplesNamespace(client)
        self.versions = _EvalVersionsNamespace(client)
        self.rights = _EvalRightsNamespace(client)
        self.experiments = _EvalExperimentsNamespace(client)

    def run_models(self) -> models.EvalRunModelList:
        """The models the operator lets people run on a GPU
        (``GET /v1/evals/models``): ``id``, ``name``, ``task`` (``detect``), the GPU
        memory it needs and the contract version it speaks."""
        return self._client._model_request(
            models.EvalRunModelList, "GET", "/v1/evals/models"
        )

    def get_model(self, model_id: str) -> models.EvalModel:
        """A model this graph trained, with the live state of its training run
        (``GET /v1/evals/models/get``): status and reason, the run (GPU, quote,
        limits, hold, charge, pods used, progress), the recipe, the datasets it
        used, the params, the figures and the files it made.
        :meth:`run_models` lists the graph's trained models with the operator's
        catalog."""
        return self._client._model_request(
            models.EvalModel,
            "GET",
            "/v1/evals/models/get",
            params={"id": model_id},
        )

    def estimate_model(
        self,
        *,
        recipe: str,
        datasets: list[dict[str, Any]],
        gpu: str,
        region: str,
        params: dict[str, str] | None = None,
    ) -> models.EvalModelEstimate:
        """What a training run would take and cost
        (``POST /v1/evals/models/estimate``): the seconds the GPU is held, a
        quote that holds its price for 5 minutes and ``max_eur`` (``max_cost``:
        the same amount with its currency; ``quote.per_hour`` is the price an
        hour in the same way). It writes nothing and reserves nothing, so it
        carries no idempotency key. ``datasets`` is a list of
        ``{"id": ..., "role": "train" | "val", "weight": ...}``. An estimate
        takes no ``evaluate`` and no limits: its figures are those of the
        defaults (``max_eur`` 10, ``max_minutes`` 120). Show them to the person
        before :meth:`train_model`, which spends the prepaid balance."""
        return self._client._model_request(
            models.EvalModelEstimate,
            "POST",
            "/v1/evals/models/estimate",
            body={
                "recipe": recipe,
                "datasets": datasets,
                "params": params or {},
                "gpu": gpu,
                "region": region,
            },
        )

    def train_model(
        self,
        name: str,
        *,
        recipe: str,
        datasets: list[dict[str, Any]],
        gpu: str,
        region: str,
        params: dict[str, str] | None = None,
        evaluate: list[dict[str, Any]] | None = None,
        base: str | None = None,
        max_eur: float | None = None,
        max_minutes: int | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalModel:
        """Train a model (``POST /v1/evals/models``): a recipe of
        :meth:`run_models` on ``boxes`` datasets, on a rented GPU. ``datasets``
        is a list of ``{"id": ..., "role": "train" | "val", "weight": ...}`` with
        at least one ``train``. ``evaluate`` is a list of
        ``{"dataset": ..., "experiment": ...}`` (``experiment`` is optional): the
        datasets the final weights predict on in the same pod, each becoming an
        arm of a box experiment; a dataset shares no image with the training
        datasets. ``max_eur`` (more than 0, at most 1,000, default 10, in the
        currency of the account's prepaid balance) and ``max_minutes`` (1 to 720,
        default 120) limit what the run can charge and hold. The run holds its
        most from the prepaid balance for all its pods. The same request again
        answers the model as it stands; ``idempotency_key`` is a key of yours, and
        the client makes one when you pass none."""
        run: dict[str, Any] = {"gpu": gpu, "region": region}
        if max_eur is not None:
            run["max_eur"] = max_eur
        if max_minutes is not None:
            run["max_minutes"] = max_minutes
        body: dict[str, Any] = {
            "name": name,
            "recipe": recipe,
            "datasets": datasets,
            "params": params or {},
            "run": run,
        }
        if evaluate is not None:
            body["evaluate"] = evaluate
        if base is not None:
            body["base"] = base
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("evals.train-model"),
        )

    def model_logs(
        self, model_id: str, *, cursor: str | None = None
    ) -> models.EvalModelLogs:
        """The log of a training run, oldest first
        (``GET /v1/evals/models/logs``). Pass ``next_cursor`` as ``cursor`` to
        read what came after."""
        return self._client._model_request(
            models.EvalModelLogs,
            "GET",
            "/v1/evals/models/logs",
            params={"id": model_id, "cursor": cursor},
        )

    def cancel_model(
        self, model_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalModel:
        """Stop a training run (``POST /v1/evals/models/cancel``): the pods are
        terminated, what they used is charged and the rest of the hold is
        released. A repeat changes nothing. ``idempotency_key`` is a key of
        yours; the client makes one when you pass none."""
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models/cancel",
            params={"id": model_id},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("evals.cancel-model"),
        )

    def continue_model(
        self,
        model_id: str,
        name: str,
        *,
        run: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalModel:
        """A new model that starts from the last resume checkpoint of a model
        whose run ended without weights (``failed`` or ``cancelled``;
        ``POST /v1/evals/models/continue``). It trains on the same datasets, with
        the same recipe, base and params, so it takes no ``datasets``, ``params``
        or ``evaluate``. ``run`` is ``{"gpu": ..., "region": ..., "max_eur": ...,
        "max_minutes": ...}`` (the last two are optional) and changes the GPU,
        region and limits; without it the new run has those of the model it
        continues. It spends the prepaid balance like :meth:`train_model`.
        ``idempotency_key`` is a key of yours; the client makes one when you
        pass none."""
        body: dict[str, Any] = {"name": name}
        if run is not None:
            body["run"] = run
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models/continue",
            params={"id": model_id},
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("evals.continue-model"),
        )

    def start_external_model(
        self,
        name: str,
        *,
        status: Literal["running", "planned"] | None = None,
        group: str | None = None,
        tags: Sequence[str] | None = None,
        base: Mapping[str, Any] | None = None,
        architecture: str | None = None,
        method: str | None = None,
        parent: Mapping[str, Any] | None = None,
        control: str | None = None,
        factor_declared: Sequence[str] | None = None,
        hypothesis: str | None = None,
        notes: str | None = None,
        datasets: Sequence[Mapping[str, Any]] | None = None,
        reward: Sequence[Mapping[str, Any]] | None = None,
        params: Mapping[str, str] | None = None,
        non_semantic: Sequence[str] | None = None,
        seed: int | None = None,
        code: Mapping[str, Any] | None = None,
        compute: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalModel:
        """Start a model that ran outside LBB, or resume it
        (``POST /v1/evals/models/external``). The model has ``source``
        ``"external"``, and its page and lineage are those of a model LBB
        trained. The ``name`` is one model in a graph: the same name is the
        same model, so a script that starts again finds it. ``status`` is
        ``"running"`` (default) or ``"planned"`` (a model of a plan that has
        not started).

        The factors of the model are ``base`` (``{"name": ..., "revision": ...,
        "family": ..., "params": ..., "sha256": ...}``), ``method`` (lower case:
        ``"lora"``, ``"sft"``, ``"grpo"``), ``datasets`` (``{"dataset": ...,
        "release": ..., "role": "train" | "val", "weight": ..., "rows": ...}``;
        data that is not in LBB is ``{"described": {"name": ..., "version": ...},
        "role": ...}`` in place of ``dataset``: exactly one of the two, and LBB
        never trains on it),
        ``reward`` (``{"kind": ..., "ref": ..., "weight": ..., "params": ...}``),
        ``params`` (strings; a parameter does not change once it is logged),
        ``non_semantic`` (the keys of ``params`` that do not change what the
        model is), ``seed``, ``code`` (``{"commit": ..., "dirty": ...,
        "command": ...}``) and ``compute`` (``{"supplier": ..., "gpu": ...,
        "count": ..., "region": ...}``). Its intent is ``control`` (the model it
        should differ from, by id or name), ``factor_declared`` (the families
        it means to change: ``"data"``, ``"base"``, ``"method"``,
        ``"params"``, ``"seed"``, ``"code"``, ``"compute"``), ``hypothesis``,
        ``group``, ``tags`` and ``notes``. ``parent`` is ``{"model": ...,
        "relation": "finetuned_from" | "continued_from"}``.

        A name that a model LBB trained holds is ``409 model_source_conflict``.
        ``idempotency_key`` is a key of yours; the client makes one when you
        pass none. :meth:`update_external_model` adds to the model while it
        runs, :meth:`log_model_metrics` sends its curves and
        :meth:`finish_external_model` ends it."""
        fields: dict[str, Any] = {
            "status": status,
            "group": group,
            "tags": tags,
            "base": base,
            "architecture": architecture,
            "method": method,
            "parent": parent,
            "control": control,
            "factor_declared": factor_declared,
            "hypothesis": hypothesis,
            "notes": notes,
            "datasets": datasets,
            "reward": reward,
            "params": params,
            "non_semantic": non_semantic,
            "seed": seed,
            "code": code,
            "compute": compute,
        }
        body: dict[str, Any] = {"name": name}
        body.update({key: value for key, value in fields.items() if value is not None})
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models/external",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("evals.start-external-model"),
        )

    def update_external_model(
        self,
        model_id: str,
        *,
        params: Mapping[str, str] | None = None,
        non_semantic: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        notes: str | None = None,
        outputs: Sequence[Mapping[str, Any]] | None = None,
        figures: Mapping[str, Any] | None = None,
        step: int | None = None,
    ) -> models.EvalModel:
        """Add to a model that runs outside LBB
        (``POST /v1/evals/models/external/update``). ``params`` are added: a key
        that is already logged with another value is ``409 param_conflict``,
        and with the same value it changes nothing. ``tags`` are added;
        ``notes`` replace the notes. ``outputs`` name files by SHA-256:
        ``{"kind": "weights" | "adapter" | "config" | "metrics" | "log" |
        "samples" | "rewards" | "code" | "other", "sha256": ..., "uri": ...}``
        (``uri`` is where an object outside LBB is). ``figures`` is
        ``{"steps_done": ..., "steps_planned": ..., "epochs": ...,
        "images_seen": ..., "train_seconds": ...}`` and ``step`` is the step the
        script has reached. A call with no argument is a heartbeat: it tells
        the server that the script still runs (a running model with no
        heartbeat for 24 hours shows ``stopped``). A model that has ended
        answers ``409 model_finished``. The call can be sent again: the client
        retries it when the connection fails."""
        fields: dict[str, Any] = {
            "params": params,
            "non_semantic": non_semantic,
            "tags": tags,
            "notes": notes,
            "outputs": outputs,
            "figures": figures,
            "step": step,
        }
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models/external/update",
            params={"id": model_id},
            body={key: value for key, value in fields.items() if value is not None},
            options={"retry": True},
        )

    def finish_external_model(
        self,
        model_id: str,
        status: Literal["done", "failed", "stopped"],
        *,
        figures: Mapping[str, Any] | None = None,
        cost: Mapping[str, Any] | None = None,
        outputs: Sequence[Mapping[str, Any]] | None = None,
        params: Mapping[str, str] | None = None,
        non_semantic: Sequence[str] | None = None,
    ) -> models.EvalModel:
        """End a model that runs outside LBB
        (``POST /v1/evals/models/external/finish``) with ``status`` ``"done"``,
        ``"failed"`` or ``"stopped"``. The server then writes the one curve
        file of its metrics. ``figures``, ``outputs``, ``params`` and
        ``non_semantic`` are as for :meth:`update_external_model`. ``cost`` is
        what the training cost, as you report it: ``{"amount": ...,
        "currency": "eur" | "usd", "source": "reported" | "unknown"}`` (the
        amount is in whole units of the currency). A repeat with the same
        status answers the model as it stands, so the client retries the call
        when the connection fails."""
        fields: dict[str, Any] = {
            "figures": figures,
            "cost": cost,
            "outputs": outputs,
            "params": params,
            "non_semantic": non_semantic,
        }
        body: dict[str, Any] = {"status": status}
        body.update({key: value for key, value in fields.items() if value is not None})
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models/external/finish",
            params={"id": model_id},
            body=body,
            options={"retry": True},
        )

    def log_model_metrics(
        self, model_id: str, points: Sequence[Mapping[str, Any]]
    ) -> models.EvalModelMetricsReceipt:
        """Send metric points of a model (``POST /v1/evals/models/metrics``): at
        most 1,000 in one call (more is ``400 metric_points_limit``, as is a
        model that would pass its limit of names or points). A point is
        ``{"step": ..., "name": ..., "value": ..., "at": ..., "context": ...}``:
        ``name`` is ``[a-z0-9_./-]``, 1 to 100 characters (``"train/loss"``),
        ``at`` is optional (milliseconds since the Unix epoch) and ``context``
        is at most 8 pairs of strings (``{"split": "val"}``). A point with the
        same step, name and context as one the model holds is kept once, the
        later value winning, so the call can be sent again: the client retries
        it when the connection fails. A model holds at most 1,000 calls of
        points, so send full batches: :class:`lbb.ModelRun` does. The receipt
        counts the ``accepted`` and ``duplicates`` of the call and what the
        model holds (``points``, ``names``, ``last_step``)."""
        return self._client._model_request(
            models.EvalModelMetricsReceipt,
            "POST",
            "/v1/evals/models/metrics",
            params={"id": model_id},
            body={"points": list(points)},
            options={"retry": True},
        )

    def note_model(
        self,
        model_id: str,
        *,
        hypothesis: str | None = None,
        decision: Literal["keep", "drop", "park"] | None = None,
        decision_note: str | None = None,
        tags: Sequence[str] | None = None,
        notes: str | None = None,
    ) -> models.EvalModel:
        """Record the intent and the decision about a model that ran outside
        LBB (``POST /v1/evals/models/note``). A field you do not pass is not
        changed. ``hypothesis`` (at most 2,000 characters), ``decision_note``
        and ``notes`` replace what the model holds; ``tags`` are added;
        ``decision`` is ``"keep"``, ``"drop"`` or ``"park"``. The call can be
        sent again: the client retries it when the connection fails."""
        fields: dict[str, Any] = {
            "hypothesis": hypothesis,
            "decision": decision,
            "decision_note": decision_note,
            "tags": tags,
            "notes": notes,
        }
        return self._client._model_request(
            models.EvalModel,
            "POST",
            "/v1/evals/models/note",
            params={"id": model_id},
            body={key: value for key, value in fields.items() if value is not None},
            options={"retry": True},
        )

    def report_model_results(
        self, model_id: str, results: Sequence[Mapping[str, Any]]
    ) -> models.EvalModelResultsReceipt:
        """State numbers a model got on a test that ran outside LBB
        (``POST /v1/evals/models/results``): 1 to 200 ``results`` in a call (a
        longer list is a ``ValueError``), and a model holds at most 500. A
        result is ``{"test": ..., "scorer": ..., "label": ..., "value": ...}``
        and may add ``ci`` (``[low, high]``), ``n_unit``, ``vs``,
        ``test_settings``, ``source`` and ``notes``. The ``test`` names itself
        with at least one of ``name``, ``release`` (``rel_…``), ``dataset``
        (``ds_…``) or ``described`` (``{"name": ..., "version": ...}``: data
        that is not in LBB), and may add ``reference``, ``examples`` and
        ``gold``. The ``scorer`` is ``{"name": ..., "version": ...}`` (the
        version is optional) and ``label`` is what the number measures (``"all"``).
        ``vs`` is ``{"model": ..., "delta": ..., "ci": ...}``: another model of
        the graph, by id or name, and the difference you state. ``source`` is
        ``{"file": ..., "location": ...}``: ``file`` is the SHA-256 of a File of
        the graph. A field that the route does not know is ``400``.

        A reported result is never one LBB scored: the model shows it as
        ``reported_results`` (each ``kind`` is ``"reported"``) in
        :meth:`get_model`. It works for a model LBB trained and for one that
        ran outside LBB. Results of one test, reference, scorer (name and
        version), label and ``test_settings`` are one result: the same number
        again changes nothing (``unchanged``) and another number replaces it
        (``updated``). So the call can be sent again: the client retries it
        when the connection fails. The receipt counts the ``accepted`` (new),
        ``updated`` and ``unchanged`` results of the call and the ``total`` the
        model holds."""
        entries = [dict(entry) for entry in results]
        if not 1 <= len(entries) <= REPORTED_RESULTS_BATCH_MAX:
            raise ValueError(
                f"report_model_results takes 1 to {REPORTED_RESULTS_BATCH_MAX} results "
                f"in a call, not {len(entries)}"
            )
        return self._client._model_request(
            models.EvalModelResultsReceipt,
            "POST",
            "/v1/evals/models/results",
            params={"id": model_id},
            body={"results": entries},
            options={"retry": True},
        )

    def import_models(
        self,
        *,
        dry_run: bool,
        datasets: Sequence[Mapping[str, Any]] | None = None,
        models: Sequence[Mapping[str, Any]] | None = None,
        results: Sequence[Mapping[str, Any]] | None = None,
    ) -> _models.EvalModelImportReport:
        """Bring models that ran outside LBB, the data they used and the numbers
        reported of them into the graph in one call
        (``POST /v1/evals/models/import``). ``dry_run`` is always stated, so a
        call never writes by default: ``True`` checks everything and writes
        nothing; ``False`` checks everything first, writes nothing when any item
        is refused (the error is that of the first issue), and else writes.

        ``datasets`` (at most 200) are described datasets, ``{"name": ...,
        "version": ..., "url": ..., "rows": ..., "digest": ..., "notes": ...}``.
        ``models`` (at most 100) are the fields of :meth:`start_external_model`
        with ``name``, and also ``status`` (``"done"`` by default, ``"failed"``
        or ``"stopped"``), ``figures``, ``cost``, ``outputs``, ``outputs_deleted``,
        ``decision``, ``decision_note``, ``started`` and ``ended`` (RFC 3339 or
        ``YYYY-MM-DD``), ``unknown`` (the names of fields the source does not
        state) and ``field_sources`` (field to source text). ``results`` (at most
        2,000) are ``{"model": ..., "result": ...}``: a model of the graph or of
        the call, by id or name, and a result as :meth:`report_model_results`
        takes it.

        The models are written with a parent or a control first, then the
        results; every write is idempotent, so the call can be sent again: the
        client retries it when the connection fails. The report says, for each
        dataset and model, whether it would be or was made (``create``), is there
        as stated (``exists``) or conflicts (``conflict``), what each field
        counts (``fields``), how many results are new, replaced or kept
        (``results``) and the ``issues``."""
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be True or False")
        fields: dict[str, Sequence[Mapping[str, Any]] | None] = {
            "datasets": datasets,
            "models": models,
            "results": results,
        }
        body: dict[str, Any] = {"dry_run": dry_run}
        for key, items in fields.items():
            if items is not None:
                body[key] = [dict(item) for item in items]
        return self._client._model_request(
            _models.EvalModelImportReport,
            "POST",
            "/v1/evals/models/import",
            body=body,
            options={"retry": True},
        )

    def summary(self) -> Any:
        """Settings, golden counts, unlabeled traces, the latest run, and the score by commit."""
        return self._client._request("GET", "/v1/evals")

    def traces(self, *, limit: int | None = None, unlabeled: bool = False) -> Any:
        """Recent traces, newest first."""
        return self._client._request(
            "GET",
            "/v1/evals/traces",
            params={"limit": limit, "unlabeled": "true" if unlabeled else None},
        )

    def trace(self, trace_id: str) -> Any:
        """One trace: the request, its query, its results, and their labels."""
        return self._client._request("GET", "/v1/evals/trace", params={"id": trace_id})

    def label(
        self,
        trace_id: str,
        *,
        item: str | None = None,
        valid: bool | None = None,
        items: list[Mapping[str, Any]] | None = None,
        by: str | None = None,
        note: str | None = None,
        source: str | None = None,
        sparql: str | None = None,
        route: str | None = None,
    ) -> Any:
        """Thumbs up or down on a trace.

        One result as `item` + `valid`, or several as
        `items=[{"id": ..., "valid": ...}]`: each label judges one result, a
        citation of the answer.

        On a question's trace, `valid` alone judges the whole answer:
        `valid=True` makes the trace's query the golden query of the question;
        `valid=False` with `sparql` gives the right query, which becomes the
        golden query (the server checks and runs it once); `valid=False`
        alone marks the answer wrong. `route` with an answer label that
        names the query (`valid=True`, or `valid=False` with `sparql`) sets
        the route the question expects; `valid=True` alone takes the
        trace's route."""
        body: dict[str, Any] = {}
        if item is not None:
            body["item"] = item
        if valid is not None:
            body["valid"] = valid
        if items is not None:
            body["items"] = [dict(entry) for entry in items]
        if by is not None:
            body["by"] = by
        if note is not None:
            body["note"] = note
        if source is not None:
            body["source"] = source
        if sparql is not None:
            body["sparql"] = sparql
        if route is not None:
            body["route"] = route
        return self._client._request(
            "POST", "/v1/evals/label", params={"trace": trace_id}, body=body
        )

    def judge(self, *, trace_id: str | None = None, limit: int | None = None) -> Any:
        """Let the managed judge label the results of one trace, or of a batch of traces."""
        return self._client._request(
            "POST", "/v1/evals/judge", params={"trace": trace_id, "limit": limit}
        )

    def goldens(self) -> Any:
        return self._client._request("GET", "/v1/evals/goldens")

    def create_golden(
        self,
        sparql: str,
        *,
        request: str | None = None,
        entailment: str | None = None,
    ) -> Any:
        """Freeze a query: every result it returns now is relevant."""
        body: dict[str, Any] = {"sparql": sparql}
        if request is not None:
            body["request"] = request
        if entailment is not None:
            body["entailment"] = entailment
        return self._client._request("POST", "/v1/evals/goldens", body=body)

    def accept_golden(self, golden_id: str, *, consistency: str | None = None) -> Any:
        """Accept the rows a golden returns now as its new reference."""
        return self._client._request(
            "POST",
            "/v1/evals/goldens/accept",
            params={"id": golden_id, "consistency": consistency},
        )

    def delete_golden(self, golden_id: str) -> Any:
        return self._client._request(
            "DELETE", "/v1/evals/goldens", params={"id": golden_id}
        )

    def run(self, *, consistency: str | None = None) -> Any:
        """Replay every golden at the current commit."""
        return self._client._request(
            "POST", "/v1/evals/run", params={"consistency": consistency}
        )

    def run_answers(
        self,
        answers: list[Mapping[str, Any]],
        *,
        runner: str | None = None,
        consistency: str | None = None,
    ) -> Any:
        """Check your app's own answers to the question goldens.

        Ask each golden's `request` with your own loop, then send one answer
        per golden: `{"golden": id, "sparql": ..., "route": ...}`, with the
        query whose rows hold the answer and the `route` of
        `query.ask(question, mode="route")`. Leave out `sparql` when the app
        found the question unanswerable; send `error` when it failed. The
        server runs each query and checks it as it checks Ask's answer.
        `runner` names your app (default `app`); its runs are a series of
        their own: `results(runner=...)`."""
        body: dict[str, Any] = {"answers": [dict(answer) for answer in answers]}
        if runner is not None:
            body["runner"] = runner
        return self._client._request(
            "POST",
            "/v1/evals/run/answers",
            params={"consistency": consistency},
            body=body,
        )

    def results(self, *, limit: int | None = None, runner: str | None = None) -> Any:
        """The runs, newest first: the server's, or one app's (`runner`)."""
        return self._client._request(
            "GET", "/v1/evals/results", params={"limit": limit, "runner": runner}
        )

    def settings(self) -> Any:
        return self._client._request("GET", "/v1/evals/settings")

    def set_settings(self, body: Body) -> Any:
        return self._client._request("PUT", "/v1/evals/settings", body=body)


def _enum_value(value: Any) -> Any:
    """The wire value of a generated enum member, or the value itself."""
    return getattr(value, "value", value)


def _delete_params(params: dict[str, Any], open_review_items: Any) -> dict[str, Any]:
    """The query of a workflow delete: ``open_review_items`` only when set."""
    if open_review_items is not None:
        params["open_review_items"] = _enum_value(open_review_items)
    return params


class _AnswerTestsNamespace:
    """Answer tests: one change tested on a diagnosed ``ask`` call before
    anyone applies it (``/v1/models/checks/answer-tests``).

    Arm A is Ask as it is, arm B is Ask with the change. Both answer the
    question, the checker's rewordings of it and a guard set of questions
    answered right, at one pinned commit, and the checker grades each
    answer. The test runs as a workflow turn; ``verdict`` says whether the
    change worked (``worked``, ``no_change``, ``worse``, ``too_few``).
    Nothing is applied.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def create(
        self,
        call_id: str,
        *,
        step: int | None = None,
        change: dict[str, Any] | None = None,
        guard: int | None = None,
        rewordings: bool | None = None,
        replays: int | None = None,
        max_cost_usd: float | None = None,
    ) -> Any:
        """Start a test of next step ``step`` (an index of the diagnosis's
        ``next_steps``) or of ``change`` (``{"kind": "ask_rerank"}``, or
        ``{"kind": "instructions", "instructions": {"id", "version"}}``).
        Call :meth:`estimate` first and show its cost. A step with no test
        yet raises ``diagnosis_step_untestable``."""
        return self._client._request(
            "POST",
            "/v1/models/checks/answer-tests",
            params={"call": call_id},
            body=_answer_test_body(step, change, guard, rewordings, replays, max_cost_usd),
        )

    def estimate(
        self,
        call_id: str,
        *,
        step: int | None = None,
        change: dict[str, Any] | None = None,
        guard: int | None = None,
        rewordings: bool | None = None,
        replays: int | None = None,
        max_cost_usd: float | None = None,
    ) -> Any:
        """What :meth:`create` with the same arguments would cost. Writes
        nothing and calls no model."""
        return self._client._request(
            "POST",
            "/v1/models/checks/answer-tests/estimate",
            params={"call": call_id},
            body=_answer_test_body(step, change, guard, rewordings, replays, max_cost_usd),
        )

    def list(self, *, call: str | None = None) -> Any:
        """The graph's tests, newest first; with ``call``, that call's."""
        return self._client._request(
            "GET", "/v1/models/checks/answer-tests", params={"call": call}
        )

    def get(self, test_id: str) -> Any:
        """One test with each arm's answers, the reports and the verdict.
        Read it again until ``status`` is ``done``, ``failed`` or
        ``cancelled``."""
        return self._client._request(
            "GET", "/v1/models/checks/answer-tests/get", params={"id": test_id}
        )

    def cancel(self, test_id: str) -> Any:
        """Cancel a test; it keeps the verdict of what it compared."""
        return self._client._request(
            "POST", "/v1/models/checks/answer-tests/cancel", params={"id": test_id}
        )


def _answer_test_body(
    step: int | None,
    change: dict[str, Any] | None,
    guard: int | None,
    rewordings: bool | None,
    replays: int | None,
    max_cost_usd: float | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "step": step,
        "change": change,
        "guard": guard,
        "rewordings": rewordings,
        "replays": replays,
        "max_cost_usd": max_cost_usd,
    }
    return {key: value for key, value in body.items() if value is not None}


class _ChecksNamespace:
    """Model checks: the log of the model calls LBB makes for its own work on
    the graph (rerank, route, rewrite, fit, propose, label, embed, answer,
    ask), the checks a judge model makes of a sample of them, and the reviews
    people make of the checks. A review is the call's ground truth.

    Reading calls and checks and reviewing a check use no model.
    :meth:`check_call` spends the platform's judge budget.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client
        self.answer_tests = _AnswerTestsNamespace(client)

    def summary(self, *, month: str | None = None) -> Any:
        """One month of checks (``yyyy-mm``, UTC; the current month by
        default): per job and model the checks, the mean score, right,
        partly and wrong, the reviews and corrections; the judge's agreement
        with people; today's budget; whether the server has a checker; the
        month's model calls."""
        return self._client._request(
            "GET", "/v1/models/checks/summary", params={"month": month}
        )

    def list(
        self,
        *,
        job: str | models.ModelJob | None = None,
        month: str | None = None,
        verdict: str | models.CheckVerdict | None = None,
        reviewed: bool | None = None,
        after: str | None = None,
        limit: int | None = None,
    ) -> Any:
        """The checks of a month, newest first (``GET /v1/models/checks``).

        ``verdict`` (``right``, ``partly`` or ``wrong``) filters the ground
        truth; ``reviewed=True`` keeps the checks a person reviewed,
        ``False`` the others. ``after`` is the ``next_after`` of the previous
        page; ``limit`` is 1 to 100 (default 50).
        """
        return self._client._request(
            "GET",
            "/v1/models/checks",
            params={
                "job": _enum_value(job),
                "month": month,
                "verdict": _enum_value(verdict),
                "reviewed": reviewed,
                "after": after,
                "limit": limit,
            },
        )

    def review(
        self,
        call_id: str,
        *,
        agree: bool,
        verdict: str | models.CheckVerdict | None = None,
        score: float | None = None,
        reference: Any | None = None,
        note: str | None = None,
    ) -> Any:
        """Agree with the judge, or correct it (``POST /v1/models/checks/review``).

        ``agree=True`` keeps the judge's verdict (with an optional ``note``).
        ``agree=False`` corrects it: ``verdict`` is required, ``score`` is 0
        to 1, ``reference`` is the right answer (for a rerank or label check
        ``{"grades": {"<hit id>": 0..3}}``), and ``note`` is at most 2,000
        characters. The review becomes the call's ground truth and replaces
        an earlier review, which moves to ``history``. Arguments left at
        ``None`` stay off the wire. Returns the check.
        """
        body: dict[str, Any] = {"agree": agree}
        if verdict is not None:
            body["verdict"] = _enum_value(verdict)
        if score is not None:
            body["score"] = score
        if reference is not None:
            body["reference"] = reference
        if note is not None:
            body["note"] = note
        return self._client._request(
            "POST", "/v1/models/checks/review", params={"id": call_id}, body=body
        )

    def diagnose(self, call_id: str) -> Any:
        """Find why one answer of ``ask`` was weak, and what to do about it
        (``POST /v1/models/checks/diagnose``).

        At the commit the call read, the judge grades the entities the
        answer reached, the names the server linked and the hits of one
        search of the question over the graph. The result (the shape of
        ``models.ModelCheckDiagnosis``) leads with ``outcome`` (``missed``,
        ``broader_only``, ``answered_badly`` or ``not_in_graph``),
        ``summary`` and ``next_steps``; ``best`` and ``used`` are the
        entities that explain it, and ``evidence`` holds every graded
        entity. Uses the judge and counts on the check budget.
        """
        return self._client._request(
            "POST", "/v1/models/checks/diagnose", params={"call": call_id}
        )

    def diagnosis(self, call_id: str) -> Any:
        """The stored diagnosis of one ``ask`` call
        (``GET /v1/models/checks/diagnosis``); 404 when it has none."""
        return self._client._request(
            "GET", "/v1/models/checks/diagnosis", params={"call": call_id}
        )

    def export(
        self,
        *,
        job: str | models.ModelJob | None = None,
        month: str | None = None,
    ) -> Any:
        """The checks of a month as a list of parsed JSON lines, oldest first
        (``GET /v1/models/checks/export``): ``{"call": ..., "check": ...}``,
        ``call`` ``None`` when the log no longer holds it. At most 10,000
        lines."""
        return self._client._request(
            "GET",
            "/v1/models/checks/export",
            params={"job": _enum_value(job), "month": month},
        )

    def calls(
        self,
        *,
        job: str | models.ModelJob | None = None,
        outcome: str | None = None,
        workflow: str | None = None,
        day: str | None = None,
        checked: bool | None = None,
        after: str | None = None,
        limit: int | None = None,
    ) -> Any:
        """The call log, newest first (``GET /v1/models/calls``).

        ``day`` (``yyyy-mm-dd``, UTC) is the newest day of the page (default
        today, or the day of ``after``); a page reads back at most 31 days.
        ``checked=True`` keeps the calls that have a check, ``False`` those
        without one. ``outcome="failed"`` keeps the calls that failed,
        ``"ok"`` the others. ``workflow`` keeps the calls that count under one
        workflow (``"@activities"``: the activity calls of no named workflow).
        ``after`` is the ``next_after`` of the previous page;
        ``limit`` is 1 to 100 (default 50).
        """
        return self._client._request(
            "GET",
            "/v1/models/calls",
            params={
                "job": _enum_value(job),
                "outcome": outcome,
                "workflow": workflow,
                "day": day,
                "checked": checked,
                "after": after,
                "limit": limit,
            },
        )

    def call(self, call_id: str) -> Any:
        """One call: its input and output, its groundings as text, and its check."""
        return self._client._request(
            "GET", "/v1/models/calls/get", params={"id": call_id}
        )

    def check_call(self, call_id: str, *, options: RequestOptions | None = None) -> Any:
        """Ask the judge to check one call now (``POST /v1/models/calls/check``).

        The call goes to the graph's checks workflow; a call that has a check
        is checked again, and its review stays. Returns ``{"queued": True}``.
        ``400 model_call_not_checkable`` for an ``embed`` call or a failed
        call; ``503`` without a checker. A check spends the platform's judge
        budget, so a failed call is not retried unless
        ``options={"retry": True}``.
        """
        return self._client._request(
            "POST",
            "/v1/models/calls/check",
            params={"id": call_id},
            options={"retry": False, **(options or {})},
        )


TrialCandidate = Mapping[str, Any] | models.ModelTrialModel
"""A model to test: ``{"provider": ..., "model": ..., "effort": ...}`` or a
:class:`~lbb.models.ModelTrialModel`. ``effort`` is for Claude models only."""

#: The trial statuses after which a trial changes no more.
_TRIAL_ENDED = frozenset({"done", "stopped", "failed"})


def _trial_candidate(candidate: TrialCandidate) -> dict[str, Any]:
    if isinstance(candidate, models.ModelTrialModel):
        return candidate.model_dump(mode="json", exclude_none=True)
    return {key: value for key, value in dict(candidate).items() if value is not None}


def _trial_settled(trial: Any, until: str) -> bool:
    """Whether :meth:`wait` returns: the trial ended, or (``until="compared"``)
    it no longer runs."""
    if until not in ("compared", "ended"):
        raise ValueError('until must be "compared" or "ended"')
    status = _enum_value(trial.status)
    return status in _TRIAL_ENDED or (until == "compared" and status != "running")


def _trial_timeout(trial_id: str, trial: Any) -> TimeoutError:
    return TimeoutError(
        f"timed out waiting for model trial {trial_id} "
        f"({_enum_value(trial.status)}, {trial.report.calls} calls compared)"
    )


#: One review item; ``REVIEWS_DETAIL_PATH`` is its earlier name, which a
#: data plane older than ``/v1/reviews/get`` serves.
REVIEWS_GET_PATH = "/v1/reviews/get"
REVIEWS_DETAIL_PATH = "/v1/reviews/detail"


def _missing_route(error: LbbError) -> bool:
    """Whether an error is a data plane's answer to a route it does not
    have (its catch-all 404, "no route for …"), not a handler's not-found."""
    return error.status_code == 404 and str(error).startswith("no route for")


class _ErasuresNamespace:
    """Subject erasure (GDPR): remove what a person said from a graph.

    An erasure retracts every statement that names a subject, as subject or
    object, in one commit. From that commit on, every read at every
    ``as_of_commit_seq`` hides those statements. A background purge then
    deletes them from storage, backups included, before the erasure's
    ``deadline``. An erasure cannot be undone.

    Text is not searched. A passage or quote that only mentions the person
    goes when you name it, or when a ``follow`` rule reaches it through a
    link, for example ``{"predicate": "https://…/spokenBy", "direction":
    "in"}``. Call :meth:`preview` first to see the scope.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    @staticmethod
    def _scope(
        subjects: Sequence[str] | None,
        files: Sequence[str] | None,
        follow: Sequence[Mapping[str, Any]] | None,
        accept_shape_violations: bool,
        dry_run: bool,
    ) -> dict[str, Any]:
        return {
            "subjects": list(subjects or []),
            "files": list(files or []),
            "follow": [dict(rule) for rule in follow or []],
            "accept_shape_violations": accept_shape_violations,
            "dry_run": dry_run,
        }

    def preview(
        self,
        *,
        subjects: Sequence[str] | None = None,
        files: Sequence[str] | None = None,
        follow: Sequence[Mapping[str, Any]] | None = None,
        accept_shape_violations: bool = False,
    ) -> Any:
        """The scope of an erasure at the head: ``{object:
        "erasure_preview", counts, follow, samples, shape_violations}`` (up
        to 50 sample statements). Writes nothing."""
        return self._client._request(
            "POST",
            "/v1/erasures",
            body=self._scope(subjects, files, follow, accept_shape_violations, True),
        )

    def erase(
        self,
        *,
        subjects: Sequence[str] | None = None,
        files: Sequence[str] | None = None,
        follow: Sequence[Mapping[str, Any]] | None = None,
        accept_shape_violations: bool = False,
        idempotency_key: str | None = None,
    ) -> Any:
        """Erase the scope and return the erasure (``ers_…``). Pass your own
        ``idempotency_key`` so that a rerun of your code answers the first
        erasure (``idempotent_replay: True``) instead of starting another."""
        return self._client._request(
            "POST",
            "/v1/erasures",
            body=self._scope(subjects, files, follow, accept_shape_violations, False),
            idempotency_key=idempotency_key or self._client.idempotency_key("erase"),
        )

    def get(self, id: str) -> Any:
        """One erasure by its id (``ers_…``)."""
        return self._client._request("GET", "/v1/erasures/get", params={"id": id})

    def list(self) -> Any:
        """The graph's erasures, newest first: ``{object: "list", data,
        has_more}``."""
        return self._client._request("GET", "/v1/erasures")


class _ReviewsNamespace:
    """Review: questions for a person (human in the loop).

    A review item (``rev_…``) asks to confirm or correct a value, pick an
    option, grade an output, answer in free text, or accept a change (an
    ontology suggestion). Its answer writes a value's accept or correction
    to the graph, is a calibration label, and is sent to the workflow that
    asked as a ``review.answered`` event. ``/v1/reviews`` is the canonical
    surface; ``client.ontology`` suggestions are the view of kind ``change``.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def create(self, body: Mapping[str, Any]) -> Any:
        """Ask a person: file an item of kind ``value``, ``choice``,
        ``grade`` or ``answer``. The same ``key`` again updates the item; an
        answered one comes back unchanged, with its answer."""
        return self._client._request("POST", "/v1/reviews", body=dict(body))

    def list(
        self,
        *,
        status: str | None = None,
        kind: str | Sequence[str] | None = None,
        scope: str | None = None,
        origin_id: str | None = None,
        workflow: str | None = None,
        run: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        key: str | Sequence[str] | None = None,
        eval_id: str | None = None,
        updated_since: str | datetime | None = None,
        updated_until: str | datetime | None = None,
    ) -> Any:
        """One page of items, the latest update first: ``{object: "list",
        data, has_more, next_cursor, total_count}``. ``kind`` is one kind or
        several; ``key`` one producer key or several (at most 100);
        ``eval_id`` the items of one owner record Evals filed for (a
        calibration session, a model call's check, a golden);
        ``updated_since`` (at or after) and ``updated_until`` (before) a
        time range, in RFC 3339 or as an aware ``datetime``. Pass
        ``next_cursor`` as ``cursor`` for the next page; the cursor is
        opaque. ``total_count`` counts the matches on all pages."""
        if kind is not None and not isinstance(kind, str):
            kind = ",".join(_enum_value(each) for each in kind)
        if key is not None and not isinstance(key, str):
            key = ",".join(key)
        return self._client._request(
            "GET",
            "/v1/reviews",
            params={
                "status": _enum_value(status),
                "kind": _enum_value(kind),
                "scope": _enum_value(scope),
                "origin_id": origin_id,
                "workflow": workflow,
                "run": run,
                "limit": limit,
                "cursor": cursor,
                "key": key,
                "eval_id": eval_id,
                "updated_since": _rfc3339(updated_since),
                "updated_until": _rfc3339(updated_until),
            },
        )

    def patterns(
        self,
        *,
        status: str | None = None,
        origin_id: str | None = None,
        type: str | None = None,
        eval_id: str | None = None,
    ) -> Any:
        """The live items of every kind grouped by pattern, the largest
        first, by their ``rev_`` ids. ``status`` is ``open``, ``answered``
        or ``withdrawn``; ``eval_id`` keeps the items of one owner record."""
        return self._client._request(
            "GET",
            "/v1/reviews/patterns",
            params={
                "status": status,
                "origin_id": origin_id,
                "type": type,
                "eval_id": eval_id,
            },
        )

    def get(self, id: str) -> Any:
        """One item with its question, evidence, answer and effects
        (``GET /v1/reviews/get``). A data plane older than that route is
        read at its earlier name, ``/v1/reviews/detail``."""
        return self._client._request("GET", REVIEWS_GET_PATH, params={"id": id})

    def answer(
        self,
        id: str,
        *,
        answer: Mapping[str, Any],
        revision: int | None = None,
        edits: Mapping[str, Any] | None = None,
        comment: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Answer an item. ``revision`` is the revision the person saw: an
        item revised since answers ``409 review_stale``. A retry sends the
        same ``Idempotency-Key`` (``idempotency_key``, else one this call
        makes) and returns the item; the key with another answer answers
        ``409 idempotency_conflict``."""
        body: dict[str, Any] = {"answer": dict(answer)}
        if revision is not None:
            body["revision"] = revision
        if edits is not None:
            body["edits"] = dict(edits)
        if comment is not None:
            body["comment"] = comment
        return self._client._request(
            "POST",
            "/v1/reviews/answer",
            params={"id": id},
            body=body,
            idempotency_key=idempotency_key or self._client.idempotency_key("reviews.answer"),
        )

    def answer_batch(
        self,
        ids: Sequence[str],
        *,
        answer: Mapping[str, Any],
        shown: Sequence[str] | None = None,
        pattern: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """One answer for up to 500 items, each checked against its own
        kind. A retry sends the same ``Idempotency-Key`` and returns the
        first response."""
        body: dict[str, Any] = {"ids": list(ids), "answer": dict(answer)}
        if shown is not None:
            body["shown"] = list(shown)
        if pattern is not None:
            body["pattern"] = pattern
        return self._client._request(
            "POST",
            "/v1/reviews/answer-batch",
            body=body,
            idempotency_key=idempotency_key or self._client.idempotency_key("reviews.answer_batch"),
        )

    def withdraw(
        self, id: str, reason: str, *, idempotency_key: str | None = None
    ) -> Any:
        """Withdraw an item as its producer. A retry sends the same
        ``Idempotency-Key``."""
        return self._client._request(
            "POST",
            "/v1/reviews/withdraw",
            params={"id": id},
            body={"reason": reason},
            idempotency_key=idempotency_key or self._client.idempotency_key("reviews.withdraw"),
        )

    def comment(
        self,
        id: str,
        *,
        text: str,
        author: str | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        """Add a comment to an item's discussion. A retry sends the same
        ``Idempotency-Key``."""
        payload: dict[str, Any] = {"text": text}
        if author is not None:
            payload["author"] = author
        return self._client._request(
            "POST",
            "/v1/reviews/comment",
            params={"id": id},
            body=payload,
            idempotency_key=idempotency_key or self._client.idempotency_key("reviews.comment"),
        )


class _ModelTrialsNamespace:
    """Model trials: test another model on one use of a model on the graph
    (question answers ``ask``, query routing ``route``, search rerank
    ``rerank``, ontology fit ``fit``, eval labels ``label``).

    The candidate answers the use's checked calls again, and both models are
    scored against the same ground truth (a person's review, else the
    judge's verdict). The model the use runs now is the one compared; when
    another model made a call (before a switch), the model in use answers it
    again too. A trial runs by itself on the server and changes no model.
    When ``report.qualifies`` (it meets the bar), switch with
    ``client.models.switches.create(trial=...)``::

        started = client.models.trials.create(
            candidate={"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "low"},
            jobs=["ask"],
        )
        trial = client.models.trials.wait(started.trials[0].id)
        if trial.report.qualifies:
            client.models.switches.create(trial=trial.id)
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def options(self) -> models.ModelTrialOptionsResponse:
        """What you can test, per use (``GET /v1/models/trials/options``):
        the model it runs now (``current``), the catalog's model
        (``default``), a switch (``switched``), its checked calls, and the
        candidates with their efforts, prices and whether this server holds
        their key. ``available`` is ``False`` with a ``reason`` when trials
        cannot run here (they need the model workflows and a checker)."""
        return self._client._model_request(
            models.ModelTrialOptionsResponse, "GET", "/v1/models/trials/options"
        )

    def create(
        self,
        *,
        candidate: TrialCandidate,
        jobs: Sequence[str | models.ModelJob] | None = None,
        target: int | None = None,
        days: int | None = None,
        max_cost_usd: float | None = None,
    ) -> models.ModelTrialStartResponse:
        """Start a trial of ``candidate`` on each use in ``jobs``
        (``POST /v1/models/trials``); without ``jobs``, on every use it can do
        that has checked calls.

        An open trial of the same use and candidate comes back as it is, so
        this is safe to call again. A use the candidate cannot do, or that
        runs it now, is in ``skipped`` with the reason. ``target`` is the
        calls to compare (default 40, at most 100); ``days`` how long the
        trial takes new checks (default 14, at most 30); ``max_cost_usd``
        the cost limit of each trial in US dollars (default the server's, at
        most 100). Raises
        :class:`LbbError` ``trials_unavailable`` (503) without workflows or a
        checker, ``trial_candidate_unavailable`` (409) without the provider's
        key.
        """
        body: dict[str, Any] = {"candidate": _trial_candidate(candidate)}
        if jobs is not None:
            body["jobs"] = [_enum_value(job) for job in jobs]
        if target is not None:
            body["target"] = target
        if days is not None:
            body["days"] = days
        if max_cost_usd is not None:
            body["max_cost_usd"] = max_cost_usd
        return self._client._model_request(
            models.ModelTrialStartResponse, "POST", "/v1/models/trials", body=body
        )

    def list(
        self,
        *,
        job: str | models.ModelJob | None = None,
        limit: int | None = None,
    ) -> models.ModelTrialListResponse:
        """The graph's trials, newest first, with their reports and without
        their calls (``GET /v1/models/trials``). ``limit`` is 1 to 50
        (default 20)."""
        return self._client._model_request(
            models.ModelTrialListResponse,
            "GET",
            "/v1/models/trials",
            params={"job": _enum_value(job), "limit": limit},
        )

    def get(self, trial_id: str) -> models.ModelTrial:
        """One trial with its report and every compared call
        (``GET /v1/models/trials/get``)."""
        return self._client._model_request(
            models.ModelTrial, "GET", "/v1/models/trials/get", params={"id": trial_id}
        )

    def call(self, trial_id: str, call_id: str) -> models.ModelTrialCallResponse:
        """One compared call: the logged call, its check (the ground truth)
        and the candidate's answer (``GET /v1/models/trials/call``).
        ``answer["current"]`` is the answer of the model in use when it
        answered the call again."""
        return self._client._model_request(
            models.ModelTrialCallResponse,
            "GET",
            "/v1/models/trials/call",
            params={"id": trial_id, "call": call_id},
        )

    def stop(self, trial_id: str) -> models.ModelTrial:
        """Stop a running or collecting trial (``POST /v1/models/trials/stop``).
        It keeps what it compared."""
        return self._client._model_request(
            models.ModelTrial, "POST", "/v1/models/trials/stop", params={"id": trial_id}
        )

    def limit(self, trial_id: str, max_cost_usd: float) -> models.ModelTrial:
        """Change the cost limit of a trial, in US dollars
        (``POST /v1/models/trials/limit``). A trial that ended at its limit,
        before its target and its days, opens again."""
        return self._client._model_request(
            models.ModelTrial,
            "POST",
            "/v1/models/trials/limit",
            params={"id": trial_id},
            body={"max_cost_usd": max_cost_usd},
        )


class _ModelCalibrationNamespace:
    """Calibration sessions: the server measures a threshold for one job (or a
    workflow's gate) against the graph's call log. Reading sessions and the
    thresholds in force works with an API key. Apply a session through
    ``POST /v1/models/calibration/apply`` with the same key. The separate
    inbox-gate proposal route, ``POST /v1/workflows/triggered/calibration/apply``,
    requires a console session in SaaS mode."""

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        self._client = client
        self._graph = graph

    def _scope(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return _graph_scoped(self._graph, params)

    def list(self, *, limit: int | None = None) -> models.ModelCalibrationListResponse:
        """The graph's calibration sessions, newest first; ``limit`` caps the
        page."""
        return self._client._model_request(
            models.ModelCalibrationListResponse,
            "GET",
            "/v1/models/calibration",
            params=self._scope({"limit": limit}),
        )

    def get(self, session_id: str) -> models.ModelCalibrationSession:
        """One calibration session: options, judge calls, questions, report."""
        return self._client._model_request(
            models.ModelCalibrationSession,
            "GET",
            "/v1/models/calibration/get",
            params=self._scope({"id": session_id}),
        )

    def start(
        self,
        *,
        job: str | models.ModelJob,
        workflow: str | None = None,
        budget_usd: float | None = None,
        max_questions: int | None = None,
        sample_per_band: int | None = None,
        since_days: int | None = None,
        target_precision: float | None = None,
        idempotency_key: str | None = None,
    ) -> models.ModelCalibrationSession:
        """Start a session for one ``job``. A ``route`` session is general; a
        session with ``workflow`` measures that workflow's gate (``resolve``,
        ``infer`` or ``map``). The session spends the judge budget as it goes.
        Only rate-limit responses are retried; a lost response may have
        already started the session."""
        body: dict[str, Any] = {"job": _enum_value(job)}
        if workflow is not None:
            body["workflow"] = workflow
        if budget_usd is not None:
            body["budget_usd"] = budget_usd
        if max_questions is not None:
            body["max_questions"] = max_questions
        if sample_per_band is not None:
            body["sample_per_band"] = sample_per_band
        if since_days is not None:
            body["since_days"] = since_days
        if target_precision is not None:
            body["target_precision"] = target_precision
        return self._client._model_request(
            models.ModelCalibrationSession,
            "POST",
            "/v1/models/calibration",
            body=body,
            params=self._scope(),
            idempotency_key=idempotency_key
            or self._client.idempotency_key("models.calibration.start"),
            options={"retry": "rate_limited"},
        )


class _WorkflowTestsNamespace:
    """Workflow tests: a ``values.extract`` workflow runs on chosen inputs and
    writes nothing to the graph. A person answers each value, and the answers
    save as the test's one Evals dataset. A test goes ``queued``,
    ``running``, then ``done``, ``failed`` or ``cancelled``::

        started = client.workflows.tests.create(name="sinks", sample=6)
        test = client.workflows.tests.wait(started.id)
        client.workflows.tests.answer(
            test.id, test.inputs[0].iri, "width_cm", {"decision": "correct", "value": 45}
        )
        dataset = client.evals.datasets.create(
            "sinks answers", source={"kind": "test", "id": test.id}
        )
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def create(
        self,
        *,
        name: str | None = None,
        install: Mapping[str, Any] | None = None,
        revision: str | None = None,
        models: Mapping[str, TrialCandidate] | None = None,
        iris: Sequence[str] | None = None,
        sample: int | None = None,
        idempotency_key: str | None = None,
    ) -> _models.WorkflowTest:
        """Start a test (``POST /v1/workflows/named/tests``): of a workflow
        of the graph (``name``), or of a workflow to create (``install``: the
        body of a create), on ``iris`` (at most 20) or a ``sample`` of the
        watched class (default 6). With ``name``, ``revision`` runs the test
        on a kept revision of the workflow's settings instead of the one in
        use, and activates nothing; the test's ``revision`` names the one it
        ran on. ``models`` runs the test on other models, per use
        (``{"extract": {"provider": "anthropic", "model": "claude-haiku-5-5",
        "effort": "low"}}``), one of each use's ``options`` in
        ``client.models.choices.list()``; the test's ``models`` names the
        ones it ran. The client sends an idempotency key unless you pass one, so
        a retry answers the same test. Raises :class:`LbbError`
        ``workflow_budget_exceeded`` (429) when the test may cost more than
        the environment's budget has left, ``conflict`` (409) while a test of
        the workflow is open, ``workflow_revision_not_found`` (404) for a
        revision the workflow does not keep."""
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if install is not None:
            body["install"] = dict(install)
        if revision is not None:
            body["revision"] = revision
        if models is not None:
            body["models"] = {use: _trial_candidate(model) for use, model in models.items()}
        if iris is not None:
            body["iris"] = [str(iri) for iri in iris]
        if sample is not None:
            body["sample"] = sample
        return self._client._model_request(
            _models.WorkflowTest,
            "POST",
            "/v1/workflows/named/tests",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("workflow-tests.create"),
        )

    def get(self, test_id: str) -> models.WorkflowTest:
        """One test with its inputs' texts and its results
        (``GET /v1/workflows/named/tests/get``)."""
        return self._client._model_request(
            models.WorkflowTest,
            "GET",
            "/v1/workflows/named/tests/get",
            params={"id": test_id},
        )

    def list(
        self,
        *,
        name: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.WorkflowTestList:
        """One page of the graph's tests, newest first, without texts and
        results (``GET /v1/workflows/named/tests``): every test, or the
        tests of the workflow ``name``. Pass ``next_cursor`` as ``cursor``
        for the next page; ``limit`` is 1 to 50 (default 10). :meth:`all`
        reads every page."""
        return self._client._model_request(
            models.WorkflowTestList,
            "GET",
            "/v1/workflows/named/tests",
            params={"name": name, "limit": limit, "cursor": cursor},
        )

    def answer(
        self,
        test_id: str,
        iri: str,
        property: str,
        answer: Mapping[str, Any] | None,
        *,
        idempotency_key: str | None = None,
    ) -> models.WorkflowTest:
        """A person's answer to one value of a read input
        (``POST /v1/workflows/named/tests/answer``): ``accept``,
        ``reject``, ``correct`` with the right ``value``, or ``cant_tell``;
        ``None`` removes the answer. Writes nothing to the graph."""
        return self._client._model_request(
            models.WorkflowTest,
            "POST",
            "/v1/workflows/named/tests/answer",
            body={
                "id": test_id,
                "iri": iri,
                "property": property,
                "answer": None if answer is None else dict(answer),
            },
            idempotency_key=idempotency_key
            or self._client.idempotency_key("workflow-tests.answer"),
        )

    def cancel(self, test_id: str) -> models.WorkflowTest:
        """Stop a queued or running test
        (``POST /v1/workflows/named/tests/cancel``). What it read stays;
        a test that ended stays as it is, so a retry is safe."""
        return self._client._model_request(
            models.WorkflowTest,
            "POST",
            "/v1/workflows/named/tests/cancel",
            params={"id": test_id},
            options={"retry": True},
        )


# How long ``workflows.tests.wait`` reads a test before it raises
# :class:`TimeoutError`, in seconds (the TypeScript SDK's 10 minutes).
_WORKFLOW_TEST_WAIT_TIMEOUT = 600.0


@dataclass(frozen=True)
class _EarlierList:
    """The names a workflow list had before the list envelope (a server
    older than ``Lbb-Version`` 2026-10-21): the field of the items, the field
    of the next page's cursor, and the query parameter that took the
    cursor."""

    items: str
    next: str | None = None
    param: str | None = None


_EARLIER_WORKFLOWS = _EarlierList("workflows")
_EARLIER_RUNS = _EarlierList("runs", "next_before", "before")
_EARLIER_QUEUE = _EarlierList("items", "next_after", "after")
_EARLIER_DOCUMENTS = _EarlierList("documents", "next_after", "after")


def _is_earlier_list(payload: Any, earlier: _EarlierList) -> bool:
    return (
        isinstance(payload, Mapping)
        and not isinstance(payload.get("data"), list)
        and isinstance(payload.get(earlier.items), list)
    )


def _earlier_params(
    params: Mapping[str, Any], earlier: _EarlierList
) -> dict[str, Any] | None:
    """The query to send again to a server before the list envelope, which
    ignored ``cursor``: the cursor under its earlier name. ``None`` when the
    request had no cursor."""
    if earlier.param is None or params.get("cursor") is None:
        return None
    again = {key: value for key, value in params.items() if key != "cursor"}
    again[earlier.param] = params["cursor"]
    return again


def _list_envelope(payload: Mapping[str, Any], earlier: _EarlierList) -> dict[str, Any]:
    """A workflow list in its earlier shape, in the list envelope."""
    rest = {key: value for key, value in payload.items() if key != earlier.items}
    after = rest.pop(earlier.next, None) if earlier.next is not None else None
    cursor = None if after is None or isinstance(after, bool) else str(after)
    envelope: dict[str, Any] = {
        "object": "list",
        "data": payload[earlier.items],
        "has_more": cursor is not None,
    }
    if cursor is not None:
        envelope["next_cursor"] = cursor
    return {**envelope, **rest}


class _NamedWorkflowsNamespace:
    """The workflows of the graph by name (``/v1/workflows/named``).

    A workflow has a target workflow type, shards, settings and one trigger:
    a watch on a class, or a content trigger on the uploads of some media
    types. The workflows LBB runs (documents, values, review) list here too,
    with their ``lbb.*`` target. ``list``, ``runs``, ``queue`` and
    ``documents`` answer in the list envelope (``data``, ``has_more``,
    ``next_cursor``): pass ``next_cursor`` as ``cursor`` for the next page,
    or iterate every item with ``all``, ``all_runs`` and ``all_documents``::

        for workflow in client.workflows.named.all():
            print(workflow.name, workflow.status.state)
        page = client.workflows.named.runs("notes", outcome="failed")

    A server older than the envelope answers the earlier shapes; the client
    converts them, so each method returns the same models.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def _list(
        self,
        model_cls: type[ModelT],
        path: str,
        params: Mapping[str, Any],
        earlier: _EarlierList,
    ) -> Any:
        raise NotImplementedError

    def list(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        observed_writes: bool = False,
    ) -> models.NamedWorkflowList:
        """One page of the graph's workflows by name, with their status
        (``GET /v1/workflows/named``): at most ``limit`` (1 to 200, default
        100) after ``cursor``, the ``next_cursor`` of the page before.
        ``observed_writes`` adds the classes the commits of your worker's
        workflows added instances of; ``None`` on a workflow: unknown."""
        return self._list(
            models.NamedWorkflowList,
            "/v1/workflows/named",
            {"limit": limit, "cursor": cursor, "observed_writes": observed_writes or None},
            _EARLIER_WORKFLOWS,
        )

    def get(self, name: str) -> models.NamedWorkflow:
        """One workflow: its target, shards, routing, window, trigger,
        status and each shard's engine state (``GET /v1/workflows/named``
        with ``name``). A name the graph does not have raises
        :class:`LbbError` ``named_workflow_not_found`` (404)."""
        return self._client._model_request(
            models.NamedWorkflow,
            "GET",
            "/v1/workflows/named",
            params={"name": name},
        )

    def put(
        self, body: models.NamedWorkflowRequest | Mapping[str, Any]
    ) -> models.NamedWorkflow:
        """Create or change a workflow of your worker
        (``PUT /v1/workflows/named``): ``name``, ``workflow`` (the
        ``workflow_type`` and ``version`` of your worker), one trigger in
        ``triggers`` (a ``watch``, or a ``content`` trigger with its
        ``media_types``), and optionally ``shards`` (1 to 16), ``route_by``,
        ``window`` (1 to 128, default 4), ``batch`` and ``owns``. A change of
        ``shards`` or ``route_by`` needs every shard's inbox empty
        (``409 workflow_shards_busy``). The same request again changes
        nothing, so a failed call is retried."""
        return self._client._model_request(
            models.NamedWorkflow,
            "PUT",
            "/v1/workflows/named",
            body=body if isinstance(body, BaseModel) else dict(body),
            options={"retry": True},
        )

    def delete(
        self,
        name: str,
        *,
        confirm: str,
        open_review_items: str | models.WorkflowOpenReviewItems | None = None,
    ) -> models.NamedWorkflowDeleteResponse:
        """Delete a workflow's triggers (``DELETE /v1/workflows/named``);
        ``confirm`` repeats the name. What it wrote stays, and so do the
        engine identities of your worker's type.

        ``open_review_items`` says what happens to the workflow's open live
        review items, and is required when it has any: without it the delete
        raises ``409 workflow_has_open_review_items`` (``details`` has
        ``open`` or ``open_at_least``) and deletes nothing. ``withdraw``: a
        background job withdraws them, and the answer names its ``job_id``.
        ``keep``: they stay open, and an accept commits as the one workflow
        that owns the property then (a review item's ``accept_blocked`` says
        when there is none, or two)."""
        return self._client._model_request(
            models.NamedWorkflowDeleteResponse,
            "DELETE",
            "/v1/workflows/named",
            params=_delete_params({"name": name, "confirm": confirm}, open_review_items),
        )

    def run(self, name: str) -> models.NamedWorkflowRunResponse:
        """Run now (``POST /v1/workflows/named/run``): the watch reads every
        instance of its class again and sends them with origin ``manual``; a
        content trigger reads its content log again from the start. Answers
        at once with ``queued``."""
        return self._client._model_request(
            models.NamedWorkflowRunResponse,
            "POST",
            "/v1/workflows/named/run",
            params={"name": name},
        )

    def requeue(
        self, name: str, request: models.WorkflowRequeueRequest | Mapping[str, Any]
    ) -> models.WorkflowRequeueResponse:
        """Send instances a turn of a shard could not do again later
        (``POST /v1/workflows/named/requeue``): they go back into the
        watch's queue on the asking shard, with origin ``requeue`` and a
        backoff of 1, 4, then 16 minutes. The server takes the attempt from
        the asking turn's message; past 3 the instances are exhausted and
        not sent again. The same request again changes nothing more, so a
        failed call is retried."""
        return self._client._model_request(
            models.WorkflowRequeueResponse,
            "POST",
            "/v1/workflows/named/requeue",
            params={"name": name},
            body=request if isinstance(request, BaseModel) else dict(request),
            options={"retry": True},
        )

    def pause(self, name: str, paused: bool = True) -> models.NamedWorkflow:
        """Pause (``paused=True``, the default) or resume a workflow
        (``POST /v1/workflows/named/pause``): its trigger, and every shard
        of your worker's type. A resume catches up. The same call again
        changes nothing, so a failed call is retried."""
        return self._client._model_request(
            models.NamedWorkflow,
            "POST",
            "/v1/workflows/named/pause",
            params={"name": name},
            body={"paused": paused},
            options={"retry": True},
        )

    def send_events(
        self, name: str, events: Sequence[models.WorkflowEvent | Mapping[str, Any]]
    ) -> models.WorkflowEventsReceipt:
        """Send 1 to 500 events to a workflow with a stream trigger
        (``POST /v1/workflows/named/events``).

        Each event's ``id`` is its idempotency key: the stream drops an id it
        received in the last 24 hours (at most 100,000 ids), so a failed call
        is retried with the same events. A ``429``
        (``workflow_stream_rate_limited`` past the workflow's rate,
        ``workflow_stream_full`` past its backlog) is retried after its
        ``Retry-After``.
        """
        return self._client._model_request(
            models.WorkflowEventsReceipt,
            "POST",
            "/v1/workflows/named/events",
            params={"name": name},
            body={"events": [_coerce_body(event) for event in events]},
            options={"retry": True},
        )

    def queue(
        self,
        name: str,
        *,
        trigger: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> models.NamedWorkflowQueue:
        """What the workflow's trigger has not sent yet
        (``GET /v1/workflows/named/queue``): each waiting instance with its
        reason, shard and origin, the pass in progress, and per shard its
        message in flight and its first unfinished turns. The items are a
        page in the list envelope (``limit`` 1 to 100, default 50); the
        queue moves as it drains, so a page is a view at one time.
        ``trigger`` names the trigger (the workflow's own when absent)."""
        return self._list(
            models.NamedWorkflowQueue,
            "/v1/workflows/named/queue",
            {"name": name, "trigger": trigger, "cursor": cursor, "limit": limit},
            _EARLIER_QUEUE,
        )

    def runs(
        self,
        name: str,
        *,
        cursor: str | None = None,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> models.WorkflowRunList:
        """One page of the workflow's runs, newest first
        (``GET /v1/workflows/named/runs``).

        A run is a turn of one of its shards (each attempt: one that failed
        and runs again is ``retried``), or a step of LBB's own document,
        values and review workflows: its origin, outcome, the queue before
        and after, what it finished, a sample, its steps and phases, and the
        usage of its model calls. Runs are kept 30 days. ``limit`` is 1 to
        200 (default 50); ``outcome`` keeps the runs that ended so
        (``done``, ``more``, ``failed``, ``retried``, ``budget``,
        ``cancelled``, ``paused``)."""
        return self._list(
            models.WorkflowRunList,
            "/v1/workflows/named/runs",
            {
                "name": name,
                "cursor": cursor,
                "limit": limit,
                "outcome": _enum_value(outcome),
            },
            _EARLIER_RUNS,
        )

    def get_run(self, name: str, run: str) -> models.WorkflowRunDetail:
        """One run with its model calls in time order, at most 1,000
        (``GET /v1/workflows/named/runs/get``). A node writes its calls every
        10 s, so the calls of a run that just ended can come a little later.
        A run the workflow does not have raises :class:`LbbError`
        ``workflow_run_not_found`` (404)."""
        return self._client._model_request(
            models.WorkflowRunDetail,
            "GET",
            "/v1/workflows/named/runs/get",
            params={"name": name, "run": run},
        )

    def revisions(
        self, name: str, *, cursor: str | None = None, limit: int | None = None
    ) -> models.WorkflowRevisionList:
        """One page of the history of the workflow's settings, newest
        activation first (``GET /v1/workflows/named/revisions``).

        Each item is a revision (the settings a person set, hashed into its
        ``wrev_`` id, and the ``request`` that makes it) with the facts of
        one activation: ``activation``, ``action`` (``create``, ``change``,
        ``activate`` or ``existing``), ``activated_at``, ``activated_by``,
        ``previous_revision`` and ``bound`` (this activation is the one in
        use). A revision activated twice is listed twice. The history keeps
        the newest 100 activations; ``limit`` is 1 to 100 (default 20)."""
        return self._client._model_request(
            models.WorkflowRevisionList,
            "GET",
            "/v1/workflows/named/revisions",
            params={"name": name, "cursor": cursor, "limit": limit},
        )

    def get_revision(self, name: str, id: str) -> models.WorkflowRevision:
        """One revision of the workflow's settings, with the facts of its
        newest kept activation (``GET /v1/workflows/named/revisions/get``).
        Compare two revisions by their ``settings``. A revision the workflow
        does not keep raises :class:`LbbError` ``workflow_revision_not_found``
        (404); a run summary keeps its ``revision`` after that."""
        return self._client._model_request(
            models.WorkflowRevision,
            "GET",
            "/v1/workflows/named/revisions/get",
            params={"name": name, "id": id},
        )

    def activate_revision(
        self,
        name: str,
        id: str,
        *,
        expected_revision: str | None = None,
        experiment: str | None = None,
    ) -> models.NamedWorkflow:
        """Make a kept revision the workflow's settings
        (``POST /v1/workflows/named/revisions/activate``).

        Its request goes through the change path again, with every check a
        change makes, and must produce the revision: :class:`LbbError`
        ``workflow_revision_stale`` (409) when the graph now reads the
        settings differently. With ``expected_revision``, another active
        revision raises ``workflow_revision_conflict`` (409). Activating the
        active revision changes nothing, so a failed call is retried. Work
        that waits or runs keeps the revision it started with. Returns the
        workflow, whose ``active_revision`` names the revision.

        With ``experiment`` (an ``exp_…`` id), the activation applies that
        experiment's B, whose change is ``id``. The workflow must still run
        the experiment's A: else :class:`LbbError` ``experiment_outdated``
        (409). When B's revision is active already, nothing changes."""
        body: dict[str, Any] = {"name": name, "id": id}
        if expected_revision is not None:
            body["expected_revision"] = expected_revision
        if experiment is not None:
            body["experiment"] = experiment
        return self._client._model_request(
            models.NamedWorkflow,
            "POST",
            "/v1/workflows/named/revisions/activate",
            body=body,
            options={"retry": True},
        )

    def run_stats(self, name: str, *, hours: int | None = None) -> models.WorkflowRunStats:
        """The workflow's runs by hour, oldest first, up to the current hour
        (``GET /v1/workflows/named/runs/stats``): runs, what they finished,
        calls, errors, tokens, cost, failed runs, the largest and the last
        queue, and the time the runs took. ``hours`` is 1 to 168 (default
        24)."""
        return self._client._model_request(
            models.WorkflowRunStats,
            "GET",
            "/v1/workflows/named/runs/stats",
            params={"name": name, "hours": hours},
        )

    def run_results(
        self,
        name: str,
        *,
        run: str | None = None,
        outcome: str | Sequence[str] | None = None,
        iri: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> models.WorkflowRunResultList:
        """What the workflow's runs did with each input, newest run first and
        each run's inputs in order (``GET /v1/workflows/named/runs/results``).

        Each result names the input and its outcome (``written``, ``review``,
        ``no_value``, ``failed``, ``duplicate``) with its values as a test
        gives them: the value, quote, support, conversion, and the review
        item it went to. A run records them when it ends and keeps its first
        200 inputs whole; with ``run``, ``run_counts`` counts all of them.
        Kept 30 days. ``outcome`` is one outcome or a list of them; ``iri``
        keeps one input's results; ``limit`` is 1 to 200 (default 50). A
        ``run`` the workflow does not have raises :class:`LbbError`
        ``workflow_run_not_found`` (404)."""
        if outcome is not None and not isinstance(outcome, str):
            outcome = ",".join(_enum_value(item) or "" for item in outcome)
        return self._client._model_request(
            models.WorkflowRunResultList,
            "GET",
            "/v1/workflows/named/runs/results",
            params={
                "name": name,
                "run": run,
                "outcome": outcome,
                "iri": iri,
                "cursor": cursor,
                "limit": limit,
            },
        )

    def documents(
        self,
        name: str,
        *,
        q: str | None = None,
        sort: str | models.TriggeredDocumentSort | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> models.TriggeredDocumentPage:
        """One page of the documents of a ``documents.link`` or
        ``documents.map`` workflow (``GET /v1/workflows/named/documents``),
        rows as in its ``details.documents`` (which lists only the 20 with
        the most review items), and ``total``, the documents that match
        ``q``.

        ``q`` keeps the documents whose name holds the text (any case);
        ``sort`` is ``review`` (the most review items first; the default),
        ``name`` or ``recent``; ``limit`` is 1 to 200 (default 50). Another
        workflow raises :class:`LbbError` ``workflow_param_invalid`` (400)."""
        return self._list(
            models.TriggeredDocumentPage,
            "/v1/workflows/named/documents",
            {
                "name": name,
                "q": q,
                "sort": _enum_value(sort),
                "cursor": cursor,
                "limit": limit,
            },
            _EARLIER_DOCUMENTS,
        )


def _workflow_test_open(test: Any) -> bool:
    status = getattr(test, "status", None)
    value = getattr(status, "value", status)
    return value in ("queued", "running")


def _workflow_test_timeout(test_id: str, test: Any) -> TimeoutError:
    """The error ``wait`` raises when the test is still open at its timeout."""
    return TimeoutError(
        f"workflow test {test_id} is still {_enum_value(getattr(test, 'status', None))}"
    )


class _ModelSwitchesNamespace:
    """Switches: a use of a model on the graph runs a trial's candidate from
    the next call on. Only a trial that meets the bar and compared its
    candidate with the model the use runs now switches; :meth:`revert` goes
    back to the catalog's model. Question answers (``ask``) switch to a
    Claude model with its effort, query routing (``route``) to a Jev model."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def list(self) -> models.ModelSwitchListResponse:
        """The graph's switched uses (``GET /v1/models/switches``): the model,
        the one before, the trial and its report at the switch, who switched
        and when."""
        return self._client._model_request(
            models.ModelSwitchListResponse, "GET", "/v1/models/switches"
        )

    def create(self, *, trial: str) -> models.ModelSwitch:
        """Switch the trial's use to its candidate (``POST /v1/models/switches``).
        The same switch again returns the existing one.

        Raises :class:`LbbError` (409) ``trial_not_qualified`` when the trial
        does not meet the bar, ``trial_outdated`` when it compared the
        candidate with another model than the one the use runs now (start a
        new trial), ``switch_unsupported`` when the use cannot run on the
        candidate's provider, ``trial_candidate_unavailable`` without the
        provider's key.
        """
        return self._client._model_request(
            models.ModelSwitch, "POST", "/v1/models/switches", body={"trial": trial}
        )

    def revert(self, job: str | models.ModelJob) -> models.ModelSwitchListResponse:
        """Put the use back on the catalog's model
        (``POST /v1/models/switches/revert``). Returns the switches left."""
        return self._client._model_request(
            models.ModelSwitchListResponse,
            "POST",
            "/v1/models/switches/revert",
            params={"job": _enum_value(job)},
        )


class _ModelChoicesNamespace:
    """Model choices: which model each use of a workflow runs, for the
    environment or for one workflow of the graph. ``extract`` is the
    reasoning model of an AI step (``values.extract``'s values, the
    ``reason`` activity), ``decide`` its decision model (the support of a
    value, the ``decide`` activity); ``embed`` is listed with its model and
    takes no choice. A call runs a test's model, else its workflow's choice,
    else the environment's, else the use's default, and names the choice in
    the call log (``choice``).

    Example::

        [extract] = client.models.choices.list(use="extract").data
        client.models.choices.put(
            use="extract",
            model={"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "low"},
            workflow="products",
        )
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def list(
        self,
        *,
        workflow: str | None = None,
        use: str | models.ModelUse | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.ModelChoiceList:
        """One page of rows (``GET /v1/models/choices``). Without
        ``workflow``: the environment's row of each use, then each workflow's
        own choice on the graph. With ``workflow``: the row in force for each
        of its uses (its own, else the environment's, else the default,
        ``source: default``). Each row lists the models its use can run
        (``options``, with efforts, list prices and ``available``). Raises
        :class:`LbbError` (404) ``named_workflow_not_found`` for a workflow
        the graph does not have."""
        return self._client._model_request(
            models.ModelChoiceList,
            "GET",
            "/v1/models/choices",
            params={
                "workflow": workflow,
                "use": _enum_value(use),
                "limit": limit,
                "cursor": cursor,
            },
        )

    def put(
        self,
        *,
        use: str | models.ModelUse,
        model: TrialCandidate,
        workflow: str | None = None,
        experiment: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.ModelChoice:
        """Choose the model of a use (``PUT /v1/models/choices``), for the
        environment or for one ``workflow``: the next calls run it (a step of
        LBB's workflows from its next step; other nodes within 30 s). The
        model is one of the row's ``options``, with an effort it takes. The
        client sends an idempotency key unless you pass one, so a retry
        answers the saved row; the same key with another body raises
        ``idempotency_conflict`` (409).

        Raises :class:`LbbError`: 400 ``model_choice_unsupported`` for
        ``embed`` or a model the use cannot run, 409
        ``model_choice_unavailable`` when the server holds no key for the
        provider or cannot price the model, 404 ``named_workflow_not_found``.

        With ``experiment`` (an ``exp_…`` id) and ``workflow``, the choice
        applies that experiment's B: ``use`` and ``model`` are B's change.
        The workflow must still run the experiment's A, else 409
        ``experiment_outdated``; when it runs B already, nothing changes. The
        row then names the experiment.
        """
        body: dict[str, Any] = {"use": _enum_value(use), "model": _trial_candidate(model)}
        if workflow is not None:
            body["workflow"] = workflow
        if experiment is not None:
            body["experiment"] = experiment
        return self._client._model_request(
            models.ModelChoice,
            "PUT",
            "/v1/models/choices",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("models.choices.put"),
        )

    def delete(
        self,
        *,
        use: str | models.ModelUse,
        workflow: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.ModelChoiceDeleted:
        """Remove a choice (``DELETE /v1/models/choices``): the use runs the
        next level (a workflow's use the environment's choice, the
        environment's use its default). Returns ``{id, object, deleted}``,
        also for a choice that was not there. The client sends an
        idempotency key unless you pass one."""
        return self._client._model_request(
            models.ModelChoiceDeleted,
            "DELETE",
            "/v1/models/choices",
            params={"use": _enum_value(use), "workflow": workflow},
            idempotency_key=idempotency_key
            or self._client.idempotency_key("models.choices.delete"),
        )


class _ModelSharesNamespace:
    """Shared trained models: who can use a model trained in one graph. A
    model is used by its own graph (``graph`` scope) until you share it with
    the environment (``environment`` scope): then every graph of the
    environment can use it, as the environment's model for a use
    (``models.choices.put`` without ``workflow``), in any workflow, and in
    model trials and switches. It runs on the environment's own GPU serving
    pod: no weights are copied, and the calls are logged in the graph that
    makes them.

    Example::

        rows = client.models.shares.list().data
        client.models.shares.set(model=rows[0].model, scope="environment")
        shared = client.models.shared()
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def list(self, *, graph: str | None = None) -> models.ModelShareListResponse:
        """The finished trained models of the graph (``GET
        /v1/models/shares``; at most 50, newest first) and how widely each is
        shared (``scope``), whether it can be shared (``shareable``) and, if
        not, why (``not_shareable_because``: ``full_weights``,
        ``base_not_servable``, ``not_finished``, ``no_config``).
        ``scopes_available`` lists the scopes :meth:`set` takes. ``graph``
        names another graph than the client's."""
        return self._client._model_request(
            models.ModelShareListResponse,
            "GET",
            "/v1/models/shares",
            params={"graph": graph},
        )

    def set(
        self,
        *,
        model: str,
        scope: str | models.ModelShareScope,
        graph: str | None = None,
    ) -> models.ModelShare:
        """Set how widely a trained model of the graph is shared (``PUT
        /v1/models/shares``). The same scope again changes nothing and
        returns the row. Narrowing is live at once on the node that took the
        request and within five seconds on every other: a call that used the
        model in another graph runs the next model.

        Raises :class:`LbbError`: 400 ``model_share_invalid`` (an unknown
        field, scope or model id), 400 ``model_share_unsupported`` (not a
        finished LoRA model of this graph with a readable config and a
        servable base), 409 ``model_share_scope_unavailable`` (``workspace``
        is not offered yet), 409 ``model_share_limit_reached`` (64 shared
        models), 409 ``model_share_record_unsupported``, 409
        ``model_share_contended`` (send it again).
        """
        return self._client._model_request(
            models.ModelShare,
            "PUT",
            "/v1/models/shares",
            params={"graph": graph},
            body={"model": model, "scope": _enum_value(scope)},
        )


class _InstructionsNamespace:
    """Instructions: your notes and worked examples for a use of a model
    (``ask``: the answer loop of ``query.ask``), kept as content-addressed
    versions. A version is a draft until you publish it; a binding names
    the published version that applies to the environment or to one graph.
    A call of ``ask`` reads, in order: the request's ``instructions`` (a
    draft too), the graph's binding, the graph's rewrite profile, the
    environment's binding.

    Example::

        made = client.instructions.create(
            name="topics", text="Topic questions: search the topic class by meaning."
        )
        # Try the draft on one question before you publish it.
        client.query.ask(
            "Which groups work on lattice-assisted fusion?",
            instructions={"id": made.id, "version": made.version},
        )
        client.instructions.publish(id=made.id, version=made.version)
        client.instructions.bind(id=made.id, version=made.version, expected_version="")
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def list(self, *, use: str | models.InstructionsUse | None = None) -> models.InstructionsList:
        """The environment's instructions, newest first, and the bindings of
        the environment and the graph (``GET /v1/instructions``)."""
        return self._client._model_request(
            models.InstructionsList,
            "GET",
            "/v1/instructions",
            params={"use": _enum_value(use)},
        )

    def get(self, id: str, *, version: str | None = None) -> models.Instructions:
        """One object with one version's content (``GET
        /v1/instructions/get``): the version named, else the newest
        published, else the newest."""
        return self._client._model_request(
            models.Instructions,
            "GET",
            "/v1/instructions/get",
            params={"id": id, "version": version},
        )

    def create(
        self,
        *,
        name: str,
        text: str = "",
        examples: Sequence[Mapping[str, Any]] | None = None,
        use: str | models.InstructionsUse = "ask",
        from_profile: bool = False,
        why: str | None = None,
        publish: bool = False,
        idempotency_key: str | None = None,
    ) -> models.Instructions:
        """Make instructions and their first version (``POST
        /v1/instructions``), a draft unless ``publish``. ``from_profile``
        copies the graph's rewrite profile. The client sends an idempotency
        key unless you pass one."""
        body: dict[str, Any] = {"use": _enum_value(use), "name": name}
        if text:
            body["text"] = text
        if examples:
            body["examples"] = [dict(example) for example in examples]
        if from_profile:
            body["from_profile"] = True
        if why is not None:
            body["why"] = why
        if publish:
            body["publish"] = True
        return self._client._model_request(
            models.Instructions,
            "POST",
            "/v1/instructions",
            body=body,
            idempotency_key=idempotency_key
            or self._client.idempotency_key("instructions.create"),
        )

    def add_version(
        self,
        *,
        id: str,
        text: str = "",
        examples: Sequence[Mapping[str, Any]] | None = None,
        from_version: str | None = None,
        why: str | None = None,
        publish: bool = False,
    ) -> models.Instructions:
        """Add a version (``POST /v1/instructions/versions``), a draft unless
        ``publish``. The same content answers the version the object has."""
        body: dict[str, Any] = {"id": id, "text": text}
        if examples:
            body["examples"] = [dict(example) for example in examples]
        if from_version is not None:
            body["from_version"] = from_version
        if why is not None:
            body["why"] = why
        if publish:
            body["publish"] = True
        return self._client._model_request(
            models.Instructions, "POST", "/v1/instructions/versions", body=body
        )

    def publish(self, *, id: str, version: str) -> models.Instructions:
        """Publish a version, so a binding may name it (``POST
        /v1/instructions/publish``)."""
        return self._client._model_request(
            models.Instructions,
            "POST",
            "/v1/instructions/publish",
            body={"id": id, "version": version},
        )

    def bind(
        self,
        *,
        id: str,
        version: str,
        use: str | models.InstructionsUse = "ask",
        scope: str | models.InstructionsScope = "environment",
        expected_version: str | None = None,
    ) -> models.InstructionsBinding:
        """Bind a published version for a use in the ``environment`` or the
        ``graph`` (``PUT /v1/instructions/bindings``). ``expected_version``
        (the version bound now, ``""`` for none) makes the write
        conditional: another binding raises ``conflict`` (409)."""
        body: dict[str, Any] = {
            "use": _enum_value(use),
            "scope": _enum_value(scope),
            "id": id,
            "version": version,
        }
        if expected_version is not None:
            body["expected_version"] = expected_version
        return self._client._model_request(
            models.InstructionsBinding, "PUT", "/v1/instructions/bindings", body=body
        )

    def unbind(
        self,
        *,
        use: str | models.InstructionsUse = "ask",
        scope: str | models.InstructionsScope = "environment",
        expected_version: str | None = None,
    ) -> models.InstructionsUnbound:
        """Remove a binding (``DELETE /v1/instructions/bindings``): the use
        reads the next level."""
        return self._client._model_request(
            models.InstructionsUnbound,
            "DELETE",
            "/v1/instructions/bindings",
            params={
                "use": _enum_value(use),
                "scope": _enum_value(scope),
                "expected_version": expected_version,
            },
        )

    def resolve(self, use: str | models.InstructionsUse = "ask") -> models.InstructionsResolved:
        """What a call of the use on the graph reads now, and from where
        (``GET /v1/instructions/resolve``)."""
        return self._client._model_request(
            models.InstructionsResolved,
            "GET",
            "/v1/instructions/resolve",
            params={"use": _enum_value(use)},
        )


class _SearchTuningNamespace:
    """Search tuning: a session runs the graph's own searches with other
    search settings, grades the hits with the platform's judge, and proposes
    the settings that rank best. A person applies the proposal; a session
    never changes a setting by itself.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def start(
        self,
        *,
        queries: int | None = None,
        rounds: int | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        """Start a session (``POST /v1/search/tuning``).

        ``queries`` is 6 to 40 (default 40) and ``rounds`` 1 to 3 (default 3);
        an argument left at ``None`` stays off the wire. Returns the session,
        ``queued``: read it with :meth:`get` until its ``status`` is ``done``
        or ``failed``. One session per graph runs at a time
        (``409 tuning_running``). A session spends the platform's judge
        budget, so a failed call is not retried unless
        ``options={"retry": True}``.
        """
        body: dict[str, Any] = {}
        if queries is not None:
            body["queries"] = queries
        if rounds is not None:
            body["rounds"] = rounds
        return self._client._request(
            "POST",
            "/v1/search/tuning",
            body=body,
            options={"retry": False, **(options or {})},
        )

    def list(self, *, limit: int | None = None) -> Any:
        """The graph's sessions, newest first (``limit`` 1 to 50, default 10)."""
        return self._client._request("GET", "/v1/search/tuning", params={"limit": limit})

    def get(self, session_id: str) -> Any:
        """One session: its step, the baseline, the variants with their
        scores, the rounds with the judge's notes, and the proposal."""
        return self._client._request(
            "GET", "/v1/search/tuning/get", params={"id": session_id}
        )

    def apply(self, session_id: str) -> Any:
        """Set the graph's search settings to the session's proposal
        (``POST /v1/search/tuning/apply``): exactly the settings the session
        tested. A setting the proposal leaves unset goes back to its default.
        Returns the session with ``applied_at_ms`` and ``applied_by``;
        ``409 tuning_no_proposal`` when it has none. A retry sets the same
        settings, so it is safe."""
        return self._client._request(
            "POST",
            "/v1/search/tuning/apply",
            params={"id": session_id},
            options={"retry": True},
        )


class _EmbeddingsNamespace:
    """Search: embeddings declared on classes of the graph.

    The platform keeps the vectors in step with the published graph; a
    search checks every hit against one graph snapshot.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client
        # Sessions that test search settings on the graph's own searches.
        self.search_tuning = _SearchTuningNamespace(client)

    def list(self) -> Any:
        """Every embedding of the graph with its status."""
        return self._client._request("GET", "/v1/embeddings")

    def get(self, name: str) -> Any:
        """One embedding: serving and building version, backfill, lag, recall."""
        return self._client._request("GET", "/v1/embeddings", params={"name": name})

    def declare(
        self,
        class_: str,
        *,
        name: str | None = None,
        from_: Sequence[str | Mapping[str, Any]] | None = None,
        exclude: Sequence[str] | None = None,
        title: str | None = None,
        model: str | None = None,
        dim: int | None = None,
    ) -> Any:
        """Declare or change the embedding of a class (``PUT /v1/embeddings``).

        ``from_`` (the wire field ``from``) are one-hop property paths
        (``"label"``, ``"description"``, ``"calls/label"``); without them the
        server picks the label, frequent text, and the names of linked
        entities. ``title`` is the field that names each hit
        (``"display_name"``); without it a new embedding takes the ontology's
        name property. On an existing embedding, only what you name changes:
        no ``from_`` keeps its fields, no ``title`` keeps its name, no
        ``model`` keeps its model. A new recipe builds as a new version while
        the old one serves.
        """
        body: dict[str, Any] = {"class": class_}
        if name is not None:
            body["name"] = name
        if from_ is not None:
            body["from"] = list(from_)
        if exclude is not None:
            body["exclude"] = list(exclude)
        if title is not None:
            body["title"] = title
        if model is not None:
            body["model"] = model
        if dim is not None:
            body["dim"] = dim
        return self._client._request("PUT", "/v1/embeddings", body=body)

    def preview(
        self,
        class_: str,
        *,
        name: str | None = None,
        from_: Sequence[str | Mapping[str, Any]] | None = None,
        exclude: Sequence[str] | None = None,
        title: str | None = None,
        model: str | None = None,
        dim: int | None = None,
        sample: int | None = None,
        iris: Sequence[str] | None = None,
    ) -> Any:
        """What a declaration would embed: the fields, every candidate fact
        of the class with its coverage and examples, and the exact text of
        sample entities. Stores nothing and calls no model."""
        body: dict[str, Any] = {"class": class_}
        if name is not None:
            body["name"] = name
        if from_ is not None:
            body["from"] = list(from_)
        if exclude is not None:
            body["exclude"] = list(exclude)
        if title is not None:
            body["title"] = title
        if model is not None:
            body["model"] = model
        if dim is not None:
            body["dim"] = dim
        if sample is not None:
            body["sample"] = sample
        if iris is not None:
            body["iris"] = list(iris)
        return self._client._request("POST", "/v1/embeddings/preview", body=body)

    def set_model(
        self,
        model: str,
        *,
        dim: int | None = None,
        provider: str | None = None,
        availability: str | None = None,
    ) -> Any:
        """Move every embedding of the graph to another model (``PUT /v1/embeddings/model``).

        A graph has one embedding model. Each embedding builds a new version
        with it; the graph switches at once when every embedding has it
        ready, so a search never mixes two models. ``provider="lbb"`` moves
        onto an open embedding model of the cell (``base:<slug>``) or a trained
        embedder (``mdl_…``); ``availability`` (``cpu_query``, ``warm`` or
        ``on_demand``) says how a search finds an LBB model while its GPU pod
        is cold. The answer carries ``estimate`` (GPU time, shown, never held).
        """
        body: dict[str, Any] = {"model": model}
        if dim is not None:
            body["dim"] = dim
        if provider is not None:
            body["provider"] = provider
        if availability is not None:
            body["availability"] = availability
        return self._client._request("PUT", "/v1/embeddings/model", body=body)

    def revert(self) -> Any:
        """Go back to the model the last move left (``POST /v1/embeddings/model/revert``).

        While the 14-day burn-in holds the previous vectors, the move back
        reuses them and embeds only the texts that changed.
        """
        return self._client._request("POST", "/v1/embeddings/model/revert")

    def finalize(self) -> Any:
        """End the burn-in of the last model move now (``POST /v1/embeddings/model/finalize``).

        The previous vectors are reclaimed; no revert is possible after it.
        """
        return self._client._request("POST", "/v1/embeddings/model/finalize")

    def check(
        self,
        *,
        queries: Sequence[str] | None = None,
        max_graded: int | None = None,
    ) -> Any:
        """The ``retrieve`` check of the model move now building (``POST /v1/embeddings/model/check``).

        The same queries (yours, or the graph's search goldens) are searched in
        the serving space and the shadow space at one snapshot, the pooled top
        hits graded, and both scored with a paired bootstrap interval. A move
        onto a trained embedder switches only after a passing check.
        """
        body: dict[str, Any] = {}
        if queries is not None:
            body["queries"] = list(queries)
        if max_graded is not None:
            body["max_graded"] = max_graded
        return self._client._request("POST", "/v1/embeddings/model/check", body=body)

    def refresh(self, name: str) -> Any:
        """Run one bounded step of the embed job now."""
        return self._client._request("POST", "/v1/embeddings/refresh", params={"name": name})

    def delete(self, name: str) -> Any:
        return self._client._request(
            "DELETE", "/v1/embeddings", params={"name": name, "confirm": name}
        )

    def search(
        self,
        text: str,
        *,
        embedding: str | None = None,
        filter_: Sequence[Mapping[str, Any]] | None = None,
        top_k: int | None = None,
        include: Sequence[str] | None = None,
        probe: int | None = None,
        request: str | None = None,
        explain: bool = False,
        rerank: bool | None = None,
        shown: Mapping[str, Any] | None = None,
        min_commit_seq: int | None = None,
    ) -> Any:
        """Search by meaning (``POST /v1/search``).

        The search covers every searchable class of the graph, or one
        ``embedding``. ``filter_`` is the list of conditions every hit must
        meet (the wire field ``filter``): ``{"class": iri}`` (or a list of
        IRIs; their subclasses too; one class condition per search) and
        ``{"via": "calls", "to": "payment-service", "direction": "out"}``
        (``to`` an IRI or a name, or a list). Every hit carries its ``class``
        and is checked against one graph snapshot; the response's ``filter``
        shows how each condition resolved. ``include=["text"]`` returns the
        embedded text of each hit; ``probe`` sets how many clusters are read;
        ``explain=True`` returns the plan without a model call. ``rerank=True``
        orders the best hits by the managed rerank model (each hit then
        carries its ``relevance``), ``rerank=False`` keeps the similarity
        order; without it the graph's search setting decides. With
        ``request``, ``shown`` is the app's cut, for the eval trace:
        ``{"min_score": 0.3, "min_relevance": 0.3, "limit": 10}`` (each
        optional); the trace marks each hit shown or not, and a golden of the
        search checks only the hits the app shows. It changes no hit.
        ``min_commit_seq`` (the ``commit_seq`` a write returned) waits a few
        seconds until every searched embedding covers that commit; past the
        wait the server answers the retryable 429
        ``read_your_writes_pending``.
        """
        body: dict[str, Any] = {"text": text}
        if embedding is not None:
            body["embedding"] = embedding
        if filter_:
            body["filter"] = [dict(condition) for condition in filter_]
        if top_k is not None:
            body["top_k"] = top_k
        if include is not None:
            body["include"] = list(include)
        if probe is not None:
            body["probe"] = probe
        if request is not None:
            body["request"] = request
        if explain:
            body["explain"] = True
        if rerank is not None:
            body["rerank"] = rerank
        if shown is not None:
            body["shown"] = dict(shown)
        if min_commit_seq is not None:
            body["min_commit_seq"] = min_commit_seq
        return self._client._request("POST", "/v1/search", body=body)

    def search_settings(self) -> Any:
        """The graph's search settings (``GET /v1/search/settings``): whether
        every search reranks its best hits, ``rerank_depth``, ``blend`` and
        ``probe_factor`` when they are set, and the rerank model the server
        has (``rerank_available``)."""
        return self._client._request("GET", "/v1/search/settings")

    def set_search_settings(
        self,
        *,
        rerank: bool | None = None,
        rerank_depth: int | _Reset | None = None,
        blend: float | _Reset | None = None,
        probe_factor: float | _Reset | None = None,
    ) -> Any:
        """Change the graph's search settings (``PUT /v1/search/settings``).

        ``rerank`` turns the rerank on or off for every search; a search's
        own ``rerank`` still decides for itself. ``rerank_depth`` (20 to 80)
        is the hits the rerank model reads; ``blend`` (0 to 1) mixes the
        rerank order and the similarity order; ``probe_factor`` (1 to 4)
        widens the vector search over big runs. A setting left at ``None``
        stays off the wire and keeps its value. Pass :data:`RESET` to set one
        back to its default (sent as JSON ``null``). Returns the settings
        after the change.
        """
        body: dict[str, Any] = {}
        if rerank is not None:
            body["rerank"] = rerank
        for name, value in (
            ("rerank_depth", rerank_depth),
            ("blend", blend),
            ("probe_factor", probe_factor),
        ):
            if value is RESET:
                body[name] = None
            elif value is not None:
                body[name] = value
        return self._client._request("PUT", "/v1/search/settings", body=body)


def _demo_current_response(client: Any, *, dataset: str, typed: bool = False) -> Any:
    # Await async preflight before even constructing/executing its POST. A
    # permissive older server must not run a legacy demo as an implicit fallback.
    capability = client._require_capability("rdf_demo_checks_v1")
    if inspect.isawaitable(capability):

        async def checked() -> Any:
            await capability
            return await _checked_demo_response(
                client._request(
                    "POST",
                    "/v1/demo/run",
                    params={"version": "demo/1", "dataset": dataset},
                ),
                version="demo/1",
                typed=typed,
                expected_dataset=dataset,
            )

        return checked()
    return _checked_demo_response(
        client._request(
            "POST", "/v1/demo/run", params={"version": "demo/1", "dataset": dataset}
        ),
        version="demo/1",
        typed=typed,
        expected_dataset=dataset,
    )


def _checked_demo_response(
    payload: Any,
    *,
    version: str,
    typed: bool = False,
    expected_dataset: str | None = None
) -> Any:
    if inspect.isawaitable(payload):

        async def checked() -> Any:
            return _checked_demo_response(
                await payload,
                version=version,
                typed=typed,
                expected_dataset=expected_dataset,
            )

        return checked()
    if version == "legacy":
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("dataset"), dict)
            or not isinstance(payload.get("passed"), bool)
            or not isinstance(payload.get("cases"), list)
            or payload.get("version") == "demo/1"
        ):
            raise LbbCapabilityError("legacy demo response")
        return payload
    if (
        not isinstance(payload, dict)
        or payload.get("object") != "demo_run"
        or payload.get("version") != "demo/1"
        or payload.get("dataset_id") != expected_dataset
    ):
        raise LbbCapabilityError("demo/1 exact RDF checks")
    # Generated named models enforce field/enum types; cross-field checks below
    # reject contradictory success, partial counts, and mixed snapshot pins.
    try:
        validated = _parse_model(models.DemoCurrentRunResponse, payload)
    except (ValueError, TypeError) as error:
        raise LbbCapabilityError("demo/1 exact RDF checks") from error
    required = {
        "object",
        "version",
        "graph",
        "dataset_id",
        "epoch",
        "served_at_seq",
        "outcome",
        "passed",
        "complete",
        "expected_case_count",
        "completed_case_count",
        "case_payloads",
        "cases",
        "issue",
        "class_embedding_checks",
        "limits",
    }
    if (
        not required.issubset(payload)
        or not isinstance(payload["passed"], bool)
        or not isinstance(payload["complete"], bool)
    ):
        raise LbbCapabilityError("demo/1 exact RDF checks")
    def count(value: object) -> bool:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        )
    def iri(value: object) -> bool:
        return (
            isinstance(value, str)
            and bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value))
            and not re.search(r'[<>"{}|^`\\\x00-\x20]', value)
        )

    def refuse() -> NoReturn:
        raise LbbCapabilityError("demo/1 exact RDF checks")

    bounds = {
        "max_cases": 3,
        "max_rows_per_case": 2,
        "max_query_bytes": 8192,
        "max_result_bytes": 8192,
        "max_ontology_bytes": 1048576,
        "deadline_millis": 5000,
    }
    if (
        payload.get("limits") != bounds
        or payload.get("class_embedding_checks") != "not_requested"
    ):
        refuse()
    epoch, seq, cases = (
        payload.get("epoch"),
        payload.get("served_at_seq"),
        payload.get("cases"),
    )
    if (
        (epoch is not None and not count(epoch))
        or (seq is not None and not count(seq))
        or (epoch is None and seq is not None)
        or not isinstance(cases, list)
        or len(cases) > 3
    ):
        refuse()
    if payload.get("expected_case_count") != (
        3 if payload.get("dataset_id") == "semantic_graph" else None
    ):
        refuse()
    if payload.get("case_payloads") == "withheld":
        if (
            payload.get("issue") is None
            or payload.get("completed_case_count") is not None
            or cases
            or epoch is not None
            or seq is not None
            or payload.get("complete") is not False
            or payload.get("passed") is not False
            or payload.get("outcome") != "unavailable"
            or payload.get("dataset_id") != "semantic_graph"
            and payload.get("issue") != "definition_unavailable"
        ):
            refuse()
        return validated if typed else payload
    if (
        payload.get("case_payloads") != "available"
        or payload.get("issue") is not None
        or payload.get("dataset_id") != "semantic_graph"
        or payload.get("completed_case_count") != 3
        or len(cases) != 3
        or not count(epoch)
        or not count(seq)
    ):
        refuse()
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            refuse()
        if not {
            "id",
            "label",
            "query_kind",
            "query",
            "variable",
            "expected",
            "actual_result",
            "outcome",
            "issue",
            "epoch",
            "served_at_seq",
        }.issubset(case):
            refuse()
        case_id = case.get("id")
        expected = case.get("expected")
        result = case.get("actual_result")
        if (
            case_id not in ("identity-store", "auth-outage", "sso-customer")
            or case_id in seen
            or case.get("query_kind") != "sparql_select"
            or not isinstance(case.get("query"), str)
            or not case["query"]
            or len(case["query"].encode()) > 8192
            or case.get("variable")
            != ("database" if case_id == "identity-store" else "customer")
            or not isinstance(expected, list)
            or len(expected) != 1
            or not isinstance(expected[0], dict)
            or set(expected[0]) != {"@id"}
            or not iri(expected[0].get("@id"))
            or not count(case.get("epoch"))
            or not count(case.get("served_at_seq"))
            or case.get("epoch") != epoch
            or case.get("served_at_seq") != seq
            or (
                case.get("issue") is not None
                if case.get("outcome") == "passed"
                else case.get("issue") is None
            )
            or not isinstance(result, dict)
            or result.get("format") != "application/sparql-results+json"
            or not isinstance(result.get("document"), str)
            or len(result["document"].encode()) > 8192
        ):
            refuse()
        if case.get("outcome") == "passed":
            try:
                document = json.loads(result["document"])
                rows = document["results"]["bindings"]
                if (
                    document["head"]["vars"] != [case["variable"]]
                    or not isinstance(rows, list)
                    or len(rows) > 2
                ):
                    refuse()
                actual = []
                for row in rows:
                    if not isinstance(row, dict) or set(row) != {case["variable"]}:
                        refuse()
                    term = row[case["variable"]]
                    if (
                        not isinstance(term, dict)
                        or set(term) != {"type", "value"}
                        or term.get("type") != "uri"
                        or not iri(term.get("value"))
                    ):
                        refuse()
                    actual.append(term["value"])
                if (
                    not actual
                    or len(set(actual)) != len(actual)
                    or set(actual) != {expected[0]["@id"]}
                ):
                    refuse()
            except (ValueError, KeyError, TypeError):
                refuse()
        seen.add(case_id)
    completed = len(cases) == 3 and all(
        case.get("outcome") != "unavailable" for case in cases
    )
    expected_outcome = (
        "unavailable"
        if payload.get("issue") is not None or not completed
        else (
            "failed"
            if any(case.get("outcome") == "failed" for case in cases)
            else "passed"
        )
    )
    if (
        payload.get("issue") is None
        and len(cases) < 3
        or payload.get("outcome") != expected_outcome
        or payload.get("complete") != (payload.get("issue") is None and completed)
        or payload.get("passed") != (expected_outcome == "passed")
    ):
        refuse()
    return validated if typed else payload


def _validate_current_status(payload: Any) -> models.CurrentStatusResponse:
    """Validate JSON types without coercion and retain mandatory null observations."""

    def require(condition: bool) -> None:
        if not condition:
            raise ValueError("inconsistent status/1 diagnostics")

    require(isinstance(payload, dict))
    # JSON-mode strict validation accepts the wire's enum strings but never
    # turns a bool/string/float into an integer or defaults a required field.
    validated = models.CurrentStatusResponse.model_validate_json(
        json.dumps(payload, allow_nan=False), strict=True
    )
    graph = payload["graph_status"]
    rdf = graph["rdf"]
    classes = graph["class_embeddings"]
    rows = classes["embeddings"]
    for owner, fields in [
        (graph, {"epoch"}),
        (rdf, {"issue", "snapshot", "publication_caught_up", "published_lag_commits"}),
        (classes, {"issue", "configured_count", "model_id", "next_model_id"}),
        *[(row, {"issue", "status"}) for row in rows],
    ]:
        require(fields.issubset(owner))
    require(payload["ok"] is True)
    require(payload["complete"] == graph["complete"])
    require(
        graph["complete"]
        == (rdf["availability"] == "available" and classes["complete"])
    )
    require(classes["attempted_count"] == len(rows))
    require(
        classes["inspected_count"]
        <= classes["attempted_count"]
        <= classes["max_embeddings"]
    )
    require(len({row["name"] for row in rows}) == len(rows))
    successes = 0
    for row in rows:
        status = row["status"]
        if row["availability"] == "available":
            require(row["issue"] is None and isinstance(status, dict))
            require(
                status["name"] == row["name"]
                and status["class"] == status["recipe"]["class"]
            )
            successes += 1
            recipe = status["recipe"]
            # Optional non-null fields retain their OpenAPI meaning: generated
            # optional Python annotations must not turn explicit null into a
            # default for fields omitted by older compatible manifests.
            if "metric" in recipe:
                require(recipe["metric"] in ("cosine", "dot", "l2"))
            if "title" in recipe:
                require(isinstance(recipe["title"], list))
            for name in ("serving", "building"):
                version = status.get(name)
                if version is None:
                    continue
                if "stored_bytes" in version:
                    require(
                        isinstance(version["stored_bytes"], int)
                        and not isinstance(version["stored_bytes"], bool)
                    )
                backfill = version.get("backfill")
                if backfill is not None and "rescan" in backfill:
                    require(isinstance(backfill["rescan"], bool))
        else:
            require(row["issue"] is not None and status is None)
    require(classes["inspected_count"] == successes)
    configured = classes["configured_count"]
    if configured is None:
        require(
            classes["availability"] == "unavailable" and classes["issue"] is not None
        )
        require(classes["complete"] is False and classes["attempted_count"] == 0)
    else:
        require(
            classes["availability"] == "available"
            and classes["attempted_count"] <= configured
        )
        require(classes["complete"] == (classes["inspected_count"] == configured))
        require((classes["issue"] is None) == classes["complete"])
    if rdf["availability"] == "available":
        snapshot = rdf["snapshot"]
        require(rdf["issue"] is None and isinstance(snapshot, dict))
        require(isinstance(rdf["publication_caught_up"], bool))
        require(
            isinstance(rdf["published_lag_commits"], int)
            and not isinstance(rdf["published_lag_commits"], bool)
        )
        if "stale" in snapshot:
            require(isinstance(snapshot["stale"], bool))
        served = snapshot.get("served_at_seq")
        committed = snapshot["commit_seq"]
        require(served is None or served <= committed)
        require(
            rdf["publication_caught_up"] == (served is not None and served == committed)
        )
        require(
            rdf["published_lag_commits"]
            == committed - (0 if served is None else served)
        )
    else:
        require(rdf["issue"] is not None and rdf["snapshot"] is None)
        require(
            rdf["publication_caught_up"] is None
            and rdf["published_lag_commits"] is None
        )
    if graph["epoch"] is None:
        require(rdf["availability"] == "unavailable" and configured is None)
    return validated


def _checked_status_response(
    payload: Any, *, version: str | None, typed: bool = False
) -> Any:
    if inspect.isawaitable(payload):

        async def checked() -> Any:
            return _checked_status_response(await payload, version=version, typed=typed)

        return checked()
    if version == "status/1":
        if (
            not isinstance(payload, dict)
            or payload.get("object") != "status"
            or payload.get("version") != "status/1"
        ):
            raise LbbCapabilityError("status/1 diagnostics")
        # Validate even the dictionary-returning helper: a server that ignored
        # version selection must never become a typed current status by accident.
        try:
            validated = _validate_current_status(payload)
        except (ValueError, TypeError, KeyError) as error:
            raise LbbCapabilityError("status/1 diagnostics") from error
        return validated if typed else payload
    if version == "legacy" and (
        not isinstance(payload, dict)
        or not isinstance(payload.get("persisted_index"), dict)
        or not isinstance(payload.get("graph_status"), dict)
        or payload.get("version") == "status/1"
    ):
        raise LbbCapabilityError("legacy status response")
    return payload


def _checked_record_response(payload: Any, *, typed: bool = False) -> Any:
    # Older servers ignore the new query version on native-id reads and can
    # return a legacy 200 response. Never mistake that for an exact record.
    if inspect.isawaitable(payload):

        async def checked() -> Any:
            return _checked_record_response(await payload, typed=typed)

        return checked()
    if (
        not isinstance(payload, dict)
        or payload.get("object") != "record"
        or payload.get("version") != "records/1"
        or payload.get("complete") is not True
    ):
        raise LbbCapabilityError("records/1 complete reads")
    return _parse_model(models.RecordReadResponse, payload) if typed else payload


class _EntityNamespace:
    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def retrieve(
        self,
        *,
        iri: str | None = None,
        id: str | None = None,
        type: str | None = None,
        key: str | None = None,
        schema_revision: str | None = None,
        consistency: str | None = None,
        as_of_commit_seq: int | None = None,
        limits: models.RecordReadLimits | dict[str, int] | None = None,
    ) -> Any:
        """Retrieve an exact RDF record with ``version=records/1``.

        Supply exactly one of ``iri``, native ``id``, or schema-bound
        ``type`` and ``key``. Literals retain lexical strings and RDF
        datatype/language. A section exceeding its limit refuses the whole
        read; a successful response never silently truncates.
        """
        return _checked_record_response(
            self._client._request(
                "GET",
                "/v1/graph/entity",
                params=self._retrieve_params(
                    iri,
                    id,
                    type,
                    key,
                    schema_revision,
                    consistency,
                    as_of_commit_seq,
                    limits,
                ),
            )
        )

    def retrieve_model(
        self,
        *,
        iri: str | None = None,
        id: str | None = None,
        type: str | None = None,
        key: str | None = None,
        schema_revision: str | None = None,
        consistency: str | None = None,
        as_of_commit_seq: int | None = None,
        limits: models.RecordReadLimits | dict[str, int] | None = None,
    ) -> models.RecordReadResponse:
        """An exact RDF record validated as ``RecordReadResponse``."""
        return _checked_record_response(
            self._client._request(
                "GET",
                "/v1/graph/entity",
                params=self._retrieve_params(
                    iri,
                    id,
                    type,
                    key,
                    schema_revision,
                    consistency,
                    as_of_commit_seq,
                    limits,
                ),
            ),
            typed=True,
        )

    def _retrieve_params(
        self,
        iri: str | None,
        id: str | None,
        type: str | None,
        key: str | None,
        schema_revision: str | None,
        consistency: str | None,
        as_of_commit_seq: int | None,
        limits: models.RecordReadLimits | dict[str, int] | None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "version": "records/1",
            "iri": iri,
            "id": id,
            "type": type,
            "key": key,
            "schema_revision": schema_revision,
            "consistency": self._client._resolve_consistency(consistency),
            "as_of_commit_seq": as_of_commit_seq,
        }
        if limits is not None:
            values = (
                limits.model_dump(exclude_unset=True)
                if isinstance(limits, models.RecordReadLimits)
                else limits
            )
            allowed = {
                "properties",
                "outgoing",
                "incoming",
                "assertions",
                "assertion_statements",
            }
            if set(values) - allowed:
                raise ValueError("unknown record read limit")
            params.update({f"max_{name}": value for name, value in values.items()})
        return {name: value for name, value in params.items() if value is not None}

    def detail(
        self,
        *,
        id: str | None = None,
        type: str | None = None,
        name: str | None = None,
        key: str | None = None,
        consistency: str | None = None,
        edges: int | None = None,
        as_of_commit_seq: int | None = None,
        evidence: int | None = None,
    ) -> Any:
        """One record's typed attributes and current links (``GET /v1/graph/entity``).

        Name the record by ``id``, by ``type`` and ``name``, or by ``type``
        and ``key``. ``edges`` caps the links read per direction (1 to
        10,000, default 1,000). Each link carries its evidence, newest commit
        first; ``evidence`` sets how many entries per link (0 to 20, default
        5), and the response's ``evidence`` says whether that evidence is
        ``complete`` or ``partial``. ``consistency="strong"`` reads your own
        write at once; ``as_of_commit_seq`` reads the record at a retained
        commit. ``unavailable_sections`` names the sections this read
        does not fill.
        """
        return self._client._request(
            "GET",
            "/v1/graph/entity",
            params=self._detail_params(
                id, type, name, key, consistency, edges, as_of_commit_seq, evidence
            ),
        )

    def detail_model(
        self,
        *,
        id: str | None = None,
        type: str | None = None,
        name: str | None = None,
        key: str | None = None,
        consistency: str | None = None,
        edges: int | None = None,
        as_of_commit_seq: int | None = None,
        evidence: int | None = None,
    ) -> models.EntityDetailResponse:
        """One record validated as ``EntityDetailResponse``."""
        return self._client._model_request(
            models.EntityDetailResponse,
            "GET",
            "/v1/graph/entity",
            params=self._detail_params(
                id, type, name, key, consistency, edges, as_of_commit_seq, evidence
            ),
        )

    def _detail_params(
        self,
        id: str | None,
        type: str | None,
        name: str | None,
        key: str | None,
        consistency: str | None,
        edges: int | None,
        as_of_commit_seq: int | None,
        evidence: int | None = None,
    ) -> dict[str, Any]:
        params = {
            "id": id,
            "type": type,
            "name": name,
            "key": key,
            "consistency": self._client._resolve_consistency(consistency),
            "edges": edges,
            "evidence": evidence,
            "as_of_commit_seq": as_of_commit_seq,
        }
        return {field: value for field, value in params.items() if value is not None}

    def filter_by_attributes(
        self,
        *,
        patterns: Sequence[Mapping[str, Any]],
        where: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        filters: Sequence[Mapping[str, Any]] | None = None,
        select: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        order_by: Sequence[Mapping[str, Any]] | None = None,
        reason: bool | None = None,
        max_solutions: int | None = None,
        max_object_reads: int | None = None,
        max_fetched_bytes: int | None = None,
    ) -> Any:
        """Filter relation-bound entities by typed attributes.

        Convenience wrapper over the structured SPARQL route: ``patterns`` bind
        variables through graph relations, then ``where`` compares ontology
        property fields on those variables without making callers write RDF IRIs.
        """
        return self._client._request(
            "POST",
            "/v1/query/sparql",
            body=self._filter_by_attributes_body(
                patterns=patterns,
                where=where,
                filters=filters,
                select=select,
                limit=limit,
                offset=offset,
                order_by=order_by,
                reason=reason,
                max_solutions=max_solutions,
                max_object_reads=max_object_reads,
                max_fetched_bytes=max_fetched_bytes,
            ),
        )

    def filter_by_attributes_model(self, **kwargs: Any) -> models.SparqlSelectResponse:
        """Relation-bound attribute query validated as ``SparqlSelectResponse``."""
        return self._client._model_request(
            models.SparqlSelectResponse,
            "POST",
            "/v1/query/sparql",
            body=self._filter_by_attributes_body(**kwargs),
        )

    def _filter_by_attributes_body(
        self,
        *,
        patterns: Sequence[Mapping[str, Any]],
        where: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        filters: Sequence[Mapping[str, Any]] | None = None,
        select: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        order_by: Sequence[Mapping[str, Any]] | None = None,
        reason: bool | None = None,
        max_solutions: int | None = None,
        max_object_reads: int | None = None,
        max_fetched_bytes: int | None = None,
    ) -> dict[str, Any]:
        where_items = [where] if isinstance(where, Mapping) else list(where)
        default_var = _first_pattern_variable(patterns)
        body = {
            "patterns": list(patterns),
            "filters": [
                *(list(filters) if filters is not None else []),
                *[_attribute_filter(item, default_var) for item in where_items],
            ],
            "select": list(select) if select is not None else None,
            "limit": limit,
            "offset": offset,
            "order_by": list(order_by) if order_by is not None else None,
            "reason": reason,
            "max_solutions": max_solutions,
            "max_object_reads": max_object_reads,
            "max_fetched_bytes": max_fetched_bytes,
        }
        return {key: value for key, value in body.items() if value is not None}
