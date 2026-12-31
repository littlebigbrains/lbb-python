"""Dataset versions, rights, the upload URL and the import of a dataset of kind
``examples`` (``client.evals.versions``, ``client.evals.rights``,
``client.files.upload_url`` and ``client.evals.examples.import_examples``).

A dataset version freezes one dataset at one commit: the items with their gold
labels and judgments, the splits, the profile revision and the rights decisions,
as immutable pages and a root. Training, tests and exports name a dataset
version; it survives later label changes. Rights are ODRL-shaped policies on the
dataset or on a File, checked over the ancestry of the Files an item names.
**Data trains by default**: only a "do not train" mark on the dataset, on a File
or on a File's ancestor keeps it out of training.

**The wire names that shipped before the words were set stay as they are.** The
routes are ``/v1/evals/releases*`` and ``/v1/evals/rights*``, the id of a dataset
version is ``rel_…``, the field of a query that names one is ``release``, and the
``object`` of an answer is ``release``. The methods here take a ``version`` and
send it as ``release``.

Every route needs the server's ``LBB_EXAMPLES_DATASETS`` setting on for the
environment (else :class:`LbbError` 409 ``examples_not_enabled``) and a server of a
version that has the routes (an older server answers 404 ``not_found``, "no route
for …"). The server names the routes in the capabilities of ``GET /v1/version``:
``dataset_versions_v1`` (create, list, get, pages), ``dataset_versions_pin_v1`` (a create
pinned to the state a preview read), ``dataset_rights_v1`` (draft and check), ``examples_import_v1`` (the import with its windows and ``via``) and
``file_upload_url_v1`` (the upload URL). A capability says the build has the routes;
the setting decides for each environment. A dataset version is built by a background
job that only a process of the model workflows claims: a version stays ``queued``
while none runs. Signing a grant is for an admin in the console, and a hosted
environment cannot prove an admin yet: this client has no method for it, and a
request that tries gets 403 ``rights_needs_admin``.

The classes describe answers and accept fields they do not know, as the other
examples types do (see :mod:`lbb._examples_models`). A request holds plain
mappings.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, TypedDict, cast

from pydantic import Field

from ._examples_models import _ExamplesModel

if TYPE_CHECKING:
    from ._client_base import _BaseLbbClient


class EvalRightsAction(Enum):
    """The six uses rights are checked for. A value this enum lacks stays a plain string."""

    label = "label"
    evaluate = "evaluate"
    train = "train"
    send_to_processor = "send_to_processor"
    distribute = "distribute"
    distribute_weights = "distribute_weights"


class EvalDatasetVersionState(Enum):
    """Where a dataset version is: ``queued`` (the job waits for a worker), ``building``
    (a worker holds it), ``visible`` (the facts are committed), ``failed`` or
    ``dry_run`` (the answer to a preview)."""

    queued = "queued"
    building = "building"
    visible = "visible"
    failed = "failed"
    dry_run = "dry_run"


class EvalRightsResult(Enum):
    """The result of a rights check; ``partial`` is for a version or a dataset where
    some items are denied."""

    permit = "permit"
    deny = "deny"
    partial = "partial"


EvalRightsActionOrStr = Annotated[EvalRightsAction | str, Field(union_mode="left_to_right")]
EvalDatasetVersionStateOrStr = Annotated[
    EvalDatasetVersionState | str, Field(union_mode="left_to_right")
]
EvalRightsResultOrStr = Annotated[EvalRightsResult | str, Field(union_mode="left_to_right")]


class EvalRightsContext(_ExamplesModel):
    """Where and why a use happens: the context that the constraints of a policy test.
    ``label`` and ``evaluate`` happen inside LBB, with no processor."""

    processor: str | None = None
    region: str | None = None
    purpose: str | None = None
    date: str | None = None


class EvalRightsReason(_ExamplesModel):
    """One reason a decision names: the ``node`` (``dataset``, ``environment`` or
    ``file:<sha256>``), the ``policy`` and ``rule`` that decided (the rule from 0) and a
    short fixed sentence."""

    node: str
    policy: str | None = None
    rule: int | None = None
    why: str


class EvalDatasetVersionSplitRule(_ExamplesModel):
    """How a dataset version splits its items: ``hash`` assigns by the blake3 of the seed
    and the independence group, so every item of one group lands in one split. With
    ``sticky_from`` (an earlier dataset version) a group that was ``test`` or ``holdout``
    there stays there."""

    rule: str
    by: str
    seed: str
    train: float
    val: float
    test: float
    sticky_from: str | None = None


class EvalDatasetVersionProfileRef(_ExamplesModel):
    """The profile revision a dataset version froze and the blake3 of its JSON."""

    rev: int
    blake3: str


class EvalDatasetVersionLabelsRef(_ExamplesModel):
    """The label codes a dataset version froze and the blake3 of their names."""

    blake3: str
    codes: list[int]


class EvalDatasetVersionCounts(_ExamplesModel):
    """What a dataset version holds, by count. ``test_only`` items are kept out of
    training by a right and held for tests; ``excluded`` items are left out because their
    rights do not allow a test."""

    examples: int
    done: int
    by_split: dict[str, int]
    groups: int
    test_only: int
    excluded: int
    read_before_open_save: int


class EvalDatasetVersionNearPair(_ExamplesModel):
    """A pair of near-duplicates across two splits."""

    a: str
    b: str
    kind: str
    score: str


class EvalDatasetVersionNearChecks(_ExamplesModel):
    """What the near-duplicate checks did. ``image`` is ``checked`` or ``no_fingerprints``
    (an image File has no fingerprint, so the check is incomplete); ``text`` is ``checked``
    or ``not_checked`` (over 2,000 items)."""

    image: str
    text: str


class EvalDatasetVersionLeak(_ExamplesModel):
    """The leak check of a dataset version."""

    group_conflicts: int
    asset_overlap: int
    ancestor_overlap: int
    near_duplicates: int
    near_duplicate_pairs: list[EvalDatasetVersionNearPair]
    near_duplicate_checks: EvalDatasetVersionNearChecks


class EvalDatasetVersionPolicy(_ExamplesModel):
    """The rights result of one use for the whole version: ``permit`` (none denied),
    ``partial`` (some items denied) or ``deny`` (all)."""

    action: EvalRightsActionOrStr
    context: EvalRightsContext
    result: EvalRightsResultOrStr
    policies: list[str]
    unknown: int
    excluded: int


class EvalDatasetVersionTestOnly(_ExamplesModel):
    """An item a right keeps out of training: it is in the version, in ``test``, with its
    whole independence group. ``detail`` names the node, policy, rule and sentence that
    decided."""

    key: str
    action: EvalRightsActionOrStr
    detail: list[EvalRightsReason]


class EvalDatasetVersionExcluded(_ExamplesModel):
    """An item left out of the version, and why (``reason`` is ``rights``)."""

    key: str
    reason: str
    action: EvalRightsActionOrStr
    detail: list[EvalRightsReason]


class EvalDatasetVersionPageRef(_ExamplesModel):
    """A page object of a version: its key under the version's prefix, the items and the bytes."""

    key: str
    examples: int
    bytes: int


class EvalDatasetVersionRoot(_ExamplesModel):
    """The root of a dataset version (``lbb-release/1``), as the job wrote it. ``release``
    is the id of the dataset version (``rel_…``)."""

    format: str
    release: str
    dataset: str
    name: str
    graph: str | None = None
    incarnation: str | None = None
    as_of_commit_seq: int
    created: str
    created_by: str
    previous: str | None = None
    profile: EvalDatasetVersionProfileRef
    labels: EvalDatasetVersionLabelsRef
    split_rule: EvalDatasetVersionSplitRule | None = None
    counts: EvalDatasetVersionCounts
    leak: EvalDatasetVersionLeak
    policy: list[EvalDatasetVersionPolicy]
    test_only: list[EvalDatasetVersionTestOnly]
    excluded: list[EvalDatasetVersionExcluded]
    pages: list[EvalDatasetVersionPageRef]
    digest: str


class EvalDatasetVersionConflict(_ExamplesModel):
    """One conflict of a refused version: a ``group``, ``asset`` or ``ancestor`` in two splits."""

    kind: str
    key: str
    splits: list[str]


class EvalDatasetVersionRefusal(_ExamplesModel):
    """Why a version cannot be made: ``release_split_conflict`` with the first 20
    conflicts, or another code. It is not an HTTP error: the build is a job."""

    code: str
    message: str
    conflicts: list[EvalDatasetVersionConflict]


class EvalDatasetVersion(_ExamplesModel):
    """A dataset version: its ``state``, and its ``root`` once it is visible. A preview
    (``dry_run``) has ``state`` ``dry_run``, an empty ``id`` and ``job``, and ``root`` or
    ``refusal``: nothing was written."""

    object: str
    id: str
    dataset: str
    name: str
    state: EvalDatasetVersionStateOrStr
    job: str | None = None
    error: str | None = None
    refusal: EvalDatasetVersionRefusal | None = None
    #: The commit the version freezes: an ``int``, or the canonical decimal string when the
    #: server sends one.
    as_of_commit_seq: int | str | None = None
    #: The graph's incarnation (epoch) the answer is about, a canonical decimal string (the full
    #: u64). Pass it as ``expected_graph_epoch`` with the preview's ``as_of_commit_seq`` and
    #: ``profile_rev`` to create the version that was previewed.
    graph_epoch: int | str | None = None
    #: The profile revision the version is made under.
    profile_rev: int | str | None = None
    root: EvalDatasetVersionRoot | None = None


class EvalDatasetVersionSummary(_ExamplesModel):
    """A visible dataset version in a list."""

    id: str
    name: str
    as_of_commit_seq: int
    profile_rev: int
    digest: str
    by_split: dict[str, int]
    previous: str | None = None


class EvalDatasetVersionList(_ExamplesModel):
    """The visible dataset versions of a dataset, newest commit first. The list has no cursor."""

    object: str
    dataset: str
    data: list[EvalDatasetVersionSummary]


class EvalDatasetVersionPage(_ExamplesModel):
    """One page of a version's items: up to 500 rows, at most 8 MiB. A row is the
    evaluator's truth and never goes to a pod."""

    object: str
    dataset: str
    release: str
    page: int
    pages: int
    rows: list[dict[str, Any]]
    next_cursor: str | None = None


class EvalRightsConstraint(_ExamplesModel):
    """One constraint of a rule: ``left`` (``purpose``, ``recipient``, ``spatial`` or
    ``date_time``), ``op`` (``eq``, ``is_any_of`` or ``lteq``) and the ``right`` operands."""

    left: str
    op: str
    right: list[str]


class EvalRightsDraft(_ExamplesModel):
    """A rights draft, or a narrowing in force. ``state`` is ``applied`` (attached and in
    force) or ``draft`` (it waits for an admin to sign it in the console; ``nodes`` is
    empty)."""

    object: str
    id: str
    dataset: str
    state: str
    nodes: list[str]
    effect: str
    action: EvalRightsActionOrStr
    constraints: list[EvalRightsConstraint]
    evidence: str | None = None
    by: str | None = None
    commit_seq: int | None = None


class EvalRightsLeftOut(_ExamplesModel):
    """An item a rights check found denied, with its reasons."""

    key: str
    reasons: list[EvalRightsReason]


class EvalRightsCheck(_ExamplesModel):
    """The decision of one use in a context for an item, a dataset version or the whole
    dataset. ``target`` is ``example`` (an item), ``release`` (a dataset version) or
    ``dataset``."""

    object: str
    dataset: str
    target: str
    name: str | None = None
    action: EvalRightsActionOrStr
    context: EvalRightsContext
    result: EvalRightsResultOrStr
    reasons: list[EvalRightsReason]
    unknown_roots: int
    policies: list[str]
    examples: int
    excluded: int
    left_out: list[EvalRightsLeftOut]


class FileUploadUrl(_ExamplesModel):
    """A signed upload URL. **The URL is a credential:** whoever holds it can store these
    exact bytes in this graph for 15 minutes, with no other sign-in. Do not log it. It is
    left out of ``repr`` and ``str``; :func:`redact_upload_url` makes a form that is safe
    to print."""

    object: str
    url: Annotated[str, Field(repr=False)]
    method: str
    expires_at: str
    expires_in: int
    name: str
    bytes: int
    sha256: str
    media: str
    batch: bool


class EvalExamplesImportSource(_ExamplesModel):
    """The source of an import (see :meth:`import_examples`). ``offset`` and ``limit`` are the
    window of the source one call takes."""

    kind: str
    files: list[str] = Field(default_factory=list)
    file: str | None = None
    dataset: str | None = None
    offset: int | None = None
    limit: int | None = None


class EvalExamplesImportMapping(_ExamplesModel):
    """How a source becomes items, with the defaults filled in."""

    key: Any = None
    slots: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    drop_unmapped: bool = False
    group: str | None = None
    independence: str | None = None
    as_: Annotated[str | None, Field(alias="as")] = None


class EvalExamplesImportCounts(_ExamplesModel):
    """What an import read and did. ``total`` is what the source holds in all; ``read`` is the
    window of this call; ``skipped`` counts the entries of the window the import could not take
    (``problems`` of the answer names the first few)."""

    total: int = 0
    read: int
    created: int
    updated: int
    unchanged: int
    dropped_annotations: int
    files_stored: int
    skipped: int = 0


class EvalExamplesImportRights(_ExamplesModel):
    """Origin and the server's default policy decision for this window. This is not a
    training-ready dataset version or a grant to send data to a processor."""

    origin: str
    trainable_by_default: bool


class EvalExamplesImported(_ExamplesModel):
    """The answer to an import: the id, the counts, a sample of three items as they would
    be saved, the rights the items get and the mapping that was used. ``state`` is
    ``dry_run`` (nothing written) or ``done``."""

    object: str
    id: str
    dataset: str
    dry_run: bool
    state: str
    source: EvalExamplesImportSource
    mapping: EvalExamplesImportMapping
    counts: EvalExamplesImportCounts
    unmapped_labels: list[str] = Field(default_factory=list)
    sample: list[dict[str, Any]] = Field(default_factory=list)
    rights: EvalExamplesImportRights | None = None
    next_offset: int | None = None
    problems: list[str] = Field(default_factory=list)


def redact_upload_url(url: str) -> str:
    """The URL with the value of its ``token`` parameter removed, safe to print or log. A
    text that is not a URL is returned with any ``token=`` value removed."""
    return re.sub(r"([?&]token=)[^&#\s]*", r"\1…", url)


def _wire(value: Any) -> Any:
    """The wire value of an enum member, or the value itself."""
    return getattr(value, "value", value)


def _version_open(version: Any) -> bool:
    return _wire(getattr(version, "state", None)) in ("queued", "building")


class EvalDatasetVersionPin(TypedDict):
    """What a create must find to go ahead: the commit, the graph incarnation and the profile
    revision that a preview (``dry_run``) read, each as a canonical decimal string. The keys are
    the names of the keyword arguments of :meth:`create`, so ``create(ds, name, **pin)`` works."""

    expected_commit_seq: str
    expected_graph_epoch: str
    expected_profile_rev: str


#: The capability of a server that makes the dataset version that was previewed.
_PIN_CAPABILITY = "dataset_versions_pin_v1"
_U64_MAX = 18_446_744_073_709_551_615
_U32_MAX = 4_294_967_295
_CANONICAL_COUNTER = re.compile(r"(?:0|[1-9][0-9]*)")


def _canonical_counter(name: str, value: object, maximum: int) -> str:
    """A pin value as its canonical decimal string: an ``int`` (not a ``bool``), or a string of
    digits with no sign, no space and no leading zero."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(f"{name} must be an int or a decimal string")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{name} must not be negative")
        text = str(value)
    else:
        if not _CANONICAL_COUNTER.fullmatch(value):
            raise ValueError(
                f"{name} must be a canonical decimal string (digits only, no leading zero)"
            )
        text = value
    if len(text) > 20 or int(text) > maximum:
        raise ValueError(f"{name} is larger than the server accepts")
    return text


def _pin_params(
    expected_commit_seq: int | str | None,
    expected_graph_epoch: int | str | None,
    expected_profile_rev: int | str | None,
) -> dict[str, str] | None:
    """The query of a pin, or ``None`` when no pin is given. The server takes all three or none."""
    given = {
        "expected_commit_seq": expected_commit_seq,
        "expected_graph_epoch": expected_graph_epoch,
        "expected_profile_rev": expected_profile_rev,
    }
    if all(value is None for value in given.values()):
        return None
    missing = [name for name, value in given.items() if value is None]
    if missing:
        raise ValueError(
            "a pinned create takes expected_commit_seq, expected_profile_rev and "
            "expected_graph_epoch together, all three of the preview (versions.pin_of(preview) "
            f"reads them): missing {', '.join(missing)}"
        )
    return {
        "expected_commit_seq": _canonical_counter(
            "expected_commit_seq", expected_commit_seq, _U64_MAX
        ),
        "expected_graph_epoch": _canonical_counter(
            "expected_graph_epoch", expected_graph_epoch, _U64_MAX
        ),
        "expected_profile_rev": _canonical_counter(
            "expected_profile_rev", expected_profile_rev, _U32_MAX
        ),
    }


def _version_timeout(dataset_version: str, version: Any) -> TimeoutError:
    return TimeoutError(
        f"dataset version {dataset_version} is still {_wire(getattr(version, 'state', None))}"
    )


class _EvalVersionsNamespace:
    """Dataset versions of a dataset of kind ``examples``: freeze it, preview a version, list
    and read them, and read their items::

        preview = client.evals.versions.create(ds, "v1", dry_run=True)
        if preview.refusal is None:
            made = client.evals.versions.create(ds, "v1")
            version = client.evals.versions.wait(ds, made.id)

    While the server's ``LBB_EXAMPLES_DATASETS`` is off for the environment, every method
    raises :class:`LbbError` 409 ``examples_not_enabled``.
    """

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def create(
        self,
        dataset: str,
        name: str,
        *,
        split_rule: Mapping[str, Any] | None = None,
        actions: Sequence[str | EvalRightsAction] | None = None,
        context: Mapping[str, Any] | None = None,
        refuse_near_duplicates: bool | None = None,
        near_duplicate_bits: int | None = None,
        near_duplicate_text: float | None = None,
        dry_run: bool | None = None,
        idempotency_key: str | None = None,
        expected_commit_seq: int | str | None = None,
        expected_graph_epoch: int | str | None = None,
        expected_profile_rev: int | str | None = None,
    ) -> EvalDatasetVersion:
        """Create a dataset version, or preview one (``POST /v1/evals/releases``).

        With ``dry_run=True`` nothing is written and no job is queued: the answer has ``state``
        ``dry_run`` and ``root``, what the version would hold (counts by split, items kept for
        tests only, items left out, the leak check, the rights result of each checked use), or
        ``refusal``, why it would be refused. A dataset of more than 5,000 items is 400
        ``eval_dataset_too_large``.

        Without it the answer is the version with ``state`` ``queued``; a background job builds it
        from the commit it names (``as_of_commit_seq``), so call :meth:`wait`. The id comes from the
        dataset and the idempotency key (the client sends one, or yours): the same key and body
        answer the same version, and the same key with another body is 409 ``idempotency_conflict``.
        Pass your own key to retry across processes.

        ``name`` is 1 to 100 characters. ``split_rule`` is ``{"rule": "hash", "by": "independence",
        "seed": ..., "train": ..., "val": ..., "test": ..., "sticky_from": ...}``; the fractions
        add up to 1. ``actions`` are the uses the version checks (default ``train`` and
        ``evaluate``); ``context`` is ``{"processor", "region", "purpose", "date"}`` for the uses
        that leave LBB. Rights are checked per item as the job runs: an item a "do not train" mark
        covers is kept for ``test`` with its whole independence group and listed in
        ``root.test_only``; an item whose test is denied is left out and listed in
        ``root.excluded``. Each is listed with the node, policy, rule and sentence that decided.
        A version where one group, File or root ancestor lands in two splits is refused
        (``refusal.code`` ``release_split_conflict``).

        **Make the version that was previewed.** Without a pin the server freezes the head it
        reads at the moment of the call, so an item saved between the preview and the create is in
        the version. Pass the pin of the preview (:meth:`pin_of`) as ``expected_commit_seq``,
        ``expected_graph_epoch`` and ``expected_profile_rev``: all three or none (the server
        answers 400 to a partial pin, and the client raises :class:`ValueError` before it sends),
        in the query of the request (never in the body, so the request the idempotency key binds
        is the same as without them). If the head is at another commit, or the profile at another
        revision, the call is 409 ``release_head_moved``; if the graph was made again 409
        ``graph_epoch_changed``; in both nothing was bound, queued or written, so preview again.
        A retry with the same idempotency key and the same pin after the head moved answers the
        version the first call froze, never a freeze of later data; the same key with a new pin is
        409 ``release_head_moved``, so use a new key for a new preview. Pass your own key to keep a
        retry safe across processes. Rights are read when the build job runs, so the built
        version can differ from the preview in what a later mark keeps out. Each value is an
        ``int`` or a canonical decimal string. A pin needs a server with the capability
        ``dataset_versions_pin_v1``: a server without it would ignore the query and freeze the
        head, so the call raises :class:`LbbCapabilityError` and sends nothing. A create without
        the three arguments is the request that has always worked."""
        body: dict[str, Any] = {"dataset": dataset, "name": name}
        if split_rule is not None:
            body["split_rule"] = dict(split_rule)
        if actions is not None:
            body["actions"] = [_wire(action) for action in actions]
        if context is not None:
            body["context"] = dict(context)
        if refuse_near_duplicates is not None:
            body["refuse_near_duplicates"] = refuse_near_duplicates
        if near_duplicate_bits is not None:
            body["near_duplicate_bits"] = near_duplicate_bits
        if near_duplicate_text is not None:
            body["near_duplicate_text"] = near_duplicate_text
        if dry_run is not None:
            body["dry_run"] = dry_run
        pin = _pin_params(expected_commit_seq, expected_graph_epoch, expected_profile_rev)
        capability = self._client._require_capability(_PIN_CAPABILITY) if pin else None
        key = idempotency_key or self._client.idempotency_key("eval-versions.create")

        def send() -> EvalDatasetVersion:
            return self._client._model_request(
                EvalDatasetVersion,
                "POST",
                "/v1/evals/releases",
                body=body,
                params=pin,
                idempotency_key=key,
            )

        if inspect.isawaitable(capability):

            async def checked_send() -> EvalDatasetVersion:
                await capability
                return cast(EvalDatasetVersion, await send())

            return cast(EvalDatasetVersion, checked_send())
        return send()

    def pin_of(self, preview: EvalDatasetVersion) -> EvalDatasetVersionPin:
        """The pin of a preview: its ``as_of_commit_seq``, ``graph_epoch`` and ``profile_rev`` as
        canonical strings, to pass to :meth:`create` as ``create(ds, name, **pin,
        idempotency_key=key)``. Raises :class:`TypeError` when ``preview`` is not the answer of a
        request with ``dry_run`` or lacks one of the fields (a server that cannot pin does not send
        them), and :class:`ValueError` for a value that is not a canonical counter. It never fills
        a value in."""
        if _wire(getattr(preview, "state", None)) != "dry_run":
            raise TypeError("pin_of takes the answer of a preview (a create with dry_run=True)")
        for field in ("as_of_commit_seq", "graph_epoch", "profile_rev"):
            if getattr(preview, field, None) is None:
                raise TypeError(
                    f"the preview has no {field}: this server cannot pin a create to a preview"
                )
        return {
            "expected_commit_seq": _canonical_counter(
                "as_of_commit_seq", preview.as_of_commit_seq, _U64_MAX
            ),
            "expected_graph_epoch": _canonical_counter(
                "graph_epoch", preview.graph_epoch, _U64_MAX
            ),
            "expected_profile_rev": _canonical_counter(
                "profile_rev", preview.profile_rev, _U32_MAX
            ),
        }

    def list(self, dataset: str, *, limit: int | None = None) -> EvalDatasetVersionList:
        """The visible dataset versions of a dataset, newest commit first
        (``GET /v1/evals/releases``). A version that is queued, building or failed is not in the
        list: read it with :meth:`get`. ``limit`` is 1 to 200 (default 50); the list has no
        cursor."""
        return self._client._model_request(
            EvalDatasetVersionList,
            "GET",
            "/v1/evals/releases",
            params={"dataset": dataset, "limit": limit},
        )

    def get(self, dataset: str, version: str) -> EvalDatasetVersion:
        """One dataset version by its id, ``rel_…`` (``GET /v1/evals/releases/get``): its state,
        and its root once it is visible. A version with no job and no facts is 404."""
        return self._client._model_request(
            EvalDatasetVersion,
            "GET",
            "/v1/evals/releases/get",
            params={"dataset": dataset, "release": version},
        )

    def pages(
        self, dataset: str, version: str, *, cursor: str | None = None
    ) -> EvalDatasetVersionPage:
        """One page of a visible version's items (``GET /v1/evals/releases/pages``): at most 500
        rows and 8 MiB. Pass ``next_cursor`` as ``cursor`` for the next page. 404 until the version
        is visible."""
        return self._client._model_request(
            EvalDatasetVersionPage,
            "GET",
            "/v1/evals/releases/pages",
            params={"dataset": dataset, "release": version, "cursor": cursor},
        )


class _SyncEvalVersionsNamespace(_EvalVersionsNamespace):
    __doc__ = _EvalVersionsNamespace.__doc__

    def wait(
        self,
        dataset: str,
        version: str,
        *,
        timeout: float | None = 600.0,
        poll_interval: float = 2.0,
    ) -> EvalDatasetVersion:
        """Read the version until it is no longer ``queued`` or ``building``, and return it
        (``visible`` or ``failed``). Raises :class:`TimeoutError` when it is still open after
        ``timeout`` seconds (default 10 minutes; ``None`` waits without a limit). A version stays
        ``queued`` while no process of the model workflows claims its job."""
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            read = self.get(dataset, version)
            if not _version_open(read):
                return read
            if deadline is not None and time.monotonic() >= deadline:
                raise _version_timeout(version, read)
            time.sleep(poll_interval)

    def rows(self, dataset: str, version: str) -> Iterator[dict[str, Any]]:
        """Every row of a visible version, page after page."""
        cursor: str | None = None
        while True:
            page = self.pages(dataset, version, cursor=cursor)
            yield from page.rows
            if not page.next_cursor:
                return
            cursor = page.next_cursor


class _AsyncEvalVersionsNamespace(_EvalVersionsNamespace):
    __doc__ = _EvalVersionsNamespace.__doc__

    async def create(
        self,
        dataset: str,
        name: str,
        *,
        split_rule: Mapping[str, Any] | None = None,
        actions: Sequence[str | EvalRightsAction] | None = None,
        context: Mapping[str, Any] | None = None,
        refuse_near_duplicates: bool | None = None,
        near_duplicate_bits: int | None = None,
        near_duplicate_text: float | None = None,
        dry_run: bool | None = None,
        idempotency_key: str | None = None,
        expected_commit_seq: int | str | None = None,
        expected_graph_epoch: int | str | None = None,
        expected_profile_rev: int | str | None = None,
    ) -> EvalDatasetVersion:
        return cast(
            EvalDatasetVersion,
            await super().create(
                dataset,
                name,
                split_rule=split_rule,
                actions=actions,
                context=context,
                refuse_near_duplicates=refuse_near_duplicates,
                near_duplicate_bits=near_duplicate_bits,
                near_duplicate_text=near_duplicate_text,
                dry_run=dry_run,
                idempotency_key=idempotency_key,
                expected_commit_seq=expected_commit_seq,
                expected_graph_epoch=expected_graph_epoch,
                expected_profile_rev=expected_profile_rev,
            ),
        )

    async def list(self, dataset: str, *, limit: int | None = None) -> EvalDatasetVersionList:
        return cast(EvalDatasetVersionList, await super().list(dataset, limit=limit))

    async def get(self, dataset: str, version: str) -> EvalDatasetVersion:
        return cast(EvalDatasetVersion, await super().get(dataset, version))

    async def pages(
        self, dataset: str, version: str, *, cursor: str | None = None
    ) -> EvalDatasetVersionPage:
        return cast(EvalDatasetVersionPage, await super().pages(dataset, version, cursor=cursor))

    async def wait(
        self,
        dataset: str,
        version: str,
        *,
        timeout: float | None = 600.0,
        poll_interval: float = 2.0,
    ) -> EvalDatasetVersion:
        """Read the version until it is no longer ``queued`` or ``building``, and return it
        (``visible`` or ``failed``). Raises :class:`TimeoutError` when it is still open after
        ``timeout`` seconds (default 10 minutes; ``None`` waits without a limit)."""
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        while True:
            read = await self.get(dataset, version)
            if not _version_open(read):
                return read
            if deadline is not None and loop.time() >= deadline:
                raise _version_timeout(version, read)
            await asyncio.sleep(poll_interval)

    async def rows(self, dataset: str, version: str) -> AsyncIterator[dict[str, Any]]:
        """Every row of a visible version, page after page."""
        cursor: str | None = None
        while True:
            page = await self.pages(dataset, version, cursor=cursor)
            for row in page.rows:
                yield row
            if not page.next_cursor:
                return
            cursor = page.next_cursor


class _EvalRightsNamespace:
    """Check, and draft a change of, the rights of a dataset of kind ``examples``. There is no
    method to sign a grant: an admin signs it in the console."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client

    def draft(
        self,
        dataset: str,
        *,
        effect: str,
        action: str | EvalRightsAction,
        node: str | None = None,
        constraints: Sequence[Mapping[str, Any]] | None = None,
        evidence: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalRightsDraft:
        """Draft a rights change (``POST /v1/evals/rights/draft``). ``effect`` is ``prohibit`` or
        ``permit``; ``action`` is one of the six uses; ``node`` is ``dataset`` (the default) or
        ``file:<sha256>``; a constraint is ``{"left": "purpose" | "recipient" | "spatial" |
        "date_time", "op": "eq" | "is_any_of" | "lteq", "right": [...]}``; ``evidence`` is the
        SHA-256 of a File of the graph.

        A prohibition (for example "do not train") narrows the rights: any member with write access
        may make it, it applies at once (``state`` ``applied``) to the node and to everything
        derived from it, and **this API has no route to take it away**. A permission widens them:
        it is ``state`` ``draft`` and takes effect only when an admin signs it in the console; this
        client cannot sign, and a hosted environment cannot prove an admin yet. The id comes from the dataset and the idempotency key (the client sends
        one, or yours)."""
        body: dict[str, Any] = {
            "dataset": dataset,
            "effect": effect,
            "action": _wire(action),
        }
        if node is not None:
            body["node"] = node
        if constraints is not None:
            body["constraints"] = [dict(constraint) for constraint in constraints]
        if evidence is not None:
            body["evidence"] = evidence
        return self._client._model_request(
            EvalRightsDraft,
            "POST",
            "/v1/evals/rights/draft",
            body=body,
            idempotency_key=idempotency_key or self._client.idempotency_key("eval-rights.draft"),
        )

    def get_draft(self, dataset: str, id: str) -> EvalRightsDraft:
        """One draft or applied policy by its id, ``pol_…`` (``GET /v1/evals/rights/draft``)."""
        return self._client._model_request(
            EvalRightsDraft,
            "GET",
            "/v1/evals/rights/draft",
            params={"dataset": dataset, "id": id},
        )

    def check(
        self,
        dataset: str,
        *,
        rights_action: str | EvalRightsAction | None = None,
        item: str | None = None,
        version: str | None = None,
        processor: str | None = None,
        region: str | None = None,
        purpose: str | None = None,
        date: str | None = None,
    ) -> EvalRightsCheck:
        """The decision of one use in a context (``GET /v1/evals/rights/check``), with the
        policies and rules that decided and the first 20 denied items. No side effects.
        ``rights_action`` is the use to check (the server's default is ``train``). Name at most
        one of ``item`` (its key or id) and ``version`` (``rel_…``, checked against the rights as
        they are now); with neither, the check covers the whole dataset."""
        if item is not None and version is not None:
            raise ValueError("check takes an item or a version, not both")
        target = "example" if item is not None else "release" if version is not None else "dataset"
        return self._client._model_request(
            EvalRightsCheck,
            "GET",
            "/v1/evals/rights/check",
            params={
                "dataset": dataset,
                "target": target,
                "example": item,
                "release": version,
                "rights_action": _wire(rights_action),
                "processor": processor,
                "region": region,
                "purpose": purpose,
                "date": date,
            },
        )


class _AsyncEvalRightsNamespace(_EvalRightsNamespace):
    __doc__ = _EvalRightsNamespace.__doc__

    async def draft(
        self,
        dataset: str,
        *,
        effect: str,
        action: str | EvalRightsAction,
        node: str | None = None,
        constraints: Sequence[Mapping[str, Any]] | None = None,
        evidence: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalRightsDraft:
        return cast(
            EvalRightsDraft,
            await super().draft(
                dataset,
                effect=effect,
                action=action,
                node=node,
                constraints=constraints,
                evidence=evidence,
                idempotency_key=idempotency_key,
            ),
        )

    async def get_draft(self, dataset: str, id: str) -> EvalRightsDraft:
        return cast(EvalRightsDraft, await super().get_draft(dataset, id))

    async def check(
        self,
        dataset: str,
        *,
        rights_action: str | EvalRightsAction | None = None,
        item: str | None = None,
        version: str | None = None,
        processor: str | None = None,
        region: str | None = None,
        purpose: str | None = None,
        date: str | None = None,
    ) -> EvalRightsCheck:
        return cast(
            EvalRightsCheck,
            await super().check(
                dataset,
                rights_action=rights_action,
                item=item,
                version=version,
                processor=processor,
                region=region,
                purpose=purpose,
                date=date,
            ),
        )


def _request_upload_url(
    client: _BaseLbbClient,
    *,
    name: str,
    bytes: int,
    sha256: str,
    media: str,
    batch: bool | None,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """``client.files.upload_url``; the route's literal lives here, in the module of the
    versions and intake routes."""
    body: dict[str, Any] = {"name": name, "bytes": bytes, "sha256": sha256, "media": media}
    if batch is not None:
        body["batch"] = batch
    return client._model_request(
        FileUploadUrl, "POST", "/v1/files/upload-url", params=params, body=body
    )


def _request_import(
    client: _BaseLbbClient,
    *,
    dataset: str,
    source: Mapping[str, Any],
    mapping: Mapping[str, Any] | None,
    dry_run: bool | None,
    via: str | None,
    idempotency_key: str | None,
) -> Any:
    """Send only ordinary import sources through this write path."""
    src = dict(source)
    if src.get("kind") == "synthetic_routes":
        raise ValueError("use preview_synthetic_routes for this source")
    if src.get("kind") not in (
        "files",
        "archive",
        "dataset",
        "coco",
        "jsonl",
        "query",
        "workflow_runs",
        "reviews",
    ):
        raise ValueError("unsupported ordinary import source")
    body: dict[str, Any] = {"dataset": dataset, "source": src}
    if mapping is not None:
        body["mapping"] = dict(mapping)
    if dry_run is not None:
        body["dry_run"] = dry_run
    if via is not None:
        body["via"] = via
    return client._model_request(
        EvalExamplesImported,
        "POST",
        "/v1/evals/examples/import",
        body=body,
        idempotency_key=idempotency_key or client.idempotency_key("eval-examples.import"),
    )
