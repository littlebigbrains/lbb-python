"""Answer types of the examples routes: ``client.evals.examples`` and the profile
and report routes of ``client.evals.datasets``.

The contract (``contracts/openapi.json``) holds these types, and :mod:`lbb.models` has
a generated twin of each, with the same name. The generated twin reads an enum value
that it does not know as an error. These classes are the tolerant reading that the
examples client returns, so an answer of a newer server still parses: they accept
fields they do not know (``extra="allow"``), and a field that holds an enum takes a
value the enum lacks as a plain string (``…OrStr``), as ``models.EvalDatasetKindOrStr``
does. A field that the server may leave out is ``None`` when it is absent. The classes
describe answers; a request holds plain mappings.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from . import models


class EvalExampleOriginKind(Enum):
    """Where the data of an examples dataset came from. A value this enum
    lacks stays a plain string."""

    synthetic = "synthetic"
    public_permissive = "public_permissive"
    public_non_commercial = "public_non_commercial"
    public_unknown = "public_unknown"
    upload = "upload"
    restricted = "restricted"


class EvalExampleStatus(Enum):
    """Where a person is with an example."""

    todo = "todo"
    in_progress = "in_progress"
    done = "done"
    skipped = "skipped"


class EvalExampleSplit(Enum):
    """The split of an example. An example without a split is unassigned."""

    train = "train"
    val = "val"
    test = "test"
    holdout = "holdout"


class EvalExampleStance(Enum):
    """What an annotation is for. ``gold`` is what a model must reproduce,
    ``exclude`` masks a region out, ``context`` informs the model or the
    measurer, ``judgment`` is one rater's answer."""

    gold = "gold"
    exclude = "exclude"
    context = "context"
    judgment = "judgment"


class EvalExampleOutcome(Enum):
    """The outcome of a preference."""

    a = "a"
    b = "b"
    tie = "tie"
    abstain = "abstain"


class EvalExampleSaveOutcome(Enum):
    """What a save did to one example."""

    created = "created"
    updated = "updated"
    unchanged = "unchanged"


class EvalExampleItemResult(Enum):
    """The result of the adjudication of one judged item."""

    decisive = "decisive"
    tie = "tie"
    undecided = "undecided"
    all_abstained = "all_abstained"


EvalExampleOriginKindOrStr = Annotated[
    EvalExampleOriginKind | str, Field(union_mode="left_to_right")
]
EvalExampleStatusOrStr = Annotated[EvalExampleStatus | str, Field(union_mode="left_to_right")]
EvalExampleSplitOrStr = Annotated[EvalExampleSplit | str, Field(union_mode="left_to_right")]
EvalExampleStanceOrStr = Annotated[EvalExampleStance | str, Field(union_mode="left_to_right")]
EvalExampleOutcomeOrStr = Annotated[EvalExampleOutcome | str, Field(union_mode="left_to_right")]
EvalExampleSaveOutcomeOrStr = Annotated[
    EvalExampleSaveOutcome | str, Field(union_mode="left_to_right")
]
EvalExampleItemResultOrStr = Annotated[
    EvalExampleItemResult | str, Field(union_mode="left_to_right")
]


class _ExamplesModel(BaseModel):
    """The base of the examples types: a field of a newer server is kept."""

    model_config = ConfigDict(extra="allow")


class EvalDatasetOrigin(_ExamplesModel):
    """``{kind}``: where the data of an examples dataset came from. Set when the
    dataset is created."""

    kind: EvalExampleOriginKindOrStr


class EvalExampleSlot(_ExamplesModel):
    """A named input of an example. Exactly one of ``file``, ``text`` or
    ``entity`` is set."""

    name: str
    file: Annotated[str | None, Field(description="The SHA-256 of a File of the graph.")] = None
    text: str | None = None
    entity: Annotated[
        str | None, Field(description="The IRI of a graph entity, read as of `as_of`.")
    ] = None
    as_of: int | None = None
    index: Annotated[int | None, Field(description="The element of a list slot.")] = None
    role: Annotated[
        str | None,
        Field(description="`system`, `user`, `assistant` or `tool` for a chat turn."),
    ] = None
    candidate_id: Annotated[
        str | None, Field(description="A candidate's id, for example `a7`.")
    ] = None
    width: Annotated[int | None, Field(description="Pixels, for an image slot.")] = None
    height: int | None = None
    media: str | None = None


class EvalExampleTarget(_ExamplesModel):
    """What an annotation points at: a slot (and an element of a list slot),
    another annotation of the example, or, with nothing set, the example."""

    slot: str | None = None
    index: int | None = None
    annotation: str | None = None


class EvalExampleBody(_ExamplesModel):
    """What an annotation says, by ``kind``: ``label``, ``scale``,
    ``exemplar``, ``value``, ``preference`` or ``abstain``. One class holds
    the fields of every kind, and a kind a newer server adds still parses. The
    fields of a kind: ``label`` (``label``), ``scale`` (``per_px``,
    ``unit``), ``exemplar`` (``label``), ``value`` (``property``, ``value``, ``unit``,
    ``accept``), ``preference`` (``a``, ``b``, ``outcome``, ``margin``)."""

    kind: str
    label: str | None = None
    per_px: float | None = None
    property: str | None = None
    value: Any = None
    unit: str | None = None
    accept: list[str] | None = None
    a: str | None = None
    b: str | None = None
    outcome: EvalExampleOutcomeOrStr | None = None
    margin: int | None = None


class EvalExampleLink(_ExamplesModel):
    """A link to another annotation of the same example."""

    name: str
    to: str


class EvalExampleAnnotation(_ExamplesModel):
    """An annotation as the server answers it. ``selector`` is a typed selector
    (``{"t": "polyline", "v": [...]}``; the types are ``box``, ``point``,
    ``polyline``, ``polygon``, ``keypoints``, ``mask``, ``span``, ``turn``,
    ``time`` and ``cell``)."""

    id: Annotated[
        str, Field(description="Stable: it survives a reorder and the delete of other annotations.")
    ]
    target: EvalExampleTarget | None = None
    body: EvalExampleBody
    selector: dict[str, Any] | None = None
    stance: EvalExampleStanceOrStr
    agent: Annotated[
        str,
        Field(description="Who made it: `account:<id>`, `key:<id>`, `model:…`, `judge:…`, `import:…`."),
    ]
    proposed_by: str | None = None
    derived_from: Annotated[
        list[str] | None, Field(description="The judgments a gold was adjudicated from.")
    ] = None
    adjudication: Annotated[
        str | None, Field(description="`majority` or `owner` on an adjudicated gold.")
    ] = None
    properties: dict[str, Any] | None = None
    links: list[EvalExampleLink] | None = None
    uncertain: bool | None = None
    confidence: float | None = None
    via: Annotated[
        str | None, Field(description="`mcp` when an agent wrote it through the MCP tools.")
    ] = None


class EvalExample(_ExamplesModel):
    """An example as the server answers it."""

    key: Annotated[str, Field(description="The caller's key, at most 200 characters.")]
    name: str | None = None
    status: EvalExampleStatusOrStr
    split: EvalExampleSplitOrStr | None = None
    independence: Annotated[
        str | None,
        Field(description="Examples of one independence group never split across train and test."),
    ] = None
    group: Annotated[str | None, Field(description="A report group: a floor, a system.")] = None
    labelled_for: Annotated[
        list[str] | None, Field(description="The labels a person checked on this example.")
    ] = None
    position: int | None = None
    slots: list[EvalExampleSlot] | None = None
    annotations: Annotated[
        list[EvalExampleAnnotation] | None,
        Field(description="Gold, context and exclude annotations."),
    ] = None
    judgments: Annotated[
        list[EvalExampleAnnotation] | None,
        Field(description="Each rater's own annotations (stance `judgment`)."),
    ] = None
    properties: Annotated[
        dict[str, Any] | None,
        Field(description="Properties of the example itself (`\"on\": \"example\"` in the profile)."),
    ] = None


class EvalExampleSaved(_ExamplesModel):
    """The answer for one example of a save."""

    key: str
    id: Annotated[str, Field(description="`ex_` and 24 hex of the dataset and the key.")]
    outcome: EvalExampleSaveOutcomeOrStr
    rev: Annotated[
        str,
        Field(description="The example's revision now: pass it as `expected_rev` of the next save."),
    ]
    annotation_ids: Annotated[
        list[str], Field(description="The annotation ids in the order of the request's annotations.")
    ]


class EvalExamplesSaved(_ExamplesModel):
    """``POST /v1/evals/examples``: the examples saved."""

    object: Annotated[str, Field(description="`example_save`.")]
    dataset: str
    commit_seq: Annotated[
        int | None, Field(description="The graph commit of the save; absent when nothing changed.")
    ] = None
    results: list[EvalExampleSaved]


class EvalExampleFile(_ExamplesModel):
    """A File an example's slot names."""

    sha256: str
    name: str | None = None
    bytes: int | None = None


class EvalExampleJudgedItem(_ExamplesModel):
    """One judged item: a pair, or a run."""

    result: EvalExampleItemResultOrStr
    label: Annotated[
        str | None, Field(description="The label of a run, absent for a preference.")
    ] = None
    judgments: Annotated[
        list[str],
        Field(
            description="The judgments that agreed, or, for an undecided item, the candidates to pick from."
        ),
    ]
    gold: Annotated[
        str | None, Field(description="The id of the gold written for the item, when there is one.")
    ] = None


class EvalExampleAdjudication(_ExamplesModel):
    """Where the adjudication of an example stands."""

    mode: Annotated[str, Field(description="`none`, `majority` or `owner`, from the profile.")]
    raters: Annotated[int, Field(description="Raters who judged, abstainers included.")]
    items: list[EvalExampleJudgedItem]
    resolved: Annotated[
        bool, Field(description="Every item that had no majority is settled by an owner gold.")
    ]


class EvalExampleRead(_ExamplesModel):
    """``GET /v1/evals/examples/get``: one example."""

    object: Annotated[str, Field(description="`example`.")]
    dataset: str
    id: Annotated[str, Field(description="`ex_…`.")]
    rev: Annotated[
        str, Field(description="The revision of the example's own facts (not its judgments).")
    ]
    commit_seq: Annotated[
        int | None, Field(description="The graph commit the example was read at.")
    ] = None
    example: EvalExample
    files: list[EvalExampleFile] | None = None
    adjudication: EvalExampleAdjudication | None = None
    me: Annotated[
        str | None,
        Field(description="The caller's agent key (`account:<id>`, `key:<id>`, `token`)."),
    ] = None
    saving: Annotated[
        dict[str, Any] | None,
        Field(description="A save in parts that is open: `{save, done, parts}`. Absent otherwise."),
    ] = None


class EvalExampleSummary(_ExamplesModel):
    """One example in a list."""

    id: str
    key: str
    name: str | None = None
    status: EvalExampleStatusOrStr
    split: EvalExampleSplitOrStr | None = None
    group: str | None = None
    position: int
    annotations: Annotated[int, Field(description="Annotations in the example scope.")]
    judgments: Annotated[int, Field(description="Judgments of every rater.")]
    uncertain: bool
    resolved: Annotated[
        bool | None,
        Field(description="In queue `disagree`: `true` when an owner gold settles every item."),
    ] = None


class EvalExampleList(_ExamplesModel):
    """``GET /v1/evals/examples``: a page of examples, ordered by position and key."""

    object: Annotated[str, Field(description="`example_list`.")]
    dataset: str
    data: list[EvalExampleSummary]
    has_more: bool
    next_cursor: str | None = None


class EvalExampleCommit(_ExamplesModel):
    """One commit that changed an example."""

    seq: Annotated[int, Field(description="The graph commit.")]
    at: Annotated[str | None, Field(description="RFC 3339, when the commit was written.")] = None
    added: Annotated[int, Field(description="Statements the commit added.")]
    removed: Annotated[int, Field(description="Statements the commit removed.")]


class EvalExampleHistory(_ExamplesModel):
    """``GET /v1/evals/examples/history``: the commits that changed the example,
    newest first."""

    object: Annotated[str, Field(description="`example_history`.")]
    dataset: str
    id: str
    commits: list[EvalExampleCommit]
    has_more: bool
    next_cursor: str | None = None


class EvalExampleDeleted(_ExamplesModel):
    """``DELETE /v1/evals/examples``: the example was deleted. A delete repeated
    answers the same."""

    id: str
    object: Annotated[str, Field(description="`example`.")]
    deleted: Annotated[bool, Field(description="Always `true`.")]
    commit_seq: int | None = None


class EvalExampleJudged(_ExamplesModel):
    """``POST /v1/evals/examples/judgments`` and ``…/adjudicate``: what was saved
    and where the adjudication stands."""

    object: Annotated[str, Field(description="`example`.")]
    dataset: str
    id: str
    rater: Annotated[
        str | None, Field(description="The rater whose judgments were saved (`account:42`).")
    ] = None
    annotation_ids: Annotated[
        list[str] | None, Field(description="The annotation ids in the order of the request.")
    ] = None
    commit_seq: Annotated[
        int | None,
        Field(description="The graph commit of the last write; absent when nothing changed."),
    ] = None
    adjudication: EvalExampleAdjudication


class EvalExamplesCounts(_ExamplesModel):
    """Examples by status and split, of one examples dataset."""

    examples: int
    by_status: Annotated[
        dict[str, int],
        Field(description="`todo`, `in_progress`, `done`, `skipped`: a key for each."),
    ]
    by_split: Annotated[
        dict[str, int],
        Field(description="`train`, `val`, `test`, `holdout` and `unassigned`: a key for each."),
    ]


class EvalExamplesQueues(_ExamplesModel):
    """Counts of the label-page queues."""

    todo: Annotated[int, Field(description="Examples not `done` and not `skipped`.")]
    disagree: Annotated[
        int, Field(description="Examples with judgments that have no majority, and no owner gold yet.")
    ]
    uncertain: Annotated[int, Field(description="Examples with an annotation marked `uncertain`.")]
    audit: Annotated[int, Field(description="A random audit sample of `done` examples.")]
    proposals: Annotated[int, Field(description="Always 0 until the experiments leg.")]


class EvalExamplesAgreement(_ExamplesModel):
    """Agreement of the raters, per judged item."""

    examples_judged: Annotated[int, Field(description="Examples with at least one judgment.")]
    items: Annotated[int, Field(description="Judged items (a pair, a run).")]
    with_majority: Annotated[int, Field(description="Items with a majority (decisive or tie).")]
    share_with_majority: Annotated[
        float | None,
        Field(description="`with_majority` over `items`; absent when no item was judged."),
    ] = None
    examples_all_items_with_majority: Annotated[
        int, Field(description="Examples where every item has a majority.")
    ]
    kappa: Annotated[
        float | None,
        Field(
            description="Cohen's kappa for two raters on categorical items (preferences); absent for geometry and for other numbers of raters."
        ),
    ] = None
    judgments: Annotated[int, Field(description="Judgments in all.")]
    abstain: int
    tie: int


class EvalExamplesLabel(_ExamplesModel):
    """One label of the profile with its code and its use."""

    code: int
    name: str
    selectors: list[str]


class EvalExamplesReport(_ExamplesModel):
    """``GET /v1/evals/datasets/report``: the state of an examples dataset:
    counts, queues, agreement per judged item and the label list."""

    object: Annotated[str, Field(description="`examples_report`.")]
    dataset: str
    profile_rev: int
    counts: EvalExamplesCounts
    queues: EvalExamplesQueues
    agreement: EvalExamplesAgreement
    labels: Annotated[list[EvalExamplesLabel], Field(description="The whole label list, never cut.")]


class EvalMeasurementGroup(_ExamplesModel):
    """One group of a measurement."""

    key: Annotated[
        dict[str, str],
        Field(
            description="The value of each `group_by` key. A key that an annotation or an example has no value for is `-`."
        ),
    ]
    value: Annotated[
        float,
        Field(description="The total, in the unit of the measurement, rounded to six decimals."),
    ]
    examples: Annotated[int, Field(description="The examples that add to the group.")]
    annotations: Annotated[
        int,
        Field(
            description="The gold annotations that make the value; 0 for a sum of a property of the example itself."
        ),
    ]


class EvalMeasurementLeftOut(_ExamplesModel):
    """An example that did not add to the groups, and why."""

    example: Annotated[str, Field(description="The example's key.")]
    reason: Annotated[
        str,
        Field(
            description="`saving`, `uncalibrated`, `unreadable`, or the code of the rule that failed (`scale_ambiguous`, `scale_invalid`)."
        ),
    ]


class EvalMeasurementsAccount(_ExamplesModel):
    """What a measurement read held and what it left out."""

    examples: Annotated[int, Field(description="The examples of the dataset at the commit.")]
    measured: Annotated[int, Field(description="The `done` examples that make the groups.")]
    not_done: Annotated[
        dict[str, int],
        Field(
            description="The examples that are not `done`, by status: `todo`, `in_progress` and `skipped`, a key for each."
        ),
    ]
    saving: Annotated[
        int, Field(description="`done` examples left out because a save in parts of them is open.")
    ]
    invalid: Annotated[
        int,
        Field(
            description="`done` examples left out because their scale is ambiguous or cannot convert, or their facts could not be read."
        ),
    ]
    uncalibrated: Annotated[
        int,
        Field(
            description="Gold lengths and areas left out of the sums because no calibration holds for the shape."
        ),
    ]
    uncalibrated_examples: Annotated[
        int, Field(description="The examples that have such a shape.")
    ]
    left_out: Annotated[
        list[EvalMeasurementLeftOut],
        Field(description="At most 20 of the examples left out, with the reason."),
    ]


class EvalMeasurements(_ExamplesModel):
    """``GET /v1/evals/measurements``: one measurement of the profile over the
    completed gold of the dataset, read at one commit. Examples that are not
    ``done``, and gold shapes with no calibration, are never added: ``account``
    counts them, and ``complete`` is false when any ``done`` example or shape
    was left out."""

    object: Annotated[str, Field(description="`measurements`.")]
    dataset: str
    profile_rev: int
    measurement: Annotated[str, Field(description="The measurement's id in the profile.")]
    quantity: Annotated[str, Field(description="`count`, `length`, `area` or `sum`.")]
    group_by: Annotated[list[str], Field(description="The keys of a group, in order.")]
    labels: Annotated[
        list[str], Field(description="The labels the measurement counts; empty is every label.")
    ]
    unit: Annotated[
        str | None,
        Field(
            description="The unit of `value`; absent for a count. `px` and `px2` when the profile has no calibration unit."
        ),
    ] = None
    scaled: Annotated[
        bool, Field(description="Whether a length or an area is in a calibrated unit.")
    ]
    commit_seq: Annotated[
        int, Field(description="The graph commit every page of this measurement is read at.")
    ]
    complete: Annotated[
        bool,
        Field(description="Whether every `done` example and every gold shape is in the groups."),
    ]
    account: EvalMeasurementsAccount
    total_groups: Annotated[
        int, Field(description="The groups of the whole measurement, not of this page.")
    ]
    groups: Annotated[
        list[EvalMeasurementGroup], Field(description="A page of the groups, ordered by key.")
    ]
    has_more: bool
    next_cursor: str | None = None
    csv: Annotated[
        str | None,
        Field(description="With `format=measurements_csv`: every group as CSV text."),
    ] = None


class EvalExamplesDataset(models.EvalDataset):
    """A dataset of kind ``examples``: the dataset record read with the examples
    fields kept tolerant. ``models.EvalDataset`` has the same four fields
    (``profile``, ``profile_rev``, ``origin``, ``counts``), but it reads the origin
    kind and the counts strictly. Here an origin kind that a newer server adds is
    kept as a string. ``kind`` is ``examples``, ``item_count`` is 0 and ``items``
    is not set: read the examples with ``client.evals.examples``."""

    model_config = ConfigDict(extra="allow")

    profile: Annotated[
        dict[str, Any] | None, Field(description="The task profile of the current revision.")
    ] = None
    profile_rev: Annotated[
        int | None,
        Field(description="The revision of the profile: pass it as `expected_rev` of a profile update."),
    ] = None
    origin: EvalDatasetOrigin | None = None  # type: ignore[assignment]
    counts: Annotated[
        EvalExamplesCounts | None,
        Field(description="In a get: examples by status and split."),
    ] = None  # type: ignore[assignment]


__all__ = [
    "EvalDatasetOrigin",
    "EvalExample",
    "EvalExampleAdjudication",
    "EvalExampleAnnotation",
    "EvalExampleBody",
    "EvalExampleCommit",
    "EvalExampleDeleted",
    "EvalExampleFile",
    "EvalExampleHistory",
    "EvalExampleItemResult",
    "EvalExampleJudged",
    "EvalExampleJudgedItem",
    "EvalExampleLink",
    "EvalExampleList",
    "EvalExampleOriginKind",
    "EvalExampleOutcome",
    "EvalExampleRead",
    "EvalExampleSaveOutcome",
    "EvalExampleSaved",
    "EvalExampleSlot",
    "EvalExampleSplit",
    "EvalExampleStance",
    "EvalExampleStatus",
    "EvalExampleSummary",
    "EvalExampleTarget",
    "EvalExamplesAgreement",
    "EvalExamplesCounts",
    "EvalExamplesDataset",
    "EvalExamplesLabel",
    "EvalExamplesQueues",
    "EvalExamplesReport",
    "EvalExamplesSaved",
]
