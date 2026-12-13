"""Comparison reads of models: ``client.evals.model_table``, ``model_diff``, ``model_effects``,
``model_seeds``, ``model_progress`` and ``model_best``.

Six read-only ``GET`` routes answer "what moves the needle" for the models of a graph, both the
trained models and the models that ran outside LBB. They write nothing, hold no balance and need no
GPU::

    GET /v1/evals/models/table      one row per model, one column per test
    GET /v1/evals/models/diff       two models: what differs, and the results with their differences
    GET /v1/evals/models/effects    pairs of models that differ in one factor, and the effect on one measure
    GET /v1/evals/models/seeds      the seed group of one model and its noise bands
    GET /v1/evals/models/progress   one column over time
    GET /v1/evals/models/best       the best model of each column and what ties with it

The wire types are in ``database/crates/lbb-api/src/eval_model_compare.rs``. The contract
(``contracts/openapi.json``) holds the same types and :mod:`lbb.models` has a generated twin of each,
with the same name, once the contract lists the routes. The classes here are the tolerant reading
that the client returns, as in :mod:`lbb._examples_models`: they accept fields they do not know
(``extra="allow"``), a field that holds an enum takes a value the enum lacks as a plain string, and a
field that the server may leave out is ``None`` when it is absent. An enum member of this module
equals its plain string (``cell.kind == "scored"``); ``status`` and ``decision`` of a model are the
generated :class:`lbb.models.EvalModelStatus` and :class:`lbb.models.EvalModelDecision`, as
``get_model`` has them.

What a reader keeps in mind:

- Two kinds of results. A ``scored`` result is a number LBB computed from the predictions of a model
  (Test results). A ``reported`` result is a number the caller stated. They sit on separate columns and
  a difference never joins the two kinds.
- A column is one exact test with one scoring rule. Two results share a column, and so a difference,
  only when the test, its labels, the scorer, the label and the settings are all equal. A field a
  reported result does not state equals no other field.
- A scored result belongs to a trained model through the model's own training run. An arm that only
  names a model in its text is not joined (``scan.arms_not_joined``).
- An interval is LBB's paired interval over the same test images
  (``interval.method == "paired_bootstrap"``) or the interval the caller stated
  (``interval.method == "stated"``). With no interval, ``interval_missing`` says why and the verdict is
  ``no_paired_interval``. The client computes no difference, no interval and no verdict.
- ``scan`` says what the read looked at. With ``scan.complete`` false a bound was reached or a record
  was skipped: the figures are those of the part that was read.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from . import models

if TYPE_CHECKING:
    from ._client_base import _BaseLbbClient

#: The entry of ``GET /version``'s ``capabilities`` that says a server has all six comparison reads.
#: A server without it answers 404 to the six routes, and a 404 of ``model_diff`` or ``model_seeds``
#: also means a model the graph does not have, so check
#: :meth:`~lbb.client._EvalsNamespace.supports_model_comparison` first.
MODEL_COMPARISON_CAPABILITY = "model_comparison_reads_v1"
MODEL_COMPARISON_DIRECTION_CAPABILITY = "model_comparison_direction_v1"

#: Columns a read of the table names or shows at most.
MODEL_TABLE_COLUMNS_MAX = 50


# ---- vocabulary ----------------------------------------------------------------------------------


class EvalCompareDirection(str, Enum):
    """The caller's ranking for this read, not a stored property of the scorer."""

    higher = "higher"
    lower = "lower"  # type: ignore[assignment]  # The public enum member shadows str.lower().


class EvalResultKind(str, Enum):
    """``scored``: LBB computed it from predictions the model made. ``reported``: the caller
    stated it."""

    scored = "scored"
    reported = "reported"


class EvalCompareWarningCode(str, Enum):
    """The fixed list of warnings of a comparison."""

    different_test = "different_test"
    different_scorer = "different_scorer"
    reference_changed = "reference_changed"
    within_seed_noise = "within_seed_noise"
    single_seed = "single_seed"
    several_factors = "several_factors"
    small_test = "small_test"
    incomplete = "incomplete"
    train_test_overlap = "train_test_overlap"
    reported_only = "reported_only"
    test_settings_differ = "test_settings_differ"
    compute_differs = "compute_differs"


class EvalCompareVerdict(str, Enum):
    """What a difference can be called. ``finding``: the paired interval excludes 0, the difference is
    larger than the seed or re-run spread of the control (a band is known), and the pair differs in
    exactly one counted factor family with every counted family known. ``within_seed_noise``: the
    interval excludes 0 and the difference is not larger than the band. ``not_distinguishable``: the
    paired interval includes 0. ``unconfirmed``: the paired interval excludes 0 and LBB does not call
    it a finding: no seed or re-run spread is known for the control (a single seed), or the models
    differ in several factor families or in an unknown one, so no single cause is named.
    ``no_paired_interval``: LBB has no paired interval of its own, so the difference is no finding; a
    stated interval is shown and never used for a verdict."""

    finding = "finding"
    within_seed_noise = "within_seed_noise"
    not_distinguishable = "not_distinguishable"
    unconfirmed = "unconfirmed"
    no_paired_interval = "no_paired_interval"


class EvalIntervalMethod(str, Enum):
    """``paired_bootstrap``: LBB's paired interval over the test images. ``stated``: the caller's own
    interval."""

    paired_bootstrap = "paired_bootstrap"
    stated = "stated"


class EvalIntervalMissing(str, Enum):
    """Why a difference has no interval: ``reported`` (no interval stated against this model),
    ``not_paired`` (the two scores could not be paired), ``too_few_units`` (fewer than 10 images) or
    ``not_computed`` (the read computed its most intervals already, see ``scan.limits``)."""

    reported = "reported"
    not_paired = "not_paired"
    too_few_units = "too_few_units"
    not_computed = "not_computed"


class EvalCompareEvidenceBasis(str, Enum):
    """Where a cell's number comes from. ``same_pod_evaluation``: the predictions of the model's own
    training run, in the experiment the run recorded. ``gpu_run_arm``: a GPU run of the trained model.
    ``reported``: the caller stated it."""

    same_pod_evaluation = "same_pod_evaluation"
    gpu_run_arm = "gpu_run_arm"
    reported = "reported"


class EvalCompareGapReason(str, Enum):
    """Why a model has no cell on a column, when it is more than ``not_tested``."""

    not_tested = "not_tested"
    predictions_deleted = "predictions_deleted"
    predictions_unreadable = "predictions_unreadable"
    run_not_finished = "run_not_finished"
    run_failed = "run_failed"
    reported_only = "reported_only"


class EvalEffectBasis(str, Enum):
    """``one_factor``: the two models differ in exactly one counted family. ``declared_control``:
    ``a`` names ``b`` as its control."""

    one_factor = "one_factor"
    declared_control = "declared_control"


class EvalSeedStatus(str, Enum):
    """``group``: two or more models share the factors and differ in the seed. ``single_seed``: the
    model is the only one with its factors, so there is no seed band. ``unknown_factors``: a factor of
    the model is unknown, so no group can be formed."""

    group = "group"
    single_seed = "single_seed"
    unknown_factors = "unknown_factors"


EvalResultKindOrStr = Annotated[EvalResultKind | str, Field(union_mode="left_to_right")]
EvalCompareWarningCodeOrStr = Annotated[
    EvalCompareWarningCode | str, Field(union_mode="left_to_right")
]
EvalCompareVerdictOrStr = Annotated[EvalCompareVerdict | str, Field(union_mode="left_to_right")]
EvalIntervalMethodOrStr = Annotated[EvalIntervalMethod | str, Field(union_mode="left_to_right")]
EvalIntervalMissingOrStr = Annotated[EvalIntervalMissing | str, Field(union_mode="left_to_right")]
EvalCompareEvidenceBasisOrStr = Annotated[
    EvalCompareEvidenceBasis | str, Field(union_mode="left_to_right")
]
EvalCompareGapReasonOrStr = Annotated[
    EvalCompareGapReason | str, Field(union_mode="left_to_right")
]
EvalEffectBasisOrStr = Annotated[EvalEffectBasis | str, Field(union_mode="left_to_right")]
EvalSeedStatusOrStr = Annotated[EvalSeedStatus | str, Field(union_mode="left_to_right")]
EvalModelStatusOrStr = Annotated[models.EvalModelStatus | str, Field(union_mode="left_to_right")]
EvalModelDecisionOrStr = Annotated[
    models.EvalModelDecision | str, Field(union_mode="left_to_right")
]


class _CompareModel(BaseModel):
    """The base of the comparison types: a field of a newer server is kept."""

    model_config = ConfigDict(extra="allow")


# ---- columns and cells ---------------------------------------------------------------------------


class EvalCompareWarning(_CompareModel):
    """One warning: a code of the fixed list and a short sentence that names what differs."""

    code: EvalCompareWarningCodeOrStr
    detail: str


class EvalCompareTest(_CompareModel):
    """The test of a column."""

    name: Annotated[
        str | None,
        Field(description="What a person calls the test: a dataset's name, or the reported name."),
    ] = None
    dataset: Annotated[str | None, Field(description="The dataset of this graph (`ds_…`).")] = None
    release: Annotated[
        str | None, Field(description="A frozen dataset version (`rel_…`) a reported result names.")
    ] = None
    reference: Annotated[
        str | None,
        Field(
            description="Scored: the stamp of the labels the arm was scored against. Reported: the "
            "reference version as the caller states it; absent when it is not stated."
        ),
    ] = None
    examples: Annotated[
        int | None,
        Field(description="Scored: the images that count. Reported: the examples the caller states."),
    ] = None
    n_unit: Annotated[
        str | None, Field(description="What `examples` counts (reported only).")
    ] = None
    gold: Annotated[
        int | None,
        Field(description="The gold items of this column's label, when the source states them."),
    ] = None


class EvalCompareScorer(_CompareModel):
    """The scorer of a column."""

    name: Annotated[
        str,
        Field(description="`box_f1` for a box experiment's arm; the caller's name for a reported one."),
    ]
    version: Annotated[
        str | None,
        Field(description="`b1` for a box experiment; reported: absent when it is not stated."),
    ] = None
    params: Annotated[
        dict[str, str] | None,
        Field(description="A box experiment's matching rule (`iou`, `centre_scale`, `confidence`)."),
    ] = None


class EvalCompareColumn(_CompareModel):
    """One column: an exact test with one scoring rule. Two results are on one column only when every
    field here is equal."""

    key: Annotated[
        str, Field(description="`col_` and 24 hex characters. Stable while the column's fields are.")
    ]
    kind: EvalResultKindOrStr
    metric: Annotated[
        str,
        Field(description="`f1` for a scored column, the scorer's name for a reported one."),
    ]
    label: Annotated[str, Field(description="A label of the test, or `all`.")]
    task: Annotated[str | None, Field(description="`detect` for a scored column.")] = None
    test: EvalCompareTest
    scorer: EvalCompareScorer
    settings: Annotated[
        dict[str, str] | None,
        Field(
            description="How the test was run: the arm's params (scored) or the result's "
            "`test_settings` (reported)."
        ),
    ] = None
    models: Annotated[int, Field(description="How many models have a result on this column.")]


class EvalCompareEvidence(_CompareModel):
    """The evidence behind a cell: where the number comes from."""

    basis: EvalCompareEvidenceBasisOrStr
    experiment: Annotated[str | None, Field(description="Scored: the box experiment.")] = None
    arm: Annotated[str | None, Field(description="Scored: the arm.")] = None
    predictions: Annotated[
        str | None, Field(description="Scored: the SHA-256 of the predictions file that was scored.")
    ] = None
    at: Annotated[
        str | None,
        Field(description="Scored: when the arm was added. Reported: when it was reported."),
    ] = None
    by: Annotated[str | None, Field(description="Reported: who reported it.")] = None
    file: Annotated[
        str | None, Field(description="Reported: the File (SHA-256) the number was read from.")
    ] = None
    location: Annotated[
        str | None, Field(description="Reported: the place in the File.")
    ] = None


class EvalCompareFigures(_CompareModel):
    """The counts behind a scored value, at the experiment's confidence threshold."""

    precision: float
    recall: float
    tp: int
    fp: int
    fn: int


class EvalCompareBand(_CompareModel):
    """The spread of a metric over runs that should give one number. ``source``: ``seeds`` (the
    models of a seed group), ``reruns`` (one model tested again on the same column with other
    predictions) or ``borrowed`` (reserved: a hint from a sibling group)."""

    source: str
    n: int
    min: float
    max: float
    spread: Annotated[float, Field(description="`max - min`.")]
    mean: Annotated[float | None, Field(description="With three or more values.")] = None
    sd: float | None = None


class EvalCompareInterval(_CompareModel):
    """The interval of a difference."""

    low: float
    high: float
    method: EvalIntervalMethodOrStr
    draws: Annotated[
        int | None, Field(description="A paired interval: its draws.")
    ] = None
    units: Annotated[
        int | None, Field(description="A paired interval: the images it resampled.")
    ] = None


class EvalCompareDelta(_CompareModel):
    """The difference of two models on one column: ``value`` is ``a`` minus ``b``, and ``b`` is the
    baseline."""

    column: str
    a: str
    b: str
    a_value: float
    b_value: float
    value: float
    interval: EvalCompareInterval | None = None
    interval_missing: EvalIntervalMissingOrStr | None = None
    verdict: EvalCompareVerdictOrStr
    band: Annotated[
        EvalCompareBand | None,
        Field(
            description="The noise band the rule used: the larger of the control's seed spread and "
            "its re-run spread."
        ),
    ] = None
    warnings: list[EvalCompareWarning] | None = None


class EvalCompareCell(_CompareModel):
    """One model's result on one column. A model tested more than once on a column shows its latest
    run. The others are counted in ``runs`` and their spread is ``rerun_band``."""

    column: str
    model: str
    value: float
    figures: Annotated[
        EvalCompareFigures | None, Field(description="Scored: the counts behind `value`.")
    ] = None
    stated_ci: Annotated[
        list[float] | None,
        Field(description="Reported: the interval the caller stated of `value`. No paired interval."),
    ] = None
    overlap: Annotated[
        int | None,
        Field(description="Scored: how many of the scored images were in the model's training data."),
    ] = None
    evidence: EvalCompareEvidence
    runs: Annotated[
        int, Field(description="Distinct runs of this model on this column (distinct predictions).")
    ]
    rerun_band: EvalCompareBand | None = None
    warnings: list[EvalCompareWarning] | None = None
    vs_baseline: Annotated[
        EvalCompareDelta | None,
        Field(
            description="A table read with `baseline`: the difference to the baseline model's cell on "
            "this column. Absent for the baseline row, and when the baseline has no cell there."
        ),
    ] = None


class EvalCompareGap(_CompareModel):
    """A model with no cell on a column, when the reason is more than plain ``not_tested``."""

    column: str
    reason: EvalCompareGapReasonOrStr


# ---- models --------------------------------------------------------------------------------------


class EvalCompareBase(_CompareModel):
    """The base of a model."""

    name: str | None = None
    revision: str | None = None
    family: str | None = None
    params: int | None = None


class EvalCompareSeedGroupRef(_CompareModel):
    """The seed group a model is in: the models with the same factors but the seed."""

    key: str
    size: Annotated[int, Field(description="Models in the group, in the part this read took.")]


class EvalCompareModel(_CompareModel):
    """A model as the comparison reads name it."""

    id: str
    name: str
    source: Annotated[str, Field(description="`trained` or `external`.")]
    status: EvalModelStatusOrStr
    created: Annotated[
        str, Field(description="RFC 3339. For an imported model, when it ran.")
    ]
    record_source: str | None = None
    group: str | None = None
    tags: list[str] | None = None
    decision: EvalModelDecisionOrStr | None = None
    method: str | None = None
    base: EvalCompareBase
    seed: int | None = None
    seed_group: EvalCompareSeedGroupRef | None = None
    parent: Annotated[
        str | None, Field(description="The model this one started from or resumed (`mdl_…`).")
    ] = None
    control: Annotated[
        str | None,
        Field(description="The model this one is meant to differ from in one family (`mdl_…`)."),
    ] = None
    factor_declared: list[str] | None = None
    unknown: Annotated[
        list[str] | None,
        Field(
            description="Fields of the record that are not known: a factor listed here never equals "
            "the same factor of another model."
        ),
    ] = None
    gpu: str | None = None
    gpu_seconds: int | None = None
    cost: models.EvalModelCost | None = None
    rows: Annotated[
        int | None,
        Field(description="The rows the model trained on in all, when the data states them."),
    ] = None


# ---- the scan ------------------------------------------------------------------------------------


class EvalCompareScanCount(_CompareModel):
    """A count of what a read looked at: what the graph holds, what the read took, what it could not
    use."""

    total: int
    read: int
    skipped: int


class EvalCompareLimit(_CompareModel):
    """A bound a read reached."""

    what: Annotated[
        str,
        Field(
            description="`models`, `experiments`, `reports`, `arms`, `columns`, `intervals`, "
            "`pairs`, `points` or `time`."
        ),
    ]
    limit: int
    total: Annotated[
        int | None, Field(description="What there was beyond the limit, when it is known.")
    ] = None


class EvalCompareScan(_CompareModel):
    """What a read looked at, and what it left. ``complete`` false means a bound was reached or a
    record was skipped: the figures of the answer are then those of the part that was read."""

    complete: bool
    models: EvalCompareScanCount
    experiments: EvalCompareScanCount
    reports: EvalCompareScanCount
    arms: EvalCompareScanCount
    arms_not_joined: Annotated[
        dict[str, int] | None,
        Field(
            description="Why arms did not join a model, by reason: `no_model`, `unknown_model`, "
            "`external_model`, `no_evidence`, `conflicting_model`, `no_predictions`, `dataset_gone`."
        ),
    ] = None
    limits: list[EvalCompareLimit] | None = None


# ---- the table -----------------------------------------------------------------------------------


class EvalModelTableRow(_CompareModel):
    """A row of the table: a model, its factors and its results."""

    model: EvalCompareModel
    data: Annotated[
        list[models.EvalModelDataset] | None,
        Field(description="The datasets the model used, with weights and rows."),
    ] = None
    params: Annotated[
        dict[str, str] | None, Field(description="Only the keys of `param_columns`.")
    ] = None
    reward: list[str] | None = None
    group_key: Annotated[
        str | None, Field(description="The value the row is grouped under, in a `group_by` read.")
    ] = None
    cells: Annotated[
        list[EvalCompareCell],
        Field(description="One cell for each of the answer's columns that the model has a result on."),
    ]
    gaps: Annotated[
        list[EvalCompareGap] | None,
        Field(
            description="Columns the model has no cell on, with a reason that is more than "
            "`not_tested`. A column in neither `cells` nor `gaps` is `not_tested`."
        ),
    ] = None


class EvalModelTable(_CompareModel):
    """``GET /v1/evals/models/table``"""

    object: Annotated[str, Field(description="`eval_model_table`.")]
    columns: Annotated[
        list[EvalCompareColumn],
        Field(description="The columns shown, the ones with the most models first."),
    ]
    columns_total: Annotated[
        int, Field(description="Columns that exist for the models of the filter.")
    ]
    param_columns: Annotated[
        list[str],
        Field(description="The parameter keys whose value differs between the rows of the page."),
    ]
    group_by: str | None = None
    baseline: Annotated[
        EvalCompareModel | None,
        Field(description="The baseline model of the read, when `baseline` was given."),
    ] = None
    rows: list[EvalModelTableRow]
    total: Annotated[int, Field(description="Models that match the filter, in all.")]
    has_more: bool
    next_cursor: str | None = None
    scan: EvalCompareScan


# ---- the diff ------------------------------------------------------------------------------------


class EvalCompareChange(_CompareModel):
    """What one model has of an item of a family: the value for ``a`` and for ``b``, ``None`` when the
    model has no such item."""

    item: Annotated[
        str, Field(description="A parameter key, a dataset, `base`, `method`, a reward ref, `seed`.")
    ]
    a: str | None = None
    b: str | None = None


class EvalCompareFamily(_CompareModel):
    """One factor family of the diff of two models."""

    family: Annotated[
        str,
        Field(description="`data`, `base`, `method`, `params`, `seed`, `code`, `compute` or `parent`."),
    ]
    counted: Annotated[
        bool,
        Field(
            description="True for the five families the factor digest holds. `code`, `compute` and "
            "`parent` are shown and not counted in `several_factors`."
        ),
    ]
    differs: Annotated[
        bool | None,
        Field(description="Absent when a model does not know its value (see `unknown_for`)."),
    ] = None
    unknown_for: Annotated[
        list[str] | None, Field(description="Models whose record lists this family as unknown.")
    ] = None
    changes: Annotated[list[EvalCompareChange] | None, Field(description="The items that differ.")] = None
    same: Annotated[
        list[str] | None, Field(description="A short list of what is the same (at most 20 items).")
    ] = None


class EvalCompareResultLine(_CompareModel):
    """The two results of a model pair on one shared column, and their difference."""

    column: str
    a: EvalCompareCell
    b: EvalCompareCell
    delta: Annotated[
        EvalCompareDelta | None,
        Field(description="Absent when a warning withholds it (`warnings` says which)."),
    ] = None
    warnings: list[EvalCompareWarning] | None = None


class EvalCompareNotComparable(_CompareModel):
    """Results of the two models that cannot share a difference, with why, or a column of one side
    only. ``a`` is the column of the first model and ``b`` the column of the second; one is absent when
    the model has no result on a near column."""

    a: str | None = None
    b: str | None = None
    warnings: list[EvalCompareWarning] | None = None


class EvalModelDiff(_CompareModel):
    """``GET /v1/evals/models/diff``"""

    object: Annotated[str, Field(description="`eval_model_diff`.")]
    a: EvalCompareModel
    b: EvalCompareModel
    families: Annotated[
        list[EvalCompareFamily],
        Field(description="Every factor family: the five of the digest, then `code`, `compute`, `parent`."),
    ]
    families_differing: Annotated[
        list[str], Field(description="The counted families that differ.")
    ]
    declared_control: Annotated[
        bool,
        Field(description="True when `a` is the control of `b`, or `b` of `a`, as the author declared."),
    ]
    warnings: Annotated[
        list[EvalCompareWarning] | None,
        Field(description="The warnings of the pair: `several_factors`, `compute_differs`."),
    ] = None
    columns: Annotated[
        list[EvalCompareColumn],
        Field(description="Every column both models have a result on, scored columns first."),
    ]
    results: list[EvalCompareResultLine]
    not_comparable: list[EvalCompareNotComparable] | None = None
    only_a: Annotated[
        list[str] | None, Field(description="The columns only `a` has a result on.")
    ] = None
    only_b: Annotated[
        list[str] | None, Field(description="The columns only `b` has a result on.")
    ] = None
    scan: EvalCompareScan


# ---- effects -------------------------------------------------------------------------------------


class EvalEffectPair(_CompareModel):
    """One pair of models and the effect of the factor that differs."""

    basis: EvalEffectBasisOrStr
    families: Annotated[
        list[str],
        Field(description="The counted families that differ (one for `one_factor`)."),
    ]
    a: Annotated[
        str,
        Field(
            description="The newer model of a `one_factor` pair; of a `declared_control` pair, the "
            "model that names the control."
        ),
    ]
    b: str
    delta: EvalCompareDelta
    warnings: Annotated[
        list[EvalCompareWarning] | None,
        Field(
            description="The warnings of the pair itself (`several_factors`, `compute_differs`). The "
            "warnings of the difference are in `delta`."
        ),
    ] = None


class EvalEffectGroup(_CompareModel):
    """Pairs in server order: smallest signed difference first for ``lower``, largest otherwise."""

    family: Annotated[
        str,
        Field(
            description="`data`, `base`, `method`, `params` or `seed`; a `declared_control` pair that "
            "differs in several families is in `several`, and one that differs in none is in `none`."
        ),
    ]
    pairs: list[EvalEffectPair]


class EvalModelEffects(_CompareModel):
    """``GET /v1/evals/models/effects``"""

    object: Annotated[str, Field(description="`eval_model_effects`.")]
    direction: EvalCompareDirection | None = None
    columns: list[EvalCompareColumn]
    models: Annotated[list[EvalCompareModel], Field(description="The models the pairs name.")]
    groups: list[EvalEffectGroup]
    pairs_total: Annotated[
        int, Field(description="Pairs that matched, in all, before the bound on listed pairs.")
    ]
    scan: EvalCompareScan


# ---- seeds ---------------------------------------------------------------------------------------


class EvalSeedValue(_CompareModel):
    """One model's value in a band."""

    model: str
    value: float


class EvalSeedBand(_CompareModel):
    """The noise band of a seed group on one column."""

    column: str
    seeds: Annotated[
        EvalCompareBand | None,
        Field(description="The band over the group's models, when two or more have a cell."),
    ] = None
    reruns: Annotated[
        EvalCompareBand | None,
        Field(description="The widest re-run band of a model of the group on this column."),
    ] = None
    values: Annotated[
        list[EvalSeedValue],
        Field(description="The value of each model of the group that has a cell, in `members` order."),
    ]


class EvalModelSeeds(_CompareModel):
    """``GET /v1/evals/models/seeds``"""

    object: Annotated[str, Field(description="`eval_model_seeds`.")]
    status: EvalSeedStatusOrStr
    model: Annotated[EvalCompareModel, Field(description="The model that was asked for.")]
    members: Annotated[
        list[EvalCompareModel],
        Field(description="The group's models, the model that was asked for included, oldest first."),
    ]
    columns: list[EvalCompareColumn]
    bands: list[EvalSeedBand]
    warnings: list[EvalCompareWarning] | None = None
    scan: EvalCompareScan


# ---- progress ------------------------------------------------------------------------------------


class EvalProgressPoint(_CompareModel):
    """One model on the progress of a column."""

    model: str
    name: str
    at: Annotated[str, Field(description="The model's creation time, RFC 3339.")]
    value: float
    color: Annotated[
        str,
        Field(description="The colour key of the point: its method or base family, or `other`."),
    ]
    decision: EvalModelDecisionOrStr | None = None
    best_so_far: Annotated[bool, Field(description="The point sets a new best.")]
    kind: EvalResultKindOrStr
    warnings: list[EvalCompareWarning] | None = None


class EvalModelProgressSeries(_CompareModel):
    """``GET /v1/evals/models/progress``"""

    object: Annotated[str, Field(description="`eval_model_progress`.")]
    direction: EvalCompareDirection | None = None
    column: EvalCompareColumn
    color_by: Annotated[str, Field(description="`method` or `base_family`.")]
    colors: Annotated[
        list[str], Field(description="The colour keys that points use: at most five, then `other`.")
    ]
    points: Annotated[
        list[EvalProgressPoint],
        Field(description="Oldest first. A model with more than one run on the column shows its latest."),
    ]
    scan: EvalCompareScan


# ---- best ----------------------------------------------------------------------------------------


class EvalBestTie(_CompareModel):
    """A model that ties with the best one on a column, or has no interval to it. ``delta`` is the
    best minus this model's value."""

    model: str
    value: float
    delta: EvalCompareDelta


class EvalBestEntry(_CompareModel):
    """The best model of one column."""

    column: str
    best: EvalCompareCell
    candidates: Annotated[
        int, Field(description="Models with a result on the column, the best one included.")
    ]
    tied: Annotated[
        list[EvalBestTie] | None,
        Field(
            description="Models whose difference to the best has an interval that includes 0 "
            "(paired by LBB, or stated by the caller)."
        ),
    ] = None
    unresolved: Annotated[
        list[EvalBestTie] | None,
        Field(
            description="Models with no difference interval to the best one: LBB cannot say they are "
            "behind it."
        ),
    ] = None


class EvalModelBest(_CompareModel):
    """``GET /v1/evals/models/best``"""

    object: Annotated[str, Field(description="`eval_model_best`.")]
    direction: EvalCompareDirection | None = None
    columns: list[EvalCompareColumn]
    models: list[EvalCompareModel]
    best: list[EvalBestEntry]
    scan: EvalCompareScan


# ---- what a call takes ---------------------------------------------------------------------------

ModelSource = Literal["trained", "external"]
ModelDecisionFilter = Literal["keep", "drop", "park", "none"]
ModelGroupBy = str
"""``group``, ``base_family``, ``method`` or ``param:<key>``."""
ModelSort = Literal["created_desc", "created_asc", "name"]
ModelEffectFamily = Literal["data", "base", "method", "params", "seed"]
ModelColorBy = Literal["method", "base_family"]
ModelDirection = Literal["higher", "lower"] | EvalCompareDirection
ResultKind = Literal["scored", "reported"]


def _drop_none(params: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if value is not None}


def _name(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required: a model, by id (mdl_…) or name")
    return value


def _column_keys(column: str | Sequence[str] | None) -> str | None:
    if column is None:
        return None
    keys = [column] if isinstance(column, str) else list(column)
    if len(keys) > MODEL_TABLE_COLUMNS_MAX:
        raise ValueError(
            f"column names at most {MODEL_TABLE_COLUMNS_MAX} columns, not {len(keys)}"
        )
    return ",".join(keys) or None


def table_params(
    *,
    source: str | None,
    status: str | None,
    method: str | None,
    base_family: str | None,
    tag: str | None,
    decision: str | None,
    group: str | None,
    used: str | None,
    created_from: str | None,
    created_to: str | None,
    param: str | None,
    baseline: str | None,
    column: str | Sequence[str] | None,
    columns: int | None,
    kind: str | None,
    group_by: str | None,
    sort: str | None,
    limit: int | None,
    cursor: str | None,
) -> dict[str, Any]:
    """The query of ``GET /v1/evals/models/table``: what is set, as the route names it."""
    return _drop_none(
        {
            "source": source,
            "status": status,
            "method": method,
            "base_family": base_family,
            "tag": tag,
            "decision": decision,
            "group": group,
            "used": used,
            "created_from": created_from,
            "created_to": created_to,
            "param": param,
            "baseline": baseline,
            "column": _column_keys(column),
            "columns": columns,
            "kind": kind,
            "group_by": group_by,
            "sort": sort,
            "limit": limit,
            "cursor": cursor,
        }
    )


def selector_params(
    *,
    column: str | None,
    metric: str | None,
    label: str | None,
    test: str | None,
    kind: str | None,
) -> dict[str, Any]:
    """The column selector of the reads that take one: ``column``, or ``metric``, ``label``,
    ``test`` and ``kind``, all exact."""
    return _drop_none(
        {"column": column, "metric": metric, "label": label, "test": test, "kind": kind}
    )


def _ranked_params(direction: ModelDirection | None, params: dict[str, Any]) -> dict[str, Any]:
    if direction is None:
        return params
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be higher or lower")
    key = params.get("column")
    if (
        not isinstance(key, str)
        or not re.fullmatch(r"col_[0-9a-fA-F]{24}", key)
        or params.get("kind", "reported") != "reported"
    ):
        raise ValueError("direction requires one exact reported column key")
    return {**params, "direction": EvalCompareDirection(direction).value}


def _check_ranking(
    answer: EvalModelEffects | EvalModelProgressSeries | EvalModelBest, params: dict[str, Any]
) -> None:
    # Old servers can ignore query parameters. Check every answer, even an empty or partial read.
    if answer.direction != params["direction"]:
        raise ValueError(f"Server did not acknowledge direction={params['direction']}")
    columns = [answer.column] if isinstance(answer, EvalModelProgressSeries) else answer.columns
    if len(columns) > 1 or any(c.key != params["column"] or c.kind != "reported" for c in columns):
        raise ValueError("Server ranked a different or non-reported column")


class _ModelComparisonReads:
    """The six reads. Each returns the model of its route; on the async client the call returns an
    awaitable of it."""

    _client: _BaseLbbClient

    def _require_comparison_direction(self) -> None:
        # Both checks use the same per-client GET /version response.
        self._client._require_capability(MODEL_COMPARISON_CAPABILITY)
        self._client._require_capability(MODEL_COMPARISON_DIRECTION_CAPABILITY)

    def _ranked_read(self, params: dict[str, Any], read: Callable[[], Any]) -> Any:
        # The async namespace overrides this to await both the gate and the parsed answer.
        if "direction" not in params:
            return read()
        self._require_comparison_direction()
        answer = read()
        _check_ranking(answer, params)
        return answer

    def model_table(
        self,
        *,
        source: ModelSource | None = None,
        status: str | None = None,
        method: str | None = None,
        base_family: str | None = None,
        tag: str | None = None,
        decision: ModelDecisionFilter | None = None,
        group: str | None = None,
        used: str | None = None,
        created_from: str | None = None,
        created_to: str | None = None,
        param: str | None = None,
        baseline: str | None = None,
        column: str | Sequence[str] | None = None,
        columns: int | None = None,
        kind: ResultKind | None = None,
        group_by: ModelGroupBy | None = None,
        sort: ModelSort | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> EvalModelTable:
        """The models of the graph, one row each, with one column for each test
        (``GET /v1/evals/models/table``). A column is one exact test with one scoring rule, and a
        ``scored`` column (Test results LBB computed from the predictions a model made) and a
        ``reported`` column (numbers the caller stated) are separate columns. A cell is a model's
        result on a column: ``value``, the ``evidence`` it comes from, ``runs`` and ``warnings``. A
        model with no cell on a column is ``not_tested`` unless its ``gaps`` give a reason. With
        ``baseline`` (a model, by id or name) every cell also has ``vs_baseline``, its difference to
        the baseline's cell on the same column.

        Filters: ``source`` (``trained`` or ``external``), ``status``, ``method``, ``base_family``,
        ``tag``, ``decision`` (``keep``, ``drop``, ``park`` or ``none``), ``group``, ``used`` (a
        dataset ``ds_…`` or dataset version ``rel_…`` the model trained on), ``created_from`` and
        ``created_to`` (RFC 3339 or ``YYYY-MM-DD``) and ``param`` (``key=value``). ``column`` (a key,
        or at most 50 keys: more is a ``ValueError``) or ``columns`` (how many, 1 to 50, default 20)
        and ``kind`` choose the columns. ``group_by`` (``group``, ``base_family``, ``method`` or
        ``param:<key>``) and ``sort`` (``created_desc``, ``created_asc`` or ``name``) order the rows;
        ``limit`` (1 to 100, default 50) and ``cursor`` page them, newest first.

        Read ``scan`` before you read the figures as whole: with ``scan.complete`` false a bound was
        reached or a record was skipped, and the answer holds the part that was read. Needs the
        capability ``model_comparison_reads_v1`` (see :meth:`supports_model_comparison`)."""
        return cast(
            EvalModelTable,
            self._client._model_request(
                EvalModelTable,
                "GET",
                "/v1/evals/models/table",
                params=table_params(
                    source=source,
                    status=status,
                    method=method,
                    base_family=base_family,
                    tag=tag,
                    decision=decision,
                    group=group,
                    used=used,
                    created_from=created_from,
                    created_to=created_to,
                    param=param,
                    baseline=baseline,
                    column=column,
                    columns=columns,
                    kind=kind,
                    group_by=group_by,
                    sort=sort,
                    limit=limit,
                    cursor=cursor,
                ),
            ),
        )

    def model_diff(self, a: str, b: str) -> EvalModelDiff:
        """The difference of two models (``GET /v1/evals/models/diff``), by id or name; ``a`` minus
        ``b``, and ``b`` is the baseline. It lists every factor family (data, base, method,
        parameters, seed, code, compute and the parent) with what differs, the warnings of the pair
        (``several_factors``, ``compute_differs``), and each column both models have a result on with
        its difference (``results``). A result whose warning withholds the difference has no
        ``delta``; results that cannot share a difference are in ``not_comparable``, and the columns
        of one model only in ``only_a`` and ``only_b``. A difference has an interval only when LBB
        computed one over the same test images or the caller stated one; else ``interval_missing``
        says why and the verdict is ``no_paired_interval``. ``404`` for a model the graph does not
        have."""
        return cast(
            EvalModelDiff,
            self._client._model_request(
                EvalModelDiff,
                "GET",
                "/v1/evals/models/diff",
                params={"a": _name(a, "a"), "b": _name(b, "b")},
            ),
        )

    def model_effects(
        self,
        *,
        column: str | None = None,
        metric: str | None = None,
        label: str | None = None,
        test: str | None = None,
        kind: ResultKind | None = None,
        direction: ModelDirection | None = None,
        family: ModelEffectFamily | None = None,
        limit: int | None = None,
    ) -> EvalModelEffects:
        """Pairs of models that differ in one factor, with the effect on one measure
        (``GET /v1/evals/models/effects``). Choose the measure with ``column``, or with ``metric``,
        ``label``, ``test`` and ``kind``. A pair is two models that differ in exactly one of data,
        base, method, parameters or seed with everything else equal and known, or a model and its
        declared control. ``groups`` holds pairs of each family, largest signed difference first
        (``limit`` pairs, 1 to 200, default 50; ``pairs_total`` counts all). With ``direction``,
        specify one reported ``column`` by key; ``lower`` keeps the smallest differences first
        without changing the sign of a value, delta or interval. The verdict of each
        difference follows the noise rule: a ``finding`` needs an interval that excludes 0 and a
        difference larger than the seed or re-run spread of the control. The read never fits a model
        across runs."""
        params = _ranked_params(
            direction, selector_params(column=column, metric=metric, label=label, test=test, kind=kind)
        )
        params.update(_drop_none({"family": family, "limit": limit}))
        return cast(
            EvalModelEffects,
            self._ranked_read(
                params,
                lambda: self._client._model_request(
                    EvalModelEffects, "GET", "/v1/evals/models/effects", params=params
                ),
            ),
        )

    def model_seeds(
        self,
        model_id: str,
        *,
        column: str | None = None,
        metric: str | None = None,
        label: str | None = None,
        test: str | None = None,
        kind: ResultKind | None = None,
    ) -> EvalModelSeeds:
        """The seed group of a model, by id or name (``GET /v1/evals/models/seeds``): the models with
        the same data, base, method, reward and parameters, and another seed. For each column the
        group has results on, ``bands`` holds the spread over seeds (``seeds``) and over re-runs
        (``reruns``). ``status`` is ``group``, ``single_seed`` (no other model shares the factors: no
        band) or ``unknown_factors`` (a factor of the model is unknown: no group). Narrow the columns
        with ``column``, or ``metric``, ``label``, ``test`` and ``kind``. ``404`` for a model the
        graph does not have."""
        return cast(
            EvalModelSeeds,
            self._client._model_request(
                EvalModelSeeds,
                "GET",
                "/v1/evals/models/seeds",
                params={
                    "id": _name(model_id, "model_id"),
                    **selector_params(column=column, metric=metric, label=label, test=test, kind=kind),
                },
            ),
        )

    def model_progress(
        self,
        *,
        column: str | None = None,
        metric: str | None = None,
        label: str | None = None,
        test: str | None = None,
        kind: ResultKind | None = None,
        direction: ModelDirection | None = None,
        color_by: ModelColorBy | None = None,
    ) -> EvalModelProgressSeries:
        """One column over time (``GET /v1/evals/models/progress``): a point for each model at its
        creation time, oldest first, with ``best_so_far`` on the points that set a new best, the
        model's ``decision``, and a colour key by ``method`` (default) or ``base_family``
        (``color_by``). The selector must name exactly one column (``column``, or ``metric``,
        ``label``, ``test`` and ``kind``): ``400`` otherwise, with the candidate column keys in the
        message. With ``direction``, specify one reported ``column`` by key; ``lower`` marks
        strictly lower records instead of higher ones."""
        params = _ranked_params(
            direction, selector_params(column=column, metric=metric, label=label, test=test, kind=kind)
        )
        params.update(_drop_none({"color_by": color_by}))
        return cast(
            EvalModelProgressSeries,
            self._ranked_read(
                params,
                lambda: self._client._model_request(
                    EvalModelProgressSeries, "GET", "/v1/evals/models/progress", params=params
                ),
            ),
        )

    def model_best(
        self,
        *,
        column: str | None = None,
        metric: str | None = None,
        label: str | None = None,
        test: str | None = None,
        kind: ResultKind | None = None,
        direction: ModelDirection | None = None,
    ) -> EvalModelBest:
        """The best model of each column and the models that tie with it
        (``GET /v1/evals/models/best``). A model is ``tied`` when its difference to the best has an
        interval that includes 0, paired by LBB or stated by the caller. A model with no interval to
        the best is ``unresolved``: LBB cannot say it is behind. A model whose interval excludes 0 is
        in neither list. Narrow the columns with ``column``, or ``metric``, ``label``, ``test`` and
        ``kind``. With ``direction``, specify one reported ``column`` by key; ``lower`` selects the
        lowest value. A rank alone is not evidence of superiority."""
        params = _ranked_params(
            direction, selector_params(column=column, metric=metric, label=label, test=test, kind=kind)
        )
        return cast(
            EvalModelBest,
            self._ranked_read(
                params,
                lambda: self._client._model_request(
                    EvalModelBest, "GET", "/v1/evals/models/best", params=params
                ),
            ),
        )
