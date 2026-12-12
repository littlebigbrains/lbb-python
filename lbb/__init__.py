"""Python SDK for little big brain.

The HTTP client (:class:`LbbClient`, :class:`AsyncLbbClient`) is the primary
integration path. The legacy :class:`LbbLocalClient` shells out to
``lbb-testctl`` for local tests/notebooks and lives in :mod:`lbb.local`.
Generated request/response types are in :mod:`lbb.models`; selected client
methods also expose ``*_model`` and ``*_page`` helpers for validated Pydantic
responses. The answer types of the examples routes (``client.evals.examples``)
are written by hand until the contract holds them: import them from :mod:`lbb`.
"""

from ._catalog import CatalogUsageProfile
from ._examples_models import (
    EvalDatasetOrigin,
    EvalExample,
    EvalExampleAdjudication,
    EvalExampleAnnotation,
    EvalExampleBody,
    EvalExampleCommit,
    EvalExampleDeleted,
    EvalExampleFile,
    EvalExampleHistory,
    EvalExampleItemResult,
    EvalExampleJudged,
    EvalExampleJudgedItem,
    EvalExampleLink,
    EvalExampleList,
    EvalExampleOriginKind,
    EvalExampleOutcome,
    EvalExampleRead,
    EvalExamplesAgreement,
    EvalExampleSaved,
    EvalExampleSaveOutcome,
    EvalExamplesCounts,
    EvalExamplesDataset,
    EvalExamplesLabel,
    EvalExampleSlot,
    EvalExampleSplit,
    EvalExamplesQueues,
    EvalExamplesReport,
    EvalExamplesSaved,
    EvalExampleStance,
    EvalExampleStatus,
    EvalExampleSummary,
    EvalExampleTarget,
)
from ._hash import stable_hash_hex
from ._version import __version__ as __version__
from ._workflow_execution import AsyncWorkflowTurnReader, WorkflowExecutionError, WorkflowTurnReader
from .client import (
    RESET,
    AsyncLbbClient,
    LbbCapabilityError,
    LbbClient,
    LbbError,
    LbbRecordCommitOutcomeError,
    ListPage,
    QueryAskResult,
    QueryAskStreamEvent,
    RawLbbResponse,
    RequestOptions,
    RetryEvent,
    SparqlResults,
)
from .entities import entity_id_from_iri, entity_ref
from .local import LbbCommandError, LbbLocalClient, LbbLocalSearchRetiredError
from .model_run import AsyncModelRun, ModelRun, sync_model_journal, sync_model_journal_async

__all__ = [
    "LbbClient",
    "CatalogUsageProfile",
    "WorkflowTurnReader",
    "AsyncWorkflowTurnReader",
    "WorkflowExecutionError",
    "AsyncLbbClient",
    "LbbError",
    "LbbCapabilityError",
    "LbbRecordCommitOutcomeError",
    "ListPage",
    "RawLbbResponse",
    "RequestOptions",
    "RetryEvent",
    "SparqlResults",
    "QueryAskResult",
    "QueryAskStreamEvent",
    "RESET",
    "entity_ref",
    "entity_id_from_iri",
    "stable_hash_hex",
    "ModelRun",
    "AsyncModelRun",
    "sync_model_journal",
    "sync_model_journal_async",
    "LbbLocalClient",
    "LbbCommandError",
    "LbbLocalSearchRetiredError",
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
