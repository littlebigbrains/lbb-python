"""Asynchronous transport for the little big brain Python SDK."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import httpx
from pydantic import BaseModel

from . import models
from . import models as _models  # for a function whose `models` names the models a test runs
from ._catalog import AccessNamespace, CatalogNamespace
from ._client_base import (
    _ASK_STREAM_ENDED,
    _EVAL_EXPERIMENT_WAIT_TIMEOUT,
    _UPLOAD_CHUNK_BYTES,
    _WORKFLOW_TEST_WAIT_TIMEOUT,
    DEFAULT_BASE_URL,
    DEFAULT_COMMIT_WAIT_MS,
    DEFAULT_INTEGRATIONS_URL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BUDGET_MS,
    DEFAULT_TIMEOUT,
    REVIEWS_DETAIL_PATH,
    Body,
    LbbCapabilityError,
    LbbError,
    ListPage,
    ModelT,
    QueryAskResult,
    QueryAskStreamEvent,
    RawLbbResponse,
    RequestOptions,
    RetryEvent,
    RowT,
    SparqlResults,
    TrialCandidate,
    _ask_body,
    _ask_stream_event,
    _BaseLbbClient,
    _body_marks_terminal,
    _ChecksNamespace,
    _coco_download_plan,
    _commit_in_progress_delay_seconds,
    _ComputeNamespace,
    _discard_download,
    _earlier_params,
    _EarlierList,
    _EmbeddingsNamespace,
    _EntityNamespace,
    _ErasuresNamespace,
    _error_body_field,
    _eval_dataset,
    _eval_experiment_open,
    _eval_experiment_timeout,
    _EvalBoxExperimentsNamespace,
    _EvalDatasetsNamespace,
    _EvalExamplesNamespace,
    _EvalExperimentsNamespace,
    _EvalsNamespace,
    _FactsNamespace,
    _file_head,
    _FilesNamespace,
    _GraphNamespace,
    _InstructionsNamespace,
    _is_commit_in_progress,
    _is_earlier_list,
    _jittered_backoff,
    _list_envelope,
    _mark_transport_failure,
    _missing_route,
    _ModelCalibrationNamespace,
    _ModelChoicesNamespace,
    _ModelSharesNamespace,
    _ModelSwitchesNamespace,
    _ModelTrialsNamespace,
    _NamedWorkflowsNamespace,
    _OntologyBasesNamespace,
    _OntologyNamespace,
    _OntologyStartersNamespace,
    _open_download,
    _parse_model,
    _publication_reached,
    _QueryNamespace,
    _raw_response,
    _retries_status,
    _retries_transport_error,
    _retry_allowed,
    _retry_delay_seconds,
    _retryable,
    _ReviewsNamespace,
    _SchemaNamespace,
    _sse_decoder,
    _SseParser,
    _StarterWorkflowMethods,
    _Step,
    _trial_settled,
    _trial_timeout,
    _workflow_test_open,
    _workflow_test_timeout,
    _WorkflowTestsNamespace,
    _write_coco_download,
)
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
    EvalExampleSummary,
    EvalMeasurements,
)
from ._ordinary_import import AsyncEvalOrdinaryImportPreview, _ordinary_window
from ._records import RecordsNamespace
from ._review_imports import (
    EvalImportPreview,
    EvalSyntheticRoutesImported,
    _synthetic_routes,
)
from ._versions import (
    EvalExamplesImported,
    _AsyncEvalRightsNamespace,
    _AsyncEvalVersionsNamespace,
)
from ._workflow_execution import AsyncWorkflowTurnReader
from .bases import StarterTerms, base_terms

if TYPE_CHECKING:
    from .workflows._handles import WorkflowNamespace
from .integrations import (
    _DEFAULT,
    IntegrationAcceptResult,
    IntegrationConnectionAnswer,
    IntegrationConnectorsAnswer,
    IntegrationConnectSessionAnswer,
    IntegrationConnectSessionCreateAnswer,
    IntegrationCreateAnswer,
    IntegrationDeleteAnswer,
    IntegrationEraseAnswer,
    IntegrationListAnswer,
    IntegrationProviderAppsAnswer,
    IntegrationRefAnswer,
    IntegrationsNamespace,
    IntegrationStatusAnswer,
    IntegrationSyncAnswer,
    _accept_request,
    _Default,
    _queues_sync,
    _sync_after_request,
)
from .model_comparison import (
    MODEL_COMPARISON_CAPABILITY,
    MODEL_COMPARISON_DIRECTION_CAPABILITY,
    EvalModelBest,
    EvalModelDiff,
    EvalModelEffects,
    EvalModelProgressSeries,
    EvalModelSeeds,
    EvalModelTable,
    ModelColorBy,
    ModelDecisionFilter,
    ModelDirection,
    ModelEffectFamily,
    ModelGroupBy,
    ModelSort,
    ModelSource,
    ResultKind,
    _check_ranking,
)
from .model_run import AsyncModelRun
from .sandboxes import _AsyncSandboxes

AsyncImportItem = Mapping[str, Any] | str | bytes
AsyncImportSource = (
    AsyncIterable[AsyncImportItem] | Iterable[AsyncImportItem] | str | bytes
)


def _import_bytes(line: AsyncImportItem) -> bytes:
    if isinstance(line, bytes):
        encoded = line
    elif isinstance(line, str):
        encoded = line.encode()
    else:
        encoded = json.dumps(line, separators=(",", ":")).encode()
    return encoded if encoded.endswith(b"\n") else encoded + b"\n"


async def _aiter_import_ndjson(lines: AsyncImportSource) -> AsyncIterator[bytes]:
    if isinstance(lines, (str, bytes)):
        yield _import_bytes(lines)
    elif isinstance(lines, AsyncIterable):
        async for line in lines:
            yield _import_bytes(line)
    else:
        for line in lines:
            yield _import_bytes(line)


class _AsyncOntologyStartersNamespace(_OntologyStartersNamespace):
    async def list(self) -> models.OntologyStarterList:
        return cast(models.OntologyStarterList, await super().list())

    async def get(
        self, starter: str, *, version: str | None = None
    ) -> models.OntologyStarterDetail:
        return cast(
            models.OntologyStarterDetail,
            await super().get(starter, version=version),
        )

    async def apply(
        self,
        starter: str,
        *,
        dry_run: bool = False,
        expected_ontology_version: int | None = None,
        version: str | None = None,
    ) -> models.OntologyStarterApplyResponse:
        return cast(
            models.OntologyStarterApplyResponse,
            await super().apply(
                starter,
                dry_run=dry_run,
                expected_ontology_version=expected_ontology_version,
                version=version,
            ),
        )

    async def update(
        self, starter: str, *, version: str | None = None
    ) -> models.OntologyStarterUpdateResponse:
        return cast(
            models.OntologyStarterUpdateResponse,
            await super().update(starter, version=version),
        )


class _AsyncOntologyBasesNamespace(_OntologyBasesNamespace):
    async def store(
        self, document: models.OntologyStarterDocument | Mapping[str, Any]
    ) -> models.OntologyBaseStoreResponse:
        return cast(models.OntologyBaseStoreResponse, await super().store(document))

    async def list(self) -> models.OntologyBaseList:
        return cast(models.OntologyBaseList, await super().list())

    async def get(
        self, base: str, *, version: str | None = None
    ) -> models.OntologyBaseDetail:
        return cast(
            models.OntologyBaseDetail,
            await super().get(base, version=version),
        )

    async def terms(self, base: str, *, version: str | None = None) -> StarterTerms:
        return base_terms((await self.get(base, version=version)).document)


class _AsyncOntologyNamespace(_OntologyNamespace):
    starters: _AsyncOntologyStartersNamespace
    bases: _AsyncOntologyBasesNamespace

    def __init__(self, client: _BaseLbbClient, graph: str | None = None) -> None:
        super().__init__(client, graph)
        self.starters = _AsyncOntologyStartersNamespace(client, graph)
        self.bases = _AsyncOntologyBasesNamespace(client, graph)

    async def view(
        self, *, counts: bool = False, options: RequestOptions | None = None
    ) -> models.OntologyView:
        return cast(
            models.OntologyView, await super().view(counts=counts, options=options)
        )

    async def conformance(
        self,
        *,
        consistency: str | None = None,
        options: RequestOptions | None = None,
    ) -> models.SchemaAuditReport:
        return cast(
            models.SchemaAuditReport,
            await super().conformance(consistency=consistency, options=options),
        )

    async def search(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> models.OntologySearchResponse:
        return cast(
            models.OntologySearchResponse,
            await super().search(body, options=options),
        )

    async def resolve(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> models.OntologyResolveResponse:
        return cast(
            models.OntologyResolveResponse,
            await super().resolve(body, options=options),
        )

    async def fit_text(
        self,
        body: Body,
        *,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> models.FitTextResponse:
        return cast(
            models.FitTextResponse,
            await super().fit_text(body, idempotency_key=idempotency_key, options=options),
        )

    async def define(self, body: Body) -> models.OntologyDefineResponse:
        return cast(models.OntologyDefineResponse, await super().define(body))

    async def evolve(
        self, body: Body, *, dry_run: bool = False
    ) -> models.OntologyEvolveResponse:
        return cast(
            models.OntologyEvolveResponse,
            await super().evolve(body, dry_run=dry_run),
        )

    async def draft_create(self, body: Body) -> models.OntologyDraft:
        return cast(models.OntologyDraft, await super().draft_create(body))

    async def draft_get(self, draft_id: str) -> models.OntologyDraft:
        return cast(models.OntologyDraft, await super().draft_get(draft_id))

    async def draft_validate(self, draft_id: str) -> models.OntologyDraft:
        return cast(models.OntologyDraft, await super().draft_validate(draft_id))

    async def draft_promote(
        self, draft_id: str, *, idempotency_key: str | None = None
    ) -> models.OntologyDraft:
        return cast(
            models.OntologyDraft,
            await super().draft_promote(draft_id, idempotency_key=idempotency_key),
        )

    async def draft_reject(self, draft_id: str, reason: str) -> models.OntologyDraft:
        return cast(
            models.OntologyDraft,
            await super().draft_reject(draft_id, reason),
        )

    async def suggestions(
        self,
        *,
        status: str | None = None,
        origin_kind: str | None = None,
        origin_id: str | None = None,
        anchor: str | None = None,
        key: str | None = None,
        limit: int | None = None,
    ) -> models.OntologyChangeSuggestionList:
        return cast(
            models.OntologyChangeSuggestionList,
            await super().suggestions(
                status=status,
                origin_kind=origin_kind,
                origin_id=origin_id,
                anchor=anchor,
                key=key,
                limit=limit,
            ),
        )

    async def suggestion_patterns(
        self,
        *,
        status: str | None = None,
        origin_id: str | None = None,
        kind: str | None = None,
    ) -> models.OntologySuggestionPatternList:
        return cast(
            models.OntologySuggestionPatternList,
            await super().suggestion_patterns(
                status=status, origin_id=origin_id, kind=kind
            ),
        )

    async def suggestions_accept_batch(
        self, body: Body
    ) -> models.OntologySuggestionBatchResponse:
        return cast(
            models.OntologySuggestionBatchResponse,
            await super().suggestions_accept_batch(body),
        )

    async def suggestions_dismiss_batch(
        self, body: Body
    ) -> models.OntologySuggestionBatchResponse:
        return cast(
            models.OntologySuggestionBatchResponse,
            await super().suggestions_dismiss_batch(body),
        )

    async def suggestion_get(
        self, suggestion_id: str
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().suggestion_get(suggestion_id),
        )

    async def suggestion_create(self, body: Body) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion, await super().suggestion_create(body)
        )

    async def suggestion_validate(
        self, suggestion_id: str
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().suggestion_validate(suggestion_id),
        )

    async def suggestion_accept(
        self, suggestion_id: str, body: Body | None = None
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().suggestion_accept(suggestion_id, body),
        )

    async def suggestion_dismiss(
        self, suggestion_id: str, reason: str, *, author: str | None = None
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().suggestion_dismiss(suggestion_id, reason, author=author),
        )

    async def suggestion_supersede(
        self, suggestion_id: str, reason: str, *, author: str | None = None
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().suggestion_supersede(suggestion_id, reason, author=author),
        )

    async def suggestion_comment(
        self, suggestion_id: str, text: str, *, author: str | None = None
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().suggestion_comment(suggestion_id, text, author=author),
        )


class _AsyncQueryNamespace(_QueryNamespace):
    async def structured(
        self,
        body: Body,
        *,
        consistency: str | None = None,
        min_indexed_seq: int | None = None,
        options: RequestOptions | None = None,
    ) -> models.SparqlSelectResponse:
        return cast(
            models.SparqlSelectResponse,
            await super().structured(
                body,
                consistency=consistency,
                min_indexed_seq=min_indexed_seq,
                options=options,
            ),
        )

    async def sparql(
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
    ) -> SparqlResults:
        return cast(
            SparqlResults,
            await super().sparql(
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
            ),
        )

    async def ask(
        self,
        question: str,
        *,
        context: str | None = None,
        route: str | models.QueryRoute | None = None,
        mode: str | models.QueryRewriteMode | None = None,
        limit: int | None = None,
        as_of_commit_seq: int | None = None,
        today: str | None = None,
        include_grounding: bool | None = None,
        anchor: Sequence[str] | None = None,
        timeline: Sequence[Mapping[str, Any] | models.QueryRewriteTimelinePoint] | None = None,
        instructions: Mapping[str, str] | None = None,
        consistency: str | None = None,
        options: RequestOptions | None = None,
    ) -> QueryAskResult:
        """Async :meth:`LbbClient.query.ask`: answer a question about the
        graph in plain words (``POST /v1/query/ask``). ``mode="route"``
        returns only the kind of question. A failed call is not retried
        unless ``options={"retry": True}``."""
        response = await self._ask_response(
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
            consistency=consistency,
            options=options,
        )
        return QueryAskResult.from_response(response)

    def ask_stream(
        self,
        question: str,
        *,
        context: str | None = None,
        route: str | models.QueryRoute | None = None,
        mode: str | models.QueryRewriteMode | None = None,
        limit: int | None = None,
        as_of_commit_seq: int | None = None,
        today: str | None = None,
        include_grounding: bool | None = None,
        anchor: Sequence[str] | None = None,
        timeline: Sequence[Mapping[str, Any] | models.QueryRewriteTimelinePoint] | None = None,
        instructions: Mapping[str, str] | None = None,
        consistency: str | None = None,
        options: RequestOptions | None = None,
    ) -> AsyncGenerator[QueryAskStreamEvent, None]:
        """Async :meth:`LbbClient.query.ask_stream`: an async generator of
        the events. ``await events.aclose()`` (or ``contextlib.aclosing``)
        closes the response at once."""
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
        client = cast("AsyncLbbClient", self._client)
        return client._ask_events(body, params or None, options)

    async def update(
        self,
        update: str,
        *,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> None:
        await super().update(
            update, idempotency_key=idempotency_key, options=options
        )


class _AsyncRecordsNamespace(RecordsNamespace):
    # Regular entry methods snapshot the request synchronously, before callers
    # can mutate it during capability I/O or before awaiting the returned value.
    def commit(
        self,
        body: Body,
        *,
        idempotency_key: str,
        expected_graph_epoch: str | None = None,
        options: RequestOptions | None = None,
    ) -> Awaitable[dict[str, Any]]:
        return cast(
            Awaitable[dict[str, Any]],
            super().commit(
                body,
                idempotency_key=idempotency_key,
                expected_graph_epoch=expected_graph_epoch,
                options=options,
            ),
        )

    def commit_model(
        self,
        body: Body,
        *,
        idempotency_key: str,
        expected_graph_epoch: str | None = None,
        options: RequestOptions | None = None,
    ) -> Awaitable[models.RecordCommitResult]:
        return cast(
            Awaitable[models.RecordCommitResult],
            super().commit_model(
                body,
                idempotency_key=idempotency_key,
                expected_graph_epoch=expected_graph_epoch,
                options=options,
            ),
        )


class _AsyncFactsNamespace(_FactsNamespace):
    async def create_model(
        self, body: Body, *, idempotency_key: str | None = None
    ) -> models.GraphCommitResponse:
        return cast(
            models.GraphCommitResponse,
            await super().create_model(body, idempotency_key=idempotency_key),
        )

    async def import_rdf_many(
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
        return await _import_rdf_many(
            self,
            documents,
            format=format,
            base_iri=base_iri,
            graph_uri=graph_uri,
            blank_node_scope=blank_node_scope,
            batch=batch,
            strict=strict,
            observed_at=observed_at,
            resource_type=resource_type,
            edge_idempotency=edge_idempotency,
            idempotency_key=idempotency_key,
        )


async def _import_rdf_many(
    target: Any,
    documents: Sequence[str],
    *,
    format: str,
    base_iri: str | None,
    graph_uri: str | None,
    blank_node_scope: str | None,
    batch: int | None,
    strict: bool | None,
    observed_at: str | None,
    resource_type: str | None,
    edge_idempotency: str | None,
    idempotency_key: str | None,
) -> dict[str, Any]:
    if not documents:
        raise ValueError("import_rdf_many requires at least one document")
    imports = []
    for index, document in enumerate(documents):
        imports.append(
            await target.import_rdf(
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


class _AsyncSchemaNamespace(_SchemaNamespace):
    async def view_model(self) -> models.SchemaBundleView:
        return cast(models.SchemaBundleView, await super().view_model())

    async def publish_model(
        self, body: Body, *, idempotency_key: str | None = None
    ) -> models.SchemaPublishResponse:
        return cast(
            models.SchemaPublishResponse,
            await super().publish_model(body, idempotency_key=idempotency_key),
        )


class _AsyncStarterWorkflowMethods(_StarterWorkflowMethods):
    """The starter workflow, triggered workflow and workflow activity
    methods, awaited."""

    async def reason_activity(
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
        return await super().reason_activity(
            prompt,
            schema,
            system=system,
            max_tokens=max_tokens,
            model=model,
            effect_id=effect_id,
            label=label,
            images=images,
        )

    async def decide_activity(
        self,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        effect_id: str | None = None,
        label: str | None = None,
    ) -> Any:
        return await super().decide_activity(
            state, questions, effect_id=effect_id, label=label
        )

    async def embed_activity(
        self,
        texts: Sequence[str],
        *,
        effect_id: str | None = None,
        label: str | None = None,
    ) -> Any:
        return await super().embed_activity(texts, effect_id=effect_id, label=label)

    async def check_derivation(
        self,
        sha256: str,
        workflow_type: str,
        version: str,
        settings_digest: str = "none",
    ) -> Any:
        return await super().check_derivation(
            sha256, workflow_type, version, settings_digest
        )

    async def record_derivation(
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
        return await super().record_derivation(
            sha256,
            workflow_type,
            version,
            settings_digest,
            run_id=run_id,
            outputs=outputs,
            content_uploaded_at=content_uploaded_at,
        )

    async def workflow_starters(self) -> Any:
        return await super().workflow_starters()

    async def try_workflow_starter(
        self, starter: str, *, params: Mapping[str, Any] | None = None
    ) -> Any:
        return await super().try_workflow_starter(starter, params=params)

    async def use_workflow_starter(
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
        return await super().use_workflow_starter(
            starter,
            name=name,
            class_=class_,
            fields=fields,
            exclude=exclude,
            params=params,
            gate=gate,
            budget_usd_per_month=budget_usd_per_month,
            workflow=workflow,
            owns=owns,
            batch=batch,
        )

    async def triggered_workflows(self) -> Any:
        return await super().triggered_workflows()

    async def triggered_workflow(self, starter: str, name: str) -> Any:
        return await super().triggered_workflow(starter, name)

    async def triggered_calibration(
        self, *, include_batch: bool = False
    ) -> models.WorkflowGateCalibrationReport:
        return cast(
            models.WorkflowGateCalibrationReport,
            await super().triggered_calibration(include_batch=include_batch),
        )

    async def preview_triggered_workflow(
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
        return await super().preview_triggered_workflow(
            starter,
            name=name,
            class_=class_,
            fields=fields,
            exclude=exclude,
            params=params,
            gate=gate,
            budget_usd_per_month=budget_usd_per_month,
            workflow=workflow,
            owns=owns,
            batch=batch,
            sample=sample,
            iris=iris,
            propose=propose,
        )

    async def refresh_triggered_workflow(self, starter: str, name: str) -> Any:
        return await super().refresh_triggered_workflow(starter, name)

    async def pause_triggered_workflow(
        self, starter: str, name: str, paused: bool = True
    ) -> Any:
        return await super().pause_triggered_workflow(starter, name, paused)

    async def triggered_workflow_runs(
        self,
        starter: str,
        name: str,
        *,
        before: str | None = None,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> Any:
        return await super().triggered_workflow_runs(
            starter, name, before=before, limit=limit, outcome=outcome
        )

    async def triggered_workflow_run(self, starter: str, name: str, run: str) -> Any:
        return await super().triggered_workflow_run(starter, name, run)

    async def triggered_workflow_run_stats(
        self, starter: str, name: str, *, hours: int | None = None
    ) -> Any:
        return await super().triggered_workflow_run_stats(starter, name, hours=hours)

    async def named_workflow_runs(
        self,
        name: str,
        *,
        before: str | None = None,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> Any:
        return await super().named_workflow_runs(
            name, before=before, limit=limit, outcome=outcome
        )

    async def named_workflow_run(self, name: str, run: str) -> Any:
        return await super().named_workflow_run(name, run)

    async def named_workflow_run_stats(self, name: str, *, hours: int | None = None) -> Any:
        return await super().named_workflow_run_stats(name, hours=hours)

    async def triggered_workflow_documents(
        self,
        starter: str,
        name: str,
        *,
        q: str | None = None,
        sort: str | models.TriggeredDocumentSort | None = None,
        after: str | None = None,
        limit: int | None = None,
    ) -> Any:
        return await super().triggered_workflow_documents(
            starter, name, q=q, sort=sort, after=after, limit=limit
        )

    async def delete_triggered_workflow(
        self,
        starter: str,
        name: str,
        *,
        open_review_items: str | models.WorkflowOpenReviewItems | None = None,
    ) -> Any:
        return await super().delete_triggered_workflow(
            starter, name, open_review_items=open_review_items
        )


class _AsyncGraphNamespace(_AsyncStarterWorkflowMethods, _GraphNamespace):
    facts: _AsyncFactsNamespace
    records: _AsyncRecordsNamespace
    ontology: _AsyncOntologyNamespace

    def __init__(self, client: _BaseLbbClient, graph: str) -> None:
        super().__init__(client, graph)
        self.facts = _AsyncFactsNamespace(client, graph)
        self.records = _AsyncRecordsNamespace(client, graph)
        self.ontology = _AsyncOntologyNamespace(client, graph)

    async def delete(self, *, confirm: str) -> models.GraphDeleteResponse:
        return cast(models.GraphDeleteResponse, await super().delete(confirm=confirm))

    async def publication_status(self) -> Any:
        return await super().publication_status()

    async def publication_status_model(self) -> models.PublicationStatusResponse:
        return cast(
            models.PublicationStatusResponse,
            await super().publication_status_model(),
        )

    async def activity(self) -> Any:
        return await super().activity()

    async def activity_model(self) -> models.GraphActivityResponse:
        return cast(models.GraphActivityResponse, await super().activity_model())

    async def wait_for_published(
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
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            status = await self.publication_status_model()
            if _publication_reached(status, target_seq):
                return status
            if status.state == models.PublicationState.blocked:
                raise RuntimeError(
                    f"publication blocked at {status.current_stage or 'unknown stage'}: "
                    f"{status.retry.message}"
                )
            now = loop.time()
            if now >= deadline:
                raise TimeoutError(
                    f"publication did not reach {target_seq} within {timeout}s "
                    f"(state={status.state.value}, head={status.head_seq}, "
                    f"target={status.target_seq}, published={status.published_seq}, "
                    f"stage={status.current_stage or 'unknown'})"
                )
            retry_after = status.retry.retry_after_ms / 1000
            await asyncio.sleep(min(max(poll_interval, retry_after), deadline - now))

    async def retract_model(
        self, body: Body, *, idempotency_key: str | None = None,
        expected_graph_epoch: str | None = None,
    ) -> models.GraphRetractResponse:
        return cast(
            models.GraphRetractResponse,
            await super().retract_model(
                body, idempotency_key=idempotency_key,
                expected_graph_epoch=expected_graph_epoch,
            ),
        )

    async def index_upgrade_plan(
        self, *, target: str | None = None
    ) -> models.IndexUpgradePlan:
        return cast(
            models.IndexUpgradePlan,
            await super().index_upgrade_plan(target=target),
        )

    async def index_upgrade(
        self,
        *,
        dry_run: bool | None = None,
        target: str | None = None,
        retry_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.IndexUpgradeResponse:
        return cast(
            models.IndexUpgradeResponse,
            await super().index_upgrade(
                dry_run=dry_run,
                target=target,
                retry_id=retry_id,
                idempotency_key=idempotency_key,
            ),
        )


class _AsyncEntityNamespace(_EntityNamespace):

    async def retrieve_model(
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
        return cast(
            models.RecordReadResponse,
            await super().retrieve_model(
                iri=iri,
                id=id,
                type=type,
                key=key,
                schema_revision=schema_revision,
                consistency=consistency,
                as_of_commit_seq=as_of_commit_seq,
                limits=limits,
            ),
        )

    async def detail_model(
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
        return cast(
            models.EntityDetailResponse,
            await super().detail_model(
                id=id,
                type=type,
                name=name,
                key=key,
                consistency=consistency,
                edges=edges,
                as_of_commit_seq=as_of_commit_seq,
                evidence=evidence,
            ),
        )

    async def filter_by_attributes_model(
        self, **kwargs: Any
    ) -> models.SparqlSelectResponse:
        return cast(
            models.SparqlSelectResponse,
            await super().filter_by_attributes_model(**kwargs),
        )


class _AsyncIntegrationsNamespace(IntegrationsNamespace):
    """Async :class:`lbb.integrations.IntegrationsNamespace`: the same methods,
    as coroutines."""

    async def connectors(self) -> IntegrationConnectorsAnswer:
        return cast(IntegrationConnectorsAnswer, await super().connectors())

    async def provider_apps(self) -> IntegrationProviderAppsAnswer:
        return cast(IntegrationProviderAppsAnswer, await super().provider_apps())

    async def create_connect_session(
        self, *, app_id: str, graph: str, return_url: str,
        connection_id: str | None = None,
    ) -> IntegrationConnectSessionCreateAnswer:
        return cast(
            IntegrationConnectSessionCreateAnswer,
            await super().create_connect_session(
                app_id=app_id, graph=graph, return_url=return_url,
                connection_id=connection_id,
            ),
        )

    async def get_connect_session(self, id: str) -> IntegrationConnectSessionAnswer:
        return cast(IntegrationConnectSessionAnswer, await super().get_connect_session(id))

    async def create(
        self,
        *,
        graph: str,
        id: str,
        kind: str,
        credentials: Mapping[str, str],
        config: Mapping[str, Any] | None = None,
        every_ms: int | None | _Default = _DEFAULT,
        ontology_mode: Literal["auto", "review"] | None = None,
        record_triples: Sequence[Mapping[str, Any]] | None = None,
        starter: Literal["apply", "skip"] | None = None,
        start: bool | None = None,
    ) -> IntegrationCreateAnswer:
        return cast(
            IntegrationCreateAnswer,
            await super().create(
                graph=graph,
                id=id,
                kind=kind,
                credentials=credentials,
                config=config,
                every_ms=every_ms,
                ontology_mode=ontology_mode,
                record_triples=record_triples,
                starter=starter,
                start=start,
            ),
        )

    async def list(self, *, graph: str) -> IntegrationListAnswer:
        return cast(IntegrationListAnswer, await super().list(graph=graph))

    async def get(self, id: str, *, graph: str) -> IntegrationConnectionAnswer:
        return cast(IntegrationConnectionAnswer, await super().get(id, graph=graph))

    async def set_credentials(
        self, id: str, *, graph: str, credentials: Mapping[str, str]
    ) -> IntegrationRefAnswer:
        return cast(
            IntegrationRefAnswer,
            await super().set_credentials(id, graph=graph, credentials=credentials),
        )

    async def set_settings(
        self,
        id: str,
        *,
        graph: str,
        config: Mapping[str, Any] | None = None,
        record_triples: Sequence[Mapping[str, Any]] | None | _Default = _DEFAULT,
    ) -> IntegrationRefAnswer:
        return cast(
            IntegrationRefAnswer,
            await super().set_settings(
                id, graph=graph, config=config, record_triples=record_triples
            ),
        )

    async def sync(
        self,
        id: str,
        *,
        graph: str,
        full: bool | None = None,
        idempotency_key: str | None = None,
    ) -> IntegrationSyncAnswer:
        return cast(
            IntegrationSyncAnswer,
            await super().sync(
                id, graph=graph, full=full, idempotency_key=idempotency_key
            ),
        )

    async def pause(self, id: str, *, graph: str) -> IntegrationStatusAnswer:
        return cast(IntegrationStatusAnswer, await super().pause(id, graph=graph))

    async def resume(self, id: str, *, graph: str) -> IntegrationStatusAnswer:
        return cast(IntegrationStatusAnswer, await super().resume(id, graph=graph))

    async def delete(self, id: str, *, graph: str) -> IntegrationDeleteAnswer:
        return cast(IntegrationDeleteAnswer, await super().delete(id, graph=graph))

    async def erase(self, graph: str, *, confirm: str) -> IntegrationEraseAnswer:
        return cast(IntegrationEraseAnswer, await super().erase(graph, confirm=confirm))

    async def suggestions(
        self,
        connection_id: str,
        *,
        graph: str,
        status: str | None = None,
        limit: int | None = None,
    ) -> models.OntologyChangeSuggestionList:
        return cast(
            models.OntologyChangeSuggestionList,
            await super().suggestions(
                connection_id, graph=graph, status=status, limit=limit
            ),
        )

    async def accept(
        self,
        suggestion_id: str,
        *,
        graph: str,
        change: Sequence[Body] | None = None,
        comment: str | None = None,
        author: str | None = None,
        sync: bool = False,
    ) -> IntegrationAcceptResult:
        suggestion = await self._client._model_request(
            models.OntologyChangeSuggestion,
            **_accept_request(suggestion_id, graph, change, comment, author),
        )
        connection = _queues_sync(suggestion) if sync else None
        if connection is None:
            return IntegrationAcceptResult(suggestion=suggestion, sync=None)
        turn = await self._client._model_request(
            models.WorkflowTurn, **_sync_after_request(suggestion, connection, graph)
        )
        return IntegrationAcceptResult(suggestion=suggestion, sync=turn)

    async def dismiss(
        self,
        suggestion_id: str,
        *,
        graph: str,
        reason: str,
        author: str | None = None,
    ) -> models.OntologyChangeSuggestion:
        return cast(
            models.OntologyChangeSuggestion,
            await super().dismiss(
                suggestion_id, graph=graph, reason=reason, author=author
            ),
        )


class _AsyncModelTrialsNamespace(_ModelTrialsNamespace):
    __doc__ = _ModelTrialsNamespace.__doc__

    async def options(self) -> models.ModelTrialOptionsResponse:
        return cast(models.ModelTrialOptionsResponse, await super().options())

    async def create(
        self,
        *,
        candidate: TrialCandidate,
        jobs: Sequence[str | models.ModelJob] | None = None,
        target: int | None = None,
        days: int | None = None,
        max_cost_usd: float | None = None,
    ) -> models.ModelTrialStartResponse:
        return cast(
            models.ModelTrialStartResponse,
            await super().create(
                candidate=candidate,
                jobs=jobs,
                target=target,
                days=days,
                max_cost_usd=max_cost_usd,
            ),
        )

    async def list(
        self, *, job: str | models.ModelJob | None = None, limit: int | None = None
    ) -> models.ModelTrialListResponse:
        return cast(models.ModelTrialListResponse, await super().list(job=job, limit=limit))

    async def get(self, trial_id: str) -> models.ModelTrial:
        return cast(models.ModelTrial, await super().get(trial_id))

    async def call(self, trial_id: str, call_id: str) -> models.ModelTrialCallResponse:
        return cast(models.ModelTrialCallResponse, await super().call(trial_id, call_id))

    async def stop(self, trial_id: str) -> models.ModelTrial:
        return cast(models.ModelTrial, await super().stop(trial_id))

    async def limit(self, trial_id: str, max_cost_usd: float) -> models.ModelTrial:
        return cast(models.ModelTrial, await super().limit(trial_id, max_cost_usd))

    async def wait(
        self,
        trial_id: str,
        *,
        until: str = "compared",
        timeout: float | None = None,
        poll_interval: float = 5.0,
        on_update: Callable[[models.ModelTrial], None] | None = None,
    ) -> models.ModelTrial:
        """Read the trial until it compared what it can (``until="compared"``,
        the default: it no longer runs) or until it ended (``until="ended"``:
        ``done``, ``stopped`` or ``failed``), and return it.

        ``on_update`` gets the trial after each read, e.g. to show
        ``report.calls``. ``timeout`` (seconds) raises :class:`TimeoutError`.
        """
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        while True:
            trial = await self.get(trial_id)
            if on_update is not None:
                on_update(trial)
            if _trial_settled(trial, until):
                return trial
            if deadline is not None and loop.time() >= deadline:
                raise _trial_timeout(trial_id, trial)
            await asyncio.sleep(poll_interval)


class _AsyncModelSwitchesNamespace(_ModelSwitchesNamespace):
    __doc__ = _ModelSwitchesNamespace.__doc__

    async def list(self) -> models.ModelSwitchListResponse:
        return cast(models.ModelSwitchListResponse, await super().list())

    async def create(self, *, trial: str) -> models.ModelSwitch:
        return cast(models.ModelSwitch, await super().create(trial=trial))

    async def revert(self, job: str | models.ModelJob) -> models.ModelSwitchListResponse:
        return cast(models.ModelSwitchListResponse, await super().revert(job))


class _AsyncModelChoicesNamespace(_ModelChoicesNamespace):
    __doc__ = _ModelChoicesNamespace.__doc__

    async def list(
        self,
        *,
        workflow: str | None = None,
        use: str | models.ModelUse | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.ModelChoiceList:
        return cast(
            models.ModelChoiceList,
            await super().list(workflow=workflow, use=use, limit=limit, cursor=cursor),
        )

    def all(
        self,
        *,
        workflow: str | None = None,
        use: str | models.ModelUse | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[models.ModelChoice]:
        """Every row: :meth:`list` page by page, with the same filters."""
        return _aevery(
            lambda cursor: self.list(workflow=workflow, use=use, limit=limit, cursor=cursor)
        )

    async def put(
        self,
        *,
        use: str | models.ModelUse,
        model: TrialCandidate,
        workflow: str | None = None,
        experiment: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.ModelChoice:
        return cast(
            models.ModelChoice,
            await super().put(
                use=use,
                model=model,
                workflow=workflow,
                experiment=experiment,
                idempotency_key=idempotency_key,
            ),
        )

    async def delete(
        self,
        *,
        use: str | models.ModelUse,
        workflow: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.ModelChoiceDeleted:
        return cast(
            models.ModelChoiceDeleted,
            await super().delete(use=use, workflow=workflow, idempotency_key=idempotency_key),
        )


class _AsyncModelSharesNamespace(_ModelSharesNamespace):
    __doc__ = _ModelSharesNamespace.__doc__

    async def list(self, *, graph: str | None = None) -> models.ModelShareListResponse:
        return cast(models.ModelShareListResponse, await super().list(graph=graph))

    async def set(
        self,
        *,
        model: str,
        scope: str | models.ModelShareScope,
        graph: str | None = None,
    ) -> models.ModelShare:
        return cast(
            models.ModelShare, await super().set(model=model, scope=scope, graph=graph)
        )


class _AsyncModelCalibrationNamespace(_ModelCalibrationNamespace):
    __doc__ = _ModelCalibrationNamespace.__doc__

    async def list(
        self, *, limit: int | None = None
    ) -> models.ModelCalibrationListResponse:
        return cast(
            models.ModelCalibrationListResponse,
            await super().list(limit=limit),
        )

    async def get(self, session_id: str) -> models.ModelCalibrationSession:
        return cast(models.ModelCalibrationSession, await super().get(session_id))

    async def start(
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
        return cast(
            models.ModelCalibrationSession,
            await super().start(
                job=job,
                workflow=workflow,
                budget_usd=budget_usd,
                max_questions=max_questions,
                sample_per_band=sample_per_band,
                since_days=since_days,
                target_precision=target_precision,
                idempotency_key=idempotency_key,
            ),
        )


class _AsyncModelsNamespace:
    """The models of the graph's uses: trials of other models
    (:attr:`trials`), switches (:attr:`switches`), the model choices of
    the workflow uses (:attr:`choices`), the sharing of trained models with
    the environment (:attr:`shares`, :meth:`shared`), and calibration
    sessions (:attr:`calibration`)."""

    def __init__(self, client: _BaseLbbClient) -> None:
        self._client = client
        self.trials = _AsyncModelTrialsNamespace(client)
        self.switches = _AsyncModelSwitchesNamespace(client)
        self.choices = _AsyncModelChoicesNamespace(client)
        self.shares = _AsyncModelSharesNamespace(client)
        self.calibration = _AsyncModelCalibrationNamespace(client)

    async def shared(self) -> models.SharedModelListResponse:
        """The trained models other graphs shared with this environment
        (``GET /v1/models/shared``): per model its name, base and task, the
        tasks it serves, the source (environment and graph), whether a GPU
        serving pod of this environment can serve it now (``served_here``)
        and, if not, why (``not_served_because``: ``gpu_serving_off``,
        ``no_base``, ``not_pro``). Use one with ``models.choices.put``."""
        return cast(
            models.SharedModelListResponse,
            await self._client._model_request(
                models.SharedModelListResponse, "GET", "/v1/models/shared"
            ),
        )

    async def thresholds(self) -> models.ModelThresholdsResponse:
        """The applied thresholds of ``route`` and ``fit``, and a workflow's
        applied gate (``GET /v1/models/thresholds``)."""
        return cast(
            models.ModelThresholdsResponse,
            await self._client._model_request(
                models.ModelThresholdsResponse, "GET", "/v1/models/thresholds"
            ),
        )


async def _aevery(fetch: Callable[[str | None], Awaitable[Any]]) -> AsyncIterator[Any]:
    """Every item of a list in the list envelope: ``await fetch(cursor)``
    page by page, until ``has_more`` is false."""
    cursor: str | None = None
    while True:
        page = await fetch(cursor)
        for item in page.data:
            yield item
        if not page.has_more or not page.next_cursor:
            return
        cursor = page.next_cursor


class _AsyncWorkflowTestsNamespace(_WorkflowTestsNamespace):
    __doc__ = _WorkflowTestsNamespace.__doc__

    async def create(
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
        return cast(
            _models.WorkflowTest,
            await super().create(
                name=name,
                install=install,
                revision=revision,
                models=models,
                iris=iris,
                sample=sample,
                idempotency_key=idempotency_key,
            ),
        )

    async def get(self, test_id: str) -> models.WorkflowTest:
        return cast(models.WorkflowTest, await super().get(test_id))

    async def list(
        self,
        *,
        name: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.WorkflowTestList:
        return cast(
            models.WorkflowTestList,
            await super().list(name=name, limit=limit, cursor=cursor),
        )

    def all(
        self, *, name: str | None = None, limit: int | None = None
    ) -> AsyncIterator[models.WorkflowTest]:
        """Every test, or every test of the workflow ``name``, newest first:
        :meth:`list` page after page (``limit`` tests per page)."""
        return _aevery(lambda cursor: self.list(name=name, limit=limit, cursor=cursor))

    async def answer(
        self,
        test_id: str,
        iri: str,
        property: str,
        answer: Mapping[str, Any] | None,
        *,
        idempotency_key: str | None = None,
    ) -> models.WorkflowTest:
        return cast(
            models.WorkflowTest,
            await super().answer(test_id, iri, property, answer, idempotency_key=idempotency_key),
        )

    async def cancel(self, test_id: str) -> models.WorkflowTest:
        return cast(models.WorkflowTest, await super().cancel(test_id))

    async def wait(
        self,
        test_id: str,
        *,
        timeout: float | None = _WORKFLOW_TEST_WAIT_TIMEOUT,
        poll_interval: float = 1.0,
    ) -> models.WorkflowTest:
        """Read the test until it ends (``done``, ``failed`` or
        ``cancelled``) and return it. Raises :class:`TimeoutError` when the
        test is still open after ``timeout`` seconds (default 600; ``None``
        waits as long as it takes)."""
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        while True:
            test = await self.get(test_id)
            if not _workflow_test_open(test):
                return test
            if deadline is not None and loop.time() >= deadline:
                raise _workflow_test_timeout(test_id, test)
            await asyncio.sleep(poll_interval)


class _AsyncNamedWorkflowsNamespace(_NamedWorkflowsNamespace):
    __doc__ = _NamedWorkflowsNamespace.__doc__

    async def _list(
        self,
        model_cls: type[ModelT],
        path: str,
        params: Mapping[str, Any],
        earlier: _EarlierList,
    ) -> ModelT:
        payload = await self._client._request("GET", path, params=params)
        if _is_earlier_list(payload, earlier):
            again = _earlier_params(params, earlier)
            if again is not None:
                payload = await self._client._request("GET", path, params=again)
            if _is_earlier_list(payload, earlier):
                payload = _list_envelope(payload, earlier)
        return _parse_model(model_cls, payload)

    async def list(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        observed_writes: bool = False,
    ) -> models.NamedWorkflowList:
        return cast(
            models.NamedWorkflowList,
            await super().list(limit=limit, cursor=cursor, observed_writes=observed_writes),
        )

    async def get(self, name: str) -> models.NamedWorkflow:
        return cast(models.NamedWorkflow, await super().get(name))

    async def put(
        self, body: models.NamedWorkflowRequest | Mapping[str, Any]
    ) -> models.NamedWorkflow:
        return cast(models.NamedWorkflow, await super().put(body))

    async def delete(
        self,
        name: str,
        *,
        confirm: str,
        open_review_items: str | models.WorkflowOpenReviewItems | None = None,
    ) -> models.NamedWorkflowDeleteResponse:
        return cast(
            models.NamedWorkflowDeleteResponse,
            await super().delete(name, confirm=confirm, open_review_items=open_review_items),
        )

    async def run(self, name: str) -> models.NamedWorkflowRunResponse:
        return cast(models.NamedWorkflowRunResponse, await super().run(name))

    async def pause(self, name: str, paused: bool = True) -> models.NamedWorkflow:
        return cast(models.NamedWorkflow, await super().pause(name, paused))

    async def send_events(
        self, name: str, events: Sequence[models.WorkflowEvent | Mapping[str, Any]]
    ) -> models.WorkflowEventsReceipt:
        return cast(models.WorkflowEventsReceipt, await super().send_events(name, events))

    async def requeue(
        self, name: str, request: models.WorkflowRequeueRequest | Mapping[str, Any]
    ) -> models.WorkflowRequeueResponse:
        return cast(models.WorkflowRequeueResponse, await super().requeue(name, request))

    async def queue(
        self,
        name: str,
        *,
        trigger: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> models.NamedWorkflowQueue:
        return cast(
            models.NamedWorkflowQueue,
            await super().queue(name, trigger=trigger, cursor=cursor, limit=limit),
        )

    async def runs(
        self,
        name: str,
        *,
        cursor: str | None = None,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> models.WorkflowRunList:
        return cast(
            models.WorkflowRunList,
            await super().runs(name, cursor=cursor, limit=limit, outcome=outcome),
        )

    async def get_run(self, name: str, run: str) -> models.WorkflowRunDetail:
        return cast(models.WorkflowRunDetail, await super().get_run(name, run))

    async def run_results(
        self,
        name: str,
        *,
        run: str | None = None,
        outcome: str | Sequence[str] | None = None,
        iri: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> models.WorkflowRunResultList:
        return cast(
            models.WorkflowRunResultList,
            await super().run_results(
                name, run=run, outcome=outcome, iri=iri, cursor=cursor, limit=limit
            ),
        )

    async def run_stats(self, name: str, *, hours: int | None = None) -> models.WorkflowRunStats:
        return cast(models.WorkflowRunStats, await super().run_stats(name, hours=hours))

    async def documents(
        self,
        name: str,
        *,
        q: str | None = None,
        sort: str | models.TriggeredDocumentSort | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> models.TriggeredDocumentPage:
        return cast(
            models.TriggeredDocumentPage,
            await super().documents(name, q=q, sort=sort, cursor=cursor, limit=limit),
        )

    async def revisions(
        self, name: str, *, cursor: str | None = None, limit: int | None = None
    ) -> models.WorkflowRevisionList:
        return cast(
            models.WorkflowRevisionList,
            await super().revisions(name, cursor=cursor, limit=limit),
        )

    async def get_revision(self, name: str, id: str) -> models.WorkflowRevision:
        return cast(models.WorkflowRevision, await super().get_revision(name, id))

    async def activate_revision(
        self,
        name: str,
        id: str,
        *,
        expected_revision: str | None = None,
        experiment: str | None = None,
    ) -> models.NamedWorkflow:
        return cast(
            models.NamedWorkflow,
            await super().activate_revision(
                name, id, expected_revision=expected_revision, experiment=experiment
            ),
        )

    def all(
        self, *, limit: int | None = None, observed_writes: bool = False
    ) -> AsyncIterator[models.NamedWorkflow]:
        """Every workflow of the graph, by name: :meth:`list` page by page."""
        return _aevery(
            lambda cursor: self.list(limit=limit, cursor=cursor, observed_writes=observed_writes)
        )

    def all_runs(
        self,
        name: str,
        *,
        limit: int | None = None,
        outcome: str | models.WorkflowRunOutcome | None = None,
    ) -> AsyncIterator[models.WorkflowRunSummary]:
        """Every run of the workflow kept, newest first: :meth:`runs` page by
        page."""
        return _aevery(
            lambda cursor: self.runs(name, cursor=cursor, limit=limit, outcome=outcome)
        )

    def all_revisions(
        self, name: str, *, limit: int | None = None
    ) -> AsyncIterator[models.WorkflowRevision]:
        """Every kept activation of the workflow's settings, newest first:
        :meth:`revisions` page by page."""
        return _aevery(lambda cursor: self.revisions(name, cursor=cursor, limit=limit))

    def all_run_results(
        self,
        name: str,
        *,
        run: str | None = None,
        outcome: str | Sequence[str] | None = None,
        iri: str | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[models.WorkflowRunResult]:
        """Every result of the workflow's runs kept, newest run first:
        :meth:`run_results` page by page."""
        return _aevery(
            lambda cursor: self.run_results(
                name, run=run, outcome=outcome, iri=iri, cursor=cursor, limit=limit
            )
        )

    def all_documents(
        self,
        name: str,
        *,
        q: str | None = None,
        sort: str | models.TriggeredDocumentSort | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[Any]:
        """Every document of a ``documents.link`` or ``documents.map``
        workflow: :meth:`documents` page by page."""
        return _aevery(
            lambda cursor: self.documents(name, q=q, sort=sort, cursor=cursor, limit=limit)
        )


class _AsyncReviewsNamespace(_ReviewsNamespace):
    __doc__ = _ReviewsNamespace.__doc__

    async def all(
        self,
        *,
        status: str | None = None,
        kind: str | Sequence[str] | None = None,
        scope: str | None = None,
        origin_id: str | None = None,
        workflow: str | None = None,
        run: str | None = None,
        limit: int | None = None,
        key: str | Sequence[str] | None = None,
        eval_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Every item, the latest update first: :meth:`list` page by page,
        with the same filters (``limit`` items a page)."""
        cursor: str | None = None
        while True:
            page = await self.list(
                status=status,
                kind=kind,
                scope=scope,
                origin_id=origin_id,
                workflow=workflow,
                run=run,
                limit=limit,
                cursor=cursor,
                key=key,
                eval_id=eval_id,
            )
            for item in page["data"]:
                yield item
            if not page.get("has_more") or not page.get("next_cursor"):
                return
            cursor = page["next_cursor"]

    async def get(self, id: str) -> Any:
        try:
            return await super().get(id)
        except LbbError as error:
            if not _missing_route(error):
                raise
            return await self._client._request(
                "GET", REVIEWS_DETAIL_PATH, params={"id": id}
            )


class _AsyncEvalDatasetsNamespace(_EvalDatasetsNamespace):
    __doc__ = _EvalDatasetsNamespace.__doc__

    @overload
    async def create(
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
    async def create(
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

    async def create(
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
        return cast(
            models.EvalDataset,
            await super().create(
                name,
                kind=kind,
                items=items,
                install=install,
                about=about,
                source=source,
                template=template,
                profile=profile,
                origin=origin,
                idempotency_key=idempotency_key,
            ),
        )

    async def _create_examples_dataset(
        self, body: dict[str, Any], idempotency_key: str
    ) -> EvalExamplesDataset:
        return cast(
            EvalExamplesDataset, await super()._create_examples_dataset(body, idempotency_key)
        )

    async def list(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> models.EvalDatasetList:
        return cast(models.EvalDatasetList, await super().list(limit=limit, cursor=cursor))

    def all(self, *, limit: int | None = None) -> AsyncIterator[models.EvalDataset]:
        """Every dataset, newest first, without their items: :meth:`list`
        page after page (``limit`` datasets per page)."""
        return _aevery(lambda cursor: self.list(limit=limit, cursor=cursor))

    async def get(
        self, dataset_id: str, *, limit: int | None = None, cursor: str | None = None
    ) -> models.EvalDataset:
        return _eval_dataset(
            await self._client._request(
                "GET",
                "/v1/evals/datasets/get",
                params={"id": dataset_id, "limit": limit, "cursor": cursor},
            )
        )

    async def summary(self, dataset_id: str) -> models.EvalDatasetSummary:
        return cast(models.EvalDatasetSummary, await super().summary(dataset_id))

    async def all_items(
        self, dataset_id: str, *, limit: int | None = None
    ) -> AsyncIterator[models.EvalDatasetItem]:
        """Every item of a dataset: :meth:`get` page after page (``limit``
        items per page)."""
        cursor: str | None = None
        while True:
            page = await self.get(dataset_id, limit=limit, cursor=cursor)
            for item in page.items or []:
                yield item
            if not page.next_cursor:
                return
            cursor = page.next_cursor

    async def item(
        self,
        dataset_id: str,
        *,
        name: str | None = None,
        file: str | None = None,
        as_of_commit_seq: int | None = None,
    ) -> models.EvalDatasetItemRead:
        return cast(
            models.EvalDatasetItemRead,
            await super().item(
                dataset_id, name=name, file=file, as_of_commit_seq=as_of_commit_seq
            ),
        )

    async def add_items(
        self,
        dataset_id: str,
        items: Sequence[Mapping[str, Any]],
        *,
        idempotency_key: str | None = None,
    ) -> models.EvalDataset:
        return cast(
            models.EvalDataset,
            await super().add_items(dataset_id, items, idempotency_key=idempotency_key),
        )

    async def set_labels(
        self,
        dataset_id: str,
        labels: Sequence[str],
        *,
        rename: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalDataset:
        return cast(
            models.EvalDataset,
            await super().set_labels(
                dataset_id, labels, rename=rename, idempotency_key=idempotency_key
            ),
        )

    async def update_profile(
        self,
        dataset_id: str,
        profile: Mapping[str, Any],
        expected_rev: int,
        *,
        idempotency_key: str | None = None,
    ) -> EvalExamplesDataset:
        return cast(
            EvalExamplesDataset,
            await super().update_profile(
                dataset_id, profile, expected_rev, idempotency_key=idempotency_key
            ),
        )

    async def report(self, dataset_id: str) -> EvalExamplesReport:
        return cast(EvalExamplesReport, await super().report(dataset_id))

    async def export(self, dataset_id: str) -> models.EvalDatasetExport:
        return cast(models.EvalDatasetExport, await super().export(dataset_id))

    async def coco(self, dataset_id: str) -> models.EvalCocoExport:
        return cast(models.EvalCocoExport, await super().coco(dataset_id))

    async def download(
        self,
        dataset_id: str,
        directory: str | os.PathLike[str],
        *,
        only_done: bool = False,
    ) -> str:
        """Write a ``boxes`` dataset to ``directory``: ``annotations.json``
        (COCO), ``items.jsonl`` and each image under ``images/``.
        ``only_done`` keeps the images labelling marked done."""
        data, files = _coco_download_plan(await self.coco(dataset_id), only_done=only_done)
        root = _write_coco_download(directory, data)
        for sha256, name in files:
            await _FilesNamespace(self._client).download(sha256, os.path.join(root, "images", name))
        return root

    async def delete(
        self, dataset_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalDatasetDeleted:
        return cast(
            models.EvalDatasetDeleted,
            await super().delete(dataset_id, idempotency_key=idempotency_key),
        )


class _AsyncEvalExamplesNamespace(_EvalExamplesNamespace):
    __doc__ = _EvalExamplesNamespace.__doc__

    def preview_ordinary_import(
        self,
        dataset: str,
        source: Mapping[str, Any],
        *,
        mapping: Mapping[str, Any] | None = None,
        via: Literal["mcp"] | None = None,
        idempotency_key: str | None = None,
        expected_source_digest: str | None = None,
    ) -> Awaitable[AsyncEvalOrdinaryImportPreview]:
        """Snapshot inputs now; await the dry run and approve this window before confirm()."""
        return _ordinary_window(
            self._client, dataset, source, mapping, via, idempotency_key, expected_source_digest
        ).preview_async()

    async def preview_synthetic_routes(
        self,
        dataset: str,
        *,
        seed: int,
        per_route: int,
        via: Literal["mcp"] | None = None,
        idempotency_key: str | None = None,
    ) -> EvalImportPreview[EvalSyntheticRoutesImported, Awaitable[EvalSyntheticRoutesImported]]:
        """Preview review items for a synthetic-origin text.route dataset. No model is called."""
        return await _synthetic_routes(
            self._client, dataset, seed, per_route, via, idempotency_key
        ).preview_async()

    async def save(
        self,
        dataset: str,
        examples: Sequence[Mapping[str, Any]],
        *,
        via: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExamplesSaved:
        return cast(
            EvalExamplesSaved,
            await super().save(dataset, examples, via=via, idempotency_key=idempotency_key),
        )

    async def list(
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
        return cast(
            EvalExampleList,
            await super().list(
                dataset,
                status=status,
                split=split,
                label=label,
                queue=queue,
                resolved=resolved,
                limit=limit,
                cursor=cursor,
            ),
        )

    def all(
        self,
        dataset: str,
        *,
        status: str | EvalExampleStatus | None = None,
        split: str | EvalExampleSplit | None = None,
        label: str | None = None,
        queue: str | None = None,
        resolved: bool | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[EvalExampleSummary]:
        """Every example the filters match: :meth:`list` page after page
        (``limit`` examples per page)."""
        return _aevery(
            lambda cursor: self.list(
                dataset,
                status=status,
                split=split,
                label=label,
                queue=queue,
                resolved=resolved,
                limit=limit,
                cursor=cursor,
            )
        )

    async def get(
        self, dataset: str, example: str, *, as_of_commit_seq: int | None = None
    ) -> EvalExampleRead:
        return cast(
            EvalExampleRead,
            await super().get(dataset, example, as_of_commit_seq=as_of_commit_seq),
        )

    async def history(
        self,
        dataset: str,
        example: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> EvalExampleHistory:
        return cast(
            EvalExampleHistory,
            await super().history(dataset, example, limit=limit, cursor=cursor),
        )

    async def classification_report(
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
        return cast(
            models.EvalClassificationReport,
            await super().classification_report(
                dataset,
                release=release,
                root_digest=root_digest,
                graph_epoch=graph_epoch,
                task=task,
                baseline_sha256=baseline_sha256,
                candidate_sha256=candidate_sha256,
            ),
        )

    async def route_comparison_estimate(
        self,
        request: models.EvalExamplesRouteComparisonEstimateRequest | Mapping[str, Any],
        *,
        expected_graph_epoch: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> models.EvalExamplesRouteComparisonEstimate:
        return cast(
            models.EvalExamplesRouteComparisonEstimate,
            await super().route_comparison_estimate(
                request, expected_graph_epoch=expected_graph_epoch, options=options
            ),
        )

    async def route_comparison(
        self,
        request: models.EvalExamplesRouteComparisonRequest | Mapping[str, Any],
        *,
        expected_graph_epoch: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> models.EvalExamplesRouteComparison:
        return cast(
            models.EvalExamplesRouteComparison,
            await super().route_comparison(
                request, expected_graph_epoch=expected_graph_epoch, options=options
            ),
        )

    async def measurements(
        self,
        dataset: str,
        *,
        measurement: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> EvalMeasurements:
        return cast(
            EvalMeasurements,
            await super().measurements(
                dataset, measurement=measurement, limit=limit, cursor=cursor
            ),
        )

    async def measurements_all(
        self,
        dataset: str,
        *,
        measurement: str | None = None,
        limit: int | None = None,
    ) -> EvalMeasurements:
        first = await self.measurements(dataset, measurement=measurement, limit=limit)
        groups = list(first.groups)
        page = first
        while page.has_more and page.next_cursor:
            page = await self.measurements(
                dataset, measurement=measurement, limit=limit, cursor=page.next_cursor
            )
            groups.extend(page.groups)
        return first.model_copy(update={"groups": groups, "has_more": False, "next_cursor": None})

    async def measurements_csv(
        self, dataset: str, *, measurement: str | None = None
    ) -> EvalMeasurements:
        return cast(
            EvalMeasurements,
            await super().measurements_csv(dataset, measurement=measurement),
        )

    async def delete(
        self, dataset: str, example: str, *, idempotency_key: str | None = None
    ) -> EvalExampleDeleted:
        return cast(
            EvalExampleDeleted,
            await super().delete(dataset, example, idempotency_key=idempotency_key),
        )

    async def judge(
        self,
        dataset: str,
        example: str,
        annotations: Sequence[Mapping[str, Any]],
        *,
        rater: str | None = None,
        via: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExampleJudged:
        return cast(
            EvalExampleJudged,
            await super().judge(
                dataset,
                example,
                annotations,
                rater=rater,
                via=via,
                idempotency_key=idempotency_key,
            ),
        )

    async def adjudicate(
        self,
        dataset: str,
        example: str,
        *,
        pick: Sequence[str] | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExampleJudged:
        return cast(
            EvalExampleJudged,
            await super().adjudicate(
                dataset, example, pick=pick, idempotency_key=idempotency_key
            ),
        )

    async def import_examples(
        self,
        dataset: str,
        source: Mapping[str, Any],
        *,
        mapping: Mapping[str, Any] | None = None,
        dry_run: bool | None = None,
        via: str | None = None,
        idempotency_key: str | None = None,
    ) -> EvalExamplesImported:
        return cast(
            EvalExamplesImported,
            await super().import_examples(
                dataset,
                source,
                mapping=mapping,
                dry_run=dry_run,
                via=via,
                idempotency_key=idempotency_key,
            ),
        )


class _AsyncEvalBoxExperimentsNamespace(_EvalBoxExperimentsNamespace):
    __doc__ = _EvalBoxExperimentsNamespace.__doc__

    async def create(
        self,
        dataset: str,
        arms: Sequence[Mapping[str, Any]],
        *,
        name: str | None = None,
        matching: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalBoxExperiment:
        return cast(
            models.EvalBoxExperiment,
            await super().create(
                dataset,
                arms,
                name=name,
                matching=matching,
                idempotency_key=idempotency_key,
            ),
        )

    async def add_arm(
        self,
        experiment_id: str,
        arm: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> models.EvalBoxExperiment:
        return cast(
            models.EvalBoxExperiment,
            await super().add_arm(experiment_id, arm, idempotency_key=idempotency_key),
        )

    async def get(
        self, experiment_id: str, *, baseline: str | None = None
    ) -> models.EvalBoxExperiment:
        return cast(
            models.EvalBoxExperiment,
            await super().get(experiment_id, baseline=baseline),
        )

    async def estimate(
        self, dataset: str, *, model: str, gpu: str, region: str
    ) -> models.EvalBoxRunEstimate:
        return cast(
            models.EvalBoxRunEstimate,
            await super().estimate(dataset, model=model, gpu=gpu, region=region),
        )

    async def add_run(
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
        return cast(
            models.EvalBoxExperiment,
            await super().add_run(
                experiment_id,
                name,
                model=model,
                gpu=gpu,
                region=region,
                max_eur=max_eur,
                max_minutes=max_minutes,
                arm_model=arm_model,
                params=params,
                idempotency_key=idempotency_key,
            ),
        )

    async def logs(
        self, experiment_id: str, arm: str, *, cursor: str | None = None
    ) -> models.EvalBoxArmLogs:
        return cast(
            models.EvalBoxArmLogs,
            await super().logs(experiment_id, arm, cursor=cursor),
        )

    async def cancel_arm(
        self, experiment_id: str, arm: str, *, idempotency_key: str | None = None
    ) -> models.EvalBoxExperiment:
        return cast(
            models.EvalBoxExperiment,
            await super().cancel_arm(
                experiment_id, arm, idempotency_key=idempotency_key
            ),
        )

    async def list(
        self,
        *,
        dataset: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.EvalBoxExperimentList:
        return cast(
            models.EvalBoxExperimentList,
            await super().list(dataset=dataset, limit=limit, cursor=cursor),
        )

    def all(
        self, *, dataset: str | None = None, limit: int | None = None
    ) -> AsyncIterator[models.EvalBoxExperiment]:
        """Every box experiment the filter matches, newest first, without
        reports: :meth:`list` page after page (``limit`` per page)."""
        return _aevery(lambda cursor: self.list(dataset=dataset, limit=limit, cursor=cursor))

    async def verdict(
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
        return cast(
            models.EvalBoxVerdict,
            await super().verdict(
                experiment_id,
                arm=arm,
                item=item,
                n=n,
                verdict=verdict,
                fix=fix,
                idempotency_key=idempotency_key,
            ),
        )

    async def verdicts(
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
        return cast(
            models.EvalBoxVerdictList,
            await super().verdicts(
                experiment_id,
                arm=arm,
                item=item,
                verdict=verdict,
                limit=limit,
                cursor=cursor,
                as_of_commit_seq=as_of_commit_seq,
            ),
        )

    def all_verdicts(
        self,
        experiment_id: str,
        *,
        arm: str | None = None,
        item: str | None = None,
        verdict: str | None = None,
        limit: int | None = None,
        as_of_commit_seq: int | None = None,
    ) -> AsyncIterator[models.EvalBoxVerdict]:
        """Every verdict the filters match: :meth:`verdicts` page after page."""
        return _aevery(
            lambda cursor: self.verdicts(
                experiment_id,
                arm=arm,
                item=item,
                verdict=verdict,
                limit=limit,
                cursor=cursor,
                as_of_commit_seq=as_of_commit_seq,
            )
        )

    async def predictions(
        self, experiment_id: str, *, arm: str, item: str
    ) -> models.EvalBoxPredictionList:
        return cast(
            models.EvalBoxPredictionList,
            await super().predictions(experiment_id, arm=arm, item=item),
        )

    async def delete(
        self, experiment_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalBoxExperimentDeleted:
        return cast(
            models.EvalBoxExperimentDeleted,
            await super().delete(experiment_id, idempotency_key=idempotency_key),
        )


class _AsyncEvalExperimentsNamespace(_EvalExperimentsNamespace):
    __doc__ = _EvalExperimentsNamespace.__doc__
    boxes: _AsyncEvalBoxExperimentsNamespace

    def __init__(self, client: _BaseLbbClient) -> None:
        super().__init__(client)
        self.boxes = _AsyncEvalBoxExperimentsNamespace(client)

    async def create(
        self,
        workflow: str,
        dataset: str,
        b: Mapping[str, Any],
        *,
        max_items: int | None = None,
        max_cost_usd: float | None = None,
        idempotency_key: str | None = None,
    ) -> models.EvalExperiment:
        return cast(
            models.EvalExperiment,
            await super().create(
                workflow,
                dataset,
                b,
                max_items=max_items,
                max_cost_usd=max_cost_usd,
                idempotency_key=idempotency_key,
            ),
        )

    async def estimate(
        self,
        workflow: str,
        dataset: str,
        b: Mapping[str, Any],
        *,
        max_items: int | None = None,
        max_cost_usd: float | None = None,
    ) -> models.EvalExperimentEstimate:
        return cast(
            models.EvalExperimentEstimate,
            await super().estimate(
                workflow, dataset, b, max_items=max_items, max_cost_usd=max_cost_usd
            ),
        )

    async def get(self, experiment_id: str) -> models.EvalExperiment:
        return cast(models.EvalExperiment, await super().get(experiment_id))

    async def list(
        self,
        *,
        workflow: str | None = None,
        dataset: str | None = None,
        status: str | models.EvalExperimentStatus | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> models.EvalExperimentList:
        return cast(
            models.EvalExperimentList,
            await super().list(
                workflow=workflow, dataset=dataset, status=status, limit=limit, cursor=cursor
            ),
        )

    def all(
        self,
        *,
        workflow: str | None = None,
        dataset: str | None = None,
        status: str | models.EvalExperimentStatus | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[models.EvalExperiment]:
        """Every experiment the filters match, newest first, without their
        items: :meth:`list` page after page (``limit`` experiments per page)."""
        return _aevery(
            lambda cursor: self.list(
                workflow=workflow, dataset=dataset, status=status, limit=limit, cursor=cursor
            )
        )

    async def cancel(
        self, experiment_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalExperiment:
        return cast(
            models.EvalExperiment,
            await super().cancel(experiment_id, idempotency_key=idempotency_key),
        )

    async def wait(
        self,
        experiment_id: str,
        *,
        timeout: float | None = _EVAL_EXPERIMENT_WAIT_TIMEOUT,
        poll_interval: float = 2.0,
    ) -> models.EvalExperiment:
        """Read the experiment until it ends (``done``, ``failed`` or
        ``cancelled``) and return it. Raises :class:`TimeoutError` when it is
        still open after ``timeout`` seconds (default 1800; ``None`` waits as
        long as it takes)."""
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        while True:
            experiment = await self.get(experiment_id)
            if not _eval_experiment_open(experiment):
                return experiment
            if deadline is not None and loop.time() >= deadline:
                raise _eval_experiment_timeout(experiment_id, experiment)
            await asyncio.sleep(poll_interval)


class _AsyncEvalsNamespace(_EvalsNamespace):
    """Managed evals: traces, labels (thumbs up or down), goldens, runs,
    datasets (:attr:`datasets`), examples of ``examples`` datasets
    (:attr:`examples`) and experiments (:attr:`experiments`). Each method
    returns an awaitable here."""

    datasets: _AsyncEvalDatasetsNamespace
    examples: _AsyncEvalExamplesNamespace
    versions: _AsyncEvalVersionsNamespace
    rights: _AsyncEvalRightsNamespace
    experiments: _AsyncEvalExperimentsNamespace

    def __init__(self, client: _BaseLbbClient) -> None:
        super().__init__(client)
        self.datasets = _AsyncEvalDatasetsNamespace(client)
        self.examples = _AsyncEvalExamplesNamespace(client)
        self.versions = _AsyncEvalVersionsNamespace(client)
        self.rights = _AsyncEvalRightsNamespace(client)
        self.experiments = _AsyncEvalExperimentsNamespace(client)

    async def supports_model_comparison(self) -> bool:
        try:
            await self._client._require_capability(MODEL_COMPARISON_CAPABILITY)
        except LbbCapabilityError:
            return False
        return True

    async def _require_comparison_direction(self) -> None:
        await self._client._require_capability(MODEL_COMPARISON_CAPABILITY)
        await self._client._require_capability(MODEL_COMPARISON_DIRECTION_CAPABILITY)

    async def supports_model_comparison_direction(self) -> bool:
        """Whether the server advertises both comparison reads and per-request direction."""
        try:
            await self._require_comparison_direction()
        except LbbCapabilityError:
            return False
        return True

    async def _ranked_read(self, params: dict[str, Any], read: Callable[[], Any]) -> Any:
        if "direction" not in params:
            return await read()
        await self._require_comparison_direction()
        answer = await read()
        _check_ranking(answer, params)
        return answer

    async def model_table(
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
        return cast(
            EvalModelTable,
            await super().model_table(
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
        )

    async def model_table_pages(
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
    ) -> AsyncIterator[EvalModelTable]:
        while True:
            page = await self.model_table(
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
            )
            yield page
            if not page.has_more or not page.next_cursor:
                return
            cursor = page.next_cursor

    async def model_diff(self, a: str, b: str) -> EvalModelDiff:
        return cast(EvalModelDiff, await super().model_diff(a, b))

    async def model_effects(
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
        return cast(
            EvalModelEffects,
            await super().model_effects(
                column=column,
                metric=metric,
                label=label,
                test=test,
                kind=kind,
                direction=direction,
                family=family,
                limit=limit,
            ),
        )

    async def model_seeds(
        self,
        model_id: str,
        *,
        column: str | None = None,
        metric: str | None = None,
        label: str | None = None,
        test: str | None = None,
        kind: ResultKind | None = None,
    ) -> EvalModelSeeds:
        return cast(
            EvalModelSeeds,
            await super().model_seeds(
                model_id, column=column, metric=metric, label=label, test=test, kind=kind
            ),
        )

    async def model_progress(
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
        return cast(
            EvalModelProgressSeries,
            await super().model_progress(
                column=column,
                metric=metric,
                label=label,
                test=test,
                kind=kind,
                direction=direction,
                color_by=color_by,
            ),
        )

    async def model_best(
        self,
        *,
        column: str | None = None,
        metric: str | None = None,
        label: str | None = None,
        test: str | None = None,
        kind: ResultKind | None = None,
        direction: ModelDirection | None = None,
    ) -> EvalModelBest:
        return cast(
            EvalModelBest,
            await super().model_best(
                column=column, metric=metric, label=label, test=test, kind=kind, direction=direction
            ),
        )

    async def run_models(self) -> models.EvalRunModelList:
        return cast(models.EvalRunModelList, await super().run_models())

    async def get_model(self, model_id: str) -> models.EvalModel:
        return cast(models.EvalModel, await super().get_model(model_id))

    async def estimate_model(self, **kwargs: Any) -> models.EvalModelEstimate:
        return cast(models.EvalModelEstimate, await super().estimate_model(**kwargs))

    async def train_model(self, name: str, **kwargs: Any) -> models.EvalModel:
        return cast(models.EvalModel, await super().train_model(name, **kwargs))

    async def model_logs(
        self, model_id: str, *, cursor: str | None = None
    ) -> models.EvalModelLogs:
        return cast(models.EvalModelLogs, await super().model_logs(model_id, cursor=cursor))

    async def cancel_model(
        self, model_id: str, *, idempotency_key: str | None = None
    ) -> models.EvalModel:
        return cast(
            models.EvalModel,
            await super().cancel_model(model_id, idempotency_key=idempotency_key),
        )

    async def continue_model(self, model_id: str, name: str, **kwargs: Any) -> models.EvalModel:
        return cast(models.EvalModel, await super().continue_model(model_id, name, **kwargs))

    async def start_external_model(self, name: str, **kwargs: Any) -> models.EvalModel:
        return cast(models.EvalModel, await super().start_external_model(name, **kwargs))

    async def update_external_model(self, model_id: str, **kwargs: Any) -> models.EvalModel:
        return cast(models.EvalModel, await super().update_external_model(model_id, **kwargs))

    async def finish_external_model(
        self, model_id: str, status: Literal["done", "failed", "stopped"], **kwargs: Any
    ) -> models.EvalModel:
        return cast(
            models.EvalModel,
            await super().finish_external_model(model_id, status, **kwargs),
        )

    async def log_model_metrics(
        self, model_id: str, points: Sequence[Mapping[str, Any]]
    ) -> models.EvalModelMetricsReceipt:
        return cast(
            models.EvalModelMetricsReceipt,
            await super().log_model_metrics(model_id, points),
        )

    async def note_model(self, model_id: str, **kwargs: Any) -> models.EvalModel:
        return cast(models.EvalModel, await super().note_model(model_id, **kwargs))

    async def report_model_results(
        self, model_id: str, results: Sequence[Mapping[str, Any]]
    ) -> models.EvalModelResultsReceipt:
        return cast(
            models.EvalModelResultsReceipt,
            await super().report_model_results(model_id, results),
        )

    async def import_models(
        self,
        *,
        dry_run: bool,
        datasets: Sequence[Mapping[str, Any]] | None = None,
        models: Sequence[Mapping[str, Any]] | None = None,
        results: Sequence[Mapping[str, Any]] | None = None,
    ) -> _models.EvalModelImportReport:
        return cast(
            _models.EvalModelImportReport,
            await super().import_models(
                dry_run=dry_run, datasets=datasets, models=models, results=results
            ),
        )

    async def start_run(
        self,
        name: str,
        *,
        journal_dir: str | os.PathLike[str] | None = None,
        **model: Any,
    ) -> AsyncModelRun:
        """Start (or resume) a model that runs outside LBB and return a
        :class:`lbb.AsyncModelRun` to log it. The arguments and the journal are those of
        ``LbbClient.evals.start_run``; the methods of the run that send are coroutines."""
        return await AsyncModelRun._begin(self, name, journal_dir, model)


class _AsyncComputeNamespace(_ComputeNamespace):
    __doc__ = _ComputeNamespace.__doc__

    async def gpus(self) -> models.ComputeGpuList:
        return cast(models.ComputeGpuList, await super().gpus())

    async def runs(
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
        return cast(
            models.ComputeRunList,
            await super().runs(
                task=task,
                status=status,
                graph_id=graph_id,
                since=since,
                until=until,
                limit=limit,
                cursor=cursor,
            ),
        )

    def all_runs(
        self,
        *,
        task: str | None = None,
        status: str | None = None,
        graph_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[models.ComputeRun]:
        """Every GPU run :meth:`runs` finds: page after page (``limit`` runs
        per page)."""
        return _aevery(
            lambda cursor: self.runs(
                task=task,
                status=status,
                graph_id=graph_id,
                since=since,
                until=until,
                limit=limit,
                cursor=cursor,
            )
        )


class _AsyncFileChunks:
    """A file's bytes in chunks for the async client, read off the event loop
    and again from the start each time they are iterated (a retry sends the
    file again)."""

    def __init__(self, path: str) -> None:
        self._path = path

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._chunks()

    async def _chunks(self) -> AsyncIterator[bytes]:
        handle = await asyncio.to_thread(open, self._path, "rb")
        try:
            while chunk := await asyncio.to_thread(handle.read, _UPLOAD_CHUNK_BYTES):
                yield chunk
        finally:
            handle.close()


class AsyncLbbClient(_AsyncStarterWorkflowMethods, _BaseLbbClient):
    """Asynchronous client. Usable as an async context manager."""

    entities: _AsyncEntityNamespace
    ontology: _AsyncOntologyNamespace
    integrations: _AsyncIntegrationsNamespace
    query: _AsyncQueryNamespace
    schema: _AsyncSchemaNamespace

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
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
        event_hooks: Mapping[str, list[Callable[[Any], Any]]] | None = None,
        default_consistency: str | None = None,
        integrations_url: str = DEFAULT_INTEGRATIONS_URL,
    ) -> None:
        super().__init__(
            base_url,
            api_key=api_key,
            graph=graph,
            environment=environment,
            api_version=api_version,
            max_retries=max_retries,
            retry_delay=retry_delay,
            retry_budget_ms=retry_budget_ms,
            commit_wait_ms=commit_wait_ms,
            on_retry=on_retry,
            default_consistency=default_consistency,
            integrations_url=integrations_url,
        )
        self.entities = _AsyncEntityNamespace(self)
        self.records = _AsyncRecordsNamespace(self)
        self.ontology = _AsyncOntologyNamespace(self)
        self.query = _AsyncQueryNamespace(self)
        self.schema = _AsyncSchemaNamespace(self)
        self.evals = _AsyncEvalsNamespace(self)
        # Compute: the GPUs a run of a model can use.
        self.compute = _AsyncComputeNamespace(self)
        # Model checks: the call log, the judge's checks, and reviews. Each
        # method returns an awaitable here.
        self.checks = _ChecksNamespace(self)
        self.instructions = _InstructionsNamespace(self)
        # Review: questions for a person, and their answers.
        self.reviews = _AsyncReviewsNamespace(self)
        self.erasures = _ErasuresNamespace(self)
        # Model trials of other models on the graph's uses, and switches.
        self.models = _AsyncModelsNamespace(self)
        self.embeddings = _EmbeddingsNamespace(self)
        # Files of the graph. Each method returns an awaitable here.
        self.files = _FilesNamespace(self)
        # Sandboxes: isolated code runs. Each method returns an awaitable.
        self.sandboxes = _AsyncSandboxes(self)
        self.catalog = CatalogNamespace(self)
        self.access = AccessNamespace(self)
        # Hosted integrations for your end customers, at ``integrations_url``.
        self.integrations = _AsyncIntegrationsNamespace(self)
        self._http = httpx.AsyncClient(
            timeout=timeout, transport=transport, event_hooks=event_hooks
        )
        self._capabilities: set[str] | None = None

    @property
    def workflows(self) -> WorkflowNamespace:
        """Workflows of the graph: start an instance of a workflow definition,
        address one by its id (``handle``), the engine's ``blobs``, and the
        ``tests`` of a workflow. The worker is
        :class:`lbb.workflows.WorkflowWorker`."""
        namespace = self.__dict__.get("_workflows")
        if namespace is None:
            from .workflows._handles import WorkflowNamespace

            namespace = self.__dict__["_workflows"] = WorkflowNamespace(self)
        return cast("WorkflowNamespace", namespace)

    async def _require_capability(self, capability: str) -> None:
        if self._capabilities is None:
            response = (await self.raw_request("GET", "/version")).data
            advertised = (
                response.get("capabilities", [])
                if isinstance(response, Mapping)
                else []
            )
            self._capabilities = (
                set(advertised)
                if isinstance(advertised, list)
                and all(isinstance(item, str) for item in advertised)
                else set()
            )
        if capability not in self._capabilities:
            raise LbbCapabilityError(capability)

    async def submit_import_ndjson(
        self,
        lines: AsyncImportSource,
        *,
        idempotency_key: str,
        batch: int | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
    ) -> models.GraphImportJobAccepted:
        """Stream NDJSON once and enqueue a durable import job."""
        if not idempotency_key.strip():
            raise ValueError(
                "submit_import_ndjson requires a non-empty idempotency_key"
            )
        await self._require_capability("durable_import_jobs_v1")
        # Before the source is read, and the source is closed when the job is
        # refused: nothing of it is consumed.
        try:
            await self._run_flow(self._import_job_guard_flow())
        except LbbError:
            aclose = getattr(lines, "aclose", None)
            if callable(aclose):
                await aclose()
            raise
        content = _aiter_import_ndjson(lines)
        try:
            first = await anext(content)
        except StopAsyncIteration as error:
            raise ValueError(
                "submit_import_ndjson requires at least one NDJSON record or byte chunk"
            ) from error

        async def nonempty_content() -> AsyncIterator[bytes]:
            yield first
            async for chunk in content:
                yield chunk

        return await self._model_request(
            models.GraphImportJobAccepted,
            "POST",
            "/v1/graph/import-jobs",
            params={"batch": batch, "strict": strict, "observed_at": observed_at},
            content=nonempty_content(),
            content_type="application/x-ndjson",
            idempotency_key=idempotency_key,
            options={"max_retries": 0, "retry": False},
        )

    async def get_import_job(self, job_id: str) -> models.GraphImportJobStatus:
        await self._require_capability("durable_import_jobs_v1")
        return await self._model_request(
            models.GraphImportJobStatus,
            "GET",
            "/v1/graph/import-jobs",
            params={"job_id": job_id},
        )

    async def cancel_import_job(
        self, job_id: str
    ) -> models.GraphImportJobCancelResponse:
        await self._require_capability("durable_import_jobs_v1")
        return await self._model_request(
            models.GraphImportJobCancelResponse,
            "DELETE",
            "/v1/graph/import-jobs",
            params={"job_id": job_id},
        )

    async def wait_for_import_job(
        self,
        job_id: str,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
    ) -> models.GraphImportJobStatus:
        if poll_interval < 0:
            raise ValueError("poll_interval must be non-negative")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        terminal = {
            models.GraphImportJobState.succeeded,
            models.GraphImportJobState.failed,
            models.GraphImportJobState.cancelled,
        }
        while True:
            status = await self.get_import_job(job_id)
            if status.state in terminal:
                return status
            if deadline is not None and loop.time() >= deadline:
                raise TimeoutError(f"timed out waiting for durable import job {job_id}")
            await asyncio.sleep(poll_interval)

    def graph(self, name: str) -> _AsyncGraphNamespace:
        return _AsyncGraphNamespace(self, name)

    async def create_graph(self) -> models.CreateGraphResponse:
        return cast(models.CreateGraphResponse, await super().create_graph())

    async def delete_graph(self, *, confirm: str) -> models.GraphDeleteResponse:
        return cast(
            models.GraphDeleteResponse, await super().delete_graph(confirm=confirm)
        )

    async def workflow_delete_instance(
        self, workflow_id: str
    ) -> models.WorkflowInstanceDeleteResponse:
        return cast(
            models.WorkflowInstanceDeleteResponse,
            await super().workflow_delete_instance(workflow_id),
        )

    async def fork_graph(self, src: str, dst: str) -> models.GraphForkResponse:
        return cast(models.GraphForkResponse, await super().fork_graph(src, dst))

    async def reload(
        self,
        lines: Sequence[Mapping[str, Any]] | str,
        *,
        confirm: str,
        dry_run: bool | None = None,
        strict: bool | None = None,
        observed_at: str | None = None,
        idempotency_key: str | None = None,
    ) -> models.GraphReloadResponse:
        return cast(
            models.GraphReloadResponse,
            await super().reload(
                lines,
                confirm=confirm,
                dry_run=dry_run,
                strict=strict,
                observed_at=observed_at,
                idempotency_key=idempotency_key,
            ),
        )

    async def commit_model(
        self, body: Body, *, idempotency_key: str | None = None
    ) -> models.GraphCommitResponse:
        return cast(
            models.GraphCommitResponse,
            await super().commit_model(body, idempotency_key=idempotency_key),
        )

    async def commit_dry_run_model(
        self, body: Body
    ) -> models.GraphCommitDryRunResponse:
        return cast(
            models.GraphCommitDryRunResponse, await super().commit_dry_run_model(body)
        )

    async def train_submit(
        self, body: Body, *, idempotency_key: str
    ) -> models.TrainModelJobStatusResponse:
        return cast(
            models.TrainModelJobStatusResponse,
            await super().train_submit(body, idempotency_key=idempotency_key),
        )

    async def train_job(self, job_id: str) -> models.TrainModelJobStatusResponse:
        return cast(models.TrainModelJobStatusResponse, await super().train_job(job_id))

    async def search_feedback_export(self) -> models.SearchFeedbackExportResponse:
        return cast(
            models.SearchFeedbackExportResponse,
            await super().search_feedback_export(),
        )

    async def search_feedback_summary(self) -> models.SearchFeedbackSummaryResponse:
        return cast(
            models.SearchFeedbackSummaryResponse,
            await super().search_feedback_summary(),
        )

    async def sparql_select_model(self, body: Body) -> models.SparqlSelectResponse:
        return cast(
            models.SparqlSelectResponse, await super().sparql_select_model(body)
        )

    async def sparql_namespace(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> Any:
        """Query a customer namespace; retain environment scope and source versions."""
        return await super().sparql_namespace(body, options=options)

    async def sparql_namespace_model(
        self, body: Body, *, options: RequestOptions | None = None
    ) -> models.NamespaceQueryResponse:
        """Validate a namespace-query envelope, retaining decimal-string epochs."""
        return cast(
            models.NamespaceQueryResponse,
            await super().sparql_namespace_model(body, options=options),
        )

    async def ontology_conformance_model(
        self, *, consistency: str | None = None
    ) -> models.SchemaAuditReport:
        return cast(
            models.SchemaAuditReport,
            await super().ontology_conformance_model(consistency=consistency),
        )

    async def ontology_view_model(self, *, counts: bool = False) -> models.OntologyView:
        return cast(
            models.OntologyView, await super().ontology_view_model(counts=counts)
        )

    async def metadata_model(self) -> models.GraphMetadataResponse:
        return cast(models.GraphMetadataResponse, await super().metadata_model())

    async def publication_status_model(self) -> models.PublicationStatusResponse:
        return cast(
            models.PublicationStatusResponse,
            await super().publication_status_model(),
        )

    async def activity_model(self) -> models.GraphActivityResponse:
        return cast(models.GraphActivityResponse, await super().activity_model())

    async def wait_for_published(
        self,
        target_seq: int,
        *,
        timeout: float = 30.0,
        poll_interval: float = 0.25,
    ) -> models.PublicationStatusResponse:
        """Wait until reconciliation folds ``target_seq`` into the RDF base."""
        if target_seq < 0:
            raise ValueError("target_seq must be non-negative")
        if timeout < 0 or poll_interval < 0:
            raise ValueError("timeout and poll_interval must be non-negative")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            status = await self._model_request(
                models.PublicationStatusResponse,
                "GET",
                "/v1/graph/publication-status",
                options={"max_retries": 0},
            )
            if _publication_reached(status, target_seq):
                return status
            if status.state == models.PublicationState.blocked:
                raise RuntimeError(
                    f"publication blocked at {status.current_stage or 'unknown stage'}: "
                    f"{status.retry.message}"
                )
            now = loop.time()
            if now >= deadline:
                raise TimeoutError(
                    f"publication did not reach {target_seq} within {timeout}s "
                    f"(state={status.state.value}, head={status.head_seq}, "
                    f"target={status.target_seq}, published={status.published_seq}, "
                    f"stage={status.current_stage or 'unknown'})"
                )
            retry_after = status.retry.retry_after_ms / 1000
            await asyncio.sleep(min(max(poll_interval, retry_after), deadline - now))

    async def import_rdf_many(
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
        return await _import_rdf_many(
            self,
            documents,
            format=format,
            base_iri=base_iri,
            graph_uri=graph_uri,
            blank_node_scope=blank_node_scope,
            batch=batch,
            strict=strict,
            observed_at=observed_at,
            resource_type=resource_type,
            edge_idempotency=edge_idempotency,
            idempotency_key=idempotency_key,
        )

    async def summary_model(self) -> models.GraphSummaryResponse:
        return cast(models.GraphSummaryResponse, await super().summary_model())

    async def read_snapshot_model(self) -> models.PublishedReadStatusResponse:
        return cast(
            models.PublishedReadStatusResponse,
            await super().read_snapshot_model(),
        )

    async def schema_summary_model(self) -> models.RdfSchemaSummaryResponse:
        return cast(
            models.RdfSchemaSummaryResponse,
            await super().schema_summary_model(),
        )

    async def planner_stats_model(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> models.PlannerStatsResponse:
        return cast(
            models.PlannerStatsResponse,
            await super().planner_stats_model(cursor=cursor, limit=limit),
        )

    async def list_graphs_model(self) -> models.GraphListResponse:
        return cast(models.GraphListResponse, await super().list_graphs_model())

    async def model_activity(self, month: str | None = None) -> Any:
        return await super().model_activity(month)

    async def model_activity_model(
        self, month: str | None = None
    ) -> models.ModelActivityResponse:
        return cast(
            models.ModelActivityResponse, await super().model_activity_model(month)
        )

    async def daily_activity(
        self,
        month: str | None = None,
        *,
        only_graph: str | None = None,
        only_namespace: str | None = None,
    ) -> Any:
        return await super().daily_activity(
            month, only_graph=only_graph, only_namespace=only_namespace
        )

    async def daily_activity_model(
        self,
        month: str | None = None,
        *,
        only_graph: str | None = None,
        only_namespace: str | None = None,
    ) -> models.DailyActivityResponse:
        return cast(
            models.DailyActivityResponse,
            await super().daily_activity_model(
                month, only_graph=only_graph, only_namespace=only_namespace
            ),
        )

    async def model_budget(self, month: str | None = None) -> Any:
        return await super().model_budget(month)

    async def model_budget_model(
        self, month: str | None = None
    ) -> models.ModelBudgetResponse:
        return cast(
            models.ModelBudgetResponse,
            await super().model_budget_model(month),
        )

    def workflow_turn_reader(self, task: Body) -> AsyncWorkflowTurnReader:
        """Bind SELECT/ASK to a task claimed with include_execution_credential.

        Requires its issued execution credential; never falls back to this
        client's API key for reads. Keep heartbeats/checkpoints on this client.
        """
        return AsyncWorkflowTurnReader(self, task)

    async def raw_request(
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
    ) -> RawLbbResponse:
        return await self._send(
            method,
            path,
            f"{self._base_url}{path}",
            params=params,
            body=body,
            content=content,
            content_type=content_type,
            idempotency_key=idempotency_key,
            options=options,
        )

    async def _integrations_call(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
    ) -> Any:
        response = await self._send(
            method,
            path,
            f"{self._integrations_url}{path}",
            params=params,
            body=body,
            idempotency_key=idempotency_key,
            options=options,
            scoped=False,
        )
        return response.data

    async def _send(
        self,
        method: str,
        path: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        content: Any | None = None,
        content_type: str | None = None,
        idempotency_key: str | None = None,
        options: RequestOptions | None = None,
        scoped: bool = True,
        binary: bool = False,
    ) -> RawLbbResponse:
        request_options = options or {}
        kwargs = self._request_kwargs(
            params=params,
            body=body,
            content=content,
            content_type=content_type,
            idempotency_key=idempotency_key,
            headers=request_options.get("headers"),
            scoped=scoped,
            graph_scoped=path not in {"/v1/query/namespace", "/v1/sandboxes"} and not path.startswith("/v1/sandboxes/"),
        )
        if "timeout" in request_options:
            kwargs["timeout"] = request_options["timeout"]
        response: httpx.Response | None = None
        retry = request_options.get("retry", _retry_allowed(method, idempotency_key))
        max_retries = request_options.get("max_retries", self._max_retries)
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        retry_budget_ms = request_options.get("retry_budget_ms", self._retry_budget_ms)
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        # Deadline is the binding limit; `max_retries` is a secondary safety cap.
        deadline = started_at + max(0.0, retry_budget_ms) / 1000.0
        # The wait for a commit that runs on (`429 commit_in_progress`) has its
        # own bound and spends no retry.
        commit_wait_ms = request_options.get("commit_wait_ms", self._commit_wait_ms)
        commit_deadline = started_at + max(0.0, commit_wait_ms) / 1000.0
        commit_wait_over = False
        attempts = 0
        for attempt in range(max_retries + 1):
            attempts += 1
            try:
                response = await self._http.request(method, url, **kwargs)
                # The same request goes again, with the same key and body, until
                # the commit answers or the wait is over.
                while _is_commit_in_progress(response) and _retries_status(
                    retry, response.status_code
                ):
                    wait = _commit_in_progress_delay_seconds(response)
                    if loop.time() + wait > commit_deadline:
                        commit_wait_over = True
                        break
                    self._emit_retry(
                        method,
                        path,
                        attempt=attempts,
                        status_code=response.status_code,
                        error_code="commit_in_progress",
                        delay_seconds=wait,
                        elapsed_ms=(loop.time() - started_at) * 1000,
                    )
                    await asyncio.sleep(wait)
                    attempts += 1
                    response = await self._http.request(method, url, **kwargs)
            except httpx.RequestError as transport_error:
                _mark_transport_failure(transport_error)
                if not (_retries_transport_error(retry) and attempt < max_retries):
                    raise
                delay = _jittered_backoff(self._retry_delay, attempt)
                if loop.time() + delay > deadline:
                    raise
                self._emit_retry(
                    method,
                    path,
                    attempt=attempts,
                    status_code=None,
                    error_code=None,
                    delay_seconds=delay,
                    elapsed_ms=(loop.time() - started_at) * 1000,
                )
                await asyncio.sleep(delay)
                continue
            if response.status_code // 100 == 2 or not _retryable(response.status_code):
                break
            # The commit wait is over: the `429 commit_in_progress` is raised as
            # it is, and the client's other retries are not spent on it.
            if commit_wait_over:
                break
            if (
                not _retries_status(retry, response.status_code)
                or attempt >= max_retries
            ):
                break
            # Honor the server's typed body verdict: a terminal error
            # (`retryable: false`, e.g. an exhausted quota) is surfaced at once
            # rather than retried to the budget.
            if _body_marks_terminal(response):
                break
            delay = _retry_delay_seconds(response, self._retry_delay, attempt)
            if loop.time() + delay > deadline:
                break
            self._emit_retry(
                method,
                path,
                attempt=attempts,
                status_code=response.status_code,
                error_code=_error_body_field(response, "code"),
                delay_seconds=delay,
                elapsed_ms=(loop.time() - started_at) * 1000,
            )
            await asyncio.sleep(delay)
        assert response is not None
        return _raw_response(
            response,
            attempts=attempts,
            elapsed_ms=(loop.time() - started_at) * 1000,
            binary=binary,
        )

    async def _event_stream(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Body | None = None,
        options: RequestOptions | None = None,
        json_event: str | None = None,
        on_open: Callable[[httpx.Response], None] | None = None,
    ) -> AsyncGenerator[tuple[str, str], None]:
        """Async :meth:`LbbClient._event_stream`: one request, never
        retried, its server-sent events as ``(event, data)``."""
        request_options = options or {}
        kwargs = self._request_kwargs(
            params=params,
            body=body,
            content=None,
            content_type=None,
            idempotency_key=None,
            headers={"accept": "text/event-stream", **request_options.get("headers", {})},
        )
        if "timeout" in request_options:
            kwargs["timeout"] = request_options["timeout"]
        async with self._http.stream(method, f"{self._base_url}{path}", **kwargs) as response:
            if on_open is not None:
                on_open(response)
            content_type = response.headers.get("content-type", "").lower()
            if response.status_code // 100 != 2 or "text/event-stream" not in content_type:
                await response.aread()
                _raw_response(response)
                if json_event is not None and response.text.strip():
                    yield json_event, response.text
                return
            parser = _SseParser()
            decoder = _sse_decoder()
            async for chunk in response.aiter_bytes():
                for item in parser.feed(decoder.decode(chunk)):
                    yield item
            for item in parser.feed(decoder.decode(b"", final=True)):
                yield item

    async def _ask_events(
        self,
        body: dict[str, Any],
        params: Mapping[str, Any] | None,
        options: RequestOptions | None,
    ) -> AsyncGenerator[QueryAskStreamEvent, None]:
        """The events of ``POST /v1/query/ask`` as an async stream."""
        opened: list[httpx.Response] = []
        stream = self._event_stream(
            "POST",
            "/v1/query/ask",
            params=params,
            body=body,
            options=options,
            # A server without streams answers with the response itself.
            json_event="done",
            on_open=opened.append,
        )
        try:
            async for name, text in stream:
                request_id = opened[0].headers.get("x-request-id") if opened else None
                event = _ask_stream_event(name, text, request_id)
                if event is None:
                    continue
                yield event
                if event.event == "done":
                    return
        finally:
            await stream.aclose()
        raise httpx.RemoteProtocolError(
            _ASK_STREAM_ENDED, request=opened[0].request if opened else None
        )

    async def _flow_request(self, step: _Step) -> Any:
        if step.model is not None:
            return await self._model_request(
                step.model,
                step.method,
                step.path,
                params=step.params,
                body=step.body,
                idempotency_key=step.idempotency_key,
            )
        return await self._request(
            step.method,
            step.path,
            params=step.params,
            body=step.body,
            idempotency_key=step.idempotency_key,
        )

    async def _run_flow(self, flow: Generator[_Step, Any, Any]) -> Any:
        try:
            step = next(flow)
            while True:
                try:
                    result = await self._flow_request(step)
                except LbbError as error:
                    step = flow.throw(error)
                else:
                    step = flow.send(result)
        except StopIteration as done:
            return done.value
        finally:
            flow.close()

    async def _request(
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
        response = await self.raw_request(
            method,
            path,
            params=params,
            body=body,
            content=content,
            content_type=content_type,
            idempotency_key=idempotency_key,
            options=options,
        )
        return response.data

    async def _model_request(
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
    ) -> ModelT:
        return _parse_model(
            model_cls,
            await self._request(
                method,
                path,
                params=params,
                body=body,
                content=content,
                content_type=content_type,
                idempotency_key=idempotency_key,
                options=options,
            ),
        )

    async def _bytes_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        options: RequestOptions | None = None,
    ) -> bytes:
        response = await self._send(
            method,
            path,
            f"{self._base_url}{path}",
            params=params,
            options=options,
            binary=True,
        )
        return cast(bytes, response.data)

    def _path_content(self, path: str) -> Any:
        return _AsyncFileChunks(path)

    async def _download_request(
        self,
        path: str,
        dest: str | os.PathLike[str],
        *,
        params: Mapping[str, Any] | None = None,
        options: RequestOptions | None = None,
    ) -> int:
        request_options = options or {}
        kwargs = self._request_kwargs(
            params=params,
            body=None,
            content=None,
            content_type=None,
            idempotency_key=None,
            headers=request_options.get("headers"),
        )
        if "timeout" in request_options:
            kwargs["timeout"] = request_options["timeout"]
        max_retries = request_options.get("max_retries", self._max_retries)
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        retry_budget_ms = request_options.get("retry_budget_ms", self._retry_budget_ms)
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + max(0.0, retry_budget_ms) / 1000.0
        url = f"{self._base_url}{path}"
        attempt = 0
        while True:
            delay: float | None = None
            answered = False
            try:
                async with self._http.stream("GET", url, **kwargs) as response:
                    answered = True
                    if response.status_code // 100 == 2:
                        handle, temp = _open_download(dest)
                        written = 0
                        try:
                            with handle:
                                async for chunk in response.aiter_bytes():
                                    handle.write(chunk)
                                    written += len(chunk)
                            os.replace(temp, os.fspath(dest))
                        except BaseException:
                            _discard_download(temp)
                            raise
                        return written
                    await response.aread()
                    if (
                        _retryable(response.status_code)
                        and attempt < max_retries
                        and not _body_marks_terminal(response)
                    ):
                        delay = _retry_delay_seconds(response, self._retry_delay, attempt)
                        if loop.time() + delay > deadline:
                            delay = None
                    if delay is None:
                        _raw_response(response)
                        raise AssertionError("a non-2xx answer raises")
                    self._emit_retry(
                        "GET",
                        path,
                        attempt=attempt + 1,
                        status_code=response.status_code,
                        error_code=_error_body_field(response, "code"),
                        delay_seconds=delay,
                        elapsed_ms=(loop.time() - started_at) * 1000,
                    )
            except httpx.TransportError as transport_error:
                _mark_transport_failure(transport_error)
                # Only a failure before the answer starts is retried. A
                # transfer that broke raises, and leaves nothing at ``dest``.
                if answered or attempt >= max_retries:
                    raise
                delay = _jittered_backoff(self._retry_delay, attempt)
                if loop.time() + delay > deadline:
                    raise
            assert delay is not None
            await asyncio.sleep(delay)
            attempt += 1

    async def _file_head_request(
        self,
        path: str,
        sha256: str,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = await self._send(
            "HEAD",
            path,
            f"{self._base_url}{path}",
            params=params,
            binary=True,
        )
        return _file_head(response.headers, sha256)

    async def _page_request(
        self, row_model: type[RowT], payload: Any
    ) -> ListPage[RowT]:
        if inspect.isawaitable(payload):
            payload = await payload
        return ListPage.from_payload(payload, row_model)

    async def sparql(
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
    ) -> SparqlResults:
        """Async :meth:`LbbClient.sparql`: run SPARQL text, return parsed results."""
        envelope = await self._sparql_text_envelope(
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
        return SparqlResults.from_envelope(envelope)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncLbbClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()
