"""Unit tests for the HTTP client using httpx's MockTransport (no server)."""

from __future__ import annotations

import inspect
import json
import unittest
from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import httpx
from pydantic import ValidationError

import lbb.models as model_module
from lbb import (
    RESET,
    AsyncLbbClient,
    LbbCapabilityError,
    LbbClient,
    LbbError,
    QueryAskResult,
    RetryEvent,
    __version__,
)
from lbb.models import (
    AddEntityTypeOp,
    AdditiveOntologyEvolveRequest,
    CreateGraphResponse,
    GraphDeleteResponse,
    GraphForkResponse,
    GraphReloadResponse,
    GraphSummaryResponse,
    OntologyChangeSuggestion,
    OntologyChangeSuggestionList,
    OntologyDraft,
    OntologyEvolveRequest,
    OntologySuggestionBatchResponse,
    OntologySuggestionPatternList,
    SchemaBundleView,
    SearchFeedbackExportResponse,
    SearchFeedbackSummaryResponse,
    SparqlSelectResponse,
    TrainModelJobStatusResponse,
    TripletCommitFile,
    WidenRelationOp,
    WorkflowInstanceDeleteResponse,
    WorkflowSignalRequest,
)

SNAPSHOT = {"commit_seq": 7, "compacted_seq": 7}
GRAPH = {"tenant_id": "tenant", "graph_id": "main", "branch_id": "main"}


ResponseSpec = dict[str, Any]

# `429 commit_in_progress`: the commit runs on; the same request finds it.
COMMIT_IN_PROGRESS: ResponseSpec = {
    "status": 429,
    "headers": {"retry-after": "0"},
    "json": {
        "error": {
            "type": "api_error",
            "code": "commit_in_progress",
            "message": "Your commit is still running. Send the same request with the same Idempotency-Key.",
            "retryable": True,
            "retry_after_seconds": 2,
        }
    },
}


def summary_payload() -> dict[str, Any]:
    return {
        "snapshot": SNAPSHOT,
        "ontology_version": 3,
        "entity_count": 2,
        "observation_count": 1,
        "edge_event_count": 4,
        "current_edge_count": 3,
        "entity_types": [{"name": "SERVICE", "count": 2}],
        "relations": [{"name": "CALLS", "count": 3}],
    }


def publication_status_payload(
    state: str,
    *,
    head_seq: int = 7,
    target_seq: int = 7,
    published_seq: int = 0,
    stage: str | None = None,
) -> dict[str, Any]:
    return {
        "state": state,
        "epoch": 1,
        "head_seq": head_seq,
        "head_generation": head_seq,
        "target_seq": target_seq,
        "target_head_generation": target_seq,
        "published_seq": published_seq,
        "published_generation": published_seq or None,
        "lag_commits": max(0, target_seq - published_seq),
        "current_stage": stage,
        "last_progress_at_micros": 42,
        "retry": {
            "retry_after_ms": 0,
            "eventual_read_available": published_seq > 0,
            "message": "wait" if state != "blocked" else "inspect the failed job",
        },
    }


def entity_list_payload() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "e1",
                "entity_type": "SERVICE",
                "name": "auth-service",
                "aliases": [],
                "created_at_commit": 1,
                "out_degree": 2,
                "in_degree": 0,
                "observation_count": 1,
                "attributes": {"slo": 0.999},
            }
        ],
        "has_more": False,
        "next_cursor": None,
        "snapshot": SNAPSHOT,
        "total_count": 1,
    }


def edge_list_payload() -> dict[str, Any]:
    entity = {"id": "e1", "type": "SERVICE", "name": "auth-service"}
    peer = {"id": "e2", "type": "DATABASE", "name": "user-db"}
    return {
        "object": "list",
        "data": [
            {
                "edge_event_id": "edge1",
                "source": entity,
                "relation": {"id": 1, "name": "WRITES_TO"},
                "target": peer,
                "confidence": 0.93,
                "valid_time": {"granularity": "instant"},
                "evidence": [],
                "reducer": "latest",
                "superseded": [],
            }
        ],
        "has_more": False,
        "next_cursor": None,
        "snapshot": SNAPSHOT,
        "total_count": 1,
    }


def schema_view_payload() -> dict[str, Any]:
    return {
        "graph": GRAPH,
        "ontology_version": 3,
        "enforce_mode": "warn",
        "classes": [],
        "relations": [],
        "shape_count": 1,
        "constraint_shape_count": 1,
    }


def sparql_select_payload() -> dict[str, Any]:
    return {
        "snapshot": SNAPSHOT,
        "vars": ["svc"],
        "solutions": [],
        "row_page": {
            "returned": 0,
            "total": 0,
            "offset": 0,
            "limit": 25,
            "has_more": False,
        },
    }


def backfill_status_payload(status: str) -> dict[str, Any]:
    result = None
    if status == "succeeded":
        result = {
            "batches": 2,
            "continuation": None,
            "embedded": 8,
            "entities_total": 10,
            "failed": 0,
            "final_index_job_id": "index-1",
            "index_lineage": None,
            "indexed_commit_seq": 7,
            "missing": 1,
            "model_id": "stored",
            "processed": 10,
            "skipped": 1,
            "source_commit_seq": 7,
            "source_snapshot_token": "snapshot:7",
            "truncated": False,
        }
    return {
        "attempts": 1,
        "enqueued_at_micros": 1,
        "graph": GRAPH,
        "idempotency_key": "backfill-1",
        "job_id": "backfill-job-1",
        "progress": None,
        "result": result,
        "status": status,
        "terminal_error": None,
        "updated_at_micros": 2,
    }


def sparql_text_envelope(snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """A one-row ``/v1/query/sparql-text`` envelope, with an optional snapshot."""
    envelope: dict[str, Any] = {
        "results": json.dumps(
            {
                "head": {"vars": ["s"]},
                "results": {"bindings": [{"s": {"type": "uri", "value": "x"}}]},
            }
        ),
        "row_page": {
            "returned": 1,
            "total": 1,
            "offset": 0,
            "limit": 50,
            "has_more": False,
        },
    }
    if snapshot is not None:
        envelope["snapshot"] = snapshot
    return envelope


def search_sparql_envelope() -> dict[str, Any]:
    """A ``/v1/query/sparql-text`` envelope of a query with a search triple."""
    envelope = sparql_text_envelope()
    envelope["search"] = {
        "plan": "filter_first",
        "top": 3,
        "hits": 1,
        "complete": True,
        "allowed": 25,
        "candidates": 25,
        "rounds": 1,
        "clusters_probed": 4,
        "entries_considered": 25,
        "embeddings": ["product"],
        "model_id": "openai/text-embedding-3-small",
        "lag_commits": 0,
        "timings": {"total_ms": 17},
        "usage": {"texts": 1, "tokens_estimate": 4, "cost_usd_estimate": 0},
    }
    envelope["trace_id"] = "tr_1"
    return envelope


def entity_detail_payload() -> dict[str, Any]:
    entity = {"id": "e1", "type": "Ticket", "name": "Login fails"}
    return {
        "snapshot": SNAPSHOT,
        "entity": entity,
        "attributes": {"priority": "high"},
        "metadata": {"entity": entity, "snapshot": SNAPSHOT, "object_kind": "unavailable"},
        "current_state": [],
        "outgoing": [],
        "incoming": [],
        "history": [],
        "observations": [],
        "rdf_relations": {"outgoing": [], "incoming": []},
        "unavailable_sections": ["history"],
    }


def record_read_payload() -> dict[str, Any]:
    return {
        "object": "record", "version": "records/1",
        "id": "https://example.org/people/alice", "snapshot": SNAPSHOT,
        "schema_revision": None, "schema_binding": "snapshot_unavailable",
        "types": [], "outgoing": [], "incoming": [], "assertions": [], "complete": True,
        "properties": [{
            "subject": {"@id": "https://example.org/people/alice"},
            "predicate": "https://example.org/id",
            "object": {"@value": "9007199254740993", "@type": "http://www.w3.org/2001/XMLSchema#integer"},
        }],
    }


def capturing_transport(
    captured: list[httpx.Request],
    responses: ResponseSpec | list[ResponseSpec] | None = None,
) -> httpx.MockTransport:
    queue = list(
        responses if isinstance(responses, list) else [responses or {"json": {}}]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        item = queue.pop(0) if queue else {"json": {}}
        status = item.get("status", 200)
        headers = item.get("headers", {})
        if "text" in item:
            return httpx.Response(status, text=item["text"], headers=headers)
        return httpx.Response(status, json=item.get("json", {}), headers=headers)

    return httpx.MockTransport(handler)


# The request each starter workflow method sends, in the order that
# ``call_each_starter_workflow_method`` calls them.
STARTER_WORKFLOW_ROUTES = [
    ("GET", "/v1/workflows/starters"),
    ("GET", "/v1/workflows/triggered"),
    ("GET", "/v1/workflows/triggered"),
    ("PUT", "/v1/workflows/triggered"),
    ("POST", "/v1/workflows/triggered/preview"),
    ("POST", "/v1/workflows/triggered/refresh"),
    ("POST", "/v1/workflows/triggered/pause"),
    ("DELETE", "/v1/workflows/triggered"),
]
USE_FIT_BODY = {
    "starter": "ontology.fit",
    "watch": {"class": "Interview", "fields": ["transcript"]},
    "params": {"context": "employee interviews"},
}
PREVIEW_EMBED_BODY = {
    "starter": "search.embed",
    "watch": {"class": "Ticket"},
    "sample": 3,
    "iris": ["https://x.test/e/1"],
}


def call_each_starter_workflow_method(target: Any) -> None:
    """Call each starter workflow method of a client or a ``graph(name)``."""
    target.workflow_starters()
    target.triggered_workflows()
    target.triggered_workflow("ontology.fit", "interview")
    target.use_workflow_starter(
        "ontology.fit",
        class_="Interview",
        fields=["transcript"],
        params={"context": "employee interviews"},
    )
    target.preview_triggered_workflow(
        "search.embed", class_="Ticket", sample=3, iris=["https://x.test/e/1"]
    )
    target.refresh_triggered_workflow("ontology.fit", "interview")
    target.pause_triggered_workflow("workflow", "notes")
    target.delete_triggered_workflow("ontology.fit", "interview")


def assert_starter_workflow_requests(
    test: unittest.TestCase, seen: list[httpx.Request], graph: str
) -> None:
    """Check the requests of ``call_each_starter_workflow_method``."""
    test.assertEqual(
        [(request.method, request.url.path) for request in seen],
        STARTER_WORKFLOW_ROUTES,
    )
    fit = {"graph": graph, "starter": "ontology.fit", "name": "interview"}
    test.assertEqual(
        [dict(request.url.params) for request in seen],
        [
            {"graph": graph},
            {"graph": graph},
            fit,
            {"graph": graph},
            {"graph": graph},
            fit,
            {"graph": graph, "starter": "workflow", "name": "notes"},
            {**fit, "confirm": "interview"},
        ],
    )
    test.assertEqual(json.loads(seen[3].content), USE_FIT_BODY)
    test.assertEqual(json.loads(seen[4].content), PREVIEW_EMBED_BODY)
    test.assertEqual(json.loads(seen[6].content), {"paused": True})


class SyncClientTests(unittest.TestCase):
    def test_generated_models_exclude_retired_request_time_shacl_dtos(self) -> None:
        retired = [
            "ShaclQueryRequest",
            "ShaclNodeShape",
            "ShaclValidationReport",
            "ShaclViolation",
        ]
        self.assertEqual([name for name in retired if hasattr(model_module, name)], [])

    def test_durable_import_capability_gates_and_streams(self) -> None:
        seen: list[httpx.Request] = []
        produced = 0

        def lines() -> Any:
            nonlocal produced
            produced += 1
            yield {"type": "Service", "name": "api", "properties": {}}
            produced += 1
            yield b'{"type":"Service","name":"db","properties":{}}'

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/version":
                return httpx.Response(
                    200, json={"capabilities": ["durable_import_jobs_v1"]}
                )
            request.read()
            return httpx.Response(
                202,
                json={
                    "job_id": "import:1",
                    "state": "queued",
                    "idempotent_replay": False,
                    "upload_bytes": len(request.content),
                },
            )

        with LbbClient("http://h", transport=httpx.MockTransport(handler)) as client:
            accepted = client.submit_import_ndjson(lines(), idempotency_key="source:1")

        self.assertEqual(accepted.job_id, "import:1")
        self.assertEqual(produced, 2)
        # The dry run that learns the kind of graph comes before the upload.
        self.assertEqual(seen[1].url.path, "/v1/graph/commit")
        self.assertEqual(seen[1].url.params["dry_run"], "true")
        upload = seen[2]
        self.assertEqual(upload.url.path, "/v1/graph/import-jobs")
        self.assertEqual(upload.headers["idempotency-key"], "source:1")
        self.assertEqual(upload.headers["content-type"], "application/x-ndjson")
        self.assertEqual(len(upload.content.splitlines()), 2)

    def test_durable_import_does_not_fallback_without_capability(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": {"capabilities": []}}),
        ) as client:
            with self.assertRaises(LbbCapabilityError):
                client.submit_import_ndjson([], idempotency_key="source:2")
        self.assertEqual([request.url.path for request in seen], ["/version"])

    def test_durable_import_rejects_empty_source_before_post(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, {"json": {"capabilities": ["durable_import_jobs_v1"]}}
            ),
        ) as client:
            with self.assertRaisesRegex(ValueError, "requires at least one NDJSON"):
                client.submit_import_ndjson([], idempotency_key="source:empty")
        # The capability check and the dry run that learns the kind of graph.
        self.assertEqual(
            [request.url.path for request in seen], ["/version", "/v1/graph/commit"]
        )

    def test_metadata_exposes_only_bounded_index_detail_option(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen)
        ) as client:
            client.metadata()
            client.metadata(
                include_indexes=False,
            )

        self.assertEqual(dict(seen[0].url.params), {"graph": "g"})
        self.assertEqual(
            dict(seen[1].url.params),
            {
                "graph": "g",
                "include_indexes": "false",
            },
        )

    def test_create_graph_uses_http_scope_and_returns_typed_response(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "commit_seq": 0,
            "graph": {
                "tenant_id": "tenant",
                "graph_id": "research",
                "branch_id": "main",
            },
            "ontology_version": 1,
        }
        with LbbClient(
            "http://h",
            graph="research",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            result = client.create_graph()

        self.assertIsInstance(result, CreateGraphResponse)
        self.assertEqual(result.graph.graph_id, "research")
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(str(seen[0].url).split("?")[0], "http://h/v1/graph/create")
        self.assertEqual(dict(seen[0].url.params), {"graph": "research"})

    def test_namespace_facts_create_injects_auth_scope_version_and_idempotency(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h:7400/",
            api_key="lbb_sk_test",
            transport=capturing_transport(
                seen, {"json": {"commit": {"commit_seq": 1}}}
            ),
        ) as client:
            result = client.graph("main").facts.create(
                {"triplets": []}, idempotency_key="ik_py_1"
            )

        self.assertEqual(result["commit"]["commit_seq"], 1)
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(
            str(request.url).split("?")[0], "http://h:7400/v1/graph/commit"
        )
        self.assertEqual(dict(request.url.params), {"graph": "main"})
        self.assertEqual(request.headers["authorization"], "Bearer lbb_sk_test")
        self.assertEqual(request.headers["lbb-version"], "2026-10-27")
        self.assertEqual(request.headers["idempotency-key"], "ik_py_1")
        self.assertEqual(json.loads(request.content), {"triplets": []})

    def test_facts_create_accepts_flat_entity_properties_in_the_model(self) -> None:
        # The flat `{ field: value }` map validates as the generated model and
        # reaches the wire unchanged, next to the verbose `{field, value}` list.
        ticket = {"type": "Ticket", "key": "4821", "name": "login fails after 3.1"}
        flat = {
            "description": "Sent back to the login screen.",
            "priority": 2,
            "score": 0.5,
            "open": True,
            "labels": ["auth", "3.1"],
            "builds": [310, 311],
        }
        verbose = [{"field": "priority", "value": {"i64": 2}}]
        body = TripletCommitFile.model_validate(
            {
                "entity_properties": [
                    {**ticket, "properties": flat},
                    {**ticket, "properties": verbose},
                ]
            }
        )
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, {"json": {"commit": {"commit_seq": 1}}}
            ),
        ) as client:
            client.graph("main").facts.create(body, idempotency_key="ik_flat")

        sent = json.loads(seen[0].content)["entity_properties"]
        self.assertEqual(sent[0]["properties"], flat)
        self.assertEqual(sent[1]["properties"], verbose)
        # A flat value is a scalar or an array, never a typed object.
        with self.assertRaises(ValidationError):
            TripletCommitFile.model_validate(
                {
                    "entity_properties": [
                        {**ticket, "properties": {"priority": {"i64": 2}}}
                    ]
                }
            )

    def test_removed_query_surfaces_are_absent_from_the_client(self) -> None:
        with LbbClient("http://h") as client:
            for name in (
                "search",
                "context",
                "graph_search",
                "multi_search",
                "full_text_search",
                "embedding_search",
                "analytics",
                "vocab_export",
                "embedding_config",
                "backfill_embeddings",
                "promote_embedding",
                "delete_branch",
                "merge_branch",
                "observe",
                "planner_dataset",
                "planner_preference_dataset",
                "promote_planner",
            ):
                self.assertFalse(
                    hasattr(client, name), f"LbbClient must not expose {name}"
                )
            self.assertFalse(hasattr(client.query, "analytics"))
            scoped = client.graph("g")
            for name in (
                "embedding_config",
                "backfill_embeddings",
                "promote_embedding",
                "delete_branch",
            ):
                self.assertFalse(
                    hasattr(scoped, name), f"graph namespace must not expose {name}"
                )

    def test_base_family_read_methods_are_removed(self) -> None:
        # Their routes answered 429 on every graph and are gone from the server.
        with LbbClient("http://h") as client:
            for name in ("current_state", "history", "why", "governed_conflicts"):
                self.assertFalse(hasattr(client, name), f"{name} must be gone")
            self.assertFalse(hasattr(client.entities, "sample"))
            self.assertFalse(hasattr(client.query, "conflicts"))

    def test_ontology_evolve_models_have_stable_discriminated_names(self) -> None:
        op = AddEntityTypeOp(op="add_entity_type", name="CUSTOMER")
        request = AdditiveOntologyEvolveRequest(ops=[op])
        self.assertEqual(
            request.model_dump(mode="json"),
            {"ops": [{"name": "CUSTOMER", "op": "add_entity_type"}]},
        )

        with self.assertRaises(ValidationError) as raised:
            OntologyEvolveRequest.model_validate(
                {"ops": [{"kind": "add_entity_type", "name": "CUSTOMER"}]}
            )
        errors = raised.exception.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("op", errors[0]["msg"])

    def test_sparql_select_posts_structured_body_with_group_keys(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen)
        ) as client:
            client.sparql_select(
                {
                    "patterns": [
                        {
                            "subject": {"var": "c"},
                            "predicate": "TOUCHES",
                            "object": {"var": "comp"},
                        }
                    ],
                    "group_keys": [
                        {"property": {"var": "c", "field": "area", "as": "area"}}
                    ],
                    "aggregates": [{"func": "count", "as": "n"}],
                }
            )
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/query/sparql")
        body = json.loads(request.content)
        self.assertEqual(body["group_keys"][0]["property"]["field"], "area")

    def test_a5_read_your_writes_floor_and_default_consistency(self) -> None:
        """A5: the write→floor→read loop, plus min_indexed_seq/consistency threading
        and the client-level default consistency."""
        seen: list[httpx.Request] = []
        responses = [
            {"json": {"commit_seq": 128, "snapshot_token": "t", "op_count": 1}},
            {"json": {"snapshot": SNAPSHOT, "vars": [], "solutions": []}},
            {"json": summary_payload()},
            {"json": {"conforms": True, "result_count": 0}},
        ]
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(seen, responses),
            default_consistency="strong",
        ) as client:
            commit_seq = client.commit({"triplets": []})["commit_seq"]
            # The floor threads onto the structured-SPARQL body.
            client.sparql_select({"patterns": []}, min_indexed_seq=commit_seq)
            # On the summary (URL) route the floor + default consistency ride the
            # query string.
            client.summary(min_indexed_seq=commit_seq)
            # Durable conformance uses the same client default, but has no
            # read-your-writes floor: strong waits for an exact report.
            client.ontology_conformance()

        self.assertEqual(commit_seq, 128)
        sparql_body = json.loads(seen[1].content)
        self.assertEqual(sparql_body["min_indexed_seq"], 128)
        # sparql_select did not set consistency explicitly, so the client default
        # is folded into the body.
        self.assertEqual(sparql_body["consistency"], "strong")
        summary_params = dict(seen[2].url.params)
        self.assertEqual(summary_params["min_indexed_seq"], "128")
        self.assertEqual(summary_params["consistency"], "strong")
        conformance_params = dict(seen[3].url.params)
        self.assertEqual(
            conformance_params,
            {"graph": "g", "consistency": "strong"},
        )

    def test_a5_per_call_consistency_wins_over_default(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(
                seen, [{"json": {"snapshot": SNAPSHOT, "results": []}}]
            ),
            default_consistency="strong",
        ) as client:
            client.sparql_select({"patterns": []}, consistency="eventual")
        self.assertEqual(json.loads(seen[0].content)["consistency"], "eventual")

    def test_search_feedback_posts_labels_and_exports(self) -> None:
        seen: list[httpx.Request] = []
        export_payload = {
            "graph": {"tenant_id": "default", "graph_id": "g", "branch_id": "main"},
            "feedback_graph": {
                "tenant_id": "default",
                "graph_id": "__lbb_feedback",
                "branch_id": "main",
            },
            "rows": [],
            "counts": {
                "raw_events": 0,
                "deduped_events": 0,
                "positives": 0,
                "hard_negatives": 0,
                "ignored": 0,
                "train": 0,
                "eval": 0,
                "excluded_targets": 0,
            },
        }
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(
                seen, [{"json": {}}, {"json": export_payload}]
            ),
        ) as client:
            client.search_feedback(
                {
                    "query": "customer identity",
                    "search_id": "srch_1",
                    "labels": [
                        {
                            "target": {
                                "kind": "entity",
                                "entity": {"entity_type": "PERSON", "name": "ada"},
                            },
                            "rank": 1,
                            "grade": 3,
                        }
                    ],
                },
                idempotency_key="fb_1",
            )
            exported = client.search_feedback_export()
        self.assertIsInstance(exported, SearchFeedbackExportResponse)
        self.assertEqual(exported.counts.excluded_targets, 0)
        post = seen[0]
        self.assertEqual(post.method, "POST")
        self.assertEqual(str(post.url).split("?")[0], "http://h/v1/search/feedback")
        self.assertEqual(post.headers["idempotency-key"], "fb_1")
        self.assertEqual(json.loads(post.content)["search_id"], "srch_1")
        export = seen[1]
        self.assertEqual(export.method, "GET")
        self.assertEqual(
            str(export.url).split("?")[0], "http://h/v1/search/feedback/export"
        )

    def test_search_feedback_summary_returns_constant_size_model(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "graph": {"tenant_id": "default", "graph_id": "g", "branch_id": "main"},
            "feedback_graph": {
                "tenant_id": "default",
                "graph_id": "__lbb_feedback",
                "branch_id": "main",
            },
            "raw_events": 12,
            "deduped_events": 10,
            "grades": {"grade_0": 2, "grade_1": 1, "grade_2": 3, "grade_3": 4},
            "splits": {"train": 8, "eval": 2},
            "excluded_targets": 1,
            "latest_label_sequence": 12,
            "latest_label_micros": 123456,
            "promoted_models": [{"kind": "fusion", "run": 7}],
            "objects_scanned": 12,
            "truncated": False,
        }
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            summary = client.search_feedback_summary()

        self.assertIsInstance(summary, SearchFeedbackSummaryResponse)
        self.assertEqual(summary.latest_label_sequence, 12)
        self.assertEqual(summary.promoted_models[0].run, 7)
        self.assertEqual(
            str(seen[0].url).split("?")[0], "http://h/v1/search/feedback/summary"
        )

    def test_schema_namespace_returns_typed_models(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(
                seen,
                [
                    {"json": schema_view_payload()},
                    {
                        "json": {
                            "graph": GRAPH,
                            "ontology_version": 3,
                            "shapes_version": 2,
                            "enforce_mode": "warn",
                            "activated": True,
                            "audit": {"conforms": True, "result_count": 0},
                            "messages": [],
                        }
                    },
                ],
            ),
        ) as client:
            schema = client.schema.view_model()
            published = client.schema.publish_model(
                {
                    "desired_mode": "warn",
                    "shapes": {"source": "@prefix sh: <http://www.w3.org/ns/shacl#> ."},
                },
                idempotency_key="schema-1",
            )

        self.assertIsInstance(schema, SchemaBundleView)
        self.assertTrue(published.activated)
        self.assertEqual(
            [str(request.url).split("?")[0] for request in seen],
            [
                "http://h/v1/schema",
                "http://h/v1/schema/publish",
            ],
        )
        self.assertEqual(seen[1].headers["idempotency-key"], "schema-1")

    def test_preserved_model_dataset_routes(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(
                seen,
                [{"json": {}} for _ in range(2)],
            ),
        ) as client:
            client.shadow_eval({"queries": [], "challenger": {}})
            client.extractor_dataset(limit=13, split_seq=10)

        self.assertEqual(
            [str(request.url).split("?")[0] for request in seen],
            [
                "http://h/v1/models/shadow-eval",
                "http://h/v1/models/extractor-dataset",
            ],
        )

    def test_typed_query_namespace_retries_read_only_post(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {"status": 503, "json": {"error": {"message": "retry"}}},
                    {"json": sparql_select_payload()},
                ],
            ),
        ) as client:
            result = client.query.structured({"patterns": [], "select": []})

        self.assertIsInstance(result, SparqlSelectResponse)
        self.assertEqual(len(seen), 2)
        self.assertEqual(str(seen[1].url).split("?")[0], "http://h/v1/query/sparql")

    def test_raw_response_exposes_retry_metadata_and_request_options(self) -> None:
        seen: list[httpx.Request] = []
        events: list[str] = []

        def on_request(request: httpx.Request) -> None:
            events.append(f"request:{request.method}")

        def on_response(response: httpx.Response) -> None:
            events.append(f"response:{response.status_code}")

        with LbbClient(
            "http://h",
            max_retries=0,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {"status": 503, "json": {"error": {"message": "retry"}}},
                    {"headers": {"x-request-id": "req_dx"}, "json": {"ok": True}},
                ],
            ),
            event_hooks={"request": [on_request], "response": [on_response]},
        ) as client:
            response = client.raw_request(
                "GET",
                "/health",
                options={"max_retries": 1, "headers": {"x-client-trace": "trace-1"}},
            )

        self.assertEqual(response.data, {"ok": True})
        self.assertEqual(response.request_id, "req_dx")
        self.assertEqual(response.attempts, 2)
        self.assertEqual(response.retry_count, 1)
        self.assertGreaterEqual(response.elapsed_ms, 0)
        self.assertEqual(seen[0].headers["x-client-trace"], "trace-1")
        self.assertEqual(seen[0].headers["user-agent"], f"littlebigbrain/{__version__}")
        self.assertEqual(
            events, ["request:GET", "response:503", "request:GET", "response:200"]
        )

    def test_retryable_false_body_short_circuits_retries(self) -> None:
        # A 429 the server marks terminal in the body (`retryable: false`, e.g. a
        # durable quota rejection) is surfaced at once, not retried to the budget.
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=5,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 429,
                        "json": {
                            "error": {
                                "code": "training_budget_exceeded",
                                "retryable": False,
                            }
                        },
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.raw_request("GET", "/v1/status")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIs(ctx.exception.retryable, False)
        self.assertEqual(len(seen), 1)  # terminal body ⇒ no retry

    def test_deadline_budget_binds_before_max_retries(self) -> None:
        # A retry_budget_ms shorter than the advertised Retry-After stops the loop
        # before the count cap: the server suggests 5s, the budget is 0, so the
        # first 429 surfaces without burning any of the five allowed retries.
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=5,
            retry_delay=0,
            retry_budget_ms=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 429,
                        "headers": {"retry-after": "5"},
                        "json": {"error": {"code": "ingest_busy"}},
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.raw_request("GET", "/v1/status")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(len(seen), 1)  # deadline bound the retry, not the count

    def test_naked_lb_5xx_is_retried_with_backoff(self) -> None:
        # A bare LB 502 with an HTML body (no error envelope) is a transient
        # server_busy-equivalent: retried, then the recovered success is returned.
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=3,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {"status": 502, "text": "<html>502 Bad Gateway</html>"},
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            result = client.raw_request("GET", "/v1/status")
        self.assertEqual(result.data, {"ok": True})
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(seen), 2)

    def test_retry_after_body_field_used_when_header_absent(self) -> None:
        # With no Retry-After *header*, the backoff honors the server's body hint
        # `error.retry_after_seconds` rather than blind jitter.
        from lbb._client_base import _retry_delay_seconds

        response = httpx.Response(
            503,
            json={"error": {"code": "ingest_busy", "retry_after_seconds": 4}},
        )
        for _ in range(50):
            delay = _retry_delay_seconds(response, 0.1, 0)
            self.assertGreaterEqual(delay, 4.0)
            self.assertLessEqual(delay, 8.0)

    def test_retry_after_header_is_a_floor_with_bounded_jitter(self) -> None:
        # A constant `Retry-After: 1` must not make clients retry in lockstep.
        from lbb._client_base import _retry_delay_seconds

        response = httpx.Response(503, headers={"retry-after": "1"})
        delays = {_retry_delay_seconds(response, 0.1, 0) for _ in range(200)}
        self.assertTrue(all(1.0 <= d <= 2.0 for d in delays))
        self.assertGreater(len(delays), 100)
        capped = httpx.Response(503, headers={"retry-after": "999"})
        self.assertEqual(_retry_delay_seconds(capped, 0.1, 0), 60.0)
        zero = httpx.Response(503, headers={"retry-after": "0"})
        self.assertEqual(_retry_delay_seconds(zero, 0.1, 0), 0.0)

    def test_jittered_backoff_is_bounded(self) -> None:
        # Full-jitter exponential: uniform(0, base * 2**attempt), capped at 60s.
        from lbb._client_base import _jittered_backoff

        for attempt in range(6):
            ceiling = min(0.5 * (2**attempt), 60.0)
            for _ in range(50):
                delay = _jittered_backoff(0.5, attempt)
                self.assertGreaterEqual(delay, 0.0)
                self.assertLessEqual(delay, ceiling)

    def test_on_retry_hook_surfaces_absorbed_retries(self) -> None:
        # The ergonomic surface hides retries (returns only .data); the on_retry
        # hook makes each absorbed retry observable.
        events: list = []
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=3,
            retry_delay=0,
            on_retry=events.append,
            transport=capturing_transport(
                seen,
                [
                    {"status": 429, "json": {"error": {"code": "ingest_busy"}}},
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            result = client.raw_request("GET", "/v1/status")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].status_code, 429)
        self.assertEqual(events[0].error_code, "ingest_busy")
        self.assertEqual(events[0].attempt, 1)
        self.assertGreaterEqual(events[0].delay_seconds, 0.0)

    def test_commit_in_progress_is_waited_for_with_the_same_key_and_body(self) -> None:
        # No retry and no retry budget: only the commit's own wait is left.
        seen: list[httpx.Request] = []
        events: list = []
        with LbbClient(
            "http://h",
            graph="g",
            max_retries=0,
            retry_budget_ms=0,
            retry_delay=0,
            on_retry=events.append,
            transport=capturing_transport(
                seen,
                [
                    COMMIT_IN_PROGRESS,
                    COMMIT_IN_PROGRESS,
                    {"json": {"replayed": True, "commit_seq": 7}},
                ],
            ),
        ) as client:
            result = client.raw_request(
                "POST",
                "/v1/graph/commit",
                body={"triplets": []},
                idempotency_key="commit-1",
            )
        self.assertEqual(result.data["replayed"], True)
        self.assertEqual(len(seen), 3)
        self.assertEqual({r.headers["idempotency-key"] for r in seen}, {"commit-1"})
        self.assertEqual(len({r.content for r in seen}), 1)
        self.assertEqual(
            [(e.status_code, e.error_code) for e in events],
            [(429, "commit_in_progress")] * 2,
        )

    def test_commit_waits_for_commit_in_progress_and_returns_the_replay(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            max_retries=0,
            retry_budget_ms=0,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [COMMIT_IN_PROGRESS, {"json": {"replayed": True, "commit_seq": 9}}],
            ),
        ) as client:
            result = client.commit(
                {"triplets": [], "replace_owned": {"subjects": [], "relations": [], "properties": []}},
                idempotency_key="commit-2",
            )
        self.assertEqual(result["replayed"], True)
        self.assertEqual(len(seen), 2)

    def test_commit_in_progress_past_commit_wait_raises_the_retryable_error(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            max_retries=6,
            retry_delay=0,
            # The 1 s wait does not fit the bound: the answer is raised at once.
            commit_wait_ms=500,
            transport=capturing_transport(
                seen,
                [
                    {
                        **COMMIT_IN_PROGRESS,
                        "headers": {"retry-after": "1"},
                    }
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.raw_request(
                    "POST",
                    "/v1/graph/commit",
                    body={"triplets": []},
                    idempotency_key="commit-3",
                )
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.code, "commit_in_progress")
        self.assertIs(ctx.exception.retryable, True)
        self.assertEqual(ctx.exception.retry_after_seconds, 2)
        # The six retries of the client were not spent either.
        self.assertEqual(len(seen), 1)

    def test_commit_wait_ms_can_be_set_for_one_request(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [{**COMMIT_IN_PROGRESS, "headers": {"retry-after": "1"}}],
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.raw_request(
                    "POST",
                    "/v1/graph/commit",
                    body={"triplets": []},
                    idempotency_key="commit-4",
                    options={"commit_wait_ms": 0},
                )
        self.assertEqual(ctx.exception.code, "commit_in_progress")
        self.assertEqual(len(seen), 1)

    def test_commit_in_progress_is_not_waited_for_when_the_request_takes_no_retry(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="g",
            retry_delay=0,
            transport=capturing_transport(seen, [COMMIT_IN_PROGRESS]),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.raw_request(
                    "POST",
                    "/v1/graph/commit",
                    body={"triplets": []},
                    idempotency_key="commit-5",
                    options={"retry": False},
                )
        self.assertEqual(ctx.exception.code, "commit_in_progress")
        self.assertEqual(len(seen), 1)

    def test_commit_in_progress_delay_is_the_hint_plus_bounded_jitter(self) -> None:
        from lbb._client_base import _commit_in_progress_delay_seconds

        header = httpx.Response(429, headers={"retry-after": "2"})
        delays = {_commit_in_progress_delay_seconds(header) for _ in range(200)}
        self.assertTrue(all(2.0 <= d <= 2.5 for d in delays))
        self.assertGreater(len(delays), 100)
        body = httpx.Response(
            429, json={"error": {"code": "commit_in_progress", "retry_after_seconds": 4}}
        )
        self.assertTrue(
            all(4.0 <= _commit_in_progress_delay_seconds(body) <= 5.0 for _ in range(50))
        )
        naked = httpx.Response(429, text="busy")
        self.assertTrue(
            all(2.0 <= _commit_in_progress_delay_seconds(naked) <= 2.5 for _ in range(50))
        )
        zero = httpx.Response(429, headers={"retry-after": "0"})
        self.assertEqual(_commit_in_progress_delay_seconds(zero), 0.0)

    def test_commit_dry_run_sets_dry_run_and_no_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen)
        ) as client:
            client.commit_dry_run({"triplets": []})
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/commit")
        self.assertEqual(dict(request.url.params)["dry_run"], "true")
        self.assertNotIn("idempotency-key", request.headers)

    def test_entities_filter_by_attributes_builds_structured_sparql(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="g", transport=capturing_transport(seen)
        ) as client:
            client.entities.filter_by_attributes(
                patterns=[
                    {
                        "subject": {"var": "svc"},
                        "predicate": "WRITES_TO",
                        "object": {"var": "db"},
                    }
                ],
                where=[
                    {"field": "slo", "op": "ge", "value": 0.99},
                    {"var": "db", "field": "tier", "value": "prod"},
                ],
                select=["svc"],
                limit=25,
            )
        self.assertEqual(str(seen[0].url).split("?")[0], "http://h/v1/query/sparql")
        self.assertEqual(dict(seen[0].url.params), {"graph": "g"})
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "patterns": [
                    {
                        "subject": {"var": "svc"},
                        "predicate": "WRITES_TO",
                        "object": {"var": "db"},
                    }
                ],
                "filters": [
                    {
                        "compare": {
                            "op": "ge",
                            "left": {"property": {"var": "svc", "field": "slo"}},
                            "right": {"value": {"f64": 0.99}},
                        }
                    },
                    {
                        "compare": {
                            "op": "eq",
                            "left": {"property": {"var": "db", "field": "tier"}},
                            "right": {"value": {"str": "prod"}},
                        }
                    },
                ],
                "select": ["svc"],
                "limit": 25,
            },
        )

    def test_ontology_view_counts_sets_query_param(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen)) as client:
            client.ontology_view()
            client.ontology_view(counts=True)
        self.assertEqual(str(seen[0].url).split("?")[0], "http://h/v1/ontology")
        self.assertNotIn("counts", dict(seen[0].url.params))
        self.assertEqual(dict(seen[1].url.params)["counts"], "true")

    def test_ontology_evolve_dry_run_is_typed_and_explicit(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "graph": GRAPH,
            "base_ontology_version": 1,
            "ontology_version": 2,
            "dry_run": True,
            "publishable": True,
            "no_op": False,
            "applied": [],
            "messages": ["dry run"],
        }
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            result = client.ontology.evolve(
                {"ops": [{"op": "add_entity_type", "name": "CUSTOMER"}]},
                dry_run=True,
            )
        self.assertTrue(result.dry_run)
        self.assertTrue(result.publishable)
        self.assertFalse(result.no_op)
        self.assertEqual(dict(seen[0].url.params)["dry_run"], "true")

    def test_model_body_leaves_unset_optional_fields_off_the_wire(self) -> None:
        # The server decodes `add_range` and `allow_data_conflicts` as
        # `#[serde(default)]` Vec / bool and answers 400 to an explicit null.
        seen: list[httpx.Request] = []
        payload = {
            "graph": GRAPH,
            "base_ontology_version": 1,
            "ontology_version": 2,
            "dry_run": False,
            "publishable": True,
            "no_op": False,
            "applied": [],
            "messages": [],
        }
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": payload})
        ) as client:
            client.ontology.evolve(
                OntologyEvolveRequest(
                    ops=[
                        WidenRelationOp(
                            op="widen_relation", relation="R", add_domain=["T"]
                        )
                    ]
                )
            )
        body = json.loads(seen[0].content)
        self.assertEqual(
            body,
            {"ops": [{"op": "widen_relation", "relation": "R", "add_domain": ["T"]}]},
        )

        def null_keys(value: Any, path: str = "$") -> list[str]:
            if isinstance(value, dict):
                return [
                    found
                    for key, item in value.items()
                    for found in (
                        [f"{path}.{key}"]
                        if item is None
                        else null_keys(item, f"{path}.{key}")
                    )
                ]
            if isinstance(value, list):
                return [
                    found
                    for index, item in enumerate(value)
                    for found in null_keys(item, f"{path}[{index}]")
                ]
            return []

        self.assertEqual(null_keys(body), [])

    def test_model_body_keeps_null_in_a_required_json_value(self) -> None:
        # `value` is a required `serde_json::Value`: null is a valid signal
        # value, and an absent field answers 400 `missing field`.
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen)) as client:
            client.raw_request(
                "POST",
                "/v1/workflows/signal",
                body=WorkflowSignalRequest(run_id="run-1", name="approve", value=None),
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {"name": "approve", "run_id": "run-1", "value": None},
        )

    def test_ontology_draft_lifecycle_is_typed_and_retry_safe(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "draft_id": "draft-1",
            "graph": GRAPH,
            "status": "validated",
            "base_snapshot": SNAPSHOT,
            "base_ontology_version": 3,
            "request": {
                "connector_name": "finance",
                "user_stories": [],
                "competency_questions": [],
                "selected_patterns": [],
                "samples": [{"evidence_ref": "record-1", "record": {"id": 1}}],
            },
            "evidence_refs": ["record-1"],
            "proposed_ops": [{"op": "add_entity_type", "name": "CONNECTOR_FINANCE"}],
            "cq_analyses": [],
            "cq_coverage": 1.0,
            "superfluous_element_rate": 0.0,
            "structural_pitfalls": [],
            "confidence": 0.05,
        }
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}] * 5),
        ) as client:
            created = client.ontology.draft_create(payload["request"])
            fetched = client.ontology.draft_get("draft-1")
            validated = client.ontology.draft_validate("draft-1")
            promoted = client.ontology.draft_promote(
                "draft-1", idempotency_key="promote-draft-1"
            )
            rejected = client.ontology.draft_reject("draft-1", "not selected")
        for result in [created, fetched, validated, promoted, rejected]:
            self.assertIsInstance(result, OntologyDraft)
        self.assertEqual(seen[1].url.params["draft_id"], "draft-1")
        self.assertEqual(seen[3].headers["idempotency-key"], "promote-draft-1")
        self.assertEqual(seen[4].url.params["reason"], "not selected")

    def test_ontology_suggestion_lifecycle_is_typed(self) -> None:
        seen: list[httpx.Request] = []
        suggestion = {
            "suggestion_id": "sg_1",
            "graph": GRAPH,
            "key": "hubspot-main/deals",
            "status": "open",
            "title": "Add class Deal",
            "anchor": {"kind": "ontology"},
            "origin": {"kind": "integration", "id": "hubspot-main"},
            "change": [{"op": "add_entity_type", "name": "Deal"}],
            "evidence": {"records": 311},
            "comments": [],
            "revision": 1,
            "created_at": "2026-09-29T10:00:00Z",
            "updated_at": "2026-09-29T10:00:00Z",
        }
        listing = {
            "graph": GRAPH,
            "ontology_version": 7,
            "counts": {"open": 1, "accepted": 0, "dismissed": 0, "superseded": 0},
            "suggestions": [],
            "truncated": False,
        }
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, [{"json": listing}] + [{"json": suggestion}] * 7
            ),
        ) as client:
            listed = client.ontology.suggestions(status="open", limit=10)
            created = client.ontology.suggestion_create(
                {
                    "title": "Add class Deal",
                    "origin": {"kind": "integration", "id": "hubspot-main"},
                    "change": [{"op": "add_entity_type", "name": "Deal"}],
                }
            )
            fetched = client.ontology.suggestion_get("sg_1")
            validated = client.ontology.suggestion_validate("sg_1")
            accepted = client.ontology.suggestion_accept("sg_1")
            dismissed = client.ontology.suggestion_dismiss(
                "sg_1", "not now", author="ana"
            )
            superseded = client.ontology.suggestion_supersede("sg_1", "field gone")
            commented = client.ontology.suggestion_comment("sg_1", "why?")
        self.assertIsInstance(listed, OntologyChangeSuggestionList)
        for result in [
            created,
            fetched,
            validated,
            accepted,
            dismissed,
            superseded,
            commented,
        ]:
            self.assertIsInstance(result, OntologyChangeSuggestion)
        self.assertEqual(seen[0].url.params["status"], "open")
        self.assertEqual(seen[0].url.params["limit"], "10")
        self.assertEqual(seen[2].url.path, "/v1/ontology/suggestions/detail")
        self.assertEqual(seen[4].url.params["suggestion_id"], "sg_1")
        self.assertEqual(json.loads(seen[4].content), {})
        self.assertEqual(
            json.loads(seen[5].content), {"reason": "not now", "author": "ana"}
        )
        self.assertEqual(json.loads(seen[7].content), {"text": "why?"})

    def test_ontology_suggestion_patterns_and_batches_are_typed(self) -> None:
        seen: list[httpx.Request] = []
        patterns = {
            "graph": GRAPH,
            "ontology_version": 7,
            "counts": {"open": 3, "accepted": 0, "dismissed": 0, "superseded": 0},
            "kind_counts": {"facts": 0, "links": 3, "ontology": 0, "other": 0},
            "total": 3,
            "patterns": [
                {
                    "pattern": {"key": "pt_links", "label": "Link"},
                    "origin": {"kind": "agent", "id": "starter:documents-link"},
                    "kind": "links",
                    "count": 3,
                    "confidence": {"min": 0.5, "max": 0.7},
                    "samples": [],
                    "suggestion_ids": ["sg_1", "sg_2", "sg_3"],
                    "members": [
                        {"suggestion_id": "sg_1", "title": "Link 1", "confidence": 0.5},
                        {"suggestion_id": "sg_2", "title": "Link 2", "confidence": 0.6},
                        {"suggestion_id": "sg_3", "title": "Link 3", "confidence": 0.7},
                    ],
                }
            ],
            "truncated": False,
        }
        batch = {
            "batch_id": "batch_1",
            "accepted": 2,
            "dismissed": 0,
            "skipped": 1,
            "results": [
                {"suggestion_id": "sg_1", "outcome": "accepted", "status": "accepted"},
                {"suggestion_id": "sg_2", "outcome": "accepted", "status": "accepted"},
                {"suggestion_id": "sg_3", "outcome": "skipped", "reason": "not found"},
            ],
        }
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, [{"json": patterns}, {"json": batch}, {"json": batch}]
            ),
        ) as client:
            listed = client.ontology.suggestion_patterns(status="open", kind="links")
            accepted = client.ontology.suggestions_accept_batch(
                {"suggestion_ids": ["sg_1", "sg_2", "sg_3"], "shown": ["sg_1"]}
            )
            dismissed = client.ontology.suggestions_dismiss_batch(
                {"suggestion_ids": ["sg_1"], "reason": "not now"}
            )
        self.assertIsInstance(listed, OntologySuggestionPatternList)
        self.assertEqual(listed.patterns[0].count, 3)
        self.assertIsInstance(accepted, OntologySuggestionBatchResponse)
        self.assertIsInstance(dismissed, OntologySuggestionBatchResponse)
        self.assertEqual(seen[0].url.path, "/v1/ontology/suggestions/patterns")
        self.assertEqual(seen[0].url.params["type"], "links")
        self.assertEqual(seen[1].url.path, "/v1/ontology/suggestions/accept-batch")
        self.assertEqual(json.loads(seen[1].content)["shown"], ["sg_1"])
        self.assertEqual(seen[2].url.path, "/v1/ontology/suggestions/dismiss-batch")

    def test_durable_trainer_submit_and_poll_are_typed(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "job_id": "train_model:abc",
            "status": "pending",
            "graph": GRAPH,
            "kind": "fusion",
            "attempts": 0,
            "enqueued_at_micros": 10,
            "updated_at_micros": 10,
        }
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            submitted = client.train_submit(
                {"kind": "fusion", "force": True},
                idempotency_key="fiqa-fusion-1",
            )
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            polled = client.train_job(submitted.job_id)
        self.assertIsInstance(submitted, TrainModelJobStatusResponse)
        self.assertIsInstance(polled, TrainModelJobStatusResponse)
        self.assertEqual(seen[0].headers["idempotency-key"], "fiqa-fusion-1")
        self.assertEqual(dict(seen[1].url.params)["job_id"], "train_model:abc")

    def test_graph_deletion_is_typed(self) -> None:
        seen: list[httpx.Request] = []
        graph_payload = {
            "ok": True,
            "graph_id": "main",
            "deleted_objects": 10,
            "deleted_feedback_objects": 1,
            "deleted_bytes": 100,
        }
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(seen, {"json": graph_payload}),
        ) as client:
            deleted = client.delete_graph(confirm="main")
        self.assertIsInstance(deleted, GraphDeleteResponse)
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(str(seen[0].url).split("?")[0], "http://h/v1/graph/delete")
        self.assertEqual(dict(seen[0].url.params), {"graph": "main", "confirm": "main"})

    def test_workflow_instance_deletion_is_typed(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="crm",
            transport=capturing_transport(seen, {"json": {"deleted": True}}),
        ) as client:
            deleted = client.workflow_delete_instance("hubspot-1")
        self.assertIsInstance(deleted, WorkflowInstanceDeleteResponse)
        self.assertTrue(deleted.deleted)
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(
            str(seen[0].url).split("?")[0], "http://h/v1/workflows/instances/delete"
        )
        self.assertEqual(dict(seen[0].url.params), {"graph": "crm"})
        self.assertEqual(json.loads(seen[0].content), {"workflow_id": "hubspot-1"})

    def test_facts_import_serializes_ndjson_with_params(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, {"json": {"triplets": 1, "properties": 1}}
            ),
        ) as client:
            result = client.graph("research").facts.import_ndjson(
                [
                    {
                        "source": {"type": "Author", "name": "Ada", "key": "orcid:1"},
                        "relation": "AFFILIATED_WITH",
                        "target": {
                            "type": "University",
                            "name": "Cambridge",
                            "key": "ror:1",
                        },
                    },
                    {
                        "type": "Author",
                        "name": "Ada",
                        "key": "orcid:1",
                        "properties": {"h_index": 52},
                    },
                ],
                batch=500,
                strict=True,
            )
        self.assertEqual(result["triplets"], 1)
        request = seen[0]
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/import")
        self.assertEqual(dict(request.url.params)["graph"], "research")
        self.assertEqual(dict(request.url.params)["batch"], "500")
        self.assertEqual(dict(request.url.params)["strict"], "true")
        self.assertEqual(request.headers["content-type"], "application/x-ndjson")
        self.assertRegex(request.headers["idempotency-key"], r"^import:")
        lines = request.content.decode().split("\n")
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["relation"], "AFFILIATED_WITH")
        self.assertEqual(json.loads(lines[1])["properties"]["h_index"], 52)

    def test_facts_import_rdf_posts_ntriples_with_params(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": {"imported_triplets": 1}}),
        ) as client:
            body = "<http://ex/s> <http://ex/p> <http://ex/o> .\n"
            result = client.graph("research").facts.import_rdf(
                body,
                batch=500,
                strict=True,
                blank_node_scope="document-42",
                resource_type="RdfResource",
                edge_idempotency="append",
            )
        self.assertEqual(result["imported_triplets"], 1)
        request = seen[0]
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/import/rdf")
        params = dict(request.url.params)
        self.assertEqual(params["graph"], "research")
        self.assertEqual(params["batch"], "500")
        self.assertEqual(params["strict"], "true")
        self.assertEqual(params["format"], "ntriples")
        self.assertEqual(params["blank_node_scope"], "document-42")
        self.assertEqual(params["resource_type"], "RdfResource")
        self.assertEqual(params["edge_idempotency"], "append")
        self.assertEqual(request.headers["content-type"], "application/n-triples")
        self.assertRegex(request.headers["idempotency-key"], r"^import-rdf:")
        self.assertEqual(request.content.decode(), body)

    def test_facts_import_rdf_supports_turtle_and_base_iri(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": {"imported_triplets": 1}}),
        ) as client:
            body = "@prefix ex: <http://ex/> . ex:s ex:p ex:o ."
            result = client.graph("research").facts.import_rdf(
                body,
                format="turtle",
                base_iri="http://base/",
                graph_uri="http://ex/graph",
            )
        self.assertEqual(result["imported_triplets"], 1)
        request = seen[0]
        params = dict(request.url.params)
        self.assertEqual(params["format"], "turtle")
        self.assertEqual(params["base_iri"], "http://base/")
        self.assertEqual(params["graph_uri"], "http://ex/graph")
        self.assertEqual(request.headers["content-type"], "text/turtle")

    def test_facts_import_rdf_many_defers_intermediate_publications(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            {"json": {"imported_triplets": 1, "committed_commit_seq": seq}}
            for seq in (1, 2, 3)
        ]
        with LbbClient(
            "http://h", transport=capturing_transport(seen, responses)
        ) as client:
            result = client.graph("research").facts.import_rdf_many(
                ["<a> <p> <b> .", "<b> <p> <c> .", "<c> <p> <d> ."],
                idempotency_key="perritos",
            )
        self.assertEqual(result["final_sequence"], 3)
        self.assertEqual(
            [dict(item.url.params).get("build") for item in seen],
            ["false", "false", None],
        )
        self.assertEqual(
            [item.headers["idempotency-key"] for item in seen],
            ["perritos:1", "perritos:2", "perritos:3"],
        )

    def test_graph_retract_posts_edges(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": {"retracted_edges": 1}}),
        ) as client:
            result = client.graph("research").retract(
                {"entities": [{"type": "Author", "name": "Garen"}]}
            )
        self.assertEqual(result["retracted_edges"], 1)
        request = seen[0]
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/retract")
        self.assertEqual(dict(request.url.params)["graph"], "research")
        self.assertIn("idempotency-key", request.headers)

    def test_import_and_retract_preserve_exact_graph_epoch(self) -> None:
        seen: list[httpx.Request] = []
        epoch = "18446744073709551615"
        with LbbClient(
            "http://h", graph="research",
            transport=capturing_transport(seen, {"json": {}}),
        ) as client:
            client.import_ndjson([], expected_graph_epoch=epoch)
            client.retract({"entities": []}, expected_graph_epoch=epoch)
            client.graph("research").facts.import_ndjson([], expected_graph_epoch=epoch)
            client.graph("research").retract({"entities": []}, expected_graph_epoch=epoch)
        self.assertEqual(len(seen), 4)
        for request in seen:
            self.assertEqual(request.url.params["expected_graph_epoch"], epoch)
            self.assertEqual(request.url.params["graph"], "research")

    def test_fork_graph_pins_confirm_to_destination_and_is_typed(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "ok": True,
            "queued": True,
            "src_graph_id": "research",
            "dst_graph_id": "research-copy",
            "job_id": "graph_fork:abc",
            "poll": "GET /v1/graph/metadata?graph=research-copy",
        }
        with LbbClient(
            "http://h",
            graph="research",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            result = client.fork_graph("research", "research-copy")
        self.assertIsInstance(result, GraphForkResponse)
        self.assertEqual(result.dst_graph_id, "research-copy")
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/fork")
        params = dict(request.url.params)
        self.assertEqual(params["src"], "research")
        self.assertEqual(params["dst"], "research-copy")
        # confirm must equal the destination graph id to authorize the fork.
        self.assertEqual(params["confirm"], "research-copy")

    def test_reload_posts_ndjson_with_confirm_and_rollback_anchor(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "dry_run": True,
            "lines_read": 2,
            "entities_added": 1,
            "entities_changed": 0,
            "entities_removed": 1,
            "edges_added": 1,
            "edges_changed": 0,
            "edges_removed": 0,
            "error_count": 0,
            "idempotency_key": "reload:xyz",
            "new_commit_seq": 8,
            "new_snapshot_token": "snap-new",
            "prior_commit_seq": 7,
            "prior_snapshot_token": "snap-old",
        }
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            result = client.reload(
                [
                    {
                        "source": {"type": "Author", "name": "Ada", "key": "orcid:1"},
                        "relation": "AFFILIATED_WITH",
                        "target": {
                            "type": "University",
                            "name": "Cambridge",
                            "key": "ror:1",
                        },
                    },
                    {
                        "type": "Author",
                        "name": "Ada",
                        "key": "orcid:1",
                        "properties": {"h_index": 52},
                    },
                ],
                confirm="main",
                dry_run=True,
                strict=True,
                observed_at="2026-07-20T00:00:00Z",
            )
        self.assertIsInstance(result, GraphReloadResponse)
        self.assertTrue(result.dry_run)
        # prior_* is the rollback anchor.
        self.assertEqual(result.prior_commit_seq, 7)
        self.assertEqual(result.prior_snapshot_token, "snap-old")
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/reload")
        params = dict(request.url.params)
        self.assertEqual(params["confirm"], "main")
        self.assertEqual(params["dry_run"], "true")
        self.assertEqual(params["strict"], "true")
        self.assertEqual(params["observed_at"], "2026-07-20T00:00:00Z")
        self.assertEqual(request.headers["content-type"], "application/x-ndjson")
        self.assertRegex(request.headers["idempotency-key"], r"^reload:")
        lines = request.content.decode().split("\n")
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["relation"], "AFFILIATED_WITH")
        self.assertEqual(json.loads(lines[1])["properties"]["h_index"], 52)

    def test_reload_accepts_prebuilt_ndjson_and_omits_unset_flags(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "dry_run": False,
            "lines_read": 1,
            "entities_added": 0,
            "entities_changed": 0,
            "entities_removed": 0,
            "edges_added": 0,
            "edges_changed": 1,
            "edges_removed": 0,
            "error_count": 0,
            "idempotency_key": "reload:custom",
            "new_commit_seq": 2,
            "new_snapshot_token": "snap",
            "prior_commit_seq": 1,
            "prior_snapshot_token": "snap0",
        }
        ndjson = '{"type":"Author","name":"Ada","key":"orcid:1","properties":{}}'
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            client.reload(ndjson, confirm="main", idempotency_key="reload:custom")
        request = seen[0]
        self.assertEqual(request.content.decode(), ndjson)
        self.assertEqual(request.headers["idempotency-key"], "reload:custom")
        params = dict(request.url.params)
        # Unset flags are dropped from the query string.
        self.assertNotIn("dry_run", params)
        self.assertNotIn("strict", params)
        self.assertNotIn("observed_at", params)

    def test_raw_request_returns_metadata(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen,
                {
                    "json": {"ok": True},
                    "headers": {"x-request-id": "req_py", "lbb-version": "2026-07-23"},
                },
            ),
        ) as client:
            response = client.raw_request("GET", "/v1/status")
        self.assertEqual(response.data, {"ok": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.request_id, "req_py")
        self.assertEqual(response.version, "2026-07-23")

    def test_raw_response_and_route_model_helpers_validate_generated_models(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(
                seen,
                [
                    {"json": summary_payload()},
                    {"json": summary_payload()},
                    {"json": sparql_select_payload()},
                ],
            ),
        ) as client:
            raw = client.raw_request("GET", "/v1/graph/summary")
            summary = raw.model(GraphSummaryResponse)
            summary_again = client.summary_model()
            rows = client.entities.filter_by_attributes_model(
                patterns=[
                    {
                        "subject": {"var": "svc"},
                        "predicate": "WRITES_TO",
                        "object": {"var": "db"},
                    }
                ],
                where={"field": "slo", "op": "ge", "value": 0.99},
                select=["svc"],
                limit=25,
            )

        self.assertIsInstance(summary, GraphSummaryResponse)
        self.assertEqual(summary.entity_count, 2)
        self.assertIsInstance(summary_again, GraphSummaryResponse)
        self.assertIsInstance(rows, SparqlSelectResponse)
        self.assertEqual(rows.vars, ["svc"])
        self.assertEqual(str(seen[2].url).split("?")[0], "http://h/v1/query/sparql")

    def test_retries_retryable_failures(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 503,
                        "json": {"error": {"message": "retry", "code": "api"}},
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            client.status()
        self.assertEqual(len(seen), 2)

    def test_error_exposes_retry_metadata(self) -> None:
        error = LbbError(
            503,
            "busy",
            {
                "code": "server_busy",
                "message": "the server is briefly busy; retry after the indicated delay",
                "retryable": True,
                "retry_after_seconds": 2,
            },
        )
        self.assertTrue(error.retryable)
        self.assertEqual(error.retry_after_seconds, 2)

    def test_retry_after_header_controls_safe_retry_delay(self) -> None:
        seen: list[httpx.Request] = []
        with patch("lbb._sync_client.time.sleep") as sleep:
            with LbbClient(
                "http://h",
                max_retries=1,
                retry_delay=0.1,
                transport=capturing_transport(
                    seen,
                    [
                        {"status": 429, "headers": {"retry-after": "2"}, "json": {}},
                        {"json": {"ok": True}},
                    ],
                ),
            ) as client:
                client.status()
        sleep.assert_called_once()
        self.assertGreaterEqual(sleep.call_args.args[0], 2.0)
        self.assertLessEqual(sleep.call_args.args[0], 4.0)

    def test_invalid_success_json_includes_response_context(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "status": 200,
                    "text": "not-json",
                    "headers": {"x-request-id": "req_json"},
                },
            ),
        ) as client:
            with self.assertRaisesRegex(ValueError, r"HTTP 200 \(request req_json\)"):
                client.status()

    def test_does_not_retry_unsafe_writes_without_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 503,
                        "json": {"error": {"message": "retry", "code": "api"}},
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError):
                client.embeddings.delete("people")
        self.assertEqual(len(seen), 1)

    def test_fit_sources_map_each_operation_to_its_route(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, [{"json": {}}] * 6)
        ) as client:
            fit = client.ontology.fit_sources
            fit.list()
            fit.get("interview")
            fit.declare(
                "https://example.org/class/interview",
                from_=["transcript"],
                context="employee interviews",
            )
            fit.preview("https://example.org/class/interview", propose=True)
            fit.refresh("interview")
            fit.delete("interview")
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("GET", "/v1/ontology/fit-sources"),
                ("GET", "/v1/ontology/fit-sources"),
                ("PUT", "/v1/ontology/fit-sources"),
                ("POST", "/v1/ontology/fit-sources/preview"),
                ("POST", "/v1/ontology/fit-sources/refresh"),
                ("DELETE", "/v1/ontology/fit-sources"),
            ],
        )
        self.assertEqual(seen[1].url.params["name"], "interview")
        self.assertEqual(
            json.loads(seen[2].content),
            {
                "class": "https://example.org/class/interview",
                "from": ["transcript"],
                "context": "employee interviews",
            },
        )
        self.assertEqual(
            json.loads(seen[3].content),
            {"class": "https://example.org/class/interview", "propose": True},
        )
        self.assertEqual(seen[5].url.params["confirm"], "interview")

    def test_starter_workflow_methods_map_to_their_routes(self) -> None:
        seen: list[httpx.Request] = []
        ontology_starters = {
            "graph": {"tenant_id": "default", "graph_id": "crm", "branch_id": "main"},
            "starters": [],
        }
        with LbbClient(
            "http://h",
            graph="crm",
            transport=capturing_transport(
                seen, [{"json": {}}] * 8 + [{"json": ontology_starters}]
            ),
        ) as client:
            call_each_starter_workflow_method(client)
            # Ontology starters keep their own namespace and routes.
            client.ontology.starters.list()
        assert_starter_workflow_requests(self, seen[:8], "crm")
        self.assertEqual(
            (seen[8].method, seen[8].url.path), ("GET", "/v1/ontology/starters")
        )

    def test_graph_scope_sends_each_starter_workflow_method_to_its_graph(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen)
        ) as client:
            call_each_starter_workflow_method(client.graph("sales"))
        assert_starter_workflow_requests(self, seen, "sales")

    def test_use_workflow_starter_sends_every_setting_and_needs_a_class_for_fields(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing_transport(seen)) as client:
            client.use_workflow_starter(
                "workflow",
                name="rooms",
                class_="DocMention",
                fields=["span", {"path": "label", "name": "title", "max": 4}],
                exclude=["notes"],
                gate=0.8,
                budget_usd_per_month=5.0,
                workflow={"workflow_type": "roombook.assemble", "version": "v1"},
                owns={"classes": ["Component"], "relations": ["HAS_COMPONENT"]},
                batch=16,
            )
            with self.assertRaises(ValueError):
                client.use_workflow_starter("search.embed", fields=["label"])
            with self.assertRaises(ValueError):
                client.graph("sales").preview_triggered_workflow(
                    "search.embed", exclude=["notes"]
                )
        self.assertEqual(len(seen), 1, "no request without the watched class")
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "starter": "workflow",
                "name": "rooms",
                "watch": {
                    "class": "DocMention",
                    "fields": ["span", {"path": "label", "name": "title", "max": 4}],
                    "exclude": ["notes"],
                },
                "gate": {"below": 0.8},
                "budget_usd_per_month": 5.0,
                "workflow": {"workflow_type": "roombook.assemble", "version": "v1"},
                "owns": {"classes": ["Component"], "relations": ["HAS_COMPONENT"]},
                "batch": 16,
            },
        )

    def test_try_workflow_starter_posts_once_with_its_params(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="main",
            max_retries=2,
            retry_delay=0,
            transport=capturing_transport(seen, [BUSY]),
        ) as client:
            with self.assertRaises(LbbError):
                client.try_workflow_starter("values.extract", params={"gate": 0.7})
        self.assertEqual(len(seen), 1, "a try makes a new graph, so it is sent once")
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(seen[0].url.path, "/v1/workflows/starters/try")
        self.assertEqual(
            json.loads(seen[0].content),
            {"starter": "values.extract", "params": {"gate": 0.7}},
        )

    def test_use_and_a_plain_preview_retry_and_a_propose_preview_does_not(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        responses = [BUSY, {"json": {}}, BUSY, {"json": {}}, BUSY]
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(seen, responses),
        ) as client:
            client.use_workflow_starter("search.embed", class_="Ticket")
            client.preview_triggered_workflow("search.embed", class_="Ticket")
            with self.assertRaises(LbbError) as raised:
                client.preview_triggered_workflow(
                    "ontology.fit", class_="Interview", propose=True
                )
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("PUT", "/v1/workflows/triggered")] * 2
            + [("POST", "/v1/workflows/triggered/preview")] * 3,
        )
        self.assertNotIn("propose", json.loads(seen[3].content))
        self.assertEqual(json.loads(seen[4].content)["propose"], True)

    def test_retries_idempotent_whole_graph_delete(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "ok": True,
            "graph_id": "main",
            "deleted_objects": 0,
            "deleted_feedback_objects": 0,
            "deleted_bytes": 0,
        }
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 503,
                        "json": {"error": {"message": "retry", "code": "api"}},
                    },
                    {"json": payload},
                ],
            ),
        ) as client:
            result = client.delete_graph(confirm="main")
        self.assertTrue(result.ok)
        self.assertEqual(len(seen), 2)

    def test_retries_idempotency_keyed_writes(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 503,
                        "json": {"error": {"message": "retry", "code": "api"}},
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            client.graph("main").facts.create(
                {"triplets": []}, idempotency_key="retry-safe"
            )
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0].headers["idempotency-key"], "retry-safe")
        self.assertEqual(seen[1].headers["idempotency-key"], "retry-safe")

    def test_non_2xx_raises_structured_lbb_error(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "status": 401,
                    "json": {
                        "error": {
                            "type": "auth_error",
                            "code": "unauthorized",
                            "message": "missing bearer",
                            "request_id": "req_body",
                        }
                    },
                },
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.status()
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.code, "unauthorized")
        self.assertEqual(ctx.exception.type, "auth_error")
        self.assertEqual(ctx.exception.request_id, "req_body")
        self.assertEqual(str(ctx.exception), "missing bearer")

    def test_endpoint_error_preserves_code_and_migration_guidance(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "status": 421,
                    "json": {
                        "error": {
                            "type": "routing_error",
                            "code": "stack_endpoint_required",
                            "message": "use the composite stack endpoint",
                        }
                    },
                },
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.status()
        self.assertEqual(ctx.exception.status_code, 421)
        self.assertEqual(ctx.exception.code, "stack_endpoint_required")
        self.assertIn("endpoint_url", ctx.exception.endpoint_hint or "")

    def test_composite_endpoint_421_403_are_terminal(self) -> None:
        # Misdirection (421) and authorization (403) are not retryable by status
        # (only 429/5xx are). A retry would waste the budget and delay the
        # actionable endpoint hint, so a generous budget must be spent on exactly
        # ONE attempt. Pins the contract against retry-classification drift.
        for status, code in (
            (421, "stack_endpoint_required"),
            (403, "stack_endpoint_mismatch"),
            (421, "environment_endpoint_required"),
            (403, "environment_endpoint_mismatch"),
        ):
            seen: list[httpx.Request] = []
            with LbbClient(
                "http://h",
                max_retries=5,
                retry_delay=0,
                transport=capturing_transport(
                    seen,
                    [
                        {
                            "status": status,
                            "json": {
                                "error": {
                                    "type": "routing_error",
                                    "code": code,
                                    "message": "misrouted",
                                }
                            },
                        }
                    ]
                    * 6,
                ),
            ) as client:
                with self.assertRaises(LbbError) as ctx:
                    client.status()
            self.assertEqual(ctx.exception.status_code, status)
            self.assertEqual(ctx.exception.code, code)
            self.assertIsNotNone(ctx.exception.endpoint_hint)
            self.assertEqual(len(seen), 1)  # terminal ⇒ no retry

    def test_sparql_posts_text_and_parses_select_rows(self) -> None:
        seen: list[httpx.Request] = []
        envelope = {
            "results": json.dumps(
                {
                    "head": {"vars": ["s", "o"]},
                    "results": {
                        "bindings": [
                            {
                                "s": {
                                    "type": "uri",
                                    "value": "https://littlebigbrain.com/e/a",
                                },
                                "o": {"type": "literal", "value": "Acme"},
                            },
                            # Sparse row: `o` is unbound and omitted per the spec.
                            {
                                "s": {
                                    "type": "uri",
                                    "value": "https://littlebigbrain.com/e/b",
                                }
                            },
                        ]
                    },
                }
            ),
            "row_page": {
                "returned": 2,
                "total": 2,
                "offset": 0,
                "limit": 50,
                "has_more": False,
            },
        }
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(seen, {"json": envelope}),
        ) as client:
            results = client.sparql(
                "SELECT ?s ?o WHERE { ?s ?p ?o }", reason=True, limit=50
            )

        # The request is a POST of the query text plus the engine options.
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(
            str(request.url).split("?")[0], "http://h/v1/query/sparql-text"
        )
        self.assertEqual(dict(request.url.params), {"graph": "main"})
        self.assertEqual(
            json.loads(request.content),
            {"query": "SELECT ?s ?o WHERE { ?s ?p ?o }", "reason": True, "limit": 50},
        )
        # The envelope's results string is parsed into typed bindings + flat rows.
        self.assertEqual(results.vars, ["s", "o"])
        self.assertIsNone(results.boolean)
        self.assertEqual(len(results), 2)
        self.assertEqual(
            results.rows(),
            [
                {"s": "https://littlebigbrain.com/e/a", "o": "Acme"},
                {"s": "https://littlebigbrain.com/e/b"},
            ],
        )
        self.assertEqual(list(results), results.rows())
        assert results.row_page is not None
        self.assertEqual(results.row_page["total"], 2)

    def test_sparql_cursor_preserves_continuation_and_snapshot(self) -> None:
        seen: list[httpx.Request] = []
        envelope = {
            "results": json.dumps(
                {"head": {"vars": ["s"]}, "results": {"bindings": []}}
            ),
            "next_cursor": "opaque-next",
            "snapshot": SNAPSHOT,
        }
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": envelope})
        ) as client:
            first = client.query.sparql("ordered query LIMIT 25", cursor="")
            client.sparql("ordered query LIMIT 25", cursor=first.next_cursor)
        self.assertEqual(first.next_cursor, "opaque-next")
        self.assertEqual(first.snapshot, SNAPSHOT)
        self.assertEqual(json.loads(seen[0].content)["cursor"], "")
        self.assertEqual(json.loads(seen[1].content)["cursor"], "opaque-next")

    def test_sparql_parses_ask_boolean(self) -> None:
        seen: list[httpx.Request] = []
        envelope = {
            "results": json.dumps({"head": {}, "boolean": True}),
            "row_page": {
                "returned": 0,
                "total": 0,
                "offset": 0,
                "limit": 0,
                "has_more": False,
            },
        }
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": envelope})
        ) as client:
            results = client.sparql("ASK { ?s ?p ?o }")
        self.assertTrue(results.boolean)
        self.assertEqual(results.rows(), [])

    def test_sparql_pins_as_of_commit_seq_and_exposes_snapshot(self) -> None:
        seen: list[httpx.Request] = []
        snapshot = {
            "commit_seq": 9,
            "compacted_seq": 9,
            "as_of_commit_seq": 4,
            "served_at_seq": 4,
        }
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(
                seen, {"json": sparql_text_envelope(snapshot=snapshot)}
            ),
        ) as client:
            results = client.query.sparql(
                "SELECT ?s WHERE { ?s ?p ?o }", as_of_commit_seq=4
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {"query": "SELECT ?s WHERE { ?s ?p ?o }", "as_of_commit_seq": 4},
        )
        self.assertEqual(dict(seen[0].url.params), {"graph": "main"})
        self.assertEqual(results.snapshot, snapshot)
        self.assertEqual(results.rows(), [{"s": "x"}])

    def test_sparql_profile_asks_for_and_exposes_the_measurements(self) -> None:
        seen: list[httpx.Request] = []
        profile = {"total_ms": 2.5, "result_cache": "bypassed", "join_orders": []}
        envelope = {
            "results": json.dumps({"head": {"vars": []}, "results": {"bindings": []}}),
            "profile": profile,
        }
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": envelope})
        ) as client:
            profiled = client.sparql("SELECT * WHERE { ?s ?p ?o }", profile=True)
            client.query.sparql("SELECT * WHERE { ?s ?p ?o }")
        self.assertEqual(json.loads(seen[0].content)["profile"], True)
        self.assertNotIn("profile", json.loads(seen[1].content))
        self.assertEqual(profiled.profile, profile)

    def test_sparql_request_records_a_trace_and_search_reports_its_plan(self) -> None:
        seen: list[httpx.Request] = []
        query = (
            "PREFIX search: <https://littlebigbrain.com/search#> "
            'SELECT ?s WHERE { ?s search:similarTo "card payments" } LIMIT 3'
        )
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen, [{"json": search_sparql_envelope()}, {"json": sparql_text_envelope()}]
            ),
        ) as client:
            found = client.sparql(query, request="card payments")
            plain = client.query.sparql(query)
        self.assertEqual(json.loads(seen[0].content)["request"], "card payments")
        self.assertNotIn("request", json.loads(seen[1].content))
        self.assertEqual(found.rows(), [{"s": "x"}])
        self.assertEqual(found.trace_id, "tr_1")
        assert found.search is not None
        self.assertEqual(found.search["plan"], "filter_first")
        self.assertTrue(found.search["complete"])
        self.assertIsNone(plain.search)
        self.assertIsNone(plain.trace_id)

    def test_query_update_posts_sparql_update_with_an_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []
        update = (
            "INSERT DATA { <https://example.com/sku/2> "
            '<http://www.w3.org/2000/01/rdf-schema#label> "Road shoe" }'
        )
        with LbbClient(
            "http://h",
            graph="catalog",
            transport=capturing_transport(
                seen, [{"status": 204, "text": ""}, {"status": 204, "text": ""}]
            ),
        ) as client:
            answer = client.query.update(update)
            client.query.update(update, idempotency_key="catalog-2026-10-03")
        self.assertIsNone(answer)
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(str(seen[0].url), "http://h/update?graph=catalog")
        self.assertEqual(seen[0].headers["content-type"], "application/sparql-update")
        self.assertEqual(seen[0].content.decode(), update)
        self.assertTrue(seen[0].headers["idempotency-key"].startswith("sparql-update:"))
        self.assertEqual(seen[1].headers["idempotency-key"], "catalog-2026-10-03")

    def test_entities_retrieve_preserves_exact_terms_and_query_selectors(self) -> None:
        seen: list[httpx.Request] = []
        payload = record_read_payload()
        with LbbClient(
            "http://h",
            graph="people",
            default_consistency="strong",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = client.entities.retrieve(
                iri=payload["id"], as_of_commit_seq=7, limits={"assertions": 20}
            )
            typed = client.entities.retrieve_model(
                type="Person", key=" a/é ", schema_revision="schema-v1:checked"
            )
        self.assertEqual(raw, payload)
        self.assertIsInstance(typed, model_module.RecordReadResponse)
        self.assertEqual(
            typed.model_dump(by_alias=True, exclude_none=True)["properties"][0][
                "object"
            ]["@value"],
            "9007199254740993",
        )
        self.assertEqual(seen[0].url.path, "/v1/graph/entity")
        self.assertEqual(
            dict(seen[0].url.params),
            {
                "graph": "people",
                "version": "records/1",
                "iri": payload["id"],
                "consistency": "strong",
                "as_of_commit_seq": "7",
                "max_assertions": "20",
            },
        )
        self.assertEqual(seen[1].url.params["key"], " a/é ")
        self.assertEqual(seen[1].url.params["schema_revision"], "schema-v1:checked")

    def test_entities_retrieve_refuses_legacy_or_incomplete_success(self) -> None:
        for payload in [
            entity_detail_payload(),
            {**record_read_payload(), "complete": False},
        ]:
            seen: list[httpx.Request] = []
            with LbbClient(
                "http://h",
                transport=capturing_transport(
                    seen, [{"json": payload}, {"json": payload}]
                ),
            ) as client:
                for method in (
                    client.entities.retrieve,
                    client.entities.retrieve_model,
                ):
                    with self.assertRaises(LbbCapabilityError):
                        method(id="native-id")
            self.assertEqual(len(seen), 2)

    def test_entities_detail_reads_one_record_at_a_commit(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="support",
            default_consistency="strong",
            transport=capturing_transport(
                seen,
                [{"json": entity_detail_payload()}, {"json": entity_detail_payload()}],
            ),
        ) as client:
            raw = client.entities.detail(type="Ticket", key="4821", edges=50, evidence=3)
            typed = client.entities.detail_model(id="e1", as_of_commit_seq=7)
        self.assertEqual(raw["attributes"], {"priority": "high"})
        self.assertIsInstance(typed, model_module.EntityDetailResponse)
        self.assertEqual(typed.entity.name, "Login fails")
        self.assertEqual(seen[0].url.path, "/v1/graph/entity")
        # The server still sends the deprecated empty `history`, and the typed
        # read requires it: dropping it breaks this call on released SDKs.
        self.assertEqual(raw["history"], [])
        without_history = {
            key: value for key, value in entity_detail_payload().items() if key != "history"
        }
        with self.assertRaises(ValueError):
            model_module.EntityDetailResponse.model_validate(without_history)
        self.assertEqual(
            dict(seen[0].url.params),
            {
                "graph": "support",
                "type": "Ticket",
                "key": "4821",
                "consistency": "strong",
                "edges": "50",
                "evidence": "3",
            },
        )
        self.assertEqual(seen[1].url.params["as_of_commit_seq"], "7")
        self.assertNotIn("as_of", seen[1].url.params)

    def test_entity_detail_keeps_the_released_model_shape(self) -> None:
        # The server sends the response below. Released SDKs validate it against
        # `EntityDetailResponse` with `history` required, so the model keeps that
        # field, its row type and the section name `history`.
        payload = entity_detail_payload()
        self.assertEqual(payload["history"], [])
        self.assertIn("history", payload["unavailable_sections"])
        detail = model_module.EntityDetailResponse.model_validate(payload)
        self.assertEqual(detail.history, [])
        required = {
            name
            for name, field in model_module.EntityDetailResponse.model_fields.items()
            if field.is_required()
        }
        self.assertGreaterEqual(
            required,
            {
                "snapshot",
                "entity",
                "metadata",
                "current_state",
                "outgoing",
                "incoming",
                "history",
                "observations",
            },
        )
        self.assertEqual(
            set(model_module.EdgeEventRow.model_fields),
            {
                "edge_event_id",
                "source",
                "relation",
                "target",
                "op",
                "polarity",
                "commit_seq",
                "confidence",
                "valid_time",
                "evidence",
                "supersedes",
            },
        )

    def test_planner_stats_reads_one_page(self) -> None:
        seen: list[httpx.Request] = []
        stats = {"served_at_seq": None, "predicates": [], "next_cursor": None}
        with LbbClient(
            "http://h", graph="main", transport=capturing_transport(seen, {"json": stats})
        ) as client:
            self.assertEqual(client.planner_stats(), stats)
            client.planner_stats(cursor="3a", limit=50)
            client.graph("other").planner_stats(limit=1)
        self.assertEqual(
            [str(request.url) for request in seen],
            [
                "http://h/v1/graph/planner-stats?graph=main",
                "http://h/v1/graph/planner-stats?graph=main&cursor=3a&limit=50",
                "http://h/v1/graph/planner-stats?graph=other&limit=1",
            ],
        )
        self.assertEqual({request.method for request in seen}, {"GET"})

    def test_sparql_retries_read_your_writes_pending_until_the_floor_is_served(
        self,
    ) -> None:
        # A read right after a write: the published generation does not cover
        # the floor yet, so the server answers 429 with a Retry-After. The
        # query is read-only, so the client waits and asks again.
        seen: list[httpx.Request] = []
        events: list[RetryEvent] = []
        with LbbClient(
            "http://h",
            graph="main",
            retry_delay=0,
            on_retry=events.append,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 429,
                        "headers": {"retry-after": "0"},
                        "json": {
                            "error": {
                                "code": "read_your_writes_pending",
                                "retryable": True,
                            }
                        },
                    },
                    {
                        "json": sparql_text_envelope(
                            snapshot={
                                "commit_seq": 12,
                                "compacted_seq": 12,
                                "served_at_seq": 12,
                            }
                        )
                    },
                ],
            ),
        ) as client:
            results = client.sparql(
                "SELECT ?s WHERE { ?s ?p ?o }",
                consistency="eventual",
                min_indexed_seq=12,
            )
        self.assertEqual(len(seen), 2)
        self.assertEqual(
            dict(seen[1].url.params),
            {"graph": "main", "consistency": "eventual", "min_indexed_seq": "12"},
        )
        self.assertEqual(
            [event.error_code for event in events], ["read_your_writes_pending"]
        )
        assert results.snapshot is not None
        self.assertEqual(results.snapshot["served_at_seq"], 12)

    def test_sparql_does_not_retry_a_server_error_or_a_transport_failure(
        self,
    ) -> None:
        # Only a 429 is retried: the server refused the query before it ran. A
        # query that timed out (503) or a lost connection would run again.
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 503,
                        "json": {"error": {"code": "query_deadline_exceeded"}},
                    },
                    {"json": sparql_text_envelope()},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                client.sparql("SELECT ?s WHERE { ?s ?p ?o }")
        self.assertEqual(ctx.exception.code, "query_deadline_exceeded")
        self.assertEqual(len(seen), 1)

        attempts: list[httpx.Request] = []

        def refuse(request: httpx.Request) -> httpx.Response:
            attempts.append(request)
            raise httpx.ConnectError("connection refused", request=request)

        with LbbClient(
            "http://h", retry_delay=0, transport=httpx.MockTransport(refuse)
        ) as client:
            with self.assertRaises(httpx.ConnectError):
                client.sparql("SELECT ?s WHERE { ?s ?p ?o }")
        self.assertEqual(len(attempts), 1)

    def test_sparql_select_posts_structured_body(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(
                seen, {"json": {"vars": ["s"], "solutions": []}}
            ),
        ) as client:
            client.sparql_select({"patterns": [], "select": ["s"], "limit": 5})
        request = seen[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/query/sparql")
        self.assertEqual(
            json.loads(request.content), {"patterns": [], "select": ["s"], "limit": 5}
        )

    def test_wait_for_published_follows_server_managed_stages(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen,
                [
                    {"json": publication_status_payload("building", stage="rdf")},
                    {
                        "json": publication_status_payload(
                            "current", published_seq=7, stage=None
                        )
                    },
                ],
            ),
        ) as client:
            status = client.wait_for_published(7, poll_interval=0)
        self.assertEqual(status.state, model_module.PublicationState.current)
        self.assertEqual(status.published_seq, 7)
        self.assertEqual(
            [request.url.path for request in seen],
            [
                "/v1/graph/publication-status",
                "/v1/graph/publication-status",
            ],
        )

    def test_wait_for_published_surfaces_blocked_publication(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "json": publication_status_payload(
                        "blocked", stage="verify published generation"
                    )
                },
            ),
        ) as client:
            with self.assertRaisesRegex(RuntimeError, "inspect the failed job"):
                client.wait_for_published(7, poll_interval=0)

    def test_wait_for_published_reports_lifecycle_watermarks_on_timeout(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "json": publication_status_payload(
                        "building",
                        head_seq=9,
                        target_seq=9,
                        published_seq=7,
                        stage="verify_generation",
                    )
                },
            ),
        ) as client:
            with self.assertRaisesRegex(
                TimeoutError,
                "state=building, head=9, target=9, published=7, stage=verify_generation",
            ):
                client.wait_for_published(9, timeout=0, poll_interval=0)

    def test_graph_wait_for_published_keeps_the_graph_scope(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen,
                {"json": publication_status_payload("current", published_seq=7)},
            ),
        ) as client:
            status = client.graph("perritos").wait_for_published(7, poll_interval=0)
        self.assertEqual(status.published_seq, 7)
        self.assertEqual(dict(seen[0].url.params), {"graph": "perritos"})

    def test_wait_for_published_returns_during_burst_when_target_is_covered(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen,
                [
                    {
                        "json": publication_status_payload(
                            "building",
                            head_seq=12,
                            target_seq=12,
                            published_seq=5,
                            stage="building",
                        )
                    },
                    {
                        "json": publication_status_payload(
                            "building",
                            head_seq=15,
                            target_seq=15,
                            published_seq=7,
                            stage="building",
                        )
                    },
                ],
            ),
        ) as client:
            status = client.wait_for_published(7, poll_interval=0)
        self.assertEqual(status.state, model_module.PublicationState.building)
        self.assertEqual(status.published_seq, 7)
        self.assertEqual(len(seen), 2)

    def test_wait_for_published_returns_when_later_commit_is_blocked(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "json": publication_status_payload(
                        "blocked",
                        head_seq=12,
                        target_seq=12,
                        published_seq=7,
                        stage="building",
                    )
                },
            ),
        ) as client:
            status = client.wait_for_published(7, poll_interval=0)
        self.assertEqual(status.published_seq, 7)

    def test_wait_for_published_zero_still_waits_for_current(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                seen,
                [
                    {
                        "json": publication_status_payload(
                            "building", head_seq=0, target_seq=0, published_seq=0
                        )
                    },
                    {
                        "json": publication_status_payload(
                            "current", head_seq=0, target_seq=0, published_seq=0
                        )
                    },
                ],
            ),
        ) as client:
            status = client.wait_for_published(0, poll_interval=0)
        self.assertEqual(status.state, model_module.PublicationState.current)
        self.assertEqual(len(seen), 2)

    def test_graph_wait_for_published_returns_during_burst(self) -> None:
        with LbbClient(
            "http://h",
            transport=capturing_transport(
                [],
                {
                    "json": publication_status_payload(
                        "publishing",
                        head_seq=14,
                        target_seq=14,
                        published_seq=7,
                        stage="publishing",
                    )
                },
            ),
        ) as client:
            status = client.graph("perritos").wait_for_published(7, poll_interval=0)
        self.assertEqual(status.published_seq, 7)
        self.assertEqual(status.state, model_module.PublicationState.publishing)

    def test_activity_reads_the_graphs_background_work(self) -> None:
        payload = {
            "graph_id": "perritos",
            "epoch": 0,
            "observed_at_micros": 10,
            "idle": False,
            "head_seq": 3,
            "published_seq": 2,
            "target_seq": 3,
            "lag_commits": 1,
            "publication": "building",
            "write_limit": {
                "pending_commits": 1,
                "max_pending_commits": 256,
                "pending_bytes": 300,
                "max_pending_bytes": 4294967296,
            },
            "embeddings": [],
            "items": [
                {
                    "id": "graph-import:abc",
                    "kind": "import",
                    "state": "running",
                    "stage": "committing_group",
                    "subject": None,
                    "progress": {"done": 100, "total": 400, "unit": "bytes"},
                    "target_seq": None,
                    "attempts": 1,
                    "enqueued_at_micros": 1,
                    "updated_at_micros": 2,
                    "finished_at_micros": None,
                    "error": None,
                }
            ],
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = client.graph("perritos").activity()
            typed = client.graph("perritos").activity_model()
        self.assertEqual(raw["items"][0]["kind"], "import")
        self.assertEqual(typed.publication, model_module.PublicationState.building)
        self.assertEqual(typed.items[0].progress.total, 400)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("GET", "/v1/graph/activity"), ("GET", "/v1/graph/activity")],
        )
        self.assertEqual(dict(seen[0].url.params), {"graph": "perritos"})

    def test_model_activity_reads_one_month_of_the_stacks_model_use(self) -> None:
        counters = {
            "calls": 2,
            "items": 300,
            "tokens_estimate": 9000,
            "cost_micro_usd": 180,
            "gpu_seconds": 0,
            "errors": 0,
            "last_at_ms": 1_790_000_000_000,
        }
        model = {
            "feature": "index",
            "provider": "openrouter",
            "model": "openai/text-embedding-3-small",
        }
        payload = {
            "month": "2026-09",
            "months": ["2026-09", "2026-10"],
            "managed": [{**model, "label": "OpenAI text-embedding-3-small"}],
            "totals": [{**model, **counters, "graphs": 1}],
            "by_day": [{**model, **counters, "day": "2026-09-30"}],
            "by_graph": [{**model, **counters, "graph": "main"}],
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = client.model_activity(month="2026-09")
            typed = client.model_activity_model()
        self.assertEqual(raw["totals"][0]["items"], 300)
        self.assertEqual(typed.totals[0].feature, model_module.ModelActivityFeature.index)
        self.assertEqual(typed.by_graph[0].graph, "main")
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("GET", "/v1/models/activity"), ("GET", "/v1/models/activity")],
        )
        self.assertEqual(seen[0].url.params.get("month"), "2026-09")
        self.assertNotIn("month", seen[1].url.params)

    def test_daily_activity_reads_the_queries_and_facts_written_per_day(self) -> None:
        counts = {
            "queries": 5,
            "query_errors": 1,
            "facts_added": 30,
            "facts_removed": 2,
            "workflow_runs": 3,
            "last_at_ms": 1_790_000_000_000,
        }
        payload = {
            "month": "2026-11",
            "months": ["2026-10", "2026-11"],
            "scope": "namespace",
            "recording": False,
            "namespace": "acme",
            "other_graphs": False,
            "totals": counts,
            "by_day": [{**counts, "day": "2026-11-10"}],
            "by_graph": [{**counts, "graph": "crm"}],
            "by_day_graph": [{**counts, "day": "2026-11-10", "graph": "crm"}],
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = client.daily_activity("2026-11", only_namespace="acme")
            typed = client.daily_activity_model()
        self.assertEqual(raw["totals"]["queries"], 5)
        self.assertEqual(typed.by_day_graph[0].graph, "crm")
        self.assertEqual(typed.totals.workflow_runs, 3)
        self.assertEqual(typed.scope, model_module.DailyActivityScope.namespace)
        # A server that records nothing says so: the rows are empty for that
        # reason, not because the month was quiet.
        self.assertFalse(typed.recording)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("GET", "/v1/activity/daily"), ("GET", "/v1/activity/daily")],
        )
        self.assertEqual(seen[0].url.params.get("month"), "2026-11")
        self.assertEqual(seen[0].url.params.get("only_namespace"), "acme")
        self.assertNotIn("month", seen[1].url.params)
        self.assertNotIn("only_graph", seen[1].url.params)

    def test_daily_activity_reads_an_answer_without_recording(self) -> None:
        # A client newer than its server meets an answer from before the
        # field existed: absent is "not known", not an error and not False.
        counts = {
            "queries": 0,
            "query_errors": 0,
            "facts_added": 0,
            "facts_removed": 0,
            "last_at_ms": 0,
        }
        payload = {
            "month": "2026-11",
            "months": [],
            "scope": "environment",
            "other_graphs": False,
            "totals": counts,
            "by_day": [],
            "by_graph": [],
            "by_day_graph": [],
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}]),
        ) as client:
            typed = client.daily_activity_model()
        self.assertIsNone(typed.recording)
        self.assertEqual(typed.totals.queries, 0)


def _model_budget_payload() -> dict[str, Any]:
    return {
        "month": "2026-11",
        "months": ["2026-11"],
        "recording": True,
        "budget": {
            "limit_micro_usd": 85_000_000,
            "limit_source": "plan",
            "plan": "we_pay",
            "plan_allowance_micro_usd": 85_000_000,
            "state": "warning",
            "used_ratio": 0.9,
            "warn_at_ratio": 0.8,
            "resets_at": "2026-12-01T00:00:00Z",
            "resets_at_ms": 1_795_000_000_000,
        },
        "spent_micro_usd": 76_500_000,
        "left_micro_usd": 8_500_000,
        "calls": 10,
        "errors": 0,
        "unpriced_calls": 0,
        "by_feature": [{"feature": "workflows", "cost_micro_usd": 76_500_000}],
        "by_model": [
            {
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "cost_micro_usd": 76_500_000,
            }
        ],
        "by_day": [{"day": "2026-11-10", "cost_micro_usd": 76_500_000}],
        "complete": True,
        "dropped_micro_usd": 0,
        "dropped_keys": 0,
        "partial": [{"dimension": "spent", "reason": "training_not_in_dollars"}],
    }


class ModelBudgetTests(unittest.TestCase):
    def test_model_budget_reads_the_limit_the_spend_and_the_state(self) -> None:
        payload = _model_budget_payload()
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = client.model_budget("2026-11")
            typed = client.model_budget_model()
        self.assertEqual(raw["left_micro_usd"], 8_500_000)
        self.assertEqual(typed.budget.state, model_module.ModelBudgetState.warning)
        self.assertEqual(
            typed.budget.limit_source, model_module.ModelBudgetLimitSource.plan
        )
        self.assertEqual(typed.budget.plan, model_module.ModelBudgetPlan.we_pay)
        self.assertEqual(typed.budget.plan_allowance_micro_usd, 85_000_000)
        self.assertEqual(typed.by_feature[0].feature, "workflows")
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("GET", "/v1/models/budget"), ("GET", "/v1/models/budget")],
        )
        self.assertEqual(seen[0].url.params.get("month"), "2026-11")
        self.assertNotIn("month", seen[1].url.params)


class SearchAndEvalsNamespaceTests(unittest.TestCase):
    """The search setup, search, and evals namespaces send the documented requests."""

    def _client(self, seen: list[httpx.Request]) -> LbbClient:
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"ok": True})

        return LbbClient("http://h", transport=httpx.MockTransport(handler))

    @staticmethod
    def _body(request: httpx.Request) -> dict[str, Any]:
        return json.loads(request.content or b"{}")

    def test_embeddings_namespace_routes(self) -> None:
        seen: list[httpx.Request] = []
        service = "https://x.test/class/service"
        with self._client(seen) as client:
            client.embeddings.list()
            client.embeddings.get("service")
            client.embeddings.declare(
                service,
                name="service",
                from_=["label", "calls/label"],
                exclude=["notes"],
                title="display_name",
                model="m",
                dim=8,
            )
            client.embeddings.preview(
                service, from_=["label"], title="label", sample=2, iris=["https://x.test/e/a"]
            )
            client.embeddings.set_model("openai/text-embedding-3-large", dim=3072)
            client.embeddings.refresh("service")
            client.embeddings.delete("service")
            client.embeddings.search(
                "fraud checks",
                embedding="service",
                filter_=[{"class": service}, {"via": "calls", "to": "payment-service"}],
                top_k=5,
                include=["text"],
                probe=12,
                request="which services check fraud?",
                explain=True,
                rerank=True,
            )
            client.embeddings.search_settings()
            client.embeddings.set_search_settings(rerank=False)
        routes = [(request.method, request.url.path) for request in seen]
        self.assertEqual(
            routes,
            [
                ("GET", "/v1/embeddings"),
                ("GET", "/v1/embeddings"),
                ("PUT", "/v1/embeddings"),
                ("POST", "/v1/embeddings/preview"),
                ("PUT", "/v1/embeddings/model"),
                ("POST", "/v1/embeddings/refresh"),
                ("DELETE", "/v1/embeddings"),
                ("POST", "/v1/search"),
                ("GET", "/v1/search/settings"),
                ("PUT", "/v1/search/settings"),
            ],
        )
        self.assertEqual(seen[1].url.params["name"], "service")
        self.assertEqual(
            self._body(seen[2]),
            {
                "class": service,
                "name": "service",
                "from": ["label", "calls/label"],
                "exclude": ["notes"],
                "title": "display_name",
                "model": "m",
                "dim": 8,
            },
        )
        self.assertEqual(self._body(seen[3])["title"], "label")
        self.assertEqual(self._body(seen[3])["sample"], 2)
        self.assertEqual(self._body(seen[3])["iris"], ["https://x.test/e/a"])
        self.assertEqual(self._body(seen[4]), {"model": "openai/text-embedding-3-large", "dim": 3072})
        self.assertEqual(seen[5].url.params["name"], "service")
        self.assertEqual(seen[6].url.params["confirm"], "service")
        search = self._body(seen[7])
        self.assertEqual(
            search["filter"],
            [{"class": service}, {"via": "calls", "to": "payment-service"}],
        )
        self.assertTrue(search["explain"])
        self.assertEqual(search["top_k"], 5)
        self.assertEqual(search["probe"], 12)
        self.assertEqual(search["include"], ["text"])
        self.assertEqual(search["request"], "which services check fraud?")
        self.assertIs(search["rerank"], True)
        self.assertEqual(self._body(seen[9]), {"rerank": False})

    def test_an_embedding_move_onto_an_lbb_model_revert_finalize_and_check(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.embeddings.set_model(
                "base:qwen3-embedding-0.6b",
                provider="lbb",
                dim=512,
                availability="on_demand",
            )
            client.embeddings.check(queries=["fraud checks", "refunds"], max_graded=60)
            client.embeddings.check()
            client.embeddings.revert()
            client.embeddings.finalize()
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("PUT", "/v1/embeddings/model"),
                ("POST", "/v1/embeddings/model/check"),
                ("POST", "/v1/embeddings/model/check"),
                ("POST", "/v1/embeddings/model/revert"),
                ("POST", "/v1/embeddings/model/finalize"),
            ],
        )
        self.assertEqual(
            self._body(seen[0]),
            {
                "model": "base:qwen3-embedding-0.6b",
                "dim": 512,
                "provider": "lbb",
                "availability": "on_demand",
            },
        )
        self.assertEqual(
            self._body(seen[1]), {"queries": ["fraud checks", "refunds"], "max_graded": 60}
        )
        self.assertEqual(self._body(seen[2]), {})

    def test_a_search_sends_the_apps_cut_for_its_eval_trace(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.embeddings.search(
                "triple stores",
                request="triple stores",
                rerank=True,
                shown={"min_score": 0.3, "min_relevance": 0.3},
            )
        self.assertEqual(
            self._body(seen[0]),
            {
                "text": "triple stores",
                "request": "triple stores",
                "rerank": True,
                "shown": {"min_score": 0.3, "min_relevance": 0.3},
            },
        )

    def test_a_search_sends_its_read_your_writes_floor(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.embeddings.search("card payments", min_commit_seq=128)
        self.assertEqual(
            self._body(seen[0]), {"text": "card payments", "min_commit_seq": 128}
        )

    def test_a_plain_search_sends_only_the_text(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.embeddings.search("card payments")
        self.assertEqual(self._body(seen[0]), {"text": "card payments"})

    def test_evals_namespace_routes(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.evals.summary()
            client.evals.traces(limit=5, unlabeled=True)
            client.evals.trace("t1")
            client.evals.judge(trace_id="t1", limit=3)
            client.evals.goldens()
            client.evals.accept_golden("g1", consistency="strong")
            client.evals.delete_golden("g1")
            client.evals.run(consistency="eventual")
            client.evals.results(limit=2)
            client.evals.settings()
            client.evals.set_settings({"judge": "auto"})
        routes = [(request.method, request.url.path) for request in seen]
        self.assertEqual(routes[0], ("GET", "/v1/evals"))
        self.assertIn(("GET", "/v1/evals/traces"), routes)
        self.assertIn(("GET", "/v1/evals/goldens"), routes)
        self.assertEqual(seen[1].url.params["limit"], "5")
        self.assertEqual(len(seen), 11)

    def test_evals_label_judges_a_result_or_the_answer_of_a_question(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.evals.label("t1", item="e:1", valid=True)
            client.evals.label("t1", valid=True, by="agent")
            client.evals.label("t1", valid=False, sparql="ASK { ?s ?p ?o }")
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("POST", "/v1/evals/label")] * 3,
        )
        self.assertEqual(seen[0].url.params["trace"], "t1")
        self.assertEqual(self._body(seen[0]), {"item": "e:1", "valid": True})
        self.assertEqual(self._body(seen[1]), {"valid": True, "by": "agent"})
        self.assertEqual(
            self._body(seen[2]), {"valid": False, "sparql": "ASK { ?s ?p ?o }"}
        )

    def test_evals_label_names_the_route_of_a_question(self) -> None:
        seen: list[httpx.Request] = []
        with self._client(seen) as client:
            client.evals.label("t1", valid=True, route="aggregate")
        self.assertEqual(self._body(seen[0]), {"valid": True, "route": "aggregate"})

    def test_evals_run_answers_sends_the_apps_answers(self) -> None:
        seen: list[httpx.Request] = []
        route = {"kind": "lookup", "confidence": 0.75, "by": "router"}
        with self._client(seen) as client:
            client.evals.run_answers(
                [
                    {"golden": "g1", "sparql": "ASK {}", "route": route},
                    {"golden": "g2", "error": "the model timed out"},
                ],
                runner="my-agent",
                consistency="strong",
            )
            client.evals.results(runner="my-agent", limit=2)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("POST", "/v1/evals/run/answers"), ("GET", "/v1/evals/results")],
        )
        self.assertEqual(seen[0].url.params["consistency"], "strong")
        self.assertEqual(
            self._body(seen[0]),
            {
                "answers": [
                    {"golden": "g1", "sparql": "ASK {}", "route": route},
                    {"golden": "g2", "error": "the model timed out"},
                ],
                "runner": "my-agent",
            },
        )
        self.assertEqual(seen[1].url.params["runner"], "my-agent")
        self.assertEqual(seen[1].url.params["limit"], "2")


CALL_ID = "00000001790000000000-n1-0000000001-0"


def model_check_payload(**overrides: Any) -> dict[str, Any]:
    """One check of a rerank call, as ``GET /v1/models/checks`` lists it."""
    usage = {
        "tokens_in": 8000,
        "tokens_out": 3000,
        "cache_read": 0,
        "cache_write": 0,
        "cost_micro_usd": 92000,
        "ms": 41000,
    }
    payload: dict[str, Any] = {
        "v": 1,
        "call": CALL_ID,
        "job": "rerank",
        "provider": "typesafe",
        "model": "jev-latest",
        "graph": "main",
        "call_at_ms": 1_790_000_000_000,
        "summary": "refund policy",
        "judge": {
            "provider": "anthropic",
            "model": "claude-opus-5-5",
            "effort": "xhigh",
            "rubric": "relevance/1",
            "verdict": "partly",
            "score": 0.62,
            "reason": "two of four hits answer the text",
            "usage": usage,
            "at_ms": 1_790_000_050_000,
        },
        "history": [],
        "truth": {"verdict": "partly", "score": 0.62, "by": "judge"},
    }
    payload.update(overrides)
    return payload


def tuning_session_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "t1",
        "status": "queued",
        "created_at_ms": 1_790_000_000_000,
        "queries_choose": 0,
        "queries_test": 0,
        "graded_pairs": 0,
        "judge_cost_micro_usd": 0,
    }
    payload.update(overrides)
    return payload


NDJSON = {"content-type": "application/x-ndjson"}
BUSY = {"status": 503, "json": {"error": {"message": "busy", "code": "api_error"}}}


class ModelChecksAndTuningTests(unittest.TestCase):
    """The model checks, search tuning and search settings send the documented requests."""

    def test_set_search_settings_sends_the_named_fields_and_reset_as_null(self) -> None:
        seen: list[httpx.Request] = []
        settings = {"rerank": True, "rerank_depth": 60, "rerank_available": True}
        with LbbClient(
            "http://h", graph="main", transport=capturing_transport(seen, {"json": settings})
        ) as client:
            written = client.embeddings.set_search_settings(
                rerank=True, rerank_depth=60, blend=RESET, probe_factor=2.0
            )
            client.embeddings.set_search_settings(probe_factor=RESET)
            client.embeddings.set_search_settings()
        self.assertEqual(written["rerank_depth"], 60)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("PUT", "/v1/search/settings")] * 3,
        )
        self.assertEqual(seen[0].url.params["graph"], "main")
        self.assertEqual(
            json.loads(seen[0].content),
            {"rerank": True, "rerank_depth": 60, "blend": None, "probe_factor": 2.0},
        )
        self.assertEqual(json.loads(seen[1].content), {"probe_factor": None})
        self.assertEqual(json.loads(seen[2].content), {})

    def test_search_tuning_starts_lists_reads_and_applies_sessions(self) -> None:
        seen: list[httpx.Request] = []
        done = tuning_session_payload(
            status="done",
            proposal={
                "variant": "r1v1",
                "settings": {"rerank": True, "rerank_depth": 60},
                "test": {
                    "baseline_ndcg_at_10": 0.7,
                    "ndcg_at_10": 0.8,
                    "delta": 0.1,
                    "ci_low": 0.02,
                    "ci_high": 0.18,
                    "queries": 14,
                },
                "latency_delta_ms": 40,
                "cost_delta_micro_usd_per_search": 0,
            },
        )
        responses = [
            {"json": tuning_session_payload()},
            {"json": tuning_session_payload(id="t2")},
            {"json": {"sessions": [done]}},
            {"json": done},
            {"json": {**done, "applied_at_ms": 1_790_000_100_000, "applied_by": "key:k1"}},
        ]
        with LbbClient(
            "http://h", graph="main", transport=capturing_transport(seen, responses)
        ) as client:
            queued = client.embeddings.search_tuning.start()
            client.embeddings.search_tuning.start(queries=12, rounds=1)
            listed = client.embeddings.search_tuning.list(limit=5)
            session = client.embeddings.search_tuning.get("t1")
            applied = client.embeddings.search_tuning.apply("t1")
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(listed["sessions"][0]["id"], "t1")
        self.assertEqual(session["proposal"]["settings"]["rerank_depth"], 60)
        self.assertEqual(applied["applied_by"], "key:k1")
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("POST", "/v1/search/tuning"),
                ("POST", "/v1/search/tuning"),
                ("GET", "/v1/search/tuning"),
                ("GET", "/v1/search/tuning/get"),
                ("POST", "/v1/search/tuning/apply"),
            ],
        )
        self.assertEqual(json.loads(seen[0].content), {})
        self.assertEqual(json.loads(seen[1].content), {"queries": 12, "rounds": 1})
        self.assertEqual(dict(seen[2].url.params), {"graph": "main", "limit": "5"})
        self.assertEqual(dict(seen[3].url.params), {"graph": "main", "id": "t1"})
        self.assertEqual(dict(seen[4].url.params), {"graph": "main", "id": "t1"})
        self.assertEqual(seen[4].content, b"")

    def test_judge_budget_posts_are_not_retried_unless_asked(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            BUSY,
            BUSY,
            BUSY,
            {"json": {"queued": True}},
            BUSY,
            {"json": tuning_session_payload(status="done")},
        ]
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(seen, responses),
        ) as client:
            with self.assertRaises(LbbError):
                client.embeddings.search_tuning.start(queries=12)
            self.assertEqual(len(seen), 1, "a session spends the judge budget")
            with self.assertRaises(LbbError):
                client.checks.check_call(CALL_ID)
            self.assertEqual(len(seen), 2, "a check spends the judge budget")
            queued = client.checks.check_call(CALL_ID, options={"retry": True})
            self.assertEqual(queued, {"queued": True})
            self.assertEqual(len(seen), 4)
            applied = client.embeddings.search_tuning.apply("t1")
        self.assertEqual(applied["status"], "done")
        self.assertEqual(len(seen), 6, "apply sets the same settings again")

    def test_reviews_list_get_and_answer_with_an_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []
        item = {"id": "rev_1", "object": "review_item", "kind": "value", "status": "open"}
        responses = [
            {"json": {"object": "list", "data": [item], "has_more": True, "next_cursor": "c1"}},
            {"json": item},
            {"json": {**item, "status": "answered"}},
            {"json": {"batch_id": "batch_1", "answered": 1, "skipped": 0, "results": []}},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            page = client.reviews.list(
                kind=["value", "choice"], status="open", limit=2, key=["k:1", "k:2"]
            )
            got = client.reviews.get("rev_1")
            answered = client.reviews.answer(
                "rev_1",
                answer={"decision": "correct", "value": 14.25},
                revision=2,
                idempotency_key="answer-1",
            )
            client.reviews.answer_batch(
                ["rev_2"], answer={"decision": "accept"}, idempotency_key="batch-1"
            )
        self.assertEqual(page["next_cursor"], "c1")
        self.assertEqual(got["id"], "rev_1")
        self.assertEqual(answered["status"], "answered")
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("GET", "/v1/reviews"),
                ("GET", "/v1/reviews/get"),
                ("POST", "/v1/reviews/answer"),
                ("POST", "/v1/reviews/answer-batch"),
            ],
        )
        self.assertEqual(
            dict(seen[0].url.params),
            {"kind": "value,choice", "status": "open", "limit": "2", "key": "k:1,k:2"},
        )
        self.assertEqual(dict(seen[1].url.params), {"id": "rev_1"})
        self.assertEqual(dict(seen[2].url.params), {"id": "rev_1"})
        self.assertEqual(seen[2].headers["idempotency-key"], "answer-1")
        self.assertEqual(
            json.loads(seen[2].content),
            {"answer": {"decision": "correct", "value": 14.25}, "revision": 2},
        )
        self.assertEqual(seen[3].headers["idempotency-key"], "batch-1")
        self.assertEqual(
            json.loads(seen[3].content), {"ids": ["rev_2"], "answer": {"decision": "accept"}}
        )

    def test_reviews_list_and_patterns_take_the_owner_record_of_an_eval_item(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            {"json": {"object": "list", "data": [], "has_more": False}},
            {"json": {"patterns": [], "total": 0}},
            {"json": {"object": "list", "data": [], "has_more": False}},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            client.reviews.list(origin_id="evals:calibration", eval_id="s1")
            client.reviews.patterns(status="open", eval_id="s1")
            self.assertEqual(list(client.reviews.all(eval_id="call_1")), [])
        self.assertEqual(
            dict(seen[0].url.params), {"origin_id": "evals:calibration", "eval_id": "s1"}
        )
        self.assertEqual(dict(seen[1].url.params), {"status": "open", "eval_id": "s1"})
        self.assertEqual(dict(seen[2].url.params), {"eval_id": "call_1"})

    def test_reviews_list_takes_an_update_time_range(self) -> None:
        seen: list[httpx.Request] = []
        responses = [{"json": {"object": "list", "data": [], "has_more": False}}]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            client.reviews.list(
                status="open",
                updated_since=datetime(2026, 12, 1, tzinfo=timezone.utc),
                updated_until="2026-12-02T00:00:00Z",
            )
        self.assertEqual(
            dict(seen[0].url.params),
            {
                "status": "open",
                "updated_since": "2026-12-01T00:00:00+00:00",
                "updated_until": "2026-12-02T00:00:00Z",
            },
        )

    def test_reviews_all_pages_and_writes_send_a_key_of_their_own(self) -> None:
        seen: list[httpx.Request] = []
        item = {"id": "rev_1", "object": "review_item", "kind": "value", "status": "open"}
        responses = [
            {"json": {"object": "list", "data": [item], "has_more": True, "next_cursor": "c1"}},
            {"json": {"object": "list", "data": [{**item, "id": "rev_2"}], "has_more": False}},
            {"json": item},
            {"json": item},
            {"json": item},
            {"json": {"batch_id": "batch_1", "answered": 1, "skipped": 0, "results": []}},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            ids = [each["id"] for each in client.reviews.all(status="open", limit=1)]
            client.reviews.answer("rev_1", answer={"decision": "accept"})
            client.reviews.withdraw("rev_1", "superseded")
            client.reviews.comment("rev_1", text="checked", idempotency_key="comment-1")
            client.reviews.answer_batch(["rev_2"], answer={"decision": "accept"})
        self.assertEqual(ids, ["rev_1", "rev_2"])
        self.assertEqual(dict(seen[0].url.params), {"status": "open", "limit": "1"})
        self.assertEqual(
            dict(seen[1].url.params), {"status": "open", "limit": "1", "cursor": "c1"}
        )
        keys = [request.headers.get("idempotency-key") for request in seen[2:]]
        self.assertTrue(keys[0].startswith("reviews.answer:"), keys)
        self.assertTrue(keys[1].startswith("reviews.withdraw:"), keys)
        self.assertEqual(keys[2], "comment-1")
        self.assertTrue(keys[3].startswith("reviews.answer_batch:"), keys)

    def test_reviews_get_reads_the_earlier_route_of_an_older_data_plane(self) -> None:
        seen: list[httpx.Request] = []
        item = {"id": "rev_1", "object": "review_item", "kind": "value", "status": "open"}
        catch_all = {
            "error": {
                "type": "not_found_error",
                "code": "not_found",
                "message": "no route for /v1/reviews/get",
            }
        }
        missing = {
            "error": {"type": "not_found_error", "code": "not_found", "message": "no review item rev_9"}
        }
        responses = [
            {"status": 404, "json": catch_all},
            {"json": item},
            {"status": 404, "json": missing},
        ]
        with LbbClient(
            "http://h", transport=capturing_transport(seen, responses), max_retries=0
        ) as client:
            got = client.reviews.get("rev_1")
            with self.assertRaises(LbbError) as raised:
                client.reviews.get("rev_9")
        self.assertEqual(got["id"], "rev_1")
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(
            [request.url.path for request in seen],
            ["/v1/reviews/get", "/v1/reviews/detail", "/v1/reviews/get"],
        )

    def test_checks_read_the_call_log_and_check_a_call_now(self) -> None:
        seen: list[httpx.Request] = []
        row = {
            "id": CALL_ID,
            "at_ms": 1_790_000_000_000,
            "job": "rerank",
            "provider": "typesafe",
            "model": "jev-latest",
            "ok": True,
            "sampled": True,
            "summary": "refund policy",
            "check": {"verdict": "right", "score": 0.9, "by": "judge", "reviewed": False},
        }
        responses = [
            {"json": {"calls": [row], "next_after": CALL_ID}},
            {"json": {"calls": []}},
            {"json": {"call": {"id": CALL_ID}, "check": model_check_payload()}},
            {"json": {"queued": True}},
        ]
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            page = client.checks.calls(
                job=model_module.ModelJob.rerank, day="2026-10-04", checked=False, limit=20
            )
            client.checks.calls(after=CALL_ID, checked=True)
            detail = client.checks.call(CALL_ID)
            queued = client.checks.check_call(CALL_ID)
        self.assertEqual(page["calls"][0]["check"]["verdict"], "right")
        self.assertEqual(detail["check"]["judge"]["rubric"], "relevance/1")
        self.assertEqual(queued, {"queued": True})
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("GET", "/v1/models/calls"),
                ("GET", "/v1/models/calls"),
                ("GET", "/v1/models/calls/get"),
                ("POST", "/v1/models/calls/check"),
            ],
        )
        self.assertEqual(
            dict(seen[0].url.params),
            {"job": "rerank", "day": "2026-10-04", "checked": "false", "limit": "20"},
        )
        self.assertEqual(dict(seen[1].url.params), {"after": CALL_ID, "checked": "true"})
        self.assertEqual(dict(seen[2].url.params), {"id": CALL_ID})
        self.assertEqual(dict(seen[3].url.params), {"id": CALL_ID})
        self.assertEqual(seen[3].content, b"")

    def test_checks_diagnose_and_read_a_diagnosis(self) -> None:
        seen: list[httpx.Request] = []
        diagnosis = {
            "v": 2,
            "call": CALL_ID,
            "question": "which groups work on topic X?",
            "at_ms": 1_790_000_100_000,
            "served_at_seq": 168,
            "outcome": "missed",
            "summary": 'Your graph holds "Topic X", which is relevant to the question, but the answer did not reach it.',
            "next_steps": [
                {"kind": "add_alias", "text": "Add an alias.", "iri": "https://x.test/topic/x"},
                {"kind": "tune_search", "text": "Test search settings."},
            ],
            "best": {"iri": "https://x.test/topic/x", "label": "Topic X", "probe": "search", "rank": 3, "grade": 3, "reached": False},
            "cause": "present_not_found",
            "sub_cause": "ranking",
            "notes": [],
            "evidence": [{"iri": "https://x.test/topic/x", "label": "Topic X", "probe": "search", "rank": 3, "grade": 3, "reached": False}],
            "searched": ["topic"],
            "cost_micro_usd": 90_000,
            "judge_model": "claude-opus-5-5",
        }
        responses = [{"json": diagnosis}, {"json": diagnosis}]
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, responses)
        ) as client:
            made = client.checks.diagnose(CALL_ID)
            read = client.checks.diagnosis(CALL_ID)
        typed = model_module.ModelCheckDiagnosis.model_validate(made)
        self.assertEqual(typed.outcome, model_module.DiagnosisOutcome.missed)
        self.assertEqual(typed.next_steps[0].kind, model_module.DiagnosisStepKind.add_alias)
        self.assertEqual(read, made)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [("POST", "/v1/models/checks/diagnose"), ("GET", "/v1/models/checks/diagnosis")],
        )
        self.assertEqual(dict(seen[0].url.params), {"graph": "crm", "call": CALL_ID})
        self.assertEqual(seen[0].content, b"")

    def test_checks_answer_tests_estimate_start_and_read_a_verdict(self) -> None:
        seen: list[httpx.Request] = []
        test = {
            "id": "atest_0123456789abcdef01234567",
            "object": "answer_test",
            "created": "2026-11-19T19:00:00Z",
            "call": CALL_ID,
            "step": "tune_search",
            "change": {"kind": "ask_rerank"},
            "status": "done",
            "verdict": "no_change",
            "warnings": [],
            "replays": 2,
            "max_cost_micro_usd": 15_000_000,
            "estimate_micro_usd": 3_000_000,
            "cost_micro_usd": 2_400_000,
            "failed": {"items": 4, "a": 0.5, "b": 0.5, "delta": 0.0, "ci_low": -0.25, "ci_high": 0.25},
            "items": [],
        }
        estimate = {
            "object": "answer_test_estimate",
            "failed_items": 4,
            "guard_items": 10,
            "answers": 36,
            "estimate_micro_usd": 3_000_000,
            "max_cost_micro_usd": 15_000_000,
        }
        responses = [{"json": estimate}, {"json": test}, {"json": test}]
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, responses)
        ) as client:
            priced = client.checks.answer_tests.estimate(CALL_ID, step=0, guard=10)
            started = client.checks.answer_tests.create(CALL_ID, step=0, guard=10)
            read = client.checks.answer_tests.get(started["id"])
        self.assertEqual(priced["answers"], 36)
        typed = model_module.AnswerTest.model_validate(read)
        self.assertEqual(typed.verdict, model_module.AnswerTestVerdict.no_change)
        self.assertEqual(typed.change.kind, model_module.AnswerTestChangeKind.ask_rerank)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("POST", "/v1/models/checks/answer-tests/estimate"),
                ("POST", "/v1/models/checks/answer-tests"),
                ("GET", "/v1/models/checks/answer-tests/get"),
            ],
        )
        self.assertEqual(dict(seen[1].url.params), {"graph": "crm", "call": CALL_ID})
        self.assertEqual(json.loads(seen[1].content), {"step": 0, "guard": 10})
        self.assertEqual(dict(seen[2].url.params), {"graph": "crm", "id": test["id"]})

    def test_instructions_make_publish_bind_resolve_and_ask_with_a_draft(self) -> None:
        seen: list[httpx.Request] = []
        made = {
            "id": "ins_0123456789abcdef01234567",
            "object": "instructions",
            "use": "ask",
            "name": "topics",
            "created_at": "2026-11-19T10:00:00.000Z",
            "version": "b1cb9dd7c3275c16033a21c0",
            "text": "Topic questions: search the topic class by meaning.",
            "examples": [],
            "versions": [
                {
                    "version": "b1cb9dd7c3275c16033a21c0",
                    "state": "draft",
                    "source": "person",
                    "created_at": "2026-11-19T10:00:00.000Z",
                    "created_by": "token",
                }
            ],
            "bindings": [],
        }
        binding = {
            "use": "ask",
            "scope": "environment",
            "id": made["id"],
            "version": made["version"],
            "since": "2026-11-19T10:01:00.000Z",
            "by": "token",
        }
        responses = [
            {"json": made},
            {"json": {**made, "published_version": made["version"]}},
            {"json": binding},
            {"json": {"use": "ask", "from": "environment", "text": made["text"], "examples": []}},
        ]
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, responses)
        ) as client:
            created = client.instructions.create(name="topics", text=made["text"])
            published = client.instructions.publish(id=created.id, version=created.version)
            bound = client.instructions.bind(
                id=created.id, version=created.version, expected_version=""
            )
            resolved = client.instructions.resolve()
        self.assertEqual(created.versions[0].state, model_module.InstructionsVersionState.draft)
        self.assertEqual(published.published_version, made["version"])
        self.assertEqual(bound.scope, model_module.InstructionsScope.environment)
        self.assertEqual(resolved.from_, model_module.InstructionsResolvedFrom.environment)
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("POST", "/v1/instructions"),
                ("POST", "/v1/instructions/publish"),
                ("PUT", "/v1/instructions/bindings"),
                ("GET", "/v1/instructions/resolve"),
            ],
        )
        self.assertIn("idempotency-key", seen[0].headers)
        self.assertEqual(
            json.loads(seen[0].content),
            {"use": "ask", "name": "topics", "text": made["text"]},
        )
        self.assertEqual(
            json.loads(seen[2].content),
            {
                "use": "ask",
                "scope": "environment",
                "id": made["id"],
                "version": made["version"],
                "expected_version": "",
            },
        )
        from lbb._client_base import _ask_body

        body = _ask_body(
            "q",
            context=None,
            route=None,
            mode=None,
            limit=None,
            as_of_commit_seq=None,
            today=None,
            instructions={"id": made["id"], "version": made["version"]},
        )
        self.assertEqual(body["instructions"], {"id": made["id"], "version": made["version"]})

    def test_checks_list_review_summarize_and_export_a_month(self) -> None:
        seen: list[httpx.Request] = []
        corrected = model_check_payload(
            review={
                "by": "key:k1",
                "at_ms": 1_790_000_100_000,
                "agree": False,
                "verdict": "wrong",
                "note": "the hits are about returns",
            },
            truth={"verdict": "wrong", "score": 0.0, "by": "person"},
        )
        lines = [{"call": None, "check": model_check_payload()}, {"call": None, "check": corrected}]
        responses = [
            {"json": {"checks": [corrected], "next_after": "c0"}},
            {"json": model_check_payload(review={"by": "key:k1", "at_ms": 1, "agree": True})},
            {"json": corrected},
            {"json": {"month": "2026-10", "jobs": [], "judge": {"agreement": 0.5}}},
            {"text": "".join(json.dumps(line) + "\n" for line in lines), "headers": NDJSON},
            {"text": "", "headers": NDJSON},
        ]
        with LbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen, responses)
        ) as client:
            listed = client.checks.list(
                job="rerank",
                month="2026-10",
                verdict=model_module.CheckVerdict.wrong,
                reviewed=True,
                limit=10,
            )
            agreed = client.checks.review(CALL_ID, agree=True)
            reviewed = client.checks.review(
                CALL_ID,
                agree=False,
                verdict="wrong",
                reference={"grades": {"https://x.test/e/a": 0}},
                note="the hits are about returns",
            )
            summary = client.checks.summary(month="2026-10")
            exported = client.checks.export(job="rerank", month="2026-10")
            empty = client.checks.export()
        self.assertEqual(listed["checks"][0]["truth"]["by"], "person")
        self.assertIs(agreed["review"]["agree"], True)
        self.assertEqual(reviewed["truth"]["verdict"], "wrong")
        self.assertEqual(summary["judge"]["agreement"], 0.5)
        self.assertEqual(exported, lines)
        self.assertEqual(empty, [])
        self.assertEqual(
            [(request.method, request.url.path) for request in seen],
            [
                ("GET", "/v1/models/checks"),
                ("POST", "/v1/models/checks/review"),
                ("POST", "/v1/models/checks/review"),
                ("GET", "/v1/models/checks/summary"),
                ("GET", "/v1/models/checks/export"),
                ("GET", "/v1/models/checks/export"),
            ],
        )
        self.assertEqual(
            dict(seen[0].url.params),
            {
                "graph": "crm",
                "job": "rerank",
                "month": "2026-10",
                "verdict": "wrong",
                "reviewed": "true",
                "limit": "10",
            },
        )
        self.assertEqual(dict(seen[1].url.params), {"graph": "crm", "id": CALL_ID})
        self.assertEqual(json.loads(seen[1].content), {"agree": True})
        self.assertEqual(
            json.loads(seen[2].content),
            {
                "agree": False,
                "verdict": "wrong",
                "reference": {"grades": {"https://x.test/e/a": 0}},
                "note": "the hits are about returns",
            },
        )
        self.assertEqual(seen[3].url.params["month"], "2026-10")
        self.assertEqual(
            dict(seen[4].url.params), {"graph": "crm", "job": "rerank", "month": "2026-10"}
        )
        self.assertEqual(dict(seen[5].url.params), {"graph": "crm"})


TRIAL_ID = "00000001791454313946-18f056c7"
HAIKU_LOW = {"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "low"}


def trial_side(score: float) -> dict[str, Any]:
    return {"right": score, "score": score, "cost_micro_usd_per_call": 700, "ms_p50": 4000, "failed": 0}


def trial_report(calls: int) -> dict[str, Any]:
    return {
        "calls": calls,
        "current": trial_side(0.86),
        "candidate": trial_side(0.91),
        "delta": 0.05,
        "ci_low": -0.006,
        "ci_high": 0.105,
        "outcome": "same" if calls >= 10 else "too_few",
        "qualifies": calls >= 20,
        "cost_ratio": 0.05,
    }


def trial_payload(status: str = "collecting", calls: int = 24) -> dict[str, Any]:
    return {
        "id": TRIAL_ID,
        "job": "ask",
        "candidate": HAIKU_LOW,
        "current": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "low"},
        "status": status,
        "created_at_ms": 1,
        "by": "token",
        "target": 40,
        "until_ms": 2,
        "budget_micro_usd": 3_000_000,
        "candidate_cost_micro_usd": 20_000,
        "judge_cost_micro_usd": 300_000,
        "report": trial_report(calls),
    }


def switch_payload() -> dict[str, Any]:
    return {
        "job": "ask",
        "model": HAIKU_LOW,
        "trial": TRIAL_ID,
        "report": trial_report(24),
        "by": "token",
        "at_ms": 3,
    }


class ModelTrialsAndSwitchesTests(unittest.TestCase):
    def test_trials_and_switches_map_each_operation_to_its_route_with_typed_answers(self) -> None:
        seen: list[httpx.Request] = []
        compared = {
            "call": "c1",
            "call_at_ms": 1,
            "summary": "how many services are there",
            "truth": {"verdict": "right", "score": 1.0, "by": "judge"},
            "current": {"provider": "anthropic", "model": "claude-haiku-5-5", "cost_micro_usd": 700, "ms": 4000},
            "candidate": {"provider": "anthropic", "model": "claude-haiku-5-5", "cost_micro_usd": 800, "ms": 4100},
            "replayed": True,
            "at_ms": 2,
        }
        responses = [
            {"json": {"jobs": [{"job": "ask", "checked": 24, "candidates": []}], "available": True, "budget_micro_usd": 3_000_000, "target_default": 40, "target_max": 100}},
            {"json": {"trials": [trial_payload("running", 0)], "skipped": [{"job": "route", "reason": "Jev does not answer questions."}]}},
            {"json": {"trials": [trial_payload()]}},
            {"json": trial_payload()},
            {"json": {"trial": TRIAL_ID, "job": "ask", "compared": compared, "answer": {"output": {}, "current": {"output": {}}}}},
            {"json": trial_payload("stopped")},
            {"json": trial_payload("running")},
            {"json": {"switches": []}},
            {"json": switch_payload()},
            {"json": {"switches": []}},
        ]
        with LbbClient("http://h", graph="crm", transport=capturing_transport(seen, responses)) as client:
            options = client.models.trials.options()
            started = client.models.trials.create(
                candidate=HAIKU_LOW, jobs=[model_module.ModelJob.ask, "route"], target=20
            )
            listed = client.models.trials.list(job="ask", limit=5)
            trial = client.models.trials.get(TRIAL_ID)
            call = client.models.trials.call(TRIAL_ID, "c1")
            stopped = client.models.trials.stop(TRIAL_ID)
            client.models.trials.limit(TRIAL_ID, 10.0)
            client.models.switches.list()
            switched = client.models.switches.create(trial=TRIAL_ID)
            client.models.switches.revert(model_module.ModelJob.ask)
        # Typed answers: attribute access all the way down.
        self.assertTrue(options.available)
        self.assertEqual(options.jobs[0].checked, 24)
        self.assertEqual(started.trials[0].status.value, "running")
        self.assertEqual(started.skipped[0].job.value, "route")
        self.assertEqual(listed.trials[0].report.calls, 24)
        self.assertTrue(trial.report.qualifies)
        self.assertTrue(call.compared.replayed)
        self.assertEqual(stopped.status.value, "stopped")
        self.assertEqual(switched.model.effort, "low")
        self.assertEqual(
            [(request.method, request.url.path, dict(request.url.params)) for request in seen],
            [
                ("GET", "/v1/models/trials/options", {"graph": "crm"}),
                ("POST", "/v1/models/trials", {"graph": "crm"}),
                ("GET", "/v1/models/trials", {"graph": "crm", "job": "ask", "limit": "5"}),
                ("GET", "/v1/models/trials/get", {"graph": "crm", "id": TRIAL_ID}),
                ("GET", "/v1/models/trials/call", {"graph": "crm", "id": TRIAL_ID, "call": "c1"}),
                ("POST", "/v1/models/trials/stop", {"graph": "crm", "id": TRIAL_ID}),
                ("POST", "/v1/models/trials/limit", {"graph": "crm", "id": TRIAL_ID}),
                ("GET", "/v1/models/switches", {"graph": "crm"}),
                ("POST", "/v1/models/switches", {"graph": "crm"}),
                ("POST", "/v1/models/switches/revert", {"graph": "crm", "job": "ask"}),
            ],
        )
        self.assertEqual(
            json.loads(seen[1].content),
            {"candidate": HAIKU_LOW, "jobs": ["ask", "route"], "target": 20},
        )
        self.assertEqual(json.loads(seen[6].content), {"max_cost_usd": 10.0})
        self.assertEqual(json.loads(seen[8].content), {"trial": TRIAL_ID})

    def test_a_typed_candidate_drops_an_unset_effort(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": {"trials": []}})
        ) as client:
            client.models.trials.create(
                candidate=model_module.ModelTrialModel(provider="typesafe", model="jev-latest"),
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {"candidate": {"provider": "typesafe", "model": "jev-latest"}},
        )

    def test_wait_reads_until_the_trial_compared_what_it_can(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            {"json": trial_payload("running", 0)},
            {"json": trial_payload("running", 12)},
            {"json": trial_payload("collecting", 24)},
        ]
        progress: list[int] = []
        with LbbClient("http://h", transport=capturing_transport(seen, responses)) as client:
            trial = client.models.trials.wait(
                TRIAL_ID, poll_interval=0, on_update=lambda t: progress.append(t.report.calls)
            )
        self.assertEqual(trial.status.value, "collecting")
        self.assertEqual(progress, [0, 12, 24])
        self.assertEqual(len(seen), 3)

        # until="ended" reads on while the trial collects new checks.
        seen.clear()
        ended = [{"json": trial_payload("collecting", 24)}, {"json": trial_payload("done", 40)}]
        with LbbClient("http://h", transport=capturing_transport(seen, ended)) as client:
            done = client.models.trials.wait(TRIAL_ID, until="ended", poll_interval=0)
        self.assertEqual(done.status.value, "done")
        self.assertEqual(len(seen), 2)

        # A time limit raises with what the trial did so far.
        stuck = [{"json": trial_payload("running", 3)} for _ in range(3)]
        with LbbClient("http://h", transport=capturing_transport([], stuck)) as client:
            with self.assertRaisesRegex(TimeoutError, r"running, 3 calls compared"):
                client.models.trials.wait(TRIAL_ID, timeout=0, poll_interval=0)
            with self.assertRaises(ValueError):
                client.models.trials.wait(TRIAL_ID, until="forever")


def choice_payload(use: str = "extract", scope: str = "environment") -> dict[str, Any]:
    return {
        "id": "mch_000000000000000000000001",
        "object": "model_choice",
        "created": "2026-10-22T09:00:00Z",
        "use": use,
        "scope": scope,
        "graph": "crm" if scope == "workflow" else None,
        "workflow": "products" if scope == "workflow" else None,
        "model": HAIKU_LOW,
        "source": "person",
        "since": "2026-10-22T09:00:00Z",
        "by": "token",
        "default": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "medium"},
        "choosable": True,
        "options": [],
    }


EXPERIMENT = "exp_1791967648726a1b2c3d4e5f6"


class ModelChoicesTests(unittest.TestCase):
    def test_choices_map_each_operation_to_its_route_with_typed_answers(self) -> None:
        seen: list[httpx.Request] = []
        page = {"object": "list", "data": [choice_payload()], "has_more": False}
        responses = [
            {"json": page},
            {"json": {**page, "has_more": True, "next_cursor": "mch_1"}},
            {"json": page},
            {"json": choice_payload(scope="workflow")},
            {"json": {"id": "mch_2", "object": "model_choice", "deleted": True}},
        ]
        with LbbClient("http://h", graph="crm", transport=capturing_transport(seen, responses)) as client:
            listed = client.models.choices.list(workflow="products", use=model_module.ModelUse.extract)
            rows = list(client.models.choices.all(limit=1))
            chosen = client.models.choices.put(
                use="extract",
                model=model_module.ModelTrialModel(
                    provider="anthropic", model="claude-haiku-5-5", effort="low"
                ),
                workflow="products",
            )
            back = client.models.choices.delete(use="decide")
        self.assertEqual(listed.data[0].source.value, "person")
        self.assertEqual(len(rows), 2)
        self.assertEqual(chosen.scope.value, "workflow")
        self.assertTrue(back.deleted)
        self.assertTrue(seen[3].headers["idempotency-key"].startswith("models.choices.put:"))
        self.assertTrue(seen[4].headers["idempotency-key"].startswith("models.choices.delete:"))
        self.assertEqual(
            [(request.method, request.url.path, dict(request.url.params)) for request in seen],
            [
                ("GET", "/v1/models/choices", {"graph": "crm", "workflow": "products", "use": "extract"}),
                ("GET", "/v1/models/choices", {"graph": "crm", "limit": "1"}),
                ("GET", "/v1/models/choices", {"graph": "crm", "limit": "1", "cursor": "mch_1"}),
                ("PUT", "/v1/models/choices", {"graph": "crm"}),
                ("DELETE", "/v1/models/choices", {"graph": "crm", "use": "decide"}),
            ],
        )
        self.assertEqual(
            json.loads(seen[3].content),
            {"use": "extract", "model": HAIKU_LOW, "workflow": "products"},
        )

    def test_a_choice_applies_an_experiments_b_and_the_row_names_it(self) -> None:
        seen: list[httpx.Request] = []
        responses = [{"json": {**choice_payload(scope="workflow"), "experiment": EXPERIMENT}}]
        with LbbClient("http://h", graph="crm", transport=capturing_transport(seen, responses)) as client:
            row = client.models.choices.put(
                use="extract", model=HAIKU_LOW, workflow="products", experiment=EXPERIMENT
            )
        self.assertEqual(row.experiment, EXPERIMENT)
        self.assertEqual(
            json.loads(seen[0].content),
            {"use": "extract", "model": HAIKU_LOW, "workflow": "products", "experiment": EXPERIMENT},
        )

    def test_a_call_names_its_choice(self) -> None:
        call = model_module.ModelCallChoice.model_validate(
            {"id": "mch_1", "scope": "workflow", "source": "person"}
        )
        self.assertFalse(call.fallback)
        test = model_module.ModelCallChoice.model_validate(
            {"scope": "test", "source": "person", "fallback": True}
        )
        self.assertIsNone(test.id)
        self.assertTrue(test.fallback)


class AsyncModelChoicesTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_choices_list_put_and_delete(self) -> None:
        seen: list[httpx.Request] = []
        page = {"object": "list", "data": [choice_payload()], "has_more": False}
        responses = [
            {"json": page},
            {"json": page},
            {"json": choice_payload()},
            {"json": {"id": "mch_1", "object": "model_choice", "deleted": True}},
            {"json": choice_payload(scope="workflow")},
        ]
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport(seen, responses)
        ) as client:
            listed = await client.models.choices.list()
            rows = [row async for row in client.models.choices.all()]
            await client.models.choices.put(use="extract", model=HAIKU_LOW)
            await client.models.choices.delete(use="extract")
            await client.models.choices.put(
                use="extract", model=HAIKU_LOW, workflow="products", experiment=EXPERIMENT
            )
        self.assertEqual(listed.data[0].use.value, "extract")
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            [request.method for request in seen], ["GET", "GET", "PUT", "DELETE", "PUT"]
        )
        self.assertEqual(json.loads(seen[-1].content)["experiment"], EXPERIMENT)


class AsyncModelTrialsTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_trials_wait_and_switch(self) -> None:
        seen: list[httpx.Request] = []
        responses = [
            {"json": {"trials": [trial_payload("running", 0)]}},
            {"json": trial_payload("running", 5)},
            {"json": trial_payload("collecting", 24)},
            {"json": switch_payload()},
        ]
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport(seen, responses)
        ) as client:
            started = await client.models.trials.create(candidate=HAIKU_LOW, jobs=["ask"])
            trial = await client.models.trials.wait(started.trials[0].id, poll_interval=0)
            switched = await client.models.switches.create(trial=trial.id)
        self.assertTrue(trial.report.qualifies)
        self.assertEqual(switched.trial, TRIAL_ID)
        self.assertEqual(
            [request.url.path for request in seen],
            [
                "/v1/models/trials",
                "/v1/models/trials/get",
                "/v1/models/trials/get",
                "/v1/models/switches",
            ],
        )


class AsyncReviewsTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_reviews_page_all_and_read_the_earlier_route(self) -> None:
        seen: list[httpx.Request] = []
        item = {"id": "rev_1", "object": "review_item", "kind": "value", "status": "open"}
        catch_all = {
            "error": {"code": "not_found", "message": "no route for /v1/reviews/get"}
        }
        responses = [
            {"json": {"object": "list", "data": [item], "has_more": True, "next_cursor": "c1"}},
            {"json": {"object": "list", "data": [], "has_more": False}},
            {"status": 404, "json": catch_all},
            {"json": item},
        ]
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport(seen, responses), max_retries=0
        ) as client:
            ids = [each["id"] async for each in client.reviews.all(kind="value")]
            got = await client.reviews.get("rev_1")
        self.assertEqual(ids, ["rev_1"])
        self.assertEqual(got["id"], "rev_1")
        self.assertEqual(
            [request.url.path for request in seen],
            ["/v1/reviews", "/v1/reviews", "/v1/reviews/get", "/v1/reviews/detail"],
        )


class AsyncStarterWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def await_each_starter_workflow_method(self, target: Any) -> list[Any]:
        """Await each starter workflow method, in the order of
        ``STARTER_WORKFLOW_ROUTES``, and return the answers."""
        for name in (
            "workflow_starters",
            "use_workflow_starter",
            "triggered_workflows",
            "triggered_workflow",
            "preview_triggered_workflow",
            "refresh_triggered_workflow",
            "pause_triggered_workflow",
            "delete_triggered_workflow",
        ):
            self.assertTrue(
                inspect.iscoroutinefunction(getattr(target, name)), name
            )
        return [
            await target.workflow_starters(),
            await target.triggered_workflows(),
            await target.triggered_workflow("ontology.fit", "interview"),
            await target.use_workflow_starter(
                "ontology.fit",
                class_="Interview",
                fields=["transcript"],
                params={"context": "employee interviews"},
            ),
            await target.preview_triggered_workflow(
                "search.embed", class_="Ticket", sample=3, iris=["https://x.test/e/1"]
            ),
            await target.refresh_triggered_workflow("ontology.fit", "interview"),
            await target.pause_triggered_workflow("workflow", "notes"),
            await target.delete_triggered_workflow("ontology.fit", "interview"),
        ]

    async def test_async_client_awaits_each_starter_workflow_method(self) -> None:
        seen: list[httpx.Request] = []
        triggered = {"starter": "ontology.fit", "name": "interview"}
        answers: list[Any] = [
            {"starters": []},
            {"starters": [triggered]},
            triggered,
            triggered,
            {"starter": "ontology.fit", "name": "interview", "instance_count": 4},
            {"starter": triggered, "queued": True},
            {"starter": "workflow", "name": "notes"},
            {"deleted": True},
        ]
        async with AsyncLbbClient(
            "http://h",
            graph="crm",
            transport=capturing_transport(
                seen, [{"json": answer} for answer in answers]
            ),
        ) as client:
            results = await self.await_each_starter_workflow_method(client)
        self.assertEqual(results, answers)
        assert_starter_workflow_requests(self, seen, "crm")

    async def test_async_graph_scope_awaits_each_starter_workflow_method(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h", graph="crm", transport=capturing_transport(seen)
        ) as client:
            results = await self.await_each_starter_workflow_method(
                client.graph("sales")
            )
        self.assertEqual(results, [{}] * 8)
        assert_starter_workflow_requests(self, seen, "sales")


class AsyncModelChecksAndTuningTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_checks_tuning_and_settings(self) -> None:
        seen: list[httpx.Request] = []
        line = {"call": None, "check": model_check_payload()}
        responses = [
            {"json": {"month": "2026-10", "jobs": []}},
            {"text": json.dumps(line) + "\n", "headers": NDJSON},
            {"json": model_check_payload(review={"by": "token", "at_ms": 1, "agree": True})},
            BUSY,
            {"json": tuning_session_payload()},
            {"json": {"rerank": False, "rerank_available": True}},
        ]
        async with AsyncLbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(seen, responses),
        ) as client:
            summary = await client.checks.summary()
            exported = await client.checks.export(month="2026-10")
            agreed = await client.checks.review(CALL_ID, agree=True, note="right order")
            with self.assertRaises(LbbError):
                await client.checks.check_call(CALL_ID)
            session = await client.embeddings.search_tuning.start(rounds=2)
            settings = await client.embeddings.set_search_settings(rerank=False, blend=RESET)
        self.assertEqual(summary["month"], "2026-10")
        self.assertEqual(exported, [line])
        self.assertIs(agreed["review"]["agree"], True)
        self.assertEqual(session["id"], "t1")
        self.assertIs(settings["rerank"], False)
        self.assertEqual(len(seen), 6, "the check that failed was sent once")
        self.assertEqual(json.loads(seen[2].content), {"agree": True, "note": "right order"})
        self.assertEqual(json.loads(seen[4].content), {"rounds": 2})
        self.assertEqual(json.loads(seen[5].content), {"rerank": False, "blend": None})


def ask_payload(**overrides: Any) -> dict[str, Any]:
    """A ``POST /v1/query/ask`` response: the loop answered from one query."""
    result = sparql_text_envelope({"commit_seq": 7, "compacted_seq": 7, "served_at_seq": 7})
    result["trace_id"] = "tr_1"
    payload: dict[str, Any] = {
        "route": {
            "kind": "lookup",
            "confidence": 0.92,
            "by": "router",
            "probabilities": {"lookup": 0.92, "search": 0.08},
        },
        "query": {
            "sparql": "SELECT ?s WHERE { ?s ?p ?o }",
            "entailment": "none",
        },
        "rationale": "The rows of step 1 name the services.",
        "result": result,
        "attempts": 1,
        "grounding": {
            "commit_seq": 7,
            "classes": 3,
            "properties": 5,
            "embeddings": 0,
            "age_ms": 10,
        },
        "models": [],
        "timings": {
            "ground_ms": 1,
            "route_ms": 2,
            "rewrite_ms": 3,
            "run_ms": 4,
            "total_ms": 10,
        },
        "answer": {
            "text": "One service.",
            "citations": ["https://x.test/e/a"],
            "chart": {"kind": "table", "x": "s"},
        },
        "steps": [
            {
                "n": 1,
                "tool": "sparql",
                "input": {"query": "SELECT ?s WHERE { ?s ?p ?o }"},
                "ok": True,
                "rows": 1,
                "ms": 9,
            }
        ],
    }
    payload.update(overrides)
    return payload


def route_payload() -> dict[str, Any]:
    """A ``mode: "route"`` response: the route, no query, no rows, no answer."""
    payload = ask_payload(rationale="The router chose the route.", attempts=0)
    for name in ("query", "result", "answer", "steps"):
        del payload[name]
    return payload


class QueryAskTests(unittest.TestCase):
    """``query.ask`` sends the documented ``POST /v1/query/ask`` request."""

    def test_ask_sends_only_the_question_and_parses_the_answer(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="main",
            default_consistency="eventual",
            transport=capturing_transport(seen, {"json": ask_payload()}),
        ) as client:
            answer = client.query.ask("Which services exist?")
        self.assertIsInstance(answer, QueryAskResult)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].method, "POST")
        self.assertEqual(seen[0].url.path, "/v1/query/ask")
        self.assertEqual(seen[0].url.params["graph"], "main")
        self.assertEqual(seen[0].url.params["consistency"], "eventual")
        self.assertEqual(json.loads(seen[0].content), {"question": "Which services exist?"})
        self.assertEqual(answer.answer, "One service.")
        self.assertEqual(answer.citations, ["https://x.test/e/a"])
        self.assertEqual(answer.chart, {"kind": "table", "x": "s"})
        self.assertEqual([step["tool"] for step in answer.steps], ["sparql"])
        self.assertEqual(answer.route["kind"], "lookup")
        self.assertEqual(
            answer.query, {"sparql": "SELECT ?s WHERE { ?s ?p ?o }", "entailment": "none"}
        )
        self.assertEqual(answer.rationale, "The rows of step 1 name the services.")
        self.assertEqual(answer.rows, [{"s": "x"}])
        self.assertEqual(answer.vars, ["s"])
        self.assertIsNone(answer.boolean)
        self.assertEqual(
            answer.snapshot, {"commit_seq": 7, "compacted_seq": 7, "served_at_seq": 7}
        )
        self.assertIsNone(answer.error)
        self.assertEqual(answer.trace_id, "tr_1")
        self.assertEqual(answer.response, ask_payload())
        self.assertFalse(hasattr(answer, "rewrite"))

    def test_ask_sends_every_field_and_serializes_enums_and_models(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": ask_payload()})
        ) as client:
            client.query.ask(
                "Which services exist?",
                context="Services of the platform team.",
                route=model_module.QueryRoute.lookup,
                mode=model_module.QueryRewriteMode.answer,
                limit=10,
                as_of_commit_seq=0,
                today="2026-10-04",
                include_grounding=False,
                anchor=["https://x.test/e/a"],
                timeline=[
                    model_module.QueryRewriteTimelinePoint(date="2026-05-20", as_of_commit_seq=1),
                    {"date": "2026-06-05", "as_of_commit_seq": 2, "label": "Tender"},
                ],
                consistency="strong",
            )
        self.assertEqual(seen[0].url.path, "/v1/query/ask")
        self.assertEqual(seen[0].url.params["consistency"], "strong")
        self.assertEqual(
            json.loads(seen[0].content),
            {
                "question": "Which services exist?",
                "context": "Services of the platform team.",
                "route": "lookup",
                "mode": "answer",
                "limit": 10,
                "as_of_commit_seq": 0,
                "today": "2026-10-04",
                "include_grounding": False,
                "anchor": ["https://x.test/e/a"],
                "timeline": [
                    {"date": "2026-05-20", "as_of_commit_seq": 1},
                    {"date": "2026-06-05", "as_of_commit_seq": 2, "label": "Tender"},
                ],
            },
        )

    def test_ask_takes_no_run_and_no_previous(self) -> None:
        with LbbClient(
            "http://h", transport=capturing_transport([], {"json": ask_payload()})
        ) as client:
            ask: Any = client.query.ask
            with self.assertRaises(TypeError):
                ask("Which services exist?", run=True)
            with self.assertRaises(TypeError):
                ask("Which services exist?", previous=[{"sparql": "ASK {}"}])
            self.assertFalse(hasattr(client.query, "rewrite"))
            self.assertFalse(hasattr(client.query, "rewrite_stream"))

    def test_route_mode_returns_the_route_alone(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": route_payload()})
        ) as client:
            routed = client.query.ask(
                "Which services exist?", mode="route", include_grounding=True
            )
        self.assertEqual(
            json.loads(seen[0].content),
            {"question": "Which services exist?", "mode": "route", "include_grounding": True},
        )
        self.assertEqual(routed.route["kind"], "lookup")
        self.assertEqual(routed.rationale, "The router chose the route.")
        self.assertIsNone(routed.answer)
        self.assertIsNone(routed.query)
        self.assertEqual(routed.rows, [])
        self.assertEqual(routed.citations, [])
        self.assertIsNone(routed.chart)
        self.assertEqual(routed.steps, [])
        self.assertIsNone(routed.trace_id)

    def test_ask_is_not_retried_unless_the_caller_asks(self) -> None:
        failure = {
            "status": 503,
            "json": {"error": {"message": "try again", "code": "rewrite_model_unavailable"}},
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(seen, [failure, {"json": ask_payload()}]),
        ) as client:
            with self.assertRaises(LbbError) as raised:
                client.query.ask("Which services exist?")
        self.assertEqual(raised.exception.code, "rewrite_model_unavailable")
        self.assertEqual(len(seen), 1)

        seen.clear()
        with LbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(seen, [failure, {"json": ask_payload()}]),
        ) as client:
            answer = client.query.ask("Which services exist?", options={"retry": True})
        self.assertEqual(len(seen), 2)
        self.assertEqual(answer.answer, "One service.")

    def test_a_loop_that_stopped_keeps_the_best_rows_and_the_error(self) -> None:
        stopped = ask_payload(attempts=4, error="the loop ran out of time")
        del stopped["answer"]
        unanswerable = ask_payload(
            route={"kind": "unanswerable", "confidence": 0.8, "by": "rewriter"},
            rationale="The graph holds no salaries.",
            answer={"text": "The graph holds no salaries."},
            steps=[],
        )
        del unanswerable["query"]
        del unanswerable["result"]
        with LbbClient(
            "http://h",
            transport=capturing_transport([], [{"json": stopped}, {"json": unanswerable}]),
        ) as client:
            broken = client.query.ask("Which services exist?")
            none = client.query.ask("What does Ada earn?")
        self.assertIsNone(broken.answer)
        self.assertEqual(broken.error, "the loop ran out of time")
        self.assertEqual(broken.rows, [{"s": "x"}])
        self.assertEqual(broken.response["attempts"], 4)
        self.assertEqual(none.route["kind"], "unanswerable")
        self.assertEqual(none.answer, "The graph holds no salaries.")
        self.assertEqual(none.citations, [])
        self.assertIsNone(none.query)
        self.assertEqual(none.rows, [])
        self.assertEqual(none.vars, [])
        self.assertIsNone(none.trace_id)

    def test_ask_returns_the_links_and_anchors(self) -> None:
        link = {
            "text": "Quelmann",
            "iri": "https://x.test/e/quellmann",
            "label": "Quellmann Fenstertechnik GmbH",
            "class": "https://x.test/class/firm",
            "score": 0.82,
            "by": "fuzzy",
        }
        anchor = {
            "iri": "https://x.test/e/nope",
            "found": False,
            "note": "not in the graph at the latest commit",
        }
        payload = ask_payload(linked=[link], anchors=[anchor])
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", transport=capturing_transport(seen, [{"json": payload}, {"json": payload}])
        ) as client:
            answer = client.query.ask(
                "Show me everything about Quelmann.", anchor=["https://x.test/e/nope"]
            )
            client.query.ask("Which services exist?", anchor=[])
        self.assertEqual(
            json.loads(seen[0].content),
            {"question": "Show me everything about Quelmann.", "anchor": ["https://x.test/e/nope"]},
        )
        self.assertEqual(json.loads(seen[1].content), {"question": "Which services exist?"})
        self.assertEqual(answer.linked, [link])
        self.assertEqual(answer.anchors, [anchor])
        bare = QueryAskResult.from_response(route_payload())
        self.assertEqual(bare.linked, [])
        self.assertEqual(bare.anchors, [])
        self.assertIsNone(bare.history)

    def test_a_comparison_returns_the_history_without_rows(self) -> None:
        history = {
            "as_of_date": "2026-06-05",
            "compare": True,
            "as_of_commit_seq": 1,
            "resolved_by": "timeline",
            "label": "Tender",
            "key": ["t"],
            "added": [{"t": {"type": "uri", "value": "https://x.test/e/c"}}],
            "removed": [],
            "changed": [],
            "totals": {"added": 1, "removed": 0, "changed": 0, "unchanged": 2},
        }
        payload = ask_payload(
            query={
                "sparql": "SELECT ?t WHERE { ?t a <https://x.test/class/task> }",
                "entailment": "none",
                "as_of_commit_seq": 3,
            },
            history=history,
            attempts=1,
        )
        del payload["result"]
        seen: list[httpx.Request] = []
        timeline = [{"date": "2026-05-20", "as_of_commit_seq": 1, "label": "Tender"}]
        with LbbClient(
            "http://h", transport=capturing_transport(seen, {"json": payload})
        ) as client:
            answer = client.query.ask("What changed since 5 June?", timeline=timeline)
        self.assertEqual(
            json.loads(seen[0].content),
            {"question": "What changed since 5 June?", "timeline": timeline},
        )
        self.assertEqual(answer.history, history)
        self.assertEqual(answer.query and answer.query["as_of_commit_seq"], 3)
        self.assertEqual(answer.rows, [])
        self.assertIsNone(answer.trace_id)
        model_module.QueryRewriteResponse.model_validate(payload)

    def test_ask_returns_the_answer_of_an_ask_query(self) -> None:
        payload = ask_payload(
            result={
                "results": json.dumps({"head": {}, "boolean": True}),
                "row_page": {
                    "returned": 0,
                    "total": 0,
                    "offset": 0,
                    "limit": 100,
                    "has_more": False,
                },
            }
        )
        with LbbClient(
            "http://h", transport=capturing_transport([], {"json": payload})
        ) as client:
            answer = client.query.ask("Is there any fact?")
        self.assertTrue(answer.boolean)
        self.assertEqual(answer.rows, [])

    def test_the_test_payloads_match_the_generated_response_model(self) -> None:
        model_module.QueryRewriteResponse.model_validate(ask_payload())
        model_module.QueryRewriteResponse.model_validate(route_payload())
        self.assertFalse(hasattr(model_module, "QueryRewriteStep"))
        self.assertNotIn("run", model_module.QueryRewriteRequest.model_fields)
        self.assertNotIn("previous", model_module.QueryRewriteRequest.model_fields)


class AsyncQueryAskTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_ask_and_route_mode(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(
                seen, [{"json": ask_payload()}, {"json": route_payload()}]
            ),
        ) as client:
            answer = await client.query.ask(
                "Which services exist?", context="team notes", consistency="strong"
            )
            routed = await client.query.ask("Which services exist?", mode="route")
        self.assertEqual(seen[0].url.path, "/v1/query/ask")
        self.assertEqual(seen[0].url.params["consistency"], "strong")
        self.assertEqual(
            json.loads(seen[0].content),
            {"question": "Which services exist?", "context": "team notes"},
        )
        self.assertEqual(
            json.loads(seen[1].content), {"question": "Which services exist?", "mode": "route"}
        )
        self.assertIsInstance(answer, QueryAskResult)
        self.assertEqual(answer.answer, "One service.")
        self.assertEqual(answer.rows, [{"s": "x"}])
        self.assertEqual(answer.trace_id, "tr_1")
        self.assertIsNone(routed.answer)
        self.assertIsNone(routed.query)
        self.assertFalse(hasattr(client.query, "rewrite"))

    async def test_async_ask_is_not_retried(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {"status": 503, "json": {"error": {"code": "rewrite_model_unavailable"}}},
                    {"json": ask_payload()},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError):
                await client.query.ask("Which services exist?")
        self.assertEqual(len(seen), 1)


class AsyncClientTests(unittest.IsolatedAsyncioTestCase):

    async def test_async_wait_for_published_follows_server_managed_stages(
        self,
    ) -> None:
        responses = iter(
            [
                httpx.Response(
                    200,
                    json=publication_status_payload("building", stage="build"),
                ),
                httpx.Response(
                    200,
                    json=publication_status_payload("current", published_seq=7),
                ),
            ]
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return next(responses)

        async with AsyncLbbClient(
            "http://h", transport=httpx.MockTransport(handler)
        ) as client:
            status = await client.wait_for_published(7, poll_interval=0)
        self.assertEqual(status.state, model_module.PublicationState.current)
        self.assertEqual(status.published_seq, 7)

    async def test_async_wait_for_published_returns_during_burst(self) -> None:
        responses = iter(
            [
                httpx.Response(
                    200,
                    json=publication_status_payload(
                        "building",
                        head_seq=12,
                        target_seq=12,
                        published_seq=5,
                        stage="building",
                    ),
                ),
                httpx.Response(
                    200,
                    json=publication_status_payload(
                        "building",
                        head_seq=16,
                        target_seq=16,
                        published_seq=8,
                        stage="building",
                    ),
                ),
            ]
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return next(responses)

        async with AsyncLbbClient(
            "http://h", transport=httpx.MockTransport(handler)
        ) as client:
            status = await client.wait_for_published(7, poll_interval=0)
        self.assertEqual(status.state, model_module.PublicationState.building)
        self.assertEqual(status.published_seq, 8)

    async def test_async_model_activity_reads_the_month(self) -> None:
        payload = {
            "month": "2026-10",
            "months": [],
            "managed": [],
            "totals": [],
            "by_day": [],
            "by_graph": [],
        }
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = await client.model_activity("2026-10")
            typed = await client.model_activity_model()
        self.assertEqual(raw["month"], "2026-10")
        self.assertIsInstance(typed, model_module.ModelActivityResponse)
        self.assertEqual(typed.month, "2026-10")
        self.assertEqual(seen[0].url.path, "/v1/models/activity")
        self.assertEqual(seen[0].url.params.get("month"), "2026-10")
        self.assertNotIn("month", seen[1].url.params)

    async def test_async_model_budget_reads_the_month(self) -> None:
        payload = _model_budget_payload()
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = await client.model_budget("2026-11")
            typed = await client.model_budget_model()
        self.assertEqual(raw["spent_micro_usd"], 76_500_000)
        self.assertIsInstance(typed, model_module.ModelBudgetResponse)
        self.assertEqual(seen[0].url.path, "/v1/models/budget")
        self.assertEqual(seen[0].url.params.get("month"), "2026-11")
        self.assertNotIn("month", seen[1].url.params)

    async def test_async_daily_activity_reads_the_month(self) -> None:
        counts = {
            "queries": 1,
            "query_errors": 0,
            "facts_added": 2,
            "facts_removed": 0,
            "last_at_ms": 1_790_000_000_000,
        }
        payload = {
            "month": "2026-11",
            "months": ["2026-11"],
            "scope": "graph",
            "recording": True,
            "graph": "crm",
            "other_graphs": False,
            "totals": counts,
            "by_day": [{**counts, "day": "2026-11-10"}],
            "by_graph": [{**counts, "graph": "crm"}],
            "by_day_graph": [{**counts, "day": "2026-11-10", "graph": "crm"}],
        }
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = await client.daily_activity("2026-11", only_graph="crm")
            typed = await client.daily_activity_model()
        self.assertEqual(raw["totals"]["facts_added"], 2)
        self.assertIsInstance(typed, model_module.DailyActivityResponse)
        self.assertTrue(typed.recording)
        self.assertEqual(seen[0].url.path, "/v1/activity/daily")
        self.assertEqual(seen[0].url.params.get("only_graph"), "crm")
        self.assertNotIn("only_graph", seen[1].url.params)

    async def test_async_entities_retrieve_refuses_legacy_or_incomplete_success(
        self,
    ) -> None:
        for payload in [
            entity_detail_payload(),
            {**record_read_payload(), "complete": False},
        ]:
            seen: list[httpx.Request] = []
            async with AsyncLbbClient(
                "http://h",
                transport=capturing_transport(
                    seen, [{"json": payload}, {"json": payload}]
                ),
            ) as client:
                for method in (
                    client.entities.retrieve,
                    client.entities.retrieve_model,
                ):
                    with self.assertRaises(LbbCapabilityError):
                        await method(id="native-id")
            self.assertEqual(len(seen), 2)

    async def test_async_entities_retrieve_preserves_exact_terms(self) -> None:
        seen: list[httpx.Request] = []
        payload = record_read_payload()
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(seen, [{"json": payload}, {"json": payload}]),
        ) as client:
            raw = await client.entities.retrieve(iri=payload["id"])
            typed = await client.entities.retrieve_model(
                iri=payload["id"], as_of_commit_seq=7
            )
        self.assertEqual(raw, payload)
        self.assertIsInstance(typed, model_module.RecordReadResponse)
        self.assertEqual(
            typed.model_dump(by_alias=True, exclude_none=True)["properties"][0][
                "object"
            ]["@value"],
            "9007199254740993",
        )
        self.assertEqual(seen[0].url.params["version"], "records/1")
        self.assertEqual(seen[1].url.params["as_of_commit_seq"], "7")

    async def test_async_sparql_search_update_and_entity_detail(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(
                seen,
                [
                    {"json": search_sparql_envelope()},
                    {"status": 204, "text": ""},
                    {"json": entity_detail_payload()},
                ],
            ),
        ) as client:
            found = await client.query.sparql("SELECT ?s WHERE { ?s ?p ?o }", request="q")
            updated = await client.query.update("INSERT DATA { <a:b> <a:c> <a:d> }")
            record = await client.entities.detail_model(id="e1")
        self.assertEqual(found.trace_id, "tr_1")
        assert found.search is not None
        self.assertEqual(found.search["plan"], "filter_first")
        self.assertEqual(json.loads(seen[0].content)["request"], "q")
        self.assertIsNone(updated)
        self.assertEqual(seen[1].url.path, "/update")
        self.assertTrue(seen[1].headers["idempotency-key"].startswith("sparql-update:"))
        self.assertIsInstance(record, model_module.EntityDetailResponse)
        self.assertEqual(seen[2].url.params["id"], "e1")

    async def test_async_workflow_instance_deletion_is_typed(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(seen, {"json": {"deleted": False}}),
        ) as client:
            deleted = await client.workflow_delete_instance("hubspot-1")
        self.assertIsInstance(deleted, WorkflowInstanceDeleteResponse)
        self.assertFalse(deleted.deleted)
        self.assertEqual(seen[0].url.path, "/v1/workflows/instances/delete")
        self.assertEqual(json.loads(seen[0].content), {"workflow_id": "hubspot-1"})

    async def test_async_graph_wait_for_published_keeps_the_graph_scope(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(
                seen,
                {"json": publication_status_payload("current", published_seq=7)},
            ),
        ) as client:
            status = await client.graph("perritos").wait_for_published(
                7, poll_interval=0
            )
        self.assertEqual(status.published_seq, 7)
        self.assertEqual(dict(seen[0].url.params), {"graph": "perritos"})

    async def test_async_import_rdf_many_defers_intermediate_publications(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        next_seq = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal next_seq
            next_seq += 1
            seen.append(request)
            return httpx.Response(
                200,
                json={"imported_triplets": 1, "committed_commit_seq": next_seq},
            )

        async with AsyncLbbClient(
            "http://h", transport=httpx.MockTransport(handler)
        ) as client:
            result = await client.graph("research").facts.import_rdf_many(
                ["<a> <p> <b> .", "<b> <p> <c> ."],
                idempotency_key="perritos",
            )
        self.assertEqual(result["final_sequence"], 2)
        self.assertEqual(
            [dict(item.url.params).get("build") for item in seen],
            ["false", None],
        )

    async def test_async_durable_import_streams_async_iterable(self) -> None:
        seen: list[httpx.Request] = []
        produced = 0

        async def lines() -> Any:
            nonlocal produced
            produced += 1
            yield {"type": "Service", "name": "api", "properties": {}}
            produced += 1
            yield b'{"type":"Service","name":"db","properties":{}}'

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/version":
                return httpx.Response(
                    200, json={"capabilities": ["durable_import_jobs_v1"]}
                )
            await request.aread()
            return httpx.Response(
                202,
                json={
                    "job_id": "import:async",
                    "state": "queued",
                    "idempotent_replay": False,
                    "upload_bytes": len(request.content),
                },
            )

        async with AsyncLbbClient(
            "http://h", transport=httpx.MockTransport(handler)
        ) as client:
            accepted = await client.submit_import_ndjson(
                lines(), idempotency_key="source:async"
            )

        self.assertEqual(accepted.job_id, "import:async")
        self.assertEqual(produced, 2)
        self.assertEqual(seen[1].url.path, "/v1/graph/commit")
        self.assertEqual(seen[2].url.path, "/v1/graph/import-jobs")
        self.assertEqual(len(seen[2].content.splitlines()), 2)

    async def test_async_durable_import_rejects_empty_source_before_post(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            transport=capturing_transport(
                seen, {"json": {"capabilities": ["durable_import_jobs_v1"]}}
            ),
        ) as client:
            with self.assertRaisesRegex(ValueError, "requires at least one NDJSON"):
                await client.submit_import_ndjson(
                    [], idempotency_key="source:async-empty"
                )
        self.assertEqual(
            [request.url.path for request in seen], ["/version", "/v1/graph/commit"]
        )

    async def test_async_create_graph_returns_typed_response(self) -> None:
        payload = {"commit_seq": 0, "graph": GRAPH, "ontology_version": 1}
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport([], {"json": payload})
        ) as client:
            result = await client.create_graph()
        self.assertIsInstance(result, CreateGraphResponse)

    async def test_async_fork_graph_returns_typed_response(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "ok": True,
            "queued": True,
            "src_graph_id": "research",
            "dst_graph_id": "research-copy",
            "job_id": "graph_fork:abc",
            "poll": "GET /v1/graph/metadata?graph=research-copy",
        }
        async with AsyncLbbClient(
            "http://h",
            graph="research",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            result = await client.fork_graph("research", "research-copy")
        self.assertIsInstance(result, GraphForkResponse)
        self.assertEqual(result.dst_graph_id, "research-copy")
        self.assertEqual(dict(seen[0].url.params)["confirm"], "research-copy")

    async def test_async_reload_posts_ndjson_and_is_typed(self) -> None:
        seen: list[httpx.Request] = []
        payload = {
            "dry_run": False,
            "lines_read": 1,
            "entities_added": 0,
            "entities_changed": 1,
            "entities_removed": 0,
            "edges_added": 0,
            "edges_changed": 0,
            "edges_removed": 0,
            "error_count": 0,
            "idempotency_key": "reload:async",
            "new_commit_seq": 3,
            "new_snapshot_token": "snap-new",
            "prior_commit_seq": 2,
            "prior_snapshot_token": "snap-old",
        }
        async with AsyncLbbClient(
            "http://h",
            graph="main",
            transport=capturing_transport(seen, {"json": payload}),
        ) as client:
            result = await client.reload(
                '{"type":"Author","name":"Ada","properties":{}}',
                confirm="main",
            )
        self.assertIsInstance(result, GraphReloadResponse)
        self.assertEqual(result.prior_commit_seq, 2)
        request = seen[0]
        self.assertEqual(str(request.url).split("?")[0], "http://h/v1/graph/reload")
        self.assertEqual(dict(request.url.params)["confirm"], "main")
        self.assertEqual(request.headers["content-type"], "application/x-ndjson")

    async def test_async_retries_retryable_failures(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            max_retries=1,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {"status": 503, "json": {"error": {"message": "retry"}}},
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            await client.status()
        self.assertEqual(len(seen), 2)

    async def test_async_retryable_false_body_short_circuits(self) -> None:
        # Async parity: a `retryable: false` body is terminal, not retried.
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            max_retries=5,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 429,
                        "json": {"error": {"code": "quota", "retryable": False}},
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError):
                await client.raw_request("GET", "/v1/status")
        self.assertEqual(len(seen), 1)

    async def test_async_naked_lb_5xx_is_retried(self) -> None:
        # Async parity: a bare LB 504 (HTML body, no envelope) is retried.
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            max_retries=3,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {"status": 504, "text": "<html>504 Gateway Timeout</html>"},
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            result = await client.raw_request("GET", "/v1/status")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(seen), 2)

    async def test_async_deadline_budget_binds(self) -> None:
        # Async parity: a 0 budget stops before the count cap under a 5s hint.
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            max_retries=5,
            retry_delay=0,
            retry_budget_ms=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 429,
                        "headers": {"retry-after": "5"},
                        "json": {"error": {"code": "ingest_busy"}},
                    },
                    {"json": {"ok": True}},
                ],
            ),
        ) as client:
            with self.assertRaises(LbbError):
                await client.raw_request("GET", "/v1/status")
        self.assertEqual(len(seen), 1)

    async def test_async_commit_in_progress_is_waited_for(self) -> None:
        # Async parity: the same key and body again, no retry spent.
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="g",
            max_retries=0,
            retry_budget_ms=0,
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    COMMIT_IN_PROGRESS,
                    COMMIT_IN_PROGRESS,
                    {"json": {"replayed": True, "commit_seq": 7}},
                ],
            ),
        ) as client:
            result = await client.raw_request(
                "POST",
                "/v1/graph/commit",
                body={"triplets": []},
                idempotency_key="commit-6",
            )
        self.assertEqual(result.data["replayed"], True)
        self.assertEqual(len(seen), 3)
        self.assertEqual({r.headers["idempotency-key"] for r in seen}, {"commit-6"})
        self.assertEqual(len({r.content for r in seen}), 1)

    async def test_async_commit_in_progress_past_commit_wait_raises(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="g",
            max_retries=6,
            retry_delay=0,
            commit_wait_ms=500,
            transport=capturing_transport(
                seen,
                [{**COMMIT_IN_PROGRESS, "headers": {"retry-after": "1"}}],
            ),
        ) as client:
            with self.assertRaises(LbbError) as ctx:
                await client.raw_request(
                    "POST",
                    "/v1/graph/commit",
                    body={"triplets": []},
                    idempotency_key="commit-7",
                )
        self.assertEqual(ctx.exception.code, "commit_in_progress")
        self.assertIs(ctx.exception.retryable, True)
        self.assertEqual(len(seen), 1)

    async def test_async_roundtrip_and_scope(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            api_key="k",
            graph="g",
            transport=capturing_transport(seen, {"json": {"solutions": []}}),
        ) as client:
            result = await client.sparql_select({"patterns": [], "select": []})
        self.assertEqual(result, {"solutions": []})
        self.assertEqual(str(seen[0].url).split("?")[0], "http://h/v1/query/sparql")
        self.assertEqual(seen[0].headers["authorization"], "Bearer k")

    async def test_async_sparql_parses_rows(self) -> None:
        seen: list[httpx.Request] = []
        envelope = {
            "results": json.dumps(
                {
                    "head": {"vars": ["s"]},
                    "results": {"bindings": [{"s": {"type": "uri", "value": "x"}}]},
                }
            ),
            "row_page": {
                "returned": 1,
                "total": 1,
                "offset": 0,
                "limit": 50,
                "has_more": False,
            },
        }
        async with AsyncLbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(seen, {"json": envelope}),
        ) as client:
            results = await client.sparql("SELECT ?s WHERE { ?s ?p ?o }")
        self.assertEqual(
            str(seen[0].url).split("?")[0], "http://h/v1/query/sparql-text"
        )
        self.assertEqual(results.rows(), [{"s": "x"}])

    async def test_async_sparql_cursor_preserves_continuation(self) -> None:
        seen: list[httpx.Request] = []
        envelope = {
            "results": json.dumps({"head": {"vars": []}, "results": {"bindings": []}}),
            "next_cursor": "next",
            "snapshot": SNAPSHOT,
        }
        async with AsyncLbbClient(
            "http://h", transport=capturing_transport(seen, {"json": envelope})
        ) as client:
            first = await client.query.sparql("ordered query LIMIT 25", cursor="")
            await client.sparql("ordered query LIMIT 25", cursor=first.next_cursor)
        self.assertEqual(first.snapshot, SNAPSHOT)
        self.assertEqual(json.loads(seen[0].content)["cursor"], "")
        self.assertEqual(json.loads(seen[1].content)["cursor"], "next")

    async def test_async_sparql_retries_a_429_only_and_pins_a_commit(self) -> None:
        # Async parity: a 429 is retried, a 5xx is not, and `as_of_commit_seq`
        # travels in the body.
        pinned = {"commit_seq": 9, "compacted_seq": 9, "as_of_commit_seq": 4}
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            retry_delay=0,
            transport=capturing_transport(
                seen,
                [
                    {
                        "status": 429,
                        "headers": {"retry-after": "0"},
                        "json": {"error": {"code": "read_your_writes_pending"}},
                    },
                    {"json": sparql_text_envelope(snapshot=pinned)},
                    {"status": 503, "json": {"error": {"code": "storage_degraded"}}},
                    {"json": sparql_text_envelope()},
                ],
            ),
        ) as client:
            results = await client.query.sparql(
                "SELECT ?s WHERE { ?s ?p ?o }", as_of_commit_seq=4
            )
            with self.assertRaises(LbbError):
                await client.sparql("SELECT ?s WHERE { ?s ?p ?o }")
        self.assertEqual(results.snapshot, pinned)
        self.assertEqual(len(seen), 3)
        self.assertEqual(json.loads(seen[1].content)["as_of_commit_seq"], 4)

    async def test_async_summary_model_helper(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(seen, {"json": summary_payload()}),
        ) as client:
            summary = await client.summary_model()

        self.assertIsInstance(summary, GraphSummaryResponse)
        self.assertEqual(summary.current_edge_count, 3)

    def test_typed_suggestion_helper_validates_before_transport_and_sets_idempotency(
        self,
    ) -> None:
        seen: list[httpx.Request] = []
        ack = {
            "accepted": 1,
            "receipt_id": "signal-receipt:r1",
            "event_id": "signal-event:r1:0",
            "replayed": False,
            "accepted_count": 1,
            "trainable_count": 1,
            "excluded_count": 0,
            "exclusions": {},
        }
        with LbbClient(
            "http://h",
            graph="g",
            transport=capturing_transport(seen, [{"json": ack}]),
        ) as client:
            with self.assertRaises(ValidationError):
                client.suggestion_adopted({"text": "missing typed identity"})
            self.assertEqual(seen, [], "malformed payload never reaches transport")
            response = client.suggestion_adopted(
                {
                    "v": 1,
                    "suggestion_id": "s-1",
                    "candidate_id": "c-1",
                    "prefix": "sto",
                    "text": "STORES",
                    "rank": 0,
                },
                idempotency_key="suggestion-retry-1",
            )
        self.assertEqual(response["trainable_count"], 1)
        self.assertEqual(seen[0].headers["idempotency-key"], "suggestion-retry-1")


if __name__ == "__main__":
    unittest.main()
