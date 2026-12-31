"""Dataset versions, rights, the upload URL and the import of a dataset of kind ``examples``
(``client.evals.versions``, ``client.evals.rights``, ``client.files.upload_url`` and
``client.evals.examples.import_examples``): each method's route, query, body and idempotency
key, the whole policy, test-only and excluded lists of a preview, the refusals and the answer
types (sync and async).

The root of a dataset version is the library's own output, copied byte for byte from
``database/crates/lbb-examples/tests/fixtures/golden/release_drawing_root.json``
(``fixtures/dataset_version_root.json``).
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

import httpx

import lbb
from lbb import AsyncLbbClient, LbbClient, LbbError

IMPORT_PREVIEWS = {"preview_ordinary_import", "preview_synthetic_routes"}
DS = "ds_1765263000000a1b2c3d4e5f6"
REL = "rel_c9010ce7392c57e41328f47e"
SHA = "0" * 64
ROOT: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "dataset_version_root.json").read_text()
)


def version(state: str, **extra: Any) -> dict[str, Any]:
    """The answer of the server: ``Option`` fields that are ``None`` are ``null``, not left out."""
    return {
        "object": "release",
        "id": "" if state == "dry_run" else REL,
        "dataset": DS,
        "name": "v1",
        "state": state,
        "job": None if state == "dry_run" else "job_example_release",
        "error": None,
        "refusal": None,
        "as_of_commit_seq": 1,
        "root": None,
        **extra,
    }


def draft(state: str, **extra: Any) -> dict[str, Any]:
    return {
        "object": "rights_draft",
        "id": "pol_0123456789abcdef01234567",
        "dataset": DS,
        "state": state,
        "nodes": [],
        "effect": "prohibit",
        "action": "train",
        "constraints": [],
        "evidence": None,
        "by": "key:k1",
        "commit_seq": 7,
        **extra,
    }


REASON: dict[str, Any] = {
    "node": "file:b79d3a7f45fb844773dc15d8dfc28ddb32085fe1b294550263b731f60cce4226",
    "policy": "pol_no09",
    "rule": 0,
    "why": "train is prohibited here",
}

CHECK: dict[str, Any] = {
    "object": "rights_check",
    "dataset": DS,
    "target": "dataset",
    "name": None,
    "action": "train",
    "context": {"processor": None, "region": None, "purpose": None, "date": None},
    "result": "partial",
    "reasons": [],
    "unknown_roots": 0,
    "policies": ["pol_no09"],
    "examples": 6,
    "excluded": 1,
    "left_out": [{"key": "plan-09-c0", "reasons": [REASON]}],
}

UPLOAD_URL = "http://h/v1/files/upload?token=lbb_upl_deadbeef00"
UPLOAD: dict[str, Any] = {
    "object": "file_upload_url",
    "url": UPLOAD_URL,
    "method": "PUT",
    "expires_at": "2026-12-12T12:15:00Z",
    "expires_in": 900,
    "name": "plan.png",
    "bytes": 12,
    "sha256": SHA,
    "media": "image/png",
    "batch": False,
}


def imported(dry_run: bool) -> dict[str, Any]:
    return {
        "object": "example_import",
        "id": "imp_0123456789abcdef01234567",
        "dataset": DS,
        "dry_run": dry_run,
        "state": "dry_run" if dry_run else "done",
        "source": {"kind": "files", "files": [SHA], "file": None, "dataset": None},
        "mapping": {
            "key": {"from": "file_name", "strip_ext": True},
            "slots": {"page": "file"},
            "labels": {},
            "drop_unmapped": False,
            "group": None,
            "independence": None,
            "as": "gold",
        },
        "counts": {
            "total": 1,
            "read": 1,
            "created": 1,
            "updated": 0,
            "unchanged": 0,
            "dropped_annotations": 0,
            "files_stored": 0,
            "skipped": 0,
        },
        "unmapped_labels": [],
        "sample": [
            {
                "key": "plan-01",
                "status": "todo",
                "slots": [{"name": "page", "file": SHA}],
                "annotations": [],
            }
        ],
        "rights": {"origin": "upload", "trainable_by_default": True},
    }


def capturing(seen: list[httpx.Request], answers: list[dict[str, Any]]) -> httpx.MockTransport:
    queue = list(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=queue.pop(0) if queue else {})

    return httpx.MockTransport(handler)


def refusing(status: int, code: str, **extra: Any) -> httpx.MockTransport:
    body = {"error": {"type": "x", "code": code, "message": "refused", **extra}}
    return httpx.MockTransport(lambda request: httpx.Response(status, json=body))


def body_of(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content) if request.content else {}


class DatasetVersionTests(unittest.TestCase):
    def test_a_version_is_created_with_the_wire_names_and_an_idempotency_key(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="plans", transport=capturing(seen, [version("queued")])
        ) as client:
            made = client.evals.versions.create(
                DS,
                "v1",
                split_rule={
                    "rule": "hash",
                    "by": "independence",
                    "seed": "s1",
                    "train": 0.6,
                    "val": 0.2,
                    "test": 0.2,
                },
                actions=[lbb.EvalRightsAction.train, "evaluate"],
                context={"processor": "gpu-eu-secure", "region": "EU"},
            )
        self.assertEqual(made.state, lbb.EvalDatasetVersionState.queued)
        self.assertEqual(made.id, REL)
        request = seen[0]
        self.assertEqual((request.method, request.url.path), ("POST", "/v1/evals/releases"))
        self.assertEqual(
            body_of(request),
            {
                "dataset": DS,
                "name": "v1",
                "split_rule": {
                    "rule": "hash",
                    "by": "independence",
                    "seed": "s1",
                    "train": 0.6,
                    "val": 0.2,
                    "test": 0.2,
                },
                "actions": ["train", "evaluate"],
                "context": {"processor": "gpu-eu-secure", "region": "EU"},
            },
        )
        self.assertRegex(request.headers["idempotency-key"], r"^eval-versions\.create:")

    def test_a_callers_idempotency_key_is_the_one_sent(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="plans", transport=capturing(seen, [version("queued")])
        ) as client:
            client.evals.versions.create(DS, "v1", idempotency_key="my-key-1")
        self.assertEqual(seen[0].headers["idempotency-key"], "my-key-1")

    def test_a_preview_keeps_the_whole_policy_the_test_only_and_the_excluded_lists(self) -> None:
        excluded = {
            "key": "plan-11-p0",
            "reason": "rights",
            "action": "evaluate",
            "detail": [
                {
                    "node": "file:" + "a" * 64,
                    "policy": "pol_no11",
                    "rule": 0,
                    "why": "evaluate is prohibited here",
                }
            ],
        }
        root = {**ROOT, "excluded": [excluded], "graph": None, "incarnation": None}
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="plans",
            transport=capturing(seen, [version("dry_run", root=root)]),
        ) as client:
            preview = client.evals.versions.create(DS, "v1", dry_run=True)
        self.assertIs(body_of(seen[0])["dry_run"], True)
        self.assertEqual(preview.state, lbb.EvalDatasetVersionState.dry_run)
        self.assertEqual(preview.id, "")
        assert preview.root is not None
        self.assertEqual(
            [(p.action, p.result) for p in preview.root.policy],
            [
                (lbb.EvalRightsAction.train, lbb.EvalRightsResult.partial),
                (lbb.EvalRightsAction.evaluate, lbb.EvalRightsResult.permit),
            ],
        )
        self.assertEqual(preview.root.policy[0].policies, ["pol_grant07", "pol_no09"])
        only = preview.root.test_only[0]
        self.assertEqual(only.key, "plan-09-c0")
        self.assertEqual(only.detail[0].why, "train is prohibited here")
        self.assertEqual(only.detail[0].rule, 0)
        self.assertEqual(preview.root.excluded[0].key, "plan-11-p0")
        self.assertEqual(preview.root.excluded[0].detail[0].policy, "pol_no11")
        self.assertEqual(preview.root.counts.test_only, 1)
        self.assertEqual(preview.root.leak.near_duplicate_checks.image, "checked")

    def test_a_refused_preview_is_an_answer_with_a_refusal(self) -> None:
        refusal = {
            "code": "release_split_conflict",
            "message": "one group is in two splits",
            "conflicts": [{"kind": "group", "key": "sheet-3", "splits": ["test", "train"]}],
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="plans",
            transport=capturing(seen, [version("dry_run", refusal=refusal)]),
        ) as client:
            preview = client.evals.versions.create(DS, "v1", dry_run=True)
        assert preview.refusal is not None
        self.assertEqual(preview.refusal.code, "release_split_conflict")
        self.assertEqual(preview.refusal.conflicts[0].splits, ["test", "train"])
        self.assertIsNone(preview.root)

    def test_list_and_get_name_the_version_as_the_wire_field_release(self) -> None:
        listing = {
            "object": "release_list",
            "dataset": DS,
            "data": [
                {
                    "id": REL,
                    "name": "v1",
                    "as_of_commit_seq": 1,
                    "profile_rev": 1,
                    "digest": ROOT["digest"],
                    "by_split": {"test": 1, "train": 5},
                    "previous": None,
                }
            ],
        }
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h",
            graph="plans",
            transport=capturing(seen, [listing, version("visible", root=ROOT)]),
        ) as client:
            rows = client.evals.versions.list(DS, limit=10)
            one = client.evals.versions.get(DS, REL)
        self.assertEqual(rows.data[0].id, REL)
        self.assertEqual(seen[0].url.path, "/v1/evals/releases")
        self.assertEqual(seen[0].url.params["dataset"], DS)
        self.assertEqual(seen[0].url.params["limit"], "10")
        self.assertEqual(seen[1].url.path, "/v1/evals/releases/get")
        self.assertEqual(seen[1].url.params["release"], REL)
        self.assertNotIn("version", seen[1].url.params)
        assert one.root is not None
        self.assertEqual(one.root.digest, ROOT["digest"])

    def test_wait_reads_until_visible_and_returns_a_failed_version(self) -> None:
        seen: list[httpx.Request] = []
        answers = [version("queued"), version("building"), version("visible", root=ROOT)]
        with LbbClient("http://h", graph="plans", transport=capturing(seen, answers)) as client:
            done = client.evals.versions.wait(DS, REL, poll_interval=0)
        self.assertEqual(done.state, lbb.EvalDatasetVersionState.visible)
        self.assertEqual(len(seen), 3)
        failed = version(
            "failed",
            error="the graph was created again",
            refusal={"code": "release_split_conflict", "message": "conflict", "conflicts": []},
        )
        with LbbClient("http://h", graph="plans", transport=capturing([], [failed])) as client:
            result = client.evals.versions.wait(DS, REL, poll_interval=0)
        self.assertEqual(result.state, lbb.EvalDatasetVersionState.failed)
        assert result.refusal is not None
        self.assertEqual(result.refusal.code, "release_split_conflict")

    def test_wait_raises_a_timeout_while_no_worker_claims_the_version(self) -> None:
        answers = [version("queued")] * 50
        with LbbClient("http://h", graph="plans", transport=capturing([], answers)) as client:
            with self.assertRaisesRegex(TimeoutError, "still queued"):
                client.evals.versions.wait(DS, REL, timeout=0.01, poll_interval=0.002)
            with self.assertRaises(ValueError):
                client.evals.versions.wait(DS, REL, timeout=-1)

    def test_pages_pass_the_cursor_and_rows_walks_every_page(self) -> None:
        def page(n: int, nxt: str | None) -> dict[str, Any]:
            return {
                "object": "release_page",
                "dataset": DS,
                "release": REL,
                "page": n,
                "pages": 2,
                "rows": [{"example": f"ex_{n}", "key": f"k{n}", "split": "train"}],
                "next_cursor": nxt,
            }

        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="plans", transport=capturing(seen, [page(0, "1"), page(1, None)])
        ) as client:
            keys = [row["key"] for row in client.evals.versions.rows(DS, REL)]
        self.assertEqual(keys, ["k0", "k1"])
        self.assertEqual(seen[0].url.path, "/v1/evals/releases/pages")
        self.assertEqual(seen[0].url.params["release"], REL)
        self.assertNotIn("cursor", seen[0].url.params)
        self.assertEqual(seen[1].url.params["cursor"], "1")


class RightsTests(unittest.TestCase):
    def test_a_prohibition_is_applied_at_once_and_a_permission_waits_as_a_draft(self) -> None:
        seen: list[httpx.Request] = []
        answers = [
            draft("applied", nodes=["dataset"]),
            draft("draft", effect="permit"),
            draft("draft", effect="permit"),
        ]
        with LbbClient("http://h", graph="plans", transport=capturing(seen, answers)) as client:
            narrowed = client.evals.rights.draft(DS, effect="prohibit", action="train")
            grant = client.evals.rights.draft(
                DS,
                effect="permit",
                action=lbb.EvalRightsAction.train,
                node="file:" + "b" * 64,
                idempotency_key="grant-1",
            )
            read = client.evals.rights.get_draft(DS, grant.id)
        self.assertEqual(narrowed.state, "applied")
        self.assertEqual(narrowed.nodes, ["dataset"])
        self.assertEqual(grant.state, "draft")
        self.assertEqual(grant.nodes, [])
        self.assertEqual(seen[1].headers["idempotency-key"], "grant-1")
        self.assertEqual(body_of(seen[1])["action"], "train")
        self.assertEqual(body_of(seen[1])["node"], "file:" + "b" * 64)
        self.assertEqual((seen[2].method, seen[2].url.path), ("GET", "/v1/evals/rights/draft"))
        self.assertEqual(seen[2].url.params["id"], grant.id)
        self.assertEqual(read.id, grant.id)

    def test_the_client_has_no_method_that_signs_a_grant(self) -> None:
        with LbbClient("http://h", graph="plans", transport=capturing([], [])) as client:
            for namespace in (client.evals.rights, client.evals.versions):
                names = [name for name in dir(namespace) if not name.startswith("__")]
                self.assertFalse(
                    [name for name in names if re.search(r"sign|grant|approve", name)], names
                )

    def test_a_check_names_its_target_and_sends_the_context(self) -> None:
        seen: list[httpx.Request] = []
        answers = [
            CHECK,
            {**CHECK, "target": "release", "name": REL},
            {**CHECK, "target": "example", "name": "plan-09-c0", "result": "deny"},
        ]
        with LbbClient("http://h", graph="plans", transport=capturing(seen, answers)) as client:
            whole = client.evals.rights.check(DS, rights_action="train")
            client.evals.rights.check(
                DS,
                version=REL,
                rights_action=lbb.EvalRightsAction.send_to_processor,
                processor="gpu-eu-secure",
                region="EU",
            )
            client.evals.rights.check(DS, item="plan-09-c0")
            with self.assertRaisesRegex(ValueError, "not both"):
                client.evals.rights.check(DS, item="a", version=REL)
        self.assertEqual(seen[0].url.params["target"], "dataset")
        self.assertEqual(seen[0].url.params["rights_action"], "train")
        self.assertEqual(whole.left_out[0].reasons[0].why, "train is prohibited here")
        self.assertEqual(seen[1].url.params["target"], "release")
        self.assertEqual(seen[1].url.params["release"], REL)
        self.assertEqual(seen[1].url.params["rights_action"], "send_to_processor")
        self.assertEqual(seen[1].url.params["processor"], "gpu-eu-secure")
        self.assertEqual(seen[1].url.params["region"], "EU")
        self.assertEqual(seen[2].url.params["target"], "example")
        self.assertEqual(seen[2].url.params["example"], "plan-09-c0")
        self.assertEqual(len(seen), 3)


class IntakeTests(unittest.TestCase):
    def test_an_upload_url_is_asked_for_with_the_size_sha256_and_media_type(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=capturing(seen, [UPLOAD])) as client:
            made = client.files.upload_url(name="plan.png", bytes=12, sha256=SHA, media="image/png")
        request = seen[0]
        self.assertEqual((request.method, request.url.path), ("POST", "/v1/files/upload-url"))
        self.assertEqual(request.url.params["graph"], "plans")
        self.assertEqual(
            body_of(request), {"name": "plan.png", "bytes": 12, "sha256": SHA, "media": "image/png"}
        )
        self.assertEqual(made.url, UPLOAD_URL)
        self.assertEqual(made.method, "PUT")
        self.assertEqual(made.expires_in, 900)

    def test_the_signed_url_is_not_in_the_repr_or_the_str_of_the_answer(self) -> None:
        made = lbb.FileUploadUrl.model_validate(UPLOAD)
        self.assertNotIn("lbb_upl_deadbeef00", repr(made))
        self.assertNotIn("lbb_upl_deadbeef00", str(made))
        self.assertEqual(made.url, UPLOAD_URL)

    def test_redact_upload_url_removes_the_token_and_nothing_else(self) -> None:
        self.assertEqual(
            lbb.redact_upload_url("https://x.example/v1/files/upload?token=lbb_upl_abc123"),
            "https://x.example/v1/files/upload?token=…",
        )
        self.assertEqual(
            lbb.redact_upload_url("https://x.example/u?a=1&token=lbb_upl_abc&b=2"),
            "https://x.example/u?a=1&token=…&b=2",
        )
        self.assertEqual(
            lbb.redact_upload_url("failed: PUT /v1/files/upload?token=lbb_upl_zzz and more"),
            "failed: PUT /v1/files/upload?token=… and more",
        )
        self.assertEqual(lbb.redact_upload_url("no token here"), "no token here")

    def test_an_import_is_previewed_and_then_written_each_with_its_key(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient(
            "http://h", graph="plans", transport=capturing(seen, [imported(True), imported(False)])
        ) as client:
            preview = client.evals.examples.import_examples(
                DS, {"kind": "files", "files": [SHA]}, dry_run=True
            )
            done = client.evals.examples.import_examples(
                DS, {"kind": "files", "files": [SHA]}, idempotency_key="import-1"
            )
        self.assertEqual(preview.state, "dry_run")
        self.assertEqual(preview.counts.created, 1)
        assert preview.rights is not None
        self.assertTrue(preview.rights.trainable_by_default)
        self.assertEqual(preview.sample[0]["key"], "plan-01")
        self.assertEqual(preview.mapping.as_, "gold")
        self.assertEqual(seen[0].url.path, "/v1/evals/examples/import")
        self.assertIs(body_of(seen[0])["dry_run"], True)
        self.assertRegex(seen[0].headers["idempotency-key"], r"^eval-examples\.import:")
        self.assertEqual(done.state, "done")
        self.assertEqual(seen[1].headers["idempotency-key"], "import-1")
        self.assertNotIn("dry_run", body_of(seen[1]))

    def test_an_import_of_a_large_source_takes_a_window_and_says_where_the_next_starts(
        self,
    ) -> None:
        answer = {
            **imported(False),
            "source": {"kind": "archive", "file": SHA, "offset": 0, "limit": 2},
            "counts": {
                "total": 5,
                "read": 2,
                "created": 1,
                "updated": 0,
                "unchanged": 0,
                "dropped_annotations": 0,
                "files_stored": 2,
                "skipped": 1,
            },
            "next_offset": 2,
            "problems": ["entry ../x.png leaves the archive"],
        }
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=capturing(seen, [answer])) as client:
            done = client.evals.examples.import_examples(
                DS, {"kind": "archive", "file": SHA, "offset": 0, "limit": 2}, via="mcp"
            )
        self.assertEqual(
            body_of(seen[0])["source"], {"kind": "archive", "file": SHA, "offset": 0, "limit": 2}
        )
        self.assertEqual(body_of(seen[0])["via"], "mcp")
        self.assertEqual(done.counts.total, 5)
        self.assertEqual(done.counts.skipped, 1)
        self.assertEqual(done.next_offset, 2)
        self.assertEqual(done.problems, ["entry ../x.png leaves the archive"])
        self.assertEqual(done.source.offset, 0)


def synthetic_routes(dry: bool = True) -> dict[str, Any]:
    return {
        "object": "example_import",
        "id": "imp_routes",
        "dataset": DS,
        "dry_run": dry,
        "state": "dry_run" if dry else "done",
        "source": {"kind": "synthetic_routes", "seed": 2**32 - 1, "per_route": 8},
        "mapping": {},
        "generation": {"recipe": "route/1", "model_calls": 0, "review_required": True},
        "counts": {"total": 48, "read": 48, "created": 48, "updated": 0, "unchanged": 0},
        "sample": [
            {
                "key": f"scene-{i}",
                "independence": f"scene-{i}",
                "status": "todo",
                "slots": [
                    {"name": "state", "text": "Fictional town"},
                    {"name": "instructions", "text": "Find the station"},
                ],
                "annotations": [],
            }
            for i in range(6)
        ],
        "rights": {"origin": "synthetic", "trainable_by_default": False},
    }


class ReviewImportTests(unittest.TestCase):
    def test_synthetic_confirmation_reuses_the_scoped_request_and_key(self) -> None:
        seen: list[httpx.Request] = []
        answers = [synthetic_routes(), synthetic_routes(False)]
        with LbbClient("http://h", graph="plans", transport=capturing(seen, answers)) as client:
            plan = client.evals.examples.preview_synthetic_routes(
                DS, seed=2**32 - 1, per_route=8, idempotency_key="routes"
            )
            body = {"dataset": DS, "source": synthetic_routes()["source"]}
            self.assertEqual([body_of(r) for r in seen], [{**body, "dry_run": True}])
            plan.preview.source.seed = 0
            self.assertEqual(plan.confirm().state, "done")
        self.assertEqual(body_of(seen[1]), {**body, "dry_run": False})
        for req in seen:
            self.assertEqual((req.method, req.url.path), ("POST", "/v1/evals/examples/import"))
            self.assertEqual(req.url.params["graph"], "plans")
            self.assertEqual(req.headers["idempotency-key"], "routes")

    def test_invalid_source_bounds_and_generic_write_cannot_send_a_request(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", graph="plans", transport=capturing(seen, [])) as client:
            ex = client.evals.examples
            for seed, count in [(-1, 1), (2**32, 1), (True, 1), (0, 0), (0, 9), (0, 1.5)]:
                with self.assertRaises(ValueError):
                    ex.preview_synthetic_routes(DS, seed=seed, per_route=count)
            for extra in [{"graph": "other"}, {"labels": {"pick": "gold"}}]:
                with self.assertRaises(TypeError):
                    ex.preview_synthetic_routes(DS, seed=7, per_route=1, **extra)
            self.assertEqual({n for n in dir(ex) if n.startswith("preview_")}, IMPORT_PREVIEWS)
            with self.assertRaisesRegex(ValueError, "unsupported ordinary import source"):
                ex.import_examples(DS, {"kind": "unknown"})
            with self.assertRaisesRegex(ValueError, "preview_synthetic_routes"):
                ex.import_examples(DS, {"kind": "synthetic_routes"})
        self.assertEqual(seen, [])

    def test_a_mismatched_source_echo_never_yields_a_confirmation(self) -> None:
        seen: list[httpx.Request] = []
        with LbbClient("http://h", transport=capturing(seen, [synthetic_routes()])) as client:
            with self.assertRaisesRegex(ValueError, "unexpected"):
                client.evals.examples.preview_synthetic_routes(DS, seed=1, per_route=8)
        self.assertEqual([body_of(r)["dry_run"] for r in seen], [True])

    def test_gates_are_returned_without_any_fallback(self) -> None:
        for status, code in [(400, "import_source_unsupported"), (409, "examples_not_enabled")]:
            with LbbClient("http://h", transport=refusing(status, code)) as client:
                with self.assertRaises(LbbError) as caught:
                    client.evals.examples.preview_synthetic_routes(DS, seed=0, per_route=1)
                self.assertEqual(caught.exception.code, code)


class RefusalTests(unittest.TestCase):
    def test_a_refused_grant_is_a_permission_error_with_its_code(self) -> None:
        with LbbClient(
            "http://h", graph="plans", transport=refusing(403, "rights_needs_admin"), max_retries=0
        ) as client:
            with self.assertRaises(LbbError) as caught:
                client.evals.rights.draft(DS, effect="permit", action="train")
        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(caught.exception.code, "rights_needs_admin")

    def test_a_server_with_the_examples_setting_off_answers_409(self) -> None:
        with LbbClient(
            "http://h",
            graph="plans",
            transport=refusing(409, "examples_not_enabled"),
            max_retries=0,
        ) as client:
            with self.assertRaises(LbbError) as caught:
                client.evals.versions.list(DS)
        self.assertEqual(caught.exception.code, "examples_not_enabled")

    def test_an_import_source_the_server_does_not_read_keeps_its_code(self) -> None:
        with LbbClient(
            "http://h",
            graph="plans",
            transport=refusing(400, "import_source_unsupported", param="source"),
            max_retries=0,
        ) as client:
            with self.assertRaises(LbbError) as caught:
                client.evals.examples.import_examples(DS, {"kind": "query"})
        self.assertEqual(caught.exception.code, "import_source_unsupported")
        self.assertEqual(caught.exception.param, "source")


class AsyncDatasetVersionTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_synthetic_preview_and_explicit_confirmation(self) -> None:
        seen: list[httpx.Request] = []
        replay = synthetic_routes(False)
        replay["counts"].update(created=0, unchanged=48)
        answers = [synthetic_routes(), synthetic_routes(False), replay]
        async with AsyncLbbClient(
            "http://h", graph="plans", transport=capturing(seen, answers)
        ) as client:
            plan = await client.evals.examples.preview_synthetic_routes(
                DS, seed=2**32 - 1, per_route=8, via="mcp"
            )
            body = {"dataset": DS, "source": synthetic_routes()["source"], "via": "mcp"}
            self.assertEqual([body_of(r) for r in seen], [{**body, "dry_run": True}])
            self.assertEqual(plan.preview.generation.model_calls, 0)
            self.assertTrue(plan.preview.generation.review_required)
            self.assertEqual(len(plan.preview.sample), 6)
            self.assertEqual(plan.preview.sample[0].status.value, "todo")
            self.assertEqual(plan.preview.sample[0].annotations, [])
            plan.preview.source.seed = 0
            self.assertEqual((await plan.confirm()).counts.created, 48)
            self.assertEqual((await plan.confirm()).counts.unchanged, 48)
            self.assertEqual([body_of(r) for r in seen[1:]], [{**body, "dry_run": False}] * 2)
            self.assertEqual(len({r.headers["idempotency-key"] for r in seen}), 1)

    async def test_async_import_accepts_only_supported_sources(self) -> None:
        seen: list[httpx.Request] = []
        async with AsyncLbbClient("http://h", transport=capturing(seen, [])) as client:
            ex = client.evals.examples
            self.assertEqual({n for n in dir(ex) if n.startswith("preview_")}, IMPORT_PREVIEWS)
            with self.assertRaisesRegex(ValueError, "unsupported ordinary import source"):
                await ex.import_examples(DS, {"kind": "unknown"})
        self.assertEqual(seen, [])

    async def test_the_async_client_awaits_each_method(self) -> None:
        seen: list[httpx.Request] = []
        answers: list[dict[str, Any]] = [
            version("dry_run", root=ROOT),
            version("queued"),
            version("building"),
            version("visible", root=ROOT),
            {
                "object": "release_list",
                "dataset": DS,
                "data": [],
            },
            {
                "object": "release_page",
                "dataset": DS,
                "release": REL,
                "page": 0,
                "pages": 1,
                "rows": [{"key": "k0"}],
                "next_cursor": None,
            },
            draft("applied", nodes=["dataset"]),
            draft("applied", nodes=["dataset"]),
            CHECK,
            UPLOAD,
            imported(True),
        ]
        async with AsyncLbbClient(
            "http://h", graph="plans", transport=capturing(seen, answers)
        ) as client:
            preview = await client.evals.versions.create(DS, "v1", dry_run=True)
            made = await client.evals.versions.create(DS, "v1")
            done = await client.evals.versions.wait(DS, made.id, poll_interval=0)
            listing = await client.evals.versions.list(DS)
            rows = [row async for row in client.evals.versions.rows(DS, REL)]
            narrowed = await client.evals.rights.draft(DS, effect="prohibit", action="train")
            read = await client.evals.rights.get_draft(DS, narrowed.id)
            checked = await client.evals.rights.check(DS, rights_action="train")
            url = await client.files.upload_url(
                name="plan.png", bytes=12, sha256=SHA, media="image/png"
            )
            imp = await client.evals.examples.import_examples(
                DS, {"kind": "files", "files": [SHA]}, dry_run=True
            )
        self.assertEqual(preview.state, lbb.EvalDatasetVersionState.dry_run)
        self.assertEqual(done.state, lbb.EvalDatasetVersionState.visible)
        self.assertEqual(listing.data, [])
        self.assertEqual(rows, [{"key": "k0"}])
        self.assertEqual(read.state, "applied")
        self.assertEqual(checked.result, lbb.EvalRightsResult.partial)
        self.assertEqual(url.url, UPLOAD_URL)
        self.assertEqual(imp.state, "dry_run")
        self.assertEqual(len(seen), 11)

    async def test_the_async_wait_raises_a_timeout(self) -> None:
        answers = [version("queued")] * 50
        async with AsyncLbbClient(
            "http://h", graph="plans", transport=capturing([], answers)
        ) as client:
            with self.assertRaisesRegex(TimeoutError, "still queued"):
                await client.evals.versions.wait(DS, REL, timeout=0.01, poll_interval=0.002)


_ROUTES = [
    ("POST", "/v1/evals/releases"),
    ("GET", "/v1/evals/releases"),
    ("GET", "/v1/evals/releases/get"),
    ("GET", "/v1/evals/releases/pages"),
    ("POST", "/v1/evals/rights/draft"),
    ("GET", "/v1/evals/rights/draft"),
    ("GET", "/v1/evals/rights/check"),
    ("POST", "/v1/evals/examples/import"),
    ("POST", "/v1/files/upload-url"),
]


def _contract() -> set[tuple[str, str]]:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "contracts" / "openapi.json"
        if candidate.is_file():
            spec = json.loads(candidate.read_text())
            return {
                (method.upper(), path)
                for path, methods in spec["paths"].items()
                for method in methods
            }
    raise FileNotFoundError("contracts/openapi.json not found in any ancestor")


class RouteDriftTests(unittest.TestCase):
    """Contract-drift guard for the routes of ``lbb/_versions.py``. The generated contract is
    owned by the server change that adds the routes. Until it has a route, the check for that
    route is skipped with the reason. From the moment it has one, the client must issue exactly
    that route. When the contract has all of them, add ``_versions.py`` to ``_CLIENT_MODULES`` of
    ``test_contract_routes.py`` and delete this class."""

    def test_the_client_issues_the_routes_of_the_server_and_no_route_that_signs(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "lbb" / "_versions.py").read_text()
        routes = set(re.findall(r'"(GET|POST|PUT|DELETE)",\s*"(/v1/[^"]+)"', source))
        self.assertEqual(routes, set(_ROUTES))
        self.assertFalse([route for _, route in routes if "sign" in route])

    def test_each_route_is_in_the_contract_or_waits_for_it(self) -> None:
        contract = _contract()
        for route in _ROUTES:
            with self.subTest(route=route):
                if route not in contract:
                    self.skipTest(
                        "contracts/openapi.json does not have this route yet "
                        "(the server change owns the generated contract)"
                    )


if __name__ == "__main__":
    unittest.main()
