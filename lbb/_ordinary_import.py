"""One reviewed window of an ordinary import. Never reconstruct a write from display data."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ._versions import EvalExamplesImported, EvalExamplesImportSource

if TYPE_CHECKING:
    from ._client_base import _BaseLbbClient

_CAPABILITY = "examples_import_guard_v1"
_Digest = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")]


class EvalOrdinaryImportGuard(BaseModel):
    """The server's confirmation guard. Revision order and absent (None) entries matter."""

    model_config = ConfigDict(extra="allow", strict=True)
    mode: Literal["confirm"]
    source_digest: _Digest
    expected_preview_digest: _Digest
    revisions: Annotated[list[str | None], Field(max_length=50)]


class EvalOrdinaryImportReviewed(EvalExamplesImported):
    guard: EvalOrdinaryImportGuard


@dataclass(frozen=True)
class EvalOrdinaryImportPreview:
    """Inspect preview before calling confirm. preview_next only reads, or returns None."""

    preview: EvalOrdinaryImportReviewed
    idempotency_key: str
    confirm: Callable[[], EvalExamplesImported]
    preview_next: Callable[[], EvalOrdinaryImportPreview | None]


@dataclass(frozen=True)
class AsyncEvalOrdinaryImportPreview:
    """Await confirm to write this window; await preview_next for another dry run or None."""

    preview: EvalOrdinaryImportReviewed
    idempotency_key: str
    confirm: Callable[[], Awaitable[EvalExamplesImported]]
    preview_next: Callable[[], Awaitable[AsyncEvalOrdinaryImportPreview | None]]


@dataclass(frozen=True)
class _Window:
    client: _BaseLbbClient
    body: dict[str, Any]
    key: str
    expected_digest: str | None

    def send(self, guard: dict[str, Any] | None = None) -> Any:
        dry = guard is None
        if guard is None:
            guard = {"mode": "preview"}
            if self.expected_digest is not None:
                guard["expected_source_digest"] = self.expected_digest
        return self.client._request(
            "POST",
            "/v1/evals/examples/import",
            idempotency_key=self.key,
            body={**self.body, "dry_run": dry, "guard": guard},
        )

    def check_echo(self, answer: EvalExamplesImported, *, dry: bool) -> None:
        if (
            answer.object != "example_import"
            or answer.dataset != self.body["dataset"]
            or answer.source != EvalExamplesImportSource.model_validate(self.body["source"])
            or answer.dry_run != dry
            or answer.state != ("dry_run" if dry else "done")
        ):
            raise ValueError("unexpected ordinary import response")

    def bind(self, raw: Any) -> tuple[EvalOrdinaryImportReviewed, dict[str, Any], _Window | None]:
        preview = EvalOrdinaryImportReviewed.model_validate(raw, strict=True)
        self.check_echo(preview, dry=True)
        digest = preview.guard.source_digest
        source = self.body["source"]
        limit = len(source["files"]) if source["kind"] == "files" else source["limit"]
        if (
            len(preview.guard.revisions) != preview.counts.read
            or preview.counts.read > limit
            or (self.expected_digest is not None and digest != self.expected_digest)
        ):
            raise ValueError("unexpected ordinary import confirmation guard")
        offset = preview.next_offset
        following = None
        if offset is not None:
            if source["kind"] == "files" or not source.get("offset", 0) < offset <= 0xFFFF_FFFF:
                raise ValueError("unexpected ordinary import next_offset")
            following = replace(
                self,
                body={**self.body, "source": {**source, "offset": offset}},
                expected_digest=digest,
            )
        # Copy the whole wire guard now. Neither closure consults the mutable review result.
        return preview, preview.guard.model_dump(mode="json"), following

    def receipt(self, raw: Any) -> EvalExamplesImported:
        answer = EvalExamplesImported.model_validate(raw, strict=True)
        self.check_echo(answer, dry=False)
        return answer

    def preview(self) -> EvalOrdinaryImportPreview:
        self.client._require_capability(_CAPABILITY)
        answer, guard, following = self.bind(self.send())
        return EvalOrdinaryImportPreview(
            answer,
            self.key,
            lambda: self.receipt(self.send(guard)),
            lambda: following.preview() if following else None,
        )

    async def preview_async(self) -> AsyncEvalOrdinaryImportPreview:
        await self.client._require_capability(_CAPABILITY)
        answer, guard, following = self.bind(await self.send())

        async def confirm() -> EvalExamplesImported:
            return self.receipt(await self.send(guard))

        async def preview_next() -> AsyncEvalOrdinaryImportPreview | None:
            return await following.preview_async() if following else None

        return AsyncEvalOrdinaryImportPreview(answer, self.key, confirm, preview_next)


def _ordinary_window(
    client: _BaseLbbClient,
    dataset: str,
    source: Mapping[str, Any],
    mapping: Mapping[str, Any] | None,
    via: Literal["mcp"] | None,
    key: str | None,
    expected_source_digest: str | None,
) -> _Window:
    src = deepcopy(dict(source))
    if src.get("kind") == "files":
        if "offset" in src or "limit" in src:
            raise ValueError("a files source takes no offset or limit")
        files = src.get("files")
        if not isinstance(files, (list, tuple)) or not 1 <= len(files) <= 50:
            raise ValueError(
                "a reviewed files import needs 1–50 Files; split larger lists explicitly"
            )
    elif src.get("kind") in ("archive", "dataset", "coco", "jsonl"):
        limit = src.setdefault("limit", 50)
        offset = src.get("offset", 0)
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("source.limit must be 1–50")
        if type(offset) is not int or not 0 <= offset <= 0xFFFF_FFFF:
            raise ValueError("source.offset must be an unsigned 32-bit integer")
        if offset and (expected_source_digest is None or key is None):
            raise ValueError("a nonzero offset needs expected_source_digest and idempotency_key")
    else:
        raise ValueError("reviewed ordinary imports take files, archive, dataset, coco or jsonl")
    if expected_source_digest is not None and not re.fullmatch(
        r"[0-9a-f]{64}", expected_source_digest
    ):
        raise ValueError("expected_source_digest must be 64 lowercase hex characters")
    if key is not None and not key.strip():
        raise ValueError("idempotency_key must not be blank")
    body: dict[str, Any] = {"dataset": dataset, "source": src}
    if mapping is not None:
        body["mapping"] = deepcopy(dict(mapping))
    if via is not None:
        body["via"] = via
    return _Window(
        client, body, key or client.idempotency_key("eval-examples.import"), expected_source_digest
    )
