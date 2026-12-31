"""Preview and explicitly approve a synthetic route import on the same scoped client."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from . import models
from ._examples_models import _ExamplesModel
from ._versions import EvalExamplesImportRights

if TYPE_CHECKING:
    from ._client_base import _BaseLbbClient


class _ImportCounts(_ExamplesModel):
    total: int
    read: int
    created: int
    updated: Literal[0]
    unchanged: int


class _RoutesSource(_ExamplesModel):
    kind: Literal["synthetic_routes"]
    seed: int
    per_route: int


class _Generation(_ExamplesModel):
    recipe: Literal["route/1"]
    model_calls: Literal[0]
    review_required: Literal[True]


class EvalSyntheticRoutesImported(_ExamplesModel):
    """A seeded recipe: up to six todo examples for review."""

    object: Literal["example_import"]
    id: str
    dataset: str
    dry_run: bool
    state: Literal["dry_run", "done"]
    counts: _ImportCounts
    rights: EvalExamplesImportRights
    source: _RoutesSource
    mapping: dict[str, Any]
    sample: list[models.EvalExampleWrite]
    generation: _Generation


_T = TypeVar("_T", bound=EvalSyntheticRoutesImported)
_C = TypeVar("_C")


@dataclass(frozen=True)
class EvalImportPreview(Generic[_T, _C]):
    """Only confirm() writes. With AsyncLbbClient, await confirm() as well."""

    preview: _T
    confirm: Callable[[], _C]


@dataclass(frozen=True)
class _Import:
    client: _BaseLbbClient
    body: dict[str, Any]
    key: str

    def send(self, *, dry_run: bool) -> Any:
        return self.client._request(
            "POST",
            "/v1/evals/examples/import",
            body={**self.body, "dry_run": dry_run},
            idempotency_key=self.key,
        )

    def result(self, raw: Any, dry: bool) -> EvalSyntheticRoutesImported:
        answer = EvalSyntheticRoutesImported.model_validate(raw)
        echo = answer.source.model_dump()
        if (
            answer.dataset != self.body["dataset"]
            or answer.dry_run != dry
            or answer.state != ("dry_run" if dry else "done")
            or any(echo.get(k) != v for k, v in self.body["source"].items())
        ):
            raise ValueError("unexpected examples import response")
        return answer

    def preview(
        self,
    ) -> EvalImportPreview[EvalSyntheticRoutesImported, EvalSyntheticRoutesImported]:
        preview = self.result(self.send(dry_run=True), True)
        return EvalImportPreview(preview, lambda: self.result(self.send(dry_run=False), False))

    async def preview_async(
        self,
    ) -> EvalImportPreview[EvalSyntheticRoutesImported, Awaitable[EvalSyntheticRoutesImported]]:
        preview = self.result(await self.send(dry_run=True), True)

        async def confirm() -> EvalSyntheticRoutesImported:
            return self.result(await self.send(dry_run=False), False)

        return EvalImportPreview(preview, confirm)


def _key(client: _BaseLbbClient, key: str | None) -> str:
    if key is None:
        return client.idempotency_key("eval-examples.import")
    if not key.strip():
        raise ValueError("idempotency_key must not be blank")
    return key


def _synthetic_routes(
    client: _BaseLbbClient,
    dataset: str,
    seed: int,
    per_route: int,
    via: Literal["mcp"] | None,
    key: str | None,
) -> _Import:
    if type(seed) is not int or not 0 <= seed <= 0xFFFF_FFFF:
        raise ValueError("seed must be uint32")
    if type(per_route) is not int or not 1 <= per_route <= 8:
        raise ValueError("per_route must be 1–8")
    body: dict[str, Any] = {
        "dataset": dataset,
        "source": {"kind": "synthetic_routes", "seed": seed, "per_route": per_route},
    }
    if via is not None:
        body["via"] = via
    return _Import(client, body, _key(client, key))
