"""GPU sandboxes, sync and async: the create fields, the answer fields, the wait for
``running``, ``gpu_options`` and the typed refusals.

The stand-in answers the way the wire contract of the GPU sandbox says: a create answers
``starting``, a read answers the next step of a script, and the refusals carry their codes.
"""

from __future__ import annotations

import asyncio
import json
import re
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from lbb import AsyncLbbClient, LbbClient, LbbError
from lbb.sandboxes import (
    SANDBOX_GPU_TEMPLATE,
    SandboxBalanceError,
    SandboxCapacityUnavailableError,
    SandboxEgressNotAvailableError,
    SandboxGpuBusyError,
    SandboxGpuError,
    SandboxGpuNotEnabledError,
    SandboxResumeNotSupportedError,
    SandboxStartError,
    SandboxStartProgress,
)

SBX = "sbx_1793174400000a1b2c3d4e5f6"

GPU_OPTIONS: dict[str, Any] = {
    "object": "list",
    "data": [
        {
            "type": "RTX 4090",
            "memory_gb": 24,
            "price": {"per_hour": {"amount": 0.89, "currency": "eur"}},
            "regions": [{"id": "EU-RO-1", "stock": "high"}, {"id": "EU-CZ-1", "stock": "none"}],
        }
    ],
}


def gpu_record(status: str = "running", **extra: Any) -> dict[str, Any]:
    """A GPU sandbox record as the server answers it."""
    return {
        "id": SBX,
        "object": "sandbox",
        "created": 1_793_174_400,
        "status": status,
        "kind": "sandbox",
        "template": {"id": "sbt_lbb_python_gpu", "name": SANDBOX_GPU_TEMPLATE},
        "limits": {
            "vcpus": 8,
            "memory_mib": 32_768,
            "disk_mib": 20_480,
        },
        "network": True,
        "network_mode": "supplier_open",
        "backend": "runpod",
        "gpu": {"type": "RTX 4090", "count": 1},
        "region": "EU-RO-1",
        "price": {"per_hour": {"amount": 0.89, "currency": "eur"}},
        "resumable": False,
        "cost": {
            "settled_micro_usd": 0,
            "estimate_micro_usd": 0,
            "open_micro_usd": 0,
            "so_far": {"amount": 0, "currency": "eur"},
            "max": {"amount": 2, "currency": "eur"},
        },
        **extra,
    }


def refusal(status: int, code: str, message: str, details: dict[str, Any] | None = None) -> httpx.Response:
    error: dict[str, Any] = {"type": "invalid_request_error", "code": code, "message": message}
    if details is not None:
        error["details"] = details
    return httpx.Response(status, json={"error": error})


class Host:
    """A stand-in with a queue of answers for each ``METHOD path``; the last answer repeats."""

    def __init__(self, script: dict[str, list[httpx.Response]]) -> None:
        self.script = script
        self.requests: list[httpx.Request] = []
        self._position: dict[str, int] = {}

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = f"{request.method} {request.url.path}"
        replies = self.script.get(key)
        if replies is None:
            return httpx.Response(404, json={"error": {"code": "unknown_route", "message": key}})
        index = self._position.get(key, 0)
        self._position[key] = index + 1
        reply = replies[min(index, len(replies) - 1)]
        return httpx.Response(reply.status_code, content=reply.content, headers=reply.headers)


def sync_client(host: Host) -> LbbClient:
    return LbbClient("http://h", graph="main", retry_delay=0, max_retries=0, transport=host.transport())


def async_client(host: Host) -> AsyncLbbClient:
    return AsyncLbbClient("http://h", graph="main", retry_delay=0, max_retries=0, transport=host.transport())


def ok(body: Any) -> httpx.Response:
    return httpx.Response(200, json=body)


GPU: dict[str, Any] = {"gpu": "RTX 4090", "max_eur": 2, "network_mode": "supplier_open", "poll_ms": 1}


def start_script() -> dict[str, list[httpx.Response]]:
    return {
        "POST /v1/sandboxes": [ok(gpu_record("starting", status_detail="pulling_image"))],
        "GET /v1/sandboxes/get": [
            ok(gpu_record("starting", status_detail="pulling_image")),
            ok(gpu_record("starting", status_detail="connecting")),
            ok(gpu_record("running")),
        ],
    }


class GpuSync(unittest.TestCase):
    def test_gpu_options_reads_the_live_catalog_and_wraps_a_bare_list(self) -> None:
        host = Host({"GET /v1/sandboxes/gpu-options": [ok(GPU_OPTIONS)]})
        options = sync_client(host).sandboxes.gpu_options()
        self.assertEqual(options, GPU_OPTIONS)
        self.assertEqual(options["data"][0]["price"]["per_hour"]["amount"], 0.89)
        bare = Host({"GET /v1/sandboxes/gpu-options": [ok(GPU_OPTIONS["data"])]})
        self.assertEqual(
            sync_client(bare).sandboxes.gpu_options(),
            {"object": "list", "data": GPU_OPTIONS["data"]},
        )

    def test_gpu_options_without_gpu_sandboxes_raises_the_not_enabled_error(self) -> None:
        host = Host(
            {
                "GET /v1/sandboxes/gpu-options": [
                    refusal(409, "sandbox_gpu_not_enabled", "GPU sandboxes are not enabled.")
                ]
            }
        )
        with self.assertRaises(SandboxGpuNotEnabledError) as caught:
            sync_client(host).sandboxes.gpu_options()
        self.assertEqual(caught.exception.code, "sandbox_gpu_not_enabled")

    def test_gpu_makes_the_sandbox_and_waits_for_running_with_progress(self) -> None:
        host = Host(start_script())
        steps: list[SandboxStartProgress] = []
        sandbox = sync_client(host).sandboxes.gpu(
            **GPU, region="EU-RO-1", disk_mib=20_480, on_progress=steps.append
        )
        create, *reads = host.requests
        self.assertEqual((create.method, create.url.path), ("POST", "/v1/sandboxes"))
        self.assertEqual(
            json.loads(create.content),
            {
                "template": "lbb/python-gpu",
                "limits": {"gpu": {"type": "RTX 4090", "count": 1}, "disk_mib": 20_480},
                "region": "EU-RO-1",
                "max_eur": 2,
                "network_mode": "supplier_open",
            },
        )
        self.assertRegex(create.headers["idempotency-key"], r"^sandboxes\.create:")
        self.assertEqual(len(reads), 3)
        for read in reads:
            self.assertEqual(read.url.path, "/v1/sandboxes/get")
            self.assertEqual(read.url.params["id"], SBX)
            self.assertNotIn("idempotency-key", read.headers)
        self.assertEqual(
            [(step.status, step.detail) for step in steps],
            [("starting", "pulling_image"), ("starting", "connecting"), ("running", None)],
        )
        self.assertEqual(sandbox.record["status"], "running")
        record = sandbox.record
        self.assertEqual(record["backend"], "runpod")
        self.assertEqual(record["gpu"], {"type": "RTX 4090", "count": 1})
        self.assertEqual(record["price"]["per_hour"]["amount"], 0.89)
        self.assertEqual(record["cost"]["max"]["amount"], 2)
        self.assertIs(record["resumable"], False)

    def test_gpu_sends_the_key_the_caller_gives(self) -> None:
        host = Host({"POST /v1/sandboxes": [ok(gpu_record("running"))]})
        client = sync_client(host)
        client.sandboxes.gpu(**GPU, idempotency_key="train-7")
        client.sandboxes.gpu(**GPU, idempotency_key="train-7")
        self.assertEqual([r.headers["idempotency-key"] for r in host.requests], ["train-7", "train-7"])

    def test_gpu_refuses_a_call_without_the_type_the_cap_or_the_consent_before_any_request(self) -> None:
        host = Host({})
        sandboxes = sync_client(host).sandboxes
        bad: list[tuple[dict[str, Any], str]] = [
            ({**GPU, "gpu": ""}, "gpu is required"),
            ({**GPU, "max_eur": None}, "max_eur is required"),
            ({**GPU, "max_eur": 0}, "max_eur is required"),
            ({**GPU, "max_eur": True}, "max_eur is required"),
            ({**GPU, "network_mode": None}, "network_mode is required"),
            ({**GPU, "network_mode": "closed"}, "network_mode is required"),
        ]
        for spec, message in bad:
            with self.subTest(message=message, spec=spec):
                with self.assertRaisesRegex(TypeError, message):
                    sandboxes.gpu(**spec)
        self.assertEqual(host.requests, [])

    def test_a_start_that_fails_raises_start_error_with_the_record_and_the_next_step(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [ok(gpu_record("starting"))],
                "GET /v1/sandboxes/get": [ok(gpu_record("failed", status_reason="start_timeout"))],
            }
        )
        with self.assertRaises(SandboxStartError) as caught:
            sync_client(host).sandboxes.gpu(**GPU)
        error = caught.exception
        self.assertEqual(error.reason, "ended")
        self.assertEqual(error.sandbox["status"], "failed")
        self.assertIn("did not start: failed (start_timeout)", str(error))
        self.assertIn("cost.so_far", error.next_step)
        self.assertIn("gpu_options()", error.next_step)
        self.assertIn("new idempotency key", error.next_step)

    def test_a_wait_that_runs_out_says_the_sandbox_still_costs_money(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [ok(gpu_record("starting", status_detail="pulling_image"))],
                "GET /v1/sandboxes/get": [ok(gpu_record("starting", status_detail="pulling_image"))],
            }
        )
        with self.assertRaises(SandboxStartError) as caught:
            sync_client(host).sandboxes.gpu(**GPU, max_wait_ms=30)
        error = caught.exception
        self.assertEqual(error.reason, "timeout")
        self.assertIn("still starting and costs money", str(error))
        self.assertIn(f'retrieve("{SBX}")', error.next_step)
        self.assertIn(f'delete("{SBX}")', error.next_step)

    def test_an_error_of_the_progress_callback_does_not_stop_the_wait(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [ok(gpu_record("starting"))],
                "GET /v1/sandboxes/get": [ok(gpu_record("running"))],
            }
        )

        def broken(_: SandboxStartProgress) -> None:
            raise RuntimeError("the callback broke")

        sandbox = sync_client(host).sandboxes.gpu(**GPU, on_progress=broken)
        self.assertEqual(sandbox.record["status"], "running")

    def test_create_with_a_gpu_limit_sends_it_and_a_create_with_none_sends_no_gpu_field(self) -> None:
        host = Host({"POST /v1/sandboxes": [ok(gpu_record("starting"))]})
        sandboxes = sync_client(host).sandboxes
        handle = sandboxes.create(
            template="lbb/python-gpu",
            limits={"gpu": {"type": "RTX 4090"}},
            max_eur=1.5,
            network_mode="supplier_open",
        )
        self.assertEqual(handle.record["status"], "starting")
        self.assertEqual(
            json.loads(host.requests[0].content),
            {
                "template": "lbb/python-gpu",
                "limits": {"gpu": {"type": "RTX 4090", "count": 1}},
                "max_eur": 1.5,
                "network_mode": "supplier_open",
            },
        )
        sandboxes.create(template="lbb/python", limits={"vcpus": 2})
        self.assertEqual(
            json.loads(host.requests[1].content), {"template": "lbb/python", "limits": {"vcpus": 2}}
        )
        # A spec mapping takes the GPU fields too.
        sandboxes.create({"template": "lbb/python-gpu", "region": "EU-RO-1"})
        self.assertEqual(json.loads(host.requests[2].content)["region"], "EU-RO-1")

    def test_a_gpu_create_that_the_balance_refuses_raises_a_balance_error_about_the_cap(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [
                    httpx.Response(
                        402,
                        json={
                            "error": {
                                "type": "quota_error",
                                "code": "balance_insufficient",
                                "message": "the prepaid balance does not cover this sandbox",
                                "details": {
                                    "balance_eur": 0.5,
                                    "max_eur": 2,
                                    "short_eur": 1.5,
                                    "currency": "eur",
                                },
                            }
                        },
                    )
                ]
            }
        )
        with self.assertRaises(SandboxBalanceError) as caught:
            sync_client(host).sandboxes.gpu(**GPU)
        error = caught.exception
        self.assertIsInstance(error, LbbError)
        self.assertEqual((error.status_code, error.scope, error.required, error.shortfall), (402, "cap", 2, 1.5))
        self.assertTrue(
            str(error).startswith(
                "Your prepaid balance is short by €1.50 for the cap of this GPU sandbox "
                "(balance €0.50, needed €2.00). Top up at https://cloud.littlebigbrain.com/"
            )
        )

    def test_each_refusal_of_a_gpu_create_raises_its_own_error_with_a_next_step(self) -> None:
        cases: list[tuple[int, str, type[SandboxGpuError], str]] = [
            (409, "sandbox_gpu_not_enabled", SandboxGpuNotEnabledError, "Ask an owner of the environment, or LBB"),
            (409, "sandbox_gpu_busy", SandboxGpuBusyError, "already runs a GPU job"),
            (503, "sandbox_capacity_unavailable", SandboxCapacityUnavailableError, "under a new idempotency key"),
            (409, "sandbox_egress_not_available", SandboxEgressNotAvailableError, 'network_mode="supplier_open"'),
        ]
        for status, code, kind, next_step in cases:
            with self.subTest(code=code):
                host = Host({"POST /v1/sandboxes": [refusal(status, code, "The server's sentence.")]})
                with self.assertRaises(kind) as caught:
                    sync_client(host).sandboxes.gpu(**GPU)
                error = caught.exception
                self.assertIsInstance(error, SandboxGpuError)
                self.assertIsInstance(error, LbbError)
                self.assertEqual((error.status_code, error.code), (status, code))
                self.assertIn(next_step, error.next_step)
                self.assertTrue(str(error).startswith("The server's sentence. "))
                self.assertTrue(str(error).endswith(error.next_step))

    def test_a_next_step_that_the_server_sends_wins_and_is_not_said_twice(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [
                    refusal(
                        409,
                        "sandbox_gpu_busy",
                        "A GPU job runs. Wait for sbx_other to end.",
                        {"next_step": "Wait for sbx_other to end."},
                    )
                ]
            }
        )
        with self.assertRaises(SandboxGpuBusyError) as caught:
            sync_client(host).sandboxes.gpu(**GPU)
        self.assertEqual(caught.exception.next_step, "Wait for sbx_other to end.")
        self.assertEqual(str(caught.exception), "A GPU job runs. Wait for sbx_other to end.")

    def test_a_create_with_no_gpu_keeps_the_plain_error_of_the_network_codes(self) -> None:
        for status, code in ((503, "sandbox_capacity_unavailable"), (409, "sandbox_egress_not_available")):
            with self.subTest(code=code):
                host = Host({"POST /v1/sandboxes": [refusal(status, code, "no network")]})
                with self.assertRaises(LbbError) as caught:
                    sync_client(host).sandboxes.create(network=True)
                self.assertIs(type(caught.exception), LbbError)
                self.assertEqual(str(caught.exception), "no network")

    def test_a_resume_of_a_gpu_sandbox_raises_resume_not_supported_from_the_namespace_and_the_handle(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes/resume": [
                    refusal(409, "sandbox_resume_not_supported", "A GPU sandbox cannot resume.")
                ]
            }
        )
        sandboxes = sync_client(host).sandboxes
        with self.assertRaises(SandboxResumeNotSupportedError) as by_id:
            sandboxes.resume(SBX)
        self.assertIn("files.keep", by_id.exception.next_step)
        with self.assertRaises(SandboxResumeNotSupportedError):
            sandboxes.handle(gpu_record("destroyed")).resume()

    def test_run_refuses_a_gpu_before_any_request(self) -> None:
        host = Host({})
        with self.assertRaises(TypeError):
            sync_client(host).sandboxes.run(code="x", limits={"gpu": {"type": "RTX 4090"}})
        self.assertEqual(host.requests, [])

    def test_scoped_waits_for_a_gpu_sandbox_to_run_and_deletes_it_after(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [ok(gpu_record("starting"))],
                "GET /v1/sandboxes/get": [ok(gpu_record("running"))],
                "DELETE /v1/sandboxes": [ok(gpu_record("destroying"))],
            }
        )
        seen: list[str] = []
        with sync_client(host).sandboxes.scoped(
            template="lbb/python-gpu",
            limits={"gpu": {"type": "RTX 4090"}},
            max_eur=2,
            network_mode="supplier_open",
            poll_ms=1,
        ) as sandbox:
            seen.append(sandbox.record["status"])
        self.assertEqual(seen, ["running"])
        self.assertEqual(
            [f"{r.method} {r.url.path}" for r in host.requests],
            ["POST /v1/sandboxes", "GET /v1/sandboxes/get", "DELETE /v1/sandboxes"],
        )

    def test_scoped_deletes_a_gpu_sandbox_whose_start_failed(self) -> None:
        host = Host(
            {
                "POST /v1/sandboxes": [ok(gpu_record("starting"))],
                "GET /v1/sandboxes/get": [ok(gpu_record("failed", status_reason="start_error"))],
                "DELETE /v1/sandboxes": [ok(gpu_record("destroyed"))],
            }
        )
        with self.assertRaises(SandboxStartError):
            with sync_client(host).sandboxes.scoped(
                template="lbb/python-gpu",
                limits={"gpu": {"type": "RTX 4090"}},
                max_eur=2,
                network_mode="supplier_open",
                poll_ms=1,
            ):
                self.fail("the block must not run")
        self.assertEqual(host.requests[-1].method, "DELETE")

    def test_a_handle_waits_at_once_on_a_running_sandbox_and_fails_at_once_on_an_ended_one(self) -> None:
        host = Host({})
        sandboxes = sync_client(host).sandboxes
        self.assertEqual(sandboxes.handle(gpu_record("running")).wait_running()["status"], "running")
        with self.assertRaises(SandboxStartError) as caught:
            sandboxes.handle(gpu_record("lost", status_reason="host_lost")).wait_running()
        self.assertEqual(caught.exception.reason, "ended")
        self.assertEqual(host.requests, [])


class GpuAsync(unittest.TestCase):
    def run_async(self, call: Callable[[], Any]) -> Any:
        return asyncio.run(call())

    def test_gpu_options_and_gpu_wait_for_running_with_progress(self) -> None:
        async def go() -> None:
            host = Host({**start_script(), "GET /v1/sandboxes/gpu-options": [ok(GPU_OPTIONS)]})
            client = async_client(host)
            try:
                self.assertEqual(await client.sandboxes.gpu_options(), GPU_OPTIONS)
                steps: list[SandboxStartProgress] = []
                sandbox = await client.sandboxes.gpu(**GPU, region="EU-RO-1", on_progress=steps.append)
            finally:
                await client.aclose()
            self.assertEqual(
                [(step.status, step.detail) for step in steps],
                [("starting", "pulling_image"), ("starting", "connecting"), ("running", None)],
            )
            self.assertEqual(sandbox.record["status"], "running")
            create = next(r for r in host.requests if r.method == "POST")
            self.assertEqual(json.loads(create.content)["limits"], {"gpu": {"type": "RTX 4090", "count": 1}})
            self.assertEqual(json.loads(create.content)["region"], "EU-RO-1")

        self.run_async(go)

    def test_gpu_refuses_a_call_without_the_cap_before_any_request(self) -> None:
        async def go() -> None:
            host = Host({})
            client = async_client(host)
            try:
                with self.assertRaisesRegex(TypeError, "max_eur is required"):
                    await client.sandboxes.gpu(**{**GPU, "max_eur": None})
                with self.assertRaises(TypeError):
                    await client.sandboxes.run(code="x", limits={"gpu": {"type": "RTX 4090"}})
            finally:
                await client.aclose()
            self.assertEqual(host.requests, [])

        self.run_async(go)

    def test_the_typed_refusals_and_a_failed_start_are_the_same_on_the_async_client(self) -> None:
        async def go() -> None:
            busy = Host({"POST /v1/sandboxes": [refusal(409, "sandbox_gpu_busy", "busy")]})
            client = async_client(busy)
            try:
                with self.assertRaises(SandboxGpuBusyError):
                    await client.sandboxes.gpu(**GPU)
            finally:
                await client.aclose()
            failed = Host(
                {
                    "POST /v1/sandboxes": [ok(gpu_record("starting"))],
                    "GET /v1/sandboxes/get": [ok(gpu_record("failed", status_reason="start_timeout"))],
                }
            )
            client = async_client(failed)
            try:
                with self.assertRaises(SandboxStartError) as caught:
                    await client.sandboxes.gpu(**GPU)
            finally:
                await client.aclose()
            self.assertEqual(caught.exception.reason, "ended")
            resume = Host(
                {"POST /v1/sandboxes/resume": [refusal(409, "sandbox_resume_not_supported", "no")]}
            )
            client = async_client(resume)
            try:
                with self.assertRaises(SandboxResumeNotSupportedError):
                    await client.sandboxes.resume(SBX)
                with self.assertRaises(SandboxResumeNotSupportedError):
                    await client.sandboxes.handle(gpu_record("destroyed")).resume()
            finally:
                await client.aclose()

        self.run_async(go)

    def test_scoped_waits_for_a_gpu_sandbox_and_deletes_it(self) -> None:
        async def go() -> None:
            host = Host(
                {
                    "POST /v1/sandboxes": [ok(gpu_record("starting"))],
                    "GET /v1/sandboxes/get": [ok(gpu_record("running"))],
                    "DELETE /v1/sandboxes": [ok(gpu_record("destroying"))],
                }
            )
            client = async_client(host)
            try:
                async with client.sandboxes.scoped(
                    template="lbb/python-gpu",
                    limits={"gpu": {"type": "RTX 4090"}},
                    max_eur=2,
                    network_mode="supplier_open",
                    poll_ms=1,
                ) as sandbox:
                    self.assertEqual(sandbox.record["status"], "running")
            finally:
                await client.aclose()
            self.assertEqual(
                [f"{r.method} {r.url.path}" for r in host.requests],
                ["POST /v1/sandboxes", "GET /v1/sandboxes/get", "DELETE /v1/sandboxes"],
            )

        self.run_async(go)


# ---- the examples of the docs, run -------------------------------------------------------


def _page(name: str) -> str | None:
    """A page of the public docs, found in an ancestor of this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "docs-site" / "src" / "content" / "docs" / name
        if candidate.is_file():
            return candidate.read_text(encoding="utf8")
    return None


def _python_example(text: str, needle: str) -> str:
    for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
        if needle in block:
            return str(block)
    raise AssertionError(f"no Python example with {needle!r}")


def _command(status: str, exit_code: int, stderr: str = "") -> dict[str, Any]:
    return {
        "id": "cmd_0000000000001",
        "object": "sandbox_command",
        "status": status,
        "exit_code": exit_code,
        "stdout": {"bytes": 0, "truncated_bytes": 0, "tail": "epoch 4 loss 0.1000"},
        "stderr": {"bytes": len(stderr), "truncated_bytes": 0, "tail": stderr},
    }


class GpuDocsExamples(unittest.TestCase):
    def test_the_python_example_of_the_gpu_guide_runs_against_the_client_as_written(self) -> None:
        text = _page("guides/train-on-a-gpu-sandbox.mdx")
        if text is None:
            self.skipTest("the guide is not in this checkout")
        source = _python_example(text, "lbb.sandboxes.gpu(")
        host = Host(
            {
                "POST /v1/sandboxes": [ok(gpu_record("running"))],
                "PUT /v1/sandboxes/files/content": [
                    ok({"object": "sandbox_file", "path": "/workspace/train.py", "type": "file", "bytes": 1})
                ],
                "POST /v1/sandboxes/commands": [
                    ok(_command("exited", 1, "RuntimeError: Expected all tensors")),
                    ok(_command("exited", 0)),
                    ok(_command("exited", 0)),
                ],
                "POST /v1/files": [ok({"created": True})],
                "POST /v1/sandboxes/stop": [ok(gpu_record("destroyed"))],
            }
        )
        shown: list[tuple[Any, ...]] = []
        scope: dict[str, Any] = {
            "lbb": sync_client(host),
            "script": "print(1)",
            "fixed_script": "print(2)",
            "print": lambda *values: shown.append(values),
        }
        exec(compile(source, "guide-example", "exec"), scope)
        self.assertEqual(
            [f"{r.method} {r.url.path}" for r in host.requests],
            [
                "POST /v1/sandboxes",
                "PUT /v1/sandboxes/files/content",
                "POST /v1/sandboxes/commands",
                "PUT /v1/sandboxes/files/content",
                "POST /v1/sandboxes/commands",
                "POST /v1/files",
                "POST /v1/files",
                "POST /v1/sandboxes/stop",
            ],
        )
        create = json.loads(host.requests[0].content)
        self.assertEqual((create["max_eur"], create["network_mode"]), (1, "supplier_open"))
        self.assertEqual(host.requests[0].headers["idempotency-key"], "train-demo-1")
        self.assertEqual(host.requests[5].url.params["source_path"], "train.py")
        self.assertEqual(host.requests[6].url.params["source_path"], "metrics.json")
        self.assertEqual(host.requests[5].url.params["graph"], "main")
        self.assertIn("RuntimeError", str(shown[1]))
        self.assertIn("epoch 4", str(shown[2]))

    def test_the_python_example_of_the_sdk_page_runs_against_the_client_as_written(self) -> None:
        text = _page("sdks/python.mdx")
        if text is None:
            self.skipTest("the docs are not in this checkout")
        source = _python_example(text, "lbb.sandboxes.gpu_options()")
        host = Host(
            {
                "GET /v1/sandboxes/gpu-options": [ok(GPU_OPTIONS)],
                "POST /v1/sandboxes": [ok(gpu_record("running"))],
                "POST /v1/sandboxes/commands": [ok(_command("exited", 0))],
                "POST /v1/sandboxes/stop": [ok(gpu_record("destroyed"))],
            }
        )
        exec(
            compile(source, "sdk-page-example", "exec"),
            {"lbb": sync_client(host), "print": lambda *values: None},
        )
        self.assertEqual(
            [f"{r.method} {r.url.path}" for r in host.requests],
            [
                "GET /v1/sandboxes/gpu-options",
                "POST /v1/sandboxes",
                "POST /v1/sandboxes/commands",
                "POST /v1/sandboxes/stop",
            ],
        )
        self.assertEqual(
            json.loads(host.requests[1].content)["limits"]["gpu"], {"type": "RTX 4090", "count": 1}
        )


if __name__ == "__main__":
    unittest.main()
