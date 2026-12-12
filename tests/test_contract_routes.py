"""Contract-drift guard for the hand-written client method surface (S8).

The generated artifacts (``contracts/openapi.json``, ``schema.ts``,
``models.py``) are gated by the ``contracts`` CI job, but the hand-written
request methods in :mod:`lbb.client` embed route strings that nothing checks
against the contract. A new route can land in the contract with no client
method, and — the case this guards — a typo'd path or a route removed from the
server can linger in the client and only fail at runtime.

This test extracts every ``(method, path)`` literal the client issues and
asserts each is a real operation in ``contracts/openapi.json``.
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve()


def _find_openapi() -> Path:
    # Walk up so the test works both in the monorepo (repo root three levels
    # up) and in the public lbb-python repo, where the package sits at the
    # repository root next to contracts/.
    for parent in _HERE.parents:
        candidate = parent / "contracts" / "openapi.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("contracts/openapi.json not found in any ancestor")


_OPENAPI = _find_openapi()
_CLIENT_PACKAGE = _HERE.parents[1] / "lbb"
_CLIENT_MODULES = (
    _CLIENT_PACKAGE / "client.py",
    _CLIENT_PACKAGE / "_client_base.py",
    _CLIENT_PACKAGE / "_sync_client.py",
    _CLIENT_PACKAGE / "_async_client.py",
    _CLIENT_PACKAGE / "_workflow_execution.py",
    _CLIENT_PACKAGE / "integrations.py",
    _CLIENT_PACKAGE / "sandboxes.py",
)

# Matches `self._request("POST", "/v1/graph/commit"` and the awaited async form;
# only static string-literal paths are captured (the client uses no f-string
# routes — dynamic paths would be invisible here and are covered by the methods
# that build them).
_REQUEST_CALL = re.compile(r'_request\(\s*"([A-Z]+)"\s*,\s*"([^"]+)"')
# `self._client._model_request(models.X, "GET", "/v1/…"` names its model
# first; the workflow lists read through `self._list(models.X, "/v1/…"`.
_MODEL_REQUEST_CALL = re.compile(
    r'_model_request\(\s*[\w.]+\s*,\s*"([A-Z]+)"\s*,\s*"([^"]+)"'
)
_LIST_CALL = re.compile(r'\._list\(\s*models\.\w+\s*,\s*"([^"]+)"')

_HTTP_METHODS = {"get", "head", "post", "put", "patch", "delete"}

# The SPARQL 1.1 Protocol endpoints the server serves outside the JSON contract
# (docs/reference/server.md, "SPARQL Update and Graph Store Protocol"). Their
# bodies and answers are SPARQL media types, so contracts/openapi.json does not
# describe them.
_NATIVE_PROTOCOL_ROUTES = {("POST", "/update")}


def _spec_operations() -> set[tuple[str, str]]:
    spec = json.loads(_OPENAPI.read_text())
    return {
        (method.upper(), path)
        for path, methods in spec["paths"].items()
        for method in methods
        if method.lower() in _HTTP_METHODS
    }


def _client_routes() -> set[tuple[str, str]]:
    source = "\n".join(path.read_text() for path in _CLIENT_MODULES if path.is_file())
    routes = set(_REQUEST_CALL.findall(source))
    routes.update(_MODEL_REQUEST_CALL.findall(source))
    routes.update(("GET", path) for path in _LIST_CALL.findall(source))
    workflow = (_CLIENT_PACKAGE / "_workflow_execution.py").read_text()
    routes.update(
        ("POST", path)
        for path in re.findall(
            r'(?:_active_read|_read)\(\s*"sparql_read"\s*,\s*"([^"]+)"', workflow
        )
    )
    return routes


_COMPARISON_ROUTES = {
    ("GET", f"/v1/evals/models/{name}")
    for name in ("table", "diff", "effects", "seeds", "progress", "best")
}
_COMPARISON_LISTED = _COMPARISON_ROUTES & _spec_operations()


class ContractRouteCoverage(unittest.TestCase):
    def test_client_source_files_exist(self) -> None:
        self.assertTrue(_OPENAPI.is_file(), f"missing {_OPENAPI}")
        self.assertTrue(_CLIENT_MODULES[0].is_file(), f"missing {_CLIENT_MODULES[0]}")

    def test_routes_were_parsed(self) -> None:
        # Guards the extraction itself: if the client were refactored to build
        # routes dynamically, an empty set would make the coverage test vacuous.
        self.assertTrue(_client_routes(), "no _request routes parsed from the client package")
        routes = _client_routes()
        for route in (
            ("POST", "/v1/workflows/named/tests"),
            ("DELETE", "/v1/evals/datasets"),
        ):
            self.assertIn(route, routes, "a typed `_model_request` route was not parsed")

    def test_the_routes_of_a_model_that_ran_outside_lbb_are_called_and_in_the_contract(self) -> None:
        routes = {
            ("POST", "/v1/evals/models/external"),
            ("POST", "/v1/evals/models/external/update"),
            ("POST", "/v1/evals/models/external/finish"),
            ("POST", "/v1/evals/models/metrics"),
            ("POST", "/v1/evals/models/note"),
        }
        self.assertEqual(routes - _client_routes(), set(), "a client method is missing")
        self.assertEqual(routes - _spec_operations(), set(), "a route is not in the contract")

    def test_the_routes_of_reported_results_and_import_are_called_and_in_the_contract(
        self,
    ) -> None:
        routes = {
            ("POST", "/v1/evals/models/results"),
            ("POST", "/v1/evals/models/import"),
        }
        self.assertEqual(routes - _client_routes(), set(), "a client method is missing")
        self.assertEqual(routes - _spec_operations(), set(), "a route is not in the contract")

    def test_the_client_calls_the_six_read_routes_of_the_model_comparison_and_no_write(self) -> None:
        # The six reads live in lbb/model_comparison.py. They are checked against the contract in
        # the next test, which waits for the server lane, so this branch stays green before
        # contracts/openapi.json lists the routes.
        source = (_CLIENT_PACKAGE / "model_comparison.py").read_text()
        issued = set(_MODEL_REQUEST_CALL.findall(source))
        self.assertEqual(issued, _COMPARISON_ROUTES)
        self.assertEqual({method for method, _ in issued}, {"GET"})

    @unittest.skipIf(
        not _COMPARISON_LISTED,
        "waits for the server lane: contracts/openapi.json does not list the six "
        "/v1/evals/models comparison reads yet",
    )
    def test_the_six_comparison_reads_are_in_the_contract(self) -> None:
        # Once the contract lists any of the six, it must list all six, and every route that
        # lbb/model_comparison.py issues must be in it.
        self.assertEqual(_COMPARISON_LISTED, _COMPARISON_ROUTES, "the contract lists only some")
        source = (_CLIENT_PACKAGE / "model_comparison.py").read_text()
        spec = _spec_operations()
        self.assertEqual(
            sorted(route for route in _MODEL_REQUEST_CALL.findall(source) if route not in spec), []
        )

    def test_every_client_route_exists_in_contract(self) -> None:
        spec = _spec_operations() | _NATIVE_PROTOCOL_ROUTES
        missing = sorted(route for route in _client_routes() if route not in spec)
        self.assertEqual(
            missing,
            [],
            "client calls route(s) absent from contracts/openapi.json — a typo or "
            "a route removed from the server. Fix the client, or regenerate the "
            f"contract from the canonical monorepo. Offending: {missing}",
        )

    def test_every_model_request_declares_its_generated_response_type(self) -> None:
        source = (_CLIENT_PACKAGE / "_client_base.py").read_text()
        tree = ast.parse(source)
        mismatches: list[str] = []
        checked = 0
        for owner in (node for node in tree.body if isinstance(node, ast.ClassDef)):
            for method in (
                node for node in owner.body if isinstance(node, ast.FunctionDef)
            ):
                calls = [
                    call
                    for call in ast.walk(method)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "_model_request"
                    and call.args
                ]
                if not calls:
                    continue
                checked += 1
                declared = ast.unparse(method.returns) if method.returns else ""
                generated = ast.unparse(calls[0].args[0])
                if declared != generated:
                    mismatches.append(
                        f"{owner.name}.{method.name}: {declared or '<missing>'} != {generated}"
                    )
        self.assertGreater(checked, 20, "model-return audit became vacuous")
        self.assertEqual(
            mismatches,
            [],
            "high-level generated-model methods must declare exactly the model "
            f"they validate and return: {mismatches}",
        )

    def test_async_surface_awaits_every_generated_model_helper(self) -> None:
        base_tree = ast.parse((_CLIENT_PACKAGE / "_client_base.py").read_text())
        async_tree = ast.parse((_CLIENT_PACKAGE / "_async_client.py").read_text())
        async_methods = {
            owner.name: {
                method.name: method
                for method in owner.body
                if isinstance(method, ast.AsyncFunctionDef)
            }
            for owner in async_tree.body
            if isinstance(owner, ast.ClassDef)
        }
        counterparts = {
            "_BaseLbbClient": "AsyncLbbClient",
            "_GraphNamespace": "_AsyncGraphNamespace",
            "_FactsNamespace": "_AsyncFactsNamespace",
            "_OntologyNamespace": "_AsyncOntologyNamespace",
            "_OntologyStartersNamespace": "_AsyncOntologyStartersNamespace",
            "_QueryNamespace": "_AsyncQueryNamespace",
            "_SchemaNamespace": "_AsyncSchemaNamespace",
            "_EntityNamespace": "_AsyncEntityNamespace",
            "_NamedWorkflowsNamespace": "_AsyncNamedWorkflowsNamespace",
            "_EvalDatasetsNamespace": "_AsyncEvalDatasetsNamespace",
            "_EvalExamplesNamespace": "_AsyncEvalExamplesNamespace",
            "_EvalsNamespace": "_AsyncEvalsNamespace",
            "_WorkflowTestsNamespace": "_AsyncWorkflowTestsNamespace",
            "_ModelTrialsNamespace": "_AsyncModelTrialsNamespace",
            "_ModelSwitchesNamespace": "_AsyncModelSwitchesNamespace",
        }
        missing: list[str] = []
        mismatches: list[str] = []
        checked = 0
        for owner in (
            node
            for node in base_tree.body
            if isinstance(node, ast.ClassDef) and node.name in counterparts
        ):
            for method in (
                node for node in owner.body if isinstance(node, ast.FunctionDef)
            ):
                if not any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "_model_request"
                    for call in ast.walk(method)
                ):
                    continue
                checked += 1
                async_owner = counterparts[owner.name]
                async_method = async_methods.get(async_owner, {}).get(method.name)
                label = f"{owner.name}.{method.name}"
                if async_method is None:
                    missing.append(label)
                    continue
                declared = ast.unparse(method.returns) if method.returns else ""
                async_declared = (
                    ast.unparse(async_method.returns) if async_method.returns else ""
                )
                if async_declared != declared:
                    mismatches.append(f"{label}: {async_declared} != {declared}")
        self.assertGreater(checked, 30, "async generated-model audit became vacuous")
        self.assertEqual(missing, [], f"async helpers returned bare coroutines: {missing}")
        self.assertEqual(
            mismatches,
            [],
            f"async helpers must resolve to the same generated model: {mismatches}",
        )


if __name__ == "__main__":
    unittest.main()
