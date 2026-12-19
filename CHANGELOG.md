# Changelog

All notable changes to the `littlebigbrain` Python SDK are documented here.

## Unreleased

- Move a graph onto an LBB embedding model and back. `client.embeddings.set_model(model, provider="lbb", availability=...)` takes an open base (`base:<slug>`) or a trained embedder (`mdl_…`) and answers with `estimate` (GPU time, shown and never held); `client.embeddings.check(queries=..., max_graded=...)` runs the `retrieve` check of the move now building, `revert()` goes back within the 14-day burn-in (only changed texts are embedded again) and `finalize()` ends it. The generated models add `EmbeddingCheck`, `EmbeddingCheckRequest`, `EmbeddingMoveEstimate`, `EmbeddingAvailability` and `SearchSpace`, and the list response adds the burn-in fields. Every existing field and call is unchanged. The routes need a server with `LBB_EMBED_SERVING` on.

## 0.43.0 (2026-12-19)

- Read the review list by update time. `client.reviews.list(updated_since=..., updated_until=...)` (RFC 3339 or an aware `datetime`) keeps the items updated at or after `updated_since` and before
  `updated_until`, so a large inbox can be read in parallel ranges. The list is now one order over the whole inbox (newest
  update first, then by id), and the generated `ReviewItemList` adds the optional `total_count`: the items that match
  the filters on all pages. The cursor stays opaque. Every existing field and call is unchanged.
- Share a trained model with the whole workspace. `shares.set` takes `scope` `workspace` (the other environments of the
  account in this cell use the model, each on its own GPU and paid by that environment). Only an account session can set it:
  an environment API key gets `403 model_share_needs_session`. `shares.list` names `workspace` in `scopes_available` on a
  server with accounts, `shared()` also lists the models of other environments of the workspace (`source.environment` has the
  name and slug, `source.graph` is `null`) with `has_more`, and `not_served_because` can be `flag_off`. The generated types add
  `has_more` to `SharedModelListResponse`.
- Share a trained model with the environment. `client.models.shares.list()` lists the finished trained models of the
  graph with their scope (`graph` or `environment`), and `client.models.shares.set(model=..., scope=...)` sets it (pass
  `graph=` to name another graph than the client's). `client.models.shared()` lists the models other graphs shared with
  the environment, with the source and whether a GPU pod of the environment serves each one. The models add `ModelShare`,
  `ModelShareListResponse`, `ModelShareScope`, `ModelShareSource`, `ModelShareEnvironment`, `SharedModel`,
  `SharedModelListResponse` and the optional `ModelTrialCandidate.shared` (`None` on a model that is not shared). A
  shared model can be the environment's model of a use (`models.choices.put` without `workflow`) and a candidate of each
  job its config serves. New error codes: `model_share_invalid`, `model_share_unsupported`,
  `model_share_scope_unavailable`, `model_share_limit_reached`, `model_share_record_unsupported` and
  `model_share_contended`.
- One environment read lists every kind of workflow. `client.workflows.environment_triggered(include=["message_workflows",
  "activity_graph_runs"])` adds the message workflows and the activity graph runs of the same graphs to the page.
  The models add `WorkflowEnvironmentList.message_workflows` (`WorkflowEnvironmentInstance`: the `graph_id` and the
  `instance` as `GET /v1/workflows/instances` shows it) and `activity_graph_runs` (`WorkflowEnvironmentGraphRun`: the
  `graph_id` and the `run`). `limit` counts the rows of every kind together, and a server that does not know `include`
  leaves both arrays `None`. `WorkflowEnvironmentRun.cost_micro_usd` (the `last_run` of a row) is the run's model cost
  in millionths of a US dollar, `None` when its summary recorded no model usage. Every new field is optional and
  `None` on a record from before.
- Files, model checks and box experiments gain optional fields. The models add `FileArtifact` and
  `FileRecord.artifact` (the `artifact_role` and the `model_id`, `model_name`, `gpu_run_id` and `experiment_id` of a
  file LBB made for a trained model, a GPU run or an experiment; `derived` is `True` on one that the server told from the
  name of a file stored before the object existed), `FileCounts.by_state` and `by_category`,
  `ModelCheck.workflow` and `run_id`, `ModelThreshold.open_items`, `EvalBoxExperiment.status` (`empty`, `running`,
  `failed` or `done`, or any other string from a newer server) with `active_runs`, `EvalBoxRun.run_id`,
  `EvalRunModel.dataset_use` and `ModelTrialListResponse.next_after`. `ModelCallCheckSampleRequest` and
  `ModelCallCheckSampleResponse` model `POST /v1/models/calls/check-sample`, which queues judge checks for a sample
  of recent calls. The new list filters (`category`, `state`, `model`, `dataset`) are query parameters of the HTTP
  routes. Every new field is optional and `None` on a record from before.
- Run results say why an input has no value or failed. `WorkflowRunInput` and `WorkflowRunResult` carry an optional
  `reason` (`WorkflowRunReason`: `code`, `label`, `detail`, `source`); `WorkflowRunResultRunCounts` carries
  `cause_groups` (`WorkflowRunCauseGroup`, the reasons of every input grouped by code, the largest first).
  `WorkflowRunSummary` and `WorkflowEnvironmentRun` (`last_run`) carry `result_counts` (`WorkflowRunResultTotals`) and
  `top_cause` when the run recorded results. `WorkflowRunDetail` carries `prev_run_id` and `next_run_id`, and a call
  row `input_label`. Every new field is optional and `None` on a record from before.

## 0.42.0 (2026-12-15)

- GPU sandboxes on the sync and async clients. `sandboxes.gpu(gpu=, max_eur=, network_mode="supplier_open")` makes a
  sandbox with the template `lbb/python-gpu`, requires the cap and the consent before it sends anything, sends an
  idempotency key and waits until the sandbox runs (`on_progress`, `max_wait_ms`, `poll_ms`).
  `sandboxes.gpu_options()` reads `GET /v1/sandboxes/gpu-options`. `create` and `scoped` take `limits={"gpu": ...}`,
  `region`, `max_eur` and `network_mode`, and `handle.wait_running()` waits for a start. A record shows `backend`,
  `gpu`, `region`, `price`, `network_mode`, `resumable`, `status_detail` and `cost.so_far`/`cost.max`. Every existing
  call is unchanged.
- New errors in `lbb.sandboxes`, each an `LbbError` with a `next_step`: `SandboxGpuNotEnabledError`,
  `SandboxGpuBusyError`, `SandboxCapacityUnavailableError` and `SandboxEgressNotAvailableError` (for a create with a
  GPU), `SandboxResumeNotSupportedError`, and `SandboxStartError` (a start that ends badly or takes too long).
  `SandboxBalanceError.scope` is `"cap"` for a GPU create. `sandboxes.run` raises `TypeError` for a GPU.

## 0.41.0 (2026-12-13)

- Compare models in one graph on both sync and async clients. `client.evals` adds `model_table`,
  `model_diff`, `model_seeds`, `model_progress`, `model_best` and `model_effects`.
  `model_table_pages` iterates pages with the same arguments as `model_table`.
  `supports_model_comparison()` checks for `model_comparison_reads_v1`. The new
  `lbb.model_comparison` types keep `scored` and `reported` columns separate and expose the
  server's intervals, verdicts, warnings and `scan`. Check `scan.complete` for partial results.
- `model_progress`, `model_best` and `model_effects` accept `direction="lower"` or `"higher"`
  (or `EvalCompareDirection`) for one exact `reported` column key from the table. Omitting it still
  favors higher values. `supports_model_comparison_direction()` checks for comparison reads and
  `model_comparison_direction_v1`. Explicit calls require both capabilities and raise `ValueError`
  if the server fails to confirm the direction or ranks a different column, even on empty or partial
  results.
- `client.evals.examples.measurements` reads grouped measurements over completed examples in
  a live dataset. `measurements_all` collects all pages at one commit; `measurements_csv` returns
  CSV in `csv`. All three require `evals_measurements_v1`. `lbb.EvalMeasurements` reports omissions
  in `account` and `complete`.
- `client.evals.versions.create` previews an examples dataset version with `dry_run=True` (splits,
  leak checks, rights and exclusions) or queues an idempotent build. Use `list`, `get`, `wait`,
  `pages` and `rows` to follow the build and read the frozen data.
- `versions.create(dataset, name, **versions.pin_of(preview))` pins `expected_commit_seq`,
  `expected_graph_epoch` and `expected_profile_rev` together. The client rejects partial pins and
  requires `dataset_versions_pin_v1` for pinned builds. A stale pin on a new build returns 409.
  Retry with the same idempotency key and pin to recover the original version. Rights are checked
  again at build time.
- `client.evals.rights` adds `draft`, `get_draft` and `check` for dataset, item and version rights.
  Prohibitions such as “do not train” apply immediately to a dataset or File and its derivatives;
  permissions remain drafts. Generated models also cover `assets` on example saves and the `saving`
  state of a save in parts.
- `client.files.upload_url` requests a signed PUT URL. `lbb.FileUploadUrl` omits it from `repr`;
  `lbb.redact_upload_url` hides its token. `client.evals.examples.import_examples` previews or imports
  up to 500 items per call from Files, archives, datasets, COCO or JSON Lines. Follow `next_offset`
  for larger sources except `files`.

## 0.40.0 (2026-12-12)

- Numbers a caller states of a model, and a backfill of models, through two new methods of `client.evals` (the
  async client awaits each). `report_model_results(model_id, results)` (`POST /v1/evals/models/results`) takes 1 to
  200 results of a test that ran outside LBB, `{"test": ..., "scorer": ..., "label": ..., "value": ...}` and the
  optional `ci`, `n_unit`, `vs`, `test_settings`, `source` and `notes`, and answers a
  `models.EvalModelResultsReceipt` (`accepted`, `updated`, `unchanged`, `total`). A reported result is never one LBB
  scored: the model shows it in `reported_results` with `kind` `"reported"`. The same result again changes nothing
  and another number replaces it, so the client retries the call when the connection fails. `import_models(*,
  dry_run, datasets=None, models=None, results=None)` (`POST /v1/evals/models/import`) brings described datasets,
  models that ran outside LBB and results in one call and answers a `models.EvalModelImportReport`. `dry_run` has no
  default: `True` writes nothing and reports; `False` checks everything first and writes nothing when any item is
  refused. It is safe to send again, so the client retries it. The `datasets` of `start_external_model` (and of
  `start_run`) take `{"described": {"name": ..., "version": ...}, "role": ...}` for data that is not in LBB, in
  place of `dataset` (exactly one of the two); the error codes are `described_dataset_not_trainable` (400) and
  `described_dataset_conflict` (409). `ModelRun.report_results(results)` (and the async twin) journals each batch
  of at most 200 under the new call name `results` before it sends it; `lbb.sync_model_journal` replays it. The
  journal format stays `lbb-model-journal/1`, because a new call name is additive: an older SDK stops at a
  `results` line with `unknown call`. The routes need a server that has them: an older server answers 404.

- A model that ran outside LBB is a model. A training on any GPU (a rented pod, a laptop, a cluster) logs into
  LBB through five new methods of `client.evals` (the async client awaits each): `start_external_model(name, ...)`
  (`POST /v1/evals/models/external`: the same name is the same model, it takes an `idempotency_key` that the client
  makes when you pass none, and the answer is a `models.EvalModel` with `source` `"external"`),
  `update_external_model(model_id, ...)` (params, tags, notes, outputs, figures and step; a call with no argument is
  a heartbeat), `finish_external_model(model_id, status, ...)` (`done`, `failed` or `stopped`, with figures, cost and
  outputs), `log_model_metrics(model_id, points)` (up to 1,000 step-keyed points; a point sent twice is kept once;
  the answer is a `models.EvalModelMetricsReceipt`) and `note_model(model_id, ...)` (hypothesis, decision `keep`,
  `drop` or `park`, tags and notes). The last four are safe to send again, so the client retries them when the
  connection fails. A parameter that is logged with another value is `LbbError` 409 `param_conflict`; a name that a
  trained model holds is 409 `model_source_conflict`; a call to a model that has ended is 409 `model_finished`; more
  than 1,000 points in a call is 400 `metric_points_limit`. The status of a model in `EvalModel` can now be a value
  that a newer server adds (`models.EvalModelStatusOrStr`). The routes need a server that has them: an older server
  answers 404.
- `client.evals.start_run(name, journal_dir=None, **fields)` returns a `lbb.ModelRun` (`await
  client.evals.start_run(...)` returns a `lbb.AsyncModelRun`) that logs such a model from a script: `log(values,
  step, context=None)` buffers metric points and sends them in batches of at most 1,000 (or at `flush()` and
  `finish()`), and `log_params`, `log_tags`, `log_output(kind, sha256, uri=None)`, `note`, `heartbeat` and
  `finish(status, figures=None, cost=None, outputs=None)` send the other calls. As a context manager it finishes the
  model `done` on a clean exit, `stopped` on Ctrl-C and `failed` on any other exception, which it raises again. A
  metric name that is not `[a-z0-9_./-]` or a value that is not finite raises `ValueError` before anything is
  written. Every call goes into a journal file before it is sent (`.lbb/models/<name>.jsonl` under the working
  directory, format `lbb-model-journal/1`: a header line, then one line per call with `seq`, `at`, `call` and
  `body`). When LBB cannot be reached (the connection fails, a call times out, or LBB answers 5xx, 408 or 429 after
  the client's retries) the run goes `offline` and only journals; an answer of 4xx is raised as `LbbError`.
  `lbb.sync_model_journal(client, path)` (`sync_model_journal_async` for the async client) sends a journal in order,
  starting with its `start`, keeps a cursor file next to it (`<name>.cursor`, the last `seq` sent), stops at the first
  failure and returns `{"sent": ..., "skipped": ..., "failed": [{"seq": ..., "error": ...}]}`. A replay is safe: the
  server keeps each metric point once. The format is plain text with its version in the header, so other tools and SDKs can read a journal.

- `client.evals.train_model` takes `evaluate`, a list of `{"dataset": ..., "experiment": ...}` (`experiment` is
  optional): the datasets the final weights predict on in the same pod, each becoming an arm of a box experiment. It
  also takes `idempotency_key`, as `cancel_model` and `continue_model` do (the client makes a key when you pass none).
  The async client takes the same. `estimate_model` and `continue_model` take no `evaluate`, because the routes do not:
  an estimate has no limits and no evaluations, and a continue keeps the datasets, recipe, base and params of the
  model it continues. The docstrings say so.

- The money of a GPU run names its currency. `eur_per_hour`, `max_eur`, `reserved_eur` and
  `charged_eur` hold an amount of the currency of the account's prepaid balance (`eur` with
  VAT, `usd` before tax), so on a USD account they are dollars. Each has a twin of the new model
  `models.Money` (`amount`, `currency`; `models.MoneyCurrency` is `eur` or `usd`, and a currency that a
  newer server adds stays a plain `str`): `price.per_hour` of a GPU, `quote.per_hour`, `max_cost` of an
  estimate, of a run (`EvalBoxRun`, `EvalModelRun`) and of a row of `client.compute.runs`, and
  `reserved` and `charged` of a run. The old fields keep their numbers. The twins are `None` when an
  older server, or a reply that could not read the currency in time, leaves them out.
  `details["currency"]` of a GPU `402 balance_insufficient` names the currency too.

- `client.evals.datasets.summary(dataset_id)` reads a dataset's counts without its items
  (`GET /v1/evals/datasets/summary`, `EvalDatasetSummary`). A `boxes` dataset in the graph
  answers `item_count`, `status` (`todo`, `done`, `skipped`), `boxes` and `labels` (`label`,
  `boxes`; the most boxes first, at most 200) from two aggregate reads. Any other dataset
  answers `id`, `kind` and `item_count`, and the other fields are `None`. A kind that a newer
  server adds does not fail the read. The route needs a server that has it: an older server
  answers 404.

- `client.compute.runs(task=None, status=None, graph_id=None, since=None, until=None, limit=None,
  cursor=None)` reads every GPU run of the environment (`GET /v1/compute/runs`,
  `ComputeRunList`): arms that run a model and training runs, with their graph, status, GPU,
  times, hold, charge and, for a failed run, the last error line of its log.
  `client.compute.all_runs(...)` follows `next_cursor` (`async for` on the async client).
  `status="live"` answers at once with the run that goes now. The route needs a server that has
  it: an older server answers 404. A status, reason or unit that a newer server adds does not
  fail a page.

- A model in a response keeps a field that a newer server adds. This holds for a trial's
  candidate, a switch, the trial options, a model choice, an experiment arm and a workflow
  test. These fields are now `ModelTrialModelRead`, a subclass of `ModelTrialModel` that
  allows extra fields, so one newer model no longer fails a whole page. A request still
  takes `ModelTrialModel`, which refuses unknown fields. No code needs a change.
- Any `boxes` dataset can run a model on a GPU and train one. A dataset no longer needs
  `public=True`, and `estimate()` and `add_run()` no longer answer 403
  `run_data_not_allowed` for a dataset that was not created `public`. The `public` field
  stays on a dataset as a note and changes no rule. No code needs a change.

- Examples datasets. A dataset of kind `examples` holds small sets of named slots (an
  image, a page, a text, a pair of answers) with annotations on them, under a task
  profile. A server that has them off answers `LbbError` 409 `examples_not_enabled` to
  every call below.
- New namespace `client.evals.examples` (sync and async): `save` (up to 50 examples in
  one commit; `via="mcp"` for an agent), `list` and `all` (filters `status`, `split`,
  `label`, `queue` and `resolved`), `get` (with `as_of_commit_seq`), `history`, `delete`,
  `judge` (one rater's judgments; `rater=` names the rater) and `adjudicate` (`pick=`
  settles items as the owner). Each write sends an idempotency key unless you pass one.
  A refused save raises `LbbError` 400 `example_invalid`; `details` lists each reason as
  `{example, annotation, path, message, code}`. Other codes: 409 `example_rev_mismatch`
  (a stale `expected_rev`), 409 `rater_twice`.
- `client.evals.datasets.create(..., kind="examples", template=..., profile=..., origin=...)`
  makes an examples dataset from a template (`vision.measure`, `pref.pairs`) or a profile.
  New `datasets.update_profile(dataset_id, profile, expected_rev)` replaces the profile
  (409 `example_rev_mismatch` or `profile_in_use` when it cannot). New
  `datasets.report(dataset_id)` answers counts, queues, rater agreement and labels.
- `datasets.get` and `datasets.create` answer an `EvalExamplesDataset` for an examples
  dataset. It is a `models.EvalDataset` with `profile`, `profile_rev`, `origin` and
  `counts`. A `values` or `boxes` dataset answers a `models.EvalDataset` as before, and
  `datasets.list` and `datasets.all` are unchanged.
- The answer types of these routes (`EvalExampleRead`, `EvalExampleList`,
  `EvalExamplesSaved`, `EvalExamplesReport`, `EvalExamplesDataset` and the rest) are
  written by hand until the contract has them. Import them from `lbb`. They accept fields
  and enum values a newer server adds. They keep the names of the server types, so they
  move into `lbb.models` without a rename.

## 0.39.0 (2026-12-07)

- The legacy BM25 engine is removed. `suggest_dataset` and its route
  `GET /v1/models/suggest-dataset` are gone. The models `FullText*`,
  `SearchSuggest*`, `SearchSuggestion`, `SuggestContext`, `SuggestedQuery`,
  `SuggestReason`, `SuggestDatasetResponse`, `VocabExportResponse`, `SearchOrder`
  and `SearchOrderBy` are removed, with the `bm25` fields of legacy search
  options, weights, explain, coverage and index lineage, `tokenizer`,
  `suggested_queries`, `GraphWarmCache*.full_text*` and the `bm25` read family.
  The trainer kinds `suggest_ranker` and `calibration` are retired: a new tick,
  job or configuration that names them answers 400. Recorded runs and serving
  defaults stay readable.

- `reason_activity` and the worker's `lbb_activities(client).reason` take `images=`:
  files of the graph that the model reads before the prompt, as SHA-256 strings,
  `{"file_sha256": ...}` mappings or `models.ReasonImage` (1 to 20 PNG, JPEG, WebP or
  GIF files, at most 5 MiB each and 24 MiB together). An empty list sends nothing. The
  model that runs the call (`model=`, else its workflow's) must take images, as the
  Claude models do: `LbbError` 400 `model_no_image_input` otherwise. Other refusals: 404 `file_not_found` (the graph
  does not hold the file), 400 `image_unsupported`, 400 `image_too_large`. The images
  are part of the effect's request: the same `effect_id` with other images fails with
  409 `activity_effect_conflict`. New model `models.ReasonImage`. An older server
  refuses the field, so send it only when a call has images.
- `lbb_activities(client).reason` and `reason_activity` (sync and async) take `model=`:
  that one call runs the model in place of the model choice of its workflow. It is a model
  id of the `extract` use's options (`GET /v1/models/choices?use=extract`). The call is
  metered, budgeted and logged as any other call. The model is part of the request an
  `effect_id` keeps, so give a second call on another model its own `effect_id`. A model
  the use cannot run raises `LbbError` 400 `model_choice_unsupported`; one the server has
  no key or price for, 409 `model_choice_unavailable`. Needs a server with the field; an
  older one answers 400. A call without `model` is sent as before.

- A workflow delete asks about open review items. `workflows.named.delete` and
  `delete_triggered_workflow` take `open_review_items=`: `"withdraw"` (a background
  job withdraws them; the answer has `open_review_items.job_id`) or `"keep"`. A
  workflow with open live review items refuses a delete without it: `LbbError` 409
  `workflow_has_open_review_items`, with `details["open"]` or
  `details["open_at_least"]`. A kept `value` item commits as the one workflow that
  owns its property then. `ReviewItem.accept_blocked` (`reason` `no_owner` or
  `two_owners`, and `property`) says when an accept raises 409
  `review_property_not_owned`.

- A commit that the server still runs after about 25 seconds answers `429
  commit_in_progress`, and the client waits for it. It sends the same request with the
  same `Idempotency-Key` after `Retry-After` plus a little jitter, until the commit
  answers (a replay, with `replayed: true`). These waits spend neither `max_retries`
  nor `retry_budget_ms`. The new option `commit_wait_ms` (client argument and
  `options=` of one call, default 600000) bounds them: at the bound the call raises the
  `LbbError` with `code` `commit_in_progress` and `retryable` true. `on_retry` reports
  each wait with `error_code="commit_in_progress"`. `RawLbbResponse.attempts` now
  counts every request the client sent. No code needs a change.

- **Removed: PostgreSQL CDC** (breaking). Little Big Brain no longer offers change data
  capture. Gone are the `cdc_*` methods of `client.integrations` (`cdc_overview`,
  `cdc_discovery`, `cdc_discover`, `cdc_review_discovery`, `cdc_approve_discovery`,
  `cdc_cancel_discovery`, `cdc_status`, `cdc_mute_alerts`, `cdc_control`), the
  `IntegrationCdc*` types of `lbb.integrations` and the `Cdc*` models. The server
  routes are gone. Remove the calls; there is no replacement method. The feature value
  `cdc_plan` stays in `ModelActivityFeature` for stored rows. Nothing records it now.

- `model_budget()` answers `money`: how to show the model amounts in the currency of the
  account (`currency`, `micros_per_usd`, `markup_percent`, `basis`: `contract`, `offer` or
  `usd`). For display only: the budget and the spend stay in millionths of a US dollar of
  base cost. It is absent when the account cannot be read: show US dollars. No code needs a
  change.
- `client.workflows.named.list(observed_writes=True)`, `named.all(...)` and
  `client.workflows.environment_triggered(observed_writes=True)` add
  `observed_writes` to your worker's workflows (`WorkflowObservedWrites`): the
  classes their commits added instances of, tied by the step effect id that
  `write_owned` sends. A workflow without it is unknown, not one that wrote
  nothing.
- `client.workflows.environment_triggered(cursor=None, limit=None)` reads every
  workflow with a trigger of the environment's graphs, one page over many graphs
  (`WorkflowEnvironmentList`): each row has its graph, triggers, owned outputs,
  status and newest run, and `unread` names the graphs that could not be read.
- The model call list (`calls(...)`) takes `outcome=` (`"failed"` or `"ok"`) and
  `workflow=`.
- A workflow run that ended `failed`, `retried` or `budget` has `recovery` once a
  later run completed the same work (`WorkflowRunRecovery`: `run`, `ended_at_ms`,
  `coverage` of `proven`, `caught_up` or `unknown`). A run read on its own has
  `writes` (`WorkflowRunWrites`: `commits`, `review_items`, `proposals_written`).
  An absent count is not known.
- A triggered or named workflow's `status` has `blocked`: what stops it now
  (`TriggeredWorkflowBlock`, with `reason`, `message` and, for a spent budget,
  `budget`), or `None` while nothing stops it.
- Sandboxes have a network switch, on or off. `sandboxes.create`, `scoped`, `run` and
  `templates.create` take `network=` (bool). `True`: HTTPS (port 443) to any public
  host name through the proxy of the host, for programs that honor `HTTPS_PROXY`;
  private, loopback, link-local and internal addresses stay blocked. `False`: no
  network. Left out, the template decides, and a template that does not say gets the
  default of the server (on where the server gives network by default, off otherwise). `Sandbox.network` and `SandboxTemplate.network`
  (absent for a template that never set it) show the choice, and a sandbox keeps what
  it got. An owner or an admin can switch network off for the environment: every create
  that does not pass `network=False` itself then raises `LbbError` 409
  `sandbox_network_disabled`. Pass `network=False` or ask an owner. A template that was
  saved with a retired network policy raises 409 `sandbox_template_network_unset` on a
  create that does not pass `network`: pass it, or save the template again with `network`.
  A create can also
  raise 409 `sandbox_egress_not_available` (the server cannot give network at all) and
  the retryable 503 `sandbox_capacity_unavailable`. Nothing is made then. The
  allow-list of hosts is gone as a customer concept: `SandboxTemplateEgress`, the
  template `egress` field and the codes `sandbox_egress_invalid` and
  `sandbox_egress_policy_not_found` are removed from the models (the field was in the API
  of the server, and no route let a customer write a policy for it, so no customer holds a list). `Sandbox.egress` stays for a sandbox that already holds an old
  list. `ctx.sandboxes.run` of a workflow worker takes `network=` too. A sandbox of a
  template with no `network` has network only where the server gives network by default.
  A code that does not need network changes nothing.

- A workflow step's value has its object keys in sorted order on the live run, as on a
  replay: `ctx.step` returns what the turn record saves. Code that serializes a step's value,
  such as a prompt built from it, now builds the same text in the run and in each replay.
  Before, an agent `decide` that repeated after a storage failure could get a permanent
  `409 activity_effect_conflict`. No code needs a change.

- Sandboxes are paid from the prepaid balance, separate from the plan. A `create`, `run`,
  `scoped` or `resume` that the balance cannot cover now raises
  `lbb.sandboxes.SandboxBalanceError` (`402 balance_insufficient`, still an `LbbError`) with
  `balance`, `required`, `shortfall`, `currency` (`eur` or `usd`) and `top_up_url`, the
  console page to top up. A retrieve of a sandbox has `cost.customer` (`currency`,
  `settled_nano`, `open_nano`): the price in the currency of the balance, in nano-units.
  The other `cost` amounts are the operator's cost in US dollars, not the price.

- GPU runs: an arm of a box experiment may run a model on a rented GPU.
  `client.compute.gpus()` lists the GPU types with the live price and the stock;
  `client.evals.run_models()` lists the models an operator allows;
  `client.evals.experiments.boxes.estimate(dataset, model=, gpu=, region=)` gives the
  seconds, a quote that holds its price for 5 minutes and `max_eur`;
  `add_run(id, name, model=, gpu=, region=, max_eur=, max_minutes=)` adds the arm
  (`402 balance_insufficient`, `403 run_plan_unavailable`, `403 run_data_not_allowed`,
  `409 run_in_progress`, `409 run_gpu_unavailable`); `logs(id, arm, cursor=)` reads its
  log; `cancel_arm(id, arm)` stops it. An arm has `status`, `reason` and `run`, and its
  `predictions` is `None` until the run is `done`. A dataset takes `public=True` at
  the create: only a public dataset runs.

## 0.38.0 (2026-11-29)


- `client.evals.datasets.set_labels(id, labels, rename=)` sets a `boxes` dataset's
  labels: the full new ordered list, and `rename` (old to new). A label has an id that
  does not change (`install.label_ids`), so a rename, a reorder or a new label is one
  graph commit that rewrites no box, and no box experiment arm changes its scores. A
  label in use cannot be removed (`409 eval_dataset_label_in_use`). The COCO export
  numbers its categories by these ids, and an arm has `categories`.

- `client.evals.experiments.boxes.verdict(id, arm=, item=, n=, verdict=, fix=)`
  gives a verdict to one prediction of an arm; `verdicts(id, ...)` and
  `all_verdicts(id)` read them, as of an earlier commit with `as_of_commit_seq`;
  `predictions(id, arm=, item=)` lists an arm's predictions on one image with
  their place `n`. A report's scores carry `right_below_threshold`.

- A `boxes` dataset keeps its items in the graph. `client.evals.datasets.get(id,
  limit=, cursor=)` reads one page and `next_cursor`; `all_items(id)` reads every
  item; `item(id, name=|file=, as_of_commit_seq=)` reads one item, as an earlier
  save left it. `add_items` answers the items as sent and `commit_seq`.
  `files.list(dataset=)` lists a dataset's images with their item's status and
  box count, and `files.datasets(sha256)` lists the datasets that hold a file.

## 0.37.0 (2026-11-29)

- `client.evals.datasets.coco(id)` reads a `boxes` dataset in the COCO object
  detection format (`GET /v1/evals/datasets/coco`).
- `client.evals.datasets.download(id, directory, only_done=False)` writes a
  `boxes` dataset to a folder: `annotations.json` (COCO), `items.jsonl` and
  the images under `images/`. Image file names keep only `A-Z a-z 0-9 . _ -`.

- `WorkflowWorker` requests a 60-second claim wait by default. Set
  `claim_wait_ms` to change it; `run_once` still defaults to an immediate
  claim. An old server's specific wait-limit refusal triggers one 10-second
  claim, adding a rejected request per old-node cycle; deploy servers first
  to avoid those rejections. On stop, an in-flight claim is allowed to answer
  before draining. A claim with a wait carries its own request timeout, the
  wait plus 15 seconds, so a client `timeout` shorter than the wait no longer
  ends an idle claim early.

- `claim_environment_turn` accepts `wait_ms` up to 60000 (a server without the
  60-second environment claim accepts 10000 and answers 400 above it). A claim
  with a wait carries its own request timeout, the wait plus 15 seconds, as the
  worker's claim does. The server ends the wait when the client disconnects.

- `Sandbox` has the optional `machine` (`SandboxMachine`), and only a retrieve shows it, once
  the latest run has ended. It says how the run ended (`end_reason`, a `SandboxRunEnd`: `stop`,
  `deadline`, `exit`, `killed`, `oom`, `crashed`, `host_restart`, `destroy`, `cell_silent` or
  `unknown`), the billed time of the run (`billed_ms`), and what the host measured of the VM
  from its cgroup, never from the guest: `cpu_time_ms`, `peak_memory_bytes` and
  `memory_limit_bytes` (bytes), `oom_kills`, `exit_code` and `exit_signal`. `oom` is a run that
  the kernel of the host killed because the VM met its memory limit. A figure that the host did
  not measure is `None`, so read a figure only when it is there. The `SandboxRunEnd` enum
  rejects a word it does not know, so update the SDK when the contract adds one. No code needs
  a change.

## 0.36.0 (2026-11-24)

- `client.erasures` (sync and async): `preview`, `erase`, `get` and `list` for `/v1/erasures`, the subject erasure of a graph (GDPR). `erase` sends an `Idempotency-Key`; pass `idempotency_key` to make a rerun answer the first erasure. Typed models: `Erasure`, `ErasurePreview`, `ErasureList`, `ErasureCreateRequest`, `ErasureFollowRule`, `ErasureStatus`.

- Sync and async `client.sandboxes` calls use the environment, including templates, lifecycle, commands and workspace files. `import_file` and template entries accept `source_graph`. `keep` takes the destination `graph`.

- `Sandbox.usage` is measured on a retrieve, from the receipts of the sandbox, in the same
  billed seconds as its `cost`. `SandboxUsage` has the optional `state` (`SandboxUsageState`:
  `measured`, `not_read` or `unknown`) and the exact figures `intervals`, `billed_ms`,
  `elapsed_ms`, `memory_mib_seconds` and `disk_mib_seconds` (`None` when absent). A create, a
  list and every other answer have `state` `not_read`, and a retrieve that cannot measure has
  `unknown`: in both the counters are 0 and say nothing, so read them only when `state` is
  `measured`. The GiB figures are the MiB-seconds divided by 1,024 and rounded up once.
  `Sandbox` has the optional times in milliseconds `created_ms`, `expires_at_ms` and
  `auto_stop_at_ms`, and a retrieve adds the times of the latest run (`started_ms`,
  `ready_ms`, `ended_ms`) and `create_to_ready_ms`. `SandboxCommand` has the optional
  `created_ms`, `started_ms`, `ended_ms` and `duration_ms`. No code needs a change.

- `SandboxTemplate` and `SandboxTemplateCreateRequest` have the optional `egress`
  (`SandboxTemplateEgress`, one field, `policy`): the name of a network policy of the
  environment. `Sandbox` has the optional `egress` (`SandboxEgress`: `policy`, `hosts`
  and `limits`), the rules the sandbox was made with. Both are `None` when absent. No
  server enforces a network policy yet, so a create from a template that names one
  answers `409 sandbox_egress_not_available` and makes nothing. A template save or a
  create can also answer `404 sandbox_egress_policy_not_found` and
  `400 sandbox_egress_invalid`. The client has no argument for `egress` yet. No code
  needs a change.

- `Sandbox` has the optional `cost` (`settled_micro_usd`, `estimate_micro_usd`,
  `open_micro_usd`; `None` when absent), and only a retrieve shows it.
  `SandboxStatusReason` has a new member, `budget`: the server stopped the sandbox
  because its environment spent its monthly sandbox budget. The models of
  `GET /v1/sandboxes/budget` (`SandboxBudgetResponse`) exist, with no client method
  yet. A create, a resume and a command create can answer
  `429 sandbox_budget_exceeded`, which is not retryable (`retryable: false`); the
  error has `limit_source`, `retry_at` and `retry_at_ms`. Handle a reason you do not
  know. No code needs a change.

- `ModelActivityFeature` (`GET /v1/models/activity`) has a new member,
  `cdc_plan`: the model calls of a CDC source's setup plan (the SaaS API reports
  them once its release reports the label). Handle a feature you do not know.

- `client.workflows.claim_environment_turn(request)` claims one turn from any
  graph of the environment (`POST /v1/workflows/environment/turns/claim`), through
  the environment's ready index, and `client.workflows.environment_summary()`
  reads what the environment's graphs have waiting (`GET
  /v1/workflows/environment/summary`); both on `AsyncLbbClient` as coroutines. The
  claim answers a `claim` of `None` or the graph (`graph_id`, `branch_id`,
  `graph_epoch`) with the `task`; the turn calls go to that graph's routes. A 404
  means the server or the environment does not offer it: use the per-graph
  claim. It is not retried. Needs the environment key or a console session. The
  server offers it from a later release, behind a flag.

- `client.sandboxes.handle(record)` (and on `AsyncLbbClient`, as a plain call)
  gives the handle of a sandbox that exists, from its record (the answer of
  `retrieve`), with no request: files, commands and the life of the sandbox are
  on it. `sb.files.read_text(path)` reads a file as UTF-8 text (a coroutine on
  the async handle). Both match the TypeScript SDK's `sandboxes.handle` and
  `files.readText`. No name changed and the wire is the same.
- `Sandbox` has the optional `status_message` (`None` when absent). A sandbox
  whose start failed because a file of its template could not be copied in
  (`start_error`) names the file by its SHA-256 and the path it was to go to. No
  code needs a change.
- `FileOrigin` has the optional `sandbox` (`sbx_`, `None` when absent).
  `workflow`, `run` and `step` stay required strings. A file kept from a
  sandbox workspace (`POST /v1/files?source_sandbox=&source_path=`, from a later
  release of the server with the sandbox feature on) has empty `workflow`,
  `run` and `step` and an `origin.sandbox`. A file a workflow run wrote has the
  three and no `sandbox`, as before. No code needs a change: a client that
  requires the three fields reads every record.
- A step that meets `429 model_budget_exceeded` waits for the reset the same way
  as one that meets `429 workflow_budget_exceeded`. The server produces the new
  code for the environment's model budget from a later release. Handle both.
- `daily_activity(month, only_graph=..., only_namespace=...)` and
  `daily_activity_model(...)` read the queries and the facts written of the
  environment per day and per graph (`GET /v1/activity/daily`). The answer says
  `recording` (`False` when the server does not record daily counts, so empty
  rows are not a quiet month). `recording` is `None` in the answer of an older
  server: not known.
- `endpoint_hint` is set for the codes `environment_endpoint_required` and
  `environment_endpoint_mismatch`, as it is for `stack_endpoint_required` and
  `stack_endpoint_mismatch`. A server may send either code.
- Retry waits treat `Retry-After` (and the body `retry_after_seconds` hint) as a
  floor and add bounded jitter above it, `uniform(ra, 2 * ra)` up to 60 s. Clients
  no longer retry in lockstep after a constant `Retry-After: 1`. Attempt limits
  are unchanged.
- `lbb.workflows.WorkflowWorker` waits when LBB itself is unavailable or busy, and counts
  no attempt. An LBB outage no longer uses up a turn's attempts and blocks
  its instance. A handler error that is, or is raised `from`, an
  `LbbError` of status 429, 502, 503 or 504 (or code `server_busy`,
  `storage_degraded`) fails the turn with `retry_at_ms`. So does a request
  to LBB that timed out or got no connection: the client now marks such an
  error after its retries. The waits start at 5 s and double to 5 min, with
  jitter, and honor `Retry-After`. After `lbb_wait_budget_ms` of waits for a
  turn (default one day; `0` turns them off), its failures count attempts
  again. A `WorkflowError` never waits.
- `client.sandboxes` and `async_client.sandboxes` run code in an isolated
  sandbox with no network (the server feature `LBB_SANDBOX_BACKEND`, off by
  default). `run(code=..., input=...)` makes a sandbox, runs
  `run(input, config)` and destroys the sandbox, and answers a
  `SandboxRunResult` (`result`, `ok`, `status`, `exit_code`, `command`,
  `sandbox`; `from lbb.sandboxes import SandboxRunResult`). `run(template=..., input=...)` uses a saved template
  (`sandboxes.templates.create`). `scoped(spec)` (`with`, or `async with` on the
  async client) and `create(spec)` give a handle with `files`, `commands`, `run`,
  `stop`, `resume`, `update` and `delete`. Every call that runs code sends an
  `Idempotency-Key` (yours, or one the SDK makes), so a retry never runs the code
  twice. A one-call run whose VM the host lost goes again under the next key, at
  most `lost_retries` times (0 to 2; 2 by default and the most). `lbb.sandboxes.SandboxWaitError`
  is raised for a run that outlives `max_wait_ms` (per attempt). The reads of that wait carry
  the `options` of the call. An empty `idempotency_key` is no key. Level 4
  (`ctx.sandboxes`) and the keep as a File come later.
- `model_budget(month)` and `model_budget_model(month)` read the environment's
  monthly model budget: the limit, what the month spent and what is left, the
  state against the warning line, and the spend by feature, model and day
  (`GET /v1/models/budget`).
- Daily activity rows carry `workflow_runs`: new units of workflow work that day
  (a run started, or a turn accepted for an instance). A retry counts nothing,
  and an instance start is not counted. It reads as 0 from an older server.
- `model_budget` says who pays for the environment's model usage
  (`budget.plan`: `we_pay`, `customer_pays` or `unknown`) and the plan
  allowance (`budget.plan_allowance_micro_usd`). `budget.limit_source` can be
  `plan`: where LBB pays, the allowance is the limit.
- `catalog.search(q, namespace_id=..., limit=...)` searches the graphs and namespaces of the
  environment by name (`GET /v1/catalog/search`). Rows are ordered exact, prefix, substring,
  and each was checked against its head. `more_graphs` and `more_namespaces` say that more
  rows may exist. The server answers `403 graph_catalog_disabled` until its operator turns
  the graph catalog reader on, and `503 graph_catalog_unavailable` (retry) for an
  environment whose catalog is not yet verified.
- An embedding status can have `paused` (`reason`, `resumes_at`,
  `resumes_at_ms`): it builds no new vectors because the environment's monthly
  model budget is spent, and it goes on by itself. A search with a text that must
  be embedded can answer `429 model_budget_exceeded`.
- `EvalResults` has the optional `ran`, `partial` and `skipped_by`, and
  `EvalVerdictDetail` the optional `skip_reason` (`model_budget`, `run_time`,
  `daily_eval_budget`, `no_rewriter`, `not_asked`). `EvalScorePoint` has the
  optional `partial`, `ran` and `total`. A run that skipped goldens is partial,
  and on a partial run `regression` speaks only for the goldens that ran: read
  `regression: false` with `partial: true` as "no regression among the goldens
  that ran", never as a pass. A result stored before these fields has no `ran`;
  the server serves it with `ran` as `total - skipped`. The server produces the
  fields from a later release. Show `ran` of `total` for a partial run.

## 0.35.0 (2026-11-07)

- Add sync and async `sparql_namespace` and `sparql_namespace_model` for
  `POST /v1/query/namespace`. Query up to 256 ready graphs in a customer
  namespace, including descendants by default, with RDF set-union reads,
  `GRAPH` provenance, complete coverage and exact independent source versions.
  The client keeps its environment and credential while omitting its default
  graph. The model helper validates `NamespaceQueryResponse` and preserves
  epochs as decimal strings. Requires environment credentials and enabled
  catalog/reference features. Only retryable rate limits are retried by default;
  execution errors and transport failures are surfaced without replay.

## 0.34.1 (2026-11-03)

- `commit`, `commit_model`, `commit_dry_run`, `commit_dry_run_model`,
  `facts.create` and `facts.create_model` work on a graph that stores RDF
  statements, as every new graph does. The server refuses a commit without
  `replace_owned` there (`400 rdf_native_graph`). The client sends the same
  facts again, under the same key, with a `replace_owned` that has one subject
  and no relations or properties. That commit owns nothing, so it removes no
  link or field that it does not name. It replaces what a commit on a graph of
  records replaces: the other values of a field it sets (whoever wrote them),
  the label of a record it names, the target of a relation that keeps one
  target and, with `property_merge="replace"`, the other fields of the records
  it names. A record left with no field and no link by such a replacement loses
  its type and label. History stays readable. The client remembers the graph
  and sends that form first from then on. A link written twice is one
  statement on such a graph. A body that carries `replace_owned` is sent as
  given, and a graph of records gets the same single request as before.
  `AsyncLbbClient` does the same.

- Confidence and valid time are stored on a link's evidence only on a graph
  that stores RDF. A link with `confidence` (other than 1) or `valid_time` and
  no evidence, or any link without evidence when `observed_at` is set, raises
  `rdf_native_graph` before anything is sent, with the way out in the message.
  Writing the same evidence again with another confidence adds a second
  `lbb:confidence` value to the evidence node.

- `entity_embeddings` and `preconditions` in a commit raise `LbbError` with the
  code `rdf_native_graph` on a graph that stores RDF, with the reason and what
  to do instead in the message: the platform embeds text with a managed model,
  so declare an embedding on a class and search. A graph the client remembers is
  asked once more before such a commit is refused.

- `retract`, `graph(name).retract` and `retract_model` take `entities` on a graph
  that stores RDF only with `purge_entity_properties=True`, because a record
  there has no state of links only. The call removes each record whole (links,
  field values, type and label; the history stays readable) through
  `replace_owned.retract_entities`. A record that was linked to a removed one
  and is left with no link and no field loses its type and label too. Exact
  `edges` retract first, under their own idempotency key, after a dry run of the
  records' commit, so a record of an unknown type fails before anything changes.
  A failure after that (a concurrent change, a storage error, a `reject`-mode
  shape) leaves the links retracted; repeat the call with the same key and both
  parts replay. Without the flag, or with more than 1,000 records, the call
  raises `rdf_native_graph` and removes nothing.

- `submit_import_ndjson` raises `rdf_native_graph` before it uploads when the
  graph stores RDF. The server accepts such a job and fails it at its first
  commit. The check is one dry run of a commit that no graph accepts, sent on
  every call before the source is read; it writes nothing, a graph of records
  lets the job go ahead, and a refused job closes the source.

## 0.34.0 (2026-11-02)

- The generated models add `SubjectPropertiesInput` and
  `ReplaceOwnedInput.subject_properties`: the owned fields of each subject on
  its own. A server that has the engine change "Own different fields on
  different records" takes the field.

- **Deprecation.** `EntityDetailResponse.history` and its row type
  `EdgeEventRow` (with `polarity` and `supersedes`) are deprecated. The entity
  read (`GET /v1/graph/entity`) sends `history` as an empty array, as before.
  Released SDKs require the field. Do not read it. A later release removes it,
  after a new SDK release and a notice period. Stored edge events do not
  change. Read a past state with SPARQL and `as_of_commit_seq`.

- The ontology define and evolve routes refuse four reducer tokens for a new
  relation: `valid_time_latest_wins`, `max_confidence`, `weighted_preference`
  and `boolean_retraction`. The refusal is `400 reducer_token_retired`. Use
  `latest_wins` or `single_active_value` for one current value. Use
  `multi_active_value` or `append_only` for a set. A relation that a graph
  already stores keeps its token and keeps working. The built-in vocabulary now
  gives `PREFERS`, `AVOIDS` and `OPTIMIZES_FOR` the token `multi_active_value`,
  and `LOCATED_IN` and `WORKS_AT` the token `latest_wins`. A graph created
  before this change keeps the old tokens.

- The generated models add the hosted Agent types. `WorkflowAgentSettings` is
  `params.agent`. `NamedAgentWorkflowRequest` creates an Agent with a content
  trigger, and `NamedWorkflowPutRequest` is that request or
  `NamedWorkflowRequest`. `WorkflowAgentRecord`, with `WorkflowAgentTrace` and
  `WorkflowAgentProposalCounts`, is the optional `agent` field of a run result
  and of a test result. `WorkflowAgentMeasures` is the optional `measures` of
  an experiment arm report, and `WorkflowAgentTestInput` serves Agent tests.
  `NamedWorkflowRunRequest` and `WorkflowRunNowInput` describe the `inputs`
  body of `POST /v1/workflows/named/run`. A run summary has the optional
  `work_key`. The optional field `subject`, the record a value fills, is on
  `EvalExpectedValue`, `EvalExperimentUnlabeled`, `ReviewEvalOrigin`,
  `WorkflowTestAnswerRequest` and `WorkflowTestValue`. No helper uses these
  fields yet.

## 0.33.0 (2026-10-30)

- The client sends `lbb-version: 2026-10-27` by default (`api_version=`;
  before: `2026-10-21`). `status()` without `version` follows the server. A
  server that has this release answers the current typed response. An older
  server answers the earlier one. The answer is not checked. Send
  `version="status/1"` for a checked answer, or call `status_model()`.

- `shadow_eval`, `train_tick`, `train_submit` and `set_training_config` are
  deprecated. They run the older semantic-search replay and the deterministic
  retrieval trainer. Class-declared embedding search does not replace them
  automatically. They work as before and raise no warning. A server with the
  capability `legacy_model_consumers_deprecation_v1` adds the header
  `LBB-Legacy-Model-Policy` and a deprecation `Link` to their answers.

- The generated models add the optional field `commit_error_code` to
  `ReviewEffects` and `ReviewAnsweredItem`. It names the check that refused a
  review commit: `review_upload_changed`, `review_source_generated`,
  `review_quote_not_verified`, `review_evidence_mismatch` or
  `review_property_not_owned`, or `review_commit_gave_up` after the last try.
  It is absent when the graph refused the value, which `commit_error` words.

- The generated models add `GraphCommitRequestBody` and
  `GraphCommitResponseBody`, the two kinds of body of `POST /v1/graph/commit`:
  the ordinary one and `records/1` (`RecordCommitRequest`,
  `RecordCommitResult`). Existing commit methods are unchanged.

- The generated models add the operation `file_write` to
  `WorkflowExecutionOperation`. It is a grant of Little Big Brain's hosted
  workers for a turn of the hosted agent type: `POST /v1/files` with a
  `file_write` credential writes a generated file. The server also answers
  `409 file_generated` to `PUT /v1/files/pages` for a generated file, and
  `400 fit_text_invalid` to `POST /v1/ontology/fit-text` with one as
  `document`. No helper uses the operation yet.

- The generated models add the optional `workflow` field to
  `GroundActivityRequest`, the verdict `not_owned` to `GroundCode`, the optional
  `source_sha256` field to the object form of the evidence of a commit, the
  optional `uploaded_at` and `source_sha256` fields to `ReviewEvidence`, and the
  operations `model_call`, `review` and `revision_read` to
  `WorkflowExecutionOperation`. Those operations are grants of Little Big
  Brain's hosted workers. No helper uses them yet.

- The generated models add `GroundActivityRequest`, `GroundItem`, `GroundFile`,
  `GroundResult`, `GroundEvidence`, `GroundActivityResponse`, `GroundCode` and
  `GroundReason`. They describe `POST /v1/workflows/activities/ground`, which
  checks values that a model proposes against the files they come from. The
  answer has one verdict per item. No helper calls the route yet.

- `files.delete_expiry(sha256)` calls `DELETE /v1/files/expiry`. It keeps a
  generated file, one that a workflow run wrote: it removes `expires_at`, so
  the file stays until a person deletes it and `files.list` shows it. It
  returns the record. A repeat returns the same record. The server answers
  `409 file_generated` to an upload of the bytes of a generated file.

- The server sends `X-Content-Type-Options: nosniff` and
  `Content-Disposition: attachment` with the bytes of a file (`content`,
  `download` and `head`). The SDK reads bytes and is not affected. A page of
  yours that shows a file in an iframe or a link now downloads it.

- The generated `FileRecord` model has the optional fields `origin`
  (`FileOrigin`: `workflow`, `run`, `step`) and `expires_at`. Its `document`
  is now optional: a file that a workflow run wrote has no `Document`, so the
  server leaves the field out. Earlier versions of this SDK require `document`
  and cannot read the record of such a file. `FileUploadResponse` has the
  optional `collision` (`FileCollision`: `retry` or `existing`). No route
  writes such a file yet.

- The generated models add `RdfImportResponse`, `RdfImportCommitResult`,
  `RdfImportCommitReceipt`, `RdfImportCommitProjection` and
  `RdfImportCommitObject`. They describe the response of
  `POST /v1/graph/import/rdf`: the ordinary bulk response, or the new
  `rdf_import_commit` acceptance that a request with `expected_graph_epoch`
  selects. `import_rdf` sends no `expected_graph_epoch` and returns the bulk
  response as before. No helper selects the new binding yet.

- **Breaking local-search retirement:** `LbbLocalClient.semantic_search`,
  `build_embedding_index`, `embedding_index_inspect`, `inspect_embedding_index`
  and `embedding_search` retain their signatures but now raise the exported
  `LbbLocalSearchRetiredError` before request-file or subprocess access. The
  matching testctl generation retains old arguments only as explicit
  `legacy_search_retired` refusals before backend/file reads. Execute legacy
  behavior only with Python 0.32 and a matching older binary. Supported new
  retrieval uses RDF/SPARQL and class-declared embeddings over HTTP; BM25,
  fusion, record vectors and manual builds have no automatic conversion.

- `models.ReviewEvalOrigin` has the kind `dataset` and the fields `item`,
  `property`, `value` and `stated`. An experiment files these review items
  for the values its arms differ on and the dataset does not label. Filter
  them with `client.reviews.list(origin_id="evals:datasets", eval_id=...)`. A
  label of a dataset item (`models.EvalExpectedValue`) has an optional
  `source` (`models.EvalGradeSource`: `kind` `test` or `review`, `id`, `at`).
  Send it back as read, or leave it out. The server keeps the latest answer
  of a person.

- Add sync/async `client.records.commit` and `commit_model`, including graph scope, with explicit keys, strict `records/1`, capability preflight, fixed retry bytes and original receipt validation. No graph activation/conversion or legacy commit change. A response that does not prove acceptance raises `LbbRecordCommitOutcomeError`: send the original body again with the same key.
- `files.sheets(sha256, sheet=, from_=, to=)` reads an XLSX workbook
  (`GET /v1/files/sheets`): the outline of its sheets, or the rows of one
  sheet by A1 row. A cell has the `value` its file stores, as text, and its
  `formula` apart; nothing is calculated.
- `lbb.spreadsheet` writes and reads a place in a sheet for evidence
  (`spreadsheet_fragment`, `parse_spreadsheet_fragment`, `cell_ref`,
  `column_letters`, `column_number`): `Sales!B2:D9`, `'Q3%20Sales'!B2`.

- `FilePage.ocr_required` and `FileParse.ocr_pages` (generated models): a page
  with fewer than 16 characters of text, whose images cover at least 40% of
  it, reads `ocr_required: true`. The file's parse counts such pages in
  `ocr_pages`.

- `LbbActivities.reason` takes `attempt` (1 to 10). It says which attempt of one
  reading the call is. A workflow that retries a failed answer sends `2` on its
  retry, under its own `effect_id`. The call log names it (`attempt` on a
  `ModelCall` and its row). Send it only on a retry: an older server refuses
  the field. A test value (`models.WorkflowTestValue`) names `attempt` too
  (`2` for a value of the retry). `settings.repair` shows the `repair` setting
  of a `values.extract` test. The `values_extract` example takes
  `Settings(repair=1)`.
- `client.evals.experiments` (sync and async) compares two configurations of
  a workflow on a dataset: `create`, `estimate`, `list`, `all`, `get`,
  `cancel` and `wait`. B is the model of one use or a settings revision. The
  report gives the difference with a 95% interval. Guide: [Compare two
  versions of a workflow](https://docs.littlebigbrain.com/guides/experiments/).
- `WorkflowRevision.last_tested` (`WorkflowRevisionTested`: `test`,
  `finished`, `counts`) says whether a workflow test read inputs with a
  revision's settings. `"last_tested" in revision.model_fields_set` separates
  `None` from the server not saying. An experiment's arm adds `experiment`
  (`id`, `arm`).
- `models.choices.put` takes `experiment` (an `exp_…` id) with `workflow`, and
  `workflows.named.activate_revision` takes `experiment`, sync and async: the
  write applies that experiment's B. The server answers `409
  experiment_outdated` when the workflow no longer runs the experiment's A;
  when it runs B already, nothing changes. A choice row names its experiment
  (`experiment`).
  Use `experiment` only after every node runs the version with experiments: an
  earlier node ignores it on an activation and skips the check of A.

- A worker no longer retries a turn that fails with `403 write_outside_owns`.
  The server refuses the same commit again, so the turn fails at once and
  uses no more attempts.

## 0.32.0 (2026-10-26)

- `client.status(version="status/1")` reads the current RDF and class
  diagnostics and checks their shape; `client.status_model()` returns them
  as `models.CurrentStatusResponse`. `status()` without `version` answers as
  before. `version="legacy"` asks for the earlier shape and raises
  `LbbCapabilityError` when the server answers another one.
- `client.demo_run(dataset=..., version=...)` runs the fixed RDF fixture
  checks (`POST /v1/demo/run`, dataset `semantic_graph` by default) and
  checks the answer; `client.demo_run_model()` returns
  `models.DemoCurrentRunResponse`. It sends `version="demo/1"` by default
  and needs the server capability `rdf_demo_checks_v1`: an older server
  raises `LbbCapabilityError`. `version="legacy"` returns the earlier
  answer. Both are on `LbbClient` and `AsyncLbbClient`.
- Add `client.entities.retrieve` and `retrieve_model`, sync and async, for versioned `records/1` reads with caller IRIs, exact RDF values, independent assertions, snapshot/schema pins and whole-read limits. Existing `entities.detail` is unchanged.

- Deprecate the local records/Base-backed search methods
  `LbbLocalClient.semantic_search`, `build_embedding_index`,
  `embedding_index_inspect`, `inspect_embedding_index`, and `embedding_search`
  for new integrations. Their behavior, CLI arguments and public exports stay
  unchanged; no removal version is set. New integrations use an HTTP client
  with a local or hosted `lbb-server`, class-declared `client.embeddings`, and
  SPARQL. Legacy fusion, explicit record vectors and manual index builds have
  no automatic conversion to that contract; see the README migration notes.
- `client.models.choices`: the model each workflow use runs, for the
  environment or for one workflow (`GET`, `PUT` and `DELETE
  /v1/models/choices`), sync and async. `list` takes `workflow`, `use`,
  `limit` and `cursor`; `all` pages through it; `put` takes `use`, `model`
  and `workflow`; `delete` takes `use` and `workflow` and returns
  `ModelChoiceDeleted`; both send an idempotency key unless you pass
  `idempotency_key`. The uses are
  `extract` (the reasoning model of an AI step) and `decide` (its decision
  model); `embed` is listed and takes no choice. A logged call gains
  `choice`: the row in force (`id`, `scope`, `source`) and `fallback`.
  `client.workflows.tests.create` takes `models` (per use, `extract` or
  `decide`): the test runs on those models, and the test's `models` names
  the ones it ran.
- `triggered_workflow(on_schedule=...)` (or `@workflow.on_schedule`)
  handles the slots of a workflow with a schedule trigger (`type:
  "schedule"`: the slot's time, the slots skipped, the commit range since the
  last run and `changed`), and `on_instances` becomes optional. A schedule
  message without `on_schedule` fails the turn for good.
- `triggered_workflow(on_events=...)` (or `@workflow.on_events`) handles
  the batches of a workflow with a stream trigger (`type: "events"`): the
  worker reads the batch's blob and calls `on_events(ctx, events, message,
  state)` with the events in order. A batch without `on_events` fails the
  turn for good.
- `client.workflows.named.send_events(name, events)` (sync and async) sends
  1 to 500 events to a workflow with a stream trigger (`POST
  /v1/workflows/named/events`). Each event's `id` is its idempotency key,
  so a refused send is sent again as it is.

## 0.31.0 (2026-10-22)

- `client.workflows.named` reads the history of a workflow's settings and
  uses earlier settings again: `revisions(name, cursor=, limit=)`,
  `all_revisions(name)`, `get_revision(name, id)` and
  `activate_revision(name, id, expected_revision=)`. A workflow has
  `active_revision`, and a run summary and a test have `revision`.
  `client.workflows.tests.create` takes `revision` (with `name`) to test a
  kept revision without activating it.
- `lbb.workflows.Worker` reports what each run did with each input (the
  run's results) when the claim names `results_max`: `write_owned` reports
  each subject `written` (or `no_value` when it sets nothing) with its
  fields and out-edges, `review` of an item with a `subject` reports it
  `review` with the item's id, `wait_for_review` with what the wait ended
  with, and `requeue` reports each instance `failed`. The completion and the
  failure send them as `results`, at most 512 KiB, measured as the
  TypeScript worker measures them; a `413` sends them again without
  `results`, and a server that names no `results_max` gets none. A step that
  reported inputs keeps them in its saved output, so a replay reports them
  again; the step's code sees its own value. An earlier version of this
  package does not unwrap that output: when it replays such a step (after a
  rollback, or in a fleet of mixed versions), the workflow's code gets
  `{lbb_step_results, run, results, value}` in place of its value. Roll
  workers forward only. `capture_activities(...).result()`
  gains `results`, the same records.
- `client.reviews.list`, `patterns` and `all` take `eval_id`: the items
  Evals filed for one record (a calibration session, a model call's
  check, a golden).
- The earlier test routes, `/v1/workflows/triggered/tests*`, answer as
  before until the release after the next one; their `starter` list
  filter is ignored. An unknown workflow name answers `404
  named_workflow_not_found` (before: `triggered_workflow_not_found`,
  the same status).
- A second save of a test keeps the items added to its dataset by hand,
  and a delete takes the dataset off its test (`dataset` is `null`
  again).
- `client.workflows.tests` calls `/v1/workflows/named/tests*` (the server
  keeps the routes of 0.30.0, `/v1/workflows/triggered/tests*`, until the
  release after this one).
  `create(name=...)` names a workflow of the graph (in place of
  `workflow={"starter": ..., "name": ...}`), and `list(name=..., limit=...,
  cursor=...)` takes no `starter`.
- `models.WorkflowTest.dataset`: the id of the Evals dataset saved from the
  test's answers, `None` until the first save.
- `client.evals.datasets.create(name, source={"kind": "test", "id": ...})`
  keeps one dataset per test: a later save of the test brings that dataset
  up to date and returns it with the same id.
- `client.evals.datasets.delete(dataset_id)` deletes a dataset and its
  items (`DELETE /v1/evals/datasets`, with an idempotency key) and returns
  `models.EvalDatasetDeleted`. A get or an export of it then raises
  `LbbError` (404), and the next save of its test makes a new dataset.
- `client.workflows.tests.all(name=...)` and `client.evals.datasets.all()`
  read every page of the list: a generator on `LbbClient`, an async
  generator on `AsyncLbbClient`. The methods of `AsyncLbbClient.evals.datasets`
  are typed as coroutines of the generated models.
- `client.workflows.tests.wait(test_id)` raises `TimeoutError` when the test
  is still open after `timeout` seconds, now 600 by default, as in the
  TypeScript SDK. `timeout=None` waits as long as the test runs.
- `client.workflows.tests.dataset(test_id)` and `models.WorkflowTestDataset`
  are removed. Save the test with `client.evals.datasets.create` and its
  `source`, then read `client.evals.datasets.export(dataset.id)`.
- The client sends `lbb-version: 2026-10-21` by default (`api_version=`).
  On this version the workflow lists answer in the list envelope,
  `{object: "list", data, has_more, next_cursor}`, with `limit` and
  `cursor`. The flat methods return the server's JSON, so read `data` where
  you read `workflows`, `items`, `runs` or `documents`, and `next_cursor`
  where you read `next_before` or `next_after`. Pass
  `api_version="2026-07-23"` to keep the earlier shapes.
- `client.workflows.named` on `LbbClient` and `AsyncLbbClient`: the
  workflows of the graph by name, with typed answers. `list(limit=,
  cursor=)` and `all()`, `get(name)`, `put(body)`, `delete(name, confirm=)`,
  `run(name)`, `pause(name, paused=)`, `requeue(name, request)`,
  `queue(name, trigger=, cursor=,
  limit=)`, `runs(name, cursor=, limit=, outcome=)` and `all_runs(name)`,
  `get_run(name, run)`, `run_stats(name, hours=)`, and `documents(name, q=,
  sort=, cursor=, limit=)` and `all_documents(name)`. On `AsyncLbbClient`
  each method is awaited and the `all*` methods are async iterators. Each
  list method reads both shapes: a server older than the envelope answers
  the earlier shape, and the method returns it converted, with a `cursor`
  that server ignored sent again as `before` or `after`.
- `triggered_workflows`, `triggered_workflow`, `refresh_triggered_workflow`,
  `pause_triggered_workflow`, `delete_triggered_workflow`,
  `triggered_workflow_runs`, `triggered_workflow_run`,
  `triggered_workflow_run_stats`, `triggered_workflow_documents`,
  `named_workflow_runs`, `named_workflow_run` and `named_workflow_run_stats`
  are deprecated; each docstring names its `workflows.named` method. They
  keep working. `use_workflow_starter` and `preview_triggered_workflow` have
  no named form and stay.
- `client.reviews.get` reads `GET /v1/reviews/get`, the new name of
  `/v1/reviews/detail`. A data plane without the new route answers its
  catch-all 404, and the client then reads `/v1/reviews/detail`.
- `client.reviews.all(...)` reads every item with the filters of `list`: a
  generator on `LbbClient`, an async generator on `AsyncLbbClient`.
- `client.reviews.answer`, `answer_batch`, `withdraw` and `comment` send an
  `Idempotency-Key`: yours (`idempotency_key`, new on `withdraw` and
  `comment`), else one the call makes. So the client's retry is safe.

## 0.30.0 (2026-10-21)

- `lbb.workflows`: activity calls name their step (`workflow.step`).
  `reason`, `decide` and `embed` called in a step of a `WorkflowWorker` turn
  send the step's key, so the call log names the step (`scope: live`). The
  worker records each step's effect id when the step starts. A call whose
  effect id is a step's, or starts with it followed by `.` or `:` (such as
  `f"{s.effect_id}.2"`), names that step; a call with no such step names
  none. `capture_activities` sends the step the same way. A data plane
  before this field refuses it, so roll the data plane first.
- `WorkflowWorker` stops a turn on `409 turn_lease_lost`, the code a turn
  route now answers when the attempt's token no longer holds its turn. It
  still stops on any other 409 or a 404, as an older server answers a lost
  lease `409 conflict`.
- `lbb.workflows`: `LbbActivities.wait_for_review(ctx, key, request,
  timeout_ms=)` asks a person and waits for the answer without holding a
  worker, as the TypeScript `waitForReview` does. It files the item in the
  step `<key>.ask`, waits for its signal in `<key>.answer`, and on a timeout
  reads the item again in `<key>.read`. A trigger shard is refused.
- `lbb.workflows`: `capture_activities(activities, workflow=)` gives
  activities that write nothing, for a workflow test, as the TypeScript
  `captureActivities` does. Model calls carry `test: {workflow}`, each owned
  write is checked with the commit's dry run and kept, and every review is
  kept and filed nowhere. A `wait_for_review` on a trigger shard is refused,
  as the live call refuses it. `result()` gives what was kept.

## 0.29.0 (2026-10-21)

- `client.reviews`: the review items a person answers (`create`, `list`,
  `get`, `patterns`, `answer`, `answer_batch`, `withdraw`, `comment`), over
  `/v1/reviews`.
- `client.evals.datasets`: eval datasets (`create`, `list`, `get`,
  `add_items`, `export`), over `/v1/evals/datasets`.
- `client.workflows.tests`: a workflow run on examples before it writes
  (`create`, `get`, `list`, `answer`, `cancel`, `dataset`), over
  `/v1/workflows/triggered/tests`.
- `files.put_pages(sha256, parser, upload, idempotency_key=)` stores what a
  parser outside the server made of one upload of a file
  (`PUT /v1/files/pages`, with the upload's `uploaded_at`), as the
  TypeScript `files.putPages` does. An `idempotency_key` is bound to the
  parser and body (`409 idempotency_conflict` with another).

- `client.query.names(..., min_commit_seq=)` waits for the name index to hold
  a write's commit; `commit_seq` in the answer is the newest commit the index
  holds.
- `lbb.workflows`: a workflow worker with the rules and the names of the
  TypeScript `WorkflowWorker`. `WorkflowWorker` claims turns on asyncio, at
  most `concurrency` at once; `run()` serves until SIGTERM (it drains the held
  turns, then releases the rest with `retry_at_ms`, so they count no attempt)
  or SIGINT (it releases at once; a second one ends the process), and
  `run_async()` serves until `stop()`. Steps replay by key and kind with
  stable effect ids; `model=` gives a step's model back; a sync step function
  runs in a thread. `ctx.continue_`, `wait_for_signal`, `sleep` and fan-in
  identities are there, and `AsyncLbbClient.workflows` starts instances and
  holds the engine's `blobs`. `triggered_workflow`, `write_owned` (fenced,
  with the step's effect id as the idempotency key) and `requeue_failed`
  serve triggered workflows. `lbb_activities(client)` has `reason`, `decide`
  and `embed` on the generated models, and names the turn's run.
  `examples/values_extract` is the Python port of the `values-extract`
  template. Guide: https://docs.littlebigbrain.com/guides/python-worker/
- `stable_hash_hex(parts)`: the data plane's stable hash, for review keys a
  worker files under LBB's own keys.
- `LbbError.retry_at_ms`: when a spent workflow budget lets a call run again.
- A request body given as a generated model goes out under the wire names of
  its fields: `ReasonActivityRequest.schema_` is sent as `schema`.

- Release 2 adds sync/async `client.workflow_turn_reader(task)` for bounded
  SELECT/ASK with a separately issued execution credential. Keep lease
  heartbeat, checkpoints and completion on the control client. Readers refresh
  before first use and according to the next read budget, using monotonic
  elapsed time and the server's `issued_at_ms`/`expires_at_ms` lifetime. Missing
  lifetime or an elapsed refresh fails retryably without sending a query;
  upgrade older servers before using this helper. No query automatically replays,
  and no file/parser/import execution or snapshot retention is added.

- Environment selectors are trimmed and case-insensitive, including the legacy
  `stack` alias. A selector supplied with an environment API key must match that
  key's environment; a leftover selector for another environment now returns 403
  instead of being ignored. Remove it or select the authenticated environment.

- Sync and async clients accept an optional `environment` slug. It uses the
  existing `stack` wire parameter; environment keys already fix their environment.
- Optional `catalog` and `access` helpers organize existing graphs and issue or
  revoke scoped read tokens. `sparql_dataset` queries explicitly authorized primary
  and reference graphs with exact decimal-string epochs. These require separately
  enabled server capabilities; they add no delegated writes or automatic capacity.

## 0.28.0 (2026-10-16)

- A derivation belongs to one upload of its file. `check_derivation`
  names the upload of the live file as `content_uploaded_at`. A deleted
  file has no upload there, and no derivation. Pass it to
  `record_derivation(..., content_uploaded_at=)`. Say the file was deleted
  since the check, or deleted and uploaded again. Then the record writes
  nothing. It raises `LbbError` with status 409 and code
  `derivation_upload_changed`. Then the run of the new upload does the
  work. `models.DerivationCheckResponse` and
  `models.DerivationRecordRequest` have the field.

## 0.27.0 (2026-10-16)

- `files.list(*, parse_status=, name=)` filters the list: `parse_status`
  (`parsed`, `unsupported`, `failed`, or `waiting` for a file without one)
  and `name` (a part of the name, in any case). The server reads the
  `Document` facts of the published generation for the page, and
  `FileList.as_of_commit_seq` names the commit it read. `limit` and
  `after` page it as they page the plain list.
- `SuggestionLinkSummary.document_name` names the file of a link review:
  the `Document`'s name for a `document` IRI, the name itself for evidence
  written before typed content.
- An upload without a type (or with `application/octet-stream`) gets the
  type the server detects: PNG, JPEG, GIF, WebP, the Office types of
  `.xlsx`, `.docx` and `.pptx`, and `text/csv`, `text/tab-separated-values`,
  `text/markdown`, `application/json` and `text/plain` for UTF-8 text with
  those names, beside the PDF it detected before.
- The starter workflow catalog lists `rows` and `sections`, the templates
  your worker runs on files. `StarterWorkflow.media_types` names the media
  types of their content trigger, and their `watch` is `none`. A request to
  create one through the triggered workflow routes answers `400
  template_runs_in_worker`: create its workflow on the named workflow
  routes, as the template's `trigger()` does.
- `files.get(sha256, deleted=True)` names the facts that cite a live file
  too (`cited_by`, at most 20): what `delete(sha256, purge=True)` would
  retract.
- A deleted file's bytes, pages and derivations are freed after a grace
  (30 days by default), unless a fact's evidence still names the file.
  `files.delete(sha256, purge=True)` also retracts those facts and answers
  `purged_edges`. `files.get(sha256, deleted=True)` answers a deleted file
  until its content is freed, with `deleted_at` and `cited_by` (the facts
  that cite it, `FileCitation`). An upload of the same bytes during the
  reclaim raises `LbbError` 429 `file_reclaim_in_progress`; retry it.
- `files.list(*, limit=, after=)` reads one page of the graph's files,
  the newest upload first: `limit` is 1 to 1,000 (default 1,000), and the
  answer's `next` (`FileList.next`) is the `after` of the next page. A page
  can hold fewer than `limit` files while `next` is set. `files.counts()`
  (`GET /v1/files/counts`) counts the files by parse status over the
  `Document` entities of the published generation, with the commit it
  counted. The models gain `FileCounts`.
- `files.get(sha256)` (`GET /v1/files/record`) reads one file's record from
  one object; a SHA-256 the graph has no file for, or a deleted file,
  answers `404 file_not_found`.
- Files of up to 1 GiB. `files.content(sha256, range=)` reads one byte
  range: `(start, end)` with both bytes included, `(start, None)` to the
  end, or `(None, n)` for the last `n` bytes. `files.download(sha256, path,
  range=)` writes the bytes to `path` as they arrive and returns how many
  it wrote, so a large file is never held whole. `files.head(sha256)`
  returns `{"bytes", "content_type", "sha256"}` without the bytes. A range
  with no byte of the file raises `LbbError` 416 `range_not_satisfiable`;
  an upload above the server's limit raises 413 `file_too_large`. On the
  client, `graph(name)` and the async client.
- `files.upload(path)` sends the file in chunks of 1 MiB with its
  `Content-Length`, so a file of 1 GiB is never held in memory; a retry
  sends it again from the start. Bytes are sent as before.
- `files.upload(data, name=, content_type=, language=, schema=)`: an
  upload can state the content's `language` (the natural language of the
  content, a BCP 47 tag such as `en` or `de-CH`, at most 64 characters) and
  `schema` (at most 256), which the file's `Document` stores. `FileRecord`
  gains `language` and `schema_` (`schema` in JSON). An upload also writes the file's
  `Content` (`content:<sha256>`) and the edge `HAS_CONTENT`, and the
  ontology gains `REPRESENTS`. `SuggestionLinkSummary.document` is the
  `Document`'s IRI for a link written since, and the file's name for one
  written before.
- `named_workflow_runs(name, *, before=, limit=, outcome=)`,
  `named_workflow_run(name, run)` and `named_workflow_run_stats(name, *,
  hours=)` read the run summaries of a named workflow
  (`GET /v1/workflows/named/runs*`); `triggered_workflow_runs`,
  `triggered_workflow_run` and `triggered_workflow_run_stats` read the same
  by starter and name, and `triggered_workflow_documents` pages the
  documents of `documents.link` and `documents.map`. The models are
  `WorkflowRunList`, `WorkflowRunDetail`, `WorkflowRunStats` and
  `TriggeredDocumentPage`.
- `check_derivation(sha256, workflow_type, version, settings_digest)` and
  `record_derivation(..., run_id=, outputs=)` on the client, `graph(name)`
  and the async client (`/v1/workflows/derivations/*`): what one version of
  a workflow made of one content with one set of settings.
- The models gain `DerivationKey`, `Derivation`, `DerivationCheckResponse`,
  `DerivationRecordRequest`, `DerivationRecordResponse` and
  `WorkflowContentTrigger`; `WorkflowTrigger` and `WorkflowTriggerResolved`
  gain `content`; `WorkflowMessageOrigin` gains `sha256`, `media_type` and
  `uploaded_at_ms`.

## 0.26.0 (2026-10-14)

- Models for workflows with triggers (`/v1/workflows/named`):
  `NamedWorkflow`, `NamedWorkflowRequest`, `NamedWorkflowList`,
  `NamedWorkflowShard`, `NamedWorkflowQueue`, `NamedWorkflowRunResponse`,
  `NamedWorkflowPauseRequest`, `NamedWorkflowDeleteResponse`,
  `WorkflowTrigger`, `WorkflowTriggerResolved`, and the queue models
  `WorkflowQueueItem`, `WorkflowQueueShard`, `WorkflowQueuePass` and
  `WorkflowQueueInFlight`. The Python SDK has no methods for these routes
  yet.

## 0.25.0 (2026-10-13)

- `evals.run_answers(answers, runner=, consistency=)` checks your own
  agent's answers to the question goldens (`POST /v1/evals/run/answers`).
  `evals.results(runner=)` reads one agent's runs, and
  `evals.label(..., route=)` names the route a question expects.
- The models gain `route` on `SparqlTextRequest`, `EvalLabelRequest`,
  `EvalTrace` and `Golden`, `route_check` on a verdict, `runner`,
  `route_checked` and `route_right` on `EvalResults`, and `EvalVia.app`.
- `embeddings.search(..., shown=)` sends the app's cut for the eval trace
  of a search with `request`; the models gain `SearchShown`, `EvalShown`,
  `rerank` and `shown` on `EvalTrace`, and `shown` on `Golden` and a verdict.
- Models for the workflow progress convention and the inbox routes:
  `WorkflowProgress`, `WorkflowMessageOrigin`, `WorkflowInboxMessage`,
  `WorkflowInboxResponse`, `WorkflowTypeInboxEntry` and
  `WorkflowTypeInboxResponse`. `WorkflowInstance` and `WorkflowTurn` gain
  `progress`, `WorkflowTurn` and `WorkflowMessageRequest` gain `origin`.
  The Python SDK has no workflow worker.

## 0.24.0 (2026-10-12)

- The starter workflow Values from text is `values.extract` (formerly
  `infer.llm`; the server still accepts the former id and answers with
  `values.extract`).
- `ModelJob` gains `map` (the decisions of `documents.map`) and
  `ModelActivityFeature` gains `workflows`.
- Review items group by instance (`review` workflow): `SuggestedFacts`
  gains `required`, the rows an accept must keep (the type of a new
  instance); the accept request gains `facts`, the subset of the proposed
  facts to keep; a suggestion gains `proposed_facts` and `facts_written`.

## 0.23.0 (2026-10-11)

- `try_workflow_starter(starter, *, params=None)` runs Try on samples
  (`POST /v1/workflows/starters/try`, SaaS mode) and is sent once.
- Workflow activities on `LbbClient`, `AsyncLbbClient` and `graph(name)`:
  `reason_activity(prompt, schema, system=, max_tokens=, effect_id=,
  label=)`, `decide_activity(state, questions, effect_id=, label=)` and
  `embed_activity(texts, effect_id=, label=)` call
  `POST /v1/workflows/activities/{reason,decide,embed}`. `schema` goes on
  the wire as `schema` (the generated `ReasonActivityRequest` names the
  field `schema_`). With `effect_id` the server keeps the first answer and
  returns it again with `cached: True`, so a `5xx` and a transport failure
  are retried; without one only a `429` the server returns before it runs
  the request is. `reason_activity` waits up to 5 minutes per attempt.
  Each returns the JSON answer (an awaitable on `AsyncLbbClient`);
  validate it with `models.ReasonActivityResponse`,
  `models.DecideActivityResponse` or `models.EmbedActivityResponse`.
- Starter workflows and triggered workflows on `LbbClient`,
  `AsyncLbbClient` and `graph(name)`. A starter workflow is a template. A
  triggered workflow is a workflow created from one on a graph, and it
  follows a class of the graph. Embeddings on classes (`search.embed`) and
  fit sources (`ontology.fit`) are triggered workflows.
  `workflow_starters()` calls `GET /v1/workflows/starters`.
  `use_workflow_starter(starter, class_=..., fields=..., params=...)`
  creates or changes a triggered workflow. `triggered_workflows()` and
  `triggered_workflow(starter, name)` read them.
  `preview_triggered_workflow(..., sample=, iris=, propose=)`,
  `refresh_triggered_workflow(starter, name)` and
  `delete_triggered_workflow(starter, name)` call the other
  `/v1/workflows/triggered*` routes. Each returns the JSON answer (an
  awaitable on `AsyncLbbClient`). `use_workflow_starter` and a preview
  without `propose` retry a failed call. `delete_triggered_workflow`
  repeats the name as `confirm`. Ontology starters stay
  `ontology.starters`.
- Developer workflows (the `workflow@v1` starter workflow):
  `use_workflow_starter("workflow", ...)` takes `workflow` (`workflow_type`,
  `version`), `owns` and `batch`.
  `pause_triggered_workflow(starter, name, paused=True)` calls
  `POST /v1/workflows/triggered/pause` (`paused=False` resumes) and retries
  a failed call. `commit` and `graph(name).facts.create` send
  `replace_owned` as given and return `owned`. `ontology.suggestion_create`
  sends `facts`, and the accepted suggestion's `facts_commit` names the
  commit.
- New `files` on `LbbClient`, `AsyncLbbClient` and `graph(name)` for the
  files of a graph: `upload(data, name=, content_type=)` sends the bytes,
  or the file at a path (`str` or a path object; the name and the content
  type default to the path's), as the raw body of `POST /v1/files` and
  retries a failed call (the same bytes again change nothing); `list()`,
  `content(sha256)` (the bytes), `pages(sha256, from_=, to=)` (the parsed
  lines and words with their boxes) and `delete(sha256)` (repeats the
  SHA-256 as `confirm`) call `/v1/files*`. A SHA-256 that is not 64
  hexadecimal characters or a bad page range raises `ValueError` before a
  request.
- New `entity_ref(iri, type, name=None)` and `entity_id_from_iri(iri)`
  (also `lbb.entities.ENTITY_IRI_NAMESPACE` and `ENTITY_ID_KEY_SENTINEL`):
  the commit reference of an entity you know by its IRI. Its `key` is the
  id sentinel and the entity's 32-hex id, so a commit or a `replace_owned`
  subject addresses that entity directly, a keyed one included. `name`
  (default: the id) is the display name a triplet endpoint or a field row
  writes; `replace_owned` reads only the id.
- `query.names` responses carry `index_complete`, `index_classes_read` and
  `index_gaps` (new models `QueryNamesIndexGap` and `QueryNamesGapReason`):
  whether the name index read every class in full, and the classes it did
  not, with the reason. The index reads people and organizations first.

## 0.22.0 (2026-10-08)

- The `ModelJob` type gains `ask`: the checked answer of one question
  (model checks and the call log, #1107).
- New `models.trials` and `models.switches` on `LbbClient` and
  `AsyncLbbClient`: test another model on a use of a model on the graph
  (`ask`, `route`, `rerank`, `fit`, `label`) against the ground truth of its
  checked calls, then switch the use to it. `trials.options`, `create`,
  `list`, `get`, `call` and `stop` call `/v1/models/trials*` and return
  typed models (`ModelTrial`, `ModelTrialStartResponse`, ...);
  `trials.wait(trial_id, until=, timeout=, on_update=)` reads the trial
  until it compared the checked calls (or ended). `switches.create(trial=)`,
  `list` and `revert(job)` call `/v1/models/switches*`.
- New `ontology.fit_sources` for fit from text: `list`, `get`, `declare`,
  `preview`, `refresh` and `delete` call `/v1/ontology/fit-sources*`. A fit
  source names the properties of a class that hold text (transcripts,
  documents); the server reads every instance and files ontology change
  suggestions with verified quotes. `preview(..., propose=True)` runs the
  models on up to 3 instances without filing anything. New models
  `FitSource*` and `FitProposal*`.
- `QueryAskResult.chart`: how to draw `rows` (`kind` `bar`, `line`,
  `scatter` or `table`, and the columns `x`, `y` and `series`), or `None`.
  The server checked the hint against the rows. New models
  `QueryAnswerChart` and `QueryAnswerChartKind`; `QueryAnswer` has `chart`,
  and so does the stream's `answer` event.

## 0.21.0 (2026-10-06)

This release breaks the question API. The server removed the one-shot
rewrite and renamed its route to `POST /v1/query/ask`.

What breaks:

- `query.rewrite()` and `query.rewrite_stream()` are removed, on `LbbClient`
  and `AsyncLbbClient`. `POST /v1/query/rewrite` answers 404; its
  `did_you_mean` names `/v1/query/ask`. `GET` and
  `PUT /v1/query/rewrite/profile` stay, and so do `query.rewrite_profile()`
  and `query.set_rewrite_profile()`.
- `query.ask()` sends `POST /v1/query/ask`. It answers in plain words by
  default: the old `mode="answer"`. It no longer runs one written query.
- `query.ask()` takes no `previous`. The server answers
  `400 invalid_ask_request` to `previous`, `run` and `mode: "rewrite"`. The
  loop runs and corrects its own queries. Put what the app knows in
  `context`.
- `QueryAskResult.rewrite` is renamed `response`. It holds the whole
  `POST /v1/query/ask` response.
- `QueryAskResult.history` has no `before` and `after`. A comparison has no
  `result`, so `rows` is empty; `history` holds what differs.
- `QueryRewriteStreamEvent` is renamed `QueryAskStreamEvent`.
- The stream events `query`, `run`, `rows` and `repair` are removed. The
  stream sends `grounding`, `route`, a `step` per tool call, `answer` and
  `done`. The client skips the old names if a server still sends them.
- The error code `invalid_rewrite_request` is now `invalid_ask_request`.
  `rewrite_limit` and `rewrite_model_unavailable` keep their names.
- The generated models drop `QueryRewriteStep`, `QueryRewritePoint`,
  `QueryRewriteQueryEvent`, `QueryRewriteRunEvent`, `QueryRewriteRowsEvent`,
  `QueryRewriteRepairEvent` and their `QueryRewriteEvent*` wrappers.
  `QueryRewriteRequest` drops `run` and `previous`. `QueryRewriteMode` drops
  `rewrite`.

What to use instead:

- To answer a question, call `query.ask(question)`. Read `answer`,
  `citations`, `rows` and `steps` of the `QueryAskResult`.
- To show progress, call `query.ask_stream(question)`. It takes the
  arguments of `query.ask`. `LbbClient` returns a generator, and
  `AsyncLbbClient` an async generator. `QueryAskResult.from_response()`
  parses the data of `done`.
- For the kind of question alone, call `query.ask(question, mode="route")`.
  The router model answers alone; `answer` and `query` are `None`.
- When your app runs its own agent loop, call the tools: `query.names()`,
  `query.describe()`, `query.commit_at()`, `query.compare()` and
  `query.sparql(..., as_of_commit_seq=...)`. None calls a model.

Other changes:

- `query.ask()` and `query.ask_stream()` take the same keyword arguments on
  both clients: `context`, `route`, `mode`, `limit`, `as_of_commit_seq`,
  `today`, `include_grounding`, `anchor`, `timeline`, `consistency` and
  `options`. `limit` caps the rows of each query of the loop. A failed call
  is not retried unless `options={"retry": True}`.
- The loop has a `compare` tool. `QueryAnswerTool` gains `compare`, and a
  `compare` step's `rows` counts the entries that differ.
- Add four tools for an app's own agent, none of which calls a model:
  `query.names(text, limit=...)` (`POST /v1/query/names`) finds the entities
  a text names, with the candidates of each name, the one to prefer first;
  `query.describe(question=..., classes=..., properties=...)`
  (`POST /v1/query/describe`) describes the classes and properties a
  question needs, with how many sampled instances hold each property and the
  values of small classes; `query.commit_at(date=...)` or
  `query.commit_at(moment=...)` (`GET /v1/graph/commit-at`) finds the commit
  of a date; and `query.compare(query, before=..., after=..., key=...)`
  (`POST /v1/query/compare`) runs one `SELECT` at two points and pairs the
  rows into `added`, `removed` and `changed`, with `totals` and a `cursor`
  for the next page. The models gain the request and response types.
- `QueryRewriteHistory` gains `key`, `changed` and `totals`. With a `key`,
  the rows of a comparison are paired by those variables.
- `query.ask()` answers in plain words. The model runs queries and reads
  their rows (at most 4 rounds) before it answers. `QueryAskResult` gains
  `answer` (the text, or `None` when the loop stopped first), `citations`
  (IRIs from the rows the loop read) and `steps`. `rows` hold the rows of
  the query the answer stands on.
- New models: `QueryAnswer`, `QueryAnswerStep`, `QueryAnswerTool`,
  `QueryAnswerStepEvent`, `QueryRewriteEventStep`, `QueryRewriteEventAnswer`.
  `QueryRewriteMode` gains `answer`, and `ModelJob` gains `answer`.
- Evals ask a question again through the answer loop. The model
  `EvalAskInput` drops `previous` and gains `timeline`. `EvalTrace` and
  `EvalVerdictDetail` gain `reply`: the loop's answer in words and the IRIs
  it cites (`QueryAnswer`).

## 0.20.0 (2026-10-05)

- `SparqlResults.search` gains `rerank` and `timings.relevance_ms`, for a
  query with `search:rerank true`.
- Add `query.rewrite_stream(question, ...)` with the keyword arguments of
  `query.rewrite`. It sends `POST /v1/query/rewrite` with
  `Accept: text/event-stream` and yields one `QueryRewriteStreamEvent` per
  step: `grounding`, `route`, `query`, `run`, `rows` and `repair`. The last
  event, `done`, holds the same dict as `query.rewrite` returns.
- `LbbClient` returns a generator, and `AsyncLbbClient` an async generator.
  Closing it closes the response, and the server then stops its work.
- An `error` event raises the same `LbbError` as `query.rewrite`. An error
  before the stream starts raises as `query.rewrite` does. The client never
  retries a stream, and it skips event names it does not know.
- A body that ends before `done` or `error` raises
  `httpx.RemoteProtocolError`. A server without streams answers with JSON,
  and the stream then yields only `done`.
- `QueryRewriteStreamEvent.model()` validates an event as its generated
  model, for example `models.QueryRewriteEventRoute`.
- `query.rewrite()` and `query.ask()` take `anchor`: entity IRIs the user
  picked, at most 10. The server reads each one, and the query uses the IRIs
  directly instead of matching their names. The async client takes it too.
- `QueryAskResult` gains `linked`, the names of the question the server
  linked to entities (`text`, `iri`, `label`, `class`, `score`, `by`), and
  `anchors`, what the server read about each anchored IRI.
- The generated models add `QueryRewriteRequest.anchor`,
  `QueryRewriteResponse.linked` and `anchors`, `QueryRewriteLink`,
  `QueryRewriteAnchor`, `QueryLinkMethod`, `grounding.names`, and
  `timings.link_ms` and `anchor_ms`.
- Add `query.rewrite_profile()` and `query.set_rewrite_profile(notes=,
  examples=, expected_version=, dry_run=)` for the graph's rewrite profile:
  notes and up to 20 worked examples the rewriter reads for every question.
  Pass the `version` you read as `expected_version`; when another write came
  first, the call raises a `409 conflict`.
- The `grounding` of a rewrite gains `focus_classes`, `focus_properties` and
  `profile_version`.
- `SparqlResults.search` gains `rerank` and `timings.relevance_ms`, for a
  query with `search:rerank true`.
- `query.rewrite()`, `query.ask()` and `query.rewrite_stream()` take
  `timeline`: dated points that stand for the graph's commits
  (`{"date", "as_of_commit_seq", "label"}`, at most 200). A history question
  about a date then reads the commit of the latest point on or before it.
  Without a timeline the server reads the last commit written by the end of
  that day. The async client takes it too.
- `QueryAskResult` gains `history`: the date, the commit it resolved to
  (`as_of_commit_seq`) and how (`resolved_by`). A question that asks what
  changed runs at both points: `before` and `after` hold the two runs, and
  `added` and `removed` the rows that differ.
- The generated models add `QueryRewriteRequest.timeline`,
  `QueryRewriteTimelinePoint`, the new `QueryRewriteHistory` fields,
  `QueryHistoryResolution`, `QueryRewriteTerm`, and `point` on the `run`
  event (`QueryRewritePoint`).

## 0.19.0 (2026-10-04)

Adds the server features the SDK did not cover yet, on `LbbClient` and
`AsyncLbbClient`, questions in plain words (the server turns a question into
a SPARQL query), and the search rerank.

- `sparql()` and `query.sparql()` take `request`, the user's words behind the
  query. The server records an eval trace, and `SparqlResults.trace_id` names
  it.
- `SparqlResults.search` reports how a `search:similarTo` pattern in the query
  ran: the plan, the hits asked for and bound, `complete` and the lag of the
  vectors. It is `None` for a query without a search.
- Add `query.update(text, idempotency_key=None)` for SPARQL Update on the
  `/update` endpoint. The server accepts `INSERT DATA`. The client sends an
  idempotency key, so a retry replays the write.
- Add `entities.detail()` and `entities.detail_model()` for
  `GET /v1/graph/entity`: one record's typed attributes and current links, by
  `id`, by `type` and `name`, or by `type` and `key`. `as_of_commit_seq`
  reads the record at a retained commit.
- `embeddings.search()` takes `rerank`: `True` orders the best hits by the
  managed rerank model (TypeSafe's Jev), and each hit carries its
  `relevance`; `False` keeps the similarity order. Without it the graph's
  search setting decides. The response has a `rerank` report.
- Add `embeddings.search_settings()` and `set_search_settings(rerank=…)` for
  `GET` and `PUT /v1/search/settings`: rerank every search of the graph, or
  none.
- Add `query.rewrite(question, ...)` for `POST /v1/query/rewrite`, on
  `LbbClient` and `AsyncLbbClient`. A router model selects the kind of query,
  and a rewriter model writes it from a description of the graph. With
  `run=True` the server also runs the query and returns the rows in `result`.
  Each call uses model tokens, so the client does not retry a failed call
  unless `options={"retry": True}`. Arguments left at `None` stay off the
  wire.
- Add `query.ask(question, ...)`. It calls `rewrite` with `run=True` and
  returns a `QueryAskResult`: the route, the query, the rationale, the parsed
  `rows` and `vars`, the `boolean` of an `ASK` query, the `snapshot`, the
  `error`, the eval `trace_id`, and the whole `rewrite` response.
- Add `checks` for the model checks of a graph, on `LbbClient` and
  `AsyncLbbClient`: `calls()` and `call(call_id)` read the log of the model
  calls LBB makes for its own work, `check_call(call_id)` asks the judge to
  check one call now, `list()` reads a month of checks,
  `review(call_id, agree=…)` agrees with the judge or corrects it,
  `summary()` sums a month per job and model, and `export()` returns a month
  of checks as a list of parsed JSON lines. `check_call` spends the
  platform's judge budget, so the client does not retry a failed call unless
  `options={"retry": True}`. Arguments left at `None` stay off the wire.
- A response of type `application/x-ndjson` decodes to a list of the lines'
  values.
- `embeddings.set_search_settings()` takes `rerank_depth`, `blend` and
  `probe_factor` next to `rerank`, and every argument is optional. A setting
  left at `None` stays off the wire and keeps its value. Pass the new
  `lbb.RESET` to set one back to its default: the client sends JSON `null`.
- Add `embeddings.search_tuning` with `start()`, `list()`, `get(session_id)`
  and `apply(session_id)` for the `/v1/search/tuning` routes. A session runs
  the graph's own searches with other settings and proposes the best.
  `start()` spends the judge budget and is not retried unless
  `options={"retry": True}`; `apply()` sets the same settings again on a
  retry.

## 0.18.0 (2026-10-03)

Adds `client.integrations`: hosted integrations for a developer's end
customers, one graph per customer, with Google Drive among the connectors.

- Add the `integrations_url` argument, `https://api.littlebigbrain.com` by
  default, on `LbbClient` and `AsyncLbbClient`. The integrations routes take
  the client's `api_key`.
- Add `integrations.connectors()`, `create()`, `list()`, `get()`,
  `set_credentials()`, `set_settings()`, `sync()`, `pause()`, `resume()`,
  `delete()` and `erase()` for the `/v1/integrations/*` routes of
  `contracts/integrations-openapi.json`. Answers are typed dicts from
  `lbb.integrations`. `sync()` sends an `Idempotency-Key`; without
  `idempotency_key` it makes one per call, so its retries queue one sync.
- Add `integrations.suggestions()`, `accept()` and `dismiss()` for a
  connection's ontology suggestions on the environment endpoint. `accept()` with
  `sync=True` then sends the connection a sync under the message id
  `sync-after-<suggestion id>`, and returns an `IntegrationAcceptResult`.
- `LbbError` reads the integrations API's error body: `code`, the message and
  `details`. `retry_after_seconds` comes from the `Retry-After` header when
  the body gives no wait.
- Add `lbb.google_drive` with `authorize_url()`, `exchange_code()` and
  `exchange_code_async()`: the Google consent URL and the code exchange a
  developer's server runs before it creates a `google_drive` connection. The
  exchange returns a `Grant` whose `credentials` hold `GOOGLE_CLIENT_ID`,
  `GOOGLE_CLIENT_SECRET` and `GOOGLE_REFRESH_TOKEN`, and raises
  `GoogleOAuthError`.

## 0.17.0 (2026-10-02)

Adds the ontology starters (`crm`, `documents`, `work`).

- Add `ontology.starters` with `list()`, `get(starter)`,
  `apply(starter, dry_run=False, expected_ontology_version=None)` and
  `update(starter)` for the `/v1/ontology/starters` routes, on `LbbClient` and
  `AsyncLbbClient`. A starter is a versioned base ontology (`crm`,
  `documents`, `work`); `list` and `get` answer for a graph that does not
  exist yet. Add the generated `OntologyStarter*` models.
- `graph(name).ontology` is the ontology namespace scoped to that graph:
  `lbb.graph("main").ontology.starters.apply("crm")`.
- Add `lbb.starters`: the starters' classes, properties, relations and
  competency questions as typed constants with their SPARQL IRIs, for example
  `crm.classes.Organization.iri` and `crm.relations.WORKS_AT.inverse_iri`.
- A suggestion's `change` holds up to 128 operations (was 64).
- `LbbError.details` holds the per-item reasons of a refusal, for example
  the `conflicts` of `409 starter_conflict`.

## 0.16.0 (2026-10-02)

Breaking removal of `ontology.induce()`, whose route is removed from the
server. Model request bodies no longer send `null` for unset optional fields.

- Fix: a Pydantic model request body no longer sends `null` for an optional
  field that is not set. The server rejected `null` for list and boolean
  fields with HTTP 400, for example `WidenRelationOp.add_range` and
  `OntologyEvolveRequest.allow_data_conflicts` on `POST /v1/ontology/evolve`.
  A required field set to `None` still sends `null`, for example
  `WorkflowSignalRequest.value`. Plain `dict` bodies are sent as given.
- Add `model_activity(month=None)` and `model_activity_model(month=None)` on
  `LbbClient` and `AsyncLbbClient` for `GET /v1/models/activity`. They read
  what each managed model did for the environment in one month (`yyyy-mm`, UTC;
  the current month by default). Add the generated `ModelActivityResponse`
  models.
- `WorkflowInstance` gains `history_pruned_through`: turns up to it were
  removed by the server's history retention. Reading one answers 404, and a
  message id whose turn was removed is admitted again as a new message.
- Add `workflow_delete_instance(workflow_id)` on `LbbClient` and
  `AsyncLbbClient` for `POST /v1/workflows/instances/delete`. It deletes a
  message workflow instance with its turns and history and returns
  `WorkflowInstanceDeleteResponse`.
- Add `profile=True` to `sparql()` on `LbbClient`, `AsyncLbbClient` and their
  `query` namespaces. `SparqlResults.profile` holds the server's measurements:
  timings, reads, plan counters and the join order with estimates.
- Add `planner_stats(cursor=None, limit=None)`, `planner_stats_model()` and
  `graph(name).planner_stats()` for `GET /v1/graph/planner-stats`, and the
  generated `PlannerStatsResponse` and `SparqlQueryProfile` models.
- Add `ontology.suggestions()`, `suggestion_get()`, `suggestion_create()`,
  `suggestion_validate()`, `suggestion_accept()`, `suggestion_dismiss()`,
  `suggestion_supersede()` and `suggestion_comment()` for the
  `/v1/ontology/suggestions` routes, on `LbbClient` and `AsyncLbbClient`.
- Remove `ontology.induce()` from `LbbClient` and `AsyncLbbClient`, and the
  induction models. The route answered `429` on every graph and is removed
  from the server.

## 0.15.0 (2026-09-26)

Breaking removal of the Base-family reads. Their routes answered
`429 ingest_busy` on every graph. No publication job writes the Base read root
they need. The server now answers 404 and names the replacement.

- Remove `current_state()`, `history()` and `why()` from `LbbClient` and
  `AsyncLbbClient`. Read the graph at a past commit with SPARQL and
  `as_of_commit_seq`.
- Remove `governed_conflicts()` and `query.conflicts()`.
- Remove `entities.sample()`. Page class members with SPARQL.
- Remove the generated models of those routes. Also remove the models of
  `/v1/graph/changes`, `/v1/graph/entity/metadata` and
  `/v1/graph/entity/neighborhood`, which are gone too.
- `LbbLocalClient.current_state()` and `relationship_history()` stay. They run
  the local `lbb-testctl` commands.

Added:

- Add `as_of_commit_seq` to `sparql()` and `query.sparql()`, sync and async.
  The query reads the retained state of that exact commit, and
  `SparqlResults.snapshot` echoes the pin.
- `sparql()` retries a retryable `429` within the retry budget. A read right
  after a write with `min_indexed_seq` now waits for `read_your_writes_pending`
  to clear. A `5xx` or a transport failure is not retried, because the query
  could run twice.
- `RequestOptions.retry` accepts `"rate_limited"`, which retries only a
  retryable `429`.
- The generated `EntityPropertiesInput.properties` accepts the flat
  `{ field: value }` map as well as a list of `PropertyInput`. The server always
  decoded both shapes, but a `TripletCommitFile` or `EntityPropertiesInput`
  model built with a flat map raised a validation error.
- The generated `SchemaBundleView` has a new `shapes` field: the active SHACL
  shapes as the validator parsed them. New models: `SchemaShapeView`,
  `SchemaShapeTarget`, and `SchemaShapeConstraint`.

## 0.14.0 (2026-09-25)

- Remove branches. Every graph now has one line of history.
- Remove the `branch` argument from `LbbClient`, `AsyncLbbClient`, `graph()`
  and `LbbLocalClient`. Remove `delete_branch()` and `merge_branch()`.
- Remove `observe()`.
- Remove `planner_dataset()`, `planner_preference_dataset()` and
  `promote_planner()`. The server no longer trains the planner.
- Remove the generated planner training models and the `planner` field of
  `ModelServingDefaults`.
- Add `cursor` to `sparql()` and `next_cursor` plus `snapshot` to its results,
  for snapshot-bound pagination of an indexed, ordered `LIMIT` query.

## 0.13.1 (2026-09-24)

- Add the `embeddings` namespace to preview and configure embeddings, change
  models, and search by meaning with class and relationship filters.
- Add the `evals` namespace for query traces, result labels, saved evaluation
  queries, and evaluation runs. Expose managed model settings with
  `managed_models()`.
- Refresh generated Pydantic models and schema preview support.
- Rewrite the README with a complete RDF import and relationship query,
  expected output, an async example, and links to the current guides.

## 0.13.0 (2026-08-31)

Additive release covering the schema-observability surface that landed since
0.12.0.

- New `schema_summary()` / `schema_summary_model()`: the compact observed RDF schema attached to the
  immutable published base (`GET /v1/graph/schema-summary`), with class
  populations, resource- and literal-valued predicate counts
  (`resource_predicate_counts` / `literal_predicate_counts`; the literal field
  is `null` until a summary artifact written by a current server exists), and
  bounded OWL/RDFS statements.
- New `publication_status()` / `publication_status_model()` and `wait_for_published(target_seq)`: the automatic
  RDF publication lifecycle (`PublicationStatusResponse`), available before
  the first generation exists, and a bounded poll until background
  reconciliation folds a commit into the published base.
- New `import_rdf_many()`: multi-document RDF import in one call.
- Ontology and schema views carry each class's frozen `stable_id`, canonical
  query `iri`, and direct `super_types`; the evolve surface gains
  `AddSuperTypesOp` model; ontology define accepts `dry_run`.
- Server side, defining Turtle/RDF/JSON-LD ontologies now imports
  `owl:DatatypeProperty` declarations as typed property fields instead of
  relations spanning every class. No client change is needed; `property_defs`
  simply carries the imported fields.

## 0.12.0 (2026-08-24)

Breaking removal of request-time SHACL models that had no supported client or
server operation.

- Remove `ShaclQueryRequest`, `ShaclNodeShape`, `ShaclValidationReport`,
  `ShaclViolation`, and the other retired `Shacl*` generated model classes.
- Publish RDF SHACL shapes with `schema.publish`, then inspect the durable audit
  with `ontology.conformance`. There is no one-shot `/v1/query/shacl` route.

## 0.11.1 (2026-08-22)

- `create_graph` now creates the scoped graph with an empty ontology. The
  built-in AI-context vocabulary is opt-in through `ontology.define` with
  `merge_default=True`.
- `ontology.define` is safe to rerun on an existing graph: identical
  definitions are no-ops, additive differences are applied, and its response
  reports `graph_created`, `changed`, and the applied `changes`.
- Treat an absent first published generation as normal asynchronous build
  progress instead of retrying the metadata request until the generic retry
  budget is exhausted.
- Give synchronous and asynchronous publication waiters their own explicit
  deadline and continue through retryable metadata responses, including `429`,
  without multiplying nested retry loops.
- Determine readiness from the published generation and served RDF watermark,
  so RDF-only production deployments do not wait for removed search families.

## 0.11.0 (2026-08-21)

Breaking removal of every non-SPARQL query surface. The server now serves
SPARQL as its only query surface, so the client keeps only the SPARQL methods.

- Remove the `client.search` namespace, including the callable
  `client.search(...)` shortcut and `client.search.hybrid(...)`.
- Remove the `client.context` namespace (`suggest`, `resolve`, `decode`,
  `groundability`) from the sync and async clients.
- Remove `graph_search`, `multi_search`, `full_text_search`,
  `embedding_search`, `vocab_export`, and `analytics` from the client, plus
  `query.analytics` from the query namespace.
- Remove the managed embedding family from the client and from
  `client.graph(...)`: `embedding_config`, `embedding_models`,
  `set_embedding_model`, `set_embedding_config`, `backfill_embeddings`,
  `submit_embedding_backfill`, `embedding_backfill_job`,
  `cancel_embedding_backfill`, and `promote_embedding`.
- The removed methods took their generated request/response models with them,
  since the routes left the contract.
- Keep `sparql`, `sparql_select`, `sparql_select_model`, `query.structured`,
  and `query.sparql`. Keep the temporal reads (`current_state`, `history`,
  `why`), the entity reads, relevance feedback, and every write, ontology,
  schema, branch, and operations surface.

## 0.10.0 (2026-08-21)

Breaking removal of the standalone graph-traversal surface.

- Remove sync, async, and local `traverse` / `semantic_traverse` methods and
  their request/response models.
- Entity neighborhoods and class samples now read the published Base family.
- Use SPARQL 1.1 property paths for exact multi-hop graph queries; semantic
  search continues to expose bounded graph-path evidence internally.

RDF import.

- `import_rdf`'s server-side `batch` default changed from 1,000 statements to
  the 1,000,000 cap — one internal commit per fully-buffered request. Pass an
  explicit `batch` to opt back into smaller internal commits.
- `import_rdf` accepts `build`; pass `build=False` on every chunk except the
  last of a chunked bulk stream to defer the published-generation enqueue so the
  derived families build once at the final head.
- Drop the phantom `publish` query param from the generated import operations —
  the server never read it.

## 0.9.1

- Sync and async durable import submissions now reject an empty iterable before
  issuing the import POST.
- The one-record preflight preserves streaming and one-shot iterator semantics.

## 0.9.0

Durable, asynchronous NDJSON imports.

- Sync and async clients add `submit_import_ndjson`, `get_import_job`,
  `cancel_import_job`, and `wait_for_import_job`.
- Submissions consume iterable/async-iterable input as a streaming HTTP body,
  require an explicit idempotency key, and never fall back to the synchronous
  import route.
- Durable methods fail clearly unless the server advertises
  `durable_import_jobs_v1`.

## 0.8.1

Adjacency-backed Explorer reads now report the coherent adjacency coverage
watermark instead of failing while a published run trails graph head. The
generated `SnapshotView` model documents `stale_reason="adjacency_coverage"`
and the append-safe WAL-prefix semantics.

## 0.8.0

Eventual-by-default read consistency and the read-your-writes floor.

### ⚠️ Behavior change — default read consistency is now `eventual`

The server's default read consistency flipped from `strong` to `eventual`
(server-side change; this SDK forwards `consistency` unchanged). A read that
does not specify `consistency` now serves the last **published** index/dataset
state at its watermark (surfaced on `snapshot.served_at_seq` with
`stale_reason="eventual_consistency"`) rather than folding the un-indexed WAL
tail up to head. **Code that relied on the implicit `strong` default for
read-after-write must either pass `consistency="strong"` or — preferably — use
the new `min_indexed_seq` floor below.**

### Read-your-writes floor (`min_indexed_seq`)

- Read methods on the search / SPARQL / summary surfaces accept `consistency=`
  and `min_indexed_seq=` keyword arguments. Take the committed sequence a write
  returned and read with `min_indexed_seq` set to it:

  ```python
  commit_seq = client.commit(triplets)["commit_seq"]
  rows = client.sparql(query, min_indexed_seq=commit_seq)
  ```

  Under the eventual default, a floor not yet covered by published state raises a
  retryable `read_your_writes_pending` `429` (with `Retry-After`) so a sync
  pipeline can poll for its own write instead of reading a stale answer.
- **Client-level default.** `LbbClient(…, default_consistency="strong")` sets the
  consistency used when a call omits it; a per-call `consistency=` still wins.

## 0.6.1

Composite environment endpoints: hosted environments are addressed by their own
`endpoint_url`, and a misroute is surfaced with actionable guidance instead of
being retried away.

### Endpoints

- **Hosted `base_url` is the environment `endpoint_url`.** Pass the exact value shown
  on the environment's Connect page
  (`https://<tenant-short-id>--<environment-slug>.db.eu.littlebigbrain.com`). Omitting
  `base_url` still retains the loopback default for local/self-hosted
  development; graph and branch stay ordinary client scope parameters.
- **Actionable routing hints.** `LbbError.endpoint_hint` carries copy-paste
  guidance for the composite-endpoint error codes `stack_endpoint_required`
  (HTTP `421`) and `stack_endpoint_mismatch` (HTTP `403`).

### Retry behavior

- **`421`/`403` are terminal.** Misdirection (`421`) and authorization (`403`)
  failures surface immediately — they were never retryable by status (only
  `429`/`5xx` are), and a test now pins that so the actionable `endpoint_hint`
  is never masked by retries.

## 0.6.0

Honest, deadline-bounded retries — so server-side backpressure stays invisible
to your code under sustained overload, not just a single blip.

### Server contract

- **Pressure ⇒ 429.** The server now returns `429` for every retryable
  pressure/throttle class, including the graph-scoped `ingest_busy` code (WAL
  backpressure, commit contention, busy full build) that previously came back as
  `503`. `storage_degraded` (a genuine storage-dependency outage) stays `503`.
  The SDK already retried both `429` and `5xx`, so this is **not wire-breaking** —
  existing retry behavior is unchanged; the class is just tidier.

### Retry behavior

- **Honors the server's typed body verdict.** A terminal error marked
  `retryable: false` in the body (e.g. an exhausted quota) is now surfaced
  immediately instead of being retried, and the body's `retry_after_seconds`
  hint is used for the backoff when no `Retry-After` header is present.
- **Full-jitter exponential backoff** replaces the old linear delay, so many
  clients recovering from one outage no longer retry in lockstep.
- **Deadline-based retry budget.** New `retry_budget_ms` (default `60_000`) is
  the binding limit: idempotent operations keep retrying until the budget
  elapses, so a multi-second advertised `Retry-After` window is actually
  honored. `max_retries` remains a secondary safety cap and its default is
  raised `2 → 6` so a Retry-After sequence fits inside the budget.
- **Naked load-balancer `5xx`** (a bare `502/503/504` with an HTML body and no
  error envelope) is explicitly treated as a transient, retryable
  server-busy-equivalent with backoff.
- **Absorbed retries are observable.** New optional `on_retry` client callback
  receives a `RetryEvent` (`attempt`, `status_code`, `error_code`,
  `delay_seconds`, `elapsed_ms`) before each backoff sleep; `RawLbbResponse`
  continues to carry `attempts` / `retry_count` / `elapsed_ms`.

All additions are backward-compatible: new optional keyword arguments
(`retry_budget_ms`, `on_retry`) and a new exported `RetryEvent` type.
